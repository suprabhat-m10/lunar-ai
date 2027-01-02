from pathlib import Path
import importlib.util
import json
import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

ROOT = Path.home() / "LunarAI-ML"
HERE = Path(__file__).resolve().parent
PARENT = ROOT / "data/tmc2_native_5m_input_v1/train/patch_00429.npz"
CANDIDATE_REPORT = ROOT / "reports/ifpasp_cluster_b_subwindows_v1/cluster_b_subwindow_coverage.json"
SUPPORT_REPORT = ROOT / "reports/ifpasp_cluster_b_pixel_support_v1/cluster_b_pixel_support.json"
NATIVE_MANIFEST = ROOT / "data/tmc2_native_5m_input_v1/manifest.json"
DEM_PATH = ROOT / "reference/lroc_nac_dtms/additional_ifpasp_products/NAC_IFPASP_17557N235102_1/NAC_IFPASP_17557N235102_1_DEM.TIF"
MASK_PATH = ROOT / "data/ifpasp_goodpixel_masks_v1/NAC_IFPASP_17557N235102_1_GOODPIXEL_ALIGNED.tif"
MODEL_DIR = ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v5_multisite"
CHECKPOINT = MODEL_DIR / "best_validation_model.pt"
NORMALIZATION = MODEL_DIR / "normalization.json"
OUT = ROOT / "reports/ifpasp_cluster_b_v5_epoch1_exploratory_v1"

PRODUCT = "NAC_IFPASP_17557N235102_1"
TARGET_CLASS = 1

for p in (PARENT, CANDIDATE_REPORT, SUPPORT_REPORT, NATIVE_MANIFEST,
          DEM_PATH, MASK_PATH, CHECKPOINT, NORMALIZATION):
    if not p.is_file():
        raise FileNotFoundError(p)
if OUT.exists():
    raise FileExistsError(f"Preserving existing report: {OUT}")

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

trainer = load_module(
    "v5_trainer_for_cluster_b_evaluation",
    HERE / "train_tmc2_integrated_cnn_swin_esrgan_v5_multisite.py",
)
v2 = trainer.v2

def find_mapping(obj):
    if isinstance(obj, dict):
        if "scale" in obj and "offset" in obj:
            try:
                return float(obj["scale"]), float(obj["offset"])
            except (TypeError, ValueError):
                pass
        for value in obj.values():
            found = find_mapping(value)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            found = find_mapping(value)
            if found is not None:
                return found
    return None

checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
mapping = find_mapping(checkpoint)
if mapping is None:
    raise RuntimeError("Could not recover the trained baseline mapping from checkpoint.")
scale, offset = mapping

norm = json.loads(NORMALIZATION.read_text())
xs, ys = norm["input"], norm["target"]
if norm.get("calibration") != "UNVERIFIED_RAW_DN":
    raise RuntimeError("Unexpected calibration metadata.")
if norm.get("statistics_scope") != "78 primary training patches only":
    raise RuntimeError("Unexpected normalization scope.")

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = v2.IntegratedTerrainSRv2(scale, offset).to(device)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

with np.load(PARENT, allow_pickle=False) as z:
    raw = z["raw_dn"].astype(np.float32)
    valid = z["valid_mask"].astype(bool)
    parent_row = int(z["source_row"])
    parent_col = int(z["source_col"])
    native_gt = tuple(float(x) for x in z["window_transform"])

if raw.shape != (256, 256) or valid.shape != raw.shape:
    raise RuntimeError("Unexpected parent patch dimensions.")
if not valid.all():
    raise RuntimeError("Parent patch is not completely valid; refusing padded inference.")

x_np = (raw - xs["mean"]) / xs["std"]
x = torch.from_numpy(x_np[None, None]).to(device)

with torch.inference_mode():
    prediction_norm = model(x)
    bicubic_norm = F.interpolate(
        x, size=(1280, 1280), mode="bicubic", align_corners=False
    ) * scale + offset

prediction = (
    prediction_norm[0, 0].detach().cpu().numpy() * ys["std"] + ys["mean"]
).astype(np.float32)

bicubic = (
    bicubic_norm[0, 0].detach().cpu().numpy() * ys["std"] + ys["mean"]
).astype(np.float32)

# Georeference the model's 5x estimated output grid.
src_gt = (
    native_gt[0], native_gt[1] / 5, native_gt[2] / 5,
    native_gt[3], native_gt[4] / 5, native_gt[5] / 5,
)

native_meta = json.loads(NATIVE_MANIFEST.read_text())
src_wkt = native_meta["source_crs"]

def memory_raster(array):
    ds = gdal.GetDriverByName("MEM").Create(
        "", array.shape[1], array.shape[0], 1, gdal.GDT_Float32
    )
    ds.SetGeoTransform(src_gt)
    ds.SetProjection(src_wkt)
    ds.GetRasterBand(1).WriteArray(array)
    return ds

pred_ds = memory_raster(prediction)
bicubic_ds = memory_raster(bicubic)

dem = gdal.Open(str(DEM_PATH), gdal.GA_ReadOnly)
mask_ds = gdal.Open(str(MASK_PATH), gdal.GA_ReadOnly)
if dem is None or mask_ds is None:
    raise RuntimeError("Could not open reference DEM or aligned mask.")
if dem.RasterXSize != mask_ds.RasterXSize or dem.RasterYSize != mask_ds.RasterYSize:
    raise RuntimeError("Reference DEM and mask dimensions differ.")
if not np.allclose(dem.GetGeoTransform(), mask_ds.GetGeoTransform(), atol=1e-9):
    raise RuntimeError("Reference DEM and mask grids differ.")

dem_gt = dem.GetGeoTransform()
if abs(dem_gt[2]) > 1e-12 or abs(dem_gt[4]) > 1e-12:
    raise RuntimeError("Rotated reference grids are not supported by this evaluator.")

dem_srs = osr.SpatialReference()
dem_srs.ImportFromWkt(dem.GetProjection())
dem_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

native_srs = osr.SpatialReference()
native_srs.ImportFromWkt(src_wkt)
native_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
to_dem = osr.CoordinateTransformation(native_srs, dem_srs)

inv_gt = gdal.InvGeoTransform(dem_gt)
if inv_gt is None:
    raise RuntimeError("Cannot invert reference geotransform.")

candidate_doc = json.loads(CANDIDATE_REPORT.read_text())
support_doc = json.loads(SUPPORT_REPORT.read_text())
support_by_key = {
    (r["source_row"], r["source_col"], r["window_row_offset"], r["window_col_offset"]): r
    for r in support_doc["results"]
}

candidates = [
    r for r in candidate_doc["records"]
    if r["window_size"] == 64
    and r["product"] == PRODUCT
    and r["coverage"] >= 0.99
]
if len(candidates) != 2:
    raise RuntimeError(f"Expected exactly two candidates; found {len(candidates)}.")

def make_polygon(row, col, size):
    ring = ogr.Geometry(ogr.wkbLinearRing)
    a, b, c, d, e, f = native_gt
    for px, py in (
        (col, row), (col + size, row),
        (col + size, row + size), (col, row + size), (col, row),
    ):
        ring.AddPoint_2D(c + px*a + py*b, f + px*d + py*e)
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    if poly.Transform(to_dem) != 0:
        raise RuntimeError("Candidate polygon transformation failed.")
    return poly

def warp_to_reference(source_ds, xoff, yoff, width, height):
    bounds = (
        dem_gt[0] + xoff * dem_gt[1],
        dem_gt[3] + (yoff + height) * dem_gt[5],
        dem_gt[0] + (xoff + width) * dem_gt[1],
        dem_gt[3] + yoff * dem_gt[5],
    )
    result = gdal.Warp(
        "",
        source_ds,
        format="MEM",
        dstSRS=dem.GetProjection(),
        outputBounds=bounds,
        width=width,
        height=height,
        resampleAlg="average",
        outputType=gdal.GDT_Float32,
        multithread=False,
    )
    if result is None:
        raise RuntimeError("GDAL average warp failed.")
    return result.ReadAsArray()

def metrics(pred, ref):
    delta = pred - ref
    rmse = float(np.sqrt(np.mean(delta * delta)))
    mae = float(np.mean(np.abs(delta)))
    bias = float(np.mean(delta))
    if pred.size > 1 and np.std(pred) > 0 and np.std(ref) > 0:
        corr = float(np.corrcoef(pred, ref)[0, 1])
    else:
        corr = None
    return {
        "valid_pixels": int(pred.size),
        "rmse_reference_numeric_units": rmse,
        "mae_reference_numeric_units": mae,
        "bias_reference_numeric_units": bias,
        "rmse_normalized_by_training_target_std": float(rmse / ys["std"]),
        "pearson_correlation": corr,
    }

results = []
pooled_v5, pooled_bicubic, pooled_ref = [], [], []

for r in candidates:
    key = (
        r["source_row"], r["source_col"],
        r["window_row_offset"], r["window_col_offset"],
    )
    support = support_by_key.get(key)
    if support is None:
        raise RuntimeError(f"Missing pixel-support audit for candidate {key}.")

    if support["dem_valid_fraction"] != 1.0:
        raise RuntimeError("Candidate contains invalid DEM pixels.")
    if support["dem_valid_and_category_1_fraction"] < 0.99:
        raise RuntimeError("Candidate does not meet 99% category-1 support.")

    row = int(r["source_row"])
    col = int(r["source_col"])
    wy = int(r["window_row_offset"])
    wx = int(r["window_col_offset"])
    size = 64

    # Candidate polygon in reference projection.
    poly = make_polygon(row, col, size)
    minx, maxx, miny, maxy = poly.GetEnvelope()

    corners = [
        gdal.ApplyGeoTransform(inv_gt, xx, yy)
        for xx, yy in ((minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy))
    ]
    xoff = max(0, int(np.floor(min(p[0] for p in corners))) - 2)
    yoff = max(0, int(np.floor(min(p[1] for p in corners))) - 2)
    xend = min(dem.RasterXSize, int(np.ceil(max(p[0] for p in corners))) + 2)
    yend = min(dem.RasterYSize, int(np.ceil(max(p[1] for p in corners))) + 2)
    width, height = xend - xoff, yend - yoff

    if width <= 0 or height <= 0:
        raise RuntimeError("Candidate outside reference DEM.")

    # Rasterize exact candidate polygon on the reference grid.
    local_gt = (
        dem_gt[0] + xoff*dem_gt[1], dem_gt[1], 0.0,
        dem_gt[3] + yoff*dem_gt[5], 0.0, dem_gt[5],
    )
    inside_ds = gdal.GetDriverByName("MEM").Create(
        "", width, height, 1, gdal.GDT_Byte
    )
    inside_ds.SetGeoTransform(local_gt)
    inside_ds.SetProjection(dem.GetProjection())
    vector = ogr.GetDriverByName("Memory").CreateDataSource("")
    layer = vector.CreateLayer("candidate", srs=dem_srs, geom_type=ogr.wkbPolygon)
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetGeometry(poly)
    layer.CreateFeature(feature)
    gdal.RasterizeLayer(inside_ds, [1], layer, burn_values=[1])
    inside = inside_ds.GetRasterBand(1).ReadAsArray() > 0

    reference = dem.GetRasterBand(1).ReadAsArray(xoff, yoff, width, height)
    categories = mask_ds.GetRasterBand(1).ReadAsArray(xoff, yoff, width, height)

    nodata = dem.GetRasterBand(1).GetNoDataValue()
    dem_valid = np.isfinite(reference)
    if nodata is not None:
        dem_valid &= reference != nodata

    # Identical primary mask for both predictions.
    primary = inside & dem_valid & (categories == TARGET_CLASS)
    if int(primary.sum()) < 1000:
        raise RuntimeError("Insufficient primary-mask reference pixels.")

    v5_grid = warp_to_reference(pred_ds, xoff, yoff, width, height)
    bicubic_grid = warp_to_reference(bicubic_ds, xoff, yoff, width, height)

    valid = primary & np.isfinite(v5_grid) & np.isfinite(bicubic_grid)
    if int(valid.sum()) < 1000:
        raise RuntimeError("Insufficient finite prediction/reference overlap.")

    ref_values = reference[valid].astype(np.float64)
    v5_values = v5_grid[valid].astype(np.float64)
    bic_values = bicubic_grid[valid].astype(np.float64)

    result = {
        "parent_file": r["parent_file"],
        "source_row": row,
        "source_col": col,
        "window_offset": [wy, wx],
        "window_size": size,
        "geometric_coverage": r["coverage"],
        "category_1_support_fraction": support["dem_valid_and_category_1_fraction"],
        "reference_valid_pixels": int(valid.sum()),
        "v5_epoch1": metrics(v5_values, ref_values),
        "mapped_bicubic": metrics(bic_values, ref_values),
    }
    result["v5_rmse_change_percent_vs_bicubic"] = (
        result["v5_epoch1"]["rmse_reference_numeric_units"]
        / result["mapped_bicubic"]["rmse_reference_numeric_units"] - 1
    ) * 100
    results.append(result)

    pooled_v5.append(v5_values)
    pooled_bicubic.append(bic_values)
    pooled_ref.append(ref_values)

pv = np.concatenate(pooled_v5)
pb = np.concatenate(pooled_bicubic)
pr = np.concatenate(pooled_ref)

pooled = {
    "v5_epoch1": metrics(pv, pr),
    "mapped_bicubic": metrics(pb, pr),
}
pooled["v5_rmse_change_percent_vs_bicubic"] = (
    pooled["v5_epoch1"]["rmse_reference_numeric_units"]
    / pooled["mapped_bicubic"]["rmse_reference_numeric_units"] - 1
) * 100

OUT.mkdir(parents=True, exist_ok=False)
payload = {
    "experiment": "Cluster B two-window retrospective exploratory comparison",
    "product": PRODUCT,
    "checkpoint": str(CHECKPOINT),
    "checkpoint_epoch": checkpoint.get("epoch", "metadata not exposed"),
    "baseline_mapping": {"scale": scale, "offset": offset},
    "normalization": norm,
    "calibration": "UNVERIFIED_RAW_DN",
    "reference_vertical_datum": "unresolved",
    "reference_encoding": "GDAL Int16 / PDS unsigned declaration conflict unresolved",
    "reference_operator": "GDAL geospatial reprojection with average resampling",
    "instrument_psf_modelled": False,
    "one_metre_ground_truth": False,
    "primary_mask": "DEM valid AND aligned GoodPixel category 1 AND candidate polygon",
    "goodpixel_category_1_semantics_verified": False,
    "device": str(device),
    "per_window": results,
    "pooled": pooled,
    "limitations": [
        "Two adjacent windows from one parent native patch and one stereo product; not independent sites.",
        "GoodPixel category semantics are not decoded; category 1 is an operational mask only.",
        "Reference vertical datum and absolute calibration remain unresolved.",
        "Average reprojection is geometric resampling, not a modelled instrument PSF.",
        "This comparison does not establish absolute elevation accuracy or true 1m spatial resolution.",
        "Exploratory retrospective evaluation only; no training or checkpoint selection.",
    ],
}
dest = OUT / "cluster_b_v5_epoch1_comparison.json"
dest.write_text(json.dumps(payload, indent=2))

print("========== CLUSTER B V5 EPOCH-1 COMPARISON ==========")
for i, r in enumerate(results, 1):
    print(f"\nWindow {i}: offset {r['window_offset']}")
    print("Reference pixels:", r["reference_valid_pixels"])
    print("Category-1 support:", r["category_1_support_fraction"])
    print("V5 RMSE:", r["v5_epoch1"]["rmse_reference_numeric_units"])
    print("Bicubic RMSE:", r["mapped_bicubic"]["rmse_reference_numeric_units"])
    print("V5 RMSE change (%):", r["v5_rmse_change_percent_vs_bicubic"])

print("\n========== POOLED ==========")
print(json.dumps(pooled, indent=2))
print("\nReport:", dest)
print("Training data and checkpoints were not modified.")
