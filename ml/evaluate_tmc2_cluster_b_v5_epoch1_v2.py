from pathlib import Path
import importlib.util
import json
import numpy as np
import torch
import torch.nn.functional as F
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, array_bounds
from rasterio.warp import reproject, transform, transform_bounds, transform_geom, Resampling
from rasterio.features import rasterize
from rasterio.windows import from_bounds, Window

ROOT = Path.home() / "LunarAI-ML"
HERE = Path(__file__).resolve().parent

PARENT = ROOT / "data/tmc2_native_5m_input_v1/train/patch_00429.npz"
CANDIDATES = ROOT / "reports/ifpasp_cluster_b_subwindows_v1/cluster_b_subwindow_coverage.json"
SUPPORT = ROOT / "reports/ifpasp_cluster_b_pixel_support_v1/cluster_b_pixel_support.json"
MANIFEST = ROOT / "data/tmc2_native_5m_input_v1/manifest.json"

DEM_PATH = ROOT / "reference/lroc_nac_dtms/additional_ifpasp_products/NAC_IFPASP_17557N235102_1/NAC_IFPASP_17557N235102_1_DEM.TIF"
MASK_PATH = ROOT / "data/ifpasp_goodpixel_masks_v1/NAC_IFPASP_17557N235102_1_GOODPIXEL_ALIGNED.tif"

MODEL_DIR = ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v5_multisite"
CHECKPOINT = MODEL_DIR / "best_validation_model.pt"
NORMALIZATION = MODEL_DIR / "normalization.json"

OUT = ROOT / "reports/ifpasp_cluster_b_v5_epoch1_exploratory_v2"
PRODUCT = "NAC_IFPASP_17557N235102_1"

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

for p in (PARENT, CANDIDATES, SUPPORT, MANIFEST, DEM_PATH,
          MASK_PATH, CHECKPOINT, NORMALIZATION):
    if not p.is_file():
        raise FileNotFoundError(p)

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite existing report: {OUT}")

trainer = load_module(
    "v5_trainer_cluster_b",
    HERE / "train_tmc2_integrated_cnn_swin_esrgan_v5_multisite.py",
)
v2 = trainer.v2

norm = json.loads(NORMALIZATION.read_text())
manifest = json.loads(MANIFEST.read_text())
candidate_doc = json.loads(CANDIDATES.read_text())
support_doc = json.loads(SUPPORT.read_text())

checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
scale = float(checkpoint["baseline_mapping"]["scale"])
offset = float(checkpoint["baseline_mapping"]["offset"])

if norm["calibration"] != "UNVERIFIED_RAW_DN":
    raise RuntimeError("Unexpected calibration metadata.")
if norm["statistics_scope"] != "78 primary training patches only":
    raise RuntimeError("Unexpected normalization scope.")

input_mean = float(norm["input"]["mean"])
input_std = float(norm["input"]["std"])
target_mean = float(norm["target"]["mean"])
target_std = float(norm["target"]["std"])

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = v2.IntegratedTerrainSRv2(scale, offset).to(device)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

with np.load(PARENT, allow_pickle=False) as z:
    raw = z["raw_dn"].astype(np.float32)
    native_valid = z["valid_mask"].astype(bool)
    parent_row = int(z["source_row"])
    parent_col = int(z["source_col"])
    native_gt = tuple(float(v) for v in z["window_transform"])

if raw.shape != (256, 256) or not native_valid.all():
    raise RuntimeError("Parent patch must be a fully valid 256x256 patch.")

print("========== INPUT DOMAIN CHECK ==========")
print("Native patch mean:", float(raw.mean()))
print("Native patch std:", float(raw.std()))
print("V5 training input mean:", input_mean)
print("V5 training input std:", input_std)
print("Native mean offset in training std:",
      float((raw.mean() - input_mean) / input_std))

x = torch.from_numpy(
    ((raw - input_mean) / input_std)[None, None]
).to(device)

print("\n========== MODEL INFERENCE ==========")
with torch.inference_mode():
    pred_norm = model(x)
    bic_norm = F.interpolate(
        x, size=(1280, 1280), mode="bicubic", align_corners=False
    ) * scale + offset

pred = (
    pred_norm[0, 0].detach().cpu().numpy() * target_std + target_mean
).astype(np.float32)

bicubic = (
    bic_norm[0, 0].detach().cpu().numpy() * target_std + target_mean
).astype(np.float32)

print("Device:", device)
print("Prediction shape:", pred.shape)
print("Prediction range:", float(np.nanmin(pred)), float(np.nanmax(pred)))

src_crs = CRS.from_wkt(manifest["source_crs"])
parent_transform = Affine(*native_gt) * Affine.scale(1/5, 1/5)

support_by_key = {
    (r["source_row"], r["source_col"],
     r["window_row_offset"], r["window_col_offset"]): r
    for r in support_doc["results"]
}

candidates = [
    r for r in candidate_doc["records"]
    if r["window_size"] == 64
    and r["product"] == PRODUCT
    and r["coverage"] >= 0.99
]

if len(candidates) != 2:
    raise RuntimeError(f"Expected two qualifying windows; found {len(candidates)}.")

results = []
pooled = {"v5": [], "bicubic": [], "reference": []}

with rasterio.open(DEM_PATH) as dem, rasterio.open(MASK_PATH) as mask_ds:
    if dem.crs != mask_ds.crs:
        raise RuntimeError("DEM and GoodPixel mask CRS mismatch.")
    if dem.transform != mask_ds.transform:
        raise RuntimeError("DEM and GoodPixel mask transform mismatch.")
    if dem.width != mask_ds.width or dem.height != mask_ds.height:
        raise RuntimeError("DEM and mask dimensions differ.")

    dst_crs = dem.crs
    dem_nodata = dem.nodata

    for index, r in enumerate(candidates, 1):
        row = int(r["source_row"])
        col = int(r["source_col"])
        wy = int(r["window_row_offset"])
        wx = int(r["window_col_offset"])
        size = 64

        key = (row, col, wy, wx)
        support = support_by_key.get(key)
        if support is None:
            raise RuntimeError(f"Missing support audit for {key}.")

        support_fraction = float(
            support["dem_valid_and_category_1_fraction"]
        )
        if support_fraction < 0.99:
            raise RuntimeError("Candidate fails category-1 support threshold.")

        if parent_row + wy != row or parent_col + wx != col:
            raise RuntimeError("Candidate coordinates do not match parent patch.")

        # Crop the 5x model outputs, preserving their geospatial transform.
        y0, x0 = wy * 5, wx * 5
        y1, x1 = y0 + size * 5, x0 + size * 5

        pred_crop = pred[y0:y1, x0:x1]
        bic_crop = bicubic[y0:y1, x0:x1]

        if pred_crop.shape != (320, 320) or bic_crop.shape != (320, 320):
            raise RuntimeError("Unexpected 5x candidate crop dimensions.")

        crop_transform = parent_transform * Affine.translation(x0, y0)

        bounds = array_bounds(320, 320, crop_transform)
        dst_bounds = transform_bounds(
            src_crs, dst_crs, *bounds, densify_pts=41
        )

        fractional = from_bounds(*dst_bounds, transform=dem.transform)
        c0 = max(0, int(np.floor(fractional.col_off)))
        r0 = max(0, int(np.floor(fractional.row_off)))
        c1 = min(dem.width, int(np.ceil(fractional.col_off + fractional.width)))
        r1 = min(dem.height, int(np.ceil(fractional.row_off + fractional.height)))

        if c1 <= c0 or r1 <= r0:
            raise RuntimeError("Candidate does not intersect reference raster.")

        window = Window(c0, r0, c1-c0, r1-r0)
        dst_transform = dem.window_transform(window)
        shape = (r1-r0, c1-c0)

        # Transform the candidate footprint to the reference CRS.
        px = [0, 320, 320, 0, 0]
        py = [0, 0, 320, 320, 0]
        gx, gy = rasterio.transform.xy(
            crop_transform, py, px, offset="ul"
        )
        tx, ty = transform(src_crs, dst_crs, gx, gy)

        polygon = {
            "type": "Polygon",
            "coordinates": [[
                [float(a), float(b)] for a, b in zip(tx, ty)
            ]]
        }

        inside = rasterize(
            [(polygon, 1)],
            out_shape=shape,
            transform=dst_transform,
            fill=0,
            dtype="uint8",
            all_touched=False,
        ).astype(bool)

        reference = dem.read(1, window=window).astype(np.float32)
        categories = mask_ds.read(1, window=window)

        reference_valid = np.isfinite(reference)
        if dem_nodata is not None:
            reference_valid &= reference != dem_nodata

        primary_mask = inside & reference_valid & (categories == 1)

        # Both predictions are resampled identically to the DEM grid.
        pred_grid = np.full(shape, np.nan, dtype=np.float32)
        bic_grid = np.full(shape, np.nan, dtype=np.float32)

        reproject(
            source=pred_crop,
            destination=pred_grid,
            src_transform=crop_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.average,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
        reproject(
            source=bic_crop,
            destination=bic_grid,
            src_transform=crop_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.average,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )

        valid = (
            primary_mask
            & np.isfinite(pred_grid)
            & np.isfinite(bic_grid)
        )

        if int(valid.sum()) < 1000:
            raise RuntimeError("Too few valid comparison pixels.")

        ref_values = reference[valid].astype(np.float64)
        pred_values = pred_grid[valid].astype(np.float64)
        bic_values = bic_grid[valid].astype(np.float64)

        def metrics(a, b):
            d = a - b
            return {
                "pixels": int(a.size),
                "rmse": float(np.sqrt(np.mean(d*d))),
                "mae": float(np.mean(np.abs(d))),
                "bias": float(np.mean(d)),
                "rmse_divided_by_training_target_std": float(
                    np.sqrt(np.mean(d*d)) / target_std
                ),
                "pearson": float(np.corrcoef(a, b)[0, 1]),
            }

        v5_metrics = metrics(pred_values, ref_values)
        bic_metrics = metrics(bic_values, ref_values)

        change = (
            v5_metrics["rmse"] / bic_metrics["rmse"] - 1
        ) * 100

        results.append({
            "window": index,
            "parent_file": r["parent_file"],
            "source_row": row,
            "source_col": col,
            "offset_in_parent": [wy, wx],
            "size_native_pixels": size,
            "geometric_coverage": float(r["coverage"]),
            "category_1_support_fraction": support_fraction,
            "v5_epoch1": v5_metrics,
            "mapped_bicubic": bic_metrics,
            "v5_rmse_change_percent_vs_bicubic": float(change),
        })

        pooled["v5"].append(pred_values)
        pooled["bicubic"].append(bic_values)
        pooled["reference"].append(ref_values)

def pooled_metrics(a, b):
    d = a-b
    return {
        "pixels": int(a.size),
        "rmse": float(np.sqrt(np.mean(d*d))),
        "mae": float(np.mean(np.abs(d))),
        "bias": float(np.mean(d)),
        "rmse_divided_by_training_target_std": float(
            np.sqrt(np.mean(d*d)) / target_std
        ),
        "pearson": float(np.corrcoef(a, b)[0, 1]),
    }

pv = np.concatenate(pooled["v5"])
pb = np.concatenate(pooled["bicubic"])
pr = np.concatenate(pooled["reference"])

pooled_result = {
    "v5_epoch1": pooled_metrics(pv, pr),
    "mapped_bicubic": pooled_metrics(pb, pr),
}
pooled_result["v5_rmse_change_percent_vs_bicubic"] = float(
    (pooled_result["v5_epoch1"]["rmse"]
     / pooled_result["mapped_bicubic"]["rmse"] - 1) * 100
)

OUT.mkdir(parents=True)
report = {
    "experiment": "Exploratory retrospective Cluster B comparison",
    "product": PRODUCT,
    "checkpoint": str(CHECKPOINT),
    "checkpoint_epoch": checkpoint.get("epoch"),
    "baseline_mapping": {"scale": scale, "offset": offset},
    "normalization": norm,
    "device": str(device),
    "calibration": "UNVERIFIED_RAW_DN",
    "reference_vertical_datum": "unresolved",
    "reference_encoding": "GDAL Int16 / PDS unsigned declaration conflict unresolved",
    "reference_operator": "Rasterio geospatial reprojection with average resampling",
    "instrument_psf_modelled": False,
    "one_metre_ground_truth": False,
    "primary_mask": "DEM valid AND aligned GoodPixel category 1 AND candidate footprint",
    "goodpixel_category_1_semantics_verified": False,
    "per_window": results,
    "pooled": pooled_result,
    "limitations": [
        "Both windows are adjacent and belong to one parent patch and one stereo product.",
        "They do not constitute two independent sites.",
        "GoodPixel category 1 is an operational mask; its reliability semantics remain unverified.",
        "Reference vertical datum and absolute calibration remain unresolved.",
        "Average resampling is geometric, not an instrument PSF model.",
        "No absolute elevation accuracy or true 1m resolution claim is supported.",
        "Retrospective evaluation only; no training or checkpoint selection.",
    ],
}
destination = OUT / "cluster_b_v5_epoch1_comparison.json"
destination.write_text(json.dumps(report, indent=2))

print("\n========== PER-WINDOW RESULTS ==========")
for r in results:
    print(f"\nWindow {r['window']} offset {r['offset_in_parent']}")
    print("Pixels:", r["v5_epoch1"]["pixels"])
    print("V5 RMSE:", r["v5_epoch1"]["rmse"])
    print("Bicubic RMSE:", r["mapped_bicubic"]["rmse"])
    print("V5 RMSE change (%):", r["v5_rmse_change_percent_vs_bicubic"])
    print("V5 Pearson:", r["v5_epoch1"]["pearson"])
    print("Bicubic Pearson:", r["mapped_bicubic"]["pearson"])

print("\n========== POOLED RESULTS ==========")
print(json.dumps(pooled_result, indent=2))
print("\nReport:", destination)
print("Checkpoint and training data were not modified.")
