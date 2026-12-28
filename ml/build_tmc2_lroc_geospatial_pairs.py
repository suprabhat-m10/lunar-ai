from pathlib import Path
import json
import math

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()
osr.UseExceptions()

HOME = Path.home()

NATIVE = HOME / "LunarAI-ML/data/tmc2_native_5m_input_v1"
PAIRS = HOME / "LunarAI-ML/data/tmc2_boostimpct1_pairs_3m_v1"
REF = HOME / "LunarAI-ML/reference/lroc_nac_dtms/BOOSTIMPCT1"

SOURCE_TMC2 = Path(
    HOME / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/"
    "derived/20191125/"
    "ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)

DTM_PATH = REF / "NAC_DTM_BOOSTIMPCT1.TIF"
CONF_PATH = REF / "NAC_DTM_BOOSTIMPCT1_CONF_ALIGNED_TO_DTM.tif"

OUT = HOME / "LunarAI-ML/data/tmc2_boostimpct1_geospatial_pairs_v1"

if OUT.exists():
    raise SystemExit(f"Output exists; refusing overwrite: {OUT}")

for path in (SOURCE_TMC2, DTM_PATH, CONF_PATH):
    if not path.is_file():
        raise FileNotFoundError(path)

inventory = json.loads(
    (REF / "tmc2_boostimpct1_patch_inventory.json").read_text()
)
if inventory["count"] != 51:
    raise ValueError("Expected 51 selected patches.")

source = gdal.Open(str(SOURCE_TMC2), gdal.GA_ReadOnly)
dtm = gdal.Open(str(DTM_PATH), gdal.GA_ReadOnly)
confidence = gdal.Open(str(CONF_PATH), gdal.GA_ReadOnly)

source_gt = source.GetGeoTransform()
source_srs = osr.SpatialReference()
source_srs.ImportFromWkt(source.GetProjection())
source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

target_srs = osr.SpatialReference()
target_srs.ImportFromWkt(dtm.GetProjection())
target_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

coordinate_transform = osr.CoordinateTransformation(
    source_srs, target_srs
)

target_wkt = target_srs.ExportToWkt()

source_nodata = source.GetRasterBand(1).GetNoDataValue()
dtm_nodata = dtm.GetRasterBand(1).GetNoDataValue()

def make_mem(array, geotransform, projection, dtype):
    ds = gdal.GetDriverByName("MEM").Create(
        "", array.shape[1], array.shape[0], 1, dtype
    )
    ds.SetGeoTransform(geotransform)
    ds.SetProjection(projection)
    ds.GetRasterBand(1).WriteArray(array)
    return ds

def project_pixel(col, row, patch_gt):
    lon = patch_gt[0] + col * patch_gt[1] + row * patch_gt[2]
    lat = patch_gt[3] + col * patch_gt[4] + row * patch_gt[5]
    x, y, _ = coordinate_transform.TransformPoint(lon, lat)
    return x, y

def warp(source_ds, bounds, width, height, resampling,
         src_nodata, dst_nodata, output_type):
    result = gdal.Warp(
        "",
        source_ds,
        format="MEM",
        outputBounds=bounds,
        width=width,
        height=height,
        dstSRS=target_wkt,
        resampleAlg=resampling,
        srcNodata=src_nodata,
        dstNodata=dst_nodata,
        outputType=output_type,
    )
    if result is None:
        raise RuntimeError("GDAL warp failed.")
    return result

OUT.mkdir(parents=True)

records = []
total_input_valid = 0
total_reference_eligible = 0

try:
    for i, pair in enumerate(inventory["patches"], 1):
        with np.load(NATIVE / pair["file"]) as z:
            raw = z["raw_dn"].astype(np.int16)
            mask = z["valid_mask"].astype(np.uint8)
            a, b, c, d, e, f = z["window_transform"].tolist()

        # Convert Rasterio affine order to GDAL geotransform order.
        patch_gt = (c, a, b, f, d, e)

        # Build georeferenced in-memory TMC-2 patch and validity mask.
        raw_ds = make_mem(
            raw, patch_gt, source.GetProjection(), gdal.GDT_Int16
        )
        mask_ds = make_mem(
            mask, patch_gt, source.GetProjection(), gdal.GDT_Byte
        )

        corners = [
            project_pixel(0, 0, patch_gt),
            project_pixel(256, 0, patch_gt),
            project_pixel(256, 256, patch_gt),
            project_pixel(0, 256, patch_gt),
        ]

        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        bounds = (min(xs), min(ys), max(xs), max(ys))

        # Common footprint, independent native sampling grids.
        in_width = math.ceil((bounds[2] - bounds[0]) / 5.0)
        in_height = math.ceil((bounds[3] - bounds[1]) / 5.0)
        ref_width = math.ceil((bounds[2] - bounds[0]) / 3.0)
        ref_height = math.ceil((bounds[3] - bounds[1]) / 3.0)

        input_warp = warp(
            raw_ds, bounds, in_width, in_height,
            "bilinear", source_nodata, -9999.0, gdal.GDT_Float32
        )
        input_mask_warp = warp(
            mask_ds, bounds, in_width, in_height,
            "near", 0, 0, gdal.GDT_Byte
        )

        reference_warp = warp(
            dtm, bounds, ref_width, ref_height,
            "bilinear", dtm_nodata, -9999.0, gdal.GDT_Float32
        )
        confidence_warp = warp(
            confidence, bounds, ref_width, ref_height,
            "near", 0, 0, gdal.GDT_Byte
        )

        input_array = input_warp.ReadAsArray()
        input_valid = (
            (input_mask_warp.ReadAsArray() > 0)
            & np.isfinite(input_array)
            & (input_array != -9999.0)
        )

        elevation = reference_warp.ReadAsArray()
        conf = confidence_warp.ReadAsArray()

        reference_valid = (
            np.isfinite(elevation) & (elevation != -9999.0)
        )
        eligible = (
            reference_valid & (conf >= 10) & (conf <= 14)
        )

        input_array[~input_valid] = np.nan
        elevation[~reference_valid] = np.nan

        filename = f"aligned_{i:03d}.npz"

        np.savez_compressed(
            OUT / filename,
            input_raw_dn_5m=input_array.astype(np.float32),
            input_valid_mask_5m=input_valid.astype(np.uint8),
            reference_elevation_3m=elevation.astype(np.float32),
            reference_confidence_3m=conf.astype(np.uint8),
            reference_valid_mask_3m=reference_valid.astype(np.uint8),
            reference_eligible_mask_3m=eligible.astype(np.uint8),
            common_projected_bounds=np.asarray(bounds, dtype=np.float64),
            input_shape_5m=np.asarray(
                [in_height, in_width], dtype=np.int32
            ),
            reference_shape_3m=np.asarray(
                [ref_height, ref_width], dtype=np.int32
            ),
            input_nominal_spacing_m=np.float32(5.0),
            reference_nominal_spacing_m=np.float32(3.0),
            source_row=np.int64(pair["source_row"]),
            source_col=np.int64(pair["source_col"]),
        )

        iv = int(input_valid.sum())
        ev = int(eligible.sum())
        total_input_valid += iv
        total_reference_eligible += ev

        records.append({
            "file": filename,
            "source_patch": pair["file"],
            "source_row": pair["source_row"],
            "source_col": pair["source_col"],
            "input_shape": [in_height, in_width],
            "reference_shape": [ref_height, ref_width],
            "input_valid_pixels": iv,
            "reference_eligible_pixels": ev,
            "projected_bounds": list(bounds),
        })

        print(
            f"[{i:02d}/51] {filename} "
            f"input={in_height}x{in_width} "
            f"reference={ref_height}x{ref_width} "
            f"input_valid={iv:,} eligible={ev:,}",
            flush=True,
        )

        raw_ds = mask_ds = None
        input_warp = input_mask_warp = None
        reference_warp = confidence_warp = None

finally:
    source = dtm = confidence = None

summary = {
    "dataset": "TMC2_LROC_COMMON_PROJECTED_FOOTPRINT",
    "pair_count": len(records),
    "target_crs": "LROC BOOSTIMPCT1 projected CRS",
    "input": {
        "source": "Chandrayaan-2 TMC-2",
        "nominal_sampling_m": 5.0,
        "resampling": "bilinear",
        "calibration": "UNVERIFIED_RAW_DN",
    },
    "reference": {
        "product": "NAC_DTM_BOOSTIMPCT1",
        "nominal_sampling_m": 3.0,
        "resampling": "bilinear",
        "confidence_resampling": "nearest",
        "eligible_classes": [10, 11, 12, 13, 14],
    },
    "same_projected_footprint": True,
    "same_pixel_grid": False,
    "training_scope": "BOOSTIMPCT1 training-region experiment",
    "one_metre_ground_truth": False,
    "total_input_valid_pixels": total_input_valid,
    "total_reference_eligible_pixels": total_reference_eligible,
    "scientific_note": (
        "Input and reference share projected footprint and CRS, "
        "but retain separate 5m and 3m grids. A forward observation "
        "operator is required for physically meaningful comparison. "
        "TMC-2 vertical calibration remains unresolved."
    ),
    "patches": records,
}

(OUT / "manifest.json").write_text(json.dumps(summary, indent=2))

print("\n========== GEOSPATIAL DATASET COMPLETE ==========")
print("Output:", OUT)
print("Pairs:", len(records))
print("Input valid pixels:", f"{total_input_valid:,}")
print("Reference eligible pixels:", f"{total_reference_eligible:,}")
print("Shared projected footprint: YES")
print("Same pixel grid: NO — native 5m and 3m sampling retained")
print("Calibration: UNVERIFIED_RAW_DN")
