import json
import math
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()
osr.UseExceptions()

HOME = Path.home()
NATIVE = HOME / "LunarAI-ML/data/tmc2_native_5m_input_v1"
REFERENCE = HOME / "LunarAI-ML/reference/lroc_nac_dtms/BOOSTIMPCT1"

INVENTORY = REFERENCE / "tmc2_boostimpct1_patch_inventory.json"
DTM_PATH = REFERENCE / "NAC_DTM_BOOSTIMPCT1.TIF"
CONF_PATH = REFERENCE / "NAC_DTM_BOOSTIMPCT1_CONF_ALIGNED_TO_DTM.tif"

OUT = HOME / "LunarAI-ML/data/tmc2_boostimpct1_pairs_3m_v1"

if OUT.exists():
    raise SystemExit(
        f"Output already exists; refusing to overwrite: {OUT}"
    )

for p in (INVENTORY, DTM_PATH, CONF_PATH):
    if not p.is_file():
        raise SystemExit(f"Missing required file: {p}")

inventory = json.loads(INVENTORY.read_text())
manifest = json.loads((NATIVE / "manifest.json").read_text())

if inventory["count"] != 51 or len(inventory["patches"]) != 51:
    raise SystemExit("Expected exactly 51 reference patches.")

dtm = gdal.Open(str(DTM_PATH), gdal.GA_ReadOnly)
conf = gdal.Open(str(CONF_PATH), gdal.GA_ReadOnly)

if (dtm.RasterXSize, dtm.RasterYSize) != (
    conf.RasterXSize, conf.RasterYSize
):
    raise SystemExit("DTM/confidence dimensions differ.")

dtm_srs = osr.SpatialReference()
dtm_srs.ImportFromWkt(dtm.GetProjection())
dtm_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

source_srs = osr.SpatialReference()
source_srs.ImportFromWkt(manifest["source_crs"])
source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

transform = osr.CoordinateTransformation(source_srs, dtm_srs)

# Rasterio affine order: a,b,c,d,e,f
a, b, c0, d, e, f0 = manifest["source_transform"]
patch_size = int(manifest["patch_size"])
reference_resolution_m = 3.0

def pixel_to_lonlat(col, row):
    return (
        c0 + col*a + row*b,
        f0 + col*d + row*e
    )

def project(col, row):
    lon, lat = pixel_to_lonlat(col, row)
    x, y, _ = transform.TransformPoint(lon, lat)
    return x, y

def warp_array(source, bounds, width, height, resampling,
               src_nodata, dst_nodata, data_type):
    result = gdal.Warp(
        "",
        source,
        format="MEM",
        outputBounds=bounds,
        width=width,
        height=height,
        dstSRS=dtm_srs.ExportToWkt(),
        resampleAlg=resampling,
        srcNodata=src_nodata,
        dstNodata=dst_nodata,
        outputType=data_type,
    )
    if result is None:
        raise RuntimeError("GDAL warp failed.")
    array = result.ReadAsArray()
    result = None
    return array

OUT.mkdir(parents=True)

records = []
total_eligible = 0
total_reference_valid = 0

try:
    for index, patch in enumerate(inventory["patches"], start=1):
        patch_path = NATIVE / patch["file"]

        with np.load(patch_path) as source:
            raw_dn = source["raw_dn"].copy()
            input_mask = source["valid_mask"].copy()
            row = int(source["source_row"])
            col = int(source["source_col"])

        corners = [
            project(col, row),
            project(col + patch_size, row),
            project(col + patch_size, row + patch_size),
            project(col, row + patch_size),
        ]

        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]

        bounds = (
            min(xs), min(ys), max(xs), max(ys)
        )

        width = math.ceil(
            (bounds[2] - bounds[0]) / reference_resolution_m
        )
        height = math.ceil(
            (bounds[3] - bounds[1]) / reference_resolution_m
        )

        elevation = warp_array(
            dtm,
            bounds,
            width,
            height,
            "bilinear",
            dtm.GetRasterBand(1).GetNoDataValue(),
            -9999.0,
            gdal.GDT_Float32,
        )

        confidence = warp_array(
            conf,
            bounds,
            width,
            height,
            "near",
            0,
            0,
            gdal.GDT_Byte,
        )

        dtm_valid = (
            np.isfinite(elevation) &
            (elevation != -9999.0)
        )

        eligible = (
            dtm_valid &
            (confidence >= 10) &
            (confidence <= 14)
        )

        elevation[~dtm_valid] = np.nan

        filename = f"pair_{index:03d}.npz"
        output_file = OUT / filename

        np.savez_compressed(
            output_file,
            input_raw_dn=raw_dn,
            input_valid_mask=input_mask,
            reference_elevation_3m=elevation,
            reference_confidence=confidence,
            reference_valid_mask=dtm_valid.astype(np.uint8),
            reference_eligible_mask=eligible.astype(np.uint8),
            source_row=np.int64(row),
            source_col=np.int64(col),
            source_center_lon=np.float64(patch["center_longitude"]),
            source_center_lat=np.float64(patch["center_latitude"]),
            reference_bounds_projected=np.asarray(bounds, dtype=np.float64),
            reference_width=np.int32(width),
            reference_height=np.int32(height),
            reference_nominal_spacing_m=np.float32(3.0),
        )

        valid_count = int(dtm_valid.sum())
        eligible_count = int(eligible.sum())

        total_reference_valid += valid_count
        total_eligible += eligible_count

        records.append({
            "file": filename,
            "source_patch": patch["file"],
            "source_row": row,
            "source_col": col,
            "center_longitude": patch["center_longitude"],
            "center_latitude": patch["center_latitude"],
            "reference_shape": [height, width],
            "reference_valid_pixels": valid_count,
            "reference_eligible_pixels": eligible_count,
            "reference_eligible_fraction": (
                eligible_count / (height * width)
            ),
            "footprint_coverage_fraction": (
                patch["footprint_coverage_fraction"]
            ),
        })

        print(
            f"[{index:02d}/51] {filename}: "
            f"{height}x{width}, "
            f"eligible={eligible_count:,}"
        )

finally:
    dtm = None
    conf = None

summary = {
    "dataset": "TMC2_TO_BOOSTIMPCT1_REFERENCE_PAIRS",
    "pair_count": len(records),
    "input": {
        "source": "Chandrayaan-2 TMC-2",
        "shape": [patch_size, patch_size],
        "dtype": "int16",
        "calibration": "UNVERIFIED_RAW_DN",
    },
    "reference": {
        "product": "NAC_DTM_BOOSTIMPCT1",
        "native_nominal_sampling_m": 3.0,
        "elevation_unit": "metre",
        "confidence_eligible_classes": [10, 11, 12, 13, 14],
        "interpolated_1m_ground_truth": False,
    },
    "training_split": "train_only",
    "vertical_calibration_resolved": False,
    "total_reference_valid_pixels": total_reference_valid,
    "total_eligible_pixels": total_eligible,
    "scientific_note": (
        "Reference elevation remains in metres; TMC-2 is raw DN. "
        "Do not apply direct absolute-elevation loss until calibration "
        "is resolved. The 3m reference is not 1m ground truth."
    ),
    "patches": records,
}

(OUT / "manifest.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== DATASET COMPLETE ==========")
print("Output:", OUT)
print("Pairs:", len(records))
print("Reference-valid pixels:", f"{total_reference_valid:,}")
print("Eligible pixels:", f"{total_eligible:,}")
print("Calibration: UNVERIFIED_RAW_DN")
