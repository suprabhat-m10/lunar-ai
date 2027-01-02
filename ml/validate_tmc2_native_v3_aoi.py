from pathlib import Path
import json
import numpy as np
import rasterio
from rasterio.windows import Window
from affine import Affine

root = Path.home()
source = (
    root / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/"
    "20191125/ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)
output_dir = (
    root / "LunarAI-ML/predictions/tmc2_native_v3_aoi_test_pilot"
)
output = output_dir / "tmc2_native_v3_test_aoi_5x_estimate.tif"
manifest_path = output_dir / "manifest.json"

if not all(p.exists() for p in (source, output, manifest_path)):
    raise FileNotFoundError("A required source, output or manifest is missing.")

manifest = json.loads(manifest_path.read_text())
aoi = manifest["source_aoi"]
row, col = int(aoi["row_start"]), int(aoi["col_start"])
size = int(aoi["height"])
scale = 5

with rasterio.open(source) as src, rasterio.open(output) as dst:
    expected_transform = (
        src.window_transform(Window(col, row, size, size))
        * Affine.scale(1 / scale, 1 / scale)
    )

    raw = src.read(
        1, window=Window(col, row, size, size)
    ).astype(np.float32)
    source_mask = src.read_masks(
        1, window=Window(col, row, size, size)
    ) > 0

    pred = dst.read(1)
    output_mask = dst.read_masks(1) > 0

    print("========== GEOSPATIAL VALIDATION ==========")
    print("Output dimensions:", dst.width, dst.height)
    print("Expected dimensions:", size * scale, size * scale)
    print("CRS matches:", dst.crs == src.crs)
    print("Transform matches:", dst.transform == expected_transform)
    print("Pixel scale factor:", scale)
    print("Output pixel size:", dst.transform.a, dst.transform.e)

    print("\n========== DATA INTEGRITY ==========")
    finite = np.isfinite(pred)
    print("Finite output fraction:", f"{finite.mean():.8f}")
    print("Valid mask fraction:", f"{output_mask.mean():.8f}")
    print("Mask contains invalid source pixels:",
          bool(np.any(output_mask & ~np.repeat(
              np.repeat(source_mask, scale, axis=0),
              scale, axis=1
          ))))
    print("Prediction min:", float(pred[output_mask].min()))
    print("Prediction max:", float(pred[output_mask].max()))
    print("Prediction mean:", float(pred[output_mask].mean()))
    print("Prediction std:", float(pred[output_mask].std()))

    if not np.all(finite[output_mask]):
        raise RuntimeError("Non-finite values found inside valid output.")
    if dst.width != size * scale or dst.height != size * scale:
        raise RuntimeError("Unexpected output dimensions.")
    if dst.crs != src.crs or dst.transform != expected_transform:
        raise RuntimeError("Geospatial alignment check failed.")

    print("\n========== TERRAIN GRADIENT DIAGNOSTICS ==========")
    valid = output_mask & finite
    dx = np.abs(np.diff(pred, axis=1))
    dy = np.abs(np.diff(pred, axis=0))
    vx = valid[:, 1:] & valid[:, :-1]
    vy = valid[1:, :] & valid[:-1, :]

    gx = dx[vx]
    gy = dy[vy]

    print("Horizontal gradient median:", float(np.median(gx)))
    print("Horizontal gradient p95:", float(np.percentile(gx, 95)))
    print("Vertical gradient median:", float(np.median(gy)))
    print("Vertical gradient p95:", float(np.percentile(gy, 95)))

    print("\n========== TILE-SEAM SCREENING ==========")
    seam_results = []

    # Input stride 128 pixels becomes 640 output pixels.
    for axis, gradient, valid_gradient in (
        ("vertical", dx, vx),
        ("horizontal", dy, vy),
    ):
        for position in range(640, 5120, 640):
            if axis == "vertical":
                seam_values = gradient[:, position - 1]
                seam_valid = valid_gradient[:, position - 1]
                control_values = np.concatenate([
                    gradient[:, position - 5:position - 1].ravel(),
                    gradient[:, position:position + 4].ravel()
                ])
                control_valid = np.concatenate([
                    valid_gradient[:, position - 5:position - 1].ravel(),
                    valid_gradient[:, position:position + 4].ravel()
                ])
            else:
                seam_values = gradient[position - 1, :]
                seam_valid = valid_gradient[position - 1, :]
                control_values = np.concatenate([
                    gradient[position - 5:position - 1, :].ravel(),
                    gradient[position:position + 4, :].ravel()
                ])
                control_valid = np.concatenate([
                    valid_gradient[position - 5:position - 1, :].ravel(),
                    valid_gradient[position:position + 4, :].ravel()
                ])

            seam_values = seam_values[seam_valid]
            control_values = control_values[control_valid]

            if seam_values.size and control_values.size:
                seam_median = float(np.median(seam_values))
                control_median = float(np.median(control_values))
                ratio = (
                    seam_median / control_median
                    if control_median > 0 else None
                )
                seam_results.append({
                    "axis": axis,
                    "position": position,
                    "seam_median": seam_median,
                    "nearby_control_median": control_median,
                    "median_ratio": ratio,
                })
                print(
                    f"{axis:10s} x/y={position:4d} | "
                    f"seam median={seam_median:.6f} | "
                    f"control median={control_median:.6f} | "
                    f"ratio={ratio}"
                )

    report = {
        "output": str(output),
        "geospatial_alignment_pass": (
            dst.crs == src.crs and dst.transform == expected_transform
        ),
        "dimensions_pass": (
            dst.width == size * scale and dst.height == size * scale
        ),
        "finite_valid_output_pass": bool(np.all(finite[output_mask])),
        "valid_fraction": float(output_mask.mean()),
        "prediction_range": [
            float(pred[output_mask].min()),
            float(pred[output_mask].max()),
        ],
        "horizontal_gradient_median": float(np.median(gx)),
        "vertical_gradient_median": float(np.median(gy)),
        "seam_screening": seam_results,
        "calibration": "UNVERIFIED_RAW_DN",
        "independent_elevation_accuracy_established": False,
    }

report_path = output_dir / "internal_quality_validation.json"
report_path.write_text(json.dumps(report, indent=2))

print("\n========== VALIDATION SUMMARY ==========")
print("Geospatial alignment:", report["geospatial_alignment_pass"])
print("Dimensions:", report["dimensions_pass"])
print("Finite valid output:", report["finite_valid_output_pass"])
print("Report:", report_path)
print("Elevation accuracy: NOT ESTABLISHED")
print("Calibration: UNVERIFIED_RAW_DN")
