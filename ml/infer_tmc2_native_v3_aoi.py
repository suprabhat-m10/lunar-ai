from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import rasterio
from rasterio.windows import Window
from affine import Affine
import torch

ROOT = Path.home() / "LUNAR AI"
ML_ROOT = Path.home() / "LunarAI-ML"

SOURCE = (
    Path.home()
    / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/20191125/"
      "ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)
TEST_MANIFEST = (
    ML_ROOT / "predictions/tmc2_native_v3/test/manifest.json"
)
MODEL_DIR = (
    ML_ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v3_training"
)
CHECKPOINT = MODEL_DIR / "epoch_30_model.pt"
NORMALIZATION = MODEL_DIR / "normalization.json"

OUTPUT_DIR = ML_ROOT / "predictions/tmc2_native_v3_aoi_test_pilot"
OUTPUT_TIF = OUTPUT_DIR / "tmc2_native_v3_test_aoi_5x_estimate.tif"

AOI_SIZE = 1024
INPUT_TILE = 256
STRIDE = 128
SCALE_FACTOR = 5
OUTPUT_SIZE = AOI_SIZE * SCALE_FACTOR


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    for path in (SOURCE, TEST_MANIFEST, CHECKPOINT, NORMALIZATION):
        if not path.exists():
            raise FileNotFoundError(path)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT_DIR}"
        )

    manifest = json.loads(TEST_MANIFEST.read_text())
    if not manifest.get("patches"):
        raise RuntimeError("Test manifest contains no patches.")

    anchor = manifest["patches"][0]

    # Manifest source_row/source_col identify the patch's top-left corner.
    # Position the AOI around the centre of that 256x256 test patch.
    anchor_center_row = int(anchor["source_row"]) + INPUT_TILE // 2
    anchor_center_col = int(anchor["source_col"]) + INPUT_TILE // 2

    v2 = load_module(
        "lunar_v2_aoi_inference",
        ROOT / "ml/train_tmc2_integrated_cnn_swin_esrgan_v2.py",
    )

    normalization = json.loads(NORMALIZATION.read_text())
    state = torch.load(
        CHECKPOINT, map_location="cpu", weights_only=False
    )

    if state.get("epoch") != 30:
        raise RuntimeError("Expected the v3 epoch-30 checkpoint.")
    if state.get("calibration") != "UNVERIFIED_RAW_DN":
        raise RuntimeError("Unexpected checkpoint calibration metadata.")

    scale = float(state["baseline_mapping"]["scale"])
    offset = float(state["baseline_mapping"]["offset"])

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model = v2.IntegratedTerrainSRv2(scale, offset).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()

    input_stats = normalization["input"]
    target_stats = normalization["target"]

    with rasterio.open(SOURCE) as src:
        row_start = max(0, anchor_center_row - AOI_SIZE // 2)
        col_start = max(0, anchor_center_col - AOI_SIZE // 2)

        row_start = min(row_start, src.height - AOI_SIZE)
        col_start = min(col_start, src.width - AOI_SIZE)

        if row_start < 0 or col_start < 0:
            raise RuntimeError("Source raster is smaller than the AOI.")

        source_window = Window(
            col_start, row_start, AOI_SIZE, AOI_SIZE
        )
        raw = src.read(1, window=source_window).astype(np.float32)
        source_mask = src.read_masks(1, window=source_window) > 0

        if src.nodata is not None:
            source_mask &= raw != src.nodata
        source_mask &= np.isfinite(raw)

        if raw.shape != (AOI_SIZE, AOI_SIZE):
            raise RuntimeError(f"Unexpected AOI shape: {raw.shape}")
        if not source_mask.any():
            raise RuntimeError("Selected AOI contains no valid source pixels.")

        source_crs = src.crs
        source_transform = src.window_transform(source_window)
        source_nodata = src.nodata

    print("========== AOI CONFIGURATION ==========")
    print("Anchor test patch:", anchor["source_file"])
    print("Anchor centre row:", anchor_center_row)
    print("Anchor centre col:", anchor_center_col)
    print("AOI source origin:", row_start, col_start)
    print("AOI source shape:", raw.shape)
    print("Valid source fraction:", f"{source_mask.mean():.6f}")
    print("Output shape:", (OUTPUT_SIZE, OUTPUT_SIZE))
    print("Tile size / stride:", INPUT_TILE, "/", STRIDE)
    print("Device:", device)
    print("Checkpoint:", CHECKPOINT)
    print("Calibration: UNVERIFIED_RAW_DN")

    # Positive raised-cosine weights avoid uncovered tile boundaries.
    one_d = np.hanning(INPUT_TILE * SCALE_FACTOR + 2)[1:-1]
    one_d = np.maximum(one_d, 0.05).astype(np.float32)
    tile_weights = np.outer(one_d, one_d)

    accumulator = np.zeros(
        (OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.float32
    )
    weight_sum = np.zeros_like(accumulator)

    starts = list(range(0, AOI_SIZE - INPUT_TILE + 1, STRIDE))
    jobs = [(r, c) for r in starts for c in starts]

    if len(starts) != 7 or len(jobs) != 49:
        raise RuntimeError(
            f"Unexpected tile layout: {len(starts)} starts, {len(jobs)} jobs"
        )

    with torch.inference_mode():
        for index, (r, c) in enumerate(jobs, 1):
            tile = raw[r:r + INPUT_TILE, c:c + INPUT_TILE]
            mask = source_mask[r:r + INPUT_TILE, c:c + INPUT_TILE]

            if tile.shape != (INPUT_TILE, INPUT_TILE):
                raise RuntimeError("Unexpected input tile dimensions.")

            x = (tile - input_stats["mean"]) / input_stats["std"]
            x[~mask] = 0.0

            tensor = torch.from_numpy(
                x[None, None].astype(np.float32)
            ).to(device)

            prediction = model(tensor)

            if prediction.shape != (
                1, 1,
                INPUT_TILE * SCALE_FACTOR,
                INPUT_TILE * SCALE_FACTOR,
            ):
                raise RuntimeError(
                    f"Unexpected model output: {tuple(prediction.shape)}"
                )

            prediction = (
                prediction[0, 0].float().cpu().numpy()
                * target_stats["std"] + target_stats["mean"]
            ).astype(np.float32)

            if not np.isfinite(prediction).all():
                raise RuntimeError(f"Non-finite prediction in tile {index}.")

            output_mask = np.repeat(
                np.repeat(mask, SCALE_FACTOR, axis=0),
                SCALE_FACTOR,
                axis=1,
            )

            y0 = r * SCALE_FACTOR
            x0 = c * SCALE_FACTOR
            y1 = y0 + INPUT_TILE * SCALE_FACTOR
            x1 = x0 + INPUT_TILE * SCALE_FACTOR

            weighted_mask = tile_weights * output_mask
            accumulator[y0:y1, x0:x1] += (
                prediction * weighted_mask
            )
            weight_sum[y0:y1, x0:x1] += weighted_mask

            if index == 1 or index % 7 == 0 or index == len(jobs):
                print(f"Processed {index}/{len(jobs)} tiles")

    valid_output = weight_sum > 0
    if not valid_output.any():
        raise RuntimeError("No valid output pixels after blending.")

    result = np.full(
        (OUTPUT_SIZE, OUTPUT_SIZE), -9999.0, dtype=np.float32
    )
    result[valid_output] = (
        accumulator[valid_output] / weight_sum[valid_output]
    )

    if not np.isfinite(result[valid_output]).all():
        raise RuntimeError("Non-finite values in blended output.")

    output_transform = (
        source_transform * Affine.scale(
            1.0 / SCALE_FACTOR, 1.0 / SCALE_FACTOR
        )
    )

    OUTPUT_DIR.mkdir(parents=True)

    profile = {
        "driver": "GTiff",
        "height": OUTPUT_SIZE,
        "width": OUTPUT_SIZE,
        "count": 1,
        "dtype": "float32",
        "crs": source_crs,
        "transform": output_transform,
        "nodata": -9999.0,
        "compress": "deflate",
        "predictor": 3,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(OUTPUT_TIF, "w", **profile) as dst:
        dst.write(result, 1)
        dst.write_mask(valid_output.astype(np.uint8) * 255)
        dst.update_tags(
            MODEL="Integrated CNN-Swin-ESRGAN v3",
            CHECKPOINT=str(CHECKPOINT),
            CHECKPOINT_EPOCH="30",
            CALIBRATION="UNVERIFIED_RAW_DN",
            OUTPUT_GRID="5x estimated grid",
            OUTPUT_UNITS=(
                "BOOSTIMPCT1 reference numerical scale; "
                "not certified metres"
            ),
            ONE_METRE_GROUND_TRUTH="FALSE",
            INSTRUMENT_PSF_MODELLED="FALSE",
            MOSAIC_METHOD="Raised-cosine weighted overlapping tile blend",
            SOURCE_DEM=str(SOURCE),
            SOURCE_AOI_ROW=str(row_start),
            SOURCE_AOI_COL=str(col_start),
            SOURCE_AOI_SIZE=str(AOI_SIZE),
            INPUT_TILE_SIZE=str(INPUT_TILE),
            INPUT_TILE_STRIDE=str(STRIDE),
            TILE_COUNT=str(len(jobs)),
        )

    pilot_manifest = {
        "model": "Integrated CNN-Swin-ESRGAN v3",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": 30,
        "source_dem": str(SOURCE),
        "anchor_test_patch": anchor["source_file"],
        "anchor_test_patch_center": {
            "row": anchor_center_row,
            "col": anchor_center_col,
            "longitude": anchor.get("center_longitude"),
            "latitude": anchor.get("center_latitude"),
        },
        "source_aoi": {
            "row_start": row_start,
            "col_start": col_start,
            "height": AOI_SIZE,
            "width": AOI_SIZE,
            "valid_fraction": float(source_mask.mean()),
        },
        "inference": {
            "tile_size": INPUT_TILE,
            "stride": STRIDE,
            "tile_count": len(jobs),
            "scale_factor": SCALE_FACTOR,
            "blending": "raised-cosine weighted overlap",
        },
        "output": {
            "file": str(OUTPUT_TIF),
            "height": OUTPUT_SIZE,
            "width": OUTPUT_SIZE,
            "valid_pixels": int(valid_output.sum()),
            "valid_fraction": float(valid_output.mean()),
            "prediction_min": float(result[valid_output].min()),
            "prediction_max": float(result[valid_output].max()),
            "transform": list(output_transform)[:6],
        },
        "calibration": "UNVERIFIED_RAW_DN",
        "output_units": (
            "BOOSTIMPCT1 reference numerical scale; not certified metres"
        ),
        "one_metre_ground_truth": False,
        "instrument_psf_modelled": False,
        "uncertainty_map_generated": False,
        "accuracy_claim": False,
    }

    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(pilot_manifest, indent=2)
    )

    # Reopen the GeoTIFF and verify its written dimensions and georeferencing.
    with rasterio.open(OUTPUT_TIF) as check:
        if (check.height, check.width) != (OUTPUT_SIZE, OUTPUT_SIZE):
            raise RuntimeError("Output dimensions failed verification.")
        if check.crs != source_crs:
            raise RuntimeError("Output CRS changed unexpectedly.")
        if check.transform != output_transform:
            raise RuntimeError("Output transform failed verification.")
        if check.count != 1 or check.dtypes[0] != "float32":
            raise RuntimeError("Output raster format failed verification.")

    print("\n========== AOI PILOT COMPLETE ==========")
    print("Tiles:", len(jobs))
    print("Output:", OUTPUT_TIF)
    print("Dimensions:", OUTPUT_SIZE, "x", OUTPUT_SIZE)
    print("Valid output fraction:", f"{valid_output.mean():.6f}")
    print(
        "Prediction range:",
        f"{result[valid_output].min():.3f}",
        "to",
        f"{result[valid_output].max():.3f}",
    )
    print("GeoTIFF dimensions, CRS and transform: VERIFIED")
    print("Calibration: UNVERIFIED_RAW_DN")
    print("This is a continuous AOI estimate, not 1m accuracy validation.")


if __name__ == "__main__":
    main()
