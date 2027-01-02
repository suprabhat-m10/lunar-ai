from pathlib import Path
import json
import math
import time
import shutil

import numpy as np
import rasterio
from rasterio.windows import Window
from affine import Affine
import torch

import train_tmc2_integrated_cnn_swin_esrgan_v2 as v2


ROOT = Path.home() / "LunarAI-ML"

SOURCE = (
    Path.home()
    / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/"
      "20191125/ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)

MANIFEST = ROOT / "predictions/tmc2_native_v3/test/manifest.json"

CHECKPOINT = (
    ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v5_multisite/"
    "best_validation_model.pt"
)

OUTPUT_DIR = ROOT / "outputs/tmc2_native_aoi_v5_4096"
OUTPUT_TIF = OUTPUT_DIR / "tmc2_native_aoi_v5_4096_5x_estimate.tif"

AOI_SIZE = 4096
TILE = 256
HALO = 32
UPSCALE = 5
CORE = TILE - 2 * HALO

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


def load_model():
    checkpoint = torch.load(
        CHECKPOINT, map_location="cpu", weights_only=False
    )

    if not (1 <= checkpoint["epoch"] <= 30):
        raise RuntimeError("Unexpected V5 checkpoint epoch.")

    if checkpoint["calibration"] != "UNVERIFIED_RAW_DN":
        raise RuntimeError("Unexpected calibration declaration.")

    if checkpoint["output_grid"] != "5x estimated grid":
        raise RuntimeError("Unexpected output-grid declaration.")

    if checkpoint["uncertainty_head"] is not False:
        raise RuntimeError("Unexpected uncertainty-head configuration.")

    normalization = checkpoint["normalization"]
    mapping = checkpoint["baseline_mapping"]
    epoch = int(checkpoint["epoch"])

    model = v2.IntegratedTerrainSRv2(
        mapping["scale"], mapping["offset"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )
    model.eval()

    print("Checkpoint:", CHECKPOINT)
    print("Selected best-validation epoch:", epoch)
    print("Device:", DEVICE)
    print("Calibration:", checkpoint["calibration"])

    del checkpoint
    return model, normalization, mapping, epoch


def read_tile(src, row, col, normalization):
    nodata = src.nodata
    window = Window(
        col - HALO,
        row - HALO,
        TILE,
        TILE,
    )

    raw = src.read(
        1,
        window=window,
    ).astype(np.float32)

    valid = src.read_masks(
        1,
        window=window,
    ) > 0

    valid &= np.isfinite(raw)
    if nodata is not None:
        valid &= raw != nodata

    mean = float(normalization["input"]["mean"])
    std = float(normalization["input"]["std"])

    if not np.isfinite(std) or std <= 0:
        raise RuntimeError(
            "Invalid V5 input normalization standard deviation."
        )

    raw[~valid] = mean
    normalized = ((raw - mean) / std).astype(np.float32)

    return normalized, valid

def predict_core(model, normalized, normalization, core_height, core_width):
    tensor = torch.from_numpy(
        normalized[None, None]
    ).to(DEVICE)

    with torch.inference_mode():
        result = model(tensor)

    expected = (1, 1, TILE * UPSCALE, TILE * UPSCALE)
    if tuple(result.shape) != expected:
        raise RuntimeError(
            f"Unexpected model output: {tuple(result.shape)}"
        )

    prediction = result[0, 0].float().cpu().numpy()

    del tensor, result

    if not np.isfinite(prediction).all():
        raise RuntimeError("Model generated non-finite predictions.")

    target_mean = float(normalization["target"]["mean"])
    target_std = float(normalization["target"]["std"])

    prediction = (
        prediction * target_std + target_mean
    ).astype(np.float32)

    y0 = HALO * UPSCALE
    x0 = HALO * UPSCALE
    y1 = y0 + core_height * UPSCALE
    x1 = x0 + core_width * UPSCALE

    return prediction[y0:y1, x0:x1]


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    for path in (SOURCE, MANIFEST, CHECKPOINT):
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUTPUT_DIR.exists() and not args.preflight_only:
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT_DIR}"
        )

    print("========== LOAD V5 MODEL ==========")
    model, normalization, mapping, epoch = load_model()

    manifest = json.loads(MANIFEST.read_text())
    patches = manifest.get("patches", [])

    if not patches:
        raise RuntimeError("Test manifest contains no patches.")

    anchor = patches[0]
    anchor_center_row = int(anchor["source_row"]) + 128
    anchor_center_col = int(anchor["source_col"]) + 128

    with rasterio.open(SOURCE) as src:
        if src.width < AOI_SIZE or src.height < AOI_SIZE:
            raise RuntimeError("Source raster is smaller than selected AOI.")

        row_start = max(0, anchor_center_row - AOI_SIZE // 2)
        col_start = max(0, anchor_center_col - AOI_SIZE // 2)

        row_start = min(row_start, src.height - AOI_SIZE)
        col_start = min(col_start, src.width - AOI_SIZE)

        source_window = Window(
            col_start, row_start, AOI_SIZE, AOI_SIZE
        )

        source_mask = src.read_masks(
            1, window=source_window
        ) > 0

        print("\n========== V5 NATIVE AOI ==========")
        print("Anchor patch:", anchor.get("source_file"))
        print("Anchor center:", anchor_center_row, anchor_center_col)
        print("AOI origin:", row_start, col_start)
        print("Source AOI:", AOI_SIZE, "x", AOI_SIZE)
        print("Source valid fraction:", f"{source_mask.mean():.6f}")
        print("Output dimensions:", AOI_SIZE * UPSCALE, "x", AOI_SIZE * UPSCALE)
        print("Tile / halo / core:", TILE, "/", HALO, "/", CORE)

        if not source_mask.any():
            raise RuntimeError("Selected AOI contains no valid source pixels.")

        output_size = AOI_SIZE * UPSCALE
        output_bytes = output_size * output_size * 4
        free_bytes = shutil.disk_usage(ROOT).free
        estimated_compressed = output_bytes / 2.0
        reserve_bytes = 5 * 1024**3

        print("Uncompressed output estimate (GiB):",
              round(output_bytes / 1024**3, 2))
        print("Conservative compressed estimate (GiB):",
              round(estimated_compressed / 1024**3, 2))
        print("Available disk space (GiB):",
              round(free_bytes / 1024**3, 2))

        if free_bytes < estimated_compressed * 1.10 + reserve_bytes:
            raise RuntimeError(
                "Insufficient disk space for AOI output and safety reserve."
            )

        preflight_row = row_start + 20 * CORE
        preflight_col = col_start + 20 * CORE

        first_normalized, first_valid = read_tile(
            src, preflight_row, preflight_col, normalization
        )
        first_prediction = predict_core(
            model, first_normalized, normalization, CORE, CORE
        )

        if int(first_valid.sum()) == 0:
            raise RuntimeError("Preflight tile contains no valid source pixels.")

        if first_prediction.shape != (CORE * UPSCALE, CORE * UPSCALE):
            raise RuntimeError(
                f"Unexpected first core shape: {first_prediction.shape}"
            )

        print("Preflight source origin:", preflight_row, preflight_col)
        print("Preflight input shape:", first_normalized.shape)
        print("Preflight valid pixels:", int(first_valid.sum()))
        print("Preflight output core:", first_prediction.shape)
        print("Preflight prediction range:",
              float(first_prediction.min()),
              "to", float(first_prediction.max()))

        if args.preflight_only:
            print("\nV5 AOI PREFLIGHT: PASS")
            return

        OUTPUT_DIR.mkdir(parents=True)

        output_transform = src.window_transform(source_window) * Affine.scale(
            1 / UPSCALE, 1 / UPSCALE
        )

        profile = {
            "driver": "GTiff",
            "height": output_size,
            "width": output_size,
            "count": 1,
            "dtype": "float32",
            "crs": src.crs,
            "transform": output_transform,
            "nodata": -9999.0,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "predictor": 3,
            "BIGTIFF": "IF_SAFER",
        }

        total_x = math.ceil(AOI_SIZE / CORE)
        total_y = math.ceil(AOI_SIZE / CORE)
        total_tiles = total_x * total_y
        completed = 0
        valid_pixels = 0
        prediction_min = float("inf")
        prediction_max = float("-inf")
        prediction_sum = 0.0
        started = time.time()

        metadata = {
            "model": "integrated_cnn_swin_esrgan_v5_multisite",
            "checkpoint": str(CHECKPOINT),
            "checkpoint_epoch": epoch,
            "source": str(SOURCE),
            "anchor_test_patch": anchor.get("source_file"),
            "source_aoi": {
                "row_start": row_start,
                "col_start": col_start,
                "height": AOI_SIZE,
                "width": AOI_SIZE,
            },
            "output_dimensions": [output_size, output_size],
            "output_grid": "5x estimated grid",
            "tile_size": TILE,
            "context_halo": HALO,
            "output_core": CORE,
            "tile_count": total_tiles,
            "calibration": "UNVERIFIED_RAW_DN",
            "normalization": normalization,
            "baseline_mapping": mapping,
            "one_metre_ground_truth": False,
            "instrument_psf_modelled": False,
            "uncertainty_head": False,
            "spatial_resolution_claim":
                "1m-spaced estimated grid; true 1m resolution not established",
            "absolute_elevation_accuracy_claimed": False,
            "accuracy_claim": False,
            "georeferencing":
                "source window affine transform scaled by 1/5",
        }

        print("\n========== V5 AOI INFERENCE ==========")
        print("Total tiles:", total_tiles)
        print("Output:", OUTPUT_TIF)

        with rasterio.open(OUTPUT_TIF, "w", **profile) as dst:
            for y in range(0, AOI_SIZE, CORE):
                for x in range(0, AOI_SIZE, CORE):
                    core_h = min(CORE, AOI_SIZE - y)
                    core_w = min(CORE, AOI_SIZE - x)

                    normalized, valid = read_tile(
                        src,
                        row_start + y,
                        col_start + x,
                        normalization,
                    )

                    prediction = predict_core(
                        model, normalized, normalization,
                        core_h, core_w
                    )

                    core_valid = valid[
                        HALO:HALO + core_h,
                        HALO:HALO + core_w,
                    ]

                    output_mask = np.repeat(
                        np.repeat(core_valid, UPSCALE, axis=0),
                        UPSCALE,
                        axis=1,
                    )

                    prediction[~output_mask] = -9999.0

                    out_window = Window(
                        x * UPSCALE,
                        y * UPSCALE,
                        core_w * UPSCALE,
                        core_h * UPSCALE,
                    )

                    dst.write(
                        prediction, 1, window=out_window
                    )
                    dst.write_mask(
                        output_mask.astype(np.uint8) * 255,
                        window=out_window,
                    )

                    if output_mask.any():
                        values = prediction[output_mask]
                        valid_pixels += int(values.size)
                        prediction_min = min(
                            prediction_min, float(values.min())
                        )
                        prediction_max = max(
                            prediction_max, float(values.max())
                        )
                        prediction_sum += float(
                            values.sum(dtype=np.float64)
                        )

                    completed += 1

                    if completed == 1 or completed % 25 == 0 or completed == total_tiles:
                        elapsed = time.time() - started
                        print(
                            f"Completed {completed}/{total_tiles} "
                            f"({completed / total_tiles * 100:.1f}%) "
                            f"| {elapsed / 60:.1f} min",
                            flush=True,
                        )

                    del normalized, valid, prediction, output_mask

            dst.update_tags(
                MODEL="Integrated CNN-Swin-ESRGAN V5 multisite",
                CHECKPOINT=str(CHECKPOINT),
                CHECKPOINT_EPOCH=str(epoch),
                CALIBRATION="UNVERIFIED_RAW_DN",
                OUTPUT_GRID="5x estimated grid",
                ONE_METRE_GROUND_TRUTH="FALSE",
                INSTRUMENT_PSF_MODELLED="FALSE",
                SOURCE_DEM=str(SOURCE),
                SOURCE_AOI_ROW=str(row_start),
                SOURCE_AOI_COL=str(col_start),
                SOURCE_AOI_SIZE=str(AOI_SIZE),
                TILE_SIZE=str(TILE),
                CONTEXT_HALO=str(HALO),
                OUTPUT_CORE=str(CORE),
            )

    if valid_pixels == 0:
        raise RuntimeError("No valid output pixels were generated.")

    prediction_mean = prediction_sum / valid_pixels

    metadata["output"] = {
        "file": str(OUTPUT_TIF),
        "valid_pixels": valid_pixels,
        "valid_fraction": valid_pixels / (output_size * output_size),
        "prediction_min": prediction_min,
        "prediction_max": prediction_max,
        "prediction_mean": prediction_mean,
        "transform": list(output_transform)[:6],
    }

    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    with rasterio.open(OUTPUT_TIF) as check:
        if (check.height, check.width) != (output_size, output_size):
            raise RuntimeError("Output dimensions failed verification.")
        if check.crs != src.crs:
            raise RuntimeError("Output CRS failed verification.")
        if check.transform != output_transform:
            raise RuntimeError("Output transform failed verification.")
        if check.dtypes[0] != "float32":
            raise RuntimeError("Output dtype failed verification.")

    print("\n========== V5 AOI INFERENCE COMPLETE ==========")
    print("Tiles:", total_tiles)
    print("Output:", OUTPUT_TIF)
    print("Metadata:", OUTPUT_DIR / "metadata.json")
    print("Valid output fraction:",
          f"{valid_pixels / (output_size * output_size):.6f}")
    print("Prediction range:", prediction_min, "to", prediction_max)
    print("Prediction mean:", prediction_mean)
    print("GeoTIFF dimensions, CRS and transform: VERIFIED")
    print("Scientific status: unvalidated 5x estimated grid")


if __name__ == "__main__":
    main()
