from pathlib import Path
import argparse
import json
import math
import time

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
CHECKPOINT = (
    ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v5_multisite/"
    "best_validation_model.pt"
)
OUTPUT_DIR = ROOT / "outputs/tmc2_native_5m_to_1m_v5"
OUTPUT_TIF = OUTPUT_DIR / "tmc2_native_estimated_5x_v5.tif"
PROGRESS = OUTPUT_DIR / "progress.json"

UPSCALE = 5
TILE = 256
HALO = 32
CORE = TILE - 2 * HALO
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def read_tile(src, x, y):
    nodata = src.nodata
    raw = src.read(
        1,
        window=Window(x - HALO, y - HALO, TILE, TILE),
        boundless=True,
        fill_value=nodata if nodata is not None else 0,
    ).astype(np.float32)

    valid = np.isfinite(raw)
    if nodata is not None:
        valid &= raw != nodata

    mean = NORMALIZATION["input"]["mean"]
    std = NORMALIZATION["input"]["std"]

    raw[~valid] = mean
    normalized = (raw - mean) / std

    return normalized.astype(np.float32), valid


def predict(model, normalized):
    tensor = torch.from_numpy(normalized[None, None]).to(DEVICE)
    with torch.inference_mode():
        result = model(tensor)
    prediction = result[0, 0].detach().cpu().numpy()
    del tensor, result
    return prediction


def main():
    global NORMALIZATION

    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    print("========== LOAD CHECKPOINT ==========")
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

    checkpoint_epoch = checkpoint["epoch"]
    NORMALIZATION = checkpoint["normalization"]
    mapping = checkpoint["baseline_mapping"]

    model = v2.IntegratedTerrainSRv2(
        mapping["scale"], mapping["offset"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    print("Checkpoint:", CHECKPOINT)
    print("Selected best-validation epoch:", checkpoint["epoch"])
    print("Device:", DEVICE)
    print("Calibration:", checkpoint["calibration"])

    del checkpoint

    print("\n========== SOURCE RASTER ==========")
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    with rasterio.open(SOURCE) as src:
        width, height = src.width, src.height
        output_width = width * UPSCALE
        output_height = height * UPSCALE

        output_bytes = output_width * output_height * 4
        free_bytes = __import__("shutil").disk_usage(
            ROOT.parent
        ).free
        conservative_compression_ratio = 2.0
        estimated_compressed_bytes = output_bytes / conservative_compression_ratio
        required_reserve_bytes = 12 * 1024**3

        print("Source dimensions:", width, height)
        print("Source CRS:", src.crs)
        print("Source transform:", src.transform)
        print("Source NoData:", src.nodata)
        print("Output dimensions:", output_width, output_height)
        print("Estimated uncompressed float32 size (GB):",
              round(output_bytes / 1e9, 2))
        print("Available disk space (GB):",
              round(free_bytes / 1e9, 2))
        print("Planning compression ratio:", conservative_compression_ratio)
        print("Conservative compressed estimate (GB):",
              round(estimated_compressed_bytes / 1e9, 2))
        print("Required free-space reserve (GB):",
              round(required_reserve_bytes / 1e9, 2))
        if free_bytes < estimated_compressed_bytes * 1.10 + required_reserve_bytes:
            raise RuntimeError(
                "Insufficient disk space for conservative compressed "
                "estimate plus required reserve."
            )

        if args.preflight_only:
            normalized, valid = read_tile(src, 2496, 8064)
            prediction = predict(model, normalized)

            expected = (TILE * UPSCALE, TILE * UPSCALE)
            if prediction.shape != expected:
                raise RuntimeError(
                    f"Unexpected prediction shape: {prediction.shape}"
                )
            if not np.isfinite(prediction).all():
                raise RuntimeError("Non-finite model prediction.")

            print("Test input:", normalized.shape)
            print("Test prediction:", prediction.shape)
            print("Valid source pixels in test tile:", int(valid.sum()))
            print("Preflight: PASS")
            return

        if OUTPUT_DIR.exists():
            raise FileExistsError(
                f"Output directory already exists: {OUTPUT_DIR}"
            )

        OUTPUT_DIR.mkdir(parents=True)

        transform = src.transform * Affine.scale(
            1 / UPSCALE, 1 / UPSCALE
        )

        profile = {
            "driver": "GTiff",
            "width": output_width,
            "height": output_height,
            "count": 1,
            "dtype": "float32",
            "crs": src.crs,
            "transform": transform,
            "nodata": float("nan"),
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "zstd",
            "predictor": 3,
            "zstd_level": 9,
            "BIGTIFF": "YES",
        }

        total_x = math.ceil(width / CORE)
        total_y = math.ceil(height / CORE)
        total_tiles = total_x * total_y
        completed = 0
        start_time = time.time()

        metadata = {
            "model": "integrated_cnn_swin_esrgan_v5_multisite",
            "checkpoint_epoch": checkpoint_epoch,
            "checkpoint": str(CHECKPOINT),
            "source": str(SOURCE),
            "source_dimensions": [height, width],
            "output_dimensions": [output_height, output_width],
            "output_grid": "5x estimated grid",
            "tile_size": TILE,
            "context_halo": HALO,
            "output_core": CORE,
            "calibration": "UNVERIFIED_RAW_DN",
            "prediction_units": "normalized terrain-shape units denormalized using training-target statistics",
            "absolute_elevation_accuracy_claimed": False,
            "one_metre_ground_truth": False,
            "instrument_psf_modelled": False,
            "uncertainty_head": False,
            "spatial_resolution_claim": "1m-spaced estimated grid; true 1m resolution not established",
            "normalization": NORMALIZATION,
            "baseline_mapping": mapping,
            "georeferencing": "source affine transform scaled by 1/5",
            "compression": "ZSTD level 9, Float32 predictor 3",
            "storage_estimate": "2:1 conservative planning ratio; actual size may differ",
            "tiling": "non-overlapping 192x192 output cores with 32-pixel input context halo",
        }

        print("\n========== FULL NATIVE INFERENCE ==========")
        print("Tiles:", total_tiles)
        print("Output:", OUTPUT_TIF)

        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(OUTPUT_TIF, "w", **profile) as dst:
                dst.update_tags(
                    MODEL=metadata["model"],
                    CHECKPOINT_EPOCH=str(checkpoint_epoch),
                    CALIBRATION="UNVERIFIED_RAW_DN",
                    OUTPUT_GRID="5x estimated grid",
                    ABSOLUTE_ELEVATION_ACCURACY="NOT ESTABLISHED",
                    ONE_METRE_GROUND_TRUTH="FALSE",
                )

                for y in range(0, height, CORE):
                    for x in range(0, width, CORE):
                        normalized, valid = read_tile(src, x, y)
                        prediction = predict(model, normalized)

                        core_h = min(CORE, height - y)
                        core_w = min(CORE, width - x)

                        y0 = HALO * UPSCALE
                        x0 = HALO * UPSCALE
                        y1 = (HALO + core_h) * UPSCALE
                        x1 = (HALO + core_w) * UPSCALE

                        core_prediction = prediction[y0:y1, x0:x1]

                        core_valid = valid[
                            HALO:HALO + core_h,
                            HALO:HALO + core_w,
                        ]

                        output_mask = np.repeat(
                            np.repeat(core_valid, UPSCALE, axis=0),
                            UPSCALE,
                            axis=1,
                        )

                        target_mean = NORMALIZATION["target"]["mean"]
                        target_std = NORMALIZATION["target"]["std"]

                        output = (
                            core_prediction * target_std + target_mean
                        ).astype(np.float32)

                        output[~output_mask] = np.nan

                        out_window = Window(
                            x * UPSCALE,
                            y * UPSCALE,
                            core_w * UPSCALE,
                            core_h * UPSCALE,
                        )

                        dst.write(output, 1, window=out_window)
                        dst.write_mask(
                            output_mask.astype(np.uint8) * 255,
                            window=out_window,
                        )

                        completed += 1

                        if completed % 100 == 0 or completed == total_tiles:
                            elapsed = time.time() - start_time
                            status = {
                                "completed_tiles": completed,
                                "total_tiles": total_tiles,
                                "elapsed_seconds": round(elapsed, 1),
                                "percent": round(
                                    completed / total_tiles * 100, 2
                                ),
                            }
                            PROGRESS.write_text(
                                json.dumps(status, indent=2)
                            )
                            print(
                                f"Completed {completed}/{total_tiles} "
                                f"({status['percent']}%) | "
                                f"{elapsed / 60:.1f} min",
                                flush=True,
                            )

                        del normalized, valid, prediction
                        del core_prediction, core_valid
                        del output_mask, output

        (OUTPUT_DIR / "metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )

    print("\n========== NATIVE INFERENCE COMPLETE ==========")
    print("Output:", OUTPUT_TIF)
    print("Metadata:", OUTPUT_DIR / "metadata.json")


if __name__ == "__main__":
    main()
