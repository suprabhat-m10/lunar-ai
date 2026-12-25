from pathlib import Path
import json
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import xy
from rasterio.warp import reproject, Resampling
from affine import Affine

P5 = Path.home() / (
    "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/"
    "20191125/ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)
OUT = Path.home() / "LunarAI-ML/data/tmc2_25m_to_5m_5x_v1"

PATCH = 250
STRIDE = 512
SCALE = 5
MAX_PER_SPLIT = 200
MIN_VALID = 0.995
SEED = 20261225
BOUNDARY_BUFFER = 0.022

SPLITS = {
    "train": (1.0, 18.0),
    "validation": (18.0, 23.0),
    "test": (23.0, 27.0),
}


def main():
    if not P5.exists():
        raise FileNotFoundError(f"TMC-2 5m raster missing: {P5}")

    rng = np.random.default_rng(SEED)

    with rasterio.open(P5) as hr:
        if hr.nodata is None:
            raise ValueError("5m raster has no NoData value.")

        print("Source:", P5)
        print("Dimensions:", hr.width, "x", hr.height)
        print("CRS:", hr.crs)
        print("NoData:", hr.nodata)
        print("Scale:", hr.scales, "Offset:", hr.offsets)
        print("Units:", hr.units)

        candidates = {name: [] for name in SPLITS}

        for row in range(0, hr.height - PATCH + 1, STRIDE):
            for col in range(0, hr.width - PATCH + 1, STRIDE):
                lon, lat = xy(
                    hr.transform,
                    row + PATCH // 2,
                    col + PATCH // 2,
                    offset="center",
                )

                for name, (low, high) in SPLITS.items():
                    if low + BOUNDARY_BUFFER <= lat < high - BOUNDARY_BUFFER:
                        candidates[name].append(
                            (row, col, float(lon), float(lat))
                        )
                        break

        selected = {}
        for name, items in candidates.items():
            count = min(MAX_PER_SPLIT, len(items))
            indices = rng.choice(len(items), size=count, replace=False)
            selected[name] = [items[int(i)] for i in indices]

        print("\n========== GEOGRAPHIC SAMPLING ==========")
        for name in SPLITS:
            print(
                f"{name}: {len(selected[name])} selected / "
                f"{len(candidates[name])} candidates"
            )

        counts = {name: 0 for name in SPLITS}
        manifest = []

        for name in SPLITS:
            (OUT / name).mkdir(parents=True, exist_ok=True)

        for split, items in selected.items():
            for row, col, lon, lat in items:
                window = Window(col, row, PATCH, PATCH)
                transform_hr = hr.window_transform(window)

                target = hr.read(1, window=window, masked=True)
                target_mask = ~np.ma.getmaskarray(target)

                if target_mask.mean() < MIN_VALID:
                    continue

                # Convert only for resampling; preserve original DN values.
                target_float = target.astype(np.float32).filled(np.nan)

                # Anti-aliased 5x reduction: 250x250 -> 50x50.
                source = np.full(
                    (PATCH // SCALE, PATCH // SCALE),
                    np.nan,
                    dtype=np.float32,
                )
                transform_lr = transform_hr * Affine.scale(SCALE, SCALE)

                reproject(
                    source=target_float,
                    destination=source,
                    src_transform=transform_hr,
                    src_crs=hr.crs,
                    src_nodata=np.nan,
                    dst_transform=transform_lr,
                    dst_crs=hr.crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.average,
                )

                source_mask = np.isfinite(source)

                if source_mask.mean() < MIN_VALID:
                    continue

                target_values = target.filled(0).astype(np.int16)
                source_values = np.where(
                    source_mask, source, 0.0
                ).astype(np.float32)

                filename = f"patch_{counts[split]:04d}.npz"
                destination = OUT / split / filename

                np.savez_compressed(
                    destination,
                    input_25m=source_values,
                    target_5m=target_values,
                    input_mask=source_mask.astype(np.uint8),
                    target_mask=target_mask.astype(np.uint8),
                )

                manifest.append({
                    "file": f"{split}/{filename}",
                    "split": split,
                    "longitude": lon,
                    "latitude": lat,
                    "source_row_5m": row,
                    "source_col_5m": col,
                    "input_shape": [50, 50],
                    "target_shape": [250, 250],
                    "scale_factor": SCALE,
                    "input_resolution_label": "25m nominal synthetic",
                    "target_resolution_label": "5m nominal source",
                    "degradation": "area_average_5x",
                    "calibration": "UNVERIFIED_RAW_DN",
                    "input_valid_fraction": float(source_mask.mean()),
                    "target_valid_fraction": float(target_mask.mean()),
                })

                counts[split] += 1

            print(f"{split}: saved {counts[split]} patches")

    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps({
        "dataset": "TMC-2 synthetic 25m to 5m 5x pairs",
        "calibration": "UNVERIFIED_RAW_DN",
        "patch_size_target": PATCH,
        "patch_size_input": PATCH // SCALE,
        "scale_factor": SCALE,
        "stride_target_pixels": STRIDE,
        "minimum_valid_fraction": MIN_VALID,
        "random_seed": SEED,
        "spatial_splits_latitude": SPLITS,
        "boundary_buffer_degrees": BOUNDARY_BUFFER,
        "degradation": "area_average_5x",
        "candidate_counts": {
            key: len(value) for key, value in candidates.items()
        },
        "saved_counts": counts,
        "patches": manifest,
    }, indent=2))

    print("\n========== DATASET SUMMARY ==========")
    print(json.dumps(counts, indent=2))
    print("Total patches:", sum(counts.values()))
    print("Manifest:", manifest_path)
    print("Dataset generation complete.")


if __name__ == "__main__":
    main()
