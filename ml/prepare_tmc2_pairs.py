from pathlib import Path
import json
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import xy
from rasterio.warp import reproject, Resampling
from affine import Affine

P5 = Path.home() / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/20191125/ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
P10 = Path("/tmp/lunar-isro-catalogue/tmc2_20191125/data/derived/20191125/ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif")
OUT = Path.home() / "LunarAI-ML/data/tmc2_10m_to_5m_v1"

PATCH = 256
STRIDE = 512
MAX_PER_SPLIT = 200
MIN_VALID = 0.995
SEED = 20261225

SPLITS = {
    "train": (1.0, 18.0),
    "validation": (18.0, 23.0),
    "test": (23.0, 27.0),
}

def main():
    if not P5.exists() or not P10.exists():
        raise FileNotFoundError("One or both TMC-2 source TIFFs are missing.")

    rng = np.random.default_rng(SEED)

    with rasterio.open(P5) as hr, rasterio.open(P10) as lr:
        if hr.crs != lr.crs:
            raise ValueError("Source CRS mismatch.")
        if hr.nodata is None or lr.nodata is None:
            raise ValueError("Missing NoData metadata.")

        # Collect candidate windows across the entire geographic extent.
        candidates = {name: [] for name in SPLITS}

        for row in range(0, hr.height - PATCH + 1, STRIDE):
            for col in range(0, hr.width - PATCH + 1, STRIDE):
                lon, lat = xy(
                    hr.transform,
                    row + PATCH // 2,
                    col + PATCH // 2,
                    offset="center"
                )

                # Keep patch footprints away from split boundaries.
                boundary_buffer = 0.022
                for name, (low, high) in SPLITS.items():
                    if low + boundary_buffer <= lat < high - boundary_buffer:
                        candidates[name].append((row, col, float(lon), float(lat)))
                        break

        selected = {}
        for name, items in candidates.items():
            if not items:
                selected[name] = []
                continue

            count = min(MAX_PER_SPLIT, len(items))
            indices = rng.choice(len(items), size=count, replace=False)
            selected[name] = [items[int(i)] for i in indices]

        print("========== GEOGRAPHIC SAMPLING ==========")
        for name in SPLITS:
            print(f"{name}: {len(selected[name])} selected / {len(candidates[name])} candidates")

        counts = {name: 0 for name in SPLITS}
        manifest = []

        for split in SPLITS:
            (OUT / split).mkdir(parents=True, exist_ok=True)

        for split, items in selected.items():
            for row, col, lon, lat in items:
                window = Window(col, row, PATCH, PATCH)
                transform_hr = hr.window_transform(window)

                target = hr.read(1, window=window, masked=True)
                target_mask = ~np.ma.getmaskarray(target)

                if target_mask.mean() < MIN_VALID:
                    continue

                # Same geographic footprint, at twice the pixel spacing.
                transform_lr = transform_hr * Affine.scale(2, 2)
                source = np.full((PATCH // 2, PATCH // 2), np.nan, dtype=np.float32)

                reproject(
                    source=rasterio.band(lr, 1),
                    destination=source,
                    src_transform=lr.transform,
                    src_crs=lr.crs,
                    src_nodata=lr.nodata,
                    dst_transform=transform_lr,
                    dst_crs=hr.crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )

                source_mask = np.isfinite(source)
                if source_mask.mean() < MIN_VALID:
                    continue

                target_values = target.filled(0).astype(np.int16)
                source_values = np.where(source_mask, source, 0).astype(np.float32)

                filename = f"patch_{counts[split]:04d}.npz"
                destination = OUT / split / filename

                np.savez_compressed(
                    destination,
                    input_10m=source_values,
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
                    "input_shape": [128, 128],
                    "target_shape": [256, 256],
                    "input_resolution_label": "10m nominal",
                    "target_resolution_label": "5m nominal",
                    "calibration": "UNVERIFIED_RAW_DN",
                    "input_valid_fraction": float(source_mask.mean()),
                    "target_valid_fraction": float(target_mask.mean()),
                })

                counts[split] += 1

            print(f"{split}: saved {counts[split]} patches")

    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps({
        "dataset": "TMC-2 10m to 5m auxiliary pairs",
        "calibration": "UNVERIFIED_RAW_DN",
        "patch_size_target": PATCH,
        "stride": STRIDE,
        "minimum_valid_fraction": MIN_VALID,
        "random_seed": SEED,
        "spatial_splits_latitude": SPLITS,
        "candidate_counts": {k: len(v) for k, v in candidates.items()},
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
