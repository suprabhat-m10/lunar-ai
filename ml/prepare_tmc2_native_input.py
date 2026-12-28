from pathlib import Path
import json
import os

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import xy

SOURCE = (
    Path.home()
    / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/"
    / "20191125/ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)

OUTPUT = (
    Path.home()
    / "LunarAI-ML/data/tmc2_native_5m_input_v1"
)

TEMP_OUTPUT = OUTPUT.with_name(OUTPUT.name + ".tmp")

PATCH_SIZE = 256
STRIDE = 512
MIN_VALID_FRACTION = 0.995
BOUNDARY_BUFFER_DEGREES = 0.022
SEED = 20261228

SPLITS = {
    "train": (1.0, 18.0),
    "validation": (18.0, 23.0),
    "test": (23.0, 27.0),
}


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Source DEM missing: {SOURCE}")

    if OUTPUT.exists() or TEMP_OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists. Refusing to overwrite:\n"
            f"{OUTPUT}\n{TEMP_OUTPUT}"
        )

    rng = np.random.default_rng(SEED)
    candidates = {name: [] for name in SPLITS}
    manifest = []
    counts = {name: 0 for name in SPLITS}

    print("========== SOURCE VALIDATION ==========")

    with rasterio.open(SOURCE) as ds:
        if ds.count != 1 or ds.dtypes[0] != "int16":
            raise ValueError("Unexpected source band count or data type.")

        if ds.nodata is None:
            raise ValueError("Source NoData is undefined.")

        if ds.width < PATCH_SIZE or ds.height < PATCH_SIZE:
            raise ValueError("Source raster is smaller than a patch.")

        print("Dimensions:", ds.width, "x", ds.height)
        print("CRS:", ds.crs)
        print("NoData:", ds.nodata)
        print("Transform:", ds.transform)

        # Identify geographically separated candidate windows.
        print("\n========== CANDIDATE DISCOVERY ==========")

        for row in range(0, ds.height - PATCH_SIZE + 1, STRIDE):
            for col in range(0, ds.width - PATCH_SIZE + 1, STRIDE):
                _, latitude = xy(
                    ds.transform,
                    row + PATCH_SIZE // 2,
                    col + PATCH_SIZE // 2,
                    offset="center",
                )

                for name, (low, high) in SPLITS.items():
                    if (
                        low + BOUNDARY_BUFFER_DEGREES
                        <= latitude
                        < high - BOUNDARY_BUFFER_DEGREES
                    ):
                        candidates[name].append((row, col))
                        break

        for name, items in candidates.items():
            print(f"{name}: {len(items)} geographic candidates")

        # Prepare in a temporary directory; publish only after completion.
        TEMP_OUTPUT.mkdir(parents=True)

        for name in SPLITS:
            (TEMP_OUTPUT / name).mkdir()

        print("\n========== PATCH EXTRACTION ==========")

        for split, items in candidates.items():
            order = rng.permutation(len(items))

            for index in order:
                row, col = items[int(index)]
                window = Window(col, row, PATCH_SIZE, PATCH_SIZE)

                raw = ds.read(1, window=window)
                mask = ds.read_masks(1, window=window) > 0

                valid_fraction = float(mask.mean())

                if valid_fraction < MIN_VALID_FRACTION:
                    continue

                transform = ds.window_transform(window)
                longitude, latitude = xy(
                    ds.transform,
                    row + PATCH_SIZE // 2,
                    col + PATCH_SIZE // 2,
                    offset="center",
                )

                filename = f"patch_{counts[split]:05d}.npz"
                relative_path = f"{split}/{filename}"

                np.savez_compressed(
                    TEMP_OUTPUT / relative_path,
                    raw_dn=raw.astype(np.int16, copy=False),
                    valid_mask=mask.astype(np.uint8),
                    source_row=np.int64(row),
                    source_col=np.int64(col),
                    center_longitude=np.float64(longitude),
                    center_latitude=np.float64(latitude),
                    window_transform=np.asarray(
                        tuple(transform)[:6], dtype=np.float64
                    ),
                )

                manifest.append({
                    "file": relative_path,
                    "split": split,
                    "source_row": row,
                    "source_col": col,
                    "center_longitude": float(longitude),
                    "center_latitude": float(latitude),
                    "shape": [PATCH_SIZE, PATCH_SIZE],
                    "valid_fraction": valid_fraction,
                    "data_type": "int16",
                    "calibration": "UNVERIFIED_RAW_DN",
                    "target_available": False,
                })

                counts[split] += 1

            print(f"{split}: saved {counts[split]} patches")

        metadata = {
            "dataset": "Native TMC-2 5m nominal input patches",
            "source": str(SOURCE),
            "source_crs": ds.crs.to_wkt(),
            "source_transform": list(ds.transform)[:6],
            "source_dimensions": [ds.height, ds.width],
            "source_dtype": "int16",
            "source_nodata": float(ds.nodata),
            "pixel_interpretation": ds.tags().get(
                "AREA_OR_POINT", "unspecified"
            ),
            "patch_size": PATCH_SIZE,
            "stride": STRIDE,
            "minimum_valid_fraction": MIN_VALID_FRACTION,
            "boundary_buffer_degrees": BOUNDARY_BUFFER_DEGREES,
            "random_seed": SEED,
            "spatial_splits_latitude": SPLITS,
            "candidate_counts": {
                name: len(items) for name, items in candidates.items()
            },
            "saved_counts": counts,
            "total_saved": sum(counts.values()),
            "calibration": "UNVERIFIED_RAW_DN",
            "supervised_targets_available": False,
            "independent_1m_elevation_reference_available": False,
            "scientific_note": (
                "Input-only native source patches. These are not 1m "
                "ground-truth targets and do not establish 1m accuracy."
            ),
            "patches": manifest,
        }

        (TEMP_OUTPUT / "manifest.json").write_text(
            json.dumps(metadata, indent=2)
        )

    # Atomic publication after successful completion.
    os.replace(TEMP_OUTPUT, OUTPUT)

    print("\n========== DATASET COMPLETE ==========")
    print(json.dumps(counts, indent=2))
    print("Total:", sum(counts.values()))
    print("Output:", OUTPUT)
    print("Manifest:", OUTPUT / "manifest.json")
    print("Source DEM modified: NO")


if __name__ == "__main__":
    main()
