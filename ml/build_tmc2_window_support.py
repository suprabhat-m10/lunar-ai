#!/usr/bin/env python3
"""Build exact square-window support masks for native TMC-2 DEM."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window


DEFAULT_SOURCE = (
    Path.home()
    / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/20191125"
    / "ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)

OUTPUT_DIR = Path("/tmp/tmc2_terrain_support")
WINDOWS = (3, 5, 11, 21, 51, 101)
CHUNK_ROWS = 512
OUTPUT_NODATA = 255


def support_chunk(mask, start, stop, total_rows, window_size):
    """Return exact support for global rows [start, stop)."""
    radius = window_size // 2

    halo_start = max(0, start - radius)
    halo_stop = min(total_rows, stop + radius)

    local = np.asarray(mask[halo_start:halo_stop], dtype=np.uint8)

    eroded = cv2.erode(
        local,
        np.ones((window_size, window_size), dtype=np.uint8),
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    offset = start - halo_start
    return eroded[offset:offset + stop - start] == 1


def synthetic_test():
    """Compare chunked support with full-image erosion."""
    rng = np.random.default_rng(20261226)
    mask = np.ones((137, 149), dtype=np.uint8)
    mask[rng.random(mask.shape) < 0.08] = 0
    mask[0, :] = 0
    mask[-1, :] = 0
    mask[43:47, 65:72] = 0

    results = {}

    for size in WINDOWS:
        expected = cv2.erode(
            mask,
            np.ones((size, size), dtype=np.uint8),
            iterations=1,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) == 1

        actual = np.zeros_like(expected)
        chunk_rows = 17

        for start in range(0, mask.shape[0], chunk_rows):
            stop = min(start + chunk_rows, mask.shape[0])
            actual[start:stop] = support_chunk(
                mask, start, stop, mask.shape[0], size
            )

        mismatches = int(np.count_nonzero(actual != expected))
        if mismatches:
            raise AssertionError(
                f"{size}x{size}: {mismatches} mismatched pixels"
            )

        results[size] = int(actual.sum())
        print(f"PASS | {size}x{size} | mismatches={mismatches}")

    for smaller, larger in zip(WINDOWS, WINDOWS[1:]):
        if results[larger] > results[smaller]:
            raise AssertionError(
                f"Support increased from {smaller}x{smaller} "
                f"to {larger}x{larger}"
            )

    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not source.is_file():
        raise FileNotFoundError(source)

    print("========== SYNTHETIC TESTS ==========")
    synthetic_error = synthetic_test()

    output_path = output_dir / "tmc2_window_support_qa.tif"
    report_path = output_dir / "tmc2_window_support_report.json"
    mask_path = output_dir / ".tmc2_window_valid_mask.tmp"

    counts = {size: np.uint64(0) for size in WINDOWS}
    total_pixels = 0
    valid_pixels = 0
    mask = None

    try:
        with rasterio.open(source) as src:
            if src.count != 1 or src.nodata is None:
                raise ValueError(
                    "Expected one-band DEM with explicit NoData"
                )

            height, width = src.height, src.width
            nodata = src.nodata

            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                count=1,
                dtype="uint8",
                nodata=OUTPUT_NODATA,
                compress="deflate",
                predictor=2,
                tiled=True,
                blockxsize=512,
                blockysize=512,
                BIGTIFF="IF_SAFER",
            )

            mask = np.memmap(
                mask_path,
                dtype=np.uint8,
                mode="w+",
                shape=(height, width),
            )

            # Build source validity mask once.
            for row in range(0, height, CHUNK_ROWS):
                stop = min(row + CHUNK_ROWS, height)
                data = src.read(
                    1,
                    window=Window(0, row, width, stop - row),
                )
                mask[row:stop] = (data != nodata).astype(np.uint8)

            mask.flush()

            with rasterio.open(output_path, "w", **profile) as dst:
                for row in range(0, height, CHUNK_ROWS):
                    stop = min(row + CHUNK_ROWS, height)

                    center_valid = np.asarray(
                        mask[row:stop], dtype=bool
                    )

                    output = np.zeros(
                        (stop - row, width), dtype=np.uint8
                    )

                    for bit, size in enumerate(WINDOWS):
                        supported = support_chunk(
                            mask, row, stop, height, size
                        )

                        if np.any(supported & ~center_valid):
                            raise AssertionError(
                                f"{size}x{size}: invalid centre marked supported"
                            )

                        output |= supported.astype(np.uint8) << bit
                        counts[size] += np.count_nonzero(supported)

                    output[~center_valid] = OUTPUT_NODATA

                    dst.write(
                        output,
                        1,
                        window=Window(0, row, width, stop - row),
                    )

                    total_pixels += output.size
                    valid_pixels += int(center_valid.sum())

                    print(
                        f"Processed rows {stop:,}/{height:,}",
                        end="\r",
                    )

        report = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source": str(source),
            "dimensions": [width, height],
            "crs_wkt": src.crs.to_wkt() if src.crs else None,
            "transform": list(src.transform),
            "bounds": list(src.bounds),
            "chunk_rows": CHUNK_ROWS,
            "window_sizes": list(WINDOWS),
            "method": "OpenCV rectangular morphological erosion",
            "definition": (
                "All cells in the complete square neighbourhood must "
                "be valid source cells. Outside-raster cells are invalid."
            ),
            "bit_definitions": {
                str(bit): size for bit, size in enumerate(WINDOWS)
            },
            "output_nodata": OUTPUT_NODATA,
            "total_pixels": total_pixels,
            "valid_source_pixels": valid_pixels,
            "supported_pixel_counts": {
                str(size): int(counts[size]) for size in WINDOWS
            },
            "synthetic_chunk_test_mismatches": synthetic_error,
            "source_modified": False,
            "output": str(output_path),
        }

        report_path.write_text(json.dumps(report, indent=2) + "\n")

    finally:
        if mask is not None:
            mask._mmap.close()
        if mask_path.exists():
            mask_path.unlink()

    print("\n========== WINDOW SUPPORT QA ==========")
    print(f"Total pixels: {total_pixels:,}")
    print(f"Valid source pixels: {valid_pixels:,}")

    for size in WINDOWS:
        count = int(counts[size])
        percentage = 100 * count / valid_pixels if valid_pixels else 0
        print(
            f"{size:3}x{size:<3} | {count:>15,} | {percentage:.6f}%"
        )

    print(f"Output: {output_path}")
    print(f"Report: {report_path}")
    print("Source DEM modified: NO")


if __name__ == "__main__":
    main()
