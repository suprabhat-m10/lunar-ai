#!/usr/bin/env python3
"""Build read-only, chunked NoData-distance and terrain-support QA rasters."""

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
CHUNK_ROWS = 512
MAX_DISTANCE = 101
DISTANCE_NODATA = -9999.0
QA_NODATA = 255


def distance_chunk(mask, start, stop, total_rows):
    """Calculate exact distances for requested rows using a sufficient halo."""
    halo_start = max(0, start - MAX_DISTANCE)
    halo_stop = min(total_rows, stop + MAX_DISTANCE)

    local = mask[halo_start:halo_stop]
    distance = cv2.distanceTransform(
        local,
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )

    a = start - halo_start
    b = a + (stop - start)
    return np.minimum(distance[a:b], MAX_DISTANCE)


def synthetic_test():
    """Verify chunked distances against a full-image reference."""
    rng = np.random.default_rng(20261226)
    mask = np.ones((257, 193), dtype=np.uint8)
    mask[rng.random(mask.shape) < 0.07] = 0
    mask[0, :] = 0
    mask[-1, :] = 0

    expected = np.minimum(
        cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE),
        MAX_DISTANCE,
    )

    actual = np.empty_like(expected)
    for start in range(0, mask.shape[0], 37):
        stop = min(start + 37, mask.shape[0])
        actual[start:stop] = distance_chunk(
            mask, start, stop, mask.shape[0]
        )

    error = float(np.max(np.abs(expected - actual)))
    if error != 0:
        raise AssertionError(f"Chunked distance mismatch: {error}")

    return error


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

    synthetic_error = synthetic_test()
    print(f"PASS | synthetic chunk test | max error={synthetic_error}")

    distance_path = output_dir / "tmc2_nodata_distance_101px.tif"
    qa_path = output_dir / "tmc2_terrain_support_qa.tif"

    counts = np.zeros(8, dtype=np.uint64)
    total_pixels = 0
    valid_pixels = 0

    with rasterio.open(source) as src:
        if src.count != 1 or src.nodata is None:
            raise ValueError("Expected one-band DEM with explicit NoData")

        height, width = src.height, src.width
        profile = src.profile.copy()
        nodata = src.nodata

        distance_profile = profile.copy()
        distance_profile.update(
            dtype="float32",
            nodata=DISTANCE_NODATA,
            compress="deflate",
            predictor=3,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            BIGTIFF="IF_SAFER",
        )

        qa_profile = profile.copy()
        qa_profile.update(
            dtype="uint8",
            nodata=QA_NODATA,
            compress="deflate",
            tiled=True,
            blockxsize=512,
            blockysize=512,
            BIGTIFF="IF_SAFER",
        )

        # The distance transform needs global NoData context. Store a
        # compact one-byte validity mask in a temporary memory-mapped file.
        mask_path = output_dir / ".tmc2_valid_mask.tmp"
        mask = np.memmap(
            mask_path,
            dtype=np.uint8,
            mode="w+",
            shape=(height, width),
        )

        for row in range(0, height, CHUNK_ROWS):
            h = min(CHUNK_ROWS, height - row)
            data = src.read(1, window=Window(0, row, width, h))
            valid = data != nodata
            mask[row:row + h] = valid.astype(np.uint8)
        mask.flush()

        with rasterio.open(distance_path, "w", **distance_profile) as dst_dist, \
             rasterio.open(qa_path, "w", **qa_profile) as dst_qa:

            for row in range(0, height, CHUNK_ROWS):
                stop = min(row + CHUNK_ROWS, height)
                h = stop - row

                valid = np.asarray(mask[row:stop], dtype=bool)

                # Foreground=valid; background=source NoData.
                # Raster boundaries are not falsely treated as NoData.
                distance = distance_chunk(
                    mask,
                    row, stop, height,
                )

                distance_out = distance.astype(np.float32)
                distance_out[~valid] = DISTANCE_NODATA

                qa = np.zeros((h, width), dtype=np.uint8)
                qa[~valid] = 0

                supported = valid & (distance > np.sqrt(2.0))
                insufficient = valid & ~supported

                qa[insufficient] = 1
                qa[supported & (distance <= 5)] = 2
                qa[supported & (distance > 5) & (distance <= 10)] = 3
                qa[supported & (distance > 10) & (distance <= 20)] = 4
                qa[supported & (distance > 20) & (distance <= 50)] = 5
                qa[supported & (distance > 50) & (distance <= 100)] = 6
                qa[supported & (distance > 100)] = 7

                # Outer raster rows/columns cannot have a complete 3x3
                # neighbourhood, even if their nearest NoData is distant.
                if row == 0:
                    qa[0, valid[0]] = 1
                if stop == height:
                    qa[-1, valid[-1]] = 1
                qa[:, 0][valid[:, 0]] = 1
                qa[:, -1][valid[:, -1]] = 1

                dst_dist.write(
                    distance_out, 1, window=Window(0, row, width, h)
                )
                dst_qa.write(
                    qa, 1, window=Window(0, row, width, h)
                )

                counts += np.bincount(qa.ravel(), minlength=8)[:8].astype(np.uint64)
                total_pixels += qa.size
                valid_pixels += int(valid.sum())

                print(f"Processed rows {stop:,}/{height:,}", end="\r")

        del mask
        mask_path.unlink(missing_ok=True)

    if counts[0] != total_pixels - valid_pixels:
        raise AssertionError("Class 0 does not match source NoData count")

    if int(counts[1:].sum()) != valid_pixels:
        raise AssertionError("QA valid classes do not sum to source valid count")

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(Path("~") / source.relative_to(Path.home()))
        if source.is_relative_to(Path.home()) else source.name,
        "dimensions": [width, height],
        "chunk_rows": CHUNK_ROWS,
        "maximum_distance_pixels": MAX_DISTANCE,
        "distance_method": "OpenCV DIST_L2 DIST_MASK_PRECISE",
        "distance_nodata": DISTANCE_NODATA,
        "qa_nodata": QA_NODATA,
        "source_modified": False,
        "synthetic_chunk_test_max_error": synthetic_error,
        "total_pixels": total_pixels,
        "valid_pixels": valid_pixels,
        "class_counts": {str(i): int(counts[i]) for i in range(8)},
        "outputs": [str(distance_path), str(qa_path)],
        "class_definitions": {
            "0": "Source NoData",
            "1": "Valid, insufficient complete 3x3 support",
            "2": "Supported, distance <=5 px",
            "3": "Supported, distance >5 and <=10 px",
            "4": "Supported, distance >10 and <=20 px",
            "5": "Supported, distance >20 and <=50 px",
            "6": "Supported, distance >50 and <=100 px",
            "7": "Supported, distance >100 px",
        },
    }

    report_path = output_dir / "tmc2_terrain_support_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\n========== TERRAIN SUPPORT QA ==========")
    for key, value in report["class_counts"].items():
        print(f"Class {key}: {value:,}")
    print(f"Distance raster: {distance_path}")
    print(f"Support raster: {qa_path}")
    print(f"Report: {report_path}")
    print("Source DEM modified: NO")


if __name__ == "__main__":
    main()
