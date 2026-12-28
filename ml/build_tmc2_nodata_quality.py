#!/usr/bin/env python3
"""Build chunked NoData proximity and raster-edge quality masks."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt

DEFAULT_SOURCE = (
    Path.home()
    / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/20191125"
    / "ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)

SCALES = (3, 5, 11, 21, 51, 101)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/tmc2_orbit1125_nodata_quality.json"),
    )
    parser.add_argument("--chunk-rows", type=int, default=512)
    args = parser.parse_args()

    if args.chunk_rows < 1:
        parser.error("--chunk-rows must be positive")

    counts = {
        str(scale): {"valid": 0, "near_nodata": 0}
        for scale in SCALES
    }
    edge_counts = {"valid": 0, "edge": 0}
    total_valid = 0
    total_pixels = 0

    with rasterio.open(args.source) as src:
        height, width = src.height, src.width
        max_radius = max(SCALES) // 2

        for start in range(0, height, args.chunk_rows):
            stop = min(height, start + args.chunk_rows)

            read_start = max(0, start - max_radius)
            read_stop = min(height, stop + max_radius)

            data = src.read(
                1,
                window=Window(
                    0, read_start, width, read_stop - read_start
                ),
                masked=True,
            )

            valid = ~np.ma.getmaskarray(data)
            central_start = start - read_start
            central_stop = central_start + stop - start
            central = valid[central_start:central_stop]

            total_valid += int(central.sum())
            total_pixels += central.size

            # Distance to invalid cells, calculated independently
            # for each chunk with sufficient vertical halo.
            padded = np.pad(
                valid,
                ((max_radius, max_radius), (max_radius, max_radius)),
                mode="constant",
                constant_values=True,
            )
            padded_distance = distance_transform_edt(padded)
            distance = padded_distance[
                max_radius:-max_radius,
                max_radius:-max_radius,
            ]

            for scale in SCALES:
                radius = scale // 2
                region = distance[
                    central_start:central_stop
                ]

                eligible = central
                near = eligible & (region <= radius)

                counts[str(scale)]["valid"] += int(eligible.sum())
                counts[str(scale)]["near_nodata"] += int(near.sum())

            rows = np.arange(start, stop)[:, None]
            cols = np.arange(width)[None, :]
            edge = (
                (rows < max_radius)
                | (rows >= height - max_radius)
                | (cols < max_radius)
                | (cols >= width - max_radius)
            )
            edge_counts["valid"] += int(central.sum())
            edge_counts["edge"] += int((central & edge).sum())

            print(
                f"Processed {stop:,}/{height:,} rows",
                end="\r",
                flush=True,
            )

    report = {
        "source": str(args.source),
        "method": "Chunked Euclidean distance to NoData; raster boundary proximity",
        "total_pixels": total_pixels,
        "valid_pixels": total_valid,
        "valid_fraction": total_valid / total_pixels,
        "nodata_fraction": 1 - total_valid / total_pixels,
        "proximity": counts,
        "raster_edge": edge_counts,
        "limitations": [
            "Proximity counts are not terrain hazard labels.",
            "Distances are in pixels, not metres.",
            "This report does not establish vertical accuracy.",
            "A halo limits cross-chunk influence; global edge behavior must be checked.",
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")

    print("\nCompleted:", args.output)
    print("Valid pixels:", total_valid)


if __name__ == "__main__":
    main()
