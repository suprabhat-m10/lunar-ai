#!/usr/bin/env python3
"""Chunked, read-only TMC-2 / LROC valid-coverage analysis."""

from pathlib import Path
from collections import Counter

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform


TMC_PATH = (
    Path.home() / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/"
    "20191125/ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)
LROC_PATH = Path.home() / "Downloads/NAC_DTM_BOOSTIMPCT1_E053N2345.IMG"
CONF_PATH = Path.home() / "Downloads/NAC_DTM_BOOSTIMPCT1_CONF.IMG"

CHUNK_ROWS = 128
CONFIDENCE_CLASSES = (3, 10, 11, 12, 13, 14, 15)


def normalize_longitude(lon, reference):
    return lon + 360.0 * np.round((reference - lon) / 360.0)


def main():
    totals = Counter()
    confidence_counts = Counter()

    with (
        rasterio.open(TMC_PATH) as tmc,
        rasterio.open(LROC_PATH) as lroc,
        rasterio.open(CONF_PATH) as conf,
    ):
        if conf.width != lroc.width or conf.height != lroc.height:
            raise RuntimeError("Confidence dimensions do not match LROC.")
        if conf.transform != lroc.transform or conf.crs != lroc.crs:
            raise RuntimeError("Confidence grid does not match LROC.")

        # Geographic LROC footprint transformed into TMC-2 coordinates.
        b = lroc.bounds
        xs, ys = transform(
            lroc.crs, tmc.crs,
            [b.left, b.right, b.right, b.left],
            [b.top, b.top, b.bottom, b.bottom],
        )

        lon_ref = (tmc.bounds.left + tmc.bounds.right) / 2
        xs = normalize_longitude(np.asarray(xs), lon_ref)
        ys = np.asarray(ys)

        inv_tmc = ~tmc.transform
        pixel_corners = [
            inv_tmc * (float(x), float(y))
            for x, y in zip(xs, ys)
        ]

        col0 = max(0, int(np.floor(min(p[0] for p in pixel_corners))))
        col1 = min(tmc.width, int(np.ceil(max(p[0] for p in pixel_corners))))
        row0 = max(0, int(np.floor(min(p[1] for p in pixel_corners))))
        row1 = min(tmc.height, int(np.ceil(max(p[1] for p in pixel_corners))))

        width = col1 - col0
        height = row1 - row0

        if width <= 0 or height <= 0:
            raise RuntimeError("No overlap window.")

        inv_lroc = ~lroc.transform
        cols = np.arange(col0, col1, dtype=np.float64) + 0.5

        print("========== ANALYSIS WINDOW ==========")
        print(f"TMC columns: {col0}:{col1}")
        print(f"TMC rows:    {row0}:{row1}")
        print(f"Window:      {width} x {height}")
        print(f"Chunk rows:  {CHUNK_ROWS}")

        for start in range(row0, row1, CHUNK_ROWS):
            stop = min(start + CHUNK_ROWS, row1)
            rows = np.arange(start, stop, dtype=np.float64) + 0.5

            cc, rr = np.meshgrid(cols, rows)

            # TMC native pixel centres -> geographic coordinates.
            xx = tmc.transform.c + cc * tmc.transform.a
            yy = tmc.transform.f + rr * tmc.transform.e

            lon, lat = transform(
                tmc.crs,
                lroc.crs,
                xx.ravel().tolist(),
                yy.ravel().tolist(),
            )

            # Geographic coordinates -> LROC projected pixel indices.
            px, py = inv_lroc * (
                np.asarray(lon, dtype=np.float64),
                np.asarray(lat, dtype=np.float64),
            )

            px = np.floor(px).astype(np.int64)
            py = np.floor(py).astype(np.int64)

            inside = (
                (px >= 0) & (px < lroc.width)
                & (py >= 0) & (py < lroc.height)
            )

            totals["tmc_pixels"] += cc.size
            totals["inside_lroc_grid"] += int(inside.sum())

            tmc_window = Window(col0, start, width, stop - start)
            tmc_data = tmc.read(1, window=tmc_window, masked=True)
            tmc_valid = ~np.ma.getmaskarray(tmc_data)
            tmc_valid &= np.isfinite(np.asarray(tmc_data.filled(0)))

            totals["tmc_valid"] += int(tmc_valid.sum())

            if not inside.any():
                continue

            # Read only the LROC area needed for this chunk.
            ix = np.flatnonzero(inside)
            min_c, max_c = int(px[ix].min()), int(px[ix].max())
            min_r, max_r = int(py[ix].min()), int(py[ix].max())

            lwin = Window(
                min_c, min_r,
                max_c - min_c + 1,
                max_r - min_r + 1,
            )

            ldata = lroc.read(1, window=lwin, masked=True)
            cdata = conf.read(1, window=lwin, masked=True)

            local_c = px[ix] - min_c
            local_r = py[ix] - min_r

            lvalues = ldata.data[local_r, local_c]
            lmask = np.ma.getmaskarray(ldata)[local_r, local_c]
            lvalid = ~lmask & np.isfinite(lvalues)

            cvalues = cdata.data[local_r, local_c]
            cmask = np.ma.getmaskarray(cdata)[local_r, local_c]
            cvalid = ~cmask

            # Map sampled TMC positions back to their TMC window positions.
            tmc_flat_valid = tmc_valid.ravel()[ix]

            paired = tmc_flat_valid & lvalid & cvalid
            totals["paired_tmc_lroc_conf"] += int(paired.sum())
            totals["paired_tmc_lroc_valid_dtm"] += int(
                (tmc_flat_valid & lvalid).sum()
            )

            for cls in CONFIDENCE_CLASSES:
                selected = paired & (cvalues == cls)
                confidence_counts[cls] += int(selected.sum())

            totals["paired_conf_10_14"] += int(
                (paired & np.isin(cvalues, [10, 11, 12, 13, 14])).sum()
            )
            totals["paired_conf_15"] += int(
                (paired & (cvalues == 15)).sum()
            )
            totals["paired_conf_3"] += int(
                (paired & (cvalues == 3)).sum()
            )

            if start == row0 or stop == row1 or (start - row0) % 2048 == 0:
                print(f"Processed TMC rows through {stop}/{row1}")

    print("\n========== COVERAGE COUNTS ==========")
    for key, value in totals.items():
        print(f"{key}: {value:,}")

    print("\n========== CONFIDENCE COUNTS ==========")
    for cls in CONFIDENCE_CLASSES:
        print(f"class_{cls}: {confidence_counts[cls]:,}")

    print("\n========== COVERAGE PERCENTAGES ==========")
    denominator = totals["tmc_pixels"]
    for key in (
        "tmc_valid",
        "inside_lroc_grid",
        "paired_tmc_lroc_valid_dtm",
        "paired_conf_10_14",
    ):
        value = totals[key]
        pct = 100.0 * value / denominator if denominator else 0.0
        print(f"{key}: {pct:.4f}% of TMC overlap window")

    print("\nElevation values compared: NO")
    print("Source rasters modified: NO")
    print("Resampling performed: NO")
    print("Training pairs generated: NO")


if __name__ == "__main__":
    main()
