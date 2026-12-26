#!/usr/bin/env python3
"""Read-only, chunked integrity audit for the native Chandrayaan-2 TMC-2 DEM."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio


DEFAULT_SOURCE = (
    Path.home()
    / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/20191125"
    / "ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)

CHUNK_ROWS = 512

EXPECTED = {
    "width": 5371,
    "height": 162294,
    "dtype": "int16",
    "nodata": -32768,
}


def merge_statistics(count, mean, m2, values):
    """Merge one chunk into running population statistics."""
    n = int(values.size)
    if n == 0:
        return count, mean, m2

    chunk_mean = float(np.mean(values, dtype=np.float64))
    deviations = values.astype(np.float64) - chunk_mean
    chunk_m2 = float(np.dot(deviations, deviations))

    if count == 0:
        return n, chunk_mean, chunk_m2

    total = count + n
    delta = chunk_mean - mean
    combined_mean = mean + delta * n / total
    combined_m2 = m2 + chunk_m2 + delta * delta * count * n / total

    return total, combined_mean, combined_m2


def audit(source_path):
    source_path = source_path.expanduser().resolve()

    if not source_path.is_file():
        raise FileNotFoundError(f"Source DEM not found: {source_path}")

    valid_count = 0
    nodata_count = 0
    minimum = None
    maximum = None
    mean = 0.0
    m2 = 0.0

    with rasterio.open(source_path) as src:
        if src.count != 1:
            raise ValueError(f"Expected one band; found {src.count}")

        nodata = src.nodata

        for row in range(0, src.height, CHUNK_ROWS):
            height = min(CHUNK_ROWS, src.height - row)
            window = rasterio.windows.Window(0, row, src.width, height)

            data = src.read(1, window=window)

            if nodata is not None:
                valid_mask = data != nodata
            else:
                valid_mask = src.read_masks(1, window=window) > 0

            valid = data[valid_mask]
            nodata_count += int(data.size - valid.size)

            if valid.size == 0:
                continue

            chunk_min = int(valid.min())
            chunk_max = int(valid.max())

            minimum = chunk_min if minimum is None else min(minimum, chunk_min)
            maximum = chunk_max if maximum is None else max(maximum, chunk_max)

            valid_count, mean, m2 = merge_statistics(
                valid_count, mean, m2, valid
            )

        total_count = src.width * src.height
        variance = m2 / valid_count if valid_count else None

        metadata = {
            "width": src.width,
            "height": src.height,
            "band_count": src.count,
            "dtype": src.dtypes[0],
            "nodata": nodata,
            "crs": str(src.crs) if src.crs else None,
            "crs_wkt": src.crs.to_wkt() if src.crs else None,
            "transform": list(src.transform),
            "bounds": list(src.bounds),
            "resolution_angular": list(src.res),
            "scales": list(src.scales),
            "offsets": list(src.offsets),
            "units": list(src.units),
            "block_shapes": [list(shape) for shape in src.block_shapes],
            "dataset_tags": src.tags(),
        }

    checks = {
        "dimensions_match_expected": (
            metadata["width"] == EXPECTED["width"]
            and metadata["height"] == EXPECTED["height"]
        ),
        "dtype_matches_expected": metadata["dtype"] == EXPECTED["dtype"],
        "nodata_matches_expected": metadata["nodata"] == EXPECTED["nodata"],
        "pixel_count_balances": valid_count + nodata_count == total_count,
        "valid_pixels_present": valid_count > 0,
    }

    stat = source_path.stat()

    return {
        "audit": {
            "name": "TMC-2 native DEM source integrity",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "script": "ml/assess_tmc2_source_integrity.py",
            "chunk_rows": CHUNK_ROWS,
            "read_only": True,
        },
        "source": {
            "path": str(Path("~") / source_path.relative_to(Path.home())) if source_path.is_relative_to(Path.home()) else source_path.name,
            "size_bytes": stat.st_size,
            "modified_utc": datetime.fromtimestamp(
                stat.st_mtime, timezone.utc
            ).isoformat(),
        },
        "metadata": metadata,
        "integrity": {
            "total_pixels": total_count,
            "valid_pixels": valid_count,
            "nodata_pixels": nodata_count,
            "valid_percent": 100.0 * valid_count / total_count,
            "nodata_percent": 100.0 * nodata_count / total_count,
            "minimum_stored_value": minimum,
            "maximum_stored_value": maximum,
            "mean_stored_value": mean if valid_count else None,
            "population_std_stored_value": (
                float(np.sqrt(variance)) if variance is not None else None
            ),
        },
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "interpretation": [
            "Stored elevation units are not established by this audit.",
            "Statistics describe stored values, not calibrated metres.",
            "This audit does not assess effective spatial resolution.",
            "The source raster is never modified.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/tmc2_source_integrity.json"),
    )
    args = parser.parse_args()

    report = audit(args.source)
    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    integrity = report["integrity"]

    print("========== TMC-2 SOURCE INTEGRITY ==========")
    print(f"Source: {report['source']['path']}")
    print(f"Dimensions: {report['metadata']['width']} x {report['metadata']['height']}")
    print(f"Data type: {report['metadata']['dtype']}")
    print(f"NoData: {report['metadata']['nodata']}")
    print(f"Valid pixels: {integrity['valid_pixels']:,} ({integrity['valid_percent']:.5f}%)")
    print(f"NoData pixels: {integrity['nodata_pixels']:,} ({integrity['nodata_percent']:.5f}%)")
    print(f"Stored minimum: {integrity['minimum_stored_value']}")
    print(f"Stored maximum: {integrity['maximum_stored_value']}")
    print(f"Stored mean: {integrity['mean_stored_value']:.6f}")
    print(f"Stored population std: {integrity['population_std_stored_value']:.6f}")

    print("\n========== VALIDATION CHECKS ==========")
    for name, passed in report["checks"].items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print(f"\nJSON report: {output.resolve()}")
    print("Source raster modified: NO")

    if not report["all_checks_passed"]:
        raise SystemExit("FAIL: one or more integrity checks did not pass")


if __name__ == "__main__":
    main()
