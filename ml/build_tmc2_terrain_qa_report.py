#!/usr/bin/env python3

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio


WINDOW_SIZES = [3, 5, 11, 21, 51, 101]


def load_json(path):
    with path.open("r") as f:
        return json.load(f)


def validate_window_support(source_path, support_path, support_report):
    expected = {
        int(k): int(v)
        for k, v in support_report["supported_pixel_counts"].items()
    }

    if sorted(expected) != WINDOW_SIZES:
        raise ValueError("Unexpected support window definitions.")

    counts = {size: 0 for size in WINDOW_SIZES}
    source_valid_count = 0
    output_nodata_count = 0
    validity_mismatches = 0
    invalid_values = 0
    nesting_violations = 0

    with rasterio.open(source_path) as src, \
            rasterio.open(support_path) as dst:

        metadata_checks = {
            "dimensions_match": (
                src.width == dst.width
                and src.height == dst.height
            ),
            "crs_match": src.crs == dst.crs,
            "transform_match": src.transform == dst.transform,
            "support_dtype_uint8": dst.dtypes[0] == "uint8",
            "support_nodata_255": dst.nodata == 255,
        }

        if not all(metadata_checks.values()):
            raise ValueError(
                "Support raster metadata validation failed: "
                + json.dumps(metadata_checks)
            )

        if src.nodata is None:
            raise ValueError("Source DEM has no declared NoData value.")

        for _, window in dst.block_windows(1):
            support = dst.read(1, window=window)
            source = src.read(1, window=window)

            source_valid = source != src.nodata
            output_nodata = support == 255
            valid_support = source_valid & ~output_nodata

            source_valid_count += int(source_valid.sum())
            output_nodata_count += int(output_nodata.sum())

            validity_mismatches += int(
                np.count_nonzero(source_valid == output_nodata)
            )

            invalid_values += int(
                np.count_nonzero(valid_support & (support > 63))
            )

            for bit, size in enumerate(WINDOW_SIZES):
                counts[size] += int(
                    np.count_nonzero(
                        valid_support
                        & ((support & (1 << bit)) != 0)
                    )
                )

            for bit in range(1, len(WINDOW_SIZES)):
                current = (support & (1 << bit)) != 0
                previous = (support & (1 << (bit - 1))) != 0
                nesting_violations += int(
                    np.count_nonzero(valid_support & current & ~previous)
                )

    checks = {
        **metadata_checks,
        "source_valid_pixels_match": (
            source_valid_count == support_report["valid_source_pixels"]
        ),
        "support_nodata_count_match": (
            output_nodata_count
            == support_report["total_pixels"] - source_valid_count
        ),
        "source_output_validity_match": validity_mismatches == 0,
        "support_values_within_bit_range": invalid_values == 0,
        "all_support_counts_match_report": (
            counts == expected
        ),
        "support_windows_are_nested": nesting_violations == 0,
        "synthetic_chunk_tests_pass": (
            support_report["synthetic_chunk_test_mismatches"] == 0
        ),
        "source_dem_unmodified": (
            support_report["source_modified"] is False
        ),
    }

    if not all(checks.values()):
        raise ValueError(
            "Window-support validation failed:\n"
            + json.dumps(checks, indent=2)
        )

    return {
        "method": support_report["method"],
        "definition": support_report["definition"],
        "output": str(support_path),
        "output_dtype": "uint8",
        "output_nodata": 255,
        "window_sizes": WINDOW_SIZES,
        "bit_definitions": support_report["bit_definitions"],
        "total_pixels": support_report["total_pixels"],
        "valid_source_pixels": source_valid_count,
        "supported_pixel_counts": {
            str(k): counts[k] for k in WINDOW_SIZES
        },
        "supported_fraction_of_valid": {
            str(k): counts[k] / source_valid_count
            for k in WINDOW_SIZES
        },
        "synthetic_chunk_test_mismatches": (
            support_report["synthetic_chunk_test_mismatches"]
        ),
        "source_modified": False,
        "validation": checks,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--terrain",
        default="reports/tmc2_orbit1125_terrain_metrics.json",
    )
    parser.add_argument(
        "--nodata",
        default="reports/tmc2_orbit1125_nodata_quality.json",
    )
    parser.add_argument(
        "--window-support-report",
        default="/tmp/tmc2_terrain_support/tmc2_window_support_report.json",
    )
    parser.add_argument(
        "--window-support-raster",
        default="/tmp/tmc2_terrain_support/tmc2_window_support_qa.tif",
    )
    parser.add_argument(
        "--output",
        default="reports/tmc2_orbit1125_consolidated_qa.json",
    )

    args = parser.parse_args()

    terrain_path = Path(args.terrain)
    nodata_path = Path(args.nodata)
    support_report_path = Path(args.window_support_report)
    support_raster_path = Path(args.window_support_raster)
    output_path = Path(args.output)

    terrain = load_json(terrain_path)
    nodata = load_json(nodata_path)
    support_report = load_json(support_report_path)

    integrity = terrain["integrity"]

    support = validate_window_support(
        Path(terrain["source"]).expanduser(),
        support_raster_path,
        support_report,
    )

    checks = {
        "valid_pixels_match": (
            integrity["valid_pixels"] == nodata["valid_pixels"]
        ),
        "total_pixels_match": (
            integrity["total_pixels"] == nodata["total_pixels"]
        ),
        "valid_fraction_match": (
            abs(
                integrity["valid_fraction"]
                - nodata["valid_fraction"]
            ) < 1e-12
        ),
        "nodata_count_consistent": (
            integrity["total_pixels"]
            - integrity["valid_pixels"]
            == integrity["nodata_pixels"]
        ),
        "all_proximity_counts_within_valid_support": all(
            values["valid"] == integrity["valid_pixels"]
            and 0 <= values["near_nodata"] <= values["valid"]
            for values in nodata["proximity"].values()
        ),
        "edge_count_within_valid_support": (
            nodata["raster_edge"]["valid"]
            == integrity["valid_pixels"]
            and 0 <= nodata["raster_edge"]["edge"]
            <= integrity["valid_pixels"]
        ),
        "terrain_synthetic_tests_pass": (
            terrain["synthetic_tests"]["status"] == "PASS"
        ),
        "per_pixel_window_support_validated": all(
            support["validation"].values()
        ),
    }

    if not all(checks.values()):
        raise SystemExit(
            "QA integration failed:\n"
            + json.dumps(checks, indent=2)
        )

    report = {
        "report_type": "TMC-2 consolidated terrain quality assessment",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "source": {
            "path": terrain["source"],
            "width": terrain["metadata"]["width"],
            "height": terrain["metadata"]["height"],
            "total_pixels": integrity["total_pixels"],
            "valid_pixels": integrity["valid_pixels"],
            "nodata_pixels": integrity["nodata_pixels"],
            "valid_fraction": integrity["valid_fraction"],
            "nodata_fraction": nodata["nodata_fraction"],
            "dtype": terrain["metadata"]["dtype"],
            "nodata_value": terrain["metadata"]["nodata"],
            "crs": terrain["metadata"]["crs"],
            "vertical_units": "UNRESOLVED",
        },
        "validation": checks,
        "terrain_metrics": {
            "gradient": terrain["gradient"],
            "local_relief": terrain["local_relief"],
            "plane_detrended_roughness": (
                terrain["plane_detrended_roughness"]
            ),
        },
        "nodata_and_edge_quality": {
            "proximity": nodata["proximity"],
            "raster_edge": nodata["raster_edge"],
            "method": nodata.get("method"),
            "limitations": nodata.get("limitations", []),
        },
        "per_pixel_window_support": support,
        "scientific_provenance_warnings": [
            {
                "issue": "Vertical elevation calibration",
                "detail": (
                    "GeoTIFF band units are unspecified; scale is 1 "
                    "and offset is 0. Elevations must not be labelled "
                    "metres without independent calibration provenance."
                ),
            },
            {
                "issue": "Orbit-1125 accuracy metadata",
                "detail": (
                    "Associated metadata reports SELENE reference data, "
                    "height standard deviation 2191.0 m and RMSE "
                    "3001.180101 m. The statistical reference, sample "
                    "population and calculation procedure remain "
                    "unverified. These values are not an independently "
                    "validated accuracy estimate."
                ),
            },
            {
                "issue": "Interpretation of terrain metrics",
                "detail": (
                    "Gradient, local relief and roughness are descriptive "
                    "terrain metrics. They are not calibrated slope angles, "
                    "hazard labels or independent elevation truth."
                ),
            },
            {
                "issue": "Per-pixel confidence",
                "detail": (
                    "The per-pixel window-support raster records complete "
                    "valid neighbourhood availability. It is a support "
                    "mask, not a calibrated confidence, accuracy or hazard "
                    "probability raster. Independent per-pixel uncertainty "
                    "assessment remains outstanding."
                ),
            },
        ],
        "terrain_interpretation_limits": terrain.get(
            "interpretation_limits", []
        ),
        "synthetic_tests": terrain["synthetic_tests"],
        "original_reports": {
            "terrain_metrics": str(terrain_path),
            "nodata_quality": str(nodata_path),
            "window_support": str(support_report_path),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")

    print("========== CONSOLIDATED QA ==========")
    print("Status:", report["status"])
    print(
        "Dimensions:",
        report["source"]["width"],
        "x",
        report["source"]["height"],
    )
    print("Valid pixels:", report["source"]["valid_pixels"])
    print("NoData pixels:", report["source"]["nodata_pixels"])
    print("Validation checks:", sum(checks.values()), "/", len(checks))
    print("Support checks:", sum(support["validation"].values()),
          "/", len(support["validation"]))
    print("Vertical units:", report["source"]["vertical_units"])
    print("Support raster:", support["output"])
    print("Output:", output_path)


if __name__ == "__main__":
    main()
