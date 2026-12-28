#!/usr/bin/env python3
"""Build chunked, support-validated per-pixel terrain metric GeoTIFFs."""

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from assess_tmc2_terrain_metrics import (
    DEFAULT_SOURCE,
    RELIEF_SCALES,
    ROUGHNESS_SCALES,
    calculate_detrended_roughness,
    calculate_gradient,
    calculate_relief,
    moon_radius_from_wkt,
    support_mask,
    validate_source,
)

DEFAULT_SUPPORT = Path("/tmp/tmc2_terrain_support/tmc2_window_support_qa.tif")
DEFAULT_OUTPUT_DIR = Path("/tmp/tmc2_terrain_metrics/per_pixel")
CHUNK_ROWS = 256
NODATA = -9999.0
MINIMUM_FREE_GIB = 45.0


def make_support_bits(valid):
    result = np.zeros(valid.shape, dtype=np.uint8)
    for bit, size in enumerate(RELIEF_SCALES):
        result |= support_mask(valid, size).astype(np.uint8) << bit
    result[~valid] = 255
    return result


def synthetic_tests():
    """Compare chunked metric outputs and support with full-image results."""
    rng = np.random.default_rng(20261227)
    height, width = 173, 197
    yy, xx = np.mgrid[:height, :width]

    valid = np.ones((height, width), dtype=bool)
    valid[31:39, 55:67] = False
    valid[102:111, 131:145] = False
    valid[0, 20:35] = False

    z = np.where(
        valid,
        900.0 + 0.4 * xx - 0.2 * yy
        + rng.normal(0, 1.2, (height, width)),
        0.0,
    ).astype(np.float64)

    expected_support = make_support_bits(valid)
    halo = max(RELIEF_SCALES) // 2
    chunk_rows = 29
    comparisons = 0
    maximum_error = 0.0

    # Full-image reference metrics.
    full_gradient = np.full((height, width), NODATA, dtype=np.float64)
    gradient, gradient_full = calculate_gradient(
        z, valid, np.arange(1, height - 1),
        rasterio.Affine(0.0001666, 0, 0, 0, -0.0001666, 27.8),
        1_737_400.0,
    )
    full_gradient[1:-1, 1:-1][gradient_full] = gradient[gradient_full]

    full_relief = {}
    for size in RELIEF_SCALES:
        values, full = calculate_relief(z, valid, size)
        output = np.full((height, width), NODATA, dtype=np.float64)
        output[full] = values[full]
        full_relief[size] = output

    full_roughness = {}
    for size in ROUGHNESS_SCALES:
        values, full = calculate_detrended_roughness(z, valid, size)
        output = np.full((height, width), NODATA, dtype=np.float64)
        output[full] = values[full]
        full_roughness[size] = output

    # Compare chunked outputs with full-image reference.
    for start in range(0, height, chunk_rows):
        stop = min(start + chunk_rows, height)
        read_start = max(0, start - halo)
        read_stop = min(height, stop + halo)

        local_z = z[read_start:read_stop]
        local_valid = valid[read_start:read_stop]
        central = slice(start - read_start, stop - read_start)
        local_bits = expected_support[start:stop]

        grad, grad_full = calculate_gradient(
            local_z,
            local_valid,
            np.arange(read_start + 1, read_stop - 1),
            rasterio.Affine(0.0001666, 0, 0, 0, -0.0001666, 27.8),
            1_737_400.0,
        )

        global_grad_start = read_start + 1
        grad_start = max(start, global_grad_start)
        grad_stop = min(stop, read_stop - 1)

        if grad_stop > grad_start:
            gs = slice(
                grad_start - global_grad_start,
                grad_stop - global_grad_start,
            )
            local_gradient_support = grad_full[gs]
            expected_bits = expected_support[
                grad_start:grad_stop, 1:-1
            ]
            if not np.array_equal(
                local_gradient_support,
                (expected_bits != 255) & ((expected_bits & 1) != 0),
            ):
                raise AssertionError("Gradient support alignment mismatch")

            expected_values = full_gradient[grad_start:grad_stop, 1:-1]
            difference = np.abs(
                grad[gs][local_gradient_support]
                - expected_values[local_gradient_support]
            )
            if difference.size:
                maximum_error = max(maximum_error, float(difference.max()))
            comparisons += 1

        for size in RELIEF_SCALES:
            values, full = calculate_relief(local_z, local_valid, size)
            local_full = full[central]
            expected_full = (local_bits != 255) & ((local_bits & (1 << RELIEF_SCALES.index(size))) != 0)

            if not np.array_equal(local_full, expected_full):
                raise AssertionError(f"Relief support mismatch: {size}x{size}")

            reference = full_relief[size][start:stop]
            difference = np.abs(
                values[central][local_full] - reference[local_full]
            )
            if difference.size:
                maximum_error = max(maximum_error, float(difference.max()))
            comparisons += 1

        for size in ROUGHNESS_SCALES:
            values, full = calculate_detrended_roughness(
                local_z, local_valid, size
            )
            local_full = full[central]
            bit = RELIEF_SCALES.index(size)
            expected_full = (local_bits != 255) & ((local_bits & (1 << bit)) != 0)

            if not np.array_equal(local_full, expected_full):
                raise AssertionError(
                    f"Roughness support mismatch: {size}x{size}"
                )

            reference = full_roughness[size][start:stop]
            difference = np.abs(
                values[central][local_full] - reference[local_full]
            )
            if difference.size:
                maximum_error = max(maximum_error, float(difference.max()))
            comparisons += 1

    if maximum_error > 1e-8:
        raise AssertionError(f"Chunk metric mismatch: {maximum_error}")

    return {
        "status": "PASS",
        "chunk_rows": chunk_rows,
        "halo_rows": halo,
        "metric_chunk_comparisons": comparisons,
        "maximum_absolute_difference": maximum_error,
        "support_windows": list(RELIEF_SCALES),
    }


def check_support_metadata(src, support):
    if (src.width, src.height) != (support.width, support.height):
        raise ValueError("Support raster dimensions differ from source")
    if src.transform != support.transform:
        raise ValueError("Support raster transform differs from source")
    if src.crs != support.crs:
        raise ValueError("Support raster CRS differs from source")
    if support.count != 1 or support.dtypes[0] != "uint8":
        raise ValueError("Expected one-band uint8 support raster")
    if support.nodata != 255:
        raise ValueError("Expected support NoData value 255")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--support", type=Path, default=DEFAULT_SUPPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    parser.add_argument("--minimum-free-gib", type=float, default=MINIMUM_FREE_GIB)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.chunk_rows < 1:
        parser.error("--chunk-rows must be positive")

    if args.self_test:
        print(json.dumps(synthetic_tests(), indent=2))
        return

    source = args.source.expanduser().resolve()
    support_path = args.support.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not source.is_file():
        raise FileNotFoundError(source)
    if not support_path.is_file():
        raise FileNotFoundError(support_path)

    output_dir.mkdir(parents=True, exist_ok=True)

    gradient_path = output_dir / "tmc2_gradient_horn_3x3.tif"
    relief_path = output_dir / "tmc2_local_relief.tif"
    roughness_path = output_dir / "tmc2_detrended_roughness.tif"
    report_path = output_dir / "tmc2_per_pixel_metrics_report.json"

    outputs = [gradient_path, relief_path, roughness_path, report_path]
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Outputs already exist; refusing to overwrite:\n" + "\n".join(existing)
        )

    free_gib = shutil.disk_usage(output_dir).free / (1024 ** 3)
    if free_gib < args.minimum_free_gib:
        raise OSError(
            f"Only {free_gib:.2f} GiB free; "
            f"minimum required is {args.minimum_free_gib:.2f} GiB"
        )

    tests = synthetic_tests()
    print("PASS | synthetic tests |", json.dumps(tests), flush=True)

    with rasterio.open(source) as src, rasterio.open(support_path) as support:
        radius_m = validate_source(src)
        check_support_metadata(src, support)

        height, width = src.height, src.width
        halo = max(RELIEF_SCALES) // 2

        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="float32",
            nodata=NODATA,
            compress="deflate",
            predictor=3,
            zlevel=6,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            BIGTIFF="YES",
            interleave="band",
        )

        gradient_profile = profile.copy()
        gradient_profile.update(count=1)

        relief_profile = profile.copy()
        relief_profile.update(count=len(RELIEF_SCALES))

        roughness_profile = profile.copy()
        roughness_profile.update(count=len(ROUGHNESS_SCALES))

        gradient_counts = 0
        relief_counts = {size: 0 for size in RELIEF_SCALES}
        roughness_counts = {size: 0 for size in ROUGHNESS_SCALES}
        source_valid_count = 0
        support_mismatch_count = 0

        with rasterio.open(gradient_path, "w", **gradient_profile) as grad_dst, \
             rasterio.open(relief_path, "w", **relief_profile) as relief_dst, \
             rasterio.open(roughness_path, "w", **roughness_profile) as rough_dst:

            grad_dst.set_band_description(1, "Horn gradient magnitude, 3x3")
            grad_dst.update_tags(
                units="stored elevation units per horizontal metre",
                interpretation="Not calibrated slope angle",
            )

            for band, size in enumerate(RELIEF_SCALES, start=1):
                relief_dst.set_band_description(
                    band, f"Local relief, {size}x{size}"
                )
                relief_dst.update_tags(
                    band,
                    window_pixels=str(size),
                    units="stored elevation units",
                    method="local maximum minus local minimum",
                )

            for band, size in enumerate(ROUGHNESS_SCALES, start=1):
                rough_dst.set_band_description(
                    band, f"Plane-detrended roughness, {size}x{size}"
                )
                rough_dst.update_tags(
                    band,
                    window_pixels=str(size),
                    units="stored elevation units",
                    method="population RMS of least-squares plane residuals",
                )

            for start in range(0, height, args.chunk_rows):
                stop = min(start + args.chunk_rows, height)
                read_start = max(0, start - halo)
                read_stop = min(height, stop + halo)

                block = src.read(
                    1,
                    window=Window(0, read_start, width, read_stop - read_start),
                    masked=True,
                )
                block_valid = ~np.ma.getmaskarray(block)
                z = np.where(block_valid, block.data, 0.0).astype(np.float64)

                central_start = start - read_start
                central_stop = central_start + stop - start
                central = slice(central_start, central_stop)

                center_valid = block_valid[central]
                support_bits = support.read(
                    1,
                    window=Window(0, start, width, stop - start),
                )

                if not np.array_equal(support_bits == 255, ~center_valid):
                    raise AssertionError(
                        f"Source/support validity mismatch at rows {start}:{stop}"
                    )

                source_valid_count += int(center_valid.sum())

                # Gradient: kernel returns interior rows and columns.
                gradient, gradient_full = calculate_gradient(
                    z,
                    block_valid,
                    np.arange(read_start + 1, read_stop - 1),
                    src.transform,
                    radius_m,
                )

                gradient_start = max(start, read_start + 1)
                gradient_stop = min(stop, read_stop - 1)

                gradient_output = np.full(
                    (stop - start, width), NODATA, dtype=np.float32
                )

                if gradient_stop > gradient_start:
                    gs = slice(
                        gradient_start - (read_start + 1),
                        gradient_stop - (read_start + 1),
                    )
                    local_support = gradient_full[gs]
                    support_window = support_bits[
                        gradient_start - start:gradient_stop - start,
                        1:-1,
                    ]
                    expected_support = (
                        (support_window != 255)
                        & ((support_window & 1) != 0)
                    )

                    if not np.array_equal(local_support, expected_support):
                        raise AssertionError(
                            f"Gradient support mismatch at rows {start}:{stop}"
                        )

                    out_rows = slice(
                        gradient_start - start, gradient_stop - start
                    )
                    grad_values = gradient[gs]
                    target = gradient_output[out_rows, 1:-1]
                    target[local_support] = grad_values[local_support].astype(
                        np.float32
                    )
                    gradient_counts += int(local_support.sum())

                grad_dst.write(
                    gradient_output, 1,
                    window=Window(0, start, width, stop - start),
                )

                # Local relief: six bands.
                for band, size in enumerate(RELIEF_SCALES, start=1):
                    values, full = calculate_relief(z, block_valid, size)
                    local_full = full[central]
                    bit = RELIEF_SCALES.index(size)
                    expected = (support_bits != 255) & ((support_bits & (1 << bit)) != 0)

                    if not np.array_equal(local_full, expected):
                        raise AssertionError(
                            f"Relief {size} support mismatch at rows {start}:{stop}"
                        )

                    output = np.full(
                        (stop - start, width), NODATA, dtype=np.float32
                    )
                    local_values = values[central]
                    output[local_full] = local_values[local_full].astype(
                        np.float32
                    )
                    relief_dst.write(
                        output, band,
                        window=Window(0, start, width, stop - start),
                    )
                    relief_counts[size] += int(local_full.sum())

                # Plane-detrended roughness: four bands.
                for band, size in enumerate(ROUGHNESS_SCALES, start=1):
                    values, full = calculate_detrended_roughness(
                        z, block_valid, size
                    )
                    local_full = full[central]
                    bit = RELIEF_SCALES.index(size)
                    expected = (support_bits != 255) & ((support_bits & (1 << bit)) != 0)

                    if not np.array_equal(local_full, expected):
                        raise AssertionError(
                            f"Roughness {size} support mismatch at rows {start}:{stop}"
                        )

                    output = np.full(
                        (stop - start, width), NODATA, dtype=np.float32
                    )
                    local_values = values[central]
                    output[local_full] = local_values[local_full].astype(
                        np.float32
                    )
                    rough_dst.write(
                        output, band,
                        window=Window(0, start, width, stop - start),
                    )
                    roughness_counts[size] += int(local_full.sum())

                print(
                    f"Processed rows {stop:,}/{height:,} | "
                    f"valid={source_valid_count:,} | "
                    f"gradient={gradient_counts:,}",
                    end="\r",
                    flush=True,
                )

        if source_valid_count != 526400026:
            raise AssertionError(
                f"Unexpected valid pixel count: {source_valid_count}"
            )

        if gradient_counts != 526064467:
            raise AssertionError(
                f"Unexpected gradient support count: {gradient_counts}"
            )

        for size in RELIEF_SCALES:
            if relief_counts[size] != int(
                json.loads(
                    Path("/tmp/tmc2_terrain_support/tmc2_window_support_report.json")
                    .read_text()
                )["supported_pixel_counts"][str(size)]
            ):
                raise AssertionError(f"Relief count mismatch at {size}x{size}")

        for size in ROUGHNESS_SCALES:
            if roughness_counts[size] != relief_counts[size]:
                raise AssertionError(
                    f"Roughness count mismatch at {size}x{size}"
                )

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "support_raster": str(support_path),
        "dimensions": [width, height],
        "grid": "Native TMC-2 grid; no resampling",
        "chunk_rows": args.chunk_rows,
        "halo_rows": halo,
        "dtype": "float32",
        "nodata": NODATA,
        "compression": "DEFLATE",
        "source_modified": False,
        "vertical_units": "UNRESOLVED",
        "synthetic_tests": tests,
        "support_mismatches": support_mismatch_count,
        "valid_source_pixels": source_valid_count,
        "outputs": {
            "gradient": {
                "path": str(gradient_path),
                "bands": 1,
                "support_count": gradient_counts,
                "units": "stored elevation units per horizontal metre",
                "not_calibrated_slope": True,
            },
            "local_relief": {
                "path": str(relief_path),
                "band_windows": list(RELIEF_SCALES),
                "support_counts": {
                    str(k): v for k, v in relief_counts.items()
                },
                "units": "stored elevation units",
            },
            "detrended_roughness": {
                "path": str(roughness_path),
                "band_windows": list(ROUGHNESS_SCALES),
                "support_counts": {
                    str(k): v for k, v in roughness_counts.items()
                },
                "units": "stored elevation units",
            },
        },
        "interpretation_limits": [
            "Stored vertical units and calibration are unresolved.",
            "Gradient is not a calibrated slope angle.",
            "Relief and roughness are terrain descriptors, not hazard labels.",
            "Complete-window support describes data availability, not elevation accuracy.",
            "Float32 output introduces rounding relative to Float64 calculations.",
            "No super-resolution or resampling is performed.",
        ],
    }

    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\n========== PER-PIXEL TERRAIN METRICS COMPLETE ==========")
    print("Gradient:", gradient_path)
    print("Local relief:", relief_path)
    print("Detrended roughness:", roughness_path)
    print("Report:", report_path)
    print("Source DEM modified: NO")


if __name__ == "__main__":
    main()
