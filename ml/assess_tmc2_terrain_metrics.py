#!/usr/bin/env python3
"""Read-only, chunked global terrain metrics for native Chandrayaan-2 TMC-2 DEM."""

import argparse
import json
import re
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
DEFAULT_OUTPUT = Path(
    "/tmp/tmc2_terrain_metrics/tmc2_terrain_metrics_report.json"
)

CHUNK_ROWS = 256
RELIEF_SCALES = (3, 5, 11, 21, 51, 101)
ROUGHNESS_SCALES = (11, 21, 51, 101)
GRADIENT_BIN_WIDTH = 0.001
ROUGHNESS_BIN_WIDTH = 0.1
GRADIENT_THRESHOLDS = (0.25, 0.5, 1.0, 2.0, 3.0)


class Histogram:
    """Dynamically sized histogram with complete-count nearest-rank percentiles."""

    def __init__(self, bin_width):
        self.bin_width = float(bin_width)
        self.counts = np.zeros(1, dtype=np.uint64)
        self.count = 0
        self.maximum = None

    def add(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0:
            return
        if not np.isfinite(values).all():
            raise ValueError("Non-finite metric value encountered")

        indices = np.floor(
            np.maximum(values, 0.0) / self.bin_width
        ).astype(np.int64)

        needed = int(indices.max()) + 1
        if needed > self.counts.size:
            grown = np.zeros(needed, dtype=np.uint64)
            grown[:self.counts.size] = self.counts
            self.counts = grown

        self.counts += np.bincount(
            indices, minlength=self.counts.size
        ).astype(np.uint64)

        self.count += int(values.size)
        value_max = float(values.max())
        self.maximum = (
            value_max if self.maximum is None
            else max(self.maximum, value_max)
        )

    def percentile(self, percentile):
        if self.count == 0:
            return None

        rank = max(
            1, int(np.ceil(percentile * self.count / 100.0))
        )
        cumulative = np.cumsum(self.counts, dtype=np.uint64)
        index = int(np.searchsorted(cumulative, rank, side="left"))

        return {
            "bin_lower": index * self.bin_width,
            "bin_upper_exclusive": (index + 1) * self.bin_width,
            "rank": rank,
        }

    def summary(self, percentiles):
        return {
            "count": self.count,
            "bin_width": self.bin_width,
            "percentiles": {
                str(p): self.percentile(p) for p in percentiles
            },
            "maximum_exact": self.maximum,
            "histogram_discarded_count": 0,
            "percentile_method": (
                "Nearest-rank; dynamically extended histogram with no "
                "fixed upper limit; no values discarded; "
                "percentiles reported as bin intervals."
            ),
        }


def moon_radius_from_wkt(crs):
    if crs is None:
        raise ValueError("Source CRS is required")

    match = re.search(
        r'SPHEROID\[[^,]+,\s*([0-9.eE+-]+)',
        crs.to_wkt(),
    )
    if not match:
        raise ValueError("Could not identify spheroid radius")

    radius = float(match.group(1))
    if not np.isclose(radius, 1_737_400.0, rtol=0, atol=1e-6):
        raise ValueError(f"Unexpected lunar spheroid radius: {radius}")

    return radius


def validate_source(src):
    if src.count != 1:
        raise ValueError(f"Expected one band; found {src.count}")
    if src.nodata is None:
        raise ValueError("Explicit source NoData is required")
    if src.dtypes[0] != "int16":
        raise ValueError(f"Expected Int16; found {src.dtypes[0]}")

    t = src.transform
    if not (np.isclose(t.b, 0) and np.isclose(t.d, 0)):
        raise ValueError("Rotated/sheared grids are not supported")
    if t.a == 0 or t.e == 0 or t.e >= 0:
        raise ValueError("Expected nonzero longitude spacing and north-up latitude spacing")

    return moon_radius_from_wkt(src.crs)


def support_mask(valid, size):
    count = cv2.boxFilter(
        valid.astype(np.float64),
        cv2.CV_64F,
        (size, size),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    return count == float(size * size)


def calculate_gradient(z, valid, global_rows, transform, radius_m):
    full = support_mask(valid, 3)

    z1, z2, z3 = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    z4, z6 = z[1:-1, :-2], z[1:-1, 2:]
    z7, z8, z9 = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]

    gx_num = (z3 + 2.0 * z6 + z9) - (z1 + 2.0 * z4 + z7)
    gy_num = (z7 + 2.0 * z8 + z9) - (z1 + 2.0 * z2 + z3)

    latitude = (
        transform.f
        + (global_rows.astype(np.float64) + 0.5) * transform.e
    )
    if np.any(np.abs(latitude) >= 90.0):
        raise ValueError("Latitude reaches a pole")

    dx = (
        radius_m
        * np.cos(np.deg2rad(latitude))
        * np.deg2rad(abs(transform.a))
    )
    dy = radius_m * np.deg2rad(abs(transform.e))

    gx = gx_num / (8.0 * dx[:, None])
    gy = gy_num / (8.0 * dy)

    return np.hypot(gx, gy), full[1:-1, 1:-1]


def calculate_relief(z, valid, size):
    kernel = np.ones((size, size), dtype=np.uint8)

    high = cv2.dilate(
        np.where(valid, z, -np.inf),
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=-np.inf,
    )
    low = cv2.erode(
        np.where(valid, z, np.inf),
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=np.inf,
    )

    return high - low, support_mask(valid, size)


def calculate_detrended_roughness(z, valid, size):
    radius = size // 2
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    ones = np.ones(size, dtype=np.float64)

    n = float(size * size)
    sxx = n * (size * size - 1) / 12.0

    sum_z = cv2.boxFilter(
        z, cv2.CV_64F, (size, size),
        normalize=False, borderType=cv2.BORDER_CONSTANT,
    )
    sum_z2 = cv2.boxFilter(
        z * z, cv2.CV_64F, (size, size),
        normalize=False, borderType=cv2.BORDER_CONSTANT,
    )

    # Separable filters are equivalent to the validated full 2D
    # coordinate-weighted least-squares kernels.
    sum_xz = cv2.sepFilter2D(
        z, cv2.CV_64F, offsets, ones,
        borderType=cv2.BORDER_CONSTANT,
    )
    sum_yz = cv2.sepFilter2D(
        z, cv2.CV_64F, ones, offsets,
        borderType=cv2.BORDER_CONSTANT,
    )

    sse = (
        sum_z2
        - sum_z * sum_z / n
        - sum_xz * sum_xz / sxx
        - sum_yz * sum_yz / sxx
    )

    return np.sqrt(np.maximum(sse, 0.0) / n), support_mask(valid, size)


def synthetic_tests():
    rng = np.random.default_rng(20261226)
    height, width = 181, 197
    yy, xx = np.mgrid[:height, :width]

    plane_noise = (
        1200.0 + 0.7 * xx - 0.35 * yy
        + rng.normal(0, 1.5, (height, width))
    )

    valid = np.ones((height, width), dtype=bool)
    valid[35:42, 71:83] = False
    valid[120:129, 10:18] = False
    z = np.where(valid, plane_noise, 0.0).astype(np.float64)

    checked = 0
    maximum_difference = 0.0

    for size in ROUGHNESS_SCALES:
        values, full = calculate_detrended_roughness(z, valid, size)
        radius = size // 2

        for row, col in ((90, 100), (65, 45)):
            if not full[row, col]:
                continue

            patch = z[
                row-radius:row+radius+1,
                col-radius:col+radius+1,
            ]
            py, px = np.mgrid[-radius:radius+1, -radius:radius+1]
            design = np.column_stack((
                np.ones(size * size), px.ravel(), py.ravel()
            ))

            coefficients, *_ = np.linalg.lstsq(
                design, patch.ravel(), rcond=None
            )
            direct = float(np.sqrt(np.mean(
                (patch.ravel() - design @ coefficients) ** 2
            )))

            difference = abs(float(values[row, col]) - direct)
            maximum_difference = max(maximum_difference, difference)

            if difference > 1e-7:
                raise AssertionError(
                    f"Least-squares mismatch at {size}x{size}: {difference}"
                )
            checked += 1

    for size in RELIEF_SCALES:
        expected = support_mask(valid, size)
        radius = size // 2
        actual = np.zeros_like(expected)

        for start in range(0, height, 23):
            stop = min(start + 23, height)
            read_start = max(0, start - radius)
            read_stop = min(height, stop + radius)

            local = support_mask(
                valid[read_start:read_stop], size
            )
            actual[start:stop] = local[
                start-read_start:start-read_start+stop-start
            ]

        if not np.array_equal(actual, expected):
            raise AssertionError(f"Chunk support mismatch at {size}x{size}")

    # Verify Horn gradient on a plane with known pixel-space derivatives.
    gradient_transform = rasterio.Affine(0.001, 0, 0, 0, -0.001, 20)
    plane = (2.0 * xx + 3.0 * yy).astype(np.float64)
    plane_valid = np.ones_like(plane, dtype=bool)
    rows = np.arange(1, height - 1)

    gradient, gradient_support = calculate_gradient(
        plane, plane_valid, rows, gradient_transform, 1_737_400.0
    )

    dx = 1_737_400.0 * np.cos(np.deg2rad(20 - (rows + 0.5) * 0.001)) * np.deg2rad(0.001)
    dy = 1_737_400.0 * np.deg2rad(0.001)
    expected_gradient = np.hypot(2.0 / dx, 3.0 / dy)

    gradient_error = float(np.max(np.abs(
        gradient[:, 50] - expected_gradient
    )))
    if gradient_error > 1e-10 or not gradient_support.all():
        raise AssertionError(f"Horn gradient synthetic test failed: {gradient_error}")

    return {
        "least_squares_comparisons": checked,
        "maximum_absolute_difference": maximum_difference,
        "chunked_support_scales": list(RELIEF_SCALES),
        "horn_gradient_maximum_absolute_error": gradient_error,
        "status": "PASS",
    }


def assess(source_path, output_path, chunk_rows):
    source_path = source_path.expanduser().resolve()
    output_path = output_path.expanduser()

    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    tests = synthetic_tests()
    print("PASS | synthetic tests |", json.dumps(tests))

    gradient_hist = Histogram(GRADIENT_BIN_WIDTH)
    gradient_threshold_counts = {
        str(t): 0 for t in GRADIENT_THRESHOLDS
    }

    relief_hist = {
        size: Histogram(1.0) for size in RELIEF_SCALES
    }
    rough_hist = {
        size: Histogram(ROUGHNESS_BIN_WIDTH)
        for size in ROUGHNESS_SCALES
    }

    support_counts = {size: 0 for size in RELIEF_SCALES}
    source_valid_count = 0
    source_nodata_count = 0

    with rasterio.open(source_path) as src:
        radius_m = validate_source(src)
        height, width = src.height, src.width
        transform = src.transform
        halo = max(RELIEF_SCALES) // 2

        metadata = {
            "width": width,
            "height": height,
            "band_count": src.count,
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
            "crs": str(src.crs),
            "crs_wkt": src.crs.to_wkt(),
            "transform": list(transform),
            "bounds": list(src.bounds),
            "resolution_angular": list(src.res),
            "units": list(src.units),
            "scales": list(src.scales),
            "offsets": list(src.offsets),
            "lunar_spheroid_radius_m": radius_m,
        }

        for start in range(0, height, chunk_rows):
            stop = min(start + chunk_rows, height)
            read_start = max(0, start - halo)
            read_stop = min(height, stop + halo)

            block = src.read(
                1,
                window=Window(
                    0, read_start, width, read_stop-read_start
                ),
                masked=True,
            )

            block_valid = ~np.ma.getmaskarray(block)
            z = np.where(
                block_valid, block.data, 0.0
            ).astype(np.float64)

            central_start = start - read_start
            central_stop = central_start + stop - start
            central = slice(central_start, central_stop)

            central_valid = block_valid[central]
            source_valid_count += int(central_valid.sum())
            source_nodata_count += int(
                central_valid.size - central_valid.sum()
            )

            # Horn gradient: output rows/columns correspond to [1:-1].
            gradient, gradient_support = calculate_gradient(
                z,
                block_valid,
                np.arange(read_start + 1, read_stop - 1),
                transform,
                radius_m,
            )

            gradient_start = max(start, read_start + 1)
            gradient_stop = min(stop, read_stop - 1)

            if gradient_stop > gradient_start:
                gs = slice(
                    gradient_start - (read_start + 1),
                    gradient_stop - (read_start + 1),
                )
                values = gradient[gs][gradient_support[gs]]
                gradient_hist.add(values)

                for threshold in GRADIENT_THRESHOLDS:
                    gradient_threshold_counts[str(threshold)] += int(
                        np.count_nonzero(values > threshold)
                    )

            for size in RELIEF_SCALES:
                relief, full = calculate_relief(z, block_valid, size)
                radius = size // 2

                rows = slice(central_start, central_stop)
                cols = slice(radius, width - radius)

                local_full = full[rows, cols]
                local_values = relief[rows, cols][local_full]

                # Int16 source values make local relief integer-valued.
                rounded = np.rint(local_values).astype(np.int32)
                relief_hist[size].add(rounded)
                support_counts[size] += int(local_values.size)

            for size in ROUGHNESS_SCALES:
                roughness, full = calculate_detrended_roughness(
                    z, block_valid, size
                )
                radius = size // 2

                rows = slice(central_start, central_stop)
                cols = slice(radius, width - radius)
                values = roughness[rows, cols][full[rows, cols]]

                rough_hist[size].add(values)

            print(
                f"Processed rows {stop:,}/{height:,}",
                end="\r",
                flush=True,
            )

    if source_valid_count + source_nodata_count != width * height:
        raise AssertionError("Source valid/NoData counts do not balance")

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "ml/assess_tmc2_terrain_metrics.py",
        "read_only": True,
        "source": (
            str(Path("~") / source_path.relative_to(Path.home()))
            if source_path.is_relative_to(Path.home())
            else source_path.name
        ),
        "source_size_bytes": source_path.stat().st_size,
        "metadata": metadata,
        "processing": {
            "chunk_rows": chunk_rows,
            "maximum_halo_rows": halo,
            "numpy_version": np.__version__,
            "rasterio_version": rasterio.__version__,
            "opencv_version": cv2.__version__,
            "source_modified": False,
        },
        "integrity": {
            "total_pixels": width * height,
            "valid_pixels": source_valid_count,
            "nodata_pixels": source_nodata_count,
            "valid_fraction": source_valid_count / (width * height),
        },
        "gradient": {
            "method": (
                "Mask-aware 3x3 Horn gradient; east-west spacing "
                "varies with lunar latitude."
            ),
            "units": (
                "Stored elevation units per horizontal metre; "
                "not calibrated slope."
            ),
            "support_count": gradient_hist.count,
            "histogram": gradient_hist.summary(
                (50, 75, 90, 95, 98, 99, 99.5, 99.9, 99.99)
            ),
            "threshold_counts_strictly_greater_than": gradient_threshold_counts,
        },
        "local_relief": {
            "method": (
                "Square-window local maximum minus local minimum; "
                "complete valid window required."
            ),
            "units": "Stored elevation units",
            "scales": {
                str(size): {
                    **relief_hist[size].summary((50, 75, 90, 95, 99)),
                    "complete_window_count": support_counts[size],
                }
                for size in RELIEF_SCALES
            },
        },
        "plane_detrended_roughness": {
            "method": (
                "Least-squares local plane; population standard "
                "deviation of residuals; complete valid square window required."
            ),
            "units": "Stored elevation units",
            "scales": {
                str(size): rough_hist[size].summary((50, 75, 90, 95, 99))
                for size in ROUGHNESS_SCALES
            },
        },
        "interpretation_limits": [
            "Stored vertical units and calibration are unspecified.",
            "Gradient values are not calibrated slope angles.",
            "Relief and detrended roughness are terrain descriptors, not hazard labels.",
            "The output remains on the native TMC-2 grid; no resampling or super-resolution is performed.",
            "No per-pixel metric rasters are written by this assessment.",
        ],
        "synthetic_tests": tests,
    }

    output_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\n========== TERRAIN METRICS COMPLETE ==========")
    print("Report:", output_path)
    print("Valid source pixels:", f"{source_valid_count:,}")
    print("Gradient support:", f"{gradient_hist.count:,}")

    for size in RELIEF_SCALES:
        print(f"Relief {size:3}x{size:<3} support: {support_counts[size]:,}")

    for size in ROUGHNESS_SCALES:
        print(f"Roughness {size:3}x{size:<3} support: {rough_hist[size].count:,}")

    print("Source DEM modified: NO")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.chunk_rows < 1:
        parser.error("--chunk-rows must be positive")

    if args.self_test:
        print(json.dumps(synthetic_tests(), indent=2))
        return

    assess(args.source, args.output, args.chunk_rows)


if __name__ == "__main__":
    main()
