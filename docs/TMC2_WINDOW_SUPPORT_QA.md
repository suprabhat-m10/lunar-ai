# Native TMC-2 Square-Window Support QA

## 1. Objective

Generate exact neighbourhood-support masks for the native Chandrayaan-2 TMC-2 DEM.

A pixel is supported for a given window only when every cell in its complete square neighbourhood is valid in the source DEM.

This is a geometric data-support assessment. It is not a calibrated terrain-confidence score, elevation-accuracy estimate, or hazard map.

## 2. Source

- Product: Chandrayaan-2 TMC-2 derived DTM
- Source file: ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif
- Dimensions: 5,371 columns × 162,294 rows
- Total pixels: 871,681,074
- Valid source pixels: 526,400,026
- Source NoData pixels: 345,281,048
- Nominal source sampling: 5 m × 5 m

The source DEM is opened read-only and is not modified.

## 3. Method

Generator: `ml/build_tmc2_window_support.py`

The generator constructs a one-byte source-validity mask and applies exact rectangular morphological erosion using OpenCV:

- Kernel: square, all-ones kernel
- Operation: `cv2.erode`
- Border mode: `BORDER_CONSTANT`
- Border value: 0 (invalid)
- Chunk height: 512 rows
- Row halo: half the window size on both sides

The row halo preserves equivalence with full-image erosion at chunk boundaries. Raster boundaries are treated as invalid outside the available raster.

The output is a single-band UInt8 GeoTIFF. Six support masks are packed into its six least-significant bits.

## 4. Bit definitions

| Bit | Window | Meaning when set |
|---:|---:|---|
| 0 | 3×3 | Complete 3×3 neighbourhood is valid |
| 1 | 5×5 | Complete 5×5 neighbourhood is valid |
| 2 | 11×11 | Complete 11×11 neighbourhood is valid |
| 3 | 21×21 | Complete 21×21 neighbourhood is valid |
| 4 | 51×51 | Complete 51×51 neighbourhood is valid |
| 5 | 101×101 | Complete 101×101 neighbourhood is valid |

Output value 255 is reserved for source NoData. It is not a support bitmask value.

## 5. Full-raster results

| Window | Supported pixels | Percentage of valid source pixels |
|---|---:|---:|
| 3×3 | 526,064,467 | 99.936254% |
| 5×5 | 525,728,945 | 99.872515% |
| 11×11 | 524,722,550 | 99.681331% |
| 21×21 | 523,045,638 | 99.362768% |
| 51×51 | 518,016,919 | 98.407465% |
| 101×101 | 509,640,608 | 96.816220% |

Support counts are monotonically non-increasing as window size grows.

## 6. Verification

### Synthetic chunk tests

All six window sizes were compared against full-image erosion on synthetic masks.

Result: zero mismatches for every window.

### Small GeoTIFF integration test

Verified:
- Output pixels against independently calculated erosion.
- Source NoData preservation.
- CRS and affine transform.
- UInt8 output and NoData metadata.
- Report dimensions, counts, and bit definitions.
- Source-file SHA-256 unchanged.

Result: PASS.

### Full-raster independent verification

The complete output was independently recomputed and checked against the source validity mask.

| Check | Result |
|---|---|
| Total pixel count | 871,681,074 — exact |
| Valid source pixel count | 526,400,026 — exact |
| NoData correspondence errors | 0 |
| 3×3 support mismatches | 0 |
| 5×5 support mismatches | 0 |
| 11×11 support mismatches | 0 |
| 21×21 support mismatches | 0 |
| 51×51 support mismatches | 0 |
| 101×101 support mismatches | 0 |
| Reported support counts | Exact |
| CRS and affine transform | Exact |
| Support monotonicity | PASS |

Full-raster verification result: PASS.

## 7. Output artifacts

Generated outside the Git repository:

- `/tmp/tmc2_terrain_support/tmc2_window_support_qa.tif`
- `/tmp/tmc2_terrain_support/tmc2_window_support_report.json`

The GeoTIFF preserves the source dimensions, CRS, and affine transform. The JSON report records source metadata, bit definitions, counts, and processing details.

## 8. Interpretation and limitations

- A set bit means the complete square neighbourhood contains valid source cells; it does not establish elevation accuracy.
- A clear bit at a valid pixel indicates insufficient complete neighbourhood support for that window.
- The masks do not measure stereo reconstruction quality, vertical uncertainty, or effective spatial resolution.
- The masks do not classify terrain hazards.
- The 1 m target grid and any future super-resolution output require separate validation. These masks do not establish 1 m observed detail.
- Source NoData remains distinct from valid pixels with insufficient neighbourhood support.

## 9. Reproducibility

Run from the project root:

`python3 -u ml/build_tmc2_window_support.py`

Optional arguments:

`python3 -u ml/build_tmc2_window_support.py --source /path/to/source_dem.tif --output-dir /path/to/output`
