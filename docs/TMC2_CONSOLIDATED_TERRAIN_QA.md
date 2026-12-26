# Chandrayaan-2 TMC-2 Consolidated Terrain QA

Status: Consolidated historical QA results
Date: 2026-12-26
Source: Native Chandrayaan-2 TMC-2 derived DTM
Nominal source sampling: 5 m × 5 m
Source grid: Preserved; no resampling
Target project grid: 1 m output grid (5× per dimension)

## 1. Purpose and scope

This document consolidates existing terrain-quality diagnostics and
independently verified spatial-support assessments for the native
TMC-2 DEM.

It is a data-quality and terrain-characterization report. It is not
a calibrated lunar hazard map, an elevation-accuracy certification,
or evidence of true 1 m observed spatial resolution.

The original source DEM was not modified.

## 2. Source dataset

Source product:
`ch2_tmc_ndn_20191125T0749024692_d_dtm_d18`

Dimensions: 5,371 columns × 162,294 rows
Total pixels: 871,681,074
Data type: Int16
Source NoData: -32768
Valid pixels: 526,400,026
NoData pixels: 345,281,048
Valid fraction: 60.3890622%
NoData fraction: 39.6109378%

The source metadata describes nominal 5 m sampling. This does not
establish a uniform 5 m effective resolution or per-pixel accuracy.

## 3. Gradient / slope-related diagnostic

Method: Mask-aware 3×3 Horn gradient, with east-west ground spacing
adjusted for latitude using the lunar spheroid.

Complete 3×3 valid neighborhoods: 526,064,467 pixels.

The reported gradient values are in stored elevation units per
horizontal metre. Because vertical units and calibration remain
unresolved, these values must not be interpreted as calibrated
slope angles.

| Statistic | Gradient |
|---|---:|
| P50 | 0.1745 |
| P75 | 0.2845 |
| P90 | 0.4475 |
| P95 | 0.5965 |
| P98 | 0.8255 |
| P99 | 1.0175 |
| P99.5 | 1.2125 |
| P99.9 | 1.6855 |
| P99.99 | 2.7715 |
| Maximum | 49.323422 |

Threshold counts:

| Threshold | Pixels above threshold | Percentage of valid source pixels |
|---|---:|---:|
| >0.25 | 159,223,843 | 30.266983% |
| >0.5 | 40,876,184 | 7.770185% |
| >1.0 | 5,572,457 | 1.059273% |
| >2.0 | 215,015 | 0.040872% |
| >3.0 | 39,494 | 0.007507% |

These are terrain-gradient diagnostics, not hazard thresholds.

## 4. Multiscale local relief

Local relief is reported in stored elevation units. It is not a
calibrated height uncertainty or hazard score.

| Window | P50 | P75 | P90 | P95 | P99 | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| 3×3 | 2 | 4 | 6 | 7 | 13 | 607 |
| 5×5 | 4 | 7 | 11 | 14 | 23 | 753 |
| 11×11 | 10 | 16 | 25 | 32 | 46 | 763 |
| 21×21 | 18 | 30 | 49 | 62 | 82 | 785 |
| 51×51 | 42 | 71 | 119 | 150 | 193 | 820 |
| 101×101 | 79 | 135 | 230 | 294 | 379 | 931 |

## 5. Plane-detrended roughness

Plane-detrended roughness is reported in stored elevation units.

| Window | P50 | P75 | P90 | P95 | P99 | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| 11×11 | 1.0 | 1.3 | 1.9 | 2.4 | 3.8 | 192.94 |
| 21×21 | 1.6 | 2.1 | 3.1 | 4.0 | 6.2 | 168 |
| 51×51 | 2.6 | 3.5 | 5.0 | 6.2 | 9.5 | 272.15 |
| 101×101 | 4.5 | 6.2 | 8.6 | 10.7 | 16.7 | 192.8 |

## 6. NoData proximity and 3×3 support

The existing terrain-support generator uses the OpenCV precise
Euclidean distance transform.

- Distance is measured between source pixel centres.
- Values are capped at 101 source pixels.
- Complete 3×3 support requires distance greater than √2 pixels
  and an interior raster location.
- Raster-edge pixels without a complete neighborhood are assigned
  insufficient support.

Distance thresholds:

| Distance threshold | Valid pixels within threshold | Percentage of valid pixels |
|---|---:|---:|
| ≤1 px | 330,729 | 0.0628% |
| ≤2 px | 661,460 | 0.1257% |
| ≤5 px | 1,653,681 | 0.3141% |
| ≤10 px | 3,307,326 | 0.6283% |
| ≤20 px | 6,614,150 | 1.2565% |
| ≤50 px | 16,529,883 | 3.1402% |
| ≤100 px | 33,040,820 | 6.2768% |

These distances are in source pixels, not metres. Ground distance
varies with latitude because the source grid is geographic.

The distance-threshold counts measure proximity to source NoData.
They do not independently exclude incomplete neighborhoods at the
outer raster boundary. The categorical support classes additionally
exclude valid pixels without complete 3×3 support, including raster
edges. Therefore, subtracting the distance-threshold counts directly
to reproduce support-class counts is not valid.

### Existing 3×3 terrain-support classes

| Class | Meaning | Pixels |
|---:|---|---:|
| 0 | Source NoData | 345,281,048 |
| 1 | Valid, insufficient complete 3×3 support | 335,559 |
| 2 | Supported, distance ≤5 px | 1,318,143 |
| 3 | Supported, distance >5 and ≤10 px | 1,653,633 |
| 4 | Supported, distance >10 and ≤20 px | 3,306,815 |
| 5 | Supported, distance >20 and ≤50 px | 9,915,733 |
| 6 | Supported, distance >50 and ≤100 px | 16,510,937 |
| 7 | Supported, distance >100 px | 493,359,206 |

Class 7 means the distance exceeds the reporting threshold. It does
not store the exact distance beyond 101 pixels.

## 7. Exact square-window support

A separate support raster stores six complete-neighborhood masks
as bits in a UInt8 GeoTIFF.

| Bit | Window | Supported pixels | Percentage of valid source pixels |
|---:|---:|---:|---:|
| 0 | 3×3 | 526,064,467 | 99.936254% |
| 1 | 5×5 | 525,728,945 | 99.872515% |
| 2 | 11×11 | 524,722,550 | 99.681331% |
| 3 | 21×21 | 523,045,638 | 99.362768% |
| 4 | 51×51 | 518,016,919 | 98.407465% |
| 5 | 101×101 | 509,640,608 | 96.816220% |

A bit is set only when every cell in the complete square
neighborhood is valid. Outside-raster cells are treated as invalid.
Output value 255 represents source NoData.

The support counts are monotonically non-increasing with increasing
window size.

### Verification status

- Synthetic chunk comparisons: zero mismatches for all six windows.
- Small GeoTIFF integration test: PASS.
- Full-raster independent verification: PASS.
- Source NoData correspondence errors: zero.
- Support-mask mismatches: zero for all six windows.
- CRS, affine transform and dimensions: exact.
- Source DEM modified: No.

## 8. Known data-pattern anomaly

A localized row-transition pattern was identified near:

- Rows: approximately 86,535, 86,614, 86,694 and 86,773.
- Columns: approximately 840–944.

This remains an unresolved data-pattern anomaly. It has not been
classified as a processing artefact, geological feature or hazard.

The source DEM must remain unchanged. Any future investigation
should preserve the original data and document evidence separately.

## 9. Terrain-support interpretation

The support masks measure the availability of valid source cells
around a location. They do not measure:

- Stereo reconstruction confidence.
- Vertical accuracy or uncertainty.
- Effective spatial resolution.
- Geological stability.
- Traversability or hazard probability.
- The reliability of inferred 1 m detail.

Gradient, local relief and roughness are complementary terrain
descriptors. None should independently determine a hazard label.

## 10. Calibration, accuracy and resolution limitations

The following issues remain unresolved and must accompany any
downstream model or map:

1. Source vertical units and height convention have not been
   independently established.
2. The source metadata reports unusually large height-accuracy
   standard-deviation and RMSE values; these cannot be ignored
   or silently treated as typographical errors.
3. Planimetric accuracy may vary where lunar control is inadequate.
4. Effective spatial resolution has not been independently
   established.
5. Terrain metrics use stored elevation values and are not
   calibrated physical hazard measurements.
6. A 1 m output grid is a grid-spacing target, not proof of
   1 m observed spatial detail.

## 11. Independent reference data

The available LROC NAC DTM tile has nominal 3 m/pixel sampling.
It is not a true 1 m reference.

Its vertical units and height convention have not been established
as compatible with TMC-2. Raw elevation differences must therefore
not be reported as calibrated vertical errors.

The LROC confidence raster must be retained when any future
comparison is performed. Shadowed, saturated, suspicious,
interpolated/extrapolated and successfully correlated classes
must not be treated as equivalent-quality observations.

Independent reference compatibility remains a gate before
training-pair generation and model validation.

## 12. Provenance and artifacts

Existing terrain measurements:
- `docs/DEM_TERRAIN_QA_REPORT.md`

NoData proximity and 3×3 support:
- `ml/build_tmc2_terrain_support.py`
- `docs/TMC2_TERRAIN_SUPPORT_QA.md`
- `/tmp/tmc2_terrain_support/tmc2_nodata_distance_101px.tif`
- `/tmp/tmc2_terrain_support/tmc2_terrain_support_qa.tif`
- `/tmp/tmc2_terrain_support/tmc2_terrain_support_report.json`

Exact square-window support:
- `ml/build_tmc2_window_support.py`
- `docs/TMC2_WINDOW_SUPPORT_QA.md`
- `/tmp/tmc2_terrain_support/tmc2_window_support_qa.tif`
- `/tmp/tmc2_terrain_support/tmc2_window_support_report.json`

The two JSON reports were inspected on 2026-12-26. They describe
the same source dimensions and valid-pixel count. Their output
rasters were generated outside Git.

The original gradient, local-relief and roughness diagnostic
generators were not found in the current repository or the
searched temporary directories. Their statistics above are
retained as historical measured results; this document does not
claim to regenerate them.

## 13. Decision gate

Terrain QA consolidation is complete as a documentation step.

Do not begin model training or claim validated super-resolution
until the following gates are addressed:

1. Resolve source vertical-unit and height-convention compatibility.
2. Establish usable independent high-resolution reference data.
3. Define spatially separated training, validation and test regions.
4. Preserve source NoData, confidence and support masks.
5. Establish interpolation baselines before CNN and Swin Transformer
   comparisons.
6. Evaluate elevation, gradient, terrain consistency and uncertainty.
7. Report 1 m grid spacing separately from actual observed resolution.

Primary project objective remains native TMC-2 nominal 5 m sampling
to a 1 m output grid (5× per dimension). The auxiliary 10 m → 5 m
workflow is not the primary training or validation pipeline.
