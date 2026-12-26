# TMC-2 Terrain Support QA

Status: Completed and independently verified
Source: Native Chandrayaan-2 TMC-2 DEM
Source sampling: 5 m nominal
Output grid: Unchanged native source grid
Date: 2026-12-26

## 1. Purpose

Quantify the spatial support available for terrain analysis near source
NoData boundaries. This is a data-quality assessment, not a hazard map.

## 2. Source

- Dimensions: 5,371 × 162,294
- Total pixels: 871,681,074
- Data type: Int16
- NoData: -32768
- Valid pixels: 526,400,026
- NoData pixels: 345,281,048

## 3. Method

Implementation: `ml/build_tmc2_terrain_support.py`

- Chunked processing: 512 rows.
- Distance algorithm: OpenCV Euclidean distance transform,
  `DIST_L2` with `DIST_MASK_PRECISE`.
- Distance measured in source pixels to the nearest source NoData
  pixel centre.
- Distance values capped at 101 pixels.
- Complete 3×3 support requires distance strictly greater than
  √2 pixels and an interior raster location.
- Raster-edge pixels are assigned insufficient support.
- Source elevation values are not modified or resampled.

## 4. Terrain-support classes

| Class | Definition | Pixels |
|---:|---|---:|
| 0 | Source NoData | 345,281,048 |
| 1 | Valid, insufficient complete 3×3 support | 335,559 |
| 2 | Supported, distance ≤5 pixels | 1,318,143 |
| 3 | Supported, distance >5 and ≤10 pixels | 1,653,633 |
| 4 | Supported, distance >10 and ≤20 pixels | 3,306,815 |
| 5 | Supported, distance >20 and ≤50 pixels | 9,915,733 |
| 6 | Supported, distance >50 and ≤100 pixels | 16,510,937 |
| 7 | Supported, distance >100 pixels | 493,359,206 |

## 5. Independent verification

- Full-image synthetic reference comparison: maximum error 0.
- Random-mask, chunk-boundary, distance-cap and raster-edge tests passed.
- Source-mask mismatches: 0.
- Distance-range and NoData errors: 0.
- Independently recomputed class mismatches: 0.
- Class counts match the generated report exactly.
- Both output rasters preserve source dimensions, CRS and affine transform.
- Source DEM modified: No.

## 6. Outputs

Generated outside Git at `/tmp/tmc2_terrain_support/`:

- `tmc2_nodata_distance_101px.tif`
- `tmc2_terrain_support_qa.tif`
- `tmc2_terrain_support_report.json`

The output rasters are reproducible using the committed script and
the original source DEM.

## 7. Interpretation and limitations

- Distance is expressed in source pixels, not metres.
- Class 7 means distance exceeds the 100-pixel reporting threshold;
  it does not encode a measured distance beyond 101 pixels.
- Support classes describe NoData proximity and local neighbourhood
  availability only.
- They do not establish elevation accuracy, terrain safety, geological
  interpretation or hazard probability.
- They do not establish true 1 m spatial resolution.
- No model training data or validation pairs are created by this step.
