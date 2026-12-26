# Chandrayaan-2 TMC-2 DEM — Terrain Quality Assessment

**Status:** Interim native-DEM QA baseline
**Assessment date:** 26 December 2026
**Source acquisition:** 25 November 2019

> This report documents measured raster properties. It does not certify absolute elevation accuracy, effective spatial resolution, geological interpretation, or hazard probability. The source DEM has not been modified.

## 1. Executive summary

The source is a partially populated TMC-2 DTM with approximately 5 m nominal grid spacing near the scene centre. It contains substantial internal NoData coverage and limited contact between valid pixels and the rectangular raster perimeter.

Full-raster integrity, elevation distribution, Horn gradient, multiscale relief, detrended roughness, footprint geometry, localized row-transition patterns, NoData proximity and terrain-neighbourhood support have been investigated.

A NoData-distance raster and categorical terrain-support QA raster have been generated and independently verified.

**Disposition:** preserve the original DEM, alignment and NoData mask. Do not apply arbitrary shifts, regression corrections, elevation modifications or unsupported hazard classifications. Independent high-resolution reference data is still required before super-resolution model training.

## 2. Source raster metadata

Source:
`ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif`

Original local path:
`~/Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/20191125/ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif`

| Property | Observed value |
|---|---|
| Dimensions | 5,371 columns × 162,294 rows |
| Total cells | 871,681,074 |
| Data type | One-band signed int16 |
| NoData | -32768 |
| CRS | SelenoGraphic geographic CRS |
| Lunar spheroid radius | 1,737,400 m |
| Angular pixel spacing | 0.0001666° |
| Bounds | 234.1348831°E–235.0296917°E; 0.7917252°N–27.8299056°N |
| Scale / offset | 1 / 0 |
| Declared elevation units | None |
| Stored valid-value range | -915 to 6448 |
| Stored mean | 2546.2993 |
| Stored standard deviation | 1326.3251 |

At the scene-centre latitude (~14.3108°N), nominal ground spacing is approximately 4.895 m east-west and 5.052 m north-south. East-west spacing varies with latitude.

**Important:** elevation values are stored integer units, not confirmed metres. Derived gradients are stored elevation units per approximate horizontal metre, not calibrated physical slope.

## 3. Resolution and calibration limitations

The product documentation contains both 5 m sampling/objective references and a generic Level-2 description of a 10 m DEM with 5 m orthoimage. The individual product comment describes a 5 m DEM.

The XML records height accuracy fields of 2191.000000 m standard deviation and 3001.180101 m RMSE. Their relationship to this raster's actual stored elevation values has not been established.

The documentation does not provide a complete per-pixel vertical calibration for this raster.

Therefore:

- Nominal grid spacing is approximately 5 m near the scene centre.
- Effective spatial resolution remains unverified.
- A 1 m output grid would not establish 1 m observed resolution.
- Bilinear and bicubic interpolation are not super-resolution.
- No elevation calibration or correction has been applied.

## 4. Full-raster integrity and footprint

| Measure | Cells | Share of raster |
|---|---:|---:|
| Valid elevation | 526,400,026 | 60.38906% |
| Source NoData | 345,281,048 | 39.61094% |
| Total | 871,681,074 | 100% |

Footprint observations:

- Row 0 is entirely empty; all remaining rows contain valid pixels.
- Every valid row has one contiguous valid-column interval.
- The valid footprint forms one 4-connected component.
- Adjacent valid row intervals overlap.
- Some columns have multiple vertical valid segments, consistent with diagonal footprint boundaries.
- Valid data touches the left edge in 29 rows and right edge in 12 rows.
- The explicit perimeter audit found 9 valid pixels on the bottom edge and none on the top edge.

The full acquisition footprint cannot be inferred from this raster alone because valid data reaches the left and right raster boundaries.

Internal NoData is not automatically a defect. Preserve the original mask and extent.

## 5. Elevation distribution and extremes

The valid raster contains 7,328 unique stored values, with minimum -915 and maximum 6448.

Localized extreme populations:

- Below -500: 925,763 cells.
- Above 6000: 906,682 cells.
- At or above 6300: 75,190 cells.

Extreme values are spatially clustered. Detailed windows show broad, internally coherent elevation patterns. Several extreme-elevation populations have lower median local gradients than surrounding terrain.

An extreme stored elevation alone is not evidence of corruption, a spike or a hazard. No outlier replacement was performed.

## 6. Horn gradient assessment

A full-raster, mask-aware Horn 3×3 gradient calculation was performed. East-west ground spacing was adjusted by latitude using the lunar spheroid. Neighbourhoods containing NoData were excluded.

| Statistic | Result |
|---|---:|
| Valid 3×3 neighbourhoods | 526,064,467 |
| Maximum | 49.323422 stored units / horizontal m |
| P50 (approx.) | 0.1745 |
| P75 | 0.2845 |
| P90 | 0.4475 |
| P95 | 0.5965 |
| P98 | 0.8255 |
| P99 | 1.0175 |
| P99.5 | 1.2125 |
| P99.9 | 1.6855 |
| P99.99 | 2.7715 |

| Threshold | Cells | Share of valid gradient results |
|---|---:|---:|
| >0.25 | 159,223,843 | 30.266983% |
| >0.50 | 40,876,184 | 7.770185% |
| >1.00 | 5,572,457 | 1.059273% |
| >2.00 | 215,015 | 0.040872% |
| >3.00 | 39,494 | 0.007507% |

High-gradient pixels form localized clusters. Inspected 31×31 windows show multi-pixel structures, not merely isolated one-cell excursions.

Their cause remains unresolved: the present analysis cannot reliably distinguish natural steep terrain from stereo or reconstruction effects.

These gradients must not be represented as physical slope angles until vertical calibration is established.

## 7. Multiscale local relief

Local relief is local maximum minus local minimum. Values are stored elevation units.

| Window | P50 | P75 | P90 | P95 | P99 | Maximum |
|---:|---:|---:|---:|---:|---:|---:|
| 3×3 | 2 | 4 | 6 | 7 | 13 | 607 |
| 5×5 | 4 | 7 | 11 | 14 | 23 | 753 |
| 11×11 | 10 | 16 | 25 | 32 | 46 | 763 |
| 21×21 | 18 | 30 | 49 | 62 | 82 | 785 |
| 51×51 | 42 | 71 | 119 | 150 | 193 | 820 |
| 101×101 | 79 | 135 | 230 | 294 | 379 | 931 |

Valid neighbourhood counts decrease with window size because windows containing NoData are excluded.

Relief hotspots overlap broad gradient and roughness regions. High relief alone does not establish a hazard or data defect.

## 8. Plane-detrended terrain roughness

Raw local standard deviation includes broad terrain trend. A separate diagnostic fitted and removed a local 2D plane before computing residual roughness.

The implementation was checked against direct least-squares calculations, with maximum numerical difference approximately 1.76×10⁻¹⁰ in the tested validation.

| Window | P50 | P75 | P90 | P95 | P99 | Maximum |
|---:|---:|---:|---:|---:|---:|---:|
| 11×11 | 1.0 | 1.3 | 1.9 | 2.4 | 3.8 | 192.94 |
| 21×21 | 1.6 | 2.1 | 3.1 | 4.0 | 6.2 | 168.00 |
| 51×51 | 2.6 | 3.5 | 5.0 | 6.2 | 9.5 | 272.15 |
| 101×101 | 4.5 | 6.2 | 8.6 | 10.7 | 16.7 | 192.80 |

Values are stored elevation units. Detrending materially reduces the influence of broad terrain slopes on the roughness statistic.

Localized roughness extremes remain unclassified and require independent reference data or source-processing evidence before being labelled artefacts.

## 9. Localized row-transition anomaly

A localized feature was investigated around rows 86,000–87,000 and columns approximately 840–944.

Candidate transitions near rows 86,535, 86,614, 86,694 and 86,773 show coherent but asymmetric elevation changes. Their profiles are not identical.

Exploratory autocorrelation analysis found a row-direction lag 79–80 signal concentrated particularly in columns 838–899 during part of the 86,000–87,000 interval.

Controls, detrending, per-column peak analysis, event-overlap tests and cross-interval comparisons were performed.

Findings:

- The signal is localized in row and column.
- It is not present with comparable strength throughout the raster.
- The signal weakens or changes in neighbouring row intervals.
- Cross-column spatial amplitude correspondence is modest.
- Lag selection and spatial dependence prevent treating exploratory correlation peaks as formal significance tests.
- Acquisition-footprint geometry remains a relevant confound.

**Disposition:** unresolved localized terrain/data-pattern anomaly. Do not label it a processing artefact, geological structure or hazard. Do not modify the DEM to remove it.

## 10. Browse-image investigation

The matching browse image is 537×16,229, 8-bit grayscale and described as a count-calibrated subsampled DEM browse image.

Its XML confirms acquisition identity and checksum, but does not document exact subsampling factor, sampling origin, interpolation method, grayscale stretch or pixel registration.

The browse dimensions are approximately one tenth of native dimensions but are not exact integer divisions. Mask comparisons show partial-block and intensity ambiguities.

**Disposition:** the native TIFF and its NoData mask are authoritative. Do not use browse intensity to reconstruct the native mask, calibrate elevations, shift the raster or crop its extent.

## 11. NoData proximity raster

A full-raster Euclidean distance transform was calculated from valid pixel centres to the nearest source NoData pixel centre.

Method:

- OpenCV precise Euclidean distance transform.
- 512-row chunks with a 101-row halo.
- Full raster width per chunk.
- Float32 output.
- Distances above 100 pixels capped at 101.
- Source NoData represented by output NoData -9999.

Output:

`/tmp/lunar_step82_nodata_distance_100px.tif`

The chunked algorithm matched a full-image synthetic reference exactly. Eight independent local sample checks across distance ranges matched exactly, with maximum difference 0.0. Dimensions, data type, NoData metadata, CRS and affine transform were checked.

| Distance to nearest internal NoData | Cells | Share of valid cells |
|---:|---:|---:|
| ≤1 px | 330,729 | 0.0628% |
| ≤2 px | 661,460 | 0.1257% |
| ≤5 px | 1,653,681 | 0.3141% |
| ≤10 px | 3,307,326 | 0.6283% |
| ≤20 px | 6,614,150 | 1.2565% |
| ≤50 px | 16,529,883 | 3.1402% |
| ≤100 px | 33,040,820 | 6.2768% |

Distances are pixel units, not metres. A 100-pixel distance is roughly 500 m at nominal spacing, but east-west ground spacing varies with latitude.

NoData proximity is a support indicator, not proof that an elevation is inaccurate.

## 12. Outer raster perimeter

Valid cells touching the rectangular raster perimeter:

| Edge | Valid cells |
|---|---:|
| Top | 0 |
| Bottom | 9 |
| Left | 29 |
| Right | 12 |
| Total | 50 |

Only 1,393,512 valid cells (0.264725%) are within 100 pixels of the rectangular perimeter.

A full-raster overlap test between the ≤100-pixel internal-NoData zone and the ≤100-pixel perimeter zone found:

| Classification | Cells | Share of valid cells |
|---|---:|---:|
| Near both | 1,393,512 | 0.2647% |
| NoData proximity only | 31,647,308 | 6.0120% |
| Perimeter proximity only | 0 | 0.0000% |
| Neither | 493,359,206 | 93.7232% |

At the selected 100-pixel threshold, every valid cell near the rectangular perimeter is also near internal NoData. A separate perimeter-distance penalty would be redundant at this threshold. The 50 boundary-touching cells remain documented.

## 13. Categorical terrain-support QA raster

Output:

`/tmp/lunar_step82_terrain_support_qa.tif`

The uint8 raster preserves source dimensions, CRS and affine transform. NoData metadata is 255.

| Class | Meaning |
|---:|---|
| 0 | Source NoData |
| 1 | Valid pixel, insufficient complete 3×3 terrain neighbourhood |
| 2 | Supported; NoData distance ≤5 px |
| 3 | Supported; distance >5 and ≤10 px |
| 4 | Supported; distance >10 and ≤20 px |
| 5 | Supported; distance >20 and ≤50 px |
| 6 | Supported; distance >50 and ≤100 px |
| 7 | Supported; distance >100 px |

A complete 3×3 neighbourhood requires an interior raster pixel and distance greater than √2 pixels from the nearest NoData pixel centre. Outermost raster rows and columns are excluded because their 3×3 neighbourhood extends beyond the raster.

| Class | Cells | Percentage |
|---:|---:|---:|
| 0 — source NoData | 345,281,048 | 39.61094% of all raster cells |
| 1 — insufficient 3×3 support | 335,559 | 0.063746% of valid cells |
| 2 — supported, ≤5 px | 1,318,143 | 0.250407% of valid cells |
| 3 — supported, 5–10 px | 1,653,633 | 0.314140% of valid cells |
| 4 — supported, 10–20 px | 3,306,815 | 0.628194% of valid cells |
| 5 — supported, 20–50 px | 9,915,733 | 1.883688% of valid cells |
| 6 — supported, 50–100 px | 16,510,937 | 3.136576% of valid cells |
| 7 — supported, >100 px | 493,359,206 | 93.723249% of valid cells |

For classes 1–7, the denominator is 526,400,026 valid source cells. Class 0 uses all raster cells as denominator.

Independent full-raster verification confirmed:

- Class 0 equals source NoData count.
- Classes 1–7 sum to valid source-cell count.
- All classes sum to total raster-cell count.
- Zero source/QA classification mismatches.
- Zero unexpected class values.
- All class counts match the generated raster.

The initial generator assertion compared a count including class 0 against the valid-cell count, causing a denominator mismatch. The output raster was not regenerated; corrected independent verification passed.

**Interpretation:** classes 2–7 are distance bands, not calibrated confidence scores. Class 1 means insufficient support for a 3×3 operation. No class represents terrain hazard.

## 14. Limitations and unresolved questions

1. Vertical calibration and elevation units remain unresolved.
2. Effective spatial resolution has not been independently established.
3. The acquisition footprint may extend beyond the left/right raster edges.
4. NoData distance is capped at 101 pixels.
5. The categorical support raster currently represents 3×3 neighbourhood eligibility only. Larger analysis windows require their own support masks.
6. The localized row-direction anomaly remains unresolved.
7. Gradient, relief, roughness and extreme elevation are not interchangeable with hazard.
8. Coarse LOLA comparisons cannot establish native approximately 5 m accuracy.
9. The Step 82 rasters and scripts are in `/tmp`, not durable repository assets.

## 15. Recommended next work

1. Preserve the source DEM, alignment and native NoData mask.
2. Implement reusable valid-support masks for every terrain-analysis window size.
3. Consolidate gradient, relief, detrended roughness, NoData support and anomaly indicators into a reproducible QA pipeline.
4. Obtain independent high-resolution reference data.
5. Prepare spatially separated training, validation and test regions.
6. Establish interpolation-only baselines, then CNN and SwinIR baselines.
7. Evaluate elevation, gradient and terrain consistency and quantify uncertainty.
8. Generate a 1 m output grid only with explicit disclosure that grid spacing is not observed resolution.

## 16. Reproducibility and temporary artifacts

Principal diagnostics:

- `/tmp/lunar_step52.py` — global Horn gradient.
- `/tmp/lunar_step63.py` through `/tmp/lunar_step80.py` — relief, roughness and localized terrain diagnostics.
- `/tmp/lunar_step81*.py` — row-transition and autocorrelation investigation.
- `/tmp/lunar_step82c.py` — NoData distance generation.
- `/tmp/lunar_step82d.py` — independent distance spot checks.
- `/tmp/lunar_step82e.py` and `/tmp/lunar_step82f.py` — perimeter and proximity overlap.
- `/tmp/lunar_step82g.py` and `/tmp/lunar_step82g_verify.py` — support QA generation and full-raster verification.

Temporary outputs:

- `/tmp/lunar_step82_nodata_distance_100px.tif`
- `/tmp/lunar_step82_terrain_support_qa.tif`

These are diagnostic working artifacts, not yet a packaged production pipeline. A production implementation should include automated tests, documented parameters, explicit provenance and deterministic outputs.

---

**Overall disposition:** The native DEM is sufficiently characterized to proceed with data-preparation planning. Explicit uncertainty remains around vertical calibration, effective resolution, footprint clipping and the localized row-direction anomaly. This report does not authorize elevation correction, hazard labelling or super-resolution training without independent reference data.
