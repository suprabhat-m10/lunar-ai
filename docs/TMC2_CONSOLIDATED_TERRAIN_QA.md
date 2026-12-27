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

1. Mission-level documentation supports a spherical lunar
   reference surface with mean radius 1,737,400 m for TMC-2
   processing. LROC processing documentation indicates that its
   NAC DTM samples are elevation offsets to which this reference
   radius is added when expressing lunar radius. This supports
   provisional compatibility of the nominal reference surface,
   but does not establish complete product-level vertical
   compatibility or absolute accuracy.
2. The TMC-2 orbit 1125 XML reports height-accuracy standard
   deviation of 2,191.0 m and RMSE of 3,001.180101 m. The SIS
   defines these as product quality-check height-accuracy
   statistics expressed in metres.
3. The SIS does not specify the calculation procedure, validation
   sample, reference elevations, or statistical population for
   these fields. Their unusually large orbit 1125 values therefore
   remain unexplained. They must not be ignored, silently corrected,
   or treated as typographical errors.
4. The XML value `reference_data_used=SELENE` identifies the
   reference dataset used to refine system-level corners. The SIS
   does not define it as the reference used to calculate the
   height-accuracy statistics.
5. The SIS warns that height accuracy may be poorer in areas with
   inadequate lunar control points. This is a documented general
   limitation, not proof of the cause of the orbit 1125 values.
6. Planimetric accuracy may vary where lunar control is inadequate.
7. Effective spatial resolution has not been independently
   established.
8. Terrain metrics use stored elevation values and are not
   calibrated physical hazard measurements.
9. A 1 m output grid is a grid-spacing target, not proof of
   1 m observed spatial detail.

## 11. Independent reference data

The available LROC NAC DTM tile has nominal 3 m/pixel sampling.
It is not a true 1 m reference.

### Vertical reference investigation

Mission-level ISRO/SAC documentation describes TMC-2 DEM heights
with respect to a spherical Moon of mean radius 1,737,400 m.
LROC NAC processing documentation instructs users to add
1,737,400 m to DTM samples when expressing lunar radius. These
sources support provisional compatibility of the nominal lunar
reference surface.

This is not sufficient to certify absolute vertical compatibility
for the specific TMC-2 orbit 1125 and LROC BOOSTIMPCT1 products.
The TMC-2 GeoTIFF/XML do not resolve the exact sample convention
or explain the reported height-accuracy standard deviation
(2,191.0 m) and RMSE (3,001.180101 m).

The LROC README reports RMS differences of 2.63 m to 17.0 m
against LOLA tracks across products/track comparisons. These
differences combine errors from the LROC DTM and LOLA and are
not a standalone accuracy estimate for this tile.

### BOOSTIMPCT1 product-specific assessment

The BOOSTIMPCT1 product README was retrieved and inspected on
2026-12-26. It identifies the product as the Booster Impact Site
Near Hertzsprung D, generated from LROC NAC stereo observations:

- Source images: M1413643123 L/R and M1413650152 L/R.
- Observation interval: 2022-07-28 10:24:16 to 12:21:57.
- DTM creation date: 2023-06-22.
- Nominal DTM post spacing: 3.0 m.
- Reported SOCET SET precision error: 2.84 m.
- LOLA-track RMS differences: 2.63 m to 17.0 m.

The README explicitly states that the LOLA-track RMS combines
errors from the LOLA points and the DTM. It is not a standalone
absolute vertical-accuracy estimate for this tile. A small northern
portion was removed because of high offsets against overlying
LOLA tracks.

The README also identifies potential DTM artifacts: processing
boxes, seams between stereo models, faceted areas where image
correlation failed and interpolation was required, and elevation
noise. These require visual and confidence-aware screening.

The confidence lookup defines:
- 0: NoData / outside stereo overlap.
- 1: Shadowed.
- 2: Saturated.
- 3: Suspicious, including edges, corners and failed correlations.
- 4: Interpolated or extrapolated.
- 10–14: Successful correlations.
- 15: Manually edited.

For the inspected local products, the DTM and confidence rasters
have matching dimensions (4635 x 16667), CRS, origin and 3 m
pixel spacing. Their NoData values are respectively approximately
-3.402823e38 and 0. The confidence raster must remain paired with
the DTM; classes 10–14 are candidate correlated observations,
not a guarantee of uniform accuracy.

The preliminary geographic overlap diagnostic identified
27,345,411 TMC-2 pixel centres inside the LROC grid, with
16,295,180 paired valid TMC-2/LROC DTM/confidence samples:
15,505,710 in confidence classes 10–14 and 789,470 in class 3.
These are coverage counts, not independent observations or
validated training pairs. No elevation comparison, resampling,
vertical correction or registration shift was applied.

The LROC stereo image measurements are independent of the
TMC-2 imaging source. However, the README states that the
BOOSTIMPCT1 products are tied to LOLA elevations. Independence
of the image observations therefore does not establish
independence of vertical control. The relationship between
LOLA control used for BOOSTIMPCT1 and the control underlying
TMC-2 orbit 1125 remains unresolved.

Accordingly, BOOSTIMPCT1 is a conditional candidate for
confidence-masked relative morphology and terrain-structure
investigation. Classes 10–14 may be retained as candidate
correlated pixels, with artifact screening and documented
limitations. Do not interpret the 2.84 m precision statistic
or the 2.63–17.0 m combined LOLA/DTM RMS as per-pixel absolute
vertical accuracy.

Absolute-elevation validation and supervised training-pair
generation remain blocked pending product-level vertical
compatibility, TMC-2 accuracy-statistic provenance and vertical
control-independence assessment.

Local evidence:
- ~/Downloads/NAC_DTM_BOOSTIMPCT1_README.TXT
- ~/Downloads/NAC_DTM_BOOSTIMPCT1_CONF.IMG
- ~/Downloads/NAC_DTM_BOOSTIMPCT1_E053N2345.IMG
- Henriksen et al. (2016), DOI: 10.1016/j.icarus.2016.05.012.

### BOOSTIMPCT1 visual and spatial artifact screening

A further confidence-aware visual and numerical screening was
performed on 2026-12-26 using the local DTM and confidence rasters.

- The browse shaded-relief image showed broadly continuous terrain.
  The browse confidence image showed spatially varying coverage.
  Neither browse image established a definite internal seam.
- Confidence class 4 (interpolated/extrapolated) was absent from
  the inspected confidence raster. This does not prove that no
  interpolation-related artifacts exist; the confidence map is
  not a complete artifact detector.
- Valid confidence coverage varied spatially. Interior 100-row
  bands were generally around 62–65%, with lower coverage near
  raster boundaries. These changes were not treated as seam
  evidence because footprint and confidence-mask boundaries
  affect the counts.
- Adjacent-row signed elevation differences showed broad
  spatial trends. A 101-boundary rolling-median detrending
  produced residual MAD of 0.0151 m and 95th-percentile
  absolute residual of 0.0674 m. The largest inspected residual
  magnitude was approximately 0.169 m.
- Ten-column-block checks around rows 12640–12660 and
  15445–15465 showed opposite difference signs across
  different column blocks and gradual variation across rows.
  This pattern is more consistent with spatial terrain geometry
  interacting with the raster row direction than with a
  coherent, cross-track horizontal elevation step.
- Some column blocks had no valid confidence-qualified pairs
  because of the footprint/mask. Conclusions apply only to
  observed valid coverage.

No coherent stereo seam was detected by these diagnostics in
the two inspected regions. This is not proof that the full DTM
contains no seams or other local artifacts. No pixels were
removed, edited, resampled or vertically corrected. The original
DTM and confidence mask remain unchanged.

BOOSTIMPCT1 therefore remains a conditional candidate for
confidence-masked relative morphology investigation only.
Absolute-elevation validation and supervised training-pair
generation remain blocked pending resolution of TMC-2 vertical
accuracy provenance and product-level vertical-control
compatibility.

### TMC-2 SIS accuracy metadata investigation

The TMC-2 Archive Software Interface Specification (July 2020,
pages 58–59) defines `product_accuracy_stdev_height` as the
product quality-check height-accuracy standard deviation and
`product_accuracy_rmse_height` as the corresponding RMSE.
Both are expressed in metres.

The SIS describes `reference_data_used` separately: it identifies
the reference dataset used in refining system-level corners.
For this product, the XML records `SELENE`. This field alone does
not establish which reference elevations, control points, or
validation observations were used to calculate the height-accuracy
statistics.

The inspected SIS sections do not specify the height-accuracy
calculation procedure, validation sample, statistical population,
or orbit-specific residuals. The SIS also warns that height
accuracy may be poorer where lunar control points are inadequate.
That warning is relevant context, but it does not establish the
cause of the orbit 1125 metadata values.

Consequently, the fields have a documented meaning and unit, but
their numerical provenance and applicability to this acquisition
remain unresolved.

### Comparative product metadata and provenance audit

A read-only comparison of three available derived TMC-2 DTM labels
was completed on 2026-12-27:

| Imaging orbit | Grid resolution | Height standard deviation | Height RMSE |
|---|---:|---:|---:|
| 1125 | 5 m | 2,191.000000 m | 3,001.180101 m |
| 1745 | 10 m | 13.194649 m | 14.684333 m |
| 1754 | 10 m | 10.223068 m | 10.292337 m |

All three labels report `reference_data_used=SELENE`, ascending
limb direction, Selenographic projection and Equatorial area.
Their camera settings also match: gain g1, exposure e1, detector
pixel width 7 micrometres, focal length 140 mm and line exposure
duration 3.236 ms.

Orbit 1125 differs in its job identifier, yaw metadata, yaw
direction flag, spacecraft altitude and attitude values. The SIS
defines `job_id` as a unique identifier assigned by the Data
Processing Scheduler when a product is ingested, and
`level0_dir_name` as the DP input Level-0 directory name.
The identifier suffixes V6_1 and V2_1 must not be interpreted
as software or algorithm versions without further documentation.

The SIS defines `reference_data_used` as the reference dataset
used in refining system-level corners. Its presence alongside
the height-accuracy fields in Product_Parameters does not establish
that it supplied the elevations used to calculate those statistics.

The SIS describes the height standard deviation and RMSE as
product quality-check statistics in metres, but does not document
their calculation procedure, control/check-point population,
independence, reference elevations or orbit-specific residuals.

A local read-only audit of the downloaded raw archive and its ZIP
members found no matching processing-job directories, logs,
control-point listings or accuracy-residual reports for these
three job identifiers. This finding is limited to the downloaded
archive and does not establish that such records do not exist
elsewhere.

The SIS also describes approximately 2.5 km planimetric
inaccuracy in cases where lunar control points cannot be
automatically identified and products are generated using
system-level knowledge. This is a horizontal-position limitation;
it must not be used to explain or validate the 3,001.180101 m
height RMSE reported for orbit 1125.

The comparison confirms that orbit 1125 has anomalous reported
height-accuracy statistics relative to the two inspected products.
It does not establish the cause, demonstrate a raster defect,
or justify an elevation correction, coordinate shift or raster
reorientation.

The numerical provenance and applicability of the orbit 1125
height-accuracy fields therefore remain unresolved. Provider
clarification or original processing and validation records are
required before treating these statistics as verified absolute
vertical accuracy.

### Published TMC-2 processing and LOLA reference context

A 2021 Space Applications Centre (ISRO) conference paper,
*Triplet Camera Based Digital Elevation Model Generation of Lunar
Surface from Chandrayaan-2 Terrain Mapping Camera-2 (TMC-2) Imagery
— Quality Improvements and Results*, describes the reference data
used for Lunar Control Points (LCPs):

- SELENE ortho-images provide the planimetric reference.
- LOLA DEM provides the height reference.
- LRO-WAC or Clementine may be used for LCP identification when
  SELENE control points are unavailable.

The paper describes five test orbits: 1731, 1755, 2032, 2048
and 2060. Orbit 1125 is not among them. This establishes a
published TMC-2 processing practice, not the control-point
provenance or processing configuration of the orbit 1125 product.

The paper also reports height RMS comparisons against LOLA for
its five test orbits. These are results for those specific test
datasets and must not be transferred to orbit 1125 or interpreted
as the provenance of its XML accuracy fields.

A 2023 PRL conference abstract, *Multi Sensor Lunar Digital
Elevation Model (DEM) Co-registration*, describes comparison
and 3D co-registration of 30 TMC-2 orbit strips against LOLA.
It reports vertical accuracy improving from approximately 200 m
to approximately 20 m in almost all analysed cases. The abstract
identifies orbit determination, camera pointing and lunar control
points among the sources of geometric error.

These results reinforce the need to distinguish an original
TMC-2 DEM from a LOLA-co-registered product. They do not establish
whether orbit 1125 was included, whether its archived DEM was
subsequently co-registered, or whether the XML accuracy statistics
refer to pre-registration or post-registration measurements.

### Vertical-control independence implications

The published TMC-2 workflow uses LOLA elevations as LCP height
reference. The BOOSTIMPCT1 LROC product also reports comparisons
against LOLA tracks and has LOLA-related vertical-control context.
Consequently, independent stereo-image acquisition does not by
itself establish independent vertical control.

The exact LOLA observations, control-point locations, adjustment
parameters and processing lineage for the two products have not
been established. Shared vertical control is therefore a plausible
correlation risk, not a demonstrated identity of control points.

For future comparisons:

- Treat LROC stereo imagery as a potentially independent source
  of image-derived terrain morphology, subject to its own
  confidence mask and processing limitations.
- Do not describe TMC-2 and LROC absolute elevations as
  statistically independent until their vertical-control
  provenance is checked.
- Keep absolute-elevation validation and supervised training-pair
  generation blocked until product-level vertical compatibility
  and reference independence are adequately established.

Sources consulted (accessed 2026-12-27):

1. Suresh et al., 2021, *Triplet Camera Based Digital Elevation
   Model Generation of Lunar Surface from Chandrayaan-2 TMC-2
   Imagery — Quality Improvements and Results*,
   52nd Lunar and Planetary Science Conference, abstract 1397:
   https://www.hou.usra.edu/meetings/lpsc2021/pdf/1397.pdf

2. Abdullah et al., 2023, *Multi Sensor Lunar Digital Elevation
   Model (DEM) Co-registration*, PRL IPSC 2023, page 17:
   https://www.prl.res.in/ipsc2023/volume_of_abstract.pdf

### Recovered TMC-2 / LOLA 118 m exploratory comparison

The local shell history preserves the Python code used to generate
`nov2019_qa/absolute_difference_118m.tif`,
`nov2019_qa/common_valid_mask_118m.tif` and
`nov2019_qa/discrepancy_classes_118m.tif`. The recovered procedure
is documented here as an exploratory comparison, not as a validated
vertical-accuracy assessment.

The script:

1. Reprojected the native orbit 1125 TMC-2 raster directly onto the
   118.4505876 m LOLA raster grid using Rasterio
   `reproject(..., resampling=Resampling.average)`. The destination
   array was Float32 and initialized to NaN; source TMC-2 NoData
   was passed to the reprojection operation.
2. Read the matching LOLA raster's stored samples and applied its
   GeoTIFF band scale and offset. The inspected raster reports scale
   0.5 and offset 0, so the script calculated
   `LOLA_value = stored_DN * 0.5 + 0`.
3. Defined the common-valid mask using finite aggregated TMC-2
   values and non-NoData LOLA samples.
4. Subtracted converted LOLA values from aggregated TMC-2 values,
   took the absolute value, and calculated the 50th, 90th and 95th
   percentiles over the common-valid mask.
5. Assigned four percentile-based screening classes: lowest 50%,
   50th–90th percentile, 90th–95th percentile and highest 5%.

The recovered code contains no explicit TMC-2 scale or offset
conversion, vertical-datum transformation, bias removal, registration
adjustment or LOLA confidence/interpolation-class filter. The mask
therefore establishes only finite TMC-2 output and non-NoData LOLA
samples; it does not establish that every included LOLA value is a
direct altimetry observation or an independently validated reference.

The LOLA scale/offset application is traceable to the metadata on the
local matching LOLA GeoTIFF. This does not resolve the TMC-2 sample
unit or height convention. In particular, the TMC-2 source label
inspected for orbit 1125 does not specify a sample scale, offset,
vertical datum or whether stored heights are elevations above the
1,737,400 m reference sphere versus another radial convention.
Consequently, the subtraction is not yet demonstrated to be
dimensionally or vertically compatible. Its numerical differences
must not be labelled as metres of TMC-2 elevation error, and the
percentile thresholds must not be presented as accuracy grades.

The raster tag description, "Coarse-scale discrepancy; not 5m
accuracy", is consistent with this restriction. The comparison is
on a coarser LOLA grid after average resampling; it does not measure
native 5 m TMC-2 accuracy, validate 1 m output detail, or establish
independent validation. The class raster is a relative ranking of
the computed absolute differences only.

The generation commands were recovered from the local Zsh history
(history entries around lines 1536–1810); no standalone generator
script or accompanying method record was found in the searched
project, download and temporary directories. The outputs should
therefore be retained as exploratory artifacts with this provenance
limitation. Do not use their difference statistics as calibrated
vertical-error metrics, validation targets or supervised
training-pair evidence.

### Cross-product TMC-2 height-accuracy metadata comparison

A local scan of seven XML files found three products containing
`product_accuracy_rmse_height` and `product_accuracy_stdev_height`:

| Imaging orbit | Nominal resolution | Height standard deviation | Height RMSE |
|---:|---:|---:|---:|
| 1125 | 5 m | 2191.000000 m | 3001.180101 m |
| 1745 | 10 m | 13.194649 m | 14.684333 m |
| 1754 | 10 m | 10.223068 m | 10.292337 m |

All three labels identify the products as Derived, use information
model version 1.11.0.0, and report SELENE as `reference_data_used`.
Their creation dates differ: orbit 1125 was created on 2023-02-07;
orbits 1745 and 1754 were created in 2022.

The labels also differ in nominal DEM resolution, raster dimensions,
acquisition geometry, footprint, spacecraft altitude, attitude
parameters, and processing job identifiers. Orbit 1125 reports
79.21 km altitude, pitch -0.021462 degrees, yaw 180.000241 degrees
and solar incidence 36.949127 degrees. The other two products report
different values. These are product-specific acquisition and
configuration differences, not demonstrated causes of the RMSE
outlier. The job-ID suffixes V6_1 and V2_1 are not established
software-version identifiers.

The three products are not a controlled, like-for-like accuracy
experiment: two are nominal 10 m products and orbit 1125 is nominal
5 m, with different footprints and acquisition conditions. The
comparison establishes that orbit 1125's reported height RMSE is a
major metadata outlier among the three inspected labels. It does not
establish why the outlier occurs, whether the other products are
accurate, or whether their accuracy statistics were calculated using
the same check-point population and method.

A targeted search of the extracted archive found only the orbit 1125
DEM and its XML label associated with its product identifier/job ID.
The identifier appears only in that XML; no matching processing log
or separate job-provenance record was found in the searched archive.

**Status:** the orbit 1125 height-accuracy anomaly remains
unexplained. Do not infer a processing-version defect, apply a
vertical correction, or transfer the accuracy figures from other
orbits to orbit 1125. Independent reference compatibility and
product-specific vertical validation remain blocked.

### TMC-2 SIS interpretation of height-accuracy metadata

The July 2020 TMC-2 Archive Software Interface Specification (SIS), section 59, defines:

- `product_accuracy_stdev_height`: product quality-check height accuracy standard deviation, expressed in metres.
- `product_accuracy_rmse_height`: product quality-check height accuracy RMSE, expressed in metres.

The SIS does not specify the checkpoint population, reference elevation dataset, residual definition, statistical calculation procedure, or whether these checks are independent of the processing control points. Consequently, the orbit 1125 values (2,191.000000 m standard deviation and 3,001.180101 m RMSE) are documented product-quality metadata, but their statistical provenance remains unresolved.

The SIS separately defines `reference_data_used` as the reference dataset used in refining system-level corners. Its value `SELENE` therefore does not establish that SELENE supplied the vertical checkpoints used for the height-accuracy fields.

The SIS describes DEM generation as stereo image matching, Lunar Control Point (LCP) identification, resection, intersection, irregular DEM point generation, and interpolation to a regular DEM and corresponding orthoimage.

Its limitations section states that:
- Orbits are processed independently using automatic control-point identification from reference imagery.
- Some control points may not be identified; system-level knowledge may then be used.
- DEMs can contain artifacts, blunders, and interpolated values in bland or shadowed areas where image correlation fails.
- Position and height accuracy may be poorer in areas with inadequate lunar control points.

These are general product limitations, not orbit-specific findings. The available orbit 1125 label and archive do not establish that any particular limitation caused its reported RMSE.

**Disposition:** retain the orbit 1125 height-accuracy metadata as an unexplained quality-check statistic. Do not interpret it as verified per-pixel vertical error, infer a processing defect, or apply a vertical correction. Independent vertical compatibility and validation remain blocked.

### Published TMC-2 processing improvement evidence

The 2023 LPSC paper by Suresh et al., *An Improved Approach for Digital Elevation Model Generation using Chandrayaan-2 Terrain Mapping Camera-2 (TMC-2) and Quality Assessment* (Abstract 1831), documents an important evolution in TMC-2 DEM processing.

The paper reports that the earlier three-camera attitude-based geometry model could produce height errors exceeding 200 m at some points. It attributes this behaviour to uncertainty and sparse distribution of control points, which could make attitude-based modelling unreliable across long image strips.

The improved approach refines orbital parameters using control points identified between the nadir image and reference imagery. The resulting orbital model is then shared across the fore, nadir and aft camera geometries for stereo intersection and height estimation.

The paper specifies:
- SELENE ortho-images as the planimetric reference and LOLA DEM elevations as the height reference for LCPs.
- Irregular 3D point-cloud generation followed by surface interpolation at a 10 m grid interval.
- Eight test orbits: 1136, 1261, 1336, 1439, 9982, 5617, 10522 and 10422.
- LOLA-referenced height RMSE values for those tests ranging from 14 m to 66 m.

Orbit 1125 is not among the eight listed test datasets. These results therefore cannot be transferred to orbit 1125.

The paper establishes that TMC-2 processing methodology evolved and that the earlier geometry approach could produce substantial height errors. It does not identify the processing method used for the orbit 1125 product, establish that its `V6_1` job-ID suffix identifies a particular algorithm version, or explain its reported 3,001.180101 m height RMSE.

The published lunar mean-radius vertical datum of 1,737,400 m is consistent with the datum description in the earlier TMC-2 methodology paper. This does not independently establish the orbit 1125 product's sample scaling or complete vertical compatibility.

**Disposition:** treat the 2023 paper as general processing-lineage evidence only. Orbit 1125's actual processing method, control-point distribution, and product-specific height-check provenance remain unresolved.

**Source:** Suresh et al., 2023, LPSC Abstract 1831:
https://www.hou.usra.edu/meetings/lpsc2023/pdf/1831.pdf

### TMC-2 auxiliary archive investigation

The archive-level `miscellaneous/readme.txt` identifies the
auxiliary files as spacecraft geometry and illumination telemetry:

- `.oat`: orbit, position, velocity, attitude, viewing geometry
  and orbit number; records are supplied every 512 ms.
- `.oath`: OAT header, time coverage, record count, attitude source
  and Earth-/Moon-centred mission phase.
- `.lbr`: lunar position/velocity and libration angles.
- `.spm`: lunar position/velocity and solar-angle parameters.

The archive contains no `geometry/` directory or separate
acquisition-specific technical report. These auxiliary files do
not provide stereo matching residuals, DEM control-point height
residuals or per-pixel vertical uncertainty. They do not explain
the orbit 1125 accuracy fields.

### Comparison restrictions

The preliminary raw TMC-2/LROC elevation differences remain
uncalibrated sample-value residuals, not calibrated vertical
errors. Do not use them to claim absolute accuracy or to generate
supervised elevation targets.

The LROC confidence raster must be retained in any future
comparison. Shadowed, saturated, suspicious,
interpolated/extrapolated and successfully correlated classes
must not be treated as equivalent-quality observations.

LROC may be used for carefully masked relative morphology and
terrain-structure investigation, with the limitations above
explicitly reported. Quantitative absolute-elevation validation
and training-pair generation remain blocked pending resolution
of the TMC-2 accuracy metadata and product-level compatibility.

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

The native TMC-2 gradient, multiscale local-relief and
plane-detrended roughness assessment is now reproducible through:

- `ml/assess_tmc2_terrain_metrics.py`
- `/tmp/tmc2_terrain_metrics/native_tmc2_terrain_metrics_report.json`

The assessment was executed against the original native DEM on
2026-12-26. It processed all 162,294 rows and 871,681,074 grid
cells using 128-row chunks. The source contains 526,400,026 valid
pixels and 345,281,048 NoData pixels.

Execution completed in 184.84 seconds with a measured peak
process RSS of 1.327 GiB. The script reports read-only source
processing and writes the JSON report outside Git.

Global gradient, local-relief and roughness support counts,
percentile intervals, exact maxima and gradient threshold counts
were compared against the previously verified measurements.
All compared values matched. Synthetic tests also passed, with
a maximum least-squares comparison difference of
6.848877021070621e-10 and zero Horn-gradient test error.

Histogram bins expand dynamically and have no fixed upper
ceiling. `histogram_discarded_count: 0` therefore records that
no metric values were discarded by histogram capacity limits;
it is not an independent data-quality check.

The JSON report is an execution artifact outside the repository.
The script is the reproducible implementation; the consolidated
measurements and validation results are documented above.

## 13. Decision gate

Terrain QA consolidation is complete as a documentation step.

Do not begin model training or claim validated super-resolution
until the following gates are addressed:

1. Resolve the TMC-2 orbit 1125 height-accuracy metadata and
   establish product-level vertical compatibility. The nominal
   1,737,400 m lunar reference surface is provisionally compatible,
   but this alone does not pass the gate.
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
