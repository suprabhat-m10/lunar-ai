from pathlib import Path
import json
import math

import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

HOME = Path.home()
ROOT = HOME / "LunarAI-ML"
NATIVE = ROOT / "data/tmc2_native_5m_input_v1"
REF = ROOT / "reference/lroc_nac_dtms"
PRODUCT = REF / "NAC_IFPASP_11987N234559_1"

SOURCE_TMC2 = (
    HOME / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/"
    "derived/20191125/"
    "ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)
DEM_PATH = PRODUCT / "NAC_IFPASP_11987N234559_1_DEM.TIF"
GPM_PATH = PRODUCT / "NAC_IFPASP_11987N234559_1_GOODPIXEL.TIF"
SHADE_PATH = PRODUCT / "NAC_IFPASP_11987N234559_1_SHADE.TIF"

FOOTPRINT_PATH = (
    REF / "nac_ifpasp_footprints_2025-12-15"
    / "extracted/NAC_IFPASP_DEMS_360.SHP"
)

OUT = ROOT / "data/tmc2_ifpasp11987_geospatial_pairs_v3"
MANIFEST_PATH = NATIVE / "manifest.json"
TRAIN_SPLIT_PATH = (
    ROOT / "models/tmc2_swinir_fixednorm_v1/spatial_split.json"
)
TRAIN_PAIR_MANIFEST = (
    ROOT / "data/tmc2_boostimpct1_geospatial_pairs_v1/manifest.json"
)

PATCH_SIZE = 256
MIN_SOURCE_VALID = 0.995
MIN_FOOTPRINT_COVERAGE = 0.99
INPUT_NOMINAL_M = 5.0
REFERENCE_NOMINAL_M = 3.99465

if OUT.exists():
    raise SystemExit(f"Refusing to overwrite existing output: {OUT}")

for p in (
    SOURCE_TMC2, DEM_PATH, GPM_PATH, SHADE_PATH,
    FOOTPRINT_PATH, MANIFEST_PATH, TRAIN_SPLIT_PATH,
    TRAIN_PAIR_MANIFEST,
):
    if not p.is_file():
        raise FileNotFoundError(p)

native_manifest = json.loads(MANIFEST_PATH.read_text())
split = json.loads(TRAIN_SPLIT_PATH.read_text())
train_pair_manifest = json.loads(TRAIN_PAIR_MANIFEST.read_text())

if len(split["training_files"]) != 36:
    raise ValueError("Expected exactly 36 BOOSTIMPCT1 training files.")

pair_by_file = {
    item["file"]: item for item in train_pair_manifest["patches"]
}

training_rectangles = []
for filename in split["training_files"]:
    item = pair_by_file.get(filename)
    if item is None:
        raise ValueError(f"Missing training pair record: {filename}")
    training_rectangles.append((
        int(item["source_row"]),
        int(item["source_col"]),
        PATCH_SIZE,
        PATCH_SIZE,
        filename,
    ))

# Open source and reference rasters.
source = gdal.Open(str(SOURCE_TMC2), gdal.GA_ReadOnly)
dem = gdal.Open(str(DEM_PATH), gdal.GA_ReadOnly)
gpm = gdal.Open(str(GPM_PATH), gdal.GA_ReadOnly)
shade = gdal.Open(str(SHADE_PATH), gdal.GA_ReadOnly)

if any(ds is None for ds in (source, dem, gpm, shade)):
    raise RuntimeError("One or more input rasters could not be opened.")

if dem.RasterCount != 1 or gpm.RasterCount != 3 or shade.RasterCount != 2:
    raise ValueError("Unexpected DEM, GoodPixel, or SHADE band count.")

source_srs = osr.SpatialReference()
source_srs.ImportFromWkt(source.GetProjection())
source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

target_srs = osr.SpatialReference()
target_srs.ImportFromWkt(dem.GetProjection())
target_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
target_wkt = target_srs.ExportToWkt()

source_gt = source.GetGeoTransform()
source_nodata = source.GetRasterBand(1).GetNoDataValue()
dem_nodata = dem.GetRasterBand(1).GetNoDataValue()

if dem_nodata is None:
    raise ValueError("11987 DEM has no declared NoData value.")

# GoodPixel uses a different grid. Keep all three RGB bands and
# request an alpha band so pixels outside its footprint stay distinct.
# Build explicit RGBA in memory. RGB zero values are legitimate data;
# alpha alone identifies the source raster footprint.
gpm_rgba = gdal.GetDriverByName("MEM").Create(
    "",
    gpm.RasterXSize,
    gpm.RasterYSize,
    4,
    gdal.GDT_Byte,
)
gpm_rgba.SetGeoTransform(gpm.GetGeoTransform())
gpm_rgba.SetProjection(gpm.GetProjection())

for band_index, color_interpretation in (
    (1, gdal.GCI_RedBand),
    (2, gdal.GCI_GreenBand),
    (3, gdal.GCI_BlueBand),
):
    gpm_rgba.GetRasterBand(band_index).WriteArray(
        gpm.GetRasterBand(band_index).ReadAsArray()
    )
    gpm_rgba.GetRasterBand(band_index).SetColorInterpretation(
        color_interpretation
    )

gpm_rgba.GetRasterBand(4).Fill(255)
gpm_rgba.GetRasterBand(4).SetColorInterpretation(gdal.GCI_AlphaBand)
gpm_warp_source = gpm_rgba

# SHADE band 2 is extracted without interpreting it as a quality score.
shade_band2 = gdal.GetDriverByName("MEM").Create(
    "", shade.RasterXSize, shade.RasterYSize, 1, gdal.GDT_Byte
)
shade_band2.SetGeoTransform(shade.GetGeoTransform())
shade_band2.SetProjection(shade.GetProjection())
shade_band2.GetRasterBand(1).WriteArray(
    shade.GetRasterBand(2).ReadAsArray()
)

# Footprint geometry in native TMC-2 geographic CRS.
footprint_ds = ogr.Open(str(FOOTPRINT_PATH), 0)
if footprint_ds is None:
    raise RuntimeError("Cannot open IFP ASP footprint shapefile.")

layer = footprint_ds.GetLayerByName("NAC_IFPASP_DEMS_360")
if layer is None:
    raise RuntimeError("Expected NAC_IFPASP_DEMS_360 layer is missing.")

layer_srs = layer.GetSpatialRef().Clone()
layer_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
footprint_transform = osr.CoordinateTransformation(
    layer_srs, source_srs
)

footprint = None
for feature in layer:
    if feature.GetField("Name") == "NAC_IFPASP_11987N234559_1":
        footprint = feature.GetGeometryRef().Clone()
        break

if footprint is None:
    raise RuntimeError("11987 product footprint was not found.")

if footprint.Transform(footprint_transform) != 0:
    raise RuntimeError("Footprint transformation failed.")

# Rasterio affine order: [a,b,c,d,e,f].
a, b, c0, d, e, f0 = native_manifest["source_transform"]

def make_mem(array, geotransform, projection, dtype):
    ds = gdal.GetDriverByName("MEM").Create(
        "", array.shape[1], array.shape[0], 1, dtype
    )
    ds.SetGeoTransform(geotransform)
    ds.SetProjection(projection)
    ds.GetRasterBand(1).WriteArray(array)
    return ds

def make_patch_polygon(row, col):
    corners = [
        (col, row),
        (col + PATCH_SIZE, row),
        (col + PATCH_SIZE, row + PATCH_SIZE),
        (col, row + PATCH_SIZE),
        (col, row),
    ]
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for px, py in corners:
        lon = c0 + px * a + py * b
        lat = f0 + px * d + py * e
        ring.AddPoint_2D(float(lon), float(lat))
    polygon = ogr.Geometry(ogr.wkbPolygon)
    polygon.AddGeometry(ring)
    return polygon

def training_overlap(row, col):
    for tr, tc, height, width, filename in training_rectangles:
        row_overlap = row < tr + height and tr < row + PATCH_SIZE
        col_overlap = col < tc + width and tc < col + PATCH_SIZE
        if row_overlap and col_overlap:
            return filename
    return None

def warp(
    source_ds, bounds, width, height, resampling,
    dst_nodata=None, output_type=None, dst_alpha=False,
    src_alpha=False
):
    kwargs = {
        "format": "MEM",
        "outputBounds": bounds,
        "width": width,
        "height": height,
        "dstSRS": target_wkt,
        "resampleAlg": resampling,
    }
    if dst_nodata is not None:
        kwargs["dstNodata"] = dst_nodata
    if output_type is not None:
        kwargs["outputType"] = output_type
    if dst_alpha:
        kwargs["dstAlpha"] = True
    if src_alpha:
        kwargs["srcAlpha"] = True

    result = gdal.Warp("", source_ds, **kwargs)
    if result is None:
        raise RuntimeError("GDAL warp failed.")
    return result

# Recompute the candidate inventory from the native manifest.
candidates = []
valid_count = 0
footprint_count = 0
overlap_count = 0

for record in native_manifest["patches"]:
    row = int(record["source_row"])
    col = int(record["source_col"])

    with np.load(NATIVE / record["file"]) as z:
        valid_fraction = float(np.mean(z["valid_mask"] > 0))

    if valid_fraction < MIN_SOURCE_VALID:
        continue
    valid_count += 1

    polygon = make_patch_polygon(row, col)
    patch_area = polygon.GetArea()
    intersection = polygon.Intersection(footprint)

    coverage = (
        intersection.GetArea() / patch_area
        if intersection is not None and not intersection.IsEmpty()
        else 0.0
    )

    if coverage < MIN_FOOTPRINT_COVERAGE:
        continue
    footprint_count += 1

    overlap = training_overlap(row, col)
    if overlap:
        overlap_count += 1
        continue

    candidates.append({
        "file": record["file"],
        "source_row": row,
        "source_col": col,
        "valid_fraction": valid_fraction,
        "footprint_coverage": float(coverage),
    })

if len(candidates) != 107:
    raise RuntimeError(
        f"Expected 107 independent candidates; found {len(candidates)}."
    )
if overlap_count != 0:
    raise RuntimeError(
        f"{overlap_count} candidates overlap BOOSTIMPCT1 training windows."
    )

print("Candidate audit PASS")
print("Source-valid candidates:", valid_count)
print("Footprint-qualified candidates:", footprint_count)
print("Training-window overlaps:", overlap_count)
print("Independent candidates:", len(candidates))

# Create output only after all preflight checks pass.
OUT.mkdir(parents=True)

records = []
total_input_valid = 0
total_dem_valid = 0
total_primary = 0
total_sensitivity = 0

try:
    for index, candidate in enumerate(candidates, 1):
        with np.load(NATIVE / candidate["file"]) as z:
            raw = z["raw_dn"].astype(np.int16)
            source_mask = z["valid_mask"].astype(np.uint8)
            affine = z["window_transform"].tolist()

        aa, bb, cc, dd, ee, ff = affine
        patch_gt = (cc, aa, bb, ff, dd, ee)

        raw_ds = make_mem(
            raw, patch_gt, source.GetProjection(), gdal.GDT_Int16
        )
        mask_ds = make_mem(
            source_mask, patch_gt, source.GetProjection(), gdal.GDT_Byte
        )

        # Project the four patch corners into the 11987 DEM CRS.
        transform = osr.CoordinateTransformation(source_srs, target_srs)

        def project_pixel(col, row):
            lon = patch_gt[0] + col * patch_gt[1] + row * patch_gt[2]
            lat = patch_gt[3] + col * patch_gt[4] + row * patch_gt[5]
            x, y, _ = transform.TransformPoint(lon, lat)
            return x, y

        corners = [
            project_pixel(0, 0),
            project_pixel(PATCH_SIZE, 0),
            project_pixel(PATCH_SIZE, PATCH_SIZE),
            project_pixel(0, PATCH_SIZE),
        ]
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        bounds = (min(xs), min(ys), max(xs), max(ys))

        span_x = bounds[2] - bounds[0]
        span_y = bounds[3] - bounds[1]

        in_width = math.ceil(span_x / INPUT_NOMINAL_M)
        in_height = math.ceil(span_y / INPUT_NOMINAL_M)
        ref_width = math.ceil(span_x / REFERENCE_NOMINAL_M)
        ref_height = math.ceil(span_y / REFERENCE_NOMINAL_M)

        input_warp = warp(
            raw_ds, bounds, in_width, in_height,
            "bilinear", -9999.0, gdal.GDT_Float32
        )
        input_mask_warp = warp(
            mask_ds, bounds, in_width, in_height,
            "near", 0, gdal.GDT_Byte
        )

        dem_warp = warp(
            dem, bounds, ref_width, ref_height,
            "bilinear", -9999.0, gdal.GDT_Float32
        )
        shade_warp = warp(
            shade_band2, bounds, ref_width, ref_height,
            "near", 0, gdal.GDT_Byte
        )
        gpm_warp = warp(
            gpm_warp_source, bounds, ref_width, ref_height,
            "near", None, gdal.GDT_Byte,
            dst_alpha=True, src_alpha=True
        )

        input_array = input_warp.ReadAsArray().astype(np.float32)
        input_valid = (
            (input_mask_warp.ReadAsArray() > 0)
            & np.isfinite(input_array)
            & (input_array != -9999.0)
        )
        input_array[~input_valid] = np.nan

        # Project the input support mask onto the reference grid.
        input_support_warp = warp(
            input_mask_warp, bounds, ref_width, ref_height,
            "near", 0, gdal.GDT_Byte
        )
        input_support_ref = input_support_warp.ReadAsArray() > 0

        elevation = dem_warp.ReadAsArray().astype(np.float32)
        dem_valid = (
            np.isfinite(elevation)
            & (elevation != -9999.0)
            & (elevation != float(dem_nodata))
        )
        elevation[~dem_valid] = np.nan

        shade_flags = shade_warp.ReadAsArray().astype(np.uint8)
        shade_255 = shade_flags == 255
        shade_zero = shade_flags == 0

        if gpm_warp.RasterCount != 4:
            raise RuntimeError("Expected RGB plus alpha from GoodPixel warp.")

        rgb = gpm_warp.ReadAsArray()[:3].astype(np.uint8)
        gpm_coverage = gpm_warp.GetRasterBand(4).ReadAsArray() > 0

        gray = (
            (rgb[0] == 200) & (rgb[1] == 200) & (rgb[2] == 200)
        )
        red = (
            (rgb[0] == 255) & (rgb[1] == 0) & (rgb[2] == 0)
        )
        black = (
            (rgb[0] == 0) & (rgb[1] == 0) & (rgb[2] == 0)
        )
        unknown = gpm_coverage & ~(gray | red | black)

        reference_primary = (
            dem_valid & input_support_ref & gpm_coverage
            & gray & shade_255
        )
        reference_sensitivity = (
            dem_valid & input_support_ref & gpm_coverage
            & red & shade_255
        )
        reference_dem_input_support = dem_valid & input_support_ref

        filename = f"aligned_{index:03d}.npz"

        np.savez_compressed(
            OUT / filename,

            input_raw_dn_5m=input_array.astype(np.float32),
            input_valid_mask_5m=input_valid.astype(np.uint8),

            reference_elevation_m=elevation.astype(np.float32),
            reference_dem_valid_mask=dem_valid.astype(np.uint8),

            reference_goodpixel_rgb=rgb,
            reference_goodpixel_coverage_mask=gpm_coverage.astype(np.uint8),
            reference_goodpixel_gray_mask=gray.astype(np.uint8),
            reference_goodpixel_red_mask=red.astype(np.uint8),
            reference_goodpixel_black_mask=black.astype(np.uint8),
            reference_goodpixel_unknown_mask=unknown.astype(np.uint8),

            reference_shade_band2=shade_flags,
            reference_shade_band2_255_mask=shade_255.astype(np.uint8),
            reference_shade_band2_zero_mask=shade_zero.astype(np.uint8),

            reference_input_support_mask=input_support_ref.astype(np.uint8),
            reference_dem_input_support_mask=(
                reference_dem_input_support.astype(np.uint8)
            ),
            reference_primary_candidate_mask=(
                reference_primary.astype(np.uint8)
            ),
            reference_sensitivity_candidate_mask=(
                reference_sensitivity.astype(np.uint8)
            ),

            common_projected_bounds=np.asarray(bounds, dtype=np.float64),
            input_shape_5m=np.asarray(
                [in_height, in_width], dtype=np.int32
            ),
            reference_shape=np.asarray(
                [ref_height, ref_width], dtype=np.int32
            ),
            input_actual_spacing_m=np.asarray(
                [span_y / in_height, span_x / in_width],
                dtype=np.float64,
            ),
            reference_actual_spacing_m=np.asarray(
                [span_y / ref_height, span_x / ref_width],
                dtype=np.float64,
            ),
            input_nominal_spacing_m=np.float32(INPUT_NOMINAL_M),
            reference_nominal_spacing_m=np.float32(REFERENCE_NOMINAL_M),

            source_row=np.int64(candidate["source_row"]),
            source_col=np.int64(candidate["source_col"]),
            source_valid_fraction=np.float64(candidate["valid_fraction"]),
            footprint_coverage=np.float64(
                candidate["footprint_coverage"]
            ),
        )

        iv = int(input_valid.sum())
        dv = int(dem_valid.sum())
        pv = int(reference_primary.sum())
        sv = int(reference_sensitivity.sum())

        total_input_valid += iv
        total_dem_valid += dv
        total_primary += pv
        total_sensitivity += sv

        records.append({
            "file": filename,
            "source_patch": candidate["file"],
            "source_row": candidate["source_row"],
            "source_col": candidate["source_col"],
            "source_valid_fraction": candidate["valid_fraction"],
            "footprint_coverage": candidate["footprint_coverage"],
            "input_shape": [in_height, in_width],
            "reference_shape": [ref_height, ref_width],
            "input_actual_spacing_m": [
                span_y / in_height, span_x / in_width
            ],
            "reference_actual_spacing_m": [
                span_y / ref_height, span_x / ref_width
            ],
            "input_valid_pixels": iv,
            "reference_dem_valid_pixels": dv,
            "reference_primary_candidate_pixels": pv,
            "reference_sensitivity_candidate_pixels": sv,
            "projected_bounds": list(bounds),
        })

        print(
            f"[{index:03d}/{len(candidates)}] {filename} "
            f"input={in_height}x{in_width} "
            f"reference={ref_height}x{ref_width} "
            f"DEM={dv:,} primary={pv:,} sensitivity={sv:,}",
            flush=True,
        )

        raw_ds = mask_ds = None
        input_warp = input_mask_warp = None
        dem_warp = shade_warp = gpm_warp = None
        input_support_warp = None

finally:
    source = dem = gpm = shade = None
    shade_band2 = None
    footprint_ds = None

summary = {
    "dataset": "TMC2_IFPASP_11987_INDEPENDENT_SITE_PAIRS_V2",
    "pair_count": len(records),
    "source_product": "Chandrayaan-2 TMC-2",
    "reference_product": "NAC_IFPASP_11987N234559_1",
    "target_crs": "11987 DEM projected CRS",
    "same_projected_footprint": True,
    "same_pixel_grid": False,
    "input": {
        "nominal_sampling_m": INPUT_NOMINAL_M,
        "resampling": "bilinear",
        "calibration": "UNVERIFIED_RAW_DN",
        "normalization": "Use unchanged BOOSTIMPCT1 training statistics",
    },
    "reference": {
        "elevation_units": "metres relative to product datum",
        "vertical_datum_details": "unresolved",
        "nominal_sampling_m": REFERENCE_NOMINAL_M,
        "elevation_resampling": "bilinear",
        "goodpixel_resampling": "nearest",
        "shade_band2_resampling": "nearest",
        "goodpixel_color_semantics": "not authoritatively decoded",
        "shade_band2_semantics": "availability-related flag; not confidence",
    },
    "selection": {
        "source_valid_fraction_minimum": MIN_SOURCE_VALID,
        "footprint_coverage_minimum": MIN_FOOTPRINT_COVERAGE,
        "training_window_overlap_count": overlap_count,
        "independent_candidate_count": len(candidates),
        "training_files_excluded": split["training_files"],
    },
    "masks": {
        "dem_valid": "DEM finite and not NoData",
        "primary_candidate": (
            "DEM valid AND input support AND GoodPixel coverage "
            "AND RGB gray (200,200,200) AND SHADE Band2 == 255"
        ),
        "sensitivity_candidate": (
            "DEM valid AND input support AND GoodPixel coverage "
            "AND RGB red (255,0,0) AND SHADE Band2 == 255"
        ),
        "gray_red_black_unknown_and_shade_flags_preserved_separately": True,
        "these_masks_are_provisional_not_verified_accuracy_classes": True,
    },
    "totals": {
        "input_valid_pixels": total_input_valid,
        "reference_dem_valid_pixels": total_dem_valid,
        "reference_primary_candidate_pixels": total_primary,
        "reference_sensitivity_candidate_pixels": total_sensitivity,
    },
    "one_metre_ground_truth": False,
    "scientific_note": (
        "This is independent-site evaluation against a nominal 3.99465m "
        "NAC IFP ASP DEM, not 1m ground truth. TMC-2 vertical calibration "
        "is unresolved. The 11987 product datum details are unresolved. "
        "GoodPixel RGB categories and SHADE Band2 are retained as separate "
        "flags; provisional masks must not be interpreted as verified "
        "quality classes. Reference and input grids are distinct."
    ),
    "patches": records,
}

(OUT / "manifest.json").write_text(json.dumps(summary, indent=2))

print("\n========== 11987 PAIR DATASET COMPLETE ==========")
print("Output:", OUT)
print("Pairs:", len(records))
print("Input valid pixels:", f"{total_input_valid:,}")
print("DEM valid pixels:", f"{total_dem_valid:,}")
print("Primary candidate pixels:", f"{total_primary:,}")
print("Sensitivity candidate pixels:", f"{total_sensitivity:,}")
print("Training-window overlaps:", overlap_count)
print("Calibration: UNVERIFIED_RAW_DN")
