from pathlib import Path
import json
import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

ROOT = Path.home() / "LunarAI-ML"
REPORT = ROOT / "reports/ifpasp_cluster_b_subwindows_v1/cluster_b_subwindow_coverage.json"
BASE = ROOT / "reference/lroc_nac_dtms/additional_ifpasp_products"
MASKS = ROOT / "data/ifpasp_goodpixel_masks_v1"
OUT = ROOT / "reports/ifpasp_cluster_b_pixel_support_v1"

PRODUCT = "NAC_IFPASP_17557N235102_1"
DEM_PATH = BASE / PRODUCT / f"{PRODUCT}_DEM.TIF"
MASK_PATH = MASKS / f"{PRODUCT}_GOODPIXEL_ALIGNED.tif"

NATIVE_MANIFEST = ROOT / "data/tmc2_native_5m_input_v1/manifest.json"
NATIVE = ROOT / "data/tmc2_native_5m_input_v1"

for p in (REPORT, DEM_PATH, MASK_PATH, NATIVE_MANIFEST):
    if not p.is_file():
        raise FileNotFoundError(p)

if OUT.exists():
    raise FileExistsError(f"Preserving existing report: {OUT}")

report = json.loads(REPORT.read_text())
native = json.loads(NATIVE_MANIFEST.read_text())

candidates = [
    r for r in report["records"]
    if r["window_size"] == 64
    and r["product"] == PRODUCT
    and r["coverage"] >= 0.99
]

if not candidates:
    raise RuntimeError("No qualifying 64x64 candidates found.")

dem = gdal.Open(str(DEM_PATH), gdal.GA_ReadOnly)
mask = gdal.Open(str(MASK_PATH), gdal.GA_ReadOnly)

if dem is None or mask is None:
    raise RuntimeError("Cannot open product DEM or aligned GoodPixel mask.")

if (dem.RasterXSize, dem.RasterYSize) != (mask.RasterXSize, mask.RasterYSize):
    raise RuntimeError("DEM and aligned mask dimensions differ.")

if not np.allclose(dem.GetGeoTransform(), mask.GetGeoTransform(), atol=1e-9):
    raise RuntimeError("DEM and aligned mask geotransforms differ.")

dem_srs = osr.SpatialReference()
dem_srs.ImportFromWkt(dem.GetProjection())
dem_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

native_srs = osr.SpatialReference()
native_srs.ImportFromWkt(native["source_crs"])
native_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

to_dem = osr.CoordinateTransformation(native_srs, dem_srs)
inv_gt = gdal.InvGeoTransform(dem.GetGeoTransform())
if inv_gt is None:
    raise RuntimeError("Cannot invert DEM geotransform.")

a, b, c, d, e, f = native["source_transform"]

def native_window_polygon(row, col, size):
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for px, py in (
        (col, row), (col + size, row),
        (col + size, row + size), (col, row + size),
        (col, row),
    ):
        ring.AddPoint_2D(
            float(c + px*a + py*b),
            float(f + px*d + py*e),
        )
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    if poly.Transform(to_dem) != 0:
        raise RuntimeError("Native-to-reference geometry transform failed.")
    return poly

results = []

for r in candidates:
    poly = native_window_polygon(
        int(r["source_row"]),
        int(r["source_col"]),
        int(r["window_size"]),
    )

    minx, maxx, miny, maxy = poly.GetEnvelope()[0], poly.GetEnvelope()[1], poly.GetEnvelope()[2], poly.GetEnvelope()[3]

    corners = [
        gdal.ApplyGeoTransform(inv_gt, x, y)
        for x, y in ((minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy))
    ]

    xoff = max(0, int(np.floor(min(p[0] for p in corners))) - 2)
    yoff = max(0, int(np.floor(min(p[1] for p in corners))) - 2)
    xend = min(dem.RasterXSize, int(np.ceil(max(p[0] for p in corners))) + 2)
    yend = min(dem.RasterYSize, int(np.ceil(max(p[1] for p in corners))) + 2)
    width, height = xend - xoff, yend - yoff

    if width <= 0 or height <= 0:
        raise RuntimeError("Candidate falls outside reference raster.")

    gt = list(dem.GetGeoTransform())
    local_gt = (
        gt[0] + xoff*gt[1] + yoff*gt[2], gt[1], gt[2],
        gt[3] + xoff*gt[4] + yoff*gt[5], gt[4], gt[5],
    )

    mem = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Byte)
    mem.SetGeoTransform(local_gt)
    mem.SetProjection(dem.GetProjection())

    vec = ogr.GetDriverByName("Memory").CreateDataSource("")
    layer = vec.CreateLayer("window", srs=dem_srs, geom_type=ogr.wkbPolygon)
    feat = ogr.Feature(layer.GetLayerDefn())
    feat.SetGeometry(poly)
    layer.CreateFeature(feat)
    feat = None

    gdal.RasterizeLayer(mem, [1], layer, burn_values=[1])
    inside = mem.GetRasterBand(1).ReadAsArray() > 0

    elev = dem.GetRasterBand(1).ReadAsArray(xoff, yoff, width, height)
    cats = mask.GetRasterBand(1).ReadAsArray(xoff, yoff, width, height)

    nodata = dem.GetRasterBand(1).GetNoDataValue()
    dem_valid = np.isfinite(elev)
    if nodata is not None:
        dem_valid &= elev != nodata

    n = int(inside.sum())
    if n == 0:
        raise RuntimeError("No reference pixel centres fell inside candidate.")

    valid_count = int((inside & dem_valid).sum())
    counts = {
        str(code): int((inside & (cats == code)).sum())
        for code in (0, 1, 2, 3)
    }
    valid_by_class = {
        str(code): int((inside & dem_valid & (cats == code)).sum())
        for code in (0, 1, 2, 3)
    }

    results.append({
        "parent_file": r["parent_file"],
        "source_row": r["source_row"],
        "source_col": r["source_col"],
        "window_row_offset": r["window_row_offset"],
        "window_col_offset": r["window_col_offset"],
        "geometric_coverage": r["coverage"],
        "reference_pixel_centres_inside": n,
        "dem_valid_pixels": valid_count,
        "dem_valid_fraction": valid_count / n,
        "goodpixel_category_counts": counts,
        "dem_valid_by_category": valid_by_class,
        "category_1_operational_candidate_fraction": counts["1"] / n,
        "dem_valid_and_category_1_fraction": valid_by_class["1"] / n,
        "category_semantics_verified": False,
    })

    vec = None
    mem = None

OUT.mkdir(parents=True, exist_ok=False)
payload = {
    "product": PRODUCT,
    "candidate_count": len(results),
    "results": results,
    "interpretation": (
        "Pixel-centre rasterization of geometrically qualifying native windows. "
        "GoodPixel categories are reported as categorical counts only; their "
        "scientific meanings are not verified. This is a support diagnostic, "
        "not an accuracy evaluation."
    ),
}
dest = OUT / "cluster_b_pixel_support.json"
dest.write_text(json.dumps(payload, indent=2))

print("========== CLUSTER B PIXEL SUPPORT ==========")
for x in results:
    print("\nCandidate:", x["parent_file"])
    print("Native origin:", x["source_row"], x["source_col"])
    print("Window offset:", x["window_row_offset"], x["window_col_offset"])
    print("Geometric coverage:", x["geometric_coverage"])
    print("Reference pixel centres:", x["reference_pixel_centres_inside"])
    print("DEM valid fraction:", x["dem_valid_fraction"])
    print("GoodPixel categories:", x["goodpixel_category_counts"])
    print("DEM valid by category:", x["dem_valid_by_category"])
    print("DEM-valid category-1 fraction:", x["dem_valid_and_category_1_fraction"])

print("\nReport:", dest)
print("No model, training, validation, or checkpoint files modified.")
