from pathlib import Path
import json
import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

HOME = Path.home()
ROOT = HOME / "LunarAI-ML"
NATIVE = ROOT / "data/tmc2_native_5m_input_v1"
MANIFEST = NATIVE / "manifest.json"
SOURCE = (
    HOME / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/"
    "derived/20191125/"
    "ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
)
FOOTPRINTS = (
    ROOT / "reference/lroc_nac_dtms/"
    "nac_ifpasp_footprints_2025-12-15/"
    "extracted/NAC_IFPASP_DEMS_360.SHP"
)
SPLIT = ROOT / "models/tmc2_swinir_fixednorm_v1/spatial_split.json"
PAIR_MANIFEST = ROOT / "data/tmc2_boostimpct1_geospatial_pairs_v1/manifest.json"
OUT = ROOT / "reports/ifpasp_cluster_b_coverage_diagnostic_v3"

PRODUCTS = [
    "NAC_IFPASP_17564N235098_1",
    "NAC_IFPASP_17557N235102_1",
    "NAC_IFPASP_17561N235129_1",
]
THRESHOLDS = [0.99, 0.95, 0.90, 0.80, 0.50]
PATCH = 256
MIN_VALID = 0.995

for p in (MANIFEST, SOURCE, FOOTPRINTS, SPLIT, PAIR_MANIFEST):
    if not p.is_file():
        raise FileNotFoundError(p)
OUT.mkdir(parents=True, exist_ok=False)

native = json.loads(MANIFEST.read_text())
split = json.loads(SPLIT.read_text())
pairs = json.loads(PAIR_MANIFEST.read_text())

pair_by_file = {x["file"]: x for x in pairs["patches"]}
historical = []
for filename in split["training_files"]:
    if filename not in pair_by_file:
        raise RuntimeError(f"Missing historical training record: {filename}")
    x = pair_by_file[filename]
    historical.append((
        int(x["source_row"]), int(x["source_col"]), filename
    ))

def overlaps_historical(row, col):
    for tr, tc, filename in historical:
        if (row < tr + PATCH and tr < row + PATCH
                and col < tc + PATCH and tc < col + PATCH):
            return filename
    return None

source = gdal.Open(str(SOURCE), gdal.GA_ReadOnly)
if source is None:
    raise RuntimeError("Cannot open native TMC-2 raster.")

native_srs = osr.SpatialReference()
native_srs.ImportFromWkt(source.GetProjection())
native_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

a, b, c, d, e, f = native["source_transform"]

def make_polygon(row, col):
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for px, py in (
        (col, row), (col + PATCH, row),
        (col + PATCH, row + PATCH), (col, row + PATCH),
        (col, row),
    ):
        ring.AddPoint_2D(
            float(c + px*a + py*b),
            float(f + px*d + py*e),
        )
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    return poly

shp = ogr.Open(str(FOOTPRINTS), 0)
layer = shp.GetLayer()
layer_srs = layer.GetSpatialRef().Clone()
layer_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
transform = osr.CoordinateTransformation(layer_srs, native_srs)

geometries = {}
for feature in layer:
    name = feature.GetField("Name")
    if name in PRODUCTS:
        geom = feature.GetGeometryRef().Clone()
        if geom.Transform(transform) != 0:
            raise RuntimeError(f"Transform failed: {name}")
        geometries[name] = geom

if set(geometries) != set(PRODUCTS):
    raise RuntimeError("Not all cluster B footprint geometries were found.")

records = []
excluded_historical = 0
excluded_native_valid = 0

for record in native["patches"]:
    row = int(record["source_row"])
    col = int(record["source_col"])

    if overlaps_historical(row, col):
        excluded_historical += 1
        continue

    with np.load(NATIVE / record["file"]) as z:
        valid_fraction = float(np.mean(z["valid_mask"] > 0))

    if valid_fraction < MIN_VALID:
        excluded_native_valid += 1
        continue

    poly = make_polygon(row, col)
    area = poly.GetArea()
    if area <= 0:
        continue

    for name in PRODUCTS:
        inter = poly.Intersection(geometries[name])
        coverage = (
            inter.GetArea() / area
            if inter is not None and not inter.IsEmpty()
            else 0.0
        )
        if coverage > 0:
            records.append({
                "file": record["file"],
                "row": row,
                "col": col,
                "product": name,
                "coverage": float(coverage),
                "native_valid_fraction": valid_fraction,
            })

summary = {
    "experiment": "Cluster B geometric coverage diagnostic",
    "cluster": "B",
    "products": PRODUCTS,
    "historical_training_windows_excluded": len(historical),
    "overlapping_native_patches_excluded": excluded_historical,
    "native_validity_excluded": excluded_native_valid,
    "threshold_counts": {},
    "per_product": {},
    "candidate_records": records,
    "interpretation": (
        "Geometric footprint coverage only. Not a measurement of "
        "valid DEM pixels, GoodPixel support, or usable supervision."
    ),
}

for threshold in THRESHOLDS:
    selected = [r for r in records if r["coverage"] >= threshold]
    summary["threshold_counts"][str(threshold)] = {
        "unique_native_patches": len({r["file"] for r in selected}),
        "product_assignments": len(selected),
    }

for name in PRODUCTS:
    rows = [r for r in records if r["product"] == name]
    summary["per_product"][name] = {
        "intersecting_patches": len(rows),
        "max_coverage": max((r["coverage"] for r in rows), default=0.0),
        "counts_by_threshold": {
            str(t): sum(r["coverage"] >= t for r in rows)
            for t in THRESHOLDS
        },
    }

out = OUT / "cluster_b_coverage.json"
out.write_text(json.dumps(summary, indent=2))

print("========== CLUSTER B COVERAGE ==========")
print("Native patches:", len(native["patches"]))
print("Historical overlaps excluded:", excluded_historical)
print("Native validity excluded:", excluded_native_valid)
for threshold, values in summary["threshold_counts"].items():
    print(
        f"Coverage >= {float(threshold):.0%}: "
        f"{values['unique_native_patches']} unique patches; "
        f"{values['product_assignments']} product assignments"
    )
print("\n========== PER PRODUCT ==========")
for name, values in summary["per_product"].items():
    print(name, values)
print("\nReport:", out)
print("No dataset, model, or checkpoint was modified.")
