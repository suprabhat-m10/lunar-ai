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
OUT = ROOT / "reports/ifpasp_cluster_b_subwindows_v1"

PRODUCTS = [
    "NAC_IFPASP_17564N235098_1",
    "NAC_IFPASP_17557N235102_1",
    "NAC_IFPASP_17561N235129_1",
]
WINDOW_SIZES = [128, 64]
THRESHOLDS = [0.99, 0.95, 0.90]
PATCH = 256
MIN_VALID = 0.995

for p in (MANIFEST, SOURCE, FOOTPRINTS, SPLIT, PAIR_MANIFEST):
    if not p.is_file():
        raise FileNotFoundError(p)

if OUT.exists():
    raise FileExistsError(f"Preserving existing report: {OUT}")

native = json.loads(MANIFEST.read_text())
split = json.loads(SPLIT.read_text())
pairs = json.loads(PAIR_MANIFEST.read_text())
pair_by_file = {x["file"]: x for x in pairs["patches"]}

historical = []
for filename in split["training_files"]:
    if filename not in pair_by_file:
        raise RuntimeError(f"Missing historical training record: {filename}")
    x = pair_by_file[filename]
    historical.append((int(x["source_row"]), int(x["source_col"]), filename))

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

def make_polygon(row, col, size):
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
    raise RuntimeError("Missing cluster B footprint geometry.")

records = []
excluded_historical = 0
excluded_windows_validity = {str(s): 0 for s in WINDOW_SIZES}
tested_windows = {str(s): 0 for s in WINDOW_SIZES}

for record in native["patches"]:
    row = int(record["source_row"])
    col = int(record["source_col"])

    if overlaps_historical(row, col):
        excluded_historical += 1
        continue

    with np.load(NATIVE / record["file"]) as z:
        valid = z["valid_mask"] > 0

    if valid.shape != (PATCH, PATCH):
        raise RuntimeError(f"Unexpected mask shape: {record['file']}")

    for size in WINDOW_SIZES:
        for wy in range(0, PATCH, size):
            for wx in range(0, PATCH, size):
                tested_windows[str(size)] += 1
                vm = valid[wy:wy+size, wx:wx+size]
                valid_fraction = float(vm.mean())

                if valid_fraction < MIN_VALID:
                    excluded_windows_validity[str(size)] += 1
                    continue

                wr, wc = row + wy, col + wx
                poly = make_polygon(wr, wc, size)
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
                            "parent_file": record["file"],
                            "window_size": size,
                            "window_row_offset": wy,
                            "window_col_offset": wx,
                            "source_row": wr,
                            "source_col": wc,
                            "product": name,
                            "coverage": float(coverage),
                            "native_valid_fraction": valid_fraction,
                        })

summary = {
    "experiment": "Cluster B non-overlapping subwindow coverage diagnostic",
    "products": PRODUCTS,
    "window_sizes": WINDOW_SIZES,
    "historical_training_windows_excluded": len(historical),
    "native_parent_patches_excluded_for_historical_overlap": excluded_historical,
    "minimum_native_valid_fraction": MIN_VALID,
    "geometric_thresholds": THRESHOLDS,
    "tested_windows": tested_windows,
    "windows_excluded_for_native_validity": excluded_windows_validity,
    "results": {},
    "records": records,
    "interpretation": (
        "Geometric footprint coverage and native input validity only. "
        "Does not establish DEM pixel validity, GoodPixel support, "
        "vertical calibration, or independent elevation accuracy. "
        "Cluster B remains retrospective holdout only."
    ),
}

for size in WINDOW_SIZES:
    subset = [r for r in records if r["window_size"] == size]
    result = {
        "intersecting_product_assignments": len(subset),
        "unique_windows": len({
            (r["parent_file"], r["window_row_offset"], r["window_col_offset"])
            for r in subset
        }),
        "thresholds": {},
        "per_product": {},
    }

    for threshold in THRESHOLDS:
        selected = [r for r in subset if r["coverage"] >= threshold]
        result["thresholds"][str(threshold)] = {
            "unique_windows": len({
                (r["parent_file"], r["window_row_offset"], r["window_col_offset"])
                for r in selected
            }),
            "product_assignments": len(selected),
        }

    for name in PRODUCTS:
        rows = [r for r in subset if r["product"] == name]
        result["per_product"][name] = {
            "intersecting_windows": len(rows),
            "max_coverage": max((r["coverage"] for r in rows), default=0.0),
            "threshold_counts": {
                str(t): sum(r["coverage"] >= t for r in rows)
                for t in THRESHOLDS
            },
        }

    summary["results"][str(size)] = result

OUT.mkdir(parents=True, exist_ok=False)
report = OUT / "cluster_b_subwindow_coverage.json"
report.write_text(json.dumps(summary, indent=2))

print("========== CLUSTER B SUBWINDOW COVERAGE ==========")
print("Historical parent patches excluded:", excluded_historical)

for size in WINDOW_SIZES:
    result = summary["results"][str(size)]
    print(f"\n--- {size}x{size} windows ---")
    print("Tested:", tested_windows[str(size)])
    print("Validity excluded:", excluded_windows_validity[str(size)])
    for threshold, counts in result["thresholds"].items():
        print(
            f"Coverage >= {float(threshold):.0%}: "
            f"{counts['unique_windows']} unique windows; "
            f"{counts['product_assignments']} product assignments"
        )
    print("Per product:")
    for name, values in result["per_product"].items():
        print(name, values)

print("\nReport:", report)
print("No training, validation, model, or checkpoint files modified.")
