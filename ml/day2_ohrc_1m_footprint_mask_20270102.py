from pathlib import Path
import csv
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin

R = 1737400.0
LAT0 = 5.396027
LON0 = 234.686231
LAT_TS = 5.396027

geometry_csv = Path(
    "/Users/suprabhatmanoorkar/Downloads/LunarAI-ISRO-raw/"
    "extracted/ohrc/geometry/calibrated/20220320/"
    "ch2_ohr_ncp_20220320T2133025866_g_grd_d18.csv"
)
reference = Path("data/aligned/ohrc_reference_1m_20270102.tif")
mask_path = Path("data/aligned/ohrc_reference_1m_footprint_mask_20270102.tif")
report = Path("reports/day2_ohrc_1m_footprint_mask_20270102.txt")

records = []
with geometry_csv.open(newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        records.append((
            float(row["Longitude"]),
            float(row["Latitude"]),
            int(float(row["Pixel"])),
            int(float(row["Scan"]))
        ))

# Construct the perimeter from the sampled scan rows.
by_scan = {}
for lon, lat, pixel, scan in records:
    by_scan.setdefault(scan, []).append((pixel, lon, lat))

scans = sorted(by_scan)
rows = {}
for scan in scans:
    rows[scan] = sorted(by_scan[scan], key=lambda v: v[0])

first = rows[scans[0]]
last = rows[scans[-1]]

boundary = [(lon, lat) for _, lon, lat in first]

for scan in scans[1:]:
    _, lon, lat = rows[scan][-1]
    boundary.append((lon, lat))

boundary.extend((lon, lat) for _, lon, lat in reversed(last[:-1]))

for scan in reversed(scans[1:-1]):
    _, lon, lat = rows[scan][0]
    boundary.append((lon, lat))

def project(lon, lat):
    x = R * np.deg2rad(lon - LON0) * np.cos(np.deg2rad(LAT_TS))
    y = R * np.deg2rad(lat - LAT0)
    return x, y

projected = [project(lon, lat) for lon, lat in boundary]

# Close the polygon explicitly for rasterization.
if projected[0] != projected[-1]:
    projected.append(projected[0])

# Shoelace area check: detects degenerate boundaries.
area2 = sum(
    projected[i][0] * projected[i + 1][1]
    - projected[i + 1][0] * projected[i][1]
    for i in range(len(projected) - 1)
)
polygon_area = abs(area2) / 2.0

if polygon_area <= 0:
    raise RuntimeError("Sampled OHRC footprint polygon has zero area.")

polygon_geojson = {
    "type": "Polygon",
    "coordinates": [[list(point) for point in projected]]
}

with rasterio.open(reference) as src:
    transform = src.transform
    shape = (src.height, src.width)
    crs = src.crs

    mask = rasterize(
        [(polygon_geojson, 1)],
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=False,
        dtype="uint8"
    )

    profile = {
        "driver": "GTiff",
        "height": src.height,
        "width": src.width,
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "DEFLATE",
        "nodata": 0,
    }

with rasterio.open(mask_path, "w", **profile) as dst:
    dst.write(mask, 1)

inside = int(np.count_nonzero(mask))
total = int(mask.size)

lines = [
    "DAY 2 — OHRC 1 M SAMPLED-BOUNDARY FOOTPRINT MASK",
    f"Geometry CSV: {geometry_csv}",
    f"Reference grid: {reference}",
    f"Mask output: {mask_path}",
    f"Geometry records: {len(records)}",
    f"Unique scan rows: {len(scans)}",
    f"Boundary vertices: {len(boundary)}",
    "Polygon validity: previously checked in sampled-boundary geometry audit",
    f"Polygon area (shoelace): {polygon_area:.3f} square metres",
    f"Grid dimensions: {mask.shape[1]} x {mask.shape[0]}",
    f"Mask pixels inside: {inside}",
    f"Mask pixels outside: {total - inside}",
    f"Inside fraction: {inside / total:.8f}",
    "CAUTION: footprint is estimated from sampled GCP boundary.",
    "CAUTION: this is not a certified camera footprint.",
    "CAUTION: mask does not establish TMC-2/OHRC correspondence.",
]

report.parent.mkdir(parents=True, exist_ok=True)
report.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"REPORT: {report.resolve()}")
