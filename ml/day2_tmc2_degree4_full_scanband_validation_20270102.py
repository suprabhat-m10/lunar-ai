import csv
from pathlib import Path
import numpy as np
from pyproj import CRS, Transformer

source = Path.home() / (
    "Downloads/ch2_tmc_ncn_20191125T0749024692_d_img_d18-2/"
    "geometry/calibrated/20191125/"
    "ch2_tmc_ncn_20191125T0749024692_g_grd_d18.csv"
)

report = Path("reports/day2_tmc2_degree4_full_scanband_validation_20270102.txt")
report.parent.mkdir(parents=True, exist_ok=True)

with source.open(newline="") as f:
    rows = list(csv.DictReader(f))

pixel = np.array([int(r["Pixel"]) for r in rows], dtype=float)
scan = np.array([int(r["Scan"]) for r in rows], dtype=float)
lon = np.array([float(r["Longitude"]) for r in rows])
lat = np.array([float(r["Latitude"]) for r in rows])

src_crs = CRS.from_proj4(
    "+proj=longlat +R=1737400 +no_defs +type=crs"
)
dst_crs = CRS.from_proj4(
    "+proj=eqc +lat_ts=5.396027 +lat_0=5.396027 "
    "+lon_0=234.686231 +x_0=0 +y_0=0 "
    "+R=1737400 +units=m +no_defs +type=crs"
)

transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
x, y = transformer.transform(lon, lat)
x, y = np.asarray(x), np.asarray(y)

# Normalize image coordinates for numerical stability.
p = (pixel - pixel.mean()) / (pixel.max() - pixel.min()) * 2
s = (scan - scan.mean()) / (scan.max() - scan.min()) * 2

# Hold out spatial blocks, rather than randomly selected individual points.
pb = np.floor((pixel - pixel.min()) / 5).astype(int)
sb = np.floor((scan - scan.min()) / 100).astype(int)
test = (sb % 5 == 0)

def design(a, b, degree):
    return np.column_stack([
        a**i * b**j
        for total in range(degree + 1)
        for i in range(total + 1)
        for j in [total - i]
    ])

lines = [
    "DAY 2 — TMC-2 GEOLOCATION TRANSFORMATION VALIDATION",
    f"Source: {source}",
    f"Total GCPs: {len(rows)}",
    f"Training GCPs: {(~test).sum()}",
    f"Spatially withheld GCPs: {test.sum()}",
    "CRS: provisional lunar equidistant cylindrical",
    "Validation: spatially blocked withheld GCPs",
    "",
]

for degree in (3, 4):
    A = design(p, s, degree)
    coef_x, *_ = np.linalg.lstsq(A[~test], x[~test], rcond=None)
    coef_y, *_ = np.linalg.lstsq(A[~test], y[~test], rcond=None)

    dx = A[test] @ coef_x - x[test]
    dy = A[test] @ coef_y - y[test]
    error = np.hypot(dx, dy)

    lines.extend([
        f"POLYNOMIAL DEGREE {degree}",
        f"RMSE: {np.sqrt(np.mean(error**2)):.6f} m",
        f"Median: {np.median(error):.6f} m",
        f"P95: {np.percentile(error, 95):.6f} m",
        f"Maximum: {np.max(error):.6f} m",
        f"Easting bias: {np.mean(dx):.6f} m",
        f"Northing bias: {np.mean(dy):.6f} m",
        "",
    ])

report.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"REPORT: {report.resolve()}")
