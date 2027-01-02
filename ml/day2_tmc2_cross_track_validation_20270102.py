import csv
from pathlib import Path
import numpy as np
from pyproj import CRS, Transformer

source = Path.home() / (
    "Downloads/ch2_tmc_ncn_20191125T0749024692_d_img_d18-2/"
    "geometry/calibrated/20191125/"
    "ch2_tmc_ncn_20191125T0749024692_g_grd_d18.csv"
)
out = Path("reports/day2_tmc2_cross_track_validation_20270102.txt")

with source.open(newline="") as f:
    rows = list(csv.DictReader(f))

pixel = np.array([int(r["Pixel"]) for r in rows], float)
scan = np.array([int(r["Scan"]) for r in rows], float)
lon = np.array([float(r["Longitude"]) for r in rows])
lat = np.array([float(r["Latitude"]) for r in rows])

src = CRS.from_proj4("+proj=longlat +R=1737400 +no_defs +type=crs")
dst = CRS.from_proj4(
    "+proj=eqc +lat_ts=5.396027 +lat_0=5.396027 "
    "+lon_0=234.686231 +R=1737400 +units=m +no_defs +type=crs"
)
transformer = Transformer.from_crs(src, dst, always_xy=True)
x, y = transformer.transform(lon, lat)
x, y = np.asarray(x), np.asarray(y)

unique_pixel = np.unique(pixel)
pixel_index = np.searchsorted(unique_pixel, pixel)

# Withhold interior detector columns; retain both outer edges.
held_columns = np.arange(4, len(unique_pixel) - 1, 5)
test = np.isin(pixel_index, held_columns)

p = (pixel - pixel.mean()) / (pixel.max() - pixel.min()) * 2
s = (scan - scan.mean()) / (scan.max() - scan.min()) * 2

def design(a, b, degree):
    return np.column_stack([
        a**i * b**j
        for total in range(degree + 1)
        for i in range(total + 1)
        for j in [total - i]
    ])

lines = [
    "DAY 2 — TMC-2 CROSS-TRACK HOLDOUT VALIDATION",
    f"Total GCPs: {len(rows)}",
    f"Unique detector columns: {len(unique_pixel)}",
    f"Withheld detector columns: {unique_pixel[held_columns].tolist()}",
    f"Training GCPs: {(~test).sum()}",
    f"Withheld GCPs: {test.sum()}",
    "Split: complete interior detector columns withheld",
    "Outer detector columns retained in training",
    ""
]

for degree in (2, 3, 4):
    A = design(p, s, degree)
    cx, *_ = np.linalg.lstsq(A[~test], x[~test], rcond=None)
    cy, *_ = np.linalg.lstsq(A[~test], y[~test], rcond=None)

    dx = A[test] @ cx - x[test]
    dy = A[test] @ cy - y[test]
    error = np.hypot(dx, dy)

    lines.extend([
        f"POLYNOMIAL DEGREE {degree}",
        f"RMSE: {np.sqrt(np.mean(error**2)):.6f} m",
        f"Median: {np.median(error):.6f} m",
        f"P95: {np.percentile(error,95):.6f} m",
        f"Maximum: {np.max(error):.6f} m",
        ""
    ])

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"REPORT: {out.resolve()}")
