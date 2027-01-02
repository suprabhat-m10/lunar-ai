import csv
from pathlib import Path
import numpy as np
from pyproj import CRS, Transformer

source = Path.home() / (
    "Downloads/ch2_tmc_ncn_20191125T0749024692_d_img_d18-2/"
    "geometry/calibrated/20191125/"
    "ch2_tmc_ncn_20191125T0749024692_g_grd_d18.csv"
)
out = Path("reports/day2_tmc2_degree3_residual_diagnostic_20270102.txt")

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

p = (pixel - pixel.mean()) / (pixel.max() - pixel.min()) * 2
s = (scan - scan.mean()) / (scan.max() - scan.min()) * 2

def design(a, b):
    return np.column_stack([
        a**i * b**j
        for total in range(4)
        for i in range(total + 1)
        for j in [total - i]
    ])

A = design(p, s)
pb = np.floor((pixel - pixel.min()) / 5).astype(int)
sb = np.floor((scan - scan.min()) / 100).astype(int)
test = ((pb + sb) % 5 == 0)

cx, *_ = np.linalg.lstsq(A[~test], x[~test], rcond=None)
cy, *_ = np.linalg.lstsq(A[~test], y[~test], rcond=None)

dx = A @ cx - x
dy = A @ cy - y
err = np.hypot(dx, dy)

lines = [
    "DAY 2 — TMC-2 DEGREE-3 RESIDUAL DIAGNOSTIC",
    f"Total GCPs: {len(rows)}",
    f"Training points: {(~test).sum()}",
    f"Withheld points: {test.sum()}",
    "",
]

for name, mask in (("TRAINING", ~test), ("WITHHELD", test)):
    e = err[mask]
    lines.extend([
        name,
        f"Count: {len(e)}",
        f"RMSE: {np.sqrt(np.mean(e**2)):.6f} m",
        f"Median: {np.median(e):.6f} m",
        f"P95: {np.percentile(e,95):.6f} m",
        f"Maximum: {np.max(e):.6f} m",
        "",
    ])

lines.append("WITHHELD RESIDUALS BY DETECTOR SAMPLE")
for value in np.unique(pixel):
    mask = test & (pixel == value)
    if mask.sum():
        lines.append(
            f"Pixel {int(value):4d}: n={mask.sum():4d}, "
            f"RMSE={np.sqrt(np.mean(err[mask]**2)):9.4f} m, "
            f"P95={np.percentile(err[mask],95):9.4f} m, "
            f"MAX={np.max(err[mask]):9.4f} m"
        )

lines.append("")
lines.append("WITHHELD RESIDUALS BY SCAN REGION")
edges = np.linspace(scan.min(), scan.max() + 1, 9)
for lo, hi in zip(edges[:-1], edges[1:]):
    mask = test & (scan >= lo) & (scan < hi)
    if mask.sum():
        lines.append(
            f"Scan [{lo:.0f},{hi:.0f}): n={mask.sum():5d}, "
            f"RMSE={np.sqrt(np.mean(err[mask]**2)):9.4f} m, "
            f"P95={np.percentile(err[mask],95):9.4f} m, "
            f"MAX={np.max(err[mask]):9.4f} m"
        )

worst = np.argsort(np.where(test, err, -1))[-20:][::-1]
lines.extend(["", "20 LARGEST WITHHELD RESIDUALS"])
for i in worst:
    lines.append(
        f"pixel={pixel[i]:.0f}, scan={scan[i]:.0f}, "
        f"dx={dx[i]:.4f} m, dy={dy[i]:.4f} m, "
        f"error={err[i]:.4f} m"
    )

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\nREPORT: {out.resolve()}")
