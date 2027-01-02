import csv
from pathlib import Path
import numpy as np

p = Path.home() / (
    "Downloads/ch2_tmc_ncn_20191125T0749024692_d_img_d18-2/"
    "geometry/calibrated/20191125/"
    "ch2_tmc_ncn_20191125T0749024692_g_grd_d18.csv"
)

out = Path("reports/day2_tmc2_gcp_preflight_20270102.txt")
out.parent.mkdir(parents=True, exist_ok=True)

with p.open(newline="") as f:
    rows = list(csv.DictReader(f))

required = {"Longitude", "Latitude", "Pixel", "Scan"}
if not rows or not required.issubset(rows[0]):
    raise RuntimeError("Missing or invalid geometry CSV columns")

lon = np.array([float(r["Longitude"]) for r in rows])
lat = np.array([float(r["Latitude"]) for r in rows])
pixel = np.array([int(r["Pixel"]) for r in rows])
scan = np.array([int(r["Scan"]) for r in rows])

finite = np.isfinite(lon) & np.isfinite(lat)

lines = [
    "DAY 2 — TMC-2 GCP PREFLIGHT",
    f"Source: {p}",
    f"Records: {len(rows)}",
    f"Finite coordinates: {finite.sum()}",
    f"Unique detector sample positions: {len(np.unique(pixel))}",
    f"Unique scan positions: {len(np.unique(scan))}",
    f"Unique pixel-scan pairs: {len(set(zip(pixel, scan)))}",
    f"Pixel range: {pixel.min()} to {pixel.max()}",
    f"Scan range: {scan.min()} to {scan.max()}",
    f"Longitude range: {lon.min():.9f} to {lon.max():.9f}",
    f"Latitude range: {lat.min():.9f} to {lat.max():.9f}",
    f"Duplicate pixel-scan pairs: {len(rows) - len(set(zip(pixel, scan)))}",
    f"Grid completeness: {len(rows) == len(np.unique(pixel))*len(np.unique(scan))}",
    f"Finite-coordinate check: {finite.all()}",
]

out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\nREPORT: {out.resolve()}")
