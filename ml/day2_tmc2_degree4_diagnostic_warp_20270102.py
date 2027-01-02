from pathlib import Path
import csv
import numpy as np
import rasterio
from rasterio.transform import xy
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import map_coordinates
from pyproj import CRS, Transformer

ROOT = Path(".")
HOME = Path.home()

GCP = HOME / (
    "Downloads/ch2_tmc_ncn_20191125T0749024692_d_img_d18-2/"
    "geometry/calibrated/20191125/"
    "ch2_tmc_ncn_20191125T0749024692_g_grd_d18.csv"
)
RAW = HOME / (
    "Downloads/ch2_tmc_ncn_20191125T0749024692_d_img_d18-2/"
    "data/calibrated/20191125/"
    "ch2_tmc_ncn_20191125T0749024692_d_img_d18.img"
)
TARGET = ROOT / "data/aligned/ohrc_diagnostic_10m_expanded_20270101.tif"

OUT = ROOT / "data/aligned/tmc2_degree4_diagnostic_10m_20270102.tif"
MASK_OUT = ROOT / "data/aligned/tmc2_degree4_diagnostic_10m_validmask_20270102.tif"
REPORT = ROOT / "reports/day2_tmc2_degree4_diagnostic_warp_20270102.txt"

REPORT.parent.mkdir(parents=True, exist_ok=True)
OUT.parent.mkdir(parents=True, exist_ok=True)

def design(p, s, degree=4):
    return np.column_stack([
        p**i * s**j
        for total in range(degree + 1)
        for i in range(total + 1)
        for j in [total - i]
    ])

def derivatives(p, s, degree=4):
    terms = [
        (i, j)
        for total in range(degree + 1)
        for i in range(total + 1)
        for j in [total - i]
    ]
    dp = np.column_stack([
        np.zeros_like(p) if i == 0 else i * p**(i-1) * s**j
        for i, j in terms
    ])
    ds = np.column_stack([
        np.zeros_like(s) if j == 0 else j * p**i * s**(j-1)
        for i, j in terms
    ])
    return dp, ds

if not all(p.is_file() for p in (GCP, RAW, TARGET)):
    raise FileNotFoundError("One or more required input files are missing.")

expected_bytes = 174040 * 4000 * 2
if RAW.stat().st_size != expected_bytes:
    raise RuntimeError("TMC raw byte count does not match expected uint16 dimensions.")

with GCP.open(newline="") as f:
    rows = list(csv.DictReader(f))

pixel = np.array([int(r["Pixel"]) for r in rows], dtype=np.float64)
scan = np.array([int(r["Scan"]) for r in rows], dtype=np.float64)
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

p0, ps = pixel.mean(), (pixel.max() - pixel.min()) / 2
s0, ss = scan.mean(), (scan.max() - scan.min()) / 2
p = (pixel - p0) / ps
s = (scan - s0) / ss

A = design(p, s, 4)
cx, *_ = np.linalg.lstsq(A, x, rcond=None)
cy, *_ = np.linalg.lstsq(A, y, rcond=None)

# Inverse initialization is restricted to the measured GCP convex hull.
points = np.column_stack([x, y])
inverse = LinearNDInterpolator(
    points, np.column_stack([pixel, scan]), fill_value=np.nan
)

with rasterio.open(TARGET) as ref:
    profile = ref.profile.copy()
    width, height = ref.width, ref.height
    transform = ref.transform
    target_crs = ref.crs
    if width * height > 2_000_000:
        raise RuntimeError("Unexpectedly large target grid; refusing this diagnostic run.")

    rr, cc = np.indices((height, width))
    gx, gy = rasterio.transform.xy(
        transform, rr.ravel(), cc.ravel(), offset="center"
    )
    gx = np.asarray(gx)
    gy = np.asarray(gy)

initial = inverse(gx, gy)
inside = np.isfinite(initial).all(axis=1)

# Newton inversion of the degree-4 polynomial.
pp = np.full(gx.shape, np.nan, dtype=np.float64)
sscan = np.full(gy.shape, np.nan, dtype=np.float64)
pp[inside] = (initial[inside, 0] - p0) / ps
sscan[inside] = (initial[inside, 1] - s0) / ss

active = inside.copy()
for _ in range(12):
    idx = np.flatnonzero(active)
    if idx.size == 0:
        break

    q = design(pp[idx], sscan[idx], 4)
    dP, dS = derivatives(pp[idx], sscan[idx], 4)

    fx = q @ cx - gx[idx]
    fy = q @ cy - gy[idx]

    j11 = dP @ cx
    j12 = dS @ cx
    j21 = dP @ cy
    j22 = dS @ cy

    det = j11 * j22 - j12 * j21
    good = np.isfinite(det) & (np.abs(det) > 1e-12)

    bad_idx = idx[~good]
    active[bad_idx] = False

    idx = idx[good]
    if idx.size == 0:
        continue

    fx, fy = fx[good], fy[good]
    j11, j12, j21, j22, det = (
        j11[good], j12[good], j21[good], j22[good], det[good]
    )

    dpp = (j22 * fx - j12 * fy) / det
    dss = (-j21 * fx + j11 * fy) / det

    pp[idx] -= dpp
    sscan[idx] -= dss

# Forward residual and source bounds are mandatory validity checks.
idx = np.flatnonzero(inside)
q = design(pp[idx], sscan[idx], 4)
residual = np.hypot(q @ cx - gx[idx], q @ cy - gy[idx])

src_pixel = pp * ps + p0
src_scan = sscan * ss + s0

valid = (
    inside
    & np.isfinite(src_pixel)
    & np.isfinite(src_scan)
    & (src_pixel >= 0)
    & (src_pixel <= 3999)
    & (src_scan >= 0)
    & (src_scan <= 174039)
)

valid_idx = np.flatnonzero(valid)
residual_all = np.full(gx.shape, np.nan)
residual_all[idx] = residual
valid &= np.isfinite(residual_all) & (residual_all <= 1.0)

# Read the little-endian unsigned 16-bit source as a read-only memory map.
source = np.memmap(
    RAW, dtype="<u2", mode="r", shape=(174040, 4000)
)

out = np.full(gx.shape, -9999.0, dtype=np.float32)
vi = np.flatnonzero(valid)
samples = map_coordinates(
    source,
    [src_scan[vi], src_pixel[vi]],
    order=1,
    mode="constant",
    cval=0,
    prefilter=False
)
out[vi] = samples.astype(np.float32)

out = out.reshape(height, width)
mask = valid.reshape(height, width).astype(np.uint8)

profile.update(
    driver="GTiff",
    dtype="float32",
    count=1,
    nodata=-9999.0,
    compress="deflate",
    predictor=3,
    tiled=True,
    BIGTIFF="IF_SAFER",
)

with rasterio.open(OUT, "w", **profile) as dst:
    dst.write(out, 1)

mask_profile = profile.copy()
mask_profile.update(dtype="uint8", nodata=0, predictor=2)
with rasterio.open(MASK_OUT, "w", **mask_profile) as dst:
    dst.write(mask, 1)

valid_values = out[mask.astype(bool)]
lines = [
    "DAY 2 — TMC-2 DEGREE-4 DIAGNOSTIC WARP",
    f"GCP count: {len(rows)}",
    "Polynomial: total-degree 4, 15 terms",
    "Fit: all available GCPs",
    "Inverse: linear GCP-hull initialization + Newton iteration",
    "Sampling: bilinear",
    "Target: existing OHRC diagnostic 10 m grid",
    "CRS: provisional lunar equidistant cylindrical",
    "Source interpretation: little-endian uint16",
    f"Target dimensions: {width} x {height}",
    f"Valid output pixels: {int(mask.sum())}",
    f"Valid fraction: {mask.mean():.8f}",
    f"Output DN minimum: {float(valid_values.min()) if valid_values.size else 'none'}",
    f"Output DN maximum: {float(valid_values.max()) if valid_values.size else 'none'}",
    f"Output: {OUT}",
    f"Validity mask: {MASK_OUT}",
    "CAUTION: diagnostic resampling only; no independent geolocation claim.",
    "CAUTION: GCP convex hull limits inverse initialization; no extrapolation.",
]
REPORT.write_text("\n".join(lines) + "\n")
print(REPORT.read_text())
print(f"REPORT: {REPORT.resolve()}")
