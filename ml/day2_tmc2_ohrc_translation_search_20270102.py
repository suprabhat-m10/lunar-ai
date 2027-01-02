from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.signal import fftconvolve

T_PATH = Path("data/aligned/tmc2_degree4_diagnostic_10m_20270102.tif")
TM_PATH = Path("data/aligned/tmc2_degree4_diagnostic_10m_validmask_20270102.tif")
O_PATH = Path("data/aligned/ohrc_diagnostic_10m_expanded_20270101.tif")
OM_PATH = Path("data/aligned/ohrc_reference_1m_footprint_mask_20270102.tif")
REPORT = Path("reports/day2_tmc2_ohrc_translation_search_20270102.txt")

MAX_SHIFT = 30
MIN_OVERLAP = 5000

def xcorr(a, b):
    return fftconvolve(a, b[::-1, ::-1], mode="full")

def shift_scores(A, B, MA, MB, max_shift):
    # Masked cross-correlation sufficient statistics.
    m = xcorr(MA.astype(float), MB.astype(float))
    sa = xcorr((A * MA), MB.astype(float))
    sb = xcorr(MA.astype(float), (B * MB))
    saa = xcorr((A * A * MA), MB.astype(float))
    sbb = xcorr(MA.astype(float), (B * B * MB))
    sab = xcorr((A * MA), (B * MB))

    h, w = A.shape
    results = []

    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            iy, ix = h - 1 + dy, w - 1 + dx
            n = max(0.0, m[iy, ix])
            if n < MIN_OVERLAP:
                continue

            sx, sy = sa[iy, ix], sb[iy, ix]
            vx = saa[iy, ix] - sx * sx / n
            vy = sbb[iy, ix] - sy * sy / n
            cov = sab[iy, ix] - sx * sy / n

            if vx <= 1e-12 or vy <= 1e-12:
                continue

            r = cov / np.sqrt(vx * vy)
            results.append((float(r), int(round(n)), dy, dx))

    return sorted(results, reverse=True)

with rasterio.open(T_PATH) as t, \
     rasterio.open(TM_PATH) as tm, \
     rasterio.open(O_PATH) as o, \
     rasterio.open(OM_PATH) as om:

    if (t.width, t.height) != (o.width, o.height):
        raise RuntimeError("Diagnostic image dimensions differ.")
    if t.transform != o.transform or t.crs != o.crs:
        raise RuntimeError("Diagnostic grids are not identical.")

    T = t.read(1).astype(np.float64)
    O = o.read(1).astype(np.float64)
    MT = tm.read(1) > 0

    coverage = np.zeros((t.height, t.width), dtype=np.float32)
    reproject(
        source=rasterio.band(om, 1),
        destination=coverage,
        src_transform=om.transform,
        src_crs=om.crs,
        dst_transform=t.transform,
        dst_crs=t.crs,
        resampling=Resampling.average,
    )
    MO = coverage >= 0.99

    # Remove a 20 m boundary margin from the common mask.
    common = MT & MO
    interior = common.copy()
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            shifted = np.zeros_like(common)
            y0, y1 = max(0, dy), min(common.shape[0], common.shape[0] + dy)
            x0, x1 = max(0, dx), min(common.shape[1], common.shape[1] + dx)
            sy0, sy1 = max(0, -dy), min(common.shape[0], common.shape[0] - dy)
            sx0, sx1 = max(0, -dx), min(common.shape[1], common.shape[1] - dx)
            shifted[y0:y1, x0:x1] = common[sy0:sy1, sx0:sx1]
            interior &= shifted

    # Use independently valid source masks for translated comparisons.
    MA = MT
    MB = MO

    tg_y, tg_x = np.gradient(T)
    og_y, og_x = np.gradient(O)
    TG = np.hypot(tg_x, tg_y)
    OG = np.hypot(og_x, og_y)

    # Zero-shift score is included in each result set.
    intensity = shift_scores(T, O, MA, MB, MAX_SHIFT)
    gradient = shift_scores(TG, OG, MA, MB, MAX_SHIFT)

def describe(name, results):
    zero = next((r for r in results if r[2] == 0 and r[3] == 0), None)
    best = results[0] if results else None
    out = [f"{name}:"]
    if zero:
        out.append(
            f"  zero shift r={zero[0]:.8f}, overlap={zero[1]}"
        )
    if best:
        out.append(
            f"  best shift dy={best[2]}, dx={best[3]} pixels "
            f"({best[2]*10} m, {best[3]*10} m), "
            f"r={best[0]:.8f}, overlap={best[1]}"
        )
    else:
        out.append("  no valid shifts")
    out.append("  top five:")
    for r, n, dy, dx in results[:5]:
        out.append(
            f"    dy={dy:3d}, dx={dx:3d}, r={r:.8f}, overlap={n}"
        )
    return out

lines = [
    "DAY 2 — TMC-2 / OHRC BOUNDED TRANSLATION SEARCH",
    f"Search radius: +/-{MAX_SHIFT} pixels (10 m grid)",
    f"Minimum overlap: {MIN_OVERLAP} pixels",
    f"Common footprint pixels before erosion: {int(common.sum())}",
    f"Common interior pixels after 20 m erosion: {int(interior.sum())}",
    "Translation search uses each image's valid mask.",
    "Offsets are diagnostic candidates, not accepted corrections.",
    "",
]
lines += describe("INTENSITY", intensity)
lines += [""]
lines += describe("GRADIENT MAGNITUDE", gradient)
lines += [
    "",
    "CAUTION: a high correlation at a shifted position does not validate the geolocation model.",
    "CAUTION: this search does not account for rotation, scale, parallax, or terrain-dependent displacement.",
    "CAUTION: no training pairs are authorized by this test.",
]

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"REPORT: {REPORT.resolve()}")
