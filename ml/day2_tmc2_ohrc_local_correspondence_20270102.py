from pathlib import Path
import numpy as np
import rasterio
from scipy.ndimage import sobel, binary_erosion

TMC = "data/aligned/tmc2_degree4_diagnostic_10m_20270102.tif"
MASK = "data/aligned/tmc2_degree4_diagnostic_10m_validmask_20270102.tif"
OHRC = "data/aligned/ohrc_diagnostic_10m_expanded_20270101.tif"
OUT = Path("reports/day2_tmc2_ohrc_local_correspondence_20270102.txt")

with rasterio.open(TMC) as ds:
    tmc = ds.read(1).astype(np.float32)
    transform, crs = ds.transform, ds.crs

with rasterio.open(MASK) as ds:
    tm = ds.read(1).astype(bool)

with rasterio.open(OHRC) as ds:
    ohrc = ds.read(1).astype(np.float32)
    om = ds.dataset_mask() > 0
    assert ds.transform == transform and ds.crs == crs

valid = tm & om & np.isfinite(tmc) & np.isfinite(ohrc)

def norm(a, m):
    lo, hi = np.percentile(a[m], [2, 98])
    return np.clip((a - lo) / max(hi-lo, 1e-9), 0, 1)

a, b = norm(tmc, tm), norm(ohrc, om)

# Exclude pixels close to invalid boundaries from gradient comparisons.
safe = binary_erosion(valid, iterations=2, border_value=0)

def gradient(a):
    return np.hypot(sobel(a, axis=0), sobel(a, axis=1))

ga, gb = gradient(a), gradient(b)

def correlation(x, y, m):
    x, y = x[m], y[m]
    if len(x) < 100 or np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])

h, w = valid.shape
rows, cols = 4, 8
results = []

for r in range(rows):
    for c in range(cols):
        y0, y1 = r*h//rows, (r+1)*h//rows
        x0, x1 = c*w//cols, (c+1)*w//cols
        m = valid[y0:y1, x0:x1]
        gm = safe[y0:y1, x0:x1]
        if m.sum() < 100:
            continue
        ic = correlation(a[y0:y1, x0:x1], b[y0:y1, x0:x1], m)
        gc = correlation(ga[y0:y1, x0:x1], gb[y0:y1, x0:x1], gm)
        results.append((r, c, int(m.sum()), ic, gc))

lines = [
    "DAY 2 — LOCAL TMC-2 / OHRC CORRESPONDENCE DIAGNOSTIC",
    f"Grid: {h} rows x {w} columns",
    f"Shared valid pixels: {int(valid.sum())}",
    f"Gradient-safe shared pixels: {int(safe.sum())}",
    "Partition: 4 rows x 8 columns",
    "",
    "block_row,block_col,valid_pixels,intensity_corr,gradient_corr"
]

for r, c, n, ic, gc in results:
    lines.append(f"{r},{c},{n},{ic:.6f},{gc:.6f}")

good = [x for x in results if np.isfinite(x[3])]
if good:
    best_i = max(good, key=lambda x: x[3])
    lines += [
        "",
        f"Best local intensity block: row={best_i[0]}, col={best_i[1]}, corr={best_i[3]:.6f}"
    ]

good_g = [x for x in results if np.isfinite(x[4])]
if good_g:
    best_g = max(good_g, key=lambda x: x[4])
    lines.append(
        f"Best local gradient block: row={best_g[0]}, col={best_g[1]}, corr={best_g[4]:.6f}"
    )

lines += [
    "",
    "CAUTION: block correlations are exploratory screening statistics.",
    "They do not establish geometric correspondence or authorize training pairs."
]

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n")
print(OUT.read_text())
print(f"REPORT: {OUT.resolve()}")
