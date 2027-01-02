from pathlib import Path
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import sobel

tmc_path = Path("data/aligned/tmc2_degree4_diagnostic_10m_20270102.tif")
mask_path = Path("data/aligned/tmc2_degree4_diagnostic_10m_validmask_20270102.tif")
ohrc_path = Path("data/aligned/ohrc_diagnostic_10m_expanded_20270101.tif")

png = Path("reports/day2_tmc2_ohrc_correspondence_quicklook_20270102.png")
report = Path("reports/day2_tmc2_ohrc_correspondence_check_20270102.txt")

with rasterio.open(tmc_path) as ds:
    tmc = ds.read(1).astype(np.float32)
    tmc_transform, tmc_crs = ds.transform, ds.crs

with rasterio.open(mask_path) as ds:
    tmc_valid = ds.read(1).astype(bool)

with rasterio.open(ohrc_path) as ds:
    ohrc = ds.read(1).astype(np.float32)
    ohrc_valid = ds.dataset_mask() > 0
    ohrc_transform, ohrc_crs = ds.transform, ds.crs

if tmc.shape != ohrc.shape:
    raise RuntimeError(f"Grid shape mismatch: TMC {tmc.shape}, OHRC {ohrc.shape}")
if tmc_transform != ohrc_transform or tmc_crs != ohrc_crs:
    raise RuntimeError("The rasters do not share an identical grid definition.")

valid = tmc_valid & ohrc_valid & np.isfinite(tmc) & np.isfinite(ohrc)
n = int(valid.sum())

def normalize(a, mask):
    vals = a[mask]
    lo, hi = np.percentile(vals, [2, 98])
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1), float(lo), float(hi)

tn, tlo, thi = normalize(tmc, tmc_valid & np.isfinite(tmc))
on, olo, ohi = normalize(ohrc, ohrc_valid & np.isfinite(ohrc))

def corr(a, b, m):
    av, bv = a[m], b[m]
    if len(av) < 3 or np.std(av) == 0 or np.std(bv) == 0:
        return float("nan")
    return float(np.corrcoef(av, bv)[0, 1])

intensity_corr = corr(tn, on, valid)

tgx = sobel(tn, axis=1, mode="nearest")
tgy = sobel(tn, axis=0, mode="nearest")
ogx = sobel(on, axis=1, mode="nearest")
ogy = sobel(on, axis=0, mode="nearest")

tg = np.hypot(tgx, tgy)
og = np.hypot(ogx, ogy)
gradient_corr = corr(tg, og, valid)

# Exclude invalid pixels from display without altering the source rasters.
tmc_show = np.where(tmc_valid, tn, np.nan)
ohrc_show = np.where(ohrc_valid, on, np.nan)
overlap_show = np.where(valid, 0.5 * (tn + on), np.nan)

fig, axes = plt.subplots(1, 3, figsize=(16, 10))
for ax, arr, title in zip(
    axes,
    [tmc_show, ohrc_show, overlap_show],
    ["TMC-2 degree-4 warp", "OHRC reference", "Shared-footprint view"]
):
    ax.imshow(arr, cmap="gray", origin="upper", vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_xlabel("10 m grid column")
    ax.set_ylabel("10 m grid row")

fig.suptitle(
    "TMC-2 / OHRC diagnostic comparison — not validated training pairs",
    fontsize=13
)
fig.tight_layout()
fig.savefig(png, dpi=160, bbox_inches="tight")
plt.close(fig)

lines = [
    "DAY 2 — TMC-2 / OHRC IMAGE CORRESPONDENCE CHECK",
    f"Grid shape: {tmc.shape}",
    f"Identical transform: {tmc_transform == ohrc_transform}",
    f"Identical CRS: {tmc_crs == ohrc_crs}",
    f"TMC valid pixels: {int(tmc_valid.sum())}",
    f"OHRC valid pixels: {int(ohrc_valid.sum())}",
    f"Shared valid pixels: {n}",
    f"Shared fraction of grid: {n / valid.size:.8f}",
    f"TMC display percentile range: {tlo:.4f} to {thi:.4f}",
    f"OHRC display percentile range: {olo:.4f} to {ohi:.4f}",
    f"Normalized intensity correlation: {intensity_corr:.6f}",
    f"Gradient-magnitude correlation: {gradient_corr:.6f}",
    f"Quicklook: {png}",
    "CAUTION: correlation is a screening statistic, not proof of pixel correspondence.",
    "CAUTION: different viewing geometry and sensor response can alter image appearance.",
]
report.write_text("\n".join(lines) + "\n")
print(report.read_text())
print(f"QUICKLOOK: {png.resolve()}")
