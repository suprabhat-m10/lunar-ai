from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

tmc_path = Path("data/aligned/tmc2_degree4_diagnostic_10m_20270102.tif")
tmc_mask_path = Path("data/aligned/tmc2_degree4_diagnostic_10m_validmask_20270102.tif")
ohrc_path = Path("data/aligned/ohrc_diagnostic_10m_expanded_20270101.tif")
ohrc_mask_path = Path("data/aligned/ohrc_reference_1m_footprint_mask_20270102.tif")
report = Path("reports/day2_tmc2_ohrc_masked_correspondence_20270102.txt")

def corr(a, b, mask):
    x = np.asarray(a[mask], dtype=np.float64)
    y = np.asarray(b[mask], dtype=np.float64)
    if x.size < 100 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), int(x.size)
    return float(np.corrcoef(x, y)[0, 1]), int(x.size)

with rasterio.open(tmc_path) as t, \
     rasterio.open(tmc_mask_path) as tm, \
     rasterio.open(ohrc_path) as o, \
     rasterio.open(ohrc_mask_path) as om:

    if (t.width, t.height) != (o.width, o.height):
        raise RuntimeError("TMC and OHRC diagnostic grids have different dimensions.")
    if t.transform != o.transform or t.crs != o.crs:
        raise RuntimeError("TMC and OHRC diagnostic grids are not identical.")
    if t.transform != tm.transform or t.crs != tm.crs:
        raise RuntimeError("TMC valid-mask grid does not match TMC image.")

    T = t.read(1).astype(np.float32)
    O = o.read(1).astype(np.float32)
    Tvalid = tm.read(1) > 0

    # Aggregate the 1 m sampled-boundary mask to the 10 m diagnostic grid.
    Ocoverage = np.zeros((t.height, t.width), dtype=np.float32)
    reproject(
        source=rasterio.band(om, 1),
        destination=Ocoverage,
        src_transform=om.transform,
        src_crs=om.crs,
        dst_transform=t.transform,
        dst_crs=t.crs,
        resampling=Resampling.average,
    )

    Ovalid = Ocoverage >= 0.99
    common = Tvalid & Ovalid

    # Exclude a 2-cell boundary margin (20 m) from the common region.
    # Pure NumPy implementation avoids adding dependencies.
    eroded = common.copy()
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            shifted = np.zeros_like(common)
            y0, y1 = max(0, dy), min(common.shape[0], common.shape[0] + dy)
            x0, x1 = max(0, dx), min(common.shape[1], common.shape[1] + dx)
            sy0, sy1 = max(0, -dy), min(common.shape[0], common.shape[0] - dy)
            sx0, sx1 = max(0, -dx), min(common.shape[1], common.shape[1] - dx)
            shifted[y0:y1, x0:x1] = common[sy0:sy1, sx0:sx1]
            eroded &= shifted

    # Gradient magnitude is computed on the complete co-gridded images.
    tg_y, tg_x = np.gradient(T)
    og_y, og_x = np.gradient(O)
    Tgrad = np.hypot(tg_x, tg_y)
    Ograd = np.hypot(og_x, og_y)

    intensity_global, n_global = corr(T, O, eroded)
    gradient_global, _ = corr(Tgrad, Ograd, eroded)

    # Spatially blocked results: 4 rows x 8 columns.
    block_results = []
    h, w = common.shape
    for br in range(4):
        for bc in range(8):
            y0, y1 = br * h // 4, (br + 1) * h // 4
            x0, x1 = bc * w // 8, (bc + 1) * w // 8
            m = eroded[y0:y1, x0:x1]
            if int(m.sum()) < 100:
                continue
            ci, count = corr(T[y0:y1, x0:x1], O[y0:y1, x0:x1], m)
            cg, _ = corr(Tgrad[y0:y1, x0:x1], Ograd[y0:y1, x0:x1], m)
            block_results.append((br, bc, count, ci, cg))

lines = [
    "DAY 2 — TMC-2 / OHRC MASKED CORRESPONDENCE REASSESSMENT",
    f"TMC image: {tmc_path}",
    f"OHRC image: {ohrc_path}",
    f"OHRC footprint mask: {ohrc_mask_path}",
    "Grid spacing: 10 m diagnostic",
    "OHRC coverage threshold: 0.99",
    "Boundary exclusion: 2 pixels (20 m), 5x5 erosion",
    f"TMC valid pixels: {int(Tvalid.sum())}",
    f"OHRC fully covered cells: {int(Ovalid.sum())}",
    f"Common pixels before erosion: {int(common.sum())}",
    f"Common pixels after erosion: {int(eroded.sum())}",
    f"Intensity correlation, eroded common area: {intensity_global:.8f}",
    f"Gradient magnitude correlation, eroded common area: {gradient_global:.8f}",
    f"Global valid sample count: {n_global}",
    "",
    "SPATIAL BLOCK RESULTS (4 rows x 8 columns)",
    "block_row,block_col,pixels,intensity_corr,gradient_corr",
]
for br, bc, count, ci, cg in block_results:
    lines.append(f"{br},{bc},{count},{ci:.8f},{cg:.8f}")

finite_i = [r[3] for r in block_results if np.isfinite(r[3])]
finite_g = [r[4] for r in block_results if np.isfinite(r[4])]
if finite_i:
    best_i = max(block_results, key=lambda r: r[3] if np.isfinite(r[3]) else -np.inf)
    lines.append(f"Best block intensity correlation: row={best_i[0]}, col={best_i[1]}, r={best_i[3]:.8f}")
if finite_g:
    best_g = max(block_results, key=lambda r: r[4] if np.isfinite(r[4]) else -np.inf)
    lines.append(f"Best block gradient correlation: row={best_g[0]}, col={best_g[1]}, r={best_g[4]:.8f}")

lines += [
    "",
    "CAUTION: correlation is a screening diagnostic, not geometric validation.",
    "CAUTION: the TMC-2 degree-4 mapping is empirical, not a validated camera model.",
    "CAUTION: no training pairs are authorized by this test.",
]

report.parent.mkdir(parents=True, exist_ok=True)
report.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"REPORT: {report.resolve()}")
