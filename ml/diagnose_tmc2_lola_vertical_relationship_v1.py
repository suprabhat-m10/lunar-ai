import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

TMC2 = Path.home() / "Downloads/LunarAI-ISRO-raw/extracted/tmc2/data/derived/20191125/ch2_tmc_ndn_20191125T0749024692_d_dtm_d18.tif"
LOLA = Path.home() / "Downloads/LunarAI-NASA/tmc2_matching_lola_118m.tif"
OUT = Path.home() / "LunarAI-ML/reports/tmc2_lola_vertical_diagnostic_v1"

SAMPLE_LIMIT = 150_000
SEED = 20261229
BLOCK_ROWS = 8
BLOCK_COLS = 8


def robust_huber_fit(x, y, iterations=30):
    """IRLS Huber fit: y = slope*x + intercept."""
    xc = float(np.median(x))
    X = np.column_stack((x - xc, np.ones_like(x)))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]

    for _ in range(iterations):
        residual = y - X @ beta
        center = float(np.median(residual))
        mad = float(np.median(np.abs(residual - center)))
        sigma = max(1.4826 * mad, 1e-9)
        u = np.abs(residual - center) / (1.345 * sigma)
        weights = np.ones_like(u)
        mask = u > 1.0
        weights[mask] = 1.0 / u[mask]

        root_w = np.sqrt(weights)
        new_beta = np.linalg.lstsq(
            X * root_w[:, None], y * root_w, rcond=None
        )[0]

        if np.max(np.abs(new_beta - beta)) < 1e-10:
            beta = new_beta
            break
        beta = new_beta

    slope = float(beta[0])
    intercept = float(beta[1] - slope * xc)
    return slope, intercept


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    q = np.percentile(values, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    return {
        "count": int(values.size),
        "min": float(q[0]),
        "p01": float(q[1]),
        "p05": float(q[2]),
        "p25": float(q[3]),
        "median": float(q[4]),
        "p75": float(q[5]),
        "p95": float(q[6]),
        "p99": float(q[7]),
        "max": float(q[8]),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print("Opening TMC-2 and LOLA rasters...")
    with rasterio.open(TMC2) as src, rasterio.open(LOLA) as ref:
        print(f"TMC-2: {src.width} x {src.height}, {src.dtypes[0]}")
        print(f"LOLA:  {ref.width} x {ref.height}, {ref.dtypes[0]}")
        print(f"LOLA scale={ref.scales[0]}, offset={ref.offsets[0]}")

        # Reproject/aggregate TMC-2 raw DN onto the existing LOLA crop grid.
        # Average resampling is used only to compare at LOLA's coarse scale.
        tmc_on_lola = np.full(
            (ref.height, ref.width), np.nan, dtype=np.float32
        )

        reproject(
            source=rasterio.band(src, 1),
            destination=tmc_on_lola,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata if src.nodata is not None else -32768,
            dst_transform=ref.transform,
            dst_crs=ref.crs,
            dst_nodata=np.nan,
            resampling=Resampling.average,
            init_dest_nodata=True,
            num_threads=2,
            warp_mem_limit=512,
        )

        lola_dn = ref.read(1)
        lola_m = (
            lola_dn.astype(np.float64) * float(ref.scales[0])
            + float(ref.offsets[0])
        )

        lola_valid = (
            (lola_dn != ref.nodata)
            & np.isfinite(lola_m)
        )
        tmc_valid = np.isfinite(tmc_on_lola)
        common = lola_valid & tmc_valid

        x_all = tmc_on_lola[common].astype(np.float64)
        y_all = lola_m[common].astype(np.float64)

        if x_all.size < 1000:
            raise RuntimeError(
                f"Insufficient common valid pixels: {x_all.size}"
            )

        print(f"Common valid pixels: {x_all.size:,}")

        # Deterministic spatially distributed random sample for fitting.
        rng = np.random.default_rng(SEED)
        n_sample = min(SAMPLE_LIMIT, x_all.size)
        sample_idx = rng.choice(x_all.size, size=n_sample, replace=False)
        xs = x_all[sample_idx]
        ys = y_all[sample_idx]

        ols_slope, ols_intercept = np.polyfit(xs, ys, 1)
        huber_slope, huber_intercept = robust_huber_fit(xs, ys)
        pearson = float(np.corrcoef(xs, ys)[0, 1])

        # Evaluate the fitted numerical mapping on every common pixel.
        predicted_lola = huber_slope * x_all + huber_intercept
        residual = predicted_lola - y_all

        # Spatially partition the crop and fit local OLS relationships.
        block_records = []
        rows = np.linspace(0, ref.height, BLOCK_ROWS + 1, dtype=int)
        cols = np.linspace(0, ref.width, BLOCK_COLS + 1, dtype=int)

        for br in range(BLOCK_ROWS):
            for bc in range(BLOCK_COLS):
                r0, r1 = rows[br], rows[br + 1]
                c0, c1 = cols[bc], cols[bc + 1]

                local_mask = common[r0:r1, c0:c1]
                count = int(local_mask.sum())
                if count < 200:
                    continue

                lx = tmc_on_lola[r0:r1, c0:c1][local_mask].astype(
                    np.float64
                )
                ly = lola_m[r0:r1, c0:c1][local_mask]

                local_slope, local_intercept = np.polyfit(lx, ly, 1)
                local_corr = float(np.corrcoef(lx, ly)[0, 1])

                block_records.append({
                    "block_row": br,
                    "block_col": bc,
                    "row_start": int(r0),
                    "row_end": int(r1),
                    "col_start": int(c0),
                    "col_end": int(c1),
                    "valid_pixels": count,
                    "ols_slope_m_per_dn": float(local_slope),
                    "ols_intercept_m": float(local_intercept),
                    "pearson_r": local_corr,
                })

        import csv
        block_csv = OUT / "spatial_block_relationships.csv"
        if block_records:
            with block_csv.open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(block_records[0].keys())
                )
                writer.writeheader()
                writer.writerows(block_records)

        # Save the actual coarse comparison arrays for reproducibility.
        np.savez_compressed(
            OUT / "coarse_overlap_arrays.npz",
            tmc2_raw_dn_on_lola_grid=tmc_on_lola,
            lola_elevation_m=lola_m.astype(np.float32),
            common_valid_mask=common.astype(np.uint8),
        )

        report = {
            "title": "TMC-2 versus LOLA coarse-scale vertical relationship diagnostic",
            "tmc2_source": str(TMC2),
            "lola_source": str(LOLA),
            "tmc2_values": "raw DN; no scale or offset applied",
            "lola_conversion": {
                "formula": "stored_DN * band_scale + band_offset",
                "scale": float(ref.scales[0]),
                "offset": float(ref.offsets[0]),
                "vertical_reference": "LOLA heights relative to 1,737,400 m lunar reference sphere",
            },
            "comparison_method": {
                "target_grid": "existing LOLA crop grid",
                "tmc2_resampling": "GDAL/Rasterio average",
                "fit_sample_size": int(n_sample),
                "random_seed": SEED,
                "robust_fit": "Huber iteratively reweighted least squares",
                "spatial_partition": f"{BLOCK_ROWS} rows x {BLOCK_COLS} columns",
            },
            "overlap": {
                "lola_grid_pixels": int(ref.width * ref.height),
                "common_valid_pixels": int(common.sum()),
                "common_fraction_of_lola_grid": float(
                    common.sum() / (ref.width * ref.height)
                ),
            },
            "tmc2_raw_dn_on_lola_grid": stats(x_all),
            "lola_elevation_m": stats(y_all),
            "sample_relationship": {
                "pearson_r": pearson,
                "ols_slope_m_per_dn": float(ols_slope),
                "ols_intercept_m": float(ols_intercept),
                "huber_slope_m_per_dn": huber_slope,
                "huber_intercept_m": huber_intercept,
            },
            "full_overlap_residual_after_huber_fit": {
                "definition": "(Huber slope * TMC2 raw DN + intercept) - LOLA metres",
                **stats(residual),
                "rmse": float(np.sqrt(np.mean(residual ** 2))),
                "mae": float(np.mean(np.abs(residual))),
            },
            "spatial_blocks_written": len(block_records),
            "spatial_blocks_csv": str(block_csv),
            "limitations": [
                "This is a coarse-scale numerical relationship diagnostic, not TMC-2 calibration.",
                "TMC-2 vertical units, scale, offset and vertical datum remain undocumented/unverified.",
                "The fitted slope and intercept must not be applied as a production calibration.",
                "A high correlation does not establish vertical datum compatibility or independent control.",
                "LOLA 118m grid contains interpolated gaps and is not pointwise truth everywhere.",
                "No absolute TMC-2 elevation accuracy is established by this comparison.",
            ],
        }

        report_path = OUT / "summary.json"
        report_path.write_text(json.dumps(report, indent=2))

    print("\n========== DIAGNOSTIC SUMMARY ==========")
    print(f"Common valid pixels: {common.sum():,}")
    print(f"Pearson r:           {pearson:.8f}")
    print(f"OLS slope:           {ols_slope:.8f} m/DN")
    print(f"OLS intercept:       {ols_intercept:.4f} m")
    print(f"Huber slope:         {huber_slope:.8f} m/DN")
    print(f"Huber intercept:     {huber_intercept:.4f} m")
    print(f"Residual MAE:        {np.mean(np.abs(residual)):.4f} m")
    print(f"Residual RMSE:       {np.sqrt(np.mean(residual ** 2)):.4f} m")
    print(f"\nReport: {report_path}")
    print(f"Spatial blocks: {block_csv}")
    print("\nIMPORTANT: fitted relationship is diagnostic only, not calibration.")


if __name__ == "__main__":
    main()
