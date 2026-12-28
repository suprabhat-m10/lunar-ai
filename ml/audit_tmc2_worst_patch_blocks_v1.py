from pathlib import Path
import csv
import importlib.util
import json

import numpy as np
import torch
import torch.nn.functional as F


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixed = load_module(
    "fixednorm_block_audit",
    Path(__file__).with_name(
        "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py"
    ),
)
swinir = load_module(
    "swinir_block_audit",
    Path(__file__).with_name(
        "train_tmc2_swinir_fixednorm_v1.py"
    ),
)

DATA = fixed.DATA
OUTPUT = (
    Path.home()
    / "LunarAI-ML/reports/tmc2_aligned042_block_audit_v1"
)
PATCH_NAME = "aligned_042.npz"
GRID_ROWS = 8
GRID_COLS = 8
MIN_ELIGIBLE_PIXELS = 100

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


def metrics(pred, target):
    error = np.asarray(pred, dtype=np.float64) - np.asarray(
        target, dtype=np.float64
    )
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT}"
        )

    manifest = json.loads((DATA / "manifest.json").read_text())

    train_entries = [
        e for e in manifest["patches"]
        if e["source_row"] not in fixed.HOLDOUT_ROWS
        and e["source_row"] not in fixed.BUFFER_ROWS
    ]
    holdout_entries = [
        e for e in manifest["patches"]
        if e["file"] == PATCH_NAME
    ]

    if len(train_entries) != 36 or len(holdout_entries) != 1:
        raise RuntimeError("Training split or target patch mismatch.")

    normalization = fixed.compute_training_normalization(train_entries)

    def load_model(name, cls, checkpoint_path):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False,
        )
        state = checkpoint["model_state_dict"]
        scale = float(state["baseline_scale"].item())
        offset = float(state["baseline_offset"].item())
        model = cls(scale, offset).to(DEVICE)
        model.load_state_dict(state)
        model.eval()
        return model, scale, offset

    cnn, scale, offset = load_model(
        "cnn_only",
        fixed.ControlledCNNOnly,
        fixed.OUTPUT / "cnn_only/epoch_30_model.pt",
    )
    hybrid, hybrid_scale, hybrid_offset = load_model(
        "hybrid_cnn_swin",
        fixed.ControlledHybrid,
        fixed.OUTPUT / "hybrid_cnn_swin/epoch_30_model.pt",
    )
    transformer, swinir_scale, swinir_offset = load_model(
        "swinir",
        swinir.SwinIRTerrainShape,
        swinir.OUTPUT / "swinir/epoch_30_model.pt",
    )

    for other_scale, other_offset in (
        (hybrid_scale, hybrid_offset),
        (swinir_scale, swinir_offset),
    ):
        if not np.isclose(scale, other_scale, atol=1e-12, rtol=0):
            raise RuntimeError("Checkpoint baseline scales differ.")
        if not np.isclose(offset, other_offset, atol=1e-12, rtol=0):
            raise RuntimeError("Checkpoint baseline offsets differ.")

    dataset = fixed.FixedPairDataset(
        holdout_entries,
        normalization,
    )
    x, y, mask = dataset[0]

    x = x.unsqueeze(0).to(DEVICE)
    y = y.squeeze(0).cpu().numpy()
    mask = mask.squeeze(0).cpu().numpy().astype(bool)

    if x.shape[0] != 1 or not mask.any():
        raise RuntimeError("Invalid target patch input or mask.")

    with torch.no_grad():
        baseline = (
            scale * F.interpolate(
                x,
                size=y.shape,
                mode="bicubic",
                align_corners=False,
            )
            + offset
        )[0, 0].cpu().numpy()

        predictions = {
            "cnn_only": cnn(x, y.shape).squeeze().cpu().numpy(),
            "hybrid_cnn_swin": hybrid(x, y.shape).squeeze().cpu().numpy(),
            "swinir": transformer(x, y.shape).squeeze().cpu().numpy(),
        }

    if any(p.shape != y.shape for p in predictions.values()):
        raise RuntimeError("Prediction and target dimensions differ.")

    if not all(np.isfinite(p).all() for p in predictions.values()):
        raise RuntimeError("Non-finite model prediction.")

    height, width = y.shape
    rows = []

    for block_row in range(GRID_ROWS):
        r0 = block_row * height // GRID_ROWS
        r1 = (block_row + 1) * height // GRID_ROWS

        for block_col in range(GRID_COLS):
            c0 = block_col * width // GRID_COLS
            c1 = (block_col + 1) * width // GRID_COLS

            block_mask = mask[r0:r1, c0:c1]
            count = int(block_mask.sum())

            if count < MIN_ELIGIBLE_PIXELS:
                continue

            target_values = y[r0:r1, c0:c1][block_mask]
            baseline_values = baseline[r0:r1, c0:c1][block_mask]
            baseline_metrics = metrics(
                baseline_values, target_values
            )

            for name, prediction in predictions.items():
                pred_values = prediction[r0:r1, c0:c1][block_mask]
                residual_values = pred_values - baseline_values
                error_metrics = metrics(pred_values, target_values)

                rows.append({
                    "block_row": block_row,
                    "block_col": block_col,
                    "row_start": r0,
                    "row_end": r1,
                    "col_start": c0,
                    "col_end": c1,
                    "eligible_pixels": count,
                    "model": name,
                    "baseline_mae": baseline_metrics["mae"],
                    "baseline_rmse": baseline_metrics["rmse"],
                    "prediction_mae": error_metrics["mae"],
                    "prediction_rmse": error_metrics["rmse"],
                    "mae_improvement_vs_baseline": (
                        baseline_metrics["mae"] - error_metrics["mae"]
                    ),
                    "residual_rms": float(
                        np.sqrt(np.mean(residual_values ** 2))
                    ),
                    "residual_mean": float(np.mean(residual_values)),
                    "residual_abs_p95": float(
                        np.percentile(np.abs(residual_values), 95)
                    ),
                })

    if not rows:
        raise RuntimeError("No blocks passed the eligible-pixel threshold.")

    summary = {}
    for name in predictions:
        selected = [r for r in rows if r["model"] == name]
        worst = max(selected, key=lambda r: r["prediction_mae"])
        best = min(selected, key=lambda r: r["prediction_mae"])
        improved = sum(
            r["mae_improvement_vs_baseline"] > 0
            for r in selected
        )

        summary[name] = {
            "valid_blocks": len(selected),
            "blocks_better_than_bicubic_by_MAE": improved,
            "worst_block": {
                "row": worst["block_row"],
                "col": worst["block_col"],
                "MAE": worst["prediction_mae"],
                "RMSE": worst["prediction_rmse"],
                "eligible_pixels": worst["eligible_pixels"],
            },
            "best_block": {
                "row": best["block_row"],
                "col": best["block_col"],
                "MAE": best["prediction_mae"],
                "RMSE": best["prediction_rmse"],
                "eligible_pixels": best["eligible_pixels"],
            },
        }

    OUTPUT.mkdir(parents=True)

    csv_path = OUTPUT / "aligned042_block_metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "patch": PATCH_NAME,
        "device": str(DEVICE),
        "grid": f"{GRID_ROWS}x{GRID_COLS}",
        "patch_shape": list(y.shape),
        "eligible_pixels_total": int(mask.sum()),
        "minimum_eligible_pixels_per_block": MIN_ELIGIBLE_PIXELS,
        "block_count": len(rows) // len(predictions),
        "baseline_mapping": {
            "scale": scale,
            "offset": offset,
            "meaning": "Training-only empirical mapping, not physical calibration",
        },
        "metric_units": "Normalized terrain-shape units",
        "models": summary,
        "limitations": [
            "One patch from one LROC reference site.",
            "Block metrics are spatially correlated, not independent samples.",
            "Reference DTM is nominally 3m, not 1m ground truth.",
            "TMC-2 calibration remains UNVERIFIED_RAW_DN.",
        ],
    }

    json_path = OUTPUT / "aligned042_block_summary.json"
    json_path.write_text(json.dumps(report, indent=2))

    print("========== ALIGNED_042 BLOCK AUDIT ==========")
    print("Device:", DEVICE)
    print("Grid:", f"{GRID_ROWS}x{GRID_COLS}")
    print("Patch shape:", y.shape)
    print("Eligible pixels:", int(mask.sum()))
    print("Valid blocks:", report["block_count"])

    for name, result in summary.items():
        worst = result["worst_block"]
        print(
            f"\n{name}\n"
            f"  blocks better than bicubic: "
            f"{result['blocks_better_than_bicubic_by_MAE']}/"
            f"{result['valid_blocks']}\n"
            f"  worst block: ({worst['row']}, {worst['col']})\n"
            f"  worst-block MAE: {worst['MAE']:.8f}\n"
            f"  worst-block RMSE: {worst['RMSE']:.8f}"
        )

    print("\nREPORT:", OUTPUT)
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("BLOCK AUDIT COMPLETE")


if __name__ == "__main__":
    main()
