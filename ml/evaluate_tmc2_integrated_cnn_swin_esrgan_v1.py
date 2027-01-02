from pathlib import Path
import importlib.util
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
train = load_module(
    "integrated_train",
    HERE / "train_tmc2_integrated_cnn_swin_esrgan_v1.py",
)
fixed = load_module(
    "fixednorm",
    HERE / "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py",
)
base = train.base

DATA = base.DATA
MODEL_DIR = (
    Path.home()
    / "LunarAI-ML/models/tmc2_integrated_cnn_swin_esrgan_v1"
)
CHECKPOINT = MODEL_DIR / "epoch_30_model.pt"
REPORT = (
    Path.home()
    / "LunarAI-ML/reports/tmc2_integrated_cnn_swin_esrgan_v1"
)

HOLDOUT_ROWS = {135168, 135680, 136192}
BUFFER_ROWS = {134656, 136704}


def metrics(pred, target, mask):
    valid = mask.astype(bool) & np.isfinite(pred) & np.isfinite(target)
    p = pred[valid].astype(np.float64)
    y = target[valid].astype(np.float64)
    error = p - y
    return {
        "valid_pixels": int(valid.sum()),
        "mae_normalized": float(np.mean(np.abs(error))),
        "rmse_normalized": float(np.sqrt(np.mean(error ** 2))),
        "bias_normalized": float(np.mean(error)),
    }


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    manifest = json.loads((DATA / "manifest.json").read_text())
    train_entries, holdout_entries, buffer_entries = [], [], []

    for entry in manifest["patches"]:
        row = entry["source_row"]
        if row in HOLDOUT_ROWS:
            holdout_entries.append(entry)
        elif row in BUFFER_ROWS:
            buffer_entries.append(entry)
        else:
            train_entries.append(entry)

    expected = {
        "aligned_001.npz", "aligned_002.npz", "aligned_011.npz",
        "aligned_017.npz", "aligned_024.npz", "aligned_026.npz",
        "aligned_032.npz", "aligned_042.npz", "aligned_044.npz",
    }
    if len(train_entries) != 36 or len(holdout_entries) != 9:
        raise RuntimeError("Fixed spatial split count mismatch.")
    if {e["file"] for e in holdout_entries} != expected:
        raise RuntimeError("Spatial holdout filenames mismatch.")
    if len(buffer_entries) != 6:
        raise RuntimeError("Buffer count mismatch.")

    checkpoint = torch.load(
        CHECKPOINT, map_location="cpu", weights_only=False
    )
    normalization = checkpoint["normalization"]
    scale = checkpoint["baseline_mapping"]["scale"]
    offset = checkpoint["baseline_mapping"]["offset"]

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = train.IntegratedTerrainSR(scale, offset).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    holdout_ds = fixed.FixedPairDataset(holdout_entries, normalization)
    target_std = float(normalization["target"]["std"])

    all_model_pred, all_bicubic, all_target, all_mask = [], [], [], []
    all_sigma = []
    per_patch = []

    with torch.no_grad():
        for index, entry in enumerate(holdout_entries):
            x, y, mask = holdout_ds[index]
            x = x.unsqueeze(0).to(device)
            y = y.unsqueeze(0).to(device)
            mask = mask.unsqueeze(0).to(device)

            pred_1m, logvar_1m = model(x)

            pred_ref = F.interpolate(
                pred_1m, size=y.shape[-2:],
                mode="bilinear", align_corners=False
            )
            logvar_ref = F.interpolate(
                logvar_1m, size=y.shape[-2:],
                mode="bilinear", align_corners=False
            )

            bicubic = F.interpolate(
                x, size=y.shape[-2:],
                mode="bicubic", align_corners=False
            ) * scale + offset

            p = pred_ref[0, 0].cpu().numpy()
            b = bicubic[0, 0].cpu().numpy()
            t = y[0, 0].cpu().numpy()
            m = mask[0, 0].cpu().numpy() > 0.5
            sigma = torch.exp(0.5 * logvar_ref[0, 0]).cpu().numpy()

            pm = metrics(p, t, m)
            bm = metrics(b, t, m)

            per_patch.append({
                "file": entry["file"],
                "source_row": entry["source_row"],
                "source_col": entry["source_col"],
                "model": pm,
                "mapped_bicubic": bm,
            })

            valid = m & np.isfinite(p) & np.isfinite(b) & np.isfinite(t)
            all_model_pred.append(p[valid])
            all_bicubic.append(b[valid])
            all_target.append(t[valid])
            all_sigma.append(sigma[valid])

    model_pred = np.concatenate(all_model_pred)
    bicubic_pred = np.concatenate(all_bicubic)
    target = np.concatenate(all_target)
    sigma = np.concatenate(all_sigma)

    mask = np.ones(target.shape, dtype=bool)
    model_metrics = metrics(model_pred, target, mask)
    bicubic_metrics = metrics(bicubic_pred, target, mask)

    uncertainty = {
        "mean_predicted_sigma_normalized": float(np.mean(sigma)),
        "median_predicted_sigma_normalized": float(np.median(sigma)),
        "p05_predicted_sigma_normalized": float(np.quantile(sigma, 0.05)),
        "p95_predicted_sigma_normalized": float(np.quantile(sigma, 0.95)),
        "mean_absolute_error_normalized": float(
            np.mean(np.abs(model_pred - target))
        ),
        "correlation_sigma_absolute_error": float(
            np.corrcoef(sigma, np.abs(model_pred - target))[0, 1]
        ),
    }

    result = {
        "experiment": "INTEGRATED_CNN_SWIN_ESRGAN_INSPIRED",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": checkpoint["epoch"],
        "device": str(device),
        "calibration": "UNVERIFIED_RAW_DN",
        "reference_scale": "BOOSTIMPCT1 numerical target scale; not certified physical calibration",
        "holdout_count": len(holdout_entries),
        "training_count": len(train_entries),
        "buffer_count": len(buffer_entries),
        "holdout_used_for_training_or_selection": False,
        "metrics": {
            "integrated_model": model_metrics,
            "mapped_bicubic": bicubic_metrics,
            "model_rmse_change_percent_vs_bicubic": float(
                100 * (
                    model_metrics["rmse_normalized"]
                    / bicubic_metrics["rmse_normalized"] - 1
                )
            ),
        },
        "uncertainty_diagnostics": uncertainty,
        "per_patch": per_patch,
        "note": (
            "Evaluation at BOOSTIMPCT1 reference grid. "
            "Does not validate true 1m spatial resolution."
        ),
    }

    REPORT.mkdir(parents=True, exist_ok=False)
    (REPORT / "holdout_evaluation.json").write_text(
        json.dumps(result, indent=2)
    )

    print("\n========== SPATIAL HOLDOUT RESULTS ==========")
    print("Holdout patches:", len(holdout_entries))
    print("Eligible pixels:", model_metrics["valid_pixels"])
    print("Integrated model:", model_metrics)
    print("Mapped bicubic:", bicubic_metrics)
    print(
        "RMSE change vs bicubic (%):",
        result["metrics"]["model_rmse_change_percent_vs_bicubic"],
    )
    print("Uncertainty diagnostics:", uncertainty)
    print("Report:", REPORT / "holdout_evaluation.json")


if __name__ == "__main__":
    main()
