from pathlib import Path
import csv
import importlib.util
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path.home() / "LUNAR AI"
ML = ROOT / "ml"
ML_ROOT = Path.home() / "LunarAI-ML"

PAIR_DIR = ML_ROOT / "data/tmc2_boostimpct1_geospatial_pairs_v1"
MODEL_DIR = ML_ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v4_training"
CHECKPOINT = MODEL_DIR / "epoch_45_model.pt"
NORMALIZATION = MODEL_DIR / "normalization.json"

REPORT_DIR = ML_ROOT / "reports/tmc2_integrated_cnn_swin_esrgan_v4_retrospective_holdout"

HOLDOUT_ROWS = {135168, 135680, 136192}
EXPECTED_HOLDOUT = {
    "aligned_001.npz", "aligned_002.npz", "aligned_011.npz",
    "aligned_017.npz", "aligned_024.npz", "aligned_026.npz",
    "aligned_032.npz", "aligned_042.npz", "aligned_044.npz",
}
EXPECTED_BUFFER = {
    "aligned_008.npz", "aligned_030.npz", "aligned_036.npz",
    "aligned_040.npz", "aligned_045.npz", "aligned_051.npz",
}

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

v2 = load_module(
    "lunar_v2_retrospective_eval",
    ML / "train_tmc2_integrated_cnn_swin_esrgan_v2.py",
)
v3 = load_module(
    "lunar_v3_retrospective_eval",
    ML / "train_tmc2_integrated_cnn_swin_esrgan_v3.py",
)

def metric_summary(error, target):
    error = np.asarray(error, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return {
        "pixels": int(error.size),
        "mae_normalized": float(np.mean(np.abs(error))),
        "rmse_normalized": float(np.sqrt(np.mean(error ** 2))),
        "bias_normalized": float(np.mean(error)),
        "target_min_normalized": float(np.min(target)),
        "target_max_normalized": float(np.max(target)),
    }

def main():
    for p in (PAIR_DIR / "manifest.json", CHECKPOINT, NORMALIZATION):
        if not p.exists():
            raise FileNotFoundError(p)

    manifest = json.loads((PAIR_DIR / "manifest.json").read_text())
    if manifest.get("pair_count") != 51 or len(manifest.get("patches", [])) != 51:
        raise RuntimeError("Expected exactly 51 manifest pairs.")

    holdout, buffer = [], []
    for entry in manifest["patches"]:
        row = entry["source_row"]
        if row in HOLDOUT_ROWS:
            holdout.append(entry)
        elif row in {134656, 136704}:
            buffer.append(entry)

    names = {e["file"] for e in holdout}
    buffer_names = {e["file"] for e in buffer}
    if len(holdout) != 9 or names != EXPECTED_HOLDOUT:
        raise RuntimeError(f"Holdout split mismatch: {sorted(names)}")
    if len(buffer) != 6 or buffer_names != EXPECTED_BUFFER:
        raise RuntimeError(f"Buffer split mismatch: {sorted(buffer_names)}")

    normalization = json.loads(NORMALIZATION.read_text())
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)

    if state.get("epoch") != 45:
        raise RuntimeError("Expected the final epoch-45 checkpoint.")
    if state.get("calibration") != "UNVERIFIED_RAW_DN":
        raise RuntimeError("Unexpected calibration metadata.")
    if state.get("instrument_psf_modelled") is not False:
        raise RuntimeError("Unexpected instrument PSF metadata.")

    mapping = state["baseline_mapping"]
    scale = float(mapping["scale"])
    offset = float(mapping["offset"])

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = v2.IntegratedTerrainSRv2(scale, offset).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()

    dataset = v2.fixed.FixedPairDataset(holdout, normalization)

    rows = []
    pooled = {
        "model": [],
        "bicubic": [],
    }
    target_values = []

    print("Device:", device)
    print("Holdout patches:", len(dataset))
    print("Checkpoint:", CHECKPOINT)
    print("Baseline mapping:", scale, offset)
    print("Applying identical projected area-overlap aggregation to BOTH predictions.")
    print("Retrospective holdout only; no tuning or checkpoint selection.")

    with torch.inference_mode():
        for index, entry in enumerate(holdout):
            x, y, mask = dataset[index]
            x = x.unsqueeze(0).to(device)
            y = y.unsqueeze(0).to(device)
            mask = mask.unsqueeze(0).to(device).bool()

            prediction_5x = model(x)

            baseline_5x = F.interpolate(
                x,
                size=(x.shape[-2] * 5, x.shape[-1] * 5),
                mode="bicubic",
                align_corners=False,
            ) * scale + offset

            target_shape = y.shape[-2:]
            model_ref = v3.area_aggregate_to_reference(
                prediction_5x, target_shape
            )
            bicubic_ref = v3.area_aggregate_to_reference(
                baseline_5x, target_shape
            )

            valid = mask & torch.isfinite(y)
            if valid.sum().item() == 0:
                raise RuntimeError(f"No valid evaluation pixels: {entry['file']}")

            target_np = y[valid].detach().cpu().numpy().astype(np.float64)
            model_error = (
                model_ref[valid] - y[valid]
            ).detach().cpu().numpy().astype(np.float64)
            bicubic_error = (
                bicubic_ref[valid] - y[valid]
            ).detach().cpu().numpy().astype(np.float64)

            pooled["model"].append(model_error)
            pooled["bicubic"].append(bicubic_error)
            target_values.append(target_np)

            m = metric_summary(model_error, target_np)
            b = metric_summary(bicubic_error, target_np)

            rows.append({
                "file": entry["file"],
                "valid_pixels": m["pixels"],
                "model_mae_normalized": m["mae_normalized"],
                "model_rmse_normalized": m["rmse_normalized"],
                "model_bias_normalized": m["bias_normalized"],
                "bicubic_mae_normalized": b["mae_normalized"],
                "bicubic_rmse_normalized": b["rmse_normalized"],
                "bicubic_bias_normalized": b["bias_normalized"],
                "model_minus_bicubic_rmse": (
                    m["rmse_normalized"] - b["rmse_normalized"]
                ),
            })

            print(
                f"{index + 1}/9 {entry['file']} | "
                f"model RMSE={m['rmse_normalized']:.8f} | "
                f"bicubic RMSE={b['rmse_normalized']:.8f}"
            )

    model_all = np.concatenate(pooled["model"])
    bicubic_all = np.concatenate(pooled["bicubic"])
    target_all = np.concatenate(target_values)

    model_metrics = metric_summary(model_all, target_all)
    bicubic_metrics = metric_summary(bicubic_all, target_all)

    target_std = float(normalization["target"]["std"])
    target_mean = float(normalization["target"]["mean"])

    for metrics in (model_metrics, bicubic_metrics):
        metrics["mae_reference_numeric_scale"] = metrics["mae_normalized"] * target_std
        metrics["rmse_reference_numeric_scale"] = metrics["rmse_normalized"] * target_std
        metrics["bias_reference_numeric_scale"] = metrics["bias_normalized"] * target_std
        metrics["reference_numeric_scale"] = (
            "BOOSTIMPCT1 reference numerical scale; not certified physical elevation"
        )

    delta = (
        model_metrics["rmse_normalized"]
        - bicubic_metrics["rmse_normalized"]
    )
    relative = 100.0 * delta / bicubic_metrics["rmse_normalized"]

    REPORT_DIR.mkdir(parents=True, exist_ok=False)

    with (REPORT_DIR / "patch_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "evaluation": "retrospective spatial holdout comparison",
        "holdout_status": (
            "Previously evaluated in v1/v2. Not a fresh independent test. "
            "not used for v4 training, tuning, or checkpoint selection."
        ),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": int(state["epoch"]),
        "holdout_files": sorted(names),
        "holdout_patch_count": len(rows),
        "buffer_files_excluded": sorted(buffer_names),
        "aggregation_operator": (
            "separable projected pixel-footprint area overlap"
        ),
        "aggregation_applied_identically_to_model_and_bicubic": True,
        "instrument_psf_modelled": False,
        "calibration": "UNVERIFIED_RAW_DN",
        "target_normalization_mean": target_mean,
        "target_normalization_std": target_std,
        "model": model_metrics,
        "bicubic": bicubic_metrics,
        "model_minus_bicubic_rmse_normalized": delta,
        "relative_rmse_change_percent": relative,
        "interpretation": (
            "Negative relative change favours the model; positive favours "
            "bicubic. This comparison evaluates agreement with the 3m "
            "BOOSTIMPCT1 reference after geometric area aggregation. "
            "It does not establish true 1m accuracy, absolute elevation "
            "accuracy, or generalization beyond this reference site."
        ),
    }

    (REPORT_DIR / "summary.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\n========== RETROSPECTIVE HOLDOUT SUMMARY ==========")
    print("Valid pixels:", model_metrics["pixels"])
    print("Model RMSE:", model_metrics["rmse_normalized"])
    print("Bicubic RMSE:", bicubic_metrics["rmse_normalized"])
    print("Relative RMSE change (%):", relative)
    print("Negative favours model; positive favours bicubic.")
    print("Report:", REPORT_DIR)
    print("Calibration: UNVERIFIED_RAW_DN")

if __name__ == "__main__":
    main()
