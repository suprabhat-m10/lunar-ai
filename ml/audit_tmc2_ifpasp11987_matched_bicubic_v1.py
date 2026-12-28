import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path.home()
PAIR_DIR = ROOT / "LunarAI-ML/data/tmc2_ifpasp11987_geospatial_pairs_v3"
PRED_DIR = ROOT / "LunarAI-ML/reports/tmc2_ifpasp11987_batch_inference_v1"
CHECKPOINT = ROOT / "LunarAI-ML/models/tmc2_multiseed_v1/seed_20261228/cnn_hybrid/cnn_only/epoch_30_model.pt"
OUTPUT = ROOT / "LunarAI-ML/reports/tmc2_ifpasp11987_matched_bicubic_v1"

MODELS = ["cnn_only", "hybrid_cnn_swin", "swinir"]
MASKS = [
    "reference_primary_candidate_mask",
    "reference_sensitivity_candidate_mask",
]

if OUTPUT.exists():
    if not OUTPUT.is_dir() or any(OUTPUT.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output: {OUTPUT}"
        )
    OUTPUT.rmdir()

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)

# Load training-only normalization and baseline parameters.
ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
norm = ckpt["normalization"]["input"]
mean = float(norm["mean"])
std = float(norm["std"])
scale = float(ckpt["baseline_scale_train_only"])
offset = float(ckpt["baseline_offset_train_only"])

if ckpt["calibration"] != "UNVERIFIED_RAW_DN":
    raise RuntimeError("Unexpected calibration metadata.")

print("Input mean/std:", mean, std)
print("Baseline scale/offset:", scale, offset)

def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])

def average_ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)

    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end

    return ranks

def spearman(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.size < 3:
        return None
    return pearson(average_ranks(a), average_ranks(b))

def gradient_metrics(pred, ref, mask):
    # X direction: adjacent columns; Y direction: adjacent rows.
    mx = mask[:, 1:] & mask[:, :-1]
    my = mask[1:, :] & mask[:-1, :]

    px = pred[:, 1:][mx] - pred[:, :-1][mx]
    rx = ref[:, 1:][mx] - ref[:, :-1][mx]

    py = pred[1:, :][my] - pred[:-1, :][my]
    ry = ref[1:, :][my] - ref[:-1, :][my]

    return {
        "gradient_x_pearson": pearson(px, rx),
        "gradient_x_valid_edges": int(px.size),
        "gradient_y_pearson": pearson(py, ry),
        "gradient_y_valid_edges": int(py.size),
    }

def evaluate(pred, ref, mask):
    values = {
        "valid_pixels": int(mask.sum()),
        "elevation_pearson": pearson(pred[mask], ref[mask]),
        "elevation_spearman": spearman(pred[mask], ref[mask]),
    }
    values.update(gradient_metrics(pred, ref, mask))
    return values

OUTPUT.mkdir(parents=True)

records = []
completed = 0

for index in range(1, 108):
    pair_name = f"aligned_{index:03d}"
    pair_path = PAIR_DIR / f"{pair_name}.npz"
    prediction_path = PRED_DIR / pair_name / "predictions.npz"

    if not pair_path.is_file() or not prediction_path.is_file():
        raise FileNotFoundError(f"Missing pair or prediction: {pair_name}")

    with np.load(pair_path, allow_pickle=False) as z:
        x = z["input_raw_dn_5m"].astype(np.float32, copy=True)
        xmask = z["input_valid_mask_5m"].astype(bool)
        ref = z["reference_elevation_m"].astype(np.float32, copy=True)
        masks = {key: z[key].astype(bool) for key in MASKS}

    with np.load(prediction_path, allow_pickle=False) as z:
        predictions = {name: z[name].astype(np.float32, copy=True) for name in MODELS}

    # Reproduce inference preprocessing exactly.
    x_normalized = (x - mean) / std
    x_normalized[~xmask] = 0.0

    input_tensor = torch.from_numpy(
        x_normalized[None, None].copy()
    ).to(device)

    with torch.inference_mode():
        bicubic = F.interpolate(
            input_tensor,
            size=ref.shape,
            mode="bicubic",
            align_corners=False,
        )
        baseline = (scale * bicubic + offset).cpu().numpy()[0, 0]

    baseline = baseline.astype(np.float32, copy=False)

    if baseline.shape != ref.shape or not np.isfinite(baseline).all():
        raise RuntimeError(f"Invalid baseline: {pair_name}")

    for mask_name, candidate_mask in masks.items():
        mask = (
            candidate_mask
            & np.isfinite(ref)
            & np.isfinite(baseline)
        )

        if not mask.any():
            if mask_name == "reference_primary_candidate_mask":
                raise RuntimeError(
                    f"Empty primary evaluation mask: {pair_name}"
                )
            print(f"Skipping empty sensitivity mask: {pair_name}")
            continue

        results = {
            "bicubic": evaluate(baseline, ref, mask)
        }

        for model_name in MODELS:
            prediction = predictions[model_name]
            if prediction.shape != ref.shape or not np.isfinite(prediction).all():
                raise RuntimeError(f"Invalid {model_name} prediction: {pair_name}")

            results[model_name] = evaluate(prediction, ref, mask)

        for model_name in MODELS:
            model_result = results[model_name]
            baseline_result = results["bicubic"]

            row = {
                "pair": pair_name,
                "mask": mask_name,
                "model": model_name,
                "valid_pixels": model_result["valid_pixels"],
            }

            for metric in (
                "elevation_pearson",
                "elevation_spearman",
                "gradient_x_pearson",
                "gradient_y_pearson",
            ):
                model_value = model_result[metric]
                baseline_value = baseline_result[metric]

                row[metric] = model_value
                row[f"bicubic_{metric}"] = baseline_value
                row[f"delta_{metric}"] = (
                    model_value - baseline_value
                    if model_value is not None and baseline_value is not None
                    else None
                )

            row["gradient_x_valid_edges"] = model_result["gradient_x_valid_edges"]
            row["gradient_y_valid_edges"] = model_result["gradient_y_valid_edges"]
            records.append(row)

    completed += 1
    if completed % 10 == 0 or completed == 107:
        print(f"Completed {completed}/107 pairs")

# Save per-patch results.
csv_path = OUTPUT / "patch_metrics.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

# Summarize paired model-minus-bicubic differences.
summary = {
    "dataset": "NAC_IFPASP_11987N234559_1",
    "pairs_completed": completed,
    "models": MODELS,
    "device": str(device),
    "baseline": {
        "formula": "scale * bicubic(normalized_input) + offset",
        "scale": scale,
        "offset": offset,
        "interpolation": "bicubic",
        "align_corners": False,
        "input_mean": mean,
        "input_std": std,
    },
    "calibration": "UNVERIFIED_RAW_DN",
    "reference_vertical_datum": "unresolved",
    "absolute_elevation_accuracy_established": False,
    "accuracy_metrics_calculated": False,
    "summaries": {},
}

for mask_name in MASKS:
    summary["summaries"][mask_name] = {}

    subset = [r for r in records if r["mask"] == mask_name]

    for model_name in MODELS:
        model_rows = [r for r in subset if r["model"] == model_name]
        metric_summary = {}

        for metric in (
            "elevation_pearson",
            "elevation_spearman",
            "gradient_x_pearson",
            "gradient_y_pearson",
        ):
            deltas = [
                r[f"delta_{metric}"]
                for r in model_rows
                if r[f"delta_{metric}"] is not None
            ]

            metric_summary[metric] = {
                "mean_delta_vs_bicubic": float(np.mean(deltas)) if deltas else None,
                "median_delta_vs_bicubic": float(np.median(deltas)) if deltas else None,
                "patches_improved": int(sum(v > 0 for v in deltas)),
                "patches_equal": int(sum(v == 0 for v in deltas)),
                "patches_worse": int(sum(v < 0 for v in deltas)),
                "patches_evaluated": len(deltas),
            }

        summary["summaries"][mask_name][model_name] = metric_summary

json_path = OUTPUT / "summary.json"
json_path.write_text(json.dumps(summary, indent=2))

print("\n========== AUDIT COMPLETE ==========")
print("Pairs:", completed)
print("Per-patch rows:", len(records))
print("CSV:", csv_path)
print("JSON:", json_path)

for mask_name, model_results in summary["summaries"].items():
    print("\nMASK:", mask_name)
    for model_name, metrics in model_results.items():
        print("\n", model_name)
        for metric, values in metrics.items():
            print(
                metric,
                "median delta:", values["median_delta_vs_bicubic"],
                "improved:", values["patches_improved"],
                "worse:", values["patches_worse"],
            )

print("\nABSOLUTE ELEVATION ACCURACY: NOT ESTABLISHED")
print("EXISTING PREDICTIONS AND CHECKPOINTS: READ-ONLY")
