import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path.home() / "LunarAI-ML"
PAIR_DIR = ROOT / "data/tmc2_ifpasp11987_geospatial_pairs_v3"
PRED_DIR = ROOT / "reports/tmc2_ifpasp11987_integrated_v4_inference"
OUTPUT = ROOT / "reports/tmc2_ifpasp11987_integrated_v4_matched_bicubic_v3"

MASKS = [
    "reference_primary_candidate_mask",
    "reference_sensitivity_candidate_mask",
]

if OUTPUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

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
    result = {
        "valid_pixels": int(mask.sum()),
        "elevation_pearson": pearson(pred[mask], ref[mask]),
        "elevation_spearman": spearman(pred[mask], ref[mask]),
    }
    result.update(gradient_metrics(pred, ref, mask))
    return result

OUTPUT.mkdir(parents=True, exist_ok=True)

manifest = json.loads((PAIR_DIR / "manifest.json").read_text())
if manifest.get("pair_count") != 107:
    raise RuntimeError("Expected 107 source pairs.")

records = []
completed = 0

for index in range(1, 108):
    pair_name = f"aligned_{index:03d}"
    pair_path = PAIR_DIR / f"{pair_name}.npz"
    pair_dir = PRED_DIR / pair_name
    prediction_path = pair_dir / "predictions.npz"
    metadata_path = pair_dir / "metadata.json"

    if not pair_path.is_file() or not prediction_path.is_file():
        raise FileNotFoundError(f"Missing pair or prediction: {pair_name}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing inference metadata: {pair_name}")

    metadata = json.loads(metadata_path.read_text())
    if metadata.get("status") != "completed":
        raise RuntimeError(f"Pair not marked completed: {pair_name}")

    with np.load(pair_path, allow_pickle=False) as z:
        ref = z["reference_elevation_m"].astype(np.float32, copy=True)
        masks = {key: z[key].astype(bool) for key in MASKS}

    with np.load(prediction_path, allow_pickle=False) as z:
        required = ("integrated_v2", "mapped_bicubic")
        for key in required:
            if key not in z.files:
                raise RuntimeError(f"Missing {key}: {pair_name}")

        prediction = z["integrated_v2"].astype(np.float32, copy=True)
        baseline = z["mapped_bicubic"].astype(np.float32, copy=True)

    for name, array in (
        ("reference", ref),
        ("V4 prediction", prediction),
        ("matched bicubic", baseline),
    ):
        if array.shape != ref.shape:
            raise RuntimeError(f"Invalid {name} shape: {pair_name}")
        if name != "reference" and not np.isfinite(array).all():
            raise RuntimeError(f"Non-finite {name} values: {pair_name}")

    for mask_name, candidate_mask in masks.items():
        mask = (
            candidate_mask
            & np.isfinite(ref)
            & np.isfinite(prediction)
            & np.isfinite(baseline)
        )

        if not mask.any():
            if mask_name == "reference_primary_candidate_mask":
                raise RuntimeError(f"Empty primary mask: {pair_name}")
            continue

        model_result = evaluate(prediction, ref, mask)
        baseline_result = evaluate(baseline, ref, mask)

        row = {
            "pair": pair_name,
            "mask": mask_name,
            "model": "integrated_v4",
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
        print(f"Completed {completed}/107 pairs", flush=True)

csv_path = OUTPUT / "patch_metrics.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

summary = {
    "dataset": "NAC_IFPASP_11987N234559_1",
    "pairs_completed": completed,
    "model": "integrated_cnn_swin_esrgan_v4",
    "checkpoint_epoch": 45,
    "baseline": "paired mapped_bicubic saved by V4 inference",
    "aggregation": "same separable pixel-area overlap operator for V4 and bicubic",
    "calibration": "UNVERIFIED_RAW_DN",
    "reference_vertical_datum": "unresolved",
    "one_metre_ground_truth": False,
    "absolute_elevation_accuracy_established": False,
    "summaries": {},
}

for mask_name in MASKS:
    subset = [r for r in records if r["mask"] == mask_name]
    metric_summary = {}

    for metric in (
        "elevation_pearson",
        "elevation_spearman",
        "gradient_x_pearson",
        "gradient_y_pearson",
    ):
        deltas = [
            r[f"delta_{metric}"]
            for r in subset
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

    summary["summaries"][mask_name] = metric_summary

json_path = OUTPUT / "summary.json"
json_path.write_text(json.dumps(summary, indent=2))

print("\n========== V4 MATCHED-BICUBIC AUDIT COMPLETE ==========")
print("Pairs:", completed)
print("Per-patch rows:", len(records))
print("CSV:", csv_path)
print("JSON:", json_path)

for mask_name, metrics in summary["summaries"].items():
    print("\nMASK:", mask_name)
    for metric, values in metrics.items():
        print(
            metric,
            "| median delta:", values["median_delta_vs_bicubic"],
            "| improved:", values["patches_improved"],
            "| worse:", values["patches_worse"],
            "| evaluated:", values["patches_evaluated"],
        )

print("\nABSOLUTE ELEVATION ACCURACY: NOT ESTABLISHED")
print("CHECKPOINTS AND INFERENCE OUTPUTS: READ-ONLY")
