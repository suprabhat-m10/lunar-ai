import csv
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path.home() / "LUNAR AI"
ML = ROOT / "ml"
OUTPUT = (
    Path.home()
    / "LunarAI-ML"
    / "models"
    / "tmc2_hybrid_cnn_swin_controlled_ablation_v1"
)

sys.path.insert(0, str(ML))

spec = importlib.util.spec_from_file_location(
    "ablation",
    ML / "train_tmc2_hybrid_cnn_swin_controlled_ablation.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

manifest = json.loads((m.DATA / "manifest.json").read_text())
comparison = json.loads((OUTPUT / "comparison.json").read_text())

val_entries = [
    entry for entry in manifest["patches"]
    if int(Path(entry["file"]).stem.split("_")[1]) % 5 == 0
]

assert len(val_entries) == 10, "Unexpected validation split."

dataset = m.base.PairDataset(val_entries)
loader = DataLoader(dataset, batch_size=1, shuffle=False)

cnn_summary = comparison["cnn_only"]
hybrid_summary = comparison["hybrid_cnn_swin"]

scale = cnn_summary["baseline_scale"]
offset = cnn_summary["baseline_offset"]

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

cnn = m.ControlledCNNOnly(scale, offset).to(device)
hybrid = m.ControlledHybrid(scale, offset).to(device)

cnn_checkpoint = torch.load(
    OUTPUT / "cnn_only" / "best_model.pt",
    map_location=device,
)
hybrid_checkpoint = torch.load(
    OUTPUT / "hybrid_cnn_swin" / "best_model.pt",
    map_location=device,
)

cnn.load_state_dict(cnn_checkpoint["model_state_dict"])
hybrid.load_state_dict(hybrid_checkpoint["model_state_dict"])

cnn.eval()
hybrid.eval()

rows = []

with torch.no_grad():
    for entry, (x, y, mask) in zip(val_entries, loader):
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        cnn_prediction = cnn(x, y.shape[-2:])
        hybrid_prediction = hybrid(x, y.shape[-2:])

        bicubic = (
            scale * F.interpolate(
                x,
                size=y.shape[-2:],
                mode="bicubic",
                align_corners=False,
            )
            + offset
        )

        valid = mask.bool()
        count = int(valid.sum().item())

        if count == 0:
            raise RuntimeError("Validation patch has no valid pixels.")

        def metrics(prediction):
            error = (prediction - y)[valid]
            return {
                "mae": error.abs().mean().item(),
                "rmse": error.square().mean().sqrt().item(),
            }

        cnn_metrics = metrics(cnn_prediction)
        hybrid_metrics = metrics(hybrid_prediction)
        bicubic_metrics = metrics(bicubic)

        patch_name = Path(entry["file"]).stem

        rows.append({
            "patch": patch_name,
            "valid_pixels": count,
            "cnn_mae": cnn_metrics["mae"],
            "hybrid_mae": hybrid_metrics["mae"],
            "bicubic_mae": bicubic_metrics["mae"],
            "cnn_rmse": cnn_metrics["rmse"],
            "hybrid_rmse": hybrid_metrics["rmse"],
            "bicubic_rmse": bicubic_metrics["rmse"],
            "hybrid_mae_improvement_percent": (
                100.0 * (
                    cnn_metrics["mae"] - hybrid_metrics["mae"]
                ) / cnn_metrics["mae"]
            ),
            "hybrid_wins_cnn": (
                hybrid_metrics["mae"] < cnn_metrics["mae"]
            ),
        })

# Pixel-weighted aggregate metrics
total_pixels = sum(row["valid_pixels"] for row in rows)

def aggregate(prefix, metric):
    return (
        sum(
            row["valid_pixels"] * row[f"{prefix}_{metric}"] ** (
                1 if metric == "mae" else 2
            )
            for row in rows
        ) / total_pixels
    ) ** (1 if metric == "mae" else 0.5)

summary = {
    "validation_patches": len(rows),
    "total_valid_pixels": total_pixels,
    "cnn_wins": sum(not r["hybrid_wins_cnn"] for r in rows),
    "hybrid_wins": sum(r["hybrid_wins_cnn"] for r in rows),
    "aggregate": {
        "cnn_mae": aggregate("cnn", "mae"),
        "hybrid_mae": aggregate("hybrid", "mae"),
        "bicubic_mae": aggregate("bicubic", "mae"),
        "cnn_rmse": aggregate("cnn", "rmse"),
        "hybrid_rmse": aggregate("hybrid", "rmse"),
        "bicubic_rmse": aggregate("bicubic", "rmse"),
    },
    "validation_scope": "within-site exploratory only",
    "reference_site": "BOOSTIMPCT1",
    "metric_units": "normalized terrain-shape units",
    "vertical_calibration": "UNVERIFIED_RAW_DN",
    "one_metre_ground_truth": False,
    "patch_results": rows,
}

report = OUTPUT / "patchwise_validation.json"
report.write_text(json.dumps(summary, indent=2))

csv_path = OUTPUT / "patchwise_validation.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Device:", device)
print("CNN best epoch:", cnn_checkpoint["epoch"])
print("Hybrid best epoch:", hybrid_checkpoint["epoch"])
print()
print(
    f"{'PATCH':<14} {'CNN MAE':>10} {'HYBRID MAE':>12} "
    f"{'BICUBIC MAE':>12} {'IMPROVEMENT':>13}"
)
print("-" * 66)

for row in rows:
    print(
        f"{row['patch']:<14} "
        f"{row['cnn_mae']:>10.5f} "
        f"{row['hybrid_mae']:>12.5f} "
        f"{row['bicubic_mae']:>12.5f} "
        f"{row['hybrid_mae_improvement_percent']:>12.2f}%"
    )

print("\n========== AGGREGATE ==========")
print(json.dumps(summary["aggregate"], indent=2))
print("Hybrid wins:", summary["hybrid_wins"], "/", len(rows))
print("CNN wins:", summary["cnn_wins"], "/", len(rows))
print("\nSaved:", report)
print("Saved:", csv_path)
print("\nPATCHWISE VALIDATION: PASS")
