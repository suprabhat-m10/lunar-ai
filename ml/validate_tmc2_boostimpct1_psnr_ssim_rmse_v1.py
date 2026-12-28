from pathlib import Path
import csv
import importlib.util
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path.home()
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT = ROOT / "LunarAI-ML/reports/tmc2_boostimpct1_quantitative_validation_v1"

HOLDOUT = {
    "aligned_001.npz", "aligned_002.npz", "aligned_011.npz",
    "aligned_017.npz", "aligned_024.npz", "aligned_026.npz",
    "aligned_032.npz", "aligned_042.npz", "aligned_044.npz",
}

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fixed = load_module(
    "quant_validation_fixed",
    SCRIPT_DIR / "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py",
)
swinir = load_module(
    "quant_validation_swinir",
    SCRIPT_DIR / "train_tmc2_swinir_fixednorm_v1.py",
)

if OUTPUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
print("Device:", device, flush=True)

# Load exact, existing epoch-30 checkpoints.
checkpoint_paths = {
    "cnn_only": fixed.OUTPUT / "cnn_only/epoch_30_model.pt",
    "hybrid_cnn_swin": fixed.OUTPUT / "hybrid_cnn_swin/epoch_30_model.pt",
    "swinir": swinir.OUTPUT / "swinir/epoch_30_model.pt",
}

checkpoints = {}
for name, path in checkpoint_paths.items():
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoints[name] = torch.load(
        path, map_location=device, weights_only=False
    )
    if checkpoints[name].get("calibration") != "UNVERIFIED_RAW_DN":
        raise RuntimeError(f"Unexpected calibration metadata: {name}")

reference_ckpt = checkpoints["cnn_only"]
normalization = reference_ckpt["normalization"]
input_stats = normalization["input"]
target_stats = normalization["target"]

input_mean = float(input_stats["mean"])
input_std = float(input_stats["std"])
target_mean = float(target_stats["mean"])
target_std = float(target_stats["std"])

if input_std <= 0 or target_std <= 0:
    raise RuntimeError("Invalid normalization standard deviation.")

scale = float(reference_ckpt["baseline_scale_train_only"])
offset = float(reference_ckpt["baseline_offset_train_only"])

# Verify all models share the exact training-only preprocessing.
for name, ckpt in checkpoints.items():
    n = ckpt["normalization"]
    if (
        float(n["input"]["mean"]) != input_mean
        or float(n["input"]["std"]) != input_std
        or float(n["target"]["mean"]) != target_mean
        or float(n["target"]["std"]) != target_std
        or float(ckpt["baseline_scale_train_only"]) != scale
        or float(ckpt["baseline_offset_train_only"]) != offset
    ):
        raise RuntimeError(f"Checkpoint preprocessing mismatch: {name}")

print("Input mean/std:", input_mean, input_std)
print("Target mean/std:", target_mean, target_std)
print("Training-only baseline scale/offset:", scale, offset)
print("Calibration: UNVERIFIED_RAW_DN", flush=True)

# Verify exact holdout membership from the original pair manifest.
manifest_path = fixed.DATA / "manifest.json"
manifest = json.loads(manifest_path.read_text())
entries = [
    item for item in manifest["patches"]
    if item["file"] in HOLDOUT
]
if {item["file"] for item in entries} != HOLDOUT or len(entries) != 9:
    raise RuntimeError("Holdout manifest membership mismatch.")

entries.sort(key=lambda item: item["file"])
dataset = fixed.FixedPairDataset(entries, normalization)

# Instantiate and load the three trained architectures.
cnn = fixed.ControlledCNNOnly(scale, offset).to(device)
hybrid = fixed.ControlledHybrid(scale, offset).to(device)
swin = swinir.SwinIRTerrainShape(scale, offset).to(device)

cnn.load_state_dict(checkpoints["cnn_only"]["model_state_dict"])
hybrid.load_state_dict(checkpoints["hybrid_cnn_swin"]["model_state_dict"])
swin.load_state_dict(checkpoints["swinir"]["model_state_dict"])

models = {
    "mapped_bicubic": None,
    "cnn_only": cnn,
    "hybrid_cnn_swin": hybrid,
    "swinir": swin,
}
for model in models.values():
    if model is not None:
        model.eval()

# Generate predictions once; retain arrays for identical metric masks.
records = []
all_reference_values = []

with torch.inference_mode():
    for index, entry in enumerate(entries):
        x, y, mask = dataset[index]
        x = x.unsqueeze(0).to(device)
        y = y.unsqueeze(0).to(device)
        mask = mask.unsqueeze(0).to(device)

        output_size = tuple(y.shape[-2:])
        bicubic = F.interpolate(
            x, size=output_size, mode="bicubic", align_corners=False
        ) * scale + offset

        predictions = {"mapped_bicubic": bicubic}
        for name in ("cnn_only", "hybrid_cnn_swin", "swinir"):
            predictions[name] = models[name](x, output_size)

        ref = y[0, 0].detach().cpu().numpy().astype(np.float32)
        valid = mask[0, 0].detach().cpu().numpy().astype(bool)
        valid &= np.isfinite(ref)

        if int(valid.sum()) < 1000:
            raise RuntimeError(f"Insufficient holdout pixels: {entry['file']}")

        all_reference_values.append(ref[valid])

        row = {
            "file": entry["file"],
            "source_row": int(entry["source_row"]),
            "source_col": int(entry["source_col"]),
            "reference": ref,
            "mask": valid,
            "predictions": {},
        }
        for name, prediction in predictions.items():
            arr = prediction[0, 0].detach().cpu().numpy().astype(np.float32)
            if arr.shape != ref.shape or not np.isfinite(arr).all():
                raise RuntimeError(
                    f"Invalid prediction: {name}, {entry['file']}"
                )
            row["predictions"][name] = arr

        records.append(row)
        print(
            f"Predictions: {index + 1}/9 — {entry['file']} "
            f"({int(valid.sum()):,} eligible pixels)",
            flush=True,
        )

# One common data range across all eligible reference pixels.
reference_values = np.concatenate(all_reference_values)
data_min = float(reference_values.min())
data_max = float(reference_values.max())
data_range = data_max - data_min

if not np.isfinite(data_range) or data_range <= 0:
    raise RuntimeError("Invalid global reference data range.")

print("Eligible reference pixels:", f"{reference_values.size:,}")
print("Global reference range (normalized target units):", data_range)
print(
    "Global reference range (target numerical scale):",
    data_range * target_std,
    flush=True,
)

# 7x7 uniform-window SSIM. Only windows with all 49 pixels eligible count.
WINDOW = 7
C1 = (0.01 * data_range) ** 2
C2 = (0.03 * data_range) ** 2

def calculate_ssim(reference, prediction, mask):
    ref = torch.from_numpy(reference.copy())[None, None]
    pred = torch.from_numpy(prediction.copy())[None, None]
    m = torch.from_numpy(mask.astype(np.float32))[None, None]

    valid_windows = (
        F.avg_pool2d(m, kernel_size=WINDOW, stride=1)
        >= (1.0 - 1e-6)
    )

    if not bool(valid_windows.any()):
        return None, 0

    mu_ref = F.avg_pool2d(ref, WINDOW, stride=1)
    mu_pred = F.avg_pool2d(pred, WINDOW, stride=1)

    ref_var = (
        F.avg_pool2d(ref * ref, WINDOW, stride=1) - mu_ref * mu_ref
    ).clamp_min(0.0)
    pred_var = (
        F.avg_pool2d(pred * pred, WINDOW, stride=1) - mu_pred * mu_pred
    ).clamp_min(0.0)
    covariance = (
        F.avg_pool2d(ref * pred, WINDOW, stride=1) - mu_ref * mu_pred
    )

    numerator = (
        (2.0 * mu_ref * mu_pred + C1)
        * (2.0 * covariance + C2)
    )
    denominator = (
        (mu_ref * mu_ref + mu_pred * mu_pred + C1)
        * (ref_var + pred_var + C2)
    )
    ssim_map = numerator / denominator

    values = ssim_map[valid_windows]
    return float(values.sum().item()), int(values.numel())


method_totals = {
    name: {
        "squared_error": 0.0,
        "absolute_error": 0.0,
        "pixel_count": 0,
        "ssim_sum": 0.0,
        "ssim_windows": 0,
    }
    for name in models
}
patch_rows = []

for record in records:
    ref = record["reference"]
    mask = record["mask"]
    target = ref[mask].astype(np.float64)

    for name in models:
        pred = record["predictions"][name]
        estimate = pred[mask].astype(np.float64)
        error = estimate - target

        squared_error = float(np.dot(error, error))
        absolute_error = float(np.abs(error).sum())
        count = int(error.size)
        ssim_sum, ssim_count = calculate_ssim(ref, pred, mask)

        if ssim_count == 0 or ssim_sum is None:
            raise RuntimeError(
                f"No valid SSIM windows: {record['file']} / {name}"
            )

        mse = squared_error / count
        rmse = math.sqrt(mse)
        psnr = 10.0 * math.log10((data_range * data_range) / mse)
        ssim = ssim_sum / ssim_count

        totals = method_totals[name]
        totals["squared_error"] += squared_error
        totals["absolute_error"] += absolute_error
        totals["pixel_count"] += count
        totals["ssim_sum"] += ssim_sum
        totals["ssim_windows"] += ssim_count

        patch_rows.append({
            "file": record["file"],
            "method": name,
            "eligible_pixels": count,
            "valid_ssim_windows": ssim_count,
            "mae_normalized": absolute_error / count,
            "rmse_normalized": rmse,
            "rmse_target_numerical_scale": rmse * target_std,
            "psnr_db_global_range": psnr,
            "ssim_7x7_uniform": ssim,
        })

summary_methods = {}
for name, totals in method_totals.items():
    count = totals["pixel_count"]
    mse = totals["squared_error"] / count
    rmse = math.sqrt(mse)

    summary_methods[name] = {
        "eligible_pixels": count,
        "valid_ssim_windows": totals["ssim_windows"],
        "mae_normalized": totals["absolute_error"] / count,
        "rmse_normalized": rmse,
        "rmse_target_numerical_scale": rmse * target_std,
        "psnr_db_global_range": (
            10.0 * math.log10((data_range * data_range) / mse)
        ),
        "ssim_7x7_uniform_window_weighted": (
            totals["ssim_sum"] / totals["ssim_windows"]
        ),
    }

# Create output only after successful evaluation.
OUTPUT.mkdir(parents=True)

csv_path = OUTPUT / "patch_metrics.csv"
with csv_path.open("w", newline="") as handle:
    writer = csv.DictWriter(
        handle, fieldnames=list(patch_rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(patch_rows)

summary = {
    "experiment": "BOOSTIMPCT1 nine-patch spatial holdout quantitative validation",
    "reference_site": "BOOSTIMPCT1",
    "holdout_patch_count": len(records),
    "holdout_files": [record["file"] for record in records],
    "eligible_reference_pixels": int(reference_values.size),
    "training_patches": 36,
    "spatial_holdout_patches": 9,
    "buffer_patches": 6,
    "holdout_used_for_training_or_selection": False,
    "methods": summary_methods,
    "metric_definitions": {
        "rmse": "Pooled pixel-weighted RMSE in normalized target units; also multiplied by training target std for target numerical scale.",
        "psnr": "10*log10(global_reference_data_range^2 / pooled_MSE); common range across all eligible holdout reference pixels.",
        "ssim": "7x7 uniform-window SSIM; population moments; only windows whose full 7x7 mask is eligible; aggregate weighted by valid windows.",
        "ssim_constants": "K1=0.01, K2=0.03",
    },
    "reference_data_range_normalized": {
        "minimum": data_min,
        "maximum": data_max,
        "range": data_range,
    },
    "reference_data_range_target_numerical_scale": data_range * target_std,
    "normalization": {
        "input_mean": input_mean,
        "input_std": input_std,
        "target_mean": target_mean,
        "target_std": target_std,
        "statistics_scope": "36 training patches only",
    },
    "baseline_mapping": {
        "scale": scale,
        "offset": offset,
        "fit_scope": "36 training patches only",
        "physical_calibration": False,
    },
    "vertical_calibration": "UNVERIFIED_RAW_DN",
    "absolute_elevation_accuracy_established": False,
    "reference_resolution": "nominal 3 m LROC NAC DTM",
    "one_metre_ground_truth": False,
    "validation_scope": (
        "Within-site spatial holdout at BOOSTIMPCT1; "
        "not independent-site validation."
    ),
    "scientific_limitations": [
        "Target numerical scale is inherited from BOOSTIMPCT1 training targets.",
        "Metrics do not establish absolute lunar elevation accuracy.",
        "The output grid and model predictions do not establish true 1 m spatial resolution.",
        "This validation does not establish generalization to independent sites.",
    ],
}

json_path = OUTPUT / "summary.json"
json_path.write_text(json.dumps(summary, indent=2))

print("\n========== POOLED QUANTITATIVE VALIDATION ==========")
for name, metrics in summary_methods.items():
    print("\n", name)
    for metric, value in metrics.items():
        print(f"  {metric}: {value}")

print("\nCSV:", csv_path)
print("JSON:", json_path)
print("ABSOLUTE ELEVATION ACCURACY: NOT ESTABLISHED")
print("CHECKPOINTS AND SOURCE DATA: READ-ONLY")
