from pathlib import Path
import importlib.util
import json
import numpy as np
import torch

ROOT = Path.home() / "LunarAI-ML"
ML = Path.home() / "LUNAR AI/ml"

DATA = ROOT / "data/tmc2_ifpasp11987_geospatial_pairs_v3"
MANIFEST = DATA / "manifest.json"

SEED_ROOT = ROOT / "models/tmc2_multiseed_v1/seed_20261228"

OUTPUT = ROOT / "reports/tmc2_ifpasp11987_inference_smoke_v1"

PAIR_NAME = "aligned_001.npz"

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

print("========== IMPORT VERIFIED MODEL DEFINITIONS ==========")

fixed = load_module(
    "lunar_fixednorm_inference",
    ML / "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py",
)

swinir_module = load_module(
    "lunar_swinir_inference",
    ML / "train_tmc2_swinir_fixednorm_v1.py",
)

print("Model definitions imported.")

print("\n========== VERIFY DATASET ==========")

manifest = json.loads(MANIFEST.read_text())

if manifest["pair_count"] != 107:
    raise RuntimeError("Unexpected pair count.")

if manifest["reference"]["vertical_datum_details"] != "unresolved":
    raise RuntimeError("Unexpected reference datum metadata.")

entries = [
    item for item in manifest["patches"]
    if item["file"] == PAIR_NAME
]

if len(entries) != 1:
    raise RuntimeError(f"Expected exactly one {PAIR_NAME} entry.")

pair_path = DATA / PAIR_NAME

if not pair_path.is_file():
    raise FileNotFoundError(pair_path)

with np.load(pair_path) as z:
    required = [
        "input_raw_dn_5m",
        "input_valid_mask_5m",
        "reference_elevation_m",
        "reference_dem_valid_mask",
        "reference_goodpixel_rgb",
        "reference_goodpixel_coverage_mask",
        "reference_goodpixel_gray_mask",
        "reference_goodpixel_red_mask",
        "reference_goodpixel_black_mask",
        "reference_goodpixel_unknown_mask",
        "reference_shade_band2",
        "reference_shade_band2_255_mask",
        "reference_shade_band2_zero_mask",
        "reference_input_support_mask",
        "reference_primary_candidate_mask",
        "reference_sensitivity_candidate_mask",
    ]

    missing = [k for k in required if k not in z.files]
    if missing:
        raise RuntimeError(f"Missing archive arrays: {missing}")

    arrays = {k: z[k].copy() for k in required}

x = arrays["input_raw_dn_5m"].astype(np.float32)
xmask = arrays["input_valid_mask_5m"].astype(bool)
reference = arrays["reference_elevation_m"].astype(np.float32)

if x.shape != tuple(entries[0]["input_shape"]):
    raise RuntimeError("Input shape disagrees with manifest.")

if reference.shape != tuple(entries[0]["reference_shape"]):
    raise RuntimeError("Reference shape disagrees with manifest.")

if not np.isfinite(x[xmask]).all():
    raise RuntimeError("Non-finite valid input values.")

if not np.isfinite(reference[
    arrays["reference_dem_valid_mask"].astype(bool)
]).all():
    raise RuntimeError("Non-finite valid reference elevations.")

print("Pair:", PAIR_NAME)
print("Input shape:", x.shape)
print("Reference shape:", reference.shape)
print("Valid input pixels:", int(xmask.sum()))
print("Primary candidates:", int(
    arrays["reference_primary_candidate_mask"].sum()
))
print("Sensitivity candidates:", int(
    arrays["reference_sensitivity_candidate_mask"].sum()
))

print("\n========== LOAD CHECKPOINTS ==========")

checkpoint_paths = {
    "cnn_only": (
        SEED_ROOT / "cnn_hybrid/cnn_only/epoch_30_model.pt"
    ),
    "hybrid_cnn_swin": (
        SEED_ROOT / "cnn_hybrid/hybrid_cnn_swin/epoch_30_model.pt"
    ),
    "swinir": (
        SEED_ROOT / "swinir/swinir/epoch_30_model.pt"
    ),
}

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
print("Device:", device)

checkpoints = {}
for name, path in checkpoint_paths.items():
    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoints[name] = torch.load(
        path, map_location=device, weights_only=False
    )

normalization = checkpoints["cnn_only"]["normalization"]
scale = checkpoints["cnn_only"]["baseline_scale_train_only"]
offset = checkpoints["cnn_only"]["baseline_offset_train_only"]

for name, ck in checkpoints.items():
    if ck["epoch"] != 30:
        raise RuntimeError(f"{name}: unexpected checkpoint epoch.")

    if ck["normalization"] != normalization:
        raise RuntimeError(f"{name}: normalization mismatch.")

    if ck["baseline_scale_train_only"] != scale:
        raise RuntimeError(f"{name}: baseline scale mismatch.")

    if ck["baseline_offset_train_only"] != offset:
        raise RuntimeError(f"{name}: baseline offset mismatch.")

    if ck["calibration"] != "UNVERIFIED_RAW_DN":
        raise RuntimeError(f"{name}: unexpected calibration metadata.")

if normalization["statistics_scope"] != "36 training patches only":
    raise RuntimeError("Unexpected normalization statistics scope.")

print("All three checkpoints have matching normalization and mapping.")
print("Training input mean:", normalization["input"]["mean"])
print("Training input std:", normalization["input"]["std"])
print("Baseline scale:", scale)
print("Baseline offset:", offset)

print("\n========== CONSTRUCT MODELS ==========")

models = {
    "cnn_only": fixed.ControlledCNNOnly(scale, offset),
    "hybrid_cnn_swin": fixed.ControlledHybrid(scale, offset),
    "swinir": swinir_module.SwinIRTerrainShape(scale, offset),
}

for name, model in models.items():
    model.load_state_dict(checkpoints[name]["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    print(name, "loaded; parameters:", sum(
        p.numel() for p in model.parameters() if p.requires_grad
    ))

print("\n========== APPLY ORIGINAL TRAINING NORMALIZATION ==========")

stats = normalization["input"]
x_normalized = (x - stats["mean"]) / stats["std"]
x_normalized[~xmask] = 0.0

input_tensor = torch.from_numpy(
    x_normalized[None, None].copy()
).to(device)

output_size = tuple(reference.shape)
predictions = {}

print("\n========== ONE-PAIR INFERENCE ==========")

with torch.inference_mode():
    for name, model in models.items():
        prediction = model(input_tensor, output_size)

        result = prediction.detach().cpu().numpy()[0, 0].astype(
            np.float32
        )

        if result.shape != output_size:
            raise RuntimeError(f"{name}: incorrect output shape.")

        if not np.isfinite(result).all():
            raise RuntimeError(f"{name}: non-finite prediction.")

        predictions[name] = result

        print(
            name,
            "shape=", result.shape,
            "min=", float(result.min()),
            "max=", float(result.max()),
            "mean=", float(result.mean()),
        )

print("\n========== SAVE READ-ONLY INFERENCE RESULTS ==========")

OUTPUT.mkdir(parents=True, exist_ok=False)

np.savez_compressed(
    OUTPUT / "aligned_001_predictions.npz",
    **predictions,
    input_valid_mask_5m=arrays["input_valid_mask_5m"],
    reference_elevation_m=arrays["reference_elevation_m"],
    reference_dem_valid_mask=arrays["reference_dem_valid_mask"],
    reference_goodpixel_rgb=arrays["reference_goodpixel_rgb"],
    reference_goodpixel_gray_mask=arrays["reference_goodpixel_gray_mask"],
    reference_goodpixel_red_mask=arrays["reference_goodpixel_red_mask"],
    reference_goodpixel_black_mask=arrays["reference_goodpixel_black_mask"],
    reference_goodpixel_unknown_mask=arrays["reference_goodpixel_unknown_mask"],
    reference_shade_band2=arrays["reference_shade_band2"],
    reference_primary_candidate_mask=arrays["reference_primary_candidate_mask"],
    reference_sensitivity_candidate_mask=arrays["reference_sensitivity_candidate_mask"],
)

report = {
    "dataset": manifest["dataset"],
    "reference_product": manifest["reference_product"],
    "pair": PAIR_NAME,
    "seed": 20261228,
    "checkpoint_epoch": 30,
    "device": str(device),
    "models": list(models.keys()),
    "input_shape": list(x.shape),
    "output_shape": list(output_size),
    "input_normalization": normalization["input"],
    "target_normalization": normalization["target"],
    "baseline_scale_train_only": scale,
    "baseline_offset_train_only": offset,
    "input_calibration": "UNVERIFIED_RAW_DN",
    "prediction_units": "normalized terrain-shape units",
    "reference_units": "metres relative to product datum",
    "reference_vertical_datum": "unresolved",
    "primary_and_sensitivity_masks_preserved_separately": True,
    "goodpixel_color_semantics": "not authoritatively decoded",
    "accuracy_metrics_calculated": False,
    "absolute_elevation_accuracy_claimed": False,
    "scope": "single-pair computational inference smoke test only",
}

(OUTPUT / "inference_metadata.json").write_text(
    json.dumps(report, indent=2)
)

print("Output directory:", OUTPUT)
print("Prediction archive: aligned_001_predictions.npz")
print("Metadata: inference_metadata.json")
print("SMOKE TEST PASSED")
