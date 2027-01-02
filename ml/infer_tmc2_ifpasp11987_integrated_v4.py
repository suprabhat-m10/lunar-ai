from pathlib import Path
import importlib.util
import json
import os
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path.home() / "LunarAI-ML"
ML = Path.home() / "LUNAR AI/ml"

DATA = ROOT / "data/tmc2_ifpasp11987_geospatial_pairs_v3"
CHECKPOINT = (
    ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v4_training/epoch_45_model.pt"
)
OUTPUT = ROOT / "reports/tmc2_ifpasp11987_integrated_v4_inference"

EXPECTED_PAIRS = 107

PRESERVE_ARRAYS = [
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


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def atomic_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2))
    os.replace(temp, path)


def verify_completed(pair_dir, entry):
    archive = pair_dir / "predictions.npz"
    metadata_path = pair_dir / "metadata.json"

    if not archive.is_file() or not metadata_path.is_file():
        raise RuntimeError(f"Incomplete output directory: {pair_dir}")

    metadata = json.loads(metadata_path.read_text())

    if metadata.get("status") != "completed":
        raise RuntimeError(f"Invalid completion status: {pair_dir}")
    if metadata.get("pair") != entry["file"]:
        raise RuntimeError(f"Pair identity mismatch: {pair_dir}")

    with np.load(archive) as z:
        for key in ("integrated_v4", "mapped_bicubic"):
            if key not in z.files:
                raise RuntimeError(f"Missing prediction {key}: {pair_dir}")

            a = z[key]
            if a.shape != tuple(entry["reference_shape"]):
                raise RuntimeError(f"Shape mismatch: {pair_dir}/{key}")
            if not np.isfinite(a).all():
                raise RuntimeError(f"Non-finite output: {pair_dir}/{key}")

    return True


print("========== IMPORT V2 MODEL ==========")

v2 = load_module(
    "lunar_integrated_v2_inference",
    ML / "train_tmc2_integrated_cnn_swin_esrgan_v2.py",
)

if not CHECKPOINT.is_file():
    raise FileNotFoundError(CHECKPOINT)

v3 = load_module(
    "lunar_v3_external_v4_inference",
    ML / "train_tmc2_integrated_cnn_swin_esrgan_v3.py",
)
print("Model definition and V3 area-overlap operator imported.")

print("\n========== VERIFY DATASET ==========")

manifest = json.loads((DATA / "manifest.json").read_text())

if manifest.get("pair_count") != EXPECTED_PAIRS:
    raise RuntimeError("Unexpected 11987 pair count.")

if manifest["reference"]["vertical_datum_details"] != "unresolved":
    raise RuntimeError("Unexpected reference vertical datum metadata.")

entries = sorted(manifest["patches"], key=lambda e: e["file"])

if len(entries) != EXPECTED_PAIRS:
    raise RuntimeError("Manifest pair count mismatch.")

if len({e["file"] for e in entries}) != EXPECTED_PAIRS:
    raise RuntimeError("Duplicate pair filenames.")

print("Reference product:", manifest["reference_product"])
print("Pairs:", len(entries))

print("\n========== LOAD V2 CHECKPOINT ==========")

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=False,
)

if checkpoint["epoch"] != 45:
    raise RuntimeError("Expected final epoch-30 checkpoint.")

if checkpoint["calibration"] != "UNVERIFIED_RAW_DN":
    raise RuntimeError("Unexpected input calibration.")

if checkpoint["output_grid"] != "5x estimated grid":
    raise RuntimeError("Unexpected output-grid declaration.")

if checkpoint["uncertainty_head"] is not False:
    raise RuntimeError("Expected deterministic v2 checkpoint.")

normalization = checkpoint["normalization"]
scale = checkpoint["baseline_mapping"]["scale"]
offset = checkpoint["baseline_mapping"]["offset"]

if normalization["statistics_scope"] != "36 training patches only":
    raise RuntimeError("Normalization is not training-only.")

print("Device:", device)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Input mean:", normalization["input"]["mean"])
print("Input std:", normalization["input"]["std"])
print("Baseline scale:", scale)
print("Baseline offset:", offset)

print("\n========== CONSTRUCT V2 MODEL ==========")

model = v2.IntegratedTerrainSRv2(scale, offset).to(device)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

print(
    "V2 model loaded; parameters:",
    sum(p.numel() for p in model.parameters()),
)

del checkpoint

print("\n========== INITIALIZE OUTPUT ==========")

OUTPUT.mkdir(parents=True, exist_ok=True)

identity = {
    "dataset": manifest["dataset"],
    "reference_product": manifest["reference_product"],
    "pair_count": EXPECTED_PAIRS,
    "checkpoint": str(CHECKPOINT),
    "checkpoint_epoch": 45,
    "model": "integrated_cnn_swin_esrgan_v4",
    "prediction_units": "normalized terrain-shape units",
    "reference_units": "metres relative to product datum",
    "reference_vertical_datum": "unresolved",
    "calibration": "UNVERIFIED_RAW_DN",
    "output_grid": "5x estimated grid, resampled to reference array shape",
    "one_metre_ground_truth": False,
    "primary_and_sensitivity_masks_preserved_separately": True,
    "absolute_elevation_accuracy_claimed": False,
}

identity_path = OUTPUT / "batch_manifest.json"

if identity_path.exists():
    if json.loads(identity_path.read_text()) != identity:
        raise RuntimeError("Existing output belongs to another configuration.")
elif any(OUTPUT.iterdir()):
    raise RuntimeError(
        "Output directory is nonempty without a matching batch manifest."
    )
else:
    atomic_json(identity_path, identity)

completed = 0
skipped = 0
failed = []

print("\n========== V2 BATCH INFERENCE ==========")

for index, entry in enumerate(entries, start=1):
    pair_name = entry["file"]
    pair_path = DATA / pair_name
    pair_id = pair_name.removesuffix(".npz")
    pair_dir = OUTPUT / pair_id

    print(f"\n[{index}/{EXPECTED_PAIRS}] {pair_name}", flush=True)

    if pair_dir.exists():
        verify_completed(pair_dir, entry)
        completed += 1
        skipped += 1
        print("Already completed and verified; skipping.")
        continue

    try:
        if not pair_path.is_file():
            raise FileNotFoundError(pair_path)

        with np.load(pair_path) as z:
            required = [
                "input_raw_dn_5m",
                *PRESERVE_ARRAYS,
            ]
            missing = [key for key in required if key not in z.files]
            if missing:
                raise RuntimeError(f"Missing arrays: {missing}")

            arrays = {key: z[key].copy() for key in required}

        x = arrays["input_raw_dn_5m"].astype(np.float32)
        xmask = arrays["input_valid_mask_5m"].astype(bool)
        reference = arrays["reference_elevation_m"].astype(np.float32)
        reference_mask = arrays["reference_dem_valid_mask"].astype(bool)

        input_shape = tuple(entry["input_shape"])
        output_size = tuple(entry["reference_shape"])

        if x.shape != input_shape:
            raise RuntimeError("Input shape disagrees with manifest.")
        if reference.shape != output_size:
            raise RuntimeError("Reference shape disagrees with manifest.")
        if xmask.shape != x.shape:
            raise RuntimeError("Input mask shape mismatch.")
        if reference_mask.shape != reference.shape:
            raise RuntimeError("Reference mask shape mismatch.")

        for key, array in arrays.items():
            if key.startswith("reference_") and array.shape[-2:] != reference.shape:
                raise RuntimeError(
                    f"{key}: spatial dimensions {array.shape[-2:]} "
                    f"do not match reference grid {reference.shape}."
                )

        if not xmask.any() or not reference_mask.any():
            raise RuntimeError("Empty input or reference validity mask.")
        if not np.isfinite(x[xmask]).all():
            raise RuntimeError("Non-finite valid input values.")
        if not np.isfinite(reference[reference_mask]).all():
            raise RuntimeError("Non-finite valid reference elevations.")

        stats = normalization["input"]
        x_normalized = (x - stats["mean"]) / stats["std"]
        x_normalized[~xmask] = 0.0

        input_tensor = torch.from_numpy(
            x_normalized[None, None].copy()
        ).to(device)

        with torch.inference_mode():
            prediction_5x = model(input_tensor)

            if not torch.isfinite(prediction_5x).all():
                raise RuntimeError("Non-finite 5x model prediction.")

            prediction_reference = v3.area_aggregate_to_reference(
                prediction_5x, output_size
            )
            bicubic_5x = F.interpolate(
                input_tensor,
                size=(
                    input_tensor.shape[-2] * 5,
                    input_tensor.shape[-1] * 5,
                ),
                mode="bicubic",
                align_corners=False,
            ) * scale + offset
            bicubic_reference = v3.area_aggregate_to_reference(
                bicubic_5x, output_size
            )

        prediction = (
            prediction_reference[0, 0].cpu().numpy().astype(np.float32)
        )
        bicubic = (
            bicubic_reference[0, 0].cpu().numpy().astype(np.float32)
        )

        if prediction.shape != output_size or bicubic.shape != output_size:
            raise RuntimeError("Prediction/reference shape mismatch.")
        if not np.isfinite(prediction).all():
            raise RuntimeError("Non-finite v2 prediction.")
        if not np.isfinite(bicubic).all():
            raise RuntimeError("Non-finite bicubic prediction.")

        primary = arrays["reference_primary_candidate_mask"].astype(bool)
        sensitivity = arrays[
            "reference_sensitivity_candidate_mask"
        ].astype(bool)

        metadata = {
            "status": "completed",
            "dataset": manifest["dataset"],
            "reference_product": manifest["reference_product"],
            "pair": pair_name,
            "checkpoint_epoch": 30,
            "model": "integrated_cnn_swin_esrgan_v2",
            "device": str(device),
            "input_shape": list(x.shape),
            "native_model_output_shape": list(prediction_5x.shape[-2:]),
            "reference_grid_shape": list(output_size),
            "valid_input_pixels": int(xmask.sum()),
            "reference_dem_valid_pixels": int(reference_mask.sum()),
            "primary_candidate_pixels": int(primary.sum()),
            "sensitivity_candidate_pixels": int(sensitivity.sum()),
            "input_normalization": stats,
            "target_normalization": normalization["target"],
            "baseline_scale_train_only": scale,
            "baseline_offset_train_only": offset,
            "calibration": "UNVERIFIED_RAW_DN",
            "prediction_units": "normalized terrain-shape units",
            "reference_units": "metres relative to product datum",
            "reference_vertical_datum": "unresolved",
            "goodpixel_color_semantics": "not authoritatively decoded",
            "primary_and_sensitivity_masks_preserved_separately": True,
            "accuracy_metrics_calculated": False,
            "absolute_elevation_accuracy_claimed": False,
            "aggregation_operator": "separable pixel-footprint area overlap",
            "instrument_psf_modelled": False,
            "resampling_note": (
                "5x model output and 5x bicubic baseline both area-aggregated "
                "to the reference array shape using the same operator."
            ),
        }

        with tempfile.TemporaryDirectory(
            prefix=f".{pair_id}_",
            dir=OUTPUT,
        ) as temp_name:
            temp_dir = Path(temp_name)

            with (temp_dir / "predictions.npz").open("wb") as handle:
                np.savez_compressed(
                    handle,
                    integrated_v2=prediction,
                    mapped_bicubic=bicubic,
                    **arrays,
                )

            (temp_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2)
            )

            os.replace(temp_dir, pair_dir)

        completed += 1
        print(
            "Saved:",
            pair_dir,
            "| primary:",
            int(primary.sum()),
            "| sensitivity:",
            int(sensitivity.sum()),
            flush=True,
        )

    except Exception as exc:
        failed.append({
            "pair": pair_name,
            "error": repr(exc),
        })
        print("PAIR FAILED:", repr(exc), flush=True)

    atomic_json(
        OUTPUT / "batch_progress.json",
        {
            "total_pairs": EXPECTED_PAIRS,
            "completed_or_verified": completed,
            "already_completed_skipped": skipped,
            "failed_this_run": failed,
            "remaining": EXPECTED_PAIRS - completed,
        },
    )

summary = {
    **identity,
    "completed_or_verified": completed,
    "already_completed_skipped": skipped,
    "failed": failed,
    "remaining": EXPECTED_PAIRS - completed,
}

atomic_json(OUTPUT / "batch_summary.json", summary)

print("\n========== FINAL SUMMARY ==========")
print("Completed or verified:", completed)
print("Already completed and skipped:", skipped)
print("Failed:", len(failed))
print("Remaining:", EXPECTED_PAIRS - completed)
print("Output:", OUTPUT)
