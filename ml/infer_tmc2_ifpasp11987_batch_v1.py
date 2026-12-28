from pathlib import Path
import importlib.util
import json
import os
import tempfile
import traceback

import numpy as np
import torch

ROOT = Path.home() / "LunarAI-ML"
ML = Path.home() / "LUNAR AI/ml"

DATA = ROOT / "data/tmc2_ifpasp11987_geospatial_pairs_v3"
MANIFEST = DATA / "manifest.json"

SEED_ROOT = ROOT / "models/tmc2_multiseed_v1/seed_20261228"

OUTPUT = ROOT / "reports/tmc2_ifpasp11987_batch_inference_v1"

EXPECTED_PAIRS = 107
SEED = 20261228

REQUIRED_ARRAYS = [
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
        raise RuntimeError(
            f"Incomplete existing pair directory: {pair_dir}"
        )

    metadata = json.loads(metadata_path.read_text())

    if metadata.get("status") != "completed":
        raise RuntimeError(f"Invalid completion status: {pair_dir}")

    if metadata.get("pair") != entry["file"]:
        raise RuntimeError(f"Pair metadata mismatch: {pair_dir}")

    with np.load(archive) as z:
        for name in ("cnn_only", "hybrid_cnn_swin", "swinir"):
            if name not in z.files:
                raise RuntimeError(f"{entry['file']}: missing {name}")

            a = z[name]

            if a.shape != tuple(entry["reference_shape"]):
                raise RuntimeError(
                    f"{entry['file']}: {name} shape mismatch"
                )

            if not np.isfinite(a).all():
                raise RuntimeError(
                    f"{entry['file']}: non-finite saved prediction"
                )

    return True


print("========== IMPORT MODEL DEFINITIONS ==========")

fixed = load_module(
    "lunar_batch_fixednorm",
    ML / "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py",
)

swinir_module = load_module(
    "lunar_batch_swinir",
    ML / "train_tmc2_swinir_fixednorm_v1.py",
)

print("Model definitions imported.")

print("\n========== VERIFY DATASET ==========")

manifest = json.loads(MANIFEST.read_text())

if manifest["pair_count"] != EXPECTED_PAIRS:
    raise RuntimeError("Unexpected pair count.")

if manifest["reference"]["vertical_datum_details"] != "unresolved":
    raise RuntimeError("Unexpected vertical datum metadata.")

entries = sorted(
    manifest["patches"],
    key=lambda item: item["file"],
)

if len(entries) != EXPECTED_PAIRS:
    raise RuntimeError("Manifest patch count mismatch.")

names = [entry["file"] for entry in entries]

if len(set(names)) != EXPECTED_PAIRS:
    raise RuntimeError("Duplicate pair filenames.")

print("Reference product:", manifest["reference_product"])
print("Pairs:", len(entries))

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
        path,
        map_location=device,
        weights_only=False,
    )

normalization = checkpoints["cnn_only"]["normalization"]
scale = checkpoints["cnn_only"]["baseline_scale_train_only"]
offset = checkpoints["cnn_only"]["baseline_offset_train_only"]

for name, ck in checkpoints.items():
    if ck["epoch"] != 30:
        raise RuntimeError(f"{name}: unexpected epoch.")

    if ck["normalization"] != normalization:
        raise RuntimeError(f"{name}: normalization mismatch.")

    if ck["baseline_scale_train_only"] != scale:
        raise RuntimeError(f"{name}: baseline scale mismatch.")

    if ck["baseline_offset_train_only"] != offset:
        raise RuntimeError(f"{name}: baseline offset mismatch.")

    if ck["calibration"] != "UNVERIFIED_RAW_DN":
        raise RuntimeError(f"{name}: calibration mismatch.")

if normalization["statistics_scope"] != "36 training patches only":
    raise RuntimeError("Unexpected normalization scope.")

print("All checkpoint metadata matches.")
print("Training input mean:", normalization["input"]["mean"])
print("Training input std:", normalization["input"]["std"])

print("\n========== CONSTRUCT MODELS ==========")

models = {
    "cnn_only": fixed.ControlledCNNOnly(scale, offset),
    "hybrid_cnn_swin": fixed.ControlledHybrid(scale, offset),
    "swinir": swinir_module.SwinIRTerrainShape(scale, offset),
}

for name, model in models.items():
    model.load_state_dict(
        checkpoints[name]["model_state_dict"],
        strict=True,
    )
    model.to(device)
    model.eval()

    print(
        name,
        "loaded; parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

del checkpoints

print("\n========== INITIALIZE RESTARTABLE OUTPUT ==========")

OUTPUT.mkdir(parents=True, exist_ok=True)

batch_identity = {
    "dataset": manifest["dataset"],
    "reference_product": manifest["reference_product"],
    "pair_count": EXPECTED_PAIRS,
    "seed": SEED,
    "checkpoint_epoch": 30,
    "models": list(models.keys()),
    "prediction_units": "normalized terrain-shape units",
    "reference_vertical_datum": "unresolved",
    "accuracy_metrics_calculated": False,
    "absolute_elevation_accuracy_claimed": False,
}

identity_path = OUTPUT / "batch_manifest.json"

if identity_path.exists():
    existing = json.loads(identity_path.read_text())

    if existing != batch_identity:
        raise RuntimeError(
            "Existing batch output belongs to a different configuration."
        )
else:
    if any(OUTPUT.iterdir()):
        raise RuntimeError(
            "Output directory is nonempty but has no batch manifest. "
            "Inspect it before proceeding."
        )

    atomic_json(identity_path, batch_identity)

completed = 0
failed = []
skipped = 0

print("\n========== BATCH INFERENCE ==========")

for index, entry in enumerate(entries, start=1):
    pair_name = entry["file"]
    pair_path = DATA / pair_name
    pair_id = pair_name.removesuffix(".npz")
    pair_dir = OUTPUT / pair_id

    print(f"\n[{index}/{EXPECTED_PAIRS}] {pair_name}", flush=True)

    if pair_dir.exists():
        verify_completed(pair_dir, entry)
        skipped += 1
        completed += 1
        print("Already completed and verified; skipping.")
        continue

    try:
        if not pair_path.is_file():
            raise FileNotFoundError(pair_path)

        with np.load(pair_path) as z:
            missing = [
                key for key in REQUIRED_ARRAYS
                if key not in z.files
            ]

            if missing:
                raise RuntimeError(
                    f"Missing arrays: {missing}"
                )

            arrays = {
                key: z[key].copy()
                for key in REQUIRED_ARRAYS
            }

        x = arrays["input_raw_dn_5m"].astype(np.float32)
        xmask = arrays["input_valid_mask_5m"].astype(bool)

        reference = arrays["reference_elevation_m"].astype(
            np.float32
        )
        reference_mask = arrays[
            "reference_dem_valid_mask"
        ].astype(bool)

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

        # Input-grid masks must match the input raster.
        if arrays["input_valid_mask_5m"].shape != x.shape:
            raise RuntimeError("Input validity mask shape mismatch.")

        # Reference-grid masks must match the reference raster.
        for key, array in arrays.items():
            if key.startswith("reference_") and "mask" in key:
                if array.shape != reference.shape:
                    raise RuntimeError(
                        f"{key}: reference mask shape mismatch."
                    )

        if not xmask.any():
            raise RuntimeError("No valid input pixels.")

        if not reference_mask.any():
            raise RuntimeError("No valid reference pixels.")

        if not np.isfinite(x[xmask]).all():
            raise RuntimeError("Non-finite valid input values.")

        if not np.isfinite(reference[reference_mask]).all():
            raise RuntimeError("Non-finite valid reference elevations.")

        stats = normalization["input"]

        x_normalized = (
            x - stats["mean"]
        ) / stats["std"]

        x_normalized[~xmask] = 0.0

        input_tensor = torch.from_numpy(
            x_normalized[None, None].copy()
        ).to(device)

        predictions = {}

        with torch.inference_mode():
            for name, model in models.items():
                prediction = model(input_tensor, output_size)

                result = (
                    prediction.detach()
                    .cpu()
                    .numpy()[0, 0]
                    .astype(np.float32)
                )

                if result.shape != output_size:
                    raise RuntimeError(
                        f"{name}: output shape mismatch."
                    )

                if not np.isfinite(result).all():
                    raise RuntimeError(
                        f"{name}: non-finite prediction."
                    )

                predictions[name] = result

        metadata = {
            "status": "completed",
            "dataset": manifest["dataset"],
            "reference_product": manifest["reference_product"],
            "pair": pair_name,
            "seed": SEED,
            "checkpoint_epoch": 30,
            "device": str(device),
            "models": list(models.keys()),
            "input_shape": list(x.shape),
            "output_shape": list(output_size),
            "valid_input_pixels": int(xmask.sum()),
            "reference_dem_valid_pixels": int(reference_mask.sum()),
            "primary_candidate_pixels": int(
                arrays["reference_primary_candidate_mask"].sum()
            ),
            "sensitivity_candidate_pixels": int(
                arrays["reference_sensitivity_candidate_mask"].sum()
            ),
            "input_normalization": normalization["input"],
            "target_normalization": normalization["target"],
            "baseline_scale_train_only": scale,
            "baseline_offset_train_only": offset,
            "input_calibration": "UNVERIFIED_RAW_DN",
            "prediction_units": "normalized terrain-shape units",
            "reference_units": "metres relative to product datum",
            "reference_vertical_datum": "unresolved",
            "goodpixel_color_semantics": "not authoritatively decoded",
            "primary_and_sensitivity_masks_preserved_separately": True,
            "accuracy_metrics_calculated": False,
            "absolute_elevation_accuracy_claimed": False,
        }

        # Stage both files in a temporary directory, then publish
        # the complete pair directory in one rename.
        with tempfile.TemporaryDirectory(
            prefix=f".{pair_id}_",
            dir=OUTPUT,
        ) as temp_name:

            temp_dir = Path(temp_name)

            archive_path = temp_dir / "predictions.npz"

            with archive_path.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    **predictions,
                    input_valid_mask_5m=arrays["input_valid_mask_5m"],
                    reference_elevation_m=arrays["reference_elevation_m"],
                    reference_dem_valid_mask=arrays["reference_dem_valid_mask"],
                    reference_goodpixel_rgb=arrays["reference_goodpixel_rgb"],
                    reference_goodpixel_coverage_mask=arrays[
                        "reference_goodpixel_coverage_mask"
                    ],
                    reference_goodpixel_gray_mask=arrays[
                        "reference_goodpixel_gray_mask"
                    ],
                    reference_goodpixel_red_mask=arrays[
                        "reference_goodpixel_red_mask"
                    ],
                    reference_goodpixel_black_mask=arrays[
                        "reference_goodpixel_black_mask"
                    ],
                    reference_goodpixel_unknown_mask=arrays[
                        "reference_goodpixel_unknown_mask"
                    ],
                    reference_shade_band2=arrays["reference_shade_band2"],
                    reference_shade_band2_255_mask=arrays[
                        "reference_shade_band2_255_mask"
                    ],
                    reference_shade_band2_zero_mask=arrays[
                        "reference_shade_band2_zero_mask"
                    ],
                    reference_input_support_mask=arrays[
                        "reference_input_support_mask"
                    ],
                    reference_primary_candidate_mask=arrays[
                        "reference_primary_candidate_mask"
                    ],
                    reference_sensitivity_candidate_mask=arrays[
                        "reference_sensitivity_candidate_mask"
                    ],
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
            metadata["primary_candidate_pixels"],
            "| sensitivity:",
            metadata["sensitivity_candidate_pixels"],
            flush=True,
        )

    except Exception as exc:
        failed.append({
            "pair": pair_name,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        })

        print("PAIR FAILED:", repr(exc), flush=True)

    atomic_json(
        OUTPUT / "batch_progress.json",
        {
            "dataset": manifest["dataset"],
            "total_pairs": EXPECTED_PAIRS,
            "completed_or_verified": completed,
            "newly_skipped_completed": skipped,
            "failed_this_run": failed,
            "remaining": EXPECTED_PAIRS - completed,
        },
    )

print("\n========== FINAL BATCH SUMMARY ==========")

summary = {
    "dataset": manifest["dataset"],
    "reference_product": manifest["reference_product"],
    "total_pairs": EXPECTED_PAIRS,
    "completed_or_verified": completed,
    "already_completed_skipped": skipped,
    "failed_this_run": failed,
    "remaining": EXPECTED_PAIRS - completed,
    "models": list(models.keys()),
    "seed": SEED,
    "checkpoint_epoch": 30,
    "device": str(device),
    "prediction_units": "normalized terrain-shape units",
    "reference_vertical_datum": "unresolved",
    "accuracy_metrics_calculated": False,
    "absolute_elevation_accuracy_claimed": False,
}

atomic_json(OUTPUT / "batch_summary.json", summary)

print(json.dumps(summary, indent=2))

if completed == EXPECTED_PAIRS and not failed:
    print("\nBATCH INFERENCE COMPLETE")
else:
    print("\nBATCH INFERENCE INCOMPLETE — inspect failures before retrying.")
