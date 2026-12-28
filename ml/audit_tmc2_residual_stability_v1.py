from pathlib import Path
import csv
import importlib.util
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ------------------------------------------------------------
# Load the existing verified model implementations.
# ------------------------------------------------------------

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixed = load_module(
    "fixednorm_audit_source",
    Path(__file__).with_name(
        "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py"
    ),
)

swinir = load_module(
    "swinir_audit_source",
    Path(__file__).with_name(
        "train_tmc2_swinir_fixednorm_v1.py"
    ),
)

DATA = fixed.DATA
MODEL_ROOT = fixed.OUTPUT
SWINIR_ROOT = swinir.OUTPUT

OUTPUT = (
    Path.home()
    / "LunarAI-ML/reports/tmc2_residual_stability_audit_v1"
)

EXPECTED_HOLDOUT = {
    "aligned_001.npz", "aligned_002.npz", "aligned_011.npz",
    "aligned_017.npz", "aligned_024.npz", "aligned_026.npz",
    "aligned_032.npz", "aligned_042.npz", "aligned_044.npz",
}

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


def load_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise RuntimeError(
            f"Missing model_state_dict: {path}"
        )

    state = checkpoint["model_state_dict"]

    if "baseline_scale" not in state:
        raise RuntimeError(
            f"Missing baseline_scale: {path}"
        )

    if "baseline_offset" not in state:
        raise RuntimeError(
            f"Missing baseline_offset: {path}"
        )

    scale = float(state["baseline_scale"].item())
    offset = float(state["baseline_offset"].item())

    return checkpoint, scale, offset


def masked_metrics(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if values.size == 0:
        raise RuntimeError("No finite values for metric calculation.")

    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "rms": float(np.sqrt(np.mean(values ** 2))),
        "mae": float(np.mean(np.abs(values))),
        "p95_abs": float(np.percentile(np.abs(values), 95)),
        "p99_abs": float(np.percentile(np.abs(values), 99)),
        "max_abs": float(np.max(np.abs(values))),
    }


def error_metrics(prediction, target):
    difference = prediction - target
    return {
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {OUTPUT}"
        )

    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    if manifest.get("pair_count") != 51:
        raise RuntimeError("Expected 51 reference pairs.")

    if manifest.get("same_projected_footprint") is not True:
        raise RuntimeError("Projected footprint assertion failed.")

    if manifest.get("one_metre_ground_truth") is not False:
        raise RuntimeError("Unexpected 1m ground-truth declaration.")

    train_entries = []
    holdout_entries = []
    buffer_entries = []

    for entry in manifest["patches"]:
        row = entry["source_row"]

        if row in fixed.HOLDOUT_ROWS:
            holdout_entries.append(entry)
        elif row in fixed.BUFFER_ROWS:
            buffer_entries.append(entry)
        else:
            train_entries.append(entry)

    holdout_entries.sort(key=lambda entry: entry["file"])

    actual_holdout = {
        entry["file"] for entry in holdout_entries
    }

    if len(train_entries) != 36:
        raise RuntimeError("Expected 36 training patches.")

    if len(holdout_entries) != 9:
        raise RuntimeError("Expected 9 holdout patches.")

    if len(buffer_entries) != 6:
        raise RuntimeError("Expected 6 buffer patches.")

    if actual_holdout != EXPECTED_HOLDOUT:
        raise RuntimeError("Holdout filenames do not match expected split.")

    if len(manifest["patches"]) != 51:
        raise RuntimeError("Manifest patch count mismatch.")

    # Recompute normalization using training entries only.
    normalization = fixed.compute_training_normalization(
        train_entries
    )

    # Load the three existing final-epoch checkpoints.
    cnn_path = MODEL_ROOT / "cnn_only/epoch_30_model.pt"
    hybrid_path = MODEL_ROOT / "hybrid_cnn_swin/epoch_30_model.pt"
    swinir_path = SWINIR_ROOT / "swinir/epoch_30_model.pt"

    cnn_ckpt, cnn_scale, cnn_offset = load_checkpoint(cnn_path)
    hybrid_ckpt, hybrid_scale, hybrid_offset = load_checkpoint(hybrid_path)
    swinir_ckpt, swinir_scale, swinir_offset = load_checkpoint(swinir_path)

    mappings = [
        (cnn_scale, cnn_offset),
        (hybrid_scale, hybrid_offset),
        (swinir_scale, swinir_offset),
    ]

    reference_scale, reference_offset = mappings[0]

    for scale, offset in mappings[1:]:
        if not np.isclose(scale, reference_scale, rtol=0, atol=1e-12):
            raise RuntimeError("Checkpoint baseline scales differ.")
        if not np.isclose(offset, reference_offset, rtol=0, atol=1e-12):
            raise RuntimeError("Checkpoint baseline offsets differ.")

    # If normalization metadata is embedded in a checkpoint,
    # verify it against the training-only recomputation.
    for name, checkpoint in (
        ("cnn_only", cnn_ckpt),
        ("hybrid_cnn_swin", hybrid_ckpt),
        ("swinir", swinir_ckpt),
    ):
        stored = checkpoint.get("normalization")
        if stored is not None and stored != normalization:
            raise RuntimeError(
                f"{name} checkpoint normalization mismatch."
            )

    # Instantiate the original model classes.
    cnn = fixed.ControlledCNNOnly(
        reference_scale, reference_offset
    ).to(DEVICE)

    hybrid = fixed.ControlledHybrid(
        reference_scale, reference_offset
    ).to(DEVICE)

    transformer = swinir.SwinIRTerrainShape(
        reference_scale, reference_offset
    ).to(DEVICE)

    cnn.load_state_dict(cnn_ckpt["model_state_dict"])
    hybrid.load_state_dict(hybrid_ckpt["model_state_dict"])
    transformer.load_state_dict(swinir_ckpt["model_state_dict"])

    models = {
        "cnn_only": cnn,
        "hybrid_cnn_swin": hybrid,
        "swinir": transformer,
    }

    for model in models.values():
        model.eval()

    holdout_ds = fixed.FixedPairDataset(
        holdout_entries,
        normalization,
    )

    loader = DataLoader(
        holdout_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model_names = list(models.keys())

    patch_rows = []
    stability_rows = []

    aggregate = {
        name: {
            "residual": [],
            "baseline": [],
            "prediction": [],
            "error": [],
        }
        for name in model_names
    }

    aggregate_stability = {}

    print("Device:", DEVICE)
    print("Training patches used for normalization:", len(train_entries))
    print("Holdout patches:", len(holdout_entries))
    print("Buffer patches excluded:", len(buffer_entries))
    print("Baseline scale:", reference_scale)
    print("Baseline offset:", reference_offset)
    print("Calibration: UNVERIFIED_RAW_DN")
    print("Starting read-only residual audit...", flush=True)

    with torch.no_grad():
        for index, (x, y, mask) in enumerate(loader):
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            mask = mask.to(DEVICE).bool()

            if not torch.isfinite(x).all():
                raise RuntimeError("Non-finite normalized input.")

            if not torch.isfinite(y[mask]).all():
                raise RuntimeError("Non-finite eligible target.")

            baseline = (
                reference_scale
                * F.interpolate(
                    x,
                    size=y.shape[-2:],
                    mode="bicubic",
                    align_corners=False,
                )
                + reference_offset
            )

            predictions = {}

            for name, model in models.items():
                prediction = model(x, y.shape[-2:])

                if prediction.shape != y.shape:
                    raise RuntimeError(
                        f"{name}: prediction shape {prediction.shape} "
                        f"does not match target {y.shape}"
                    )

                if not torch.isfinite(prediction).all():
                    raise RuntimeError(
                        f"{name}: non-finite prediction."
                    )

                predictions[name] = prediction

            eligible = mask[0, 0].cpu().numpy()
            target_values = y[0, 0].cpu().numpy()[eligible]
            baseline_values = baseline[0, 0].cpu().numpy()[eligible]

            if eligible.sum() == 0:
                raise RuntimeError("Holdout patch has no eligible pixels.")

            filename = holdout_entries[index]["file"]
            source_row = holdout_entries[index]["source_row"]
            source_col = holdout_entries[index]["source_col"]

            for name, prediction in predictions.items():
                pred_values = (
                    prediction[0, 0].cpu().numpy()[eligible]
                )

                residual_values = pred_values - baseline_values
                errors = pred_values - target_values

                residual_stats = masked_metrics(residual_values)
                baseline_stats = masked_metrics(baseline_values)
                prediction_stats = masked_metrics(pred_values)
                error_stats = error_metrics(
                    pred_values, target_values
                )

                baseline_rms = baseline_stats["rms"]
                residual_ratio = (
                    residual_stats["rms"] / baseline_rms
                    if baseline_rms > 0 else None
                )

                patch_rows.append({
                    "file": filename,
                    "source_row": source_row,
                    "source_col": source_col,
                    "model": name,
                    "eligible_pixels": int(eligible.sum()),
                    "residual_mean": residual_stats["mean"],
                    "residual_std": residual_stats["std"],
                    "residual_rms": residual_stats["rms"],
                    "residual_mae": residual_stats["mae"],
                    "residual_p95_abs": residual_stats["p95_abs"],
                    "residual_p99_abs": residual_stats["p99_abs"],
                    "residual_max_abs": residual_stats["max_abs"],
                    "baseline_rms": baseline_rms,
                    "residual_to_baseline_rms_ratio": residual_ratio,
                    "prediction_rms": prediction_stats["rms"],
                    "target_error_mae": error_stats["mae"],
                    "target_error_rmse": error_stats["rmse"],
                })

                aggregate[name]["residual"].append(residual_values)
                aggregate[name]["baseline"].append(baseline_values)
                aggregate[name]["prediction"].append(pred_values)
                aggregate[name]["error"].append(errors)

            # Pairwise prediction stability on identical eligible pixels.
            for i, first in enumerate(model_names):
                for second in model_names[i + 1:]:
                    difference = (
                        predictions[first][0, 0].cpu().numpy()[eligible]
                        - predictions[second][0, 0].cpu().numpy()[eligible]
                    )

                    stats = masked_metrics(difference)

                    stability_rows.append({
                        "file": filename,
                        "model_a": first,
                        "model_b": second,
                        "eligible_pixels": stats["count"],
                        "difference_mae": stats["mae"],
                        "difference_rmse": stats["rms"],
                        "difference_p95_abs": stats["p95_abs"],
                        "difference_p99_abs": stats["p99_abs"],
                        "difference_max_abs": stats["max_abs"],
                    })

                    key = f"{first}_vs_{second}"
                    aggregate_stability.setdefault(key, []).append(
                        difference
                    )

            print(
                f"Audited {index + 1}/{len(holdout_entries)}: {filename}",
                flush=True,
            )

    # Aggregate metrics are pixel-weighted over all eligible holdout pixels.
    aggregate_report = {}

    for name in model_names:
        residual = np.concatenate(aggregate[name]["residual"])
        baseline = np.concatenate(aggregate[name]["baseline"])
        prediction = np.concatenate(aggregate[name]["prediction"])
        errors = np.concatenate(aggregate[name]["error"])

        residual_stats = masked_metrics(residual)
        baseline_stats = masked_metrics(baseline)
        prediction_stats = masked_metrics(prediction)
        error_stats = error_metrics(prediction, prediction - errors)

        aggregate_report[name] = {
            "eligible_pixels": residual_stats["count"],
            "residual": residual_stats,
            "baseline_rms": baseline_stats["rms"],
            "residual_to_baseline_rms_ratio": (
                residual_stats["rms"] / baseline_stats["rms"]
                if baseline_stats["rms"] > 0 else None
            ),
            "prediction_rms": prediction_stats["rms"],
            "target_error": error_stats,
        }

    stability_report = {}

    for key, arrays in aggregate_stability.items():
        stats = masked_metrics(np.concatenate(arrays))
        stability_report[key] = stats

    # Create output only after all evaluations pass.
    OUTPUT.mkdir(parents=True)

    patch_csv = OUTPUT / "patchwise_residual_metrics.csv"
    stability_csv = OUTPUT / "prediction_stability.csv"

    with patch_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(patch_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(patch_rows)

    with stability_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(stability_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(stability_rows)

    report = {
        "audit": "TMC-2 / BOOSTIMPCT1 fixed-normalization residual stability",
        "device": str(DEVICE),
        "checkpoint_policy": "Existing epoch 30 checkpoints; no retraining",
        "training_patch_count": len(train_entries),
        "holdout_patch_count": len(holdout_entries),
        "buffer_patch_count": len(buffer_entries),
        "holdout_files": sorted(actual_holdout),
        "eligible_pixel_count": int(
            sum(row["eligible_pixels"] for row in patch_rows
                if row["model"] == model_names[0])
        ),
        "baseline_mapping": {
            "scale": reference_scale,
            "offset": reference_offset,
            "meaning": "Training-only empirical mapping; not physical calibration",
        },
        "normalization": normalization,
        "calibration": "UNVERIFIED_RAW_DN",
        "metric_units": "Normalized terrain-shape units",
        "aggregate_models": aggregate_report,
        "pairwise_prediction_stability": stability_report,
        "limitations": [
            "One LROC BOOSTIMPCT1 reference site only.",
            "Nine-patch spatial holdout is within-site, not independent-site validation.",
            "Reference DTM is nominally 3 m, not 1 m ground truth.",
            "Residuals are measured relative to mapped bicubic baseline.",
            "Output-grid spacing does not establish true spatial resolution.",
            "Metrics are normalized terrain-shape units, not metres.",
            "TMC-2 vertical calibration remains UNVERIFIED_RAW_DN.",
        ],
    }

    (OUTPUT / "residual_summary.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\n========== RESIDUAL AUDIT SUMMARY ==========")

    for name, values in aggregate_report.items():
        print(
            f"{name:18s} "
            f"residual_RMS={values['residual']['rms']:.8f} "
            f"residual_p95={values['residual']['p95_abs']:.8f} "
            f"ratio={values['residual_to_baseline_rms_ratio']:.8f} "
            f"MAE={values['target_error']['mae']:.8f} "
            f"RMSE={values['target_error']['rmse']:.8f}"
        )

    print("\n========== PAIRWISE PREDICTION DIFFERENCES ==========")

    for name, values in stability_report.items():
        print(
            f"{name:38s} "
            f"MAE={values['mae']:.8f} "
            f"RMSE={values['rms']:.8f} "
            f"P95={values['p95_abs']:.8f}"
        )

    print("\nAUDIT COMPLETE")
    print("Report directory:", OUTPUT)
    print("JSON:", OUTPUT / "residual_summary.json")
    print("Patch metrics:", patch_csv)
    print("Prediction stability:", stability_csv)


if __name__ == "__main__":
    main()
