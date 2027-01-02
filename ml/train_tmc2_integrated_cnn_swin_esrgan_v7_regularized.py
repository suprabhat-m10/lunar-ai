from pathlib import Path
import os
import importlib.util
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path.home() / "LunarAI-ML"
DATA = ROOT / "data/tmc2_ifpasp_multisite_v1"
OUTPUT = ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v7_regularized"

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "integrated_v2",
    HERE / "train_tmc2_integrated_cnn_swin_esrgan_v2.py",
)
v2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v2)

SEED = 20261230
EPOCHS = 40
LR = 1e-5
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 6
MIN_DELTA = 1e-6
UPSCALE = 5
RESIDUAL_REGULARIZATION_WEIGHT = 0.05

PRIMARY_PRODUCT = "NAC_IFPASP_11981N234542_1"
SECONDARY_PRODUCTS = {
    "NAC_IFPASP_11987N234559_1",
    "NAC_IFPASP_11994N234579_1",
}
HOLDOUT_PRODUCT = "NAC_IFPASP_12132N234124_1"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_pair(entry):
    path = DATA / entry["file"]
    with np.load(path, allow_pickle=False) as z:
        x = z["input_raw_dn_5m"].astype(np.float32)
        xm = z["input_valid_mask_5m"].astype(bool)

        y = z["reference_elevation"].astype(np.float32)
        dem = z["reference_dem_valid_mask"].astype(bool)
        coverage = z["reference_goodpixel_coverage_mask"].astype(bool)
        support = z["reference_input_support_mask"].astype(bool)
        primary = z["reference_primary_candidate_mask"].astype(bool)

    xm &= np.isfinite(x)
    mask = primary & dem & coverage & support & np.isfinite(y)

    if x.shape != xm.shape or y.shape != mask.shape:
        raise RuntimeError(f"Mask/array shape mismatch: {entry['file']}")
    if xm.sum() < 1000 or mask.sum() < 1000:
        raise RuntimeError(f"Insufficient valid pixels: {entry['file']}")

    return x, xm, y, mask


def compute_normalization(entries):
    stats = {}
    for name, index in (("input", 0), ("target", 2)):
        count = 0
        total = 0.0
        squares = 0.0

        for entry in entries:
            x, xm, y, ym = load_pair(entry)
            values = x[xm] if index == 0 else y[ym]
            count += values.size
            total += float(values.sum(dtype=np.float64))
            squares += float(np.square(values, dtype=np.float64).sum())

        if count < 1000:
            raise RuntimeError(f"Insufficient {name} pixels.")

        mean = total / count
        std = max(0.0, squares / count - mean * mean) ** 0.5
        if not np.isfinite(mean) or not np.isfinite(std) or std < 1e-8:
            raise RuntimeError(f"Invalid {name} normalization.")

        stats[name] = {
            "count": int(count),
            "mean": float(mean),
            "std": float(std),
        }

    stats["statistics_scope"] = "78 primary training patches only"
    stats["calibration"] = "UNVERIFIED_RAW_DN"
    return stats


def prepare_pair(entry, normalization):
    x, xm, y, mask = load_pair(entry)

    xs = normalization["input"]
    ys = normalization["target"]

    x = (x - xs["mean"]) / xs["std"]
    y = (y - ys["mean"]) / ys["std"]

    x[~xm] = 0.0
    y[~mask] = 0.0

    return (
        torch.from_numpy(x[None, None].copy()),
        torch.from_numpy(y[None, None].copy()),
        torch.from_numpy(mask[None, None].astype(np.float32)),
    )


def area_overlap_matrix(source_count, target_count, device, dtype):
    source_edges = np.linspace(0.0, 1.0, source_count + 1)
    target_edges = np.linspace(0.0, 1.0, target_count + 1)

    left = np.maximum(
        target_edges[:-1, None], source_edges[None, :-1]
    )
    right = np.minimum(
        target_edges[1:, None], source_edges[None, 1:]
    )

    overlap = np.maximum(right - left, 0.0)
    weights = overlap / np.diff(target_edges)[:, None]

    return torch.as_tensor(weights, device=device, dtype=dtype)


def area_aggregate(prediction, target_shape):
    _, _, sh, sw = prediction.shape
    th, tw = target_shape

    wy = area_overlap_matrix(sh, th, prediction.device, prediction.dtype)
    wx = area_overlap_matrix(sw, tw, prediction.device, prediction.dtype)

    rows = torch.einsum("oh,bchw->bcow", wy, prediction)
    return torch.einsum("pw,bcow->bcop", wx, rows)


def train_loss(
    prediction_5x, target, mask, input_native, baseline_scale, baseline_offset
):
    prediction = area_aggregate(prediction_5x, target.shape[-2:])
    valid = mask * torch.isfinite(target).float()

    denominator = valid.sum().clamp_min(1.0)
    mse = ((prediction - target).square() * valid).sum() / denominator

    baseline = F.interpolate(
        input_native,
        size=prediction_5x.shape[-2:],
        mode="bicubic",
        align_corners=False,
    )
    baseline = baseline * baseline_scale + baseline_offset
    residual = prediction_5x - baseline

    highres_valid = F.interpolate(
        valid,
        size=residual.shape[-2:],
        mode="nearest",
    )
    residual_denominator = highres_valid.sum().clamp_min(1.0)
    residual_penalty = (
        residual.square() * highres_valid
    ).sum() / residual_denominator

    total = mse + RESIDUAL_REGULARIZATION_WEIGHT * residual_penalty

    return total, {
        "mse": float(mse.detach()),
        "residual_penalty": float(residual_penalty.detach()),
    }


@torch.no_grad()
def fit_baseline_mapping(entries, normalization, device):
    n = 0
    sx = sy = sxx = sxy = 0.0

    for entry in entries:
        x, y, mask = prepare_pair(entry, normalization)
        x, y, mask = x.to(device), y.to(device), mask.to(device)

        bicubic = F.interpolate(
            x,
            size=(x.shape[-2] * UPSCALE, x.shape[-1] * UPSCALE),
            mode="bicubic",
            align_corners=False,
        )
        mapped = area_aggregate(bicubic, y.shape[-2:])
        valid = mask.bool()

        # MPS does not support float64; transfer selected samples
        # to CPU before high-precision statistical accumulation.
        xv = mapped[valid].detach().cpu().double()
        yv = y[valid].detach().cpu().double()

        n += xv.numel()
        sx += xv.sum().item()
        sy += yv.sum().item()
        sxx += (xv * xv).sum().item()
        sxy += (xv * yv).sum().item()

    denominator = n * sxx - sx * sx
    if n < 1000 or abs(denominator) < 1e-12:
        raise RuntimeError("Training-only baseline fit is degenerate.")

    scale = (n * sxy - sx * sy) / denominator
    offset = (sy - scale * sx) / n

    if not np.isfinite(scale) or not np.isfinite(offset):
        raise RuntimeError("Invalid baseline mapping.")

    return float(scale), float(offset), int(n)


@torch.no_grad()
def evaluate(model, entries, normalization, device):
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    valid_count = 0

    for entry in entries:
        x, y, mask = prepare_pair(entry, normalization)
        x, y, mask = x.to(device), y.to(device), mask.to(device)

        prediction = model(x)
        prediction = area_aggregate(prediction, y.shape[-2:])
        valid = mask.bool() & torch.isfinite(y)

        error = prediction[valid] - y[valid]
        squared_error += error.square().sum().item()
        absolute_error += error.abs().sum().item()
        valid_count += error.numel()

    if valid_count == 0:
        raise RuntimeError("Validation produced no eligible pixels.")

    return {
        "rmse_normalized": float((squared_error / valid_count) ** 0.5),
        "mae_normalized": float(absolute_error / valid_count),
        "valid_pixels": int(valid_count),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

    seed_all(SEED)

    manifest = json.loads((DATA / "manifest.json").read_text())

    if manifest.get("dataset") != "TMC2_IFPASP_MULTISITE_V1":
        raise RuntimeError("Unexpected dataset identifier.")
    if manifest.get("pair_count") != 124:
        raise RuntimeError("Expected 124 dataset records.")
    if manifest.get("source_calibration") != "UNVERIFIED_RAW_DN":
        raise RuntimeError("Unexpected source calibration declaration.")
    if manifest.get("one_metre_ground_truth") is not False:
        raise RuntimeError("Unexpected 1m ground-truth declaration.")

    train_entries = [
        e for e in manifest["patches"]
        if e["split"] == "train" and e["product"] == PRIMARY_PRODUCT
    ]
    validation_entries = [
        e for e in manifest["patches"]
        if e["split"] == "validation_spatial_band"
        and e["product"] == PRIMARY_PRODUCT
    ]

    if len(train_entries) != 78 or len(validation_entries) != 20:
        raise RuntimeError(
            f"Unexpected primary split: {len(train_entries)} train, "
            f"{len(validation_entries)} validation."
        )

    if any(e["product"] != PRIMARY_PRODUCT for e in train_entries + validation_entries):
        raise RuntimeError("Mixed reference products in primary experiment.")

    # Only inspect manifest metadata for excluded groups.
    holdout_entries = [
        e for e in manifest["patches"]
        if e["split"] == "test_cluster_holdout_retrospective"
    ]
    secondary_entries = [
        e for e in manifest["patches"]
        if e["product"] in SECONDARY_PRODUCTS
    ]

    if len(holdout_entries) != 12:
        raise RuntimeError("Expected 12 retrospective holdout records.")
    if any(e["product"] != HOLDOUT_PRODUCT for e in holdout_entries):
        raise RuntimeError("Unexpected retrospective holdout product.")

    normalization = compute_normalization(train_entries)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    scale, offset, fit_pixels = fit_baseline_mapping(
        train_entries, normalization, device
    )

    model = v2.IntegratedTerrainSRv2(scale, offset).to(device)

    print("Device:", device)
    print("Primary product:", PRIMARY_PRODUCT)
    print("Training / validation:", len(train_entries), "/", len(validation_entries))
    print("Secondary product records excluded:", len(secondary_entries))
    print("Retrospective holdout records:", len(holdout_entries))
    print("Training-only mapping pixels:", fit_pixels)
    print("Normalized bicubic mapping:", scale, offset)
    print("Calibration: UNVERIFIED_RAW_DN")
    print("Reference operator: projected pixel-footprint area overlap")
    print("Instrument PSF: not modelled")
    print("Holdout archives will not be opened.")

    # Forward/backward preflight on one training sample.
    x, y, mask = prepare_pair(train_entries[0], normalization)
    x, y, mask = x.to(device), y.to(device), mask.to(device)

    model.train()
    prediction = model(x)
    loss, parts = train_loss(
        prediction, y, mask, x, model.scale, model.offset
    )

    if prediction.shape[-2:] != (x.shape[-2] * 5, x.shape[-1] * 5):
        raise RuntimeError("Model output is not 5x.")
    if not torch.isfinite(prediction).all() or not torch.isfinite(loss):
        raise RuntimeError("Non-finite preflight result.")

    loss.backward()
    if not any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    ):
        raise RuntimeError("Gradient preflight failed.")

    print("\nV7 FORWARD/BACKWARD PREFLIGHT PASS")
    print("Input:", tuple(x.shape))
    print("Estimated grid:", tuple(prediction.shape))
    print("Reference grid:", tuple(y.shape))
    print("Preflight loss:", float(loss.detach()))
    print("Components:", parts)

    model.zero_grad(set_to_none=True)
    del x, y, mask, prediction, loss

    if os.environ.get("V7_PREFLIGHT_ONLY") == "1":
        print("V7 PREFLIGHT-ONLY MODE: exiting before output creation or training.")
        return

    OUTPUT.mkdir(parents=True)
    (OUTPUT / "normalization.json").write_text(
        json.dumps(normalization, indent=2)
    )

    split_report = {
        "training_count": len(train_entries),
        "validation_count": len(validation_entries),
        "training_product": PRIMARY_PRODUCT,
        "validation_product": PRIMARY_PRODUCT,
        "secondary_products_excluded": sorted(SECONDARY_PRODUCTS),
        "retrospective_holdout_count": len(holdout_entries),
        "retrospective_holdout_opened": False,
        "buffer_excluded": True,
        "calibration": "UNVERIFIED_RAW_DN",
        "one_metre_ground_truth": False,
        "reference_vertical_datum": "product-specific details unresolved",
        "reference_encoding": "GDAL Int16 / PDS unsigned declaration conflict unresolved",
    }
    (OUTPUT / "spatial_split.json").write_text(
        json.dumps(split_report, indent=2)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        threshold=1e-5,
        threshold_mode="abs",
        min_lr=1e-7,
    )

    start = time.time()

    # Evaluate the initial zero-residual model: mapped bicubic baseline.
    baseline_validation = evaluate(
        model, validation_entries, normalization, device
    )

    best_validation = baseline_validation["rmse_normalized"]
    best_epoch = 0
    epochs_without_improvement = 0

    baseline_checkpoint = {
        "epoch": 0,
        "checkpoint_role": "initial_mapped_bicubic_baseline",
        "experiment": "V7_residual_regularization",
        "loss_definition": "masked_area_MSE + lambda * masked_highres_residual_MSE",
        "residual_regularization_weight": RESIDUAL_REGULARIZATION_WEIGHT,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "normalization": normalization,
        "baseline_mapping": {
            "scale": scale,
            "offset": offset,
            "fit_pixels": fit_pixels,
        },
        "spatial_split": split_report,
        "validation": baseline_validation,
        "calibration": "UNVERIFIED_RAW_DN",
        "output_grid": "5x estimated grid",
        "one_metre_ground_truth": False,
        "reference_operator": "separable projected pixel-footprint area overlap",
        "instrument_psf_modelled": False,
        "uncertainty_head": False,
    }

    torch.save(baseline_checkpoint, OUTPUT / "epoch_00_model.pt")
    torch.save(baseline_checkpoint, OUTPUT / "best_validation_model.pt")

    history = [{
        "epoch": 0,
        "checkpoint_role": "initial_mapped_bicubic_baseline",
        "mean_training_loss": None,
        "validation": baseline_validation,
        "learning_rate": LR,
        "elapsed_minutes": 0.0,
    }]

    (OUTPUT / "training_history.json").write_text(
        json.dumps(history, indent=2)
    )

    print(
        f"Initial mapped-bicubic baseline | "
        f"val_RMSE={best_validation:.6f} | "
        f"val_MAE={baseline_validation['mae_normalized']:.6f}",
        flush=True,
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(train_entries)))
        random.Random(SEED + epoch).shuffle(order)

        epoch_losses = []
        component_values = {
            "mse": [],
            "residual_penalty": [],
        }

        for step, index in enumerate(order, 1):
            x, y, mask = prepare_pair(train_entries[index], normalization)
            x, y, mask = x.to(device), y.to(device), mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss, parts = train_loss(
                prediction, y, mask, x, model.scale, model.offset
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}, step {step}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(float(loss.detach()))
            for key in component_values:
                component_values[key].append(parts[key])

            del x, y, mask, prediction, loss

        validation = evaluate(
            model, validation_entries, normalization, device
        )
        scheduler.step(validation["rmse_normalized"])

        row = {
            "epoch": epoch,
            "mean_training_loss": float(np.mean(epoch_losses)),
            "validation": validation,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_minutes": (time.time() - start) / 60.0,
        }
        for key, values in component_values.items():
            row[key] = float(np.mean(values))

        history.append(row)
        (OUTPUT / "training_history.json").write_text(
            json.dumps(history, indent=2)
        )

        checkpoint = {
            "epoch": epoch,
            "experiment": "V7_residual_regularization",
            "loss_definition": "masked_area_MSE + lambda * masked_highres_residual_MSE",
            "residual_regularization_weight": RESIDUAL_REGULARIZATION_WEIGHT,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "normalization": normalization,
            "baseline_mapping": {
                "scale": scale,
                "offset": offset,
                "fit_pixels": fit_pixels,
            },
            "spatial_split": split_report,
            "validation": validation,
            "calibration": "UNVERIFIED_RAW_DN",
            "output_grid": "5x estimated grid",
            "one_metre_ground_truth": False,
            "reference_operator": "separable projected pixel-footprint area overlap",
            "instrument_psf_modelled": False,
            "uncertainty_head": False,
        }

        torch.save(checkpoint, OUTPUT / f"epoch_{epoch:02d}_model.pt")

        current_rmse = validation["rmse_normalized"]
        previous_best = best_validation

        if current_rmse < best_validation:
            best_validation = current_rmse
            best_epoch = epoch
            checkpoint["checkpoint_role"] = "best_validation_model"
            torch.save(checkpoint, OUTPUT / "best_validation_model.pt")

        if current_rmse < previous_best - MIN_DELTA:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train={row['mean_training_loss']:.6f} | "
            f"val_RMSE={current_rmse:.6f} | "
            f"best_RMSE={best_validation:.6f} (epoch {best_epoch}) | "
            f"patience={epochs_without_improvement}/{EARLY_STOPPING_PATIENCE} | "
            f"elapsed={row['elapsed_minutes']:.1f} min",
            flush=True,
        )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping at epoch {epoch}: "
                f"no meaningful validation RMSE improvement for "
                f"{EARLY_STOPPING_PATIENCE} consecutive epochs.",
                flush=True,
            )
            break

    print("\nV7 REGULARIZED TRAINING COMPLETE")
    print("Training epochs completed:", len(history) - 1)
    print("Best validation RMSE:", best_validation)
    print("Best epoch:", best_epoch)
    print("Checkpoint directory:", OUTPUT)
    print("Retrospective holdout was not opened or used for selection.")


if __name__ == "__main__":
    main()
