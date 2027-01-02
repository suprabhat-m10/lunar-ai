from pathlib import Path
import json
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import train_tmc2_integrated_cnn_swin_esrgan_v2 as v2


DATA = v2.DATA
OUTPUT = (
    Path.home()
    / "LunarAI-ML/models/tmc2_integrated_cnn_swin_esrgan_v4_training"
)

SEED = 20261232
EPOCHS = 45
LR = 1e-4
WEIGHT_DECAY = 1e-4
GRADIENT_WEIGHT = 0.10
CURVATURE_WEIGHT = 0.02

HOLDOUT_ROWS = v2.HOLDOUT_ROWS
BUFFER_ROWS = v2.BUFFER_ROWS
EXPECTED_HOLDOUT = v2.EXPECTED_HOLDOUT
EXPECTED_BUFFER = v2.EXPECTED_BUFFER


class GeospatialPairDataset(Dataset):
    """Preserves the v2 normalization while validating pair geometry."""

    def __init__(self, entries, normalization):
        self.entries = entries
        self.dataset = v2.fixed.FixedPairDataset(
            entries, normalization
        )

        for entry in entries:
            path = DATA / entry["file"]
            with np.load(path, allow_pickle=False) as pair:
                bounds = pair["common_projected_bounds"]
                input_shape = tuple(
                    pair["input_shape_5m"].astype(int)
                )
                reference_shape = tuple(
                    pair["reference_shape_3m"].astype(int)
                )

                if bounds.shape != (4,) or not np.isfinite(bounds).all():
                    raise RuntimeError(
                        f"Invalid projected bounds: {entry['file']}"
                    )

                xmin, ymin, xmax, ymax = bounds
                if not (xmax > xmin and ymax > ymin):
                    raise RuntimeError(
                        f"Invalid footprint extent: {entry['file']}"
                    )

                if tuple(pair["input_raw_dn_5m"].shape) != input_shape:
                    raise RuntimeError(
                        f"Input shape metadata mismatch: {entry['file']}"
                    )

                if tuple(pair["reference_elevation_3m"].shape) != reference_shape:
                    raise RuntimeError(
                        f"Reference shape metadata mismatch: {entry['file']}"
                    )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]


def area_overlap_matrix(source_count, target_count, device, dtype):
    """
    Matrix of 1D source/target pixel overlaps.
    Each target row is normalized by its target pixel width.
    Both grids cover the same projected footprint.
    """
    source_edges = np.linspace(0.0, 1.0, source_count + 1)
    target_edges = np.linspace(0.0, 1.0, target_count + 1)

    left = np.maximum(
        target_edges[:-1, None],
        source_edges[None, :-1],
    )
    right = np.minimum(
        target_edges[1:, None],
        source_edges[None, 1:],
    )

    overlap = np.maximum(right - left, 0.0)
    target_width = np.diff(target_edges)[:, None]
    weights = overlap / target_width

    return torch.as_tensor(
        weights, device=device, dtype=dtype
    )


def area_aggregate_to_reference(prediction, target_shape):
    """
    Area-average the 5x estimated grid over reference pixel footprints.
    This is a geometric pixel-area operator, not an instrument PSF model.
    """
    _, _, source_h, source_w = prediction.shape
    target_h, target_w = target_shape

    wy = area_overlap_matrix(
        source_h, target_h, prediction.device, prediction.dtype
    )
    wx = area_overlap_matrix(
        source_w, target_w, prediction.device, prediction.dtype
    )

    # Aggregate rows, then columns.
    row_aggregated = torch.einsum(
        "oh,bchw->bcow", wy, prediction
    )
    result = torch.einsum(
        "pw,bcow->bcop", wx, row_aggregated
    )

    return result



def train_loss(prediction_5x, target_3m, mask_3m):
    pred = area_aggregate_to_reference(
        prediction_5x, target_3m.shape[-2:]
    )
    valid = mask_3m * torch.isfinite(target_3m).float()

    reference = v2.masked_charbonnier(pred, target_3m, valid)
    terrain = v2.gradient_loss(pred, target_3m, valid)

    px = pred[..., 2:] - 2 * pred[..., 1:-1] + pred[..., :-2]
    tx = target_3m[..., 2:] - 2 * target_3m[..., 1:-1] + target_3m[..., :-2]
    mx = valid[..., 2:] * valid[..., 1:-1] * valid[..., :-2]

    py = pred[..., 2:, :] - 2 * pred[..., 1:-1, :] + pred[..., :-2, :]
    ty = target_3m[..., 2:, :] - 2 * target_3m[..., 1:-1, :] + target_3m[..., :-2, :]
    my = valid[..., 2:, :] * valid[..., 1:-1, :] * valid[..., :-2, :]

    curvature = 0.5 * (
        v2.masked_charbonnier(px, tx, mx)
        + v2.masked_charbonnier(py, ty, my)
    )

    total = (
        reference
        + GRADIENT_WEIGHT * terrain
        + CURVATURE_WEIGHT * curvature
    )

    return total, {
        "reference_charbonnier": float(reference.detach()),
        "terrain_gradient": float(terrain.detach()),
        "terrain_curvature": float(curvature.detach()),
    }


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Refusing to overwrite existing v4 output: {OUTPUT}"
        )

    v2.seed_all(SEED)

    manifest = json.loads(
        (DATA / "manifest.json").read_text()
    )

    if manifest.get("pair_count") != 51:
        raise RuntimeError("Expected exactly 51 geospatial pairs.")

    if manifest.get("same_projected_footprint") is not True:
        raise RuntimeError("Shared projected footprint not confirmed.")

    if manifest.get("one_metre_ground_truth") is not False:
        raise RuntimeError("Unexpected 1m ground-truth declaration.")

    train_entries = []
    holdout_entries = []
    buffer_entries = []

    for entry in manifest["patches"]:
        row = entry["source_row"]

        if row in HOLDOUT_ROWS:
            holdout_entries.append(entry)
        elif row in BUFFER_ROWS:
            buffer_entries.append(entry)
        else:
            train_entries.append(entry)

    train_names = {e["file"] for e in train_entries}
    holdout_names = {e["file"] for e in holdout_entries}
    buffer_names = {e["file"] for e in buffer_entries}

    if (
        len(train_entries),
        len(holdout_entries),
        len(buffer_entries),
    ) != (36, 9, 6):
        raise RuntimeError("Expected fixed 36/9/6 spatial split.")

    if holdout_names != EXPECTED_HOLDOUT:
        raise RuntimeError("Holdout filenames mismatch.")

    if buffer_names != EXPECTED_BUFFER:
        raise RuntimeError("Buffer filenames mismatch.")

    if (
        train_names & holdout_names
        or train_names & buffer_names
        or holdout_names & buffer_names
    ):
        raise RuntimeError("Spatial split overlap detected.")

    normalization = v2.fixed.compute_training_normalization(
        train_entries
    )

    train_ds = GeospatialPairDataset(
        train_entries, normalization
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    fit_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    scale, offset, fit_pixels = (
        v2.fixed.fit_bicubic_mapping(fit_loader, device)
    )

    OUTPUT.mkdir(parents=True)

    (OUTPUT / "normalization.json").write_text(
        json.dumps(normalization, indent=2)
    )

    split_report = {
        "training_files": sorted(train_names),
        "spatial_holdout_files": sorted(holdout_names),
        "buffer_files": sorted(buffer_names),
        "training_count": 36,
        "spatial_holdout_count": 9,
        "buffer_count": 6,
        "buffer_excluded_from_computation": True,
        "holdout_used_for_training_or_selection": False,
        "holdout_status": (
            "Previously evaluated; not used for v4 training or selection."
        ),
        "calibration": "UNVERIFIED_RAW_DN",
        "output_grid": "5x estimated grid",
        "one_metre_ground_truth": False,
    }

    (OUTPUT / "spatial_split.json").write_text(
        json.dumps(split_report, indent=2)
    )

    print("Device:", device)
    print("Training / holdout / buffer: 36 / 9 / 6")
    print("Training-only mapping pixels:", fit_pixels)
    print("Bicubic mapping scale / offset:", scale, offset)
    print("Calibration: UNVERIFIED_RAW_DN")
    print("Reference operator: projected pixel-footprint area overlap")
    print("Observation PSF: not modelled")
    print("Holdout will not be opened.")

    model = v2.IntegratedTerrainSRv2(
        scale, offset
    ).to(device)

    # Training-only forward/backward preflight.
    x, y, mask = train_ds[0]
    x = x.unsqueeze(0).to(device)
    y = y.unsqueeze(0).to(device)
    mask = mask.unsqueeze(0).to(device)

    model.train()
    prediction = model(x)
    loss, components = train_loss(prediction, y, mask)

    expected_shape = (
        x.shape[-2] * 5,
        x.shape[-1] * 5,
    )

    if prediction.shape[-2:] != expected_shape:
        raise RuntimeError("Unexpected 5x model output dimensions.")

    if not torch.isfinite(prediction).all():
        raise RuntimeError("Non-finite model output.")

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite preflight loss.")

    loss.backward()

    if not any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    ):
        raise RuntimeError("Gradient preflight failed.")

    print("\nV4 FORWARD/BACKWARD PREFLIGHT PASS")
    print("Input:", tuple(x.shape))
    print("Estimated 5x grid:", tuple(prediction.shape))
    print("Reference grid:", tuple(y.shape))
    print("Preflight loss:", float(loss.detach()))
    print("Loss components:", components)

    model.zero_grad(set_to_none=True)
    del x, y, mask, prediction, loss

    if "--preflight-only" in __import__("sys").argv:
        print("Preflight only: full training not started.")
        return

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    history = []
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()

        generator = torch.Generator().manual_seed(
            SEED + epoch
        )

        loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )

        epoch_losses = []
        epoch_components = {
            "reference_charbonnier": [],
            "terrain_gradient": [],
            "terrain_curvature": [],
        }

        for step, (x, y, mask) in enumerate(loader, 1):
            x = x.to(device)
            y = y.to(device)
            mask = mask.to(device)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(x)
            loss, parts = train_loss(prediction, y, mask)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}, step {step}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()

            epoch_losses.append(float(loss.detach()))

            for key in epoch_components:
                epoch_components[key].append(parts[key])

            del x, y, mask, prediction, loss

        scheduler.step()

        row = {
            "epoch": epoch,
            "mean_training_loss": float(np.mean(epoch_losses)),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": time.time() - start,
        }

        for key, values in epoch_components.items():
            row[key] = float(np.mean(values))

        history.append(row)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"loss={row['mean_training_loss']:.6f} | "
            f"ref={row['reference_charbonnier']:.6f} | "
            f"grad={row['terrain_gradient']:.6f} | "
            f"curv={row['terrain_curvature']:.6f} | "
            f"elapsed={row['elapsed_seconds'] / 60:.1f} min",
            flush=True,
        )

        (OUTPUT / "training_history.json").write_text(
            json.dumps(history, indent=2)
        )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "normalization": normalization,
                "baseline_mapping": {
                    "scale": scale,
                    "offset": offset,
                    "fit_pixels": fit_pixels,
                },
                "calibration": "UNVERIFIED_RAW_DN",
                "output_grid": "5x estimated grid",
                "one_metre_ground_truth": False,
                "spatial_split": split_report,
                "loss_weights": {
                    "reference_charbonnier": 1.0,
                    "terrain_gradient": GRADIENT_WEIGHT,
                    "terrain_curvature": CURVATURE_WEIGHT,
                },
                "reference_operator": (
                    "separable projected pixel-footprint area overlap"
                ),
                "instrument_psf_modelled": False,
                "curvature_supervision": "second-order finite differences on 3m reference grid",
                "uncertainty_head": False,
            },
            OUTPUT / f"epoch_{epoch:02d}_model.pt",
        )

    print("\nV4 TRAINING COMPLETE")
    print("Epochs completed:", len(history))
    print("Final training loss:", history[-1]["mean_training_loss"])
    print("Checkpoint directory:", OUTPUT)
    print("Holdout was not opened or used for selection.")


if __name__ == "__main__":
    main()
