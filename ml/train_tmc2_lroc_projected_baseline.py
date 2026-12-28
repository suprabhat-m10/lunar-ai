from pathlib import Path
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

DATA = Path.home() / "LunarAI-ML/data/tmc2_boostimpct1_geospatial_pairs_v1"
OUTPUT = Path.home() / "LunarAI-ML/models/tmc2_lroc_projected_terrain_shape_v1"

SEED = 20261228
EPOCHS = 30
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
FEATURES = 24
BLOCKS = 4
EPS = 1e-6


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PairDataset(Dataset):
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path = DATA / self.entries[index]["file"]

        with np.load(path) as z:
            x = z["input_raw_dn_5m"].astype(np.float32)
            xmask = z["input_valid_mask_5m"].astype(bool)
            y = z["reference_elevation_3m"].astype(np.float32)
            mask = z["reference_eligible_mask_3m"].astype(bool)

        xmask &= np.isfinite(x)
        mask &= np.isfinite(y)

        if xmask.sum() < 1000 or mask.sum() < 1000:
            raise ValueError(f"Insufficient valid data: {path}")

        xv = x[xmask]
        yv = y[mask]

        x_mean, x_std = float(xv.mean()), float(xv.std())
        y_mean, y_std = float(yv.mean()), float(yv.std())

        if min(x_std, y_std) < EPS:
            raise ValueError(f"Invalid patch variation: {path}")

        x = (x - x_mean) / x_std
        x[~xmask] = 0.0

        y = (y - y_mean) / y_std
        y[~mask] = 0.0

        return (
            torch.from_numpy(x[None].copy()),
            torch.from_numpy(y[None].copy()),
            torch.from_numpy(mask[None].astype(np.float32)),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.1 * self.layers(x)


class TerrainShapeSR(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(1, FEATURES, 3, padding=1)
        self.body = nn.Sequential(
            *[ResidualBlock(FEATURES) for _ in range(BLOCKS)]
        )
        self.tail = nn.Conv2d(FEATURES, 1, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x, output_size):
        base = F.interpolate(
            x, size=output_size, mode="bicubic", align_corners=False
        )
        features = self.body(self.head(x))
        features = F.interpolate(
            features, size=output_size, mode="bilinear",
            align_corners=False
        )
        return base + self.tail(features)


def masked_loss(prediction, target, mask):
    return (
        ((prediction - target).abs() * mask).sum()
        / mask.sum().clamp_min(1.0)
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    cnn_abs = cnn_sq = 0.0
    bic_abs = bic_sq = 0.0
    pixels = 0
    patch_wins = 0

    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        size = y.shape[-2:]

        bicubic = F.interpolate(
            x, size=size, mode="bicubic", align_corners=False
        )
        prediction = model(x, size)

        cnn_diff = (prediction - y) * mask
        bic_diff = (bicubic - y) * mask

        valid = mask.sum().clamp_min(1.0)
        cnn_patch_mae = cnn_diff.abs().sum() / valid
        bic_patch_mae = bic_diff.abs().sum() / valid

        patch_wins += int(cnn_patch_mae.item() < bic_patch_mae.item())

        cnn_abs += cnn_diff.abs().sum().item()
        cnn_sq += cnn_diff.square().sum().item()
        bic_abs += bic_diff.abs().sum().item()
        bic_sq += bic_diff.square().sum().item()
        pixels += mask.sum().item()

    return {
        "cnn_mae": cnn_abs / pixels,
        "cnn_rmse": (cnn_sq / pixels) ** 0.5,
        "bicubic_mae": bic_abs / pixels,
        "bicubic_rmse": (bic_sq / pixels) ** 0.5,
        "cnn_patch_wins": patch_wins,
        "validation_patches": len(loader.dataset),
        "metric_units": "normalized terrain-shape units",
    }


def main():
    seed_everything(SEED)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing model directory: {OUTPUT}"
        )

    manifest = json.loads((DATA / "manifest.json").read_text())

    if manifest["pair_count"] != 51:
        raise ValueError("Expected 51 projected pairs.")

    if manifest["same_projected_footprint"] is not True:
        raise ValueError("Projected footprint validation failed.")

    entries = manifest["patches"]
    train_entries, val_entries = [], []

    for entry in entries:
        number = int(Path(entry["file"]).stem.split("_")[1])
        (val_entries if number % 5 == 0 else train_entries).append(entry)

    if len(train_entries) != 41 or len(val_entries) != 10:
        raise ValueError("Unexpected train/validation split.")

    train_ds = PairDataset(train_entries)
    val_ds = PairDataset(val_entries)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=1,
        shuffle=False, num_workers=0
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Device:", device)
    print("Training patches:", len(train_ds))
    print("Validation patches:", len(val_ds))
    print("Input: projected nominal 5m grid")
    print("Reference: projected nominal 3m grid")
    print("Shared footprint: YES")
    print("Calibration: UNVERIFIED_RAW_DN")
    print("Metric: normalized terrain-shape units")

    model = TerrainShapeSR().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    OUTPUT.mkdir(parents=True)

    initial = evaluate(model, val_loader, device)
    best_mae = float("inf")

    print(
        f"Initial bicubic MAE: {initial['bicubic_mae']:.6f} "
        f"| RMSE: {initial['bicubic_rmse']:.6f}"
    )

    history = []
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for x, y, mask in train_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, y.shape[-2:])
            loss = masked_loss(prediction, y, mask)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        scheduler.step()
        metrics = evaluate(model, val_loader, device)
        train_loss = running_loss / len(train_loader)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **metrics,
        }
        history.append(record)

        improved = metrics["cnn_mae"] < best_mae

        if improved:
            best_mae = metrics["cnn_mae"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "features": FEATURES,
                    "blocks": BLOCKS,
                    "input_sampling_nominal_m": 5,
                    "reference_sampling_nominal_m": 3,
                    "calibration": "UNVERIFIED_RAW_DN",
                    "target": "per_patch_normalized_terrain_shape",
                    "dataset": str(DATA),
                    "validation_mae": best_mae,
                    "validation_metric_units":
                        "normalized terrain-shape units",
                },
                OUTPUT / "best_model.pt",
            )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} "
            f"loss={train_loss:.5f} "
            f"CNN={metrics['cnn_mae']:.5f} "
            f"bicubic={metrics['bicubic_mae']:.5f} "
            f"wins={metrics['cnn_patch_wins']}/10"
            f"{' BEST' if improved else ''}",
            flush=True,
        )

        (OUTPUT / "training_history.json").write_text(
            json.dumps(history, indent=2)
        )

    final = evaluate(model, val_loader, device)

    summary = {
        "experiment": "TMC2_PROJECTED_5M_TO_LROC_PROJECTED_3M",
        "train_patches": len(train_ds),
        "validation_patches": len(val_ds),
        "epochs": EPOCHS,
        "device": str(device),
        "best_validation_mae": best_mae,
        "initial_bicubic_metrics": initial,
        "final_metrics": final,
        "validation_scope": "within-site exploratory only",
        "vertical_calibration": "UNVERIFIED_RAW_DN",
        "metric_units": "normalized terrain-shape units",
        "one_metre_ground_truth": False,
        "elapsed_seconds": time.time() - start,
    }

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n========== PROJECTED TRAINING COMPLETE ==========")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
