from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


DATA = Path.home() / "LunarAI-ML/data/tmc2_10m_to_5m_v1"
OUTPUT = Path.home() / "LunarAI-ML/models/tmc2_sr_baseline"

SEED = 20261225
BATCH_SIZE = 4
EPOCHS = 40
LEARNING_RATE = 1e-4
FEATURES = 32


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PatchDataset(Dataset):
    def __init__(self, split, mean, std):
        manifest = json.loads((DATA / "manifest.json").read_text())
        self.entries = [
            item for item in manifest["patches"]
            if item["split"] == split
        ]
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path = DATA / self.entries[index]["file"]

        with np.load(path) as data:
            x = data["input_10m"].astype(np.float32)
            y = data["target_5m"].astype(np.float32)
            xm = data["input_mask"].astype(np.float32)
            ym = data["target_mask"].astype(np.float32)

        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std

        x = np.where(xm > 0, x, 0.0)
        y = np.where(ym > 0, y, 0.0)

        return (
            torch.from_numpy(x[None]),
            torch.from_numpy(y[None]),
            torch.from_numpy(ym[None]),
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
        return x + self.layers(x) * 0.1


class ResidualSR(nn.Module):
    def __init__(self, features=32, blocks=6):
        super().__init__()
        self.head = nn.Conv2d(1, features, 3, padding=1)
        self.body = nn.Sequential(
            *[ResidualBlock(features) for _ in range(blocks)]
        )
        self.tail = nn.Conv2d(features, 1, 3, padding=1)

        # Start as an exact bicubic baseline.
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x):
        base = F.interpolate(
            x, scale_factor=2,
            mode="bicubic", align_corners=False
        )
        features = self.head(base)
        correction = self.tail(self.body(features))
        return base + correction


def masked_l1(prediction, target, mask):
    error = torch.abs(prediction - target) * mask
    return error.sum() / mask.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    absolute_error = 0.0
    squared_error = 0.0
    pixels = 0

    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        prediction = model(x)
        difference = (prediction - y) * mask

        absolute_error += difference.abs().sum().item()
        squared_error += difference.square().sum().item()
        pixels += mask.sum().item()

    return (
        absolute_error / pixels,
        (squared_error / pixels) ** 0.5,
    )


def main():
    seed_everything(SEED)

    if not (DATA / "manifest.json").exists():
        raise FileNotFoundError(f"Dataset manifest missing: {DATA}")

    manifest = json.loads((DATA / "manifest.json").read_text())
    train_entries = [
        item for item in manifest["patches"]
        if item["split"] == "train"
    ]

    # Compute normalization from training targets only.
    total = 0
    mean = 0.0
    m2 = 0.0

    for entry in train_entries:
        with np.load(DATA / entry["file"]) as data:
            values = data["target_5m"][data["target_mask"].astype(bool)]
        values = values.astype(np.float64)

        batch_mean = values.mean()
        batch_m2 = ((values - batch_mean) ** 2).sum()
        batch_count = values.size

        delta = batch_mean - mean
        combined = total + batch_count
        mean += delta * batch_count / combined
        m2 += batch_m2 + delta * delta * total * batch_count / combined
        total = combined

    std = float(np.sqrt(m2 / total))
    mean = float(mean)

    print("Normalization mean:", mean)
    print("Normalization std:", std)

    train_ds = PatchDataset("train", mean, std)
    val_ds = PatchDataset("validation", mean, std)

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

    model = ResidualSR(FEATURES).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    history = []

    # Establish the exact bicubic-equivalent starting checkpoint.
    bicubic_mae, bicubic_rmse = evaluate(
        BicubicOnly(), val_loader, device
    )
    best_mae = bicubic_mae

    print(f"Bicubic validation MAE: {bicubic_mae * std:.6f} raw-DN")
    print(f"Bicubic validation RMSE: {bicubic_rmse * std:.6f} raw-DN")

    torch.save({
        "model_state_dict": model.state_dict(),
        "mean": mean,
        "std": std,
        "features": FEATURES,
        "blocks": 6,
        "epoch": 0,
        "validation_mae_raw_dn": bicubic_mae * std,
        "validation_rmse_raw_dn": bicubic_rmse * std,
        "calibration": "UNVERIFIED_RAW_DN",
    }, OUTPUT / "best_model.pt")

    print("Initial model: exact bicubic baseline")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for x, y, mask in train_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = masked_l1(prediction, y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item()

        scheduler.step()
        val_mae, val_rmse = evaluate(model, val_loader, device)

        result = {
            "epoch": epoch,
            "train_l1_normalized": running_loss / len(train_loader),
            "validation_mae_raw_dn": val_mae * std,
            "validation_rmse_raw_dn": val_rmse * std,
        }
        history.append(result)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train L1={result['train_l1_normalized']:.6f} | "
            f"val MAE={result['validation_mae_raw_dn']:.6f} | "
            f"val RMSE={result['validation_rmse_raw_dn']:.6f}"
        )

        if val_mae < best_mae:
            best_mae = val_mae
            torch.save({
                "model_state_dict": model.state_dict(),
                "mean": mean,
                "std": std,
                "features": FEATURES,
                "blocks": 6,
                "epoch": epoch,
                "validation_mae_raw_dn": val_mae * std,
                "validation_rmse_raw_dn": val_rmse * std,
                "calibration": "UNVERIFIED_RAW_DN",
            }, OUTPUT / "best_model.pt")

        with open(OUTPUT / "history.json", "w") as file:
            json.dump(history, file, indent=2)

    print("\n========== TRAINING COMPLETE ==========")
    print("Best validation MAE:", best_mae * std, "raw-DN")
    print("Bicubic MAE:", bicubic_mae * std, "raw-DN")
    print("Best model:", OUTPUT / "best_model.pt")


class BicubicOnly(nn.Module):
    def forward(self, x):
        return F.interpolate(
            x, scale_factor=2,
            mode="bicubic", align_corners=False
        )


if __name__ == "__main__":
    main()
