from pathlib import Path
import csv
import importlib.util
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ------------------------------------------------------------
# Reuse audited data handling and spatial split definitions.
# ------------------------------------------------------------

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
base = load_module(
    "hybrid_v2",
    HERE / "train_tmc2_hybrid_cnn_swin_ablation_v2.py",
)
fixed = load_module(
    "fixednorm_v1",
    HERE / "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py",
)

DATA = base.DATA
OUTPUT = (
    Path.home()
    / "LunarAI-ML/models/tmc2_integrated_cnn_swin_esrgan_v1"
)

SEED = 20261229
EPOCHS = 30
LR = 1e-4
WEIGHT_DECAY = 1e-4
UPSCALE = 5

HOLDOUT_ROWS = {135168, 135680, 136192}
BUFFER_ROWS = {134656, 136704}

EXPECTED_HOLDOUT = {
    "aligned_001.npz", "aligned_002.npz", "aligned_011.npz",
    "aligned_017.npz", "aligned_024.npz", "aligned_026.npz",
    "aligned_032.npz", "aligned_042.npz", "aligned_044.npz",
}
EXPECTED_BUFFER = {
    "aligned_008.npz", "aligned_030.npz", "aligned_036.npz",
    "aligned_040.npz", "aligned_045.npz", "aligned_051.npz",
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------
# ESRGAN-inspired residual-dense reconstruction blocks.
# Feature extraction occurs before 5x upscaling to control
# memory use. No adversarial discriminator is used.
# ------------------------------------------------------------

class ResidualDenseBlock(nn.Module):
    def __init__(self, channels=48, growth=24):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(channels + i * growth, growth, 3, padding=1)
            for i in range(4)
        ])
        self.fuse = nn.Conv2d(
            channels + 4 * growth, channels, 3, padding=1
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        features = [x]
        for conv in self.convs:
            features.append(self.act(conv(torch.cat(features, dim=1))))
        return x + 0.2 * self.fuse(torch.cat(features, dim=1))


class IntegratedTerrainSR(nn.Module):
    def __init__(self, scale, offset):
        super().__init__()

        self.cnn = base.CNNFeatureBranch()
        self.swin = base.SwinFeatureBranch()

        cnn_channels = base.CNN_FEATURES
        swin_channels = base.SWIN_DIM

        self.fusion = nn.Sequential(
            nn.Conv2d(cnn_channels + swin_channels, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 48, 3, padding=1),
            nn.GELU(),
        )

        self.rdb1 = ResidualDenseBlock(48, 24)
        self.rdb2 = ResidualDenseBlock(48, 24)
        self.rdb3 = ResidualDenseBlock(48, 24)
        self.rdb_fuse = nn.Conv2d(48, 48, 3, padding=1)

        # Two output channels: terrain residual and log variance.
        # PixelShuffle(5) creates the 5x spatial grid.
        self.upscale = nn.Sequential(
            nn.Conv2d(48, 2 * UPSCALE * UPSCALE, 3, padding=1),
            nn.PixelShuffle(UPSCALE),
        )

        self.register_buffer("scale", torch.tensor(float(scale)))
        self.register_buffer("offset", torch.tensor(float(offset)))

        # Start from the mapped bicubic baseline.
        nn.init.zeros_(self.upscale[0].weight)
        nn.init.zeros_(self.upscale[0].bias)

    def forward(self, x):
        h, w = x.shape[-2:]

        cnn_features = self.cnn(x)
        swin_features = self.swin(x)

        fused = self.fusion(
            torch.cat([cnn_features, swin_features], dim=1)
        )

        dense = self.rdb1(fused)
        dense = self.rdb2(dense)
        dense = self.rdb3(dense)
        dense = fused + self.rdb_fuse(dense)

        reconstruction = self.upscale(dense)
        baseline = F.interpolate(
            x, size=(h * UPSCALE, w * UPSCALE),
            mode="bicubic", align_corners=False
        )
        baseline = baseline * self.scale + self.offset

        residual = reconstruction[:, 0:1]
        log_variance = reconstruction[:, 1:2].clamp(-8.0, 6.0)

        return baseline + residual, log_variance


# ------------------------------------------------------------
# Losses: confidence-mask supervised reference loss,
# uncertainty-aware likelihood, terrain gradients, and
# approximate mapped observation consistency.
# ------------------------------------------------------------

def gradient_loss(prediction, target, mask):
    px = prediction[..., :, 1:] - prediction[..., :, :-1]
    py = prediction[..., 1:, :] - prediction[..., :-1, :]
    tx = target[..., :, 1:] - target[..., :, :-1]
    ty = target[..., 1:, :] - target[..., :-1, :]

    mx = mask[..., :, 1:] * mask[..., :, :-1]
    my = mask[..., 1:, :] * mask[..., :-1, :]

    lx = (torch.abs(px - tx) * mx).sum() / mx.sum().clamp_min(1)
    ly = (torch.abs(py - ty) * my).sum() / my.sum().clamp_min(1)
    return lx + ly


def train_loss(
    prediction_1m,
    logvar_1m,
    x_5m,
    target_3m,
    mask_3m,
    scale,
    offset,
):
    # Map the estimated 1m grid to the actual reference array size.
    prediction_3m = F.interpolate(
        prediction_1m,
        size=target_3m.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    logvar_3m = F.interpolate(
        logvar_1m,
        size=target_3m.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).clamp(-8.0, 6.0)

    valid = mask_3m * torch.isfinite(target_3m).float()
    error = prediction_3m - target_3m

    # Heteroscedastic Gaussian NLL, evaluated only on eligible pixels.
    nll = 0.5 * (
        torch.exp(-logvar_3m) * error.square() + logvar_3m
    )
    reference_loss = (nll * valid).sum() / valid.sum().clamp_min(1)

    terrain_loss = gradient_loss(prediction_3m, target_3m, valid)

    # Approximate observation consistency in the pair's array geometry.
    # This is not a substitute for a fully sensor-modelled forward operator.
    prediction_5m = F.interpolate(
        prediction_1m,
        size=x_5m.shape[-2:],
        mode="area",
    )
    mapped_input = x_5m * scale + offset
    observation_loss = F.l1_loss(prediction_5m, mapped_input)

    total = (
        reference_loss
        + 0.10 * terrain_loss
        + 0.10 * observation_loss
    )

    return total, {
        "reference_nll": float(reference_loss.detach()),
        "terrain_gradient": float(terrain_loss.detach()),
        "observation_consistency": float(observation_loss.detach()),
    }


def main():
    seed_all(SEED)

    if OUTPUT.exists():
        if not OUTPUT.is_dir():
            raise FileExistsError(f"Output path is not a directory: {OUTPUT}")
        allowed = {"normalization.json", "spatial_split.json"}
        existing = {item.name for item in OUTPUT.iterdir()}
        unexpected = existing - allowed
        if unexpected:
            raise FileExistsError(
                f"Refusing to overwrite existing training artifacts: {sorted(unexpected)}"
            )
        print("Reusing verified preflight directory; no checkpoints exist.")

    manifest = json.loads((DATA / "manifest.json").read_text())

    if manifest.get("pair_count") != 51:
        raise RuntimeError("Expected exactly 51 pair entries.")
    if manifest.get("same_projected_footprint") is not True:
        raise RuntimeError("Projected footprint declaration failed.")
    if manifest.get("one_metre_ground_truth") is not False:
        raise RuntimeError("Unexpected 1m ground-truth declaration.")
    if len(manifest.get("patches", [])) != 51:
        raise RuntimeError("Manifest patch list is incomplete.")

    train_entries, holdout_entries, buffer_entries = [], [], []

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

    if (len(train_entries), len(holdout_entries), len(buffer_entries)) != (
        36, 9, 6
    ):
        raise RuntimeError("Expected fixed 36/9/6 spatial split.")
    if holdout_names != EXPECTED_HOLDOUT:
        raise RuntimeError("Holdout filenames do not match audited split.")
    if buffer_names != EXPECTED_BUFFER:
        raise RuntimeError("Buffer filenames do not match audited split.")
    if train_names & holdout_names or train_names & buffer_names:
        raise RuntimeError("Spatial split overlap detected.")

    normalization = fixed.compute_training_normalization(train_entries)
    train_ds = fixed.FixedPairDataset(train_entries, normalization)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    fit_loader = DataLoader(
        train_ds, batch_size=1, shuffle=False, num_workers=0
    )
    scale, offset, fit_pixels = fixed.fit_bicubic_mapping(
        fit_loader, device
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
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
        "calibration": "UNVERIFIED_RAW_DN",
        "output_grid": "5x upscaled estimated grid",
        "one_metre_ground_truth": False,
    }
    (OUTPUT / "spatial_split.json").write_text(
        json.dumps(split_report, indent=2)
    )

    print("Device:", device)
    print("PyTorch:", torch.__version__)
    print("MPS available:", torch.backends.mps.is_available())
    print("Training / holdout / buffer: 36 / 9 / 6")
    print("Training-only mapping pixels:", fit_pixels)
    print("Bicubic mapping scale / offset:", scale, offset)
    print("Calibration: UNVERIFIED_RAW_DN")
    print("Output: 5x estimated grid")
    print("Holdout archives will not be opened during training.")

    seed_all(SEED)
    model = IntegratedTerrainSR(scale, offset).to(device)

    # Training-only forward/backward preflight.
    x, y, mask = train_ds[0]
    x, y, mask = (
        x.unsqueeze(0).to(device),
        y.unsqueeze(0).to(device),
        mask.unsqueeze(0).to(device),
    )

    model.train()
    mean_1m, logvar_1m = model(x)
    loss, components = train_loss(
        mean_1m, logvar_1m, x, y, mask, scale, offset
    )

    if not torch.isfinite(mean_1m).all():
        raise RuntimeError("Non-finite model output.")
    if not torch.isfinite(logvar_1m).all():
        raise RuntimeError("Non-finite uncertainty output.")
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite preflight loss.")

    loss.backward()
    if not any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    ):
        raise RuntimeError("Gradient preflight failed.")

    print("MPS forward/backward preflight PASS")
    print("Input:", tuple(x.shape))
    print("Estimated 1x grid:", tuple(mean_1m.shape))
    print("Reference grid:", tuple(y.shape))
    print("Preflight loss:", float(loss.detach()))
    print("Loss components:", components)

    model.zero_grad(set_to_none=True)
    del x, y, mask, mean_1m, logvar_1m, loss

    import sys
    if "--preflight-only" in sys.argv:
        print("PREFLIGHT ONLY: full training was not started.")
        return

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    history = []
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        generator = torch.Generator().manual_seed(SEED + epoch)
        loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )

        epoch_losses = []
        epoch_components = {
            "reference_nll": [],
            "terrain_gradient": [],
            "observation_consistency": [],
        }

        for step, (x, y, mask) in enumerate(loader, 1):
            x, y, mask = x.to(device), y.to(device), mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            mean_1m, logvar_1m = model(x)

            loss, parts = train_loss(
                mean_1m, logvar_1m, x, y, mask, scale, offset
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}, step {step}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(float(loss.detach()))
            for key in epoch_components:
                epoch_components[key].append(parts[key])

            del x, y, mask, mean_1m, logvar_1m, loss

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
            f"ref={row['reference_nll']:.6f} | "
            f"grad={row['terrain_gradient']:.6f} | "
            f"obs={row['observation_consistency']:.6f} | "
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
                    "reference_nll": 1.0,
                    "terrain_gradient": 0.10,
                    "observation_consistency": 0.10,
                },
            },
            OUTPUT / f"epoch_{epoch:02d}_model.pt",
        )

    print("\nTRAINING COMPLETE")
    print("Epochs completed:", len(history))
    print("Final training loss:", history[-1]["mean_training_loss"])
    print("Checkpoint directory:", OUTPUT)
    print("Spatial holdout remains unopened and unevaluated.")


if __name__ == "__main__":
    main()
