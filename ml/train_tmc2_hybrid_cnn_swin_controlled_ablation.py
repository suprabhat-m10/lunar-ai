from pathlib import Path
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
# Load the corrected Swin implementation without modifying it.
# ------------------------------------------------------------

SOURCE = Path(__file__).with_name(
    "train_tmc2_hybrid_cnn_swin_ablation_v2.py"
)

spec = importlib.util.spec_from_file_location("hybrid_v2", SOURCE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

DATA = base.DATA
OUTPUT = (
    Path.home()
    / "LunarAI-ML/models/tmc2_hybrid_cnn_swin_controlled_ablation_v1"
)

SEED = 20261228
EPOCHS = 30
LR = 1e-4
WEIGHT_DECAY = 1e-4


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------
# Training-only affine calibration of the bicubic comparator.
# This is NOT physical DN-to-elevation calibration.
# ------------------------------------------------------------

@torch.no_grad()
def fit_bicubic_mapping(train_loader, device):
    n = 0
    sx = 0.0
    sy = 0.0
    sxx = 0.0
    sxy = 0.0

    for x, y, mask in train_loader:
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        resized = F.interpolate(
            x,
            size=y.shape[-2:],
            mode="bicubic",
            align_corners=False,
        )

        # MPS does not support float64. Transfer selected pixels
        # to CPU before using float64 for stable OLS accumulation.
        xv = resized[mask.bool()].detach().cpu().double()
        yv = y[mask.bool()].detach().cpu().double()

        n += xv.numel()
        sx += xv.sum().item()
        sy += yv.sum().item()
        sxx += (xv * xv).sum().item()
        sxy += (xv * yv).sum().item()

    denominator = n * sxx - sx * sx

    if n < 1000 or abs(denominator) < 1e-12:
        raise RuntimeError("Training-only affine fit is degenerate.")

    scale = (n * sxy - sx * sy) / denominator
    offset = (sy - scale * sx) / n

    if not np.isfinite(scale) or not np.isfinite(offset):
        raise RuntimeError("Non-finite affine mapping.")

    return float(scale), float(offset), int(n)


# ------------------------------------------------------------
# Both models use the same fusion and reconstruction heads.
# CNN-only receives zero-valued Swin feature channels.
# ------------------------------------------------------------

class ControlledHybrid(nn.Module):
    def __init__(self, scale, offset):
        super().__init__()

        self.cnn_branch = base.CNNFeatureBranch()
        self.swin_branch = base.SwinFeatureBranch()

        self.fusion = nn.Sequential(
            nn.Conv2d(base.CNN_FEATURES + base.SWIN_DIM, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 48, 3, padding=1),
            nn.GELU(),
            base.CNNResidualBlock(48),
        )

        self.reconstruction = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 3, padding=1),
        )

        nn.init.zeros_(self.reconstruction[-1].weight)
        nn.init.zeros_(self.reconstruction[-1].bias)

        self.register_buffer("baseline_scale", torch.tensor(scale))
        self.register_buffer("baseline_offset", torch.tensor(offset))

    def forward(self, x, output_size):
        baseline = (
            self.baseline_scale
            * F.interpolate(
                x, size=output_size, mode="bicubic",
                align_corners=False,
            )
            + self.baseline_offset
        )

        cnn = self.cnn_branch(x)
        swin = self.swin_branch(x)

        fused = self.fusion(torch.cat([cnn, swin], dim=1))

        residual = F.interpolate(
            fused, size=output_size, mode="bilinear",
            align_corners=False,
        )

        return baseline + self.reconstruction(residual)


class ControlledCNNOnly(nn.Module):
    def __init__(self, scale, offset):
        super().__init__()

        self.cnn_branch = base.CNNFeatureBranch()

        self.fusion = nn.Sequential(
            nn.Conv2d(base.CNN_FEATURES + base.SWIN_DIM, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 48, 3, padding=1),
            nn.GELU(),
            base.CNNResidualBlock(48),
        )

        self.reconstruction = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 3, padding=1),
        )

        nn.init.zeros_(self.reconstruction[-1].weight)
        nn.init.zeros_(self.reconstruction[-1].bias)

        self.register_buffer("baseline_scale", torch.tensor(scale))
        self.register_buffer("baseline_offset", torch.tensor(offset))

    def forward(self, x, output_size):
        baseline = (
            self.baseline_scale
            * F.interpolate(
                x, size=output_size, mode="bicubic",
                align_corners=False,
            )
            + self.baseline_offset
        )

        cnn = self.cnn_branch(x)
        swin_slot = torch.zeros(
            x.shape[0],
            base.SWIN_DIM,
            x.shape[-2],
            x.shape[-1],
            device=x.device,
            dtype=cnn.dtype,
        )

        fused = self.fusion(torch.cat([cnn, swin_slot], dim=1))

        residual = F.interpolate(
            fused, size=output_size, mode="bilinear",
            align_corners=False,
        )

        return baseline + self.reconstruction(residual)


def copy_shared_initial_weights(hybrid, cnn):
    cnn.load_state_dict(
        {
            key: value
            for key, value in hybrid.state_dict().items()
            if key.startswith(("cnn_branch.", "fusion.", "reconstruction."))
        },
        strict=False,
    )


@torch.no_grad()
def evaluate(model, loader, device, baseline_scale, baseline_offset):
    model.eval()

    pred_abs = 0.0
    pred_sq = 0.0
    base_abs = 0.0
    base_sq = 0.0
    pixels = 0
    wins = 0

    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)

        baseline = (
            baseline_scale
            * F.interpolate(
                x, size=y.shape[-2:], mode="bicubic",
                align_corners=False,
            )
            + baseline_offset
        )

        prediction = model(x, y.shape[-2:])

        pd = (prediction - y) * mask
        bd = (baseline - y) * mask

        count = mask.sum().clamp_min(1.0)

        wins += int(pd.abs().sum().item() < bd.abs().sum().item())

        pred_abs += pd.abs().sum().item()
        pred_sq += pd.square().sum().item()
        base_abs += bd.abs().sum().item()
        base_sq += bd.square().sum().item()
        pixels += count.item()

    return {
        "model_mae": pred_abs / pixels,
        "model_rmse": (pred_sq / pixels) ** 0.5,
        "mapped_bicubic_mae": base_abs / pixels,
        "mapped_bicubic_rmse": (base_sq / pixels) ** 0.5,
        "patches_better_than_mapped_bicubic": wins,
        "validation_patches": len(loader.dataset),
        "metric_units": "normalized terrain-shape units",
    }


def train_one(name, model, train_loader, val_loader, device, scale, offset):
    directory = OUTPUT / name
    directory.mkdir(parents=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    best_mae = float("inf")
    history = []
    start = time.time()

    parameter_count = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"\n========== {name} ==========")
    print("Trainable parameters:", f"{parameter_count:,}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for x, y, mask in train_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(x, y.shape[-2:])
            loss = base.masked_loss(prediction, y, mask)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"{name}: non-finite loss at epoch {epoch}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        metrics = evaluate(
            model, val_loader, device, scale, offset
        )

        record = {
            "epoch": epoch,
            "train_loss": total_loss / len(train_loader),
            "learning_rate": optimizer.param_groups[0]["lr"],
            **metrics,
        }
        history.append(record)

        improved = metrics["model_mae"] < best_mae

        if improved:
            best_mae = metrics["model_mae"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "architecture": name,
                    "trainable_parameters": parameter_count,
                    "baseline_scale_train_only": scale,
                    "baseline_offset_train_only": offset,
                    "calibration": "UNVERIFIED_RAW_DN",
                    "metric_units": "normalized terrain-shape units",
                },
                directory / "best_model.pt",
            )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} "
            f"loss={record['train_loss']:.5f} "
            f"MAE={metrics['model_mae']:.5f} "
            f"mapped_bicubic={metrics['mapped_bicubic_mae']:.5f}"
            f"{' BEST' if improved else ''}",
            flush=True,
        )

        (directory / "training_history.json").write_text(
            json.dumps(history, indent=2)
        )

    # Preserve metrics from the final training epoch.
    last_epoch_metrics = evaluate(
        model, val_loader, device, scale, offset
    )

    # Reload the actual best-validation checkpoint before reporting
    # the primary comparison metrics.
    checkpoint = torch.load(
        directory / "best_model.pt",
        map_location=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    best_checkpoint_metrics = evaluate(
        model, val_loader, device, scale, offset
    )

    summary = {
        "experiment": name,
        "trainable_parameters": parameter_count,
        "best_checkpoint_epoch": checkpoint["epoch"],
        "best_validation_mae": best_mae,
        "best_checkpoint_metrics": best_checkpoint_metrics,
        "last_epoch_metrics": last_epoch_metrics,
        "final_metrics": best_checkpoint_metrics,
        "elapsed_seconds": time.time() - start,
        "validation_scope": "within-site exploratory only",
        "reference_site": "BOOSTIMPCT1",
        "vertical_calibration": "UNVERIFIED_RAW_DN",
        "one_metre_ground_truth": False,
        "baseline_fit": "training patches only",
        "baseline_scale": scale,
        "baseline_offset": offset,
    }

    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    return summary


def main():
    seed_all(SEED)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT}"
        )

    manifest = json.loads((DATA / "manifest.json").read_text())
    base.validate_dataset(manifest)

    train_entries = []
    val_entries = []

    for entry in manifest["patches"]:
        number = int(Path(entry["file"]).stem.split("_")[1])
        (val_entries if number % 5 == 0 else train_entries).append(entry)

    if len(train_entries) != 41 or len(val_entries) != 10:
        raise RuntimeError("Unexpected 41/10 split.")

    train_ds = base.PairDataset(train_entries)
    val_ds = base.PairDataset(val_entries)

    def make_train_loader():
        generator = torch.Generator()
        generator.manual_seed(SEED)
        return DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )

    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=0
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    fit_loader = DataLoader(
        train_ds, batch_size=1, shuffle=False, num_workers=0
    )

    scale, offset, fit_pixels = fit_bicubic_mapping(
        fit_loader, device
    )

    print("Device:", device)
    print("Training patches:", len(train_ds))
    print("Validation patches:", len(val_ds))
    print("Training-only affine fit pixels:", fit_pixels)
    print("Mapped bicubic scale:", scale)
    print("Mapped bicubic offset:", offset)
    print("Calibration status: UNVERIFIED_RAW_DN")
    print("Validation scope: within-site exploratory")
    print("One-metre ground truth: NO")

    # Construct once, then copy shared starting weights so both
    # models begin with identical CNN/fusion/reconstruction weights.
    seed_all(SEED)
    hybrid = ControlledHybrid(scale, offset).to(device)

    seed_all(SEED)
    cnn = ControlledCNNOnly(scale, offset).to(device)

    copy_shared_initial_weights(hybrid, cnn)

    # MPS preflight: one forward and backward pass for each model.
    sample_x, sample_y, sample_mask = train_ds[0]
    sample_x = sample_x.unsqueeze(0).to(device)
    sample_y = sample_y.unsqueeze(0).to(device)
    sample_mask = sample_mask.unsqueeze(0).to(device)

    for name, model in (("CNN_ONLY", cnn), ("HYBRID_CNN_SWIN", hybrid)):
        model.train()
        model.zero_grad(set_to_none=True)

        output = model(sample_x, sample_y.shape[-2:])
        loss = base.masked_loss(output, sample_y, sample_mask)

        if not torch.isfinite(output).all() or not torch.isfinite(loss):
            raise RuntimeError(f"{name}: preflight produced non-finite values.")

        loss.backward()

        if not any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        ):
            raise RuntimeError(f"{name}: gradient preflight failed.")

        print(
            f"{name} preflight: PASS | "
            f"output={tuple(output.shape)} | loss={loss.item():.6f}"
        )

        model.zero_grad(set_to_none=True)

    OUTPUT.mkdir(parents=True)

    cnn_summary = train_one(
        "cnn_only",
        cnn,
        make_train_loader(),
        val_loader,
        device,
        scale,
        offset,
    )

    # Reset RNG before hybrid training. Both use the same shuffled
    # patch order and identical optimizer/scheduler configuration.
    seed_all(SEED)

    hybrid_summary = train_one(
        "hybrid_cnn_swin",
        hybrid,
        make_train_loader(),
        val_loader,
        device,
        scale,
        offset,
    )

    comparison = {
        "experiment": "CONTROLLED_CNN_VS_HYBRID_ABLATION",
        "cnn_only": cnn_summary,
        "hybrid_cnn_swin": hybrid_summary,
        "comparison_note": (
            "Same dataset, split, shared initial CNN/fusion/reconstruction "
            "weights, training schedule and mapped bicubic baseline. "
            "Hybrid adds a Swin branch; total parameter counts differ."
        ),
        "validation_scope": "within-site exploratory only",
        "single_reference_site": "BOOSTIMPCT1",
        "vertical_calibration": "UNVERIFIED_RAW_DN",
        "one_metre_ground_truth": False,
    }

    (OUTPUT / "comparison.json").write_text(
        json.dumps(comparison, indent=2)
    )

    print("\n========== CONTROLLED ABLATION COMPLETE ==========")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
