from pathlib import Path
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# CONFIGURATION
# ============================================================

DATA = (
    Path.home()
    / "LunarAI-ML/data/tmc2_boostimpct1_geospatial_pairs_v1"
)

CNN_BASELINE = (
    Path.home()
    / "LunarAI-ML/models/tmc2_lroc_projected_terrain_shape_v1"
)

OUTPUT = (
    Path.home()
    / "LunarAI-ML/models/tmc2_hybrid_cnn_swin_v1"
)

SEED = 20261228
EPOCHS = 30
BATCH_SIZE = 1
LEARNING_RATE = 1e-4

CNN_FEATURES = 24
CNN_BLOCKS = 4

SWIN_DIM = 48
SWIN_HEADS = 3
SWIN_BLOCKS = 4
WINDOW_SIZE = 8

EPS = 1e-6


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# DATASET
# ============================================================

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

        x_mean = float(xv.mean())
        x_std = float(xv.std())

        y_mean = float(yv.mean())
        y_std = float(yv.std())

        if min(x_std, y_std) < EPS:
            raise ValueError(f"Invalid patch variation: {path}")

        # Independent per-patch normalization.
        # These are terrain-shape values, not calibrated elevations.
        x = (x - x_mean) / x_std
        x[~xmask] = 0.0

        y = (y - y_mean) / y_std
        y[~mask] = 0.0

        return (
            torch.from_numpy(x[None].copy()),
            torch.from_numpy(y[None].copy()),
            torch.from_numpy(mask[None].astype(np.float32)),
        )


# ============================================================
# CNN BRANCH
# ============================================================

class CNNResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.1 * self.layers(x)


class CNNFeatureBranch(nn.Module):
    def __init__(self):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(1, CNN_FEATURES, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.body = nn.Sequential(
            *[
                CNNResidualBlock(CNN_FEATURES)
                for _ in range(CNN_BLOCKS)
            ]
        )

    def forward(self, x):
        return self.body(self.stem(x))


# ============================================================
# SWIN TRANSFORMER UTILITIES
# ============================================================

def window_partition(x, window_size):
    """
    [B,H,W,C] -> [B*num_windows, window_size^2, C]
    """
    B, H, W, C = x.shape

    x = x.contiguous().view(
        B,
        H // window_size,
        window_size,
        W // window_size,
        window_size,
        C,
    )

    windows = (
        x.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(-1, window_size * window_size, C)
    )

    return windows


def window_reverse(windows, window_size, H, W, B):
    """
    [B*num_windows, window_size^2, C] -> [B,H,W,C]
    """
    C = windows.shape[-1]

    x = windows.view(
        B,
        H // window_size,
        W // window_size,
        window_size,
        window_size,
        C,
    )

    x = (
        x.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(B, H, W, C)
    )

    return x


# ============================================================
# WINDOW MULTI-HEAD SELF-ATTENTION
# ============================================================

class WindowAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()

        if dim % heads != 0:
            raise ValueError("Transformer dimension must divide by heads.")

        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.projection = nn.Linear(dim, dim)

    def forward(self, x, attention_mask=None):
        B_windows, N, C = x.shape

        qkv = self.qkv(x)
        qkv = qkv.reshape(
            B_windows, N, 3, self.heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)

        attention = (q @ k.transpose(-2, -1)) * self.scale

        if attention_mask is not None:
            num_windows = attention_mask.shape[0] // (
                B_windows // attention_mask.shape[0]
            ) if False else None

            # Mask already contains one entry per batch window.
            attention = attention + attention_mask[:, None, :, :]

        attention = attention.softmax(dim=-1)

        output = attention @ v
        output = (
            output.transpose(1, 2)
            .contiguous()
            .reshape(B_windows, N, C)
        )

        return self.projection(output)


# ============================================================
# SHIFTED-WINDOW SWIN BLOCK
# ============================================================

class SwinBlock(nn.Module):
    def __init__(
        self,
        dim,
        heads,
        window_size=8,
        shift_size=0,
        mlp_ratio=4,
    ):
        super().__init__()

        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size

        if shift_size >= window_size:
            raise ValueError("Shift must be smaller than window size.")

        self.norm1 = nn.LayerNorm(dim)
        self.attention = WindowAttention(dim, heads)

        self.norm2 = nn.LayerNorm(dim)

        hidden = dim * mlp_ratio

        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def build_attention_mask(self, B, H, W, device):
        ws = self.window_size
        shift = self.shift_size
        N = ws * ws

        # Validity map prevents padded tokens from being used as keys.
        valid = torch.ones(
            (B, H, W, 1), device=device, dtype=torch.float32
        )

        if self.shift_size:
            valid = torch.roll(
                valid,
                shifts=(-shift, -shift),
                dims=(1, 2),
            )

        valid_windows = window_partition(valid, ws).squeeze(-1)

        pad_mask = (
            (1.0 - valid_windows)
            .unsqueeze(1)
            .expand(-1, N, -1)
            * -100.0
        )

        if shift == 0:
            return pad_mask

        # Standard Swin shifted-window boundary mask.
        region = torch.zeros(
            (1, H, W, 1), device=device, dtype=torch.float32
        )

        h_slices = (
            slice(0, -ws),
            slice(-ws, -shift),
            slice(-shift, None),
        )

        w_slices = (
            slice(0, -ws),
            slice(-ws, -shift),
            slice(-shift, None),
        )

        counter = 0

        for h_slice in h_slices:
            for w_slice in w_slices:
                region[:, h_slice, w_slice, :] = counter
                counter += 1

        region_windows = window_partition(region, ws).squeeze(-1)

        difference = (
            region_windows.unsqueeze(1)
            - region_windows.unsqueeze(2)
        )

        shift_mask = (
            difference != 0
        ).to(torch.float32) * -100.0

        number_of_windows = shift_mask.shape[0]

        shift_mask = (
            shift_mask.unsqueeze(0)
            .expand(B, -1, -1, -1)
            .reshape(B * number_of_windows, N, N)
        )

        return shift_mask + pad_mask

    def forward(self, x):
        B, H, W, C = x.shape
        shortcut = x

        x = self.norm1(x)

        ws = self.window_size
        shift = self.shift_size

        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws

        if pad_h or pad_w:
            x = F.pad(
                x,
                (0, 0, 0, pad_w, 0, pad_h),
            )

        Hp, Wp = x.shape[1:3]

        attention_mask = self.build_attention_mask(
            B, Hp, Wp, x.device
        )

        if shift:
            x = torch.roll(
                x,
                shifts=(-shift, -shift),
                dims=(1, 2),
            )

        windows = window_partition(x, ws)

        windows = self.attention(
            windows,
            attention_mask=attention_mask,
        )

        x = window_reverse(windows, ws, Hp, Wp, B)

        if shift:
            x = torch.roll(
                x,
                shifts=(shift, shift),
                dims=(1, 2),
            )

        x = x[:, :H, :W, :]

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))

        return x


# ============================================================
# SWIN TRANSFORMER FEATURE BRANCH
# ============================================================

class SwinFeatureBranch(nn.Module):
    def __init__(self):
        super().__init__()

        self.patch_embedding = nn.Conv2d(
            1,
            SWIN_DIM,
            kernel_size=4,
            stride=4,
        )

        self.blocks = nn.ModuleList([
            SwinBlock(
                dim=SWIN_DIM,
                heads=SWIN_HEADS,
                window_size=WINDOW_SIZE,
                shift_size=0 if i % 2 == 0 else WINDOW_SIZE // 2,
            )
            for i in range(SWIN_BLOCKS)
        ])

        self.output_norm = nn.LayerNorm(SWIN_DIM)

    def forward(self, x):
        B, _, H, W = x.shape

        # Pad to preserve the complete input footprint.
        pad_h = (4 - H % 4) % 4
        pad_w = (4 - W % 4) % 4

        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        x = self.patch_embedding(x)
        x = x.permute(0, 2, 3, 1).contiguous()

        for block in self.blocks:
            x = block(x)

        x = self.output_norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()

        # Return transformer features to the input-grid resolution.
        x = F.interpolate(
            x,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )

        return x


# ============================================================
# HYBRID CNN + SWIN MODEL
# ============================================================

class HybridCNNSwin(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn_branch = CNNFeatureBranch()
        self.swin_branch = SwinFeatureBranch()

        fusion_channels = CNN_FEATURES + SWIN_DIM

        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_channels, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 48, 3, padding=1),
            nn.GELU(),
            CNNResidualBlock(48),
        )

        self.reconstruction = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 3, padding=1),
        )

        # Begin from the bicubic baseline; learn a residual correction.
        nn.init.zeros_(self.reconstruction[-1].weight)
        nn.init.zeros_(self.reconstruction[-1].bias)

    def forward(self, x, output_size):
        bicubic_base = F.interpolate(
            x,
            size=output_size,
            mode="bicubic",
            align_corners=False,
        )

        cnn_features = self.cnn_branch(x)
        swin_features = self.swin_branch(x)

        fused = torch.cat(
            [cnn_features, swin_features],
            dim=1,
        )

        fused = self.fusion(fused)

        residual = F.interpolate(
            fused,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )

        return bicubic_base + self.reconstruction(residual)


# ============================================================
# LOSS AND VALIDATION
# ============================================================

def masked_loss(prediction, target, mask):
    return (
        ((prediction - target).abs() * mask).sum()
        / mask.sum().clamp_min(1.0)
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    cnn_abs = 0.0
    cnn_sq = 0.0
    bic_abs = 0.0
    bic_sq = 0.0

    pixels = 0
    patch_wins = 0

    for x, y, mask in loader:
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        size = y.shape[-2:]

        bicubic = F.interpolate(
            x,
            size=size,
            mode="bicubic",
            align_corners=False,
        )

        prediction = model(x, size)

        cnn_diff = (prediction - y) * mask
        bic_diff = (bicubic - y) * mask

        valid_pixels = mask.sum().clamp_min(1.0)

        cnn_patch_mae = cnn_diff.abs().sum() / valid_pixels
        bic_patch_mae = bic_diff.abs().sum() / valid_pixels

        patch_wins += int(
            cnn_patch_mae.item() < bic_patch_mae.item()
        )

        cnn_abs += cnn_diff.abs().sum().item()
        cnn_sq += cnn_diff.square().sum().item()

        bic_abs += bic_diff.abs().sum().item()
        bic_sq += bic_diff.square().sum().item()

        pixels += mask.sum().item()

    return {
        "hybrid_mae": cnn_abs / pixels,
        "hybrid_rmse": (cnn_sq / pixels) ** 0.5,
        "bicubic_mae": bic_abs / pixels,
        "bicubic_rmse": (bic_sq / pixels) ** 0.5,
        "hybrid_patch_wins": patch_wins,
        "validation_patches": len(loader.dataset),
        "metric_units": "normalized terrain-shape units",
    }


# ============================================================
# DATA PREFLIGHT
# ============================================================

def validate_dataset(manifest):
    if manifest.get("pair_count") != 51:
        raise ValueError("Expected exactly 51 projected pairs.")

    if manifest.get("same_projected_footprint") is not True:
        raise ValueError("Projected footprint check failed.")

    if manifest.get("one_metre_ground_truth") is not False:
        raise ValueError("Unexpected ground-truth declaration.")

    for entry in manifest["patches"]:
        path = DATA / entry["file"]

        if not path.is_file():
            raise FileNotFoundError(path)

        with np.load(path) as z:
            required = {
                "input_raw_dn_5m",
                "input_valid_mask_5m",
                "reference_elevation_3m",
                "reference_eligible_mask_3m",
                "common_projected_bounds",
            }

            missing = required.difference(z.files)

            if missing:
                raise ValueError(
                    f"{path.name}: missing keys {sorted(missing)}"
                )

            x = z["input_raw_dn_5m"]
            xm = z["input_valid_mask_5m"].astype(bool)

            y = z["reference_elevation_3m"]
            ym = z["reference_eligible_mask_3m"].astype(bool)

            bounds = z["common_projected_bounds"]

            if x.ndim != 2 or y.ndim != 2:
                raise ValueError(f"Invalid raster dimensions: {path}")

            if xm.shape != x.shape or ym.shape != y.shape:
                raise ValueError(f"Mask dimensions mismatch: {path}")

            if len(bounds) != 4 or not np.all(np.isfinite(bounds)):
                raise ValueError(f"Invalid projected bounds: {path}")

            if xm.sum() < 1000 or ym.sum() < 1000:
                raise ValueError(f"Insufficient valid pixels: {path}")

            if not np.isfinite(x[xm]).all():
                raise ValueError(f"Invalid input values: {path}")

            if not np.isfinite(y[ym]).all():
                raise ValueError(f"Invalid reference values: {path}")

    print("Dataset preflight: PASS (51/51 pairs)")


# ============================================================
# TRAINING
# ============================================================

def main():
    seed_everything(SEED)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT}"
        )

    manifest = json.loads(
        (DATA / "manifest.json").read_text()
    )

    validate_dataset(manifest)

    entries = manifest["patches"]

    train_entries = []
    val_entries = []

    # Preserve the same exploratory 41/10 split as the CNN baseline.
    for entry in entries:
        number = int(
            Path(entry["file"]).stem.split("_")[1]
        )

        if number % 5 == 0:
            val_entries.append(entry)
        else:
            train_entries.append(entry)

    if len(train_entries) != 41 or len(val_entries) != 10:
        raise ValueError("Unexpected train/validation split.")

    train_ds = PairDataset(train_entries)
    val_ds = PairDataset(val_entries)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("\n========== HYBRID MODEL CONFIGURATION ==========")
    print("Device:", device)
    print("Training patches:", len(train_ds))
    print("Validation patches:", len(val_ds))
    print("CNN channels:", CNN_FEATURES)
    print("CNN residual blocks:", CNN_BLOCKS)
    print("Swin dimension:", SWIN_DIM)
    print("Swin attention heads:", SWIN_HEADS)
    print("Swin blocks:", SWIN_BLOCKS)
    print("Swin window size:", WINDOW_SIZE)
    print("Input nominal spacing: 5m")
    print("Reference nominal spacing: 3m")
    print("Calibration: UNVERIFIED_RAW_DN")
    print("Validation scope: within-site exploratory")
    print("Ground truth at 1m: NO")

    model = HybridCNNSwin().to(device)

    parameter_count = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("Trainable parameters:", f"{parameter_count:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    OUTPUT.mkdir(parents=True)

    initial = evaluate(model, val_loader, device)

    best_mae = float("inf")
    history = []
    start = time.time()

    print(
        f"\nInitial bicubic MAE: {initial['bicubic_mae']:.6f} "
        f"| RMSE: {initial['bicubic_rmse']:.6f}"
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for x, y, mask in train_loader:
            x = x.to(device)
            y = y.to(device)
            mask = mask.to(device)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(x, y.shape[-2:])
            loss = masked_loss(prediction, y, mask)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {epoch}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()
            running_loss += loss.item()

        scheduler.step()

        metrics = evaluate(model, val_loader, device)
        train_loss = running_loss / len(train_loader)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **metrics,
        }

        history.append(record)

        improved = metrics["hybrid_mae"] < best_mae

        if improved:
            best_mae = metrics["hybrid_mae"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "architecture": "HybridCNN_SwinTransformer",
                    "cnn_features": CNN_FEATURES,
                    "cnn_blocks": CNN_BLOCKS,
                    "swin_dim": SWIN_DIM,
                    "swin_heads": SWIN_HEADS,
                    "swin_blocks": SWIN_BLOCKS,
                    "window_size": WINDOW_SIZE,
                    "input_sampling_nominal_m": 5,
                    "reference_sampling_nominal_m": 3,
                    "calibration": "UNVERIFIED_RAW_DN",
                    "target": "per_patch_normalized_terrain_shape",
                    "validation_mae": best_mae,
                    "metric_units": "normalized terrain-shape units",
                },
                OUTPUT / "best_model.pt",
            )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} "
            f"loss={train_loss:.5f} "
            f"HYBRID={metrics['hybrid_mae']:.5f} "
            f"bicubic={metrics['bicubic_mae']:.5f} "
            f"wins={metrics['hybrid_patch_wins']}/10"
            f"{' BEST' if improved else ''}",
            flush=True,
        )

        (OUTPUT / "training_history.json").write_text(
            json.dumps(history, indent=2)
        )

    final = evaluate(model, val_loader, device)

    baseline_summary_path = CNN_BASELINE / "summary.json"
    cnn_baseline_metrics = None

    if baseline_summary_path.is_file():
        old = json.loads(baseline_summary_path.read_text())
        cnn_baseline_metrics = old.get("final_metrics")

    summary = {
        "experiment": "TMC2_PROJECTED_HYBRID_CNN_SWIN_5M_TO_3M",
        "architecture": "Hybrid CNN + shifted-window Swin Transformer",
        "trainable_parameters": parameter_count,
        "train_patches": len(train_ds),
        "validation_patches": len(val_ds),
        "epochs": EPOCHS,
        "device": str(device),
        "best_validation_mae": best_mae,
        "initial_bicubic_metrics": initial,
        "final_metrics": final,
        "previous_cnn_baseline_metrics": cnn_baseline_metrics,
        "validation_scope": "within-site exploratory only",
        "vertical_calibration": "UNVERIFIED_RAW_DN",
        "metric_units": "normalized terrain-shape units",
        "one_metre_ground_truth": False,
        "elapsed_seconds": time.time() - start,
    }

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n========== HYBRID TRAINING COMPLETE ==========")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
