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
# Configuration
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
    / "LunarAI-ML/models/tmc2_hybrid_cnn_swin_fixednorm_v1"
)

SEED = 20261228
EPOCHS = 30
LR = 1e-4
WEIGHT_DECAY = 1e-4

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
# Fixed global normalization: training patches only.
# ------------------------------------------------------------

def compute_training_normalization(entries):
    accumulators = {
        "input": [0, 0.0, 0.0],
        "target": [0, 0.0, 0.0],
    }

    for entry in entries:
        path = DATA / entry["file"]

        with np.load(path) as z:
            x = z["input_raw_dn_5m"].astype(np.float64)
            xm = z["input_valid_mask_5m"].astype(bool)
            y = z["reference_elevation_3m"].astype(np.float64)
            ym = z["reference_eligible_mask_3m"].astype(bool)

        xm &= np.isfinite(x)
        ym &= np.isfinite(y)

        for name, values, mask in (
            ("input", x, xm),
            ("target", y, ym),
        ):
            v = values[mask]
            if v.size == 0:
                raise RuntimeError(
                    f"No valid {name} pixels in {entry['file']}"
                )

            acc = accumulators[name]
            acc[0] += int(v.size)
            acc[1] += float(v.sum(dtype=np.float64))
            acc[2] += float(np.square(v).sum(dtype=np.float64))

    result = {}

    for name, (count, total, squares) in accumulators.items():
        if count < 1000:
            raise RuntimeError(f"Insufficient {name} pixels: {count}")

        mean = total / count
        variance = max(0.0, squares / count - mean * mean)
        std = variance ** 0.5

        if not np.isfinite(mean) or not np.isfinite(std) or std < 1e-8:
            raise RuntimeError(f"Invalid global {name} statistics.")

        result[name] = {
            "count": count,
            "mean": mean,
            "std": std,
        }

    result["statistics_scope"] = "36 training patches only"
    result["normalization"] = "fixed global mean and standard deviation"
    result["calibration"] = "UNVERIFIED_RAW_DN"

    return result


class FixedPairDataset:
    def __init__(self, entries, normalization):
        self.entries = entries
        self.normalization = normalization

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

        input_stats = self.normalization["input"]
        target_stats = self.normalization["target"]

        x = (x - input_stats["mean"]) / input_stats["std"]
        y = (y - target_stats["mean"]) / target_stats["std"]

        x[~xmask] = 0.0
        y[~mask] = 0.0

        return (
            torch.from_numpy(x[None].copy()),
            torch.from_numpy(y[None].copy()),
            torch.from_numpy(mask[None].astype(np.float32)),
        )


# ------------------------------------------------------------
# Training-only affine mapping for bicubic comparator.
# NOT physical DN-to-elevation calibration.
# ------------------------------------------------------------

@torch.no_grad()
def fit_bicubic_mapping(train_loader, device):
    n = 0
    sx = sy = sxx = sxy = 0.0

    for x, y, mask in train_loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)

        resized = F.interpolate(
            x, size=y.shape[-2:],
            mode="bicubic", align_corners=False,
        )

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
# Controlled model architectures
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
                x, size=output_size,
                mode="bicubic", align_corners=False,
            )
            + self.baseline_offset
        )

        cnn = self.cnn_branch(x)
        swin = self.swin_branch(x)
        fused = self.fusion(torch.cat([cnn, swin], dim=1))

        residual = F.interpolate(
            fused, size=output_size,
            mode="bilinear", align_corners=False,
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
                x, size=output_size,
                mode="bicubic", align_corners=False,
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
            fused, size=output_size,
            mode="bilinear", align_corners=False,
        )
        return baseline + self.reconstruction(residual)


def copy_shared_initial_weights(hybrid, cnn):
    shared = {
        key: value
        for key, value in hybrid.state_dict().items()
        if key.startswith(
            ("cnn_branch.", "fusion.", "reconstruction.")
        )
    }
    cnn.load_state_dict(shared, strict=False)

    for key, value in shared.items():
        if not torch.equal(cnn.state_dict()[key], value):
            raise RuntimeError(f"Shared initialization mismatch: {key}")


# ------------------------------------------------------------
# Training: no validation loader, no early stopping.
# Save only fixed epoch-30 weights.
# ------------------------------------------------------------

def train_fixed(name, model, train_ds, device, scale, offset, normalization):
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

    parameter_count = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    history = []
    start = time.time()

    print(f"\n========== TRAINING {name} ==========")
    print("Trainable parameters:", f"{parameter_count:,}")

    for epoch in range(1, EPOCHS + 1):
        seed = SEED + epoch
        generator = torch.Generator()
        generator.manual_seed(seed)

        loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )

        model.train()
        total_loss = 0.0

        for x, y, mask in loader:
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

        record = {
            "epoch": epoch,
            "train_loss": total_loss / len(loader),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} "
            f"train_loss={record['train_loss']:.6f}",
            flush=True,
        )

        (directory / "training_history.json").write_text(
            json.dumps(history, indent=2)
        )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": EPOCHS,
        "architecture": name,
        "trainable_parameters": parameter_count,
        "baseline_scale_train_only": scale,
        "baseline_offset_train_only": offset,
        "normalization": normalization,
        "calibration": "UNVERIFIED_RAW_DN",
        "metric_units": "normalized terrain-shape units",
        "checkpoint_policy": "fixed final epoch; no holdout selection",
    }

    torch.save(checkpoint, directory / "epoch_30_model.pt")

    return {
        "experiment": name,
        "trainable_parameters": parameter_count,
        "checkpoint_epoch": EPOCHS,
        "elapsed_seconds": time.time() - start,
        "checkpoint": str(directory / "epoch_30_model.pt"),
    }


# ------------------------------------------------------------
# Final holdout evaluation, called only after BOTH models train.
# ------------------------------------------------------------

@torch.no_grad()
def evaluate_holdout(models, holdout_ds, device, scale, offset):
    loaders = DataLoader(
        holdout_ds, batch_size=1, shuffle=False, num_workers=0
    )

    totals = {
        name: {"abs": 0.0, "sq": 0.0}
        for name in ("cnn_only", "hybrid_cnn_swin", "mapped_bicubic")
    }
    pixels = 0
    patch_rows = []

    for index, (x, y, mask) in enumerate(loaders):
        x, y, mask = x.to(device), y.to(device), mask.to(device)

        baseline = (
            scale * F.interpolate(
                x, size=y.shape[-2:],
                mode="bicubic", align_corners=False,
            ) + offset
        )

        predictions = {
            "cnn_only": models["cnn_only"](x, y.shape[-2:]),
            "hybrid_cnn_swin": models["hybrid_cnn_swin"](
                x, y.shape[-2:]
            ),
            "mapped_bicubic": baseline,
        }

        count = int(mask.sum().item())
        if count <= 0:
            raise RuntimeError("Holdout patch has no eligible pixels.")

        row = {
            "patch_index": index + 1,
            "valid_pixels": count,
        }

        for name, prediction in predictions.items():
            difference = (prediction - y) * mask
            absolute_sum = difference.abs().sum().item()
            squared_sum = difference.square().sum().item()

            totals[name]["abs"] += absolute_sum
            totals[name]["sq"] += squared_sum

            row[f"{name}_mae"] = absolute_sum / count
            row[f"{name}_rmse"] = (squared_sum / count) ** 0.5

        row["hybrid_vs_cnn_mae_reduction_percent"] = (
            100.0
            * (row["cnn_only_mae"] - row["hybrid_cnn_swin_mae"])
            / row["cnn_only_mae"]
            if row["cnn_only_mae"] > 0 else None
        )

        patch_rows.append(row)
        pixels += count

    aggregate = {}
    for name, values in totals.items():
        aggregate[name] = {
            "mae": values["abs"] / pixels,
            "rmse": (values["sq"] / pixels) ** 0.5,
        }

    hybrid_wins_vs_cnn = sum(
        r["hybrid_cnn_swin_mae"] < r["cnn_only_mae"]
        for r in patch_rows
    )
    hybrid_wins_vs_bicubic = sum(
        r["hybrid_cnn_swin_mae"] < r["mapped_bicubic_mae"]
        for r in patch_rows
    )
    cnn_wins_vs_bicubic = sum(
        r["cnn_only_mae"] < r["mapped_bicubic_mae"]
        for r in patch_rows
    )

    return {
        "aggregate_pixel_weighted_metrics": aggregate,
        "eligible_holdout_pixels": pixels,
        "holdout_patch_count": len(patch_rows),
        "hybrid_patch_wins_vs_cnn": hybrid_wins_vs_cnn,
        "hybrid_patch_wins_vs_mapped_bicubic": hybrid_wins_vs_bicubic,
        "cnn_patch_wins_vs_mapped_bicubic": cnn_wins_vs_bicubic,
        "per_patch": patch_rows,
        "metric_units": "normalized terrain-shape units",
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    seed_all(SEED)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT}"
        )

    manifest = json.loads((DATA / "manifest.json").read_text())

    # Metadata-only checks: do not open any pair archive here.
    if manifest.get("pair_count") != 51:
        raise RuntimeError("Expected exactly 51 manifest entries.")
    if manifest.get("same_projected_footprint") is not True:
        raise RuntimeError("Projected footprint declaration failed.")
    if manifest.get("one_metre_ground_truth") is not False:
        raise RuntimeError("Unexpected 1 m ground-truth declaration.")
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
        raise RuntimeError("Spatial split count mismatch.")

    if holdout_names != EXPECTED_HOLDOUT:
        raise RuntimeError("Spatial holdout filenames do not match audit.")

    if buffer_names != EXPECTED_BUFFER:
        raise RuntimeError("Buffer filenames do not match audit.")

    if train_names & holdout_names or train_names & buffer_names:
        raise RuntimeError("Data split overlap detected.")

    normalization = compute_training_normalization(train_entries)
    train_ds = FixedPairDataset(train_entries, normalization)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    fit_loader = DataLoader(
        train_ds, batch_size=1, shuffle=False, num_workers=0
    )

    scale, offset, fit_pixels = fit_bicubic_mapping(
        fit_loader, device
    )

    # Geometric minimum distance between holdout and training
    # projected axis-aligned rectangles.
    def rectangle_distance(a, b):
        dx = max(a[0] - b[2], b[0] - a[2], 0.0)
        dy = max(a[1] - b[3], b[1] - a[3], 0.0)
        return (dx * dx + dy * dy) ** 0.5

    minimum_gap = min(
        rectangle_distance(h["projected_bounds"], t["projected_bounds"])
        for h in holdout_entries
        for t in train_entries
    )

    if abs(minimum_gap - 3879.84) > 0.1:
        raise RuntimeError(
            f"Unexpected spatial gap: {minimum_gap:.3f} m"
        )

    split_report = {
        "training_files": sorted(train_names),
        "spatial_holdout_files": sorted(holdout_names),
        "buffer_files": sorted(buffer_names),
        "training_count": len(train_entries),
        "spatial_holdout_count": len(holdout_entries),
        "buffer_count": len(buffer_entries),
        "minimum_holdout_to_train_rectangle_gap_m": minimum_gap,
        "buffer_excluded_from_all_computation": True,
        "holdout_used_for_training_or_selection": False,
        "holdout_evaluated_only_after_both_models_finished": True,
        "training_source_rows": sorted({e["source_row"] for e in train_entries}),
        "holdout_source_rows": sorted(HOLDOUT_ROWS),
        "buffer_source_rows": sorted(BUFFER_ROWS),
    }

    OUTPUT.mkdir(parents=True)
    (OUTPUT / "normalization.json").write_text(
        json.dumps(normalization, indent=2)
    )
    (OUTPUT / "spatial_split.json").write_text(
        json.dumps(split_report, indent=2)
    )

    print("Device:", device)
    print("Training patches:", len(train_ds))
    print("Spatial holdout patches:", len(holdout_entries))
    print("Buffer patches:", len(buffer_entries))
    print("Minimum geometric gap:", f"{minimum_gap:.2f} m")
    print("Training-only fit pixels:", fit_pixels)
    print("Mapped bicubic scale:", scale)
    print("Mapped bicubic offset:", offset)
    print("Calibration: UNVERIFIED_RAW_DN")
    print("Fixed input normalization:", normalization["input"])
    print("Fixed target normalization:", normalization["target"])

    # Identical shared initial weights.
    seed_all(SEED)
    hybrid = ControlledHybrid(scale, offset).to(device)

    seed_all(SEED)
    cnn = ControlledCNNOnly(scale, offset).to(device)

    copy_shared_initial_weights(hybrid, cnn)

    # Training-only MPS preflight.
    sample_x, sample_y, sample_mask = train_ds[0]
    sample_x = sample_x.unsqueeze(0).to(device)
    sample_y = sample_y.unsqueeze(0).to(device)
    sample_mask = sample_mask.unsqueeze(0).to(device)

    for name, model in (
        ("CNN_ONLY", cnn),
        ("HYBRID_CNN_SWIN", hybrid),
    ):
        model.train()
        model.zero_grad(set_to_none=True)

        output = model(sample_x, sample_y.shape[-2:])
        loss = base.masked_loss(output, sample_y, sample_mask)

        if not torch.isfinite(output).all() or not torch.isfinite(loss):
            raise RuntimeError(f"{name}: preflight failed.")

        loss.backward()

        if not any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        ):
            raise RuntimeError(f"{name}: gradient preflight failed.")

        print(
            f"{name} preflight PASS | "
            f"output={tuple(output.shape)} | loss={loss.item():.6f}"
        )
        model.zero_grad(set_to_none=True)

    # Train both models without loading or evaluating holdout data.
    cnn_summary = train_fixed(
        "cnn_only", cnn, train_ds, device, scale, offset, normalization
    )

    seed_all(SEED)
    hybrid_summary = train_fixed(
        "hybrid_cnn_swin", hybrid, train_ds, device, scale, offset, normalization
    )

    # Holdout archive access begins only after both training runs finish.
    holdout_ds = FixedPairDataset(holdout_entries, normalization)

    # The first point at which the holdout dataset is evaluated.
    print("\n========== FINAL SPATIAL HOLDOUT EVALUATION ==========")

    cnn_checkpoint = torch.load(
        OUTPUT / "cnn_only/epoch_30_model.pt",
        map_location=device,
        weights_only=False,
    )
    hybrid_checkpoint = torch.load(
        OUTPUT / "hybrid_cnn_swin/epoch_30_model.pt",
        map_location=device,
        weights_only=False,
    )

    cnn.load_state_dict(cnn_checkpoint["model_state_dict"])
    hybrid.load_state_dict(hybrid_checkpoint["model_state_dict"])

    holdout_results = evaluate_holdout(
        {
            "cnn_only": cnn,
            "hybrid_cnn_swin": hybrid,
        },
        holdout_ds,
        device,
        scale,
        offset,
    )

    # Attach actual filenames to patchwise results.
    for result, entry in zip(
        holdout_results["per_patch"], holdout_entries
    ):
        result["file"] = entry["file"]
        result["source_row"] = entry["source_row"]
        result["source_col"] = entry["source_col"]

    with (OUTPUT / "spatial_holdout_patchwise.csv").open(
        "w", newline=""
    ) as f:
        rows = holdout_results["per_patch"]
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    comparison = {
        "experiment": "SPATIAL_BLOCK_CNN_VS_HYBRID",
        "seed": SEED,
        "epochs": EPOCHS,
        "optimizer": "AdamW",
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "training": cnn_summary,
        "hybrid": hybrid_summary,
        "spatial_holdout": holdout_results,
        "spatial_split": split_report,
        "baseline_mapping": {
            "scale": scale,
            "offset": offset,
            "fit_pixels": fit_pixels,
            "fit_scope": "36 training patches only",
            "physical_calibration": False,
        },
        "reference_site": "BOOSTIMPCT1",
        "vertical_calibration": "UNVERIFIED_RAW_DN",
        "reference_resolution": "nominal 3 m LROC NAC DTM",
        "one_metre_ground_truth": False,
        "metric_units": "normalized terrain-shape units",
        "parameter_count_note": (
            "Hybrid and CNN-only parameter counts differ; "
            "hybrid includes an additional Swin branch."
        ),
        "limitations": [
            "Only one LROC reference site: BOOSTIMPCT1.",
            "Spatial holdout is within-site, not independent-site validation.",
            "Metrics are normalized terrain-shape units, not metres.",
            "The 3 m reference is not 1 m ground truth.",
            "Geometric separation uses projected axis-aligned rectangles.",
            "No statistical significance claim is made.",
        ],
    }

    (OUTPUT / "comparison.json").write_text(
        json.dumps(comparison, indent=2)
    )

    print(json.dumps(comparison, indent=2))
    print("\nSPATIAL-BLOCK EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
