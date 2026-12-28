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


# ============================================================
# IMPORT EXISTING VERIFIED IMPLEMENTATIONS
# ============================================================

FIXED_SOURCE = Path(__file__).with_name(
    "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py"
)

spec = importlib.util.spec_from_file_location(
    "fixednorm_experiment", FIXED_SOURCE
)
fixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed)

base = fixed.base
DATA = fixed.DATA

OUTPUT = (
    Path.home()
    / "LunarAI-ML/models/tmc2_swinir_fixednorm_v1"
)

SEED = 20261228
EPOCHS = 30
LR = 1e-4
WEIGHT_DECAY = 1e-4

DIM = 48
HEADS = 3
BLOCKS = 4
WINDOW_SIZE = 8
MLP_RATIO = 4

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


# ============================================================
# STANDALONE SWINIR-STYLE TERRAIN RESTORATION MODEL
# ============================================================

class SwinIRTerrainShape(nn.Module):
    """
    Single-channel SwinIR-style restoration model.

    Structure:
      shallow convolution
      -> residual Swin Transformer body
      -> deep feature convolution
      -> output-grid feature interpolation
      -> reconstruction residual
      -> mapped bicubic skip

    Uses the corrected SwinBlock implementation from base.
    No CNN feature branch or Hybrid fusion is used.
    """

    def __init__(self, scale, offset):
        super().__init__()

        self.conv_first = nn.Conv2d(
            1, DIM, kernel_size=3, padding=1
        )

        self.transformer_blocks = nn.ModuleList([
            base.SwinBlock(
                dim=DIM,
                heads=HEADS,
                window_size=WINDOW_SIZE,
                shift_size=(
                    0 if index % 2 == 0
                    else WINDOW_SIZE // 2
                ),
                mlp_ratio=MLP_RATIO,
            )
            for index in range(BLOCKS)
        ])

        self.norm = nn.LayerNorm(DIM)

        self.conv_after_body = nn.Conv2d(
            DIM, DIM, kernel_size=3, padding=1
        )

        self.reconstruction = nn.Sequential(
            nn.Conv2d(DIM, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )

        # Start from the mapped bicubic baseline.
        nn.init.zeros_(self.reconstruction[-1].weight)
        nn.init.zeros_(self.reconstruction[-1].bias)

        self.register_buffer(
            "baseline_scale",
            torch.tensor(float(scale), dtype=torch.float32),
        )
        self.register_buffer(
            "baseline_offset",
            torch.tensor(float(offset), dtype=torch.float32),
        )

    def forward(self, x, output_size):
        shallow = self.conv_first(x)

        tokens = shallow.permute(0, 2, 3, 1).contiguous()

        for block in self.transformer_blocks:
            tokens = block(tokens)

        tokens = self.norm(tokens)

        deep = tokens.permute(0, 3, 1, 2).contiguous()

        features = shallow + self.conv_after_body(deep)

        features = F.interpolate(
            features,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )

        residual = self.reconstruction(features)

        bicubic = F.interpolate(
            x,
            size=output_size,
            mode="bicubic",
            align_corners=False,
        )

        baseline = (
            self.baseline_scale * bicubic
            + self.baseline_offset
        )

        return baseline + residual


# ============================================================
# TRAINING
# ============================================================

def train_model(model, train_ds, device, normalization, scale, offset):
    parameter_count = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    history = []
    start = time.time()

    for epoch in range(EPOCHS):
        generator = torch.Generator()
        generator.manual_seed(SEED + epoch)

        loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )

        model.train()
        total_loss = 0.0
        batches = 0

        for x, y, mask in loader:
            x = x.to(device)
            y = y.to(device)
            mask = mask.to(device)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(x, y.shape[-2:])
            loss = base.masked_loss(prediction, y, mask)

            if (
                not torch.isfinite(prediction).all()
                or not torch.isfinite(loss)
            ):
                raise RuntimeError(
                    f"Non-finite training result at epoch {epoch + 1}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            total_loss += loss.item()
            batches += 1

        scheduler.step()

        if batches == 0:
            raise RuntimeError("Training loader produced no batches.")

        epoch_loss = total_loss / batches

        history.append({
            "epoch": epoch + 1,
            "mean_training_loss": epoch_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"loss={epoch_loss:.8f} | "
            f"lr={optimizer.param_groups[0]['lr']:.3e}",
            flush=True,
        )

    elapsed = time.time() - start

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": EPOCHS,
        "architecture": "SwinIR_style_terrain_shape",
        "trainable_parameters": parameter_count,
        "dimension": DIM,
        "attention_heads": HEADS,
        "transformer_blocks": BLOCKS,
        "window_size": WINDOW_SIZE,
        "mlp_ratio": MLP_RATIO,
        "baseline_scale_train_only": scale,
        "baseline_offset_train_only": offset,
        "normalization": normalization,
        "calibration": "UNVERIFIED_RAW_DN",
        "metric_units": "normalized terrain-shape units",
        "checkpoint_policy": "fixed final epoch; no holdout selection",
    }

    model_dir = OUTPUT / "swinir"
    model_dir.mkdir(parents=True)

    checkpoint_path = model_dir / "epoch_30_model.pt"
    torch.save(checkpoint, checkpoint_path)

    (model_dir / "training_history.json").write_text(
        json.dumps(history, indent=2)
    )

    return {
        "trainable_parameters": parameter_count,
        "epochs": EPOCHS,
        "elapsed_seconds": elapsed,
        "checkpoint": str(checkpoint_path),
        "final_training_loss": history[-1]["mean_training_loss"],
    }


# ============================================================
# FINAL HOLDOUT EVALUATION
# Called only after SwinIR training is complete.
# ============================================================

@torch.no_grad()
def evaluate_holdout(models, holdout_ds, device, scale, offset):
    loader = DataLoader(
        holdout_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    names = (
        "swinir",
        "cnn_only",
        "hybrid_cnn_swin",
        "mapped_bicubic",
    )

    totals = {
        name: {"abs": 0.0, "sq": 0.0}
        for name in names
    }

    pixels = 0
    patch_rows = []

    for index, (x, y, mask) in enumerate(loader):
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        baseline = (
            scale * F.interpolate(
                x,
                size=y.shape[-2:],
                mode="bicubic",
                align_corners=False,
            )
            + offset
        )

        predictions = {
            "swinir": models["swinir"](x, y.shape[-2:]),
            "cnn_only": models["cnn_only"](x, y.shape[-2:]),
            "hybrid_cnn_swin": models["hybrid_cnn_swin"](
                x, y.shape[-2:]
            ),
            "mapped_bicubic": baseline,
        }

        count = int(mask.sum().item())
        if count <= 0:
            raise RuntimeError(
                "Holdout patch has no eligible reference pixels."
            )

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
            row[f"{name}_rmse"] = (
                squared_sum / count
            ) ** 0.5

        pixels += count
        patch_rows.append(row)

    aggregate = {}

    for name, values in totals.items():
        aggregate[name] = {
            "mae": values["abs"] / pixels,
            "rmse": (values["sq"] / pixels) ** 0.5,
        }

    wins = {
        "swinir_vs_cnn_mae": sum(
            row["swinir_mae"] < row["cnn_only_mae"]
            for row in patch_rows
        ),
        "swinir_vs_hybrid_mae": sum(
            row["swinir_mae"] < row["hybrid_cnn_swin_mae"]
            for row in patch_rows
        ),
        "swinir_vs_bicubic_mae": sum(
            row["swinir_mae"] < row["mapped_bicubic_mae"]
            for row in patch_rows
        ),
    }

    return {
        "aggregate_pixel_weighted_metrics": aggregate,
        "eligible_holdout_pixels": pixels,
        "holdout_patch_count": len(patch_rows),
        "patch_wins": wins,
        "per_patch": patch_rows,
        "metric_units": "normalized terrain-shape units",
    }


# ============================================================
# MAIN
# ============================================================

def main():
    seed_all(SEED)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT}"
        )

    manifest = json.loads(
        (DATA / "manifest.json").read_text()
    )

    # Metadata-only checks. No holdout archive is opened here.
    if manifest.get("pair_count") != 51:
        raise RuntimeError("Expected exactly 51 pairs.")

    if manifest.get("same_projected_footprint") is not True:
        raise RuntimeError("Projected footprint check failed.")

    if manifest.get("one_metre_ground_truth") is not False:
        raise RuntimeError("Unexpected 1m ground-truth declaration.")

    if len(manifest.get("patches", [])) != 51:
        raise RuntimeError("Manifest patch list is incomplete.")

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
        raise RuntimeError("Spatial split count mismatch.")

    if holdout_names != EXPECTED_HOLDOUT:
        raise RuntimeError("Unexpected spatial holdout files.")

    if buffer_names != EXPECTED_BUFFER:
        raise RuntimeError("Unexpected buffer files.")

    if (
        train_names & holdout_names
        or train_names & buffer_names
        or holdout_names & buffer_names
    ):
        raise RuntimeError("Spatial split overlap detected.")

    # Statistics are computed from training entries only.
    normalization = fixed.compute_training_normalization(
        train_entries
    )

    train_ds = fixed.FixedPairDataset(
        train_entries,
        normalization,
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

    # Training-only empirical mapping; not physical calibration.
    scale, offset, fit_pixels = fixed.fit_bicubic_mapping(
        fit_loader,
        device,
    )

    def rectangle_distance(a, b):
        dx = max(a[0] - b[2], b[0] - a[2], 0.0)
        dy = max(a[1] - b[3], b[1] - a[3], 0.0)
        return (dx * dx + dy * dy) ** 0.5

    minimum_gap = min(
        rectangle_distance(
            h["projected_bounds"],
            t["projected_bounds"],
        )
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
        "holdout_evaluated_after_training": True,
    }

    # Training-only preflight.
    seed_all(SEED)

    model = SwinIRTerrainShape(scale, offset).to(device)

    sample_x, sample_y, sample_mask = train_ds[0]

    sample_x = sample_x.unsqueeze(0).to(device)
    sample_y = sample_y.unsqueeze(0).to(device)
    sample_mask = sample_mask.unsqueeze(0).to(device)

    model.train()
    output = model(sample_x, sample_y.shape[-2:])
    loss = base.masked_loss(output, sample_y, sample_mask)

    if (
        not torch.isfinite(output).all()
        or not torch.isfinite(loss)
    ):
        raise RuntimeError("SwinIR forward preflight failed.")

    loss.backward()

    if not any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    ):
        raise RuntimeError("SwinIR gradient preflight failed.")

    model.zero_grad(set_to_none=True)

    parameter_count = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("Device:", device)
    print("Training patches:", len(train_entries))
    print("Spatial holdout patches:", len(holdout_entries))
    print("Buffer patches:", len(buffer_entries))
    print("Minimum geometric gap:", f"{minimum_gap:.2f} m")
    print("Training-only fit pixels:", fit_pixels)
    print("Mapped bicubic scale:", scale)
    print("Mapped bicubic offset:", offset)
    print("Calibration: UNVERIFIED_RAW_DN")
    print("Fixed normalization:", normalization)
    print("SwinIR parameters:", parameter_count)
    print(
        "SwinIR preflight PASS | "
        f"output={tuple(output.shape)} | "
        f"loss={loss.item():.8f}"
    )

    # Create a new output directory only after preflight succeeds.
    OUTPUT.mkdir(parents=True)

    (OUTPUT / "normalization.json").write_text(
        json.dumps(normalization, indent=2)
    )
    (OUTPUT / "spatial_split.json").write_text(
        json.dumps(split_report, indent=2)
    )

    # Train SwinIR without accessing holdout archives.
    print("\n========== SWINIR TRAINING ==========", flush=True)

    training_summary = train_model(
        model,
        train_ds,
        device,
        normalization,
        scale,
        offset,
    )

    # Holdout archive access begins only after training finishes.
    holdout_ds = fixed.FixedPairDataset(
        holdout_entries,
        normalization,
    )

    # Load previously trained fixed-normalization comparators.
    # Their checkpoints are read-only.
    cnn = fixed.ControlledCNNOnly(scale, offset).to(device)
    hybrid = fixed.ControlledHybrid(scale, offset).to(device)

    cnn_checkpoint = torch.load(
        fixed.OUTPUT / "cnn_only/epoch_30_model.pt",
        map_location=device,
        weights_only=False,
    )

    hybrid_checkpoint = torch.load(
        fixed.OUTPUT / "hybrid_cnn_swin/epoch_30_model.pt",
        map_location=device,
        weights_only=False,
    )

    swinir_checkpoint = torch.load(
        OUTPUT / "swinir/epoch_30_model.pt",
        map_location=device,
        weights_only=False,
    )

    cnn.load_state_dict(cnn_checkpoint["model_state_dict"])
    hybrid.load_state_dict(hybrid_checkpoint["model_state_dict"])
    model.load_state_dict(swinir_checkpoint["model_state_dict"])

    models = {
        "swinir": model,
        "cnn_only": cnn,
        "hybrid_cnn_swin": hybrid,
    }

    for candidate in models.values():
        candidate.eval()

    print(
        "\n========== FINAL SPATIAL HOLDOUT EVALUATION ==========",
        flush=True,
    )

    results = evaluate_holdout(
        models,
        holdout_ds,
        device,
        scale,
        offset,
    )

    for row, entry in zip(
        results["per_patch"],
        holdout_entries,
    ):
        row["file"] = entry["file"]
        row["source_row"] = entry["source_row"]
        row["source_col"] = entry["source_col"]

    with (OUTPUT / "spatial_holdout_patchwise.csv").open(
        "w",
        newline="",
    ) as f:
        rows = results["per_patch"]
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    comparison = {
        "experiment": "SPATIAL_BLOCK_SWINIR_FIXED_NORMALIZATION",
        "seed": SEED,
        "epochs": EPOCHS,
        "optimizer": "AdamW",
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "architecture": {
            "type": "SwinIR_style_single_channel_terrain_restoration",
            "dimension": DIM,
            "attention_heads": HEADS,
            "transformer_blocks": BLOCKS,
            "window_size": WINDOW_SIZE,
            "mlp_ratio": MLP_RATIO,
            "uses_cnn_feature_branch": False,
            "uses_hybrid_fusion": False,
        },
        "training": training_summary,
        "spatial_holdout": results,
        "spatial_split": split_report,
        "baseline_mapping": {
            "scale": scale,
            "offset": offset,
            "fit_pixels": fit_pixels,
            "scope": "training patches only",
            "physical_calibration": False,
        },
        "normalization": normalization,
        "calibration": "UNVERIFIED_RAW_DN",
        "reference": "LROC NAC BOOSTIMPCT1 3m DTM",
        "one_metre_ground_truth": False,
        "metric_units": "normalized terrain-shape units",
        "scientific_limitations": [
            "Single BOOSTIMPCT1 reference site.",
            "Nine-patch within-site spatial holdout.",
            "Not independent-site validation.",
            "Reference is nominally 3m, not 1m ground truth.",
            "Metrics are normalized terrain-shape units, not metres.",
            "TMC-2 vertical calibration remains unverified.",
            "The output grid is not evidence of true 1m resolution.",
        ],
    }

    (OUTPUT / "comparison.json").write_text(
        json.dumps(comparison, indent=2)
    )

    print("\n========== AGGREGATE HOLDOUT RESULTS ==========")

    for name, metrics in results[
        "aggregate_pixel_weighted_metrics"
    ].items():
        print(
            f"{name:20s} "
            f"MAE={metrics['mae']:.9f} "
            f"RMSE={metrics['rmse']:.9f}"
        )

    print("\nPatch wins:", results["patch_wins"])
    print("Eligible holdout pixels:", results["eligible_holdout_pixels"])
    print("Output directory:", OUTPUT)
    print("EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
