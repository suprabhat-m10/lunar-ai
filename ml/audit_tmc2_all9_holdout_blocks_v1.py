from pathlib import Path
import csv
import importlib.util
import json
import statistics

import numpy as np
import torch
import torch.nn.functional as F


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixed = load_module(
    "all9_fixednorm_audit",
    Path(__file__).with_name(
        "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py"
    ),
)

swinir = load_module(
    "all9_swinir_audit",
    Path(__file__).with_name(
        "train_tmc2_swinir_fixednorm_v1.py"
    ),
)

DATA = fixed.DATA

OUTPUT = (
    Path.home()
    / "LunarAI-ML/reports/tmc2_all9_holdout_block_audit_v1"
)

GRID_ROWS = 8
GRID_COLS = 8
MIN_ELIGIBLE_PIXELS = 100

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


def metrics(pred, target):
    error = (
        np.asarray(pred, dtype=np.float64)
        - np.asarray(target, dtype=np.float64)
    )
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def load_model(cls, checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )
    state = checkpoint["model_state_dict"]

    scale = float(state["baseline_scale"].item())
    offset = float(state["baseline_offset"].item())

    model = cls(scale, offset).to(DEVICE)
    model.load_state_dict(state)
    model.eval()

    return model, scale, offset


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT}"
        )

    manifest = json.loads(
        (DATA / "manifest.json").read_text()
    )

    train_entries = [
        e for e in manifest["patches"]
        if e["source_row"] not in fixed.HOLDOUT_ROWS
        and e["source_row"] not in fixed.BUFFER_ROWS
    ]

    holdout_entries = sorted(
        [
            e for e in manifest["patches"]
            if e["source_row"] in fixed.HOLDOUT_ROWS
        ],
        key=lambda e: e["file"],
    )

    if len(train_entries) != 36:
        raise RuntimeError(
            f"Expected 36 training entries, got {len(train_entries)}"
        )

    if len(holdout_entries) != 9:
        raise RuntimeError(
            f"Expected 9 holdout entries, got {len(holdout_entries)}"
        )

    normalization = fixed.compute_training_normalization(
        train_entries
    )

    cnn, scale, offset = load_model(
        fixed.ControlledCNNOnly,
        fixed.OUTPUT / "cnn_only/epoch_30_model.pt",
    )

    hybrid, hybrid_scale, hybrid_offset = load_model(
        fixed.ControlledHybrid,
        fixed.OUTPUT / "hybrid_cnn_swin/epoch_30_model.pt",
    )

    transformer, swinir_scale, swinir_offset = load_model(
        swinir.SwinIRTerrainShape,
        swinir.OUTPUT / "swinir/epoch_30_model.pt",
    )

    for other_scale, other_offset in (
        (hybrid_scale, hybrid_offset),
        (swinir_scale, swinir_offset),
    ):
        if not np.isclose(scale, other_scale, atol=1e-12, rtol=0):
            raise RuntimeError("Checkpoint baseline scales differ.")
        if not np.isclose(offset, other_offset, atol=1e-12, rtol=0):
            raise RuntimeError("Checkpoint baseline offsets differ.")

    models = {
        "cnn_only": cnn,
        "hybrid_cnn_swin": hybrid,
        "swinir": transformer,
    }

    dataset = fixed.FixedPairDataset(
        holdout_entries,
        normalization,
    )

    all_rows = []
    patch_summaries = []

    print("========== ALL-NINE HOLDOUT BLOCK AUDIT ==========")
    print("Device:", DEVICE)
    print("Training entries:", len(train_entries))
    print("Holdout patches:", len(holdout_entries))
    print("Grid:", f"{GRID_ROWS}x{GRID_COLS}")

    for patch_index, entry in enumerate(holdout_entries):
        x, y, mask = dataset[patch_index]

        x = x.unsqueeze(0).to(DEVICE)
        y = y.squeeze(0).cpu().numpy()
        mask = mask.squeeze(0).cpu().numpy().astype(bool)

        if not mask.any():
            raise RuntimeError(
                f"No eligible pixels in {entry['file']}"
            )

        with torch.no_grad():
            baseline = (
                scale * F.interpolate(
                    x,
                    size=y.shape,
                    mode="bicubic",
                    align_corners=False,
                )
                + offset
            )[0, 0].cpu().numpy()

            predictions = {
                name: model(x, y.shape)[0, 0].cpu().numpy()
                for name, model in models.items()
            }

        if any(p.shape != y.shape for p in predictions.values()):
            raise RuntimeError(
                f"Prediction shape mismatch: {entry['file']}"
            )

        if not all(
            np.isfinite(p).all()
            for p in predictions.values()
        ):
            raise RuntimeError(
                f"Non-finite prediction: {entry['file']}"
            )

        height, width = y.shape
        patch_rows = []

        for block_row in range(GRID_ROWS):
            r0 = block_row * height // GRID_ROWS
            r1 = (block_row + 1) * height // GRID_ROWS

            for block_col in range(GRID_COLS):
                c0 = block_col * width // GRID_COLS
                c1 = (block_col + 1) * width // GRID_COLS

                block_mask = mask[r0:r1, c0:c1]
                count = int(block_mask.sum())

                if count < MIN_ELIGIBLE_PIXELS:
                    continue

                target_values = y[r0:r1, c0:c1][block_mask]
                baseline_values = baseline[r0:r1, c0:c1][block_mask]

                base_metrics = metrics(
                    baseline_values,
                    target_values,
                )

                for name, prediction in predictions.items():
                    pred_values = prediction[r0:r1, c0:c1][block_mask]
                    residual = pred_values - baseline_values
                    error_metrics = metrics(
                        pred_values,
                        target_values,
                    )

                    row = {
                        "patch": entry["file"],
                        "block_row": block_row,
                        "block_col": block_col,
                        "row_start": r0,
                        "row_end": r1,
                        "col_start": c0,
                        "col_end": c1,
                        "eligible_pixels": count,
                        "model": name,
                        "baseline_mae": base_metrics["mae"],
                        "baseline_rmse": base_metrics["rmse"],
                        "prediction_mae": error_metrics["mae"],
                        "prediction_rmse": error_metrics["rmse"],
                        "mae_improvement_vs_baseline": (
                            base_metrics["mae"] - error_metrics["mae"]
                        ),
                        "mae_improvement_percent": (
                            100.0 * (
                                base_metrics["mae"]
                                - error_metrics["mae"]
                            ) / base_metrics["mae"]
                            if base_metrics["mae"] > 0 else 0.0
                        ),
                        "residual_rms": float(
                            np.sqrt(np.mean(residual ** 2))
                        ),
                        "residual_mean": float(np.mean(residual)),
                        "residual_abs_p95": float(
                            np.percentile(np.abs(residual), 95)
                        ),
                    }

                    patch_rows.append(row)
                    all_rows.append(row)

        if not patch_rows:
            raise RuntimeError(
                f"No valid blocks: {entry['file']}"
            )

        by_model = {}

        for name in models:
            selected = [
                r for r in patch_rows if r["model"] == name
            ]

            by_model[name] = {
                "valid_blocks": len(selected),
                "blocks_better_than_bicubic": sum(
                    r["mae_improvement_vs_baseline"] > 0
                    for r in selected
                ),
                "mean_mae_improvement_percent": statistics.mean(
                    r["mae_improvement_percent"] for r in selected
                ),
                "median_mae_improvement_percent": statistics.median(
                    r["mae_improvement_percent"] for r in selected
                ),
                "mean_prediction_mae": statistics.mean(
                    r["prediction_mae"] for r in selected
                ),
                "mean_prediction_rmse": statistics.mean(
                    r["prediction_rmse"] for r in selected
                ),
            }

        patch_keys = {
            (r["block_row"], r["block_col"])
            for r in patch_rows
        }

        direct = {
            "swinir_lower_mae_blocks": 0,
            "hybrid_lower_mae_blocks": 0,
            "hybrid_lower_mae_than_cnn_blocks": 0,
        }

        for br, bc in patch_keys:
            lookup = {
                r["model"]: r
                for r in patch_rows
                if r["block_row"] == br and r["block_col"] == bc
            }

            if len(lookup) != 3:
                continue

            if (
                lookup["swinir"]["prediction_mae"]
                < lookup["hybrid_cnn_swin"]["prediction_mae"]
            ):
                direct["swinir_lower_mae_blocks"] += 1
            elif (
                lookup["hybrid_cnn_swin"]["prediction_mae"]
                < lookup["swinir"]["prediction_mae"]
            ):
                direct["hybrid_lower_mae_blocks"] += 1

            if (
                lookup["hybrid_cnn_swin"]["prediction_mae"]
                < lookup["cnn_only"]["prediction_mae"]
            ):
                direct["hybrid_lower_mae_than_cnn_blocks"] += 1

        patch_summaries.append({
            "patch": entry["file"],
            "shape": list(y.shape),
            "eligible_pixels": int(mask.sum()),
            "valid_blocks": len(patch_keys),
            "models": by_model,
            "direct_comparisons": direct,
        })

        print(
            f"{entry['file']}: "
            f"eligible={int(mask.sum())}, "
            f"blocks={len(patch_keys)}, "
            f"CNN={by_model['cnn_only']['mean_mae_improvement_percent']:.3f}%, "
            f"Hybrid={by_model['hybrid_cnn_swin']['mean_mae_improvement_percent']:.3f}%, "
            f"SwinIR={by_model['swinir']['mean_mae_improvement_percent']:.3f}%"
        )

    # Aggregate block-level results.
    aggregate = {}

    for name in models:
        selected = [
            r for r in all_rows if r["model"] == name
        ]
        improvements = [
            r["mae_improvement_percent"] for r in selected
        ]

        aggregate[name] = {
            "valid_blocks": len(selected),
            "blocks_better_than_bicubic": sum(
                r["mae_improvement_vs_baseline"] > 0
                for r in selected
            ),
            "mean_block_mae_improvement_percent": statistics.mean(
                improvements
            ),
            "median_block_mae_improvement_percent": statistics.median(
                improvements
            ),
            "minimum_block_improvement_percent": min(improvements),
            "maximum_block_improvement_percent": max(improvements),
            "mean_block_prediction_mae": statistics.mean(
                r["prediction_mae"] for r in selected
            ),
            "mean_block_prediction_rmse": statistics.mean(
                r["prediction_rmse"] for r in selected
            ),
        }

    # Direct paired comparisons using identical patch/block coordinates.
    block_lookup = {}

    for row in all_rows:
        key = (
            row["patch"],
            row["block_row"],
            row["block_col"],
        )
        block_lookup.setdefault(key, {})[row["model"]] = row

    direct_counts = {
        "swinir_lower_mae_than_hybrid": 0,
        "hybrid_lower_mae_than_swinir": 0,
        "ties_swinir_hybrid": 0,
        "hybrid_lower_mae_than_cnn": 0,
        "ties_hybrid_cnn": 0,
    }

    for models_at_block in block_lookup.values():
        if len(models_at_block) != 3:
            continue

        s = models_at_block["swinir"]["prediction_mae"]
        h = models_at_block["hybrid_cnn_swin"]["prediction_mae"]
        c = models_at_block["cnn_only"]["prediction_mae"]

        if s < h:
            direct_counts["swinir_lower_mae_than_hybrid"] += 1
        elif h < s:
            direct_counts["hybrid_lower_mae_than_swinir"] += 1
        else:
            direct_counts["ties_swinir_hybrid"] += 1

        if h < c:
            direct_counts["hybrid_lower_mae_than_cnn"] += 1
        elif h == c:
            direct_counts["ties_hybrid_cnn"] += 1

    OUTPUT.mkdir(parents=True)

    csv_path = OUTPUT / "all9_holdout_block_metrics.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(all_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_rows)

    report = {
        "dataset": "tmc2_boostimpct1_geospatial_pairs_v1",
        "device": str(DEVICE),
        "training_entries": len(train_entries),
        "holdout_patch_count": len(holdout_entries),
        "grid": f"{GRID_ROWS}x{GRID_COLS}",
        "minimum_eligible_pixels_per_block": MIN_ELIGIBLE_PIXELS,
        "total_patch_block_coordinates": len(block_lookup),
        "total_model_block_records": len(all_rows),
        "baseline_mapping": {
            "scale": scale,
            "offset": offset,
            "meaning": "Training-only empirical mapping, not physical calibration",
        },
        "metric_units": "Normalized terrain-shape units",
        "aggregate_models": aggregate,
        "direct_paired_block_comparisons": direct_counts,
        "per_patch_results": patch_summaries,
        "limitations": [
            "All nine holdout patches are from one LROC reference site.",
            "Spatial blocks are correlated and are not independent samples.",
            "Reference DTM is nominally 3m, not 1m ground truth.",
            "TMC-2 calibration remains UNVERIFIED_RAW_DN.",
            "Block-level percentages are descriptive, not inferential statistics.",
        ],
    }

    json_path = OUTPUT / "all9_holdout_block_summary.json"
    json_path.write_text(json.dumps(report, indent=2))

    print("\n========== AGGREGATE RESULTS ==========")

    for name, result in aggregate.items():
        print(f"\n{name}")
        for key, value in result.items():
            print(f"  {key}: {value}")

    print("\nDIRECT PAIRED BLOCK COMPARISONS")
    for key, value in direct_counts.items():
        print(f"  {key}: {value}")

    print("\nCSV:", csv_path)
    print("JSON:", json_path)
    print("ALL-NINE HOLDOUT BLOCK AUDIT COMPLETE")


if __name__ == "__main__":
    main()
