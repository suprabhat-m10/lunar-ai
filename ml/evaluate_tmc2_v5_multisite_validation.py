from pathlib import Path
import importlib.util
import json

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path.home() / "LunarAI-ML"
DATA = ROOT / "data/tmc2_ifpasp_multisite_v1"
MODEL_DIR = ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v5_multisite"
REPORT_DIR = ROOT / "reports/tmc2_v5_multisite_validation_comparison"

HERE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


trainer = load_module(
    "v5_trainer",
    HERE / "train_tmc2_integrated_cnn_swin_esrgan_v5_multisite.py",
)
v2 = load_module(
    "integrated_v2",
    HERE / "train_tmc2_integrated_cnn_swin_esrgan_v2.py",
)


def metrics_add(store, prediction, target, mask):
    valid = mask.bool() & torch.isfinite(target)
    error = prediction[valid] - target[valid]
    store["squared"] += error.square().sum().item()
    store["absolute"] += error.abs().sum().item()
    store["pixels"] += error.numel()


def finish_metrics(store):
    n = store["pixels"]
    return {
        "rmse_normalized": float((store["squared"] / n) ** 0.5),
        "mae_normalized": float(store["absolute"] / n),
        "valid_pixels": int(n),
    }


@torch.no_grad()
def evaluate_checkpoint(path, entries, normalization, device):
    checkpoint = torch.load(
        path, map_location=device, weights_only=False
    )

    mapping = checkpoint["baseline_mapping"]
    scale = float(mapping["scale"])
    offset = float(mapping["offset"])

    model = v2.IntegratedTerrainSRv2(scale, offset).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    totals = {
        "model": {"squared": 0.0, "absolute": 0.0, "pixels": 0},
        "bicubic": {"squared": 0.0, "absolute": 0.0, "pixels": 0},
    }
    per_patch = []

    for entry in entries:
        x, y, mask = trainer.prepare_pair(entry, normalization)
        x, y, mask = x.to(device), y.to(device), mask.to(device)

        prediction_5x = model(x)
        model_reference = trainer.area_aggregate(
            prediction_5x, y.shape[-2:]
        )

        bicubic_5x = F.interpolate(
            x,
            size=(x.shape[-2] * 5, x.shape[-1] * 5),
            mode="bicubic",
            align_corners=False,
        )
        mapped_bicubic_5x = bicubic_5x * scale + offset
        bicubic_reference = trainer.area_aggregate(
            mapped_bicubic_5x, y.shape[-2:]
        )

        patch_model = {"squared": 0.0, "absolute": 0.0, "pixels": 0}
        patch_bicubic = {"squared": 0.0, "absolute": 0.0, "pixels": 0}

        metrics_add(totals["model"], model_reference, y, mask)
        metrics_add(totals["bicubic"], bicubic_reference, y, mask)
        metrics_add(patch_model, model_reference, y, mask)
        metrics_add(patch_bicubic, bicubic_reference, y, mask)

        model_metrics = finish_metrics(patch_model)
        bicubic_metrics = finish_metrics(patch_bicubic)

        per_patch.append({
            "file": entry["file"],
            "source_row": entry["row"],
            "source_col": entry["col"],
            "model": model_metrics,
            "mapped_bicubic": bicubic_metrics,
            "rmse_change_percent": (
                100.0 * (
                    model_metrics["rmse_normalized"]
                    / bicubic_metrics["rmse_normalized"] - 1.0
                )
            ),
        })

    return {
        "checkpoint": str(path),
        "epoch": int(checkpoint["epoch"]),
        "pooled_model": finish_metrics(totals["model"]),
        "pooled_mapped_bicubic": finish_metrics(totals["bicubic"]),
        "per_patch": per_patch,
    }


def main():
    if REPORT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {REPORT_DIR}")

    manifest = json.loads((DATA / "manifest.json").read_text())
    validation = [
        e for e in manifest["patches"]
        if e["split"] == "validation_spatial_band"
        and e["product"] == "NAC_IFPASP_11981N234542_1"
    ]
    if len(validation) != 20:
        raise RuntimeError(f"Expected 20 validation patches, found {len(validation)}")

    normalization = json.loads(
        (MODEL_DIR / "normalization.json").read_text()
    )
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    results = {
        "dataset": "TMC2_IFPASP_MULTISITE_V1",
        "validation_patch_count": len(validation),
        "reference_product": "NAC_IFPASP_11981N234542_1",
        "device": str(device),
        "calibration": "UNVERIFIED_RAW_DN",
        "metrics_units": "normalized reference numeric units; not metres",
        "holdout_opened": False,
        "comparisons": [],
    }

    checkpoints = [
        MODEL_DIR / "best_validation_model.pt",
        MODEL_DIR / "epoch_30_model.pt",
    ]

    for path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)
        result = evaluate_checkpoint(
            path, validation, normalization, device
        )
        results["comparisons"].append(result)

        model_rmse = result["pooled_model"]["rmse_normalized"]
        base_rmse = result["pooled_mapped_bicubic"]["rmse_normalized"]
        change = 100.0 * (model_rmse / base_rmse - 1.0)

        print(
            f"Epoch {result['epoch']:02d} | "
            f"model RMSE={model_rmse:.8f} | "
            f"bicubic RMSE={base_rmse:.8f} | "
            f"change={change:+.4f}%",
            flush=True,
        )

    REPORT_DIR.mkdir(parents=True)
    (REPORT_DIR / "validation_comparison.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\nVALIDATION COMPARISON COMPLETE")
    print("Report:", REPORT_DIR / "validation_comparison.json")
    print("Holdout remained unopened.")


if __name__ == "__main__":
    main()
