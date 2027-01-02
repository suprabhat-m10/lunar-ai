from pathlib import Path
import importlib.util
import json

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path.home() / "LunarAI-ML"
DATA = ROOT / "data/tmc2_ifpasp_multisite_v1"
MODEL_DIR = ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v5_multisite"
CHECKPOINT = MODEL_DIR / "best_validation_model.pt"
REPORT_DIR = ROOT / "reports/tmc2_v5_retrospective_12132"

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


def average_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)

    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = average_rank
        start = end

    return ranks


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if len(a) < 3 or len(b) != len(a):
        return None

    a = a - a.mean()
    b = b - b.mean()
    denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))

    if denominator <= 0:
        return None

    return float(np.dot(a, b) / denominator)


def spearman(a, b):
    return pearson(average_ranks(a), average_ranks(b))


def correlation_metrics(prediction, target, mask):
    valid = mask.astype(bool) & np.isfinite(prediction) & np.isfinite(target)
    p = prediction[valid].astype(np.float64)
    t = target[valid].astype(np.float64)

    if len(p) < 1000:
        raise RuntimeError("Insufficient eligible pixels for correlation.")

    return {
        "eligible_pixels": int(len(p)),
        "elevation_pearson": pearson(p, t),
        "elevation_spearman": spearman(p, t),
        "diagnostic_normalized_rmse": float(np.sqrt(np.mean((p - t) ** 2))),
    }


def gradient_metrics(prediction, target, mask):
    # Compare horizontal and vertical first differences only where
    # both adjacent pixels are eligible.
    mx = mask[:, 1:] & mask[:, :-1]
    my = mask[1:, :] & mask[:-1, :]

    px = prediction[:, 1:] - prediction[:, :-1]
    tx = target[:, 1:] - target[:, :-1]
    py = prediction[1:, :] - prediction[:-1, :]
    ty = target[1:, :] - target[:-1, :]

    valid_x = mx & np.isfinite(px) & np.isfinite(tx)
    valid_y = my & np.isfinite(py) & np.isfinite(ty)

    if valid_x.sum() < 1000 or valid_y.sum() < 1000:
        raise RuntimeError("Insufficient eligible gradient samples.")

    return {
        "horizontal_gradient_pearson": pearson(px[valid_x], tx[valid_x]),
        "vertical_gradient_pearson": pearson(py[valid_y], ty[valid_y]),
        "horizontal_gradient_spearman": spearman(px[valid_x], tx[valid_x]),
        "vertical_gradient_spearman": spearman(py[valid_y], ty[valid_y]),
        "horizontal_gradient_samples": int(valid_x.sum()),
        "vertical_gradient_samples": int(valid_y.sum()),
    }


def compare_one(prediction, bicubic, target, mask):
    return {
        "model": {
            **correlation_metrics(prediction, target, mask),
            **gradient_metrics(prediction, target, mask),
        },
        "mapped_bicubic": {
            **correlation_metrics(bicubic, target, mask),
            **gradient_metrics(bicubic, target, mask),
        },
    }


@torch.no_grad()
def main():
    if REPORT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {REPORT_DIR}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    manifest = json.loads((DATA / "manifest.json").read_text())

    holdout = [
        e for e in manifest["patches"]
        if e["split"] == "test_cluster_holdout_retrospective"
    ]

    if len(holdout) != 12:
        raise RuntimeError(f"Expected 12 holdout patches, found {len(holdout)}")

    if any(e["product"] != "NAC_IFPASP_12132N234124_1" for e in holdout):
        raise RuntimeError("Unexpected product in retrospective holdout.")

    normalization = json.loads((MODEL_DIR / "normalization.json").read_text())
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    checkpoint = torch.load(
        CHECKPOINT, map_location=device, weights_only=False
    )

    if int(checkpoint["epoch"]) != 1:
        raise RuntimeError("Expected the selected epoch-1 checkpoint.")

    mapping = checkpoint["baseline_mapping"]
    scale = float(mapping["scale"])
    offset = float(mapping["offset"])

    model = v2.IntegratedTerrainSRv2(scale, offset).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results = []
    pooled = {
        "model_prediction": [],
        "bicubic_prediction": [],
        "reference": [],
        "mask": [],
    }

    print("RETROSPECTIVE 12132 EVALUATION")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Holdout patches:", len(holdout))
    print("Device:", device)
    print("Reference product: NAC_IFPASP_12132N234124_1")
    print("Calibration: UNVERIFIED_RAW_DN")
    print("Vertical datum: unresolved")
    print("Primary metrics: terrain correlation and gradient correlation")
    print("No training or checkpoint selection will occur.\n")

    for index, entry in enumerate(holdout, 1):
        x, y, mask = trainer.prepare_pair(entry, normalization)
        x, y, mask = x.to(device), y.to(device), mask.to(device)

        prediction_5x = model(x)
        prediction = trainer.area_aggregate(
            prediction_5x, y.shape[-2:]
        )

        bicubic_5x = F.interpolate(
            x,
            size=(x.shape[-2] * 5, x.shape[-1] * 5),
            mode="bicubic",
            align_corners=False,
        )
        bicubic_5x = bicubic_5x * scale + offset
        bicubic = trainer.area_aggregate(
            bicubic_5x, y.shape[-2:]
        )

        p = prediction[0, 0].detach().cpu().numpy()
        b = bicubic[0, 0].detach().cpu().numpy()
        t = y[0, 0].detach().cpu().numpy()
        m = mask[0, 0].detach().cpu().numpy().astype(bool)

        comparison = compare_one(p, b, t, m)

        row = {
            "file": entry["file"],
            "source_row": entry["row"],
            "source_col": entry["col"],
            **comparison,
        }
        results.append(row)

        pooled["model_prediction"].append(p[m])
        pooled["bicubic_prediction"].append(b[m])
        pooled["reference"].append(t[m])
        pooled["mask"].append(np.ones(int(m.sum()), dtype=bool))

        mm = comparison["model"]
        bm = comparison["mapped_bicubic"]

        print(
            f"{index:02d}/12 {entry['file']} | "
            f"Spearman model={mm['elevation_spearman']:.5f} "
            f"bicubic={bm['elevation_spearman']:.5f} | "
            f"grad-X model={mm['horizontal_gradient_pearson']:.5f} "
            f"bicubic={bm['horizontal_gradient_pearson']:.5f} | "
            f"grad-Y model={mm['vertical_gradient_pearson']:.5f} "
            f"bicubic={bm['vertical_gradient_pearson']:.5f}",
            flush=True,
        )

    model_all = np.concatenate(pooled["model_prediction"])
    bicubic_all = np.concatenate(pooled["bicubic_prediction"])
    target_all = np.concatenate(pooled["reference"])
    all_mask = np.ones(len(target_all), dtype=bool)

    # Pool elevation samples only. Gradient metrics are summarized
    # from individual patches to avoid artificial cross-patch neighbours.
    model_all = np.concatenate(pooled["model_prediction"])
    bicubic_all = np.concatenate(pooled["bicubic_prediction"])
    target_all = np.concatenate(pooled["reference"])
    all_mask = np.ones(len(target_all), dtype=bool)

    pooled_model_elevation = correlation_metrics(
        model_all.reshape(1, -1),
        target_all.reshape(1, -1),
        all_mask.reshape(1, -1),
    )
    pooled_bicubic_elevation = correlation_metrics(
        bicubic_all.reshape(1, -1),
        target_all.reshape(1, -1),
        all_mask.reshape(1, -1),
    )

    gradient_keys = (
        "horizontal_gradient_pearson",
        "vertical_gradient_pearson",
        "horizontal_gradient_spearman",
        "vertical_gradient_spearman",
    )

    def median_patch_gradient(method):
        output = {}
        for key in gradient_keys:
            values = [
                row[method][key]
                for row in results
                if row[method][key] is not None
            ]
            output[key] = float(np.median(values)) if values else None
        return output

    pooled_metrics = {
        "model": {
            **pooled_model_elevation,
            **median_patch_gradient("model"),
            "gradient_summary": "median of per-patch correlations",
        },
        "mapped_bicubic": {
            **pooled_bicubic_elevation,
            **median_patch_gradient("mapped_bicubic"),
            "gradient_summary": "median of per-patch correlations",
        },
    }

    def median_metric(key, method):
        values = [
            row[method][key]
            for row in results
            if row[method][key] is not None
        ]
        return float(np.median(values)) if values else None

    summary = {
        "patch_count": len(results),
        "pooled_model": pooled_metrics["model"],
        "pooled_mapped_bicubic": pooled_metrics["mapped_bicubic"],
        "median_patch_metrics": {
            method: {
                key: median_metric(key, method)
                for key in (
                    "elevation_pearson",
                    "elevation_spearman",
                    "horizontal_gradient_pearson",
                    "vertical_gradient_pearson",
                    "horizontal_gradient_spearman",
                    "vertical_gradient_spearman",
                )
            }
            for method in ("model", "mapped_bicubic")
        },
    }

    report = {
        "experiment": "V5 retrospective cluster evaluation",
        "checkpoint_epoch": 1,
        "checkpoint": str(CHECKPOINT),
        "reference_product": "NAC_IFPASP_12132N234124_1",
        "training_reference_product": "NAC_IFPASP_11981N234542_1",
        "holdout_type": "retrospective cluster holdout; not a fresh project-wide test",
        "holdout_patch_count": len(results),
        "calibration": "UNVERIFIED_RAW_DN",
        "vertical_datum": "product-specific details unresolved",
        "encoding": "GDAL Int16 / PDS unsigned declaration conflict unresolved",
        "goodpixel_semantics": "RGB category semantics not independently decoded",
        "metrics_interpretation": (
            "Correlation metrics describe terrain-shape correspondence. "
            "Cross-product normalized RMSE is diagnostic only because "
            "vertical datum and encoding compatibility are unresolved."
        ),
        "instrument_psf_modelled": False,
        "one_metre_ground_truth": False,
        "training_or_selection_on_holdout": False,
        "summary": summary,
        "per_patch": results,
    }

    REPORT_DIR.mkdir(parents=True)
    output = REPORT_DIR / "retrospective_12132_evaluation.json"
    output.write_text(json.dumps(report, indent=2))

    print("\nRETROSPECTIVE EVALUATION COMPLETE")
    print("Patches:", len(results))
    print("Pooled elevation Spearman:")
    print("  V5:", summary["pooled_model"]["elevation_spearman"])
    print("  Bicubic:", summary["pooled_mapped_bicubic"]["elevation_spearman"])
    print("Median patch elevation Spearman:")
    print("  V5:", summary["median_patch_metrics"]["model"]["elevation_spearman"])
    print("  Bicubic:", summary["median_patch_metrics"]["mapped_bicubic"]["elevation_spearman"])
    print("Report:", output)


if __name__ == "__main__":
    main()
