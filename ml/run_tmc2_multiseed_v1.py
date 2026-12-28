from pathlib import Path
import argparse
import importlib.util
import json
import sys

import torch


ROOT = Path.home() / "LunarAI-ML"
DATA = ROOT / "data/tmc2_boostimpct1_geospatial_pairs_v1"
OUTPUT_ROOT = ROOT / "models/tmc2_multiseed_v1"

SEEDS = [20261228, 20261229, 20261230]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def preflight():
    manifest_path = DATA / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text())

    checks = {
        "pair_count": manifest.get("pair_count") == 51,
        "same_projected_footprint":
            manifest.get("same_projected_footprint") is True,
        "one_metre_ground_truth":
            manifest.get("one_metre_ground_truth") is False,
        "patch_count": len(manifest.get("patches", [])) == 51,
    }

    if not all(checks.values()):
        raise RuntimeError(f"Manifest checks failed: {checks}")

    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Refusing to reuse existing experiment root: {OUTPUT_ROOT}"
        )

    hybrid_path = Path(__file__).with_name(
        "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py"
    )
    swinir_path = Path(__file__).with_name(
        "train_tmc2_swinir_fixednorm_v1.py"
    )

    if not hybrid_path.is_file() or not swinir_path.is_file():
        raise FileNotFoundError("Original training script missing.")

    print("========== MULTI-SEED PREFLIGHT ==========")
    print("Manifest checks:", checks)
    print("Seeds:", SEEDS)
    print("Epochs per architecture: 30")
    print("Training/holdout/buffer: 36/9/6")
    print("Output root:", OUTPUT_ROOT)
    print("MPS available:", torch.backends.mps.is_available())
    print("Original scripts: present")
    print("Existing output root: absent")
    print("PREFLIGHT PASS")


def run_seed(seed):
    print(f"\n{'=' * 65}")
    print(f"STARTING MATCHED EXPERIMENT — SEED {seed}")
    print(f"{'=' * 65}", flush=True)

    seed_root = OUTPUT_ROOT / f"seed_{seed}"
    hybrid_output = seed_root / "cnn_hybrid"
    swinir_output = seed_root / "swinir"

    if seed_root.exists():
        raise FileExistsError(seed_root)


    hybrid_path = Path(__file__).with_name(
        "train_tmc2_hybrid_cnn_swin_fixednorm_v1.py"
    )
    hybrid = load_module(f"hybrid_seed_{seed}", hybrid_path)

    hybrid.SEED = seed
    hybrid.OUTPUT = hybrid_output

    print("\n========== CNN-ONLY + HYBRID TRAINING ==========")
    hybrid.main()

    if not (
        hybrid_output / "cnn_only/epoch_30_model.pt"
    ).is_file():
        raise RuntimeError("CNN checkpoint missing.")

    if not (
        hybrid_output / "hybrid_cnn_swin/epoch_30_model.pt"
    ).is_file():
        raise RuntimeError("Hybrid checkpoint missing.")

    swinir_path = Path(__file__).with_name(
        "train_tmc2_swinir_fixednorm_v1.py"
    )
    swinir = load_module(f"swinir_seed_{seed}", swinir_path)

    swinir.SEED = seed
    swinir.OUTPUT = swinir_output

    # SwinIR imports a separate copy of the fixed-normalization
    # module. Point its read-only comparator loading at this seed's
    # newly trained CNN and Hybrid checkpoints.
    swinir.fixed.OUTPUT = hybrid_output

    # Hybrid uses seed + epoch (epochs 1..30).
    # SwinIR uses seed + epoch (epochs 0..29).
    # Shift only the SwinIR shuffle generator seed by one;
    # leave its model initialization seed unchanged.
    original_train_model = swinir.train_model

    def aligned_train_model(*args, **kwargs):
        original_seed = swinir.SEED
        swinir.SEED = seed + 1
        try:
            return original_train_model(*args, **kwargs)
        finally:
            swinir.SEED = original_seed

    swinir.train_model = aligned_train_model

    print("\n========== SWINIR TRAINING + THREE-MODEL EVALUATION ==========")
    swinir.main()

    comparison_path = swinir_output / "comparison.json"
    if not comparison_path.is_file():
        raise RuntimeError("Three-model comparison report missing.")

    comparison = json.loads(comparison_path.read_text())

    record = {
        "seed": seed,
        "hybrid_output": str(hybrid_output),
        "swinir_output": str(swinir_output),
        "evaluation": comparison["spatial_holdout"],
        "shuffle_seed_policy": (
            "Matched per epoch: seed+1 through seed+30"
        ),
        "initialization_seed": seed,
    }

    (seed_root / "seed_summary.json").write_text(
        json.dumps(record, indent=2)
    )

    print(f"\nSEED {seed} COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate configuration without training.",
    )
    args = parser.parse_args()

    preflight()

    if args.preflight:
        return

    OUTPUT_ROOT.mkdir(parents=True)

    metadata = {
        "experiment": "TMC2_MATCHED_MULTI_SEED_V1",
        "seeds": SEEDS,
        "epochs": 30,
        "training_holdout_buffer": [36, 9, 6],
        "reference": "LROC NAC BOOSTIMPCT1 nominal 3m DTM",
        "calibration": "UNVERIFIED_RAW_DN",
        "metric_units": "normalized terrain-shape units",
        "one_metre_ground_truth": False,
        "independent_site_validation": False,
        "shuffle_sequences_matched": True,
        "original_experiment_directories_modified": False,
    }

    (OUTPUT_ROOT / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    for seed in SEEDS:
        run_seed(seed)

    print("\nALL MULTI-SEED EXPERIMENTS COMPLETE")
    print("Results:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
