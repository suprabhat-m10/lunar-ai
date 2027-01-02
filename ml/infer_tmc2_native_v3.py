from pathlib import Path
import argparse
import importlib.util
import json
import sys

import numpy as np
import torch

ROOT = Path.home() / "LUNAR AI"
ML = ROOT / "ml"
ML_ROOT = Path.home() / "LunarAI-ML"

DATA = ML_ROOT / "data/tmc2_native_5m_input_v1"
MODEL_DIR = ML_ROOT / "models/tmc2_integrated_cnn_swin_esrgan_v3_training"
CHECKPOINT = MODEL_DIR / "epoch_30_model.pt"
NORMALIZATION = MODEL_DIR / "normalization.json"

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--limit", type=int, default=0,
                        help="Maximum patches; 0 processes the entire split.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output).expanduser()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")

    for path in (CHECKPOINT, NORMALIZATION, DATA / "manifest.json"):
        if not path.exists():
            raise FileNotFoundError(path)

    v2 = load_module(
        "lunar_v2_native_inference",
        ML / "train_tmc2_integrated_cnn_swin_esrgan_v2.py",
    )

    normalization = json.loads(NORMALIZATION.read_text())
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)

    if state.get("epoch") != 30:
        raise RuntimeError("Expected epoch 30 checkpoint.")
    if state.get("calibration") != "UNVERIFIED_RAW_DN":
        raise RuntimeError("Unexpected calibration metadata.")

    scale = float(state["baseline_mapping"]["scale"])
    offset = float(state["baseline_mapping"]["offset"])

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = v2.IntegratedTerrainSRv2(scale, offset).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()

    source_files = sorted((DATA / args.split).glob("*.npz"))
    if not source_files:
        raise RuntimeError(f"No native patches found in {args.split}.")
    if args.limit > 0:
        source_files = source_files[:args.limit]

    output.mkdir(parents=True)
    input_stats = normalization["input"]
    target_stats = normalization["target"]

    manifest = {
        "model": "Integrated CNN-Swin-ESRGAN v3",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": 30,
        "source_dataset": str(DATA),
        "split": args.split,
        "patch_count": len(source_files),
        "input_normalization": input_stats,
        "output_denormalization": target_stats,
        "baseline_mapping": {"scale": scale, "offset": offset},
        "calibration": "UNVERIFIED_RAW_DN",
        "output_grid": "5x estimated grid",
        "output_units": "BOOSTIMPCT1 reference numerical scale; not certified metres",
        "instrument_psf_modelled": False,
        "uncertainty_head": False,
        "independent_1m_ground_truth_available": False,
        "mask_method": "nearest-neighbour 5x replication of source validity mask",
        "georeferencing": "source pixel-corner transform refined by factor 5",
        "patches": [],
    }

    print("Device:", device)
    print("Split:", args.split)
    print("Patches to process:", len(source_files))
    print("Output:", output)
    print("Output dimensions per patch: 1280 x 1280")
    print("Calibration: UNVERIFIED_RAW_DN")

    with torch.inference_mode():
        for index, source_path in enumerate(source_files, 1):
            with np.load(source_path) as z:
                raw = z["raw_dn"].astype(np.float32)
                mask = z["valid_mask"].astype(bool)
                source_row = int(z["source_row"])
                source_col = int(z["source_col"])
                center_lon = float(z["center_longitude"])
                center_lat = float(z["center_latitude"])
                transform = z["window_transform"].astype(np.float64)

            mask &= np.isfinite(raw)
            if raw.shape != (256, 256) or mask.sum() == 0:
                raise RuntimeError(f"Invalid native patch: {source_path}")

            x = (raw - input_stats["mean"]) / input_stats["std"]
            x[~mask] = 0.0
            tensor = torch.from_numpy(x[None, None]).to(device)

            prediction = model(tensor)

            if prediction.shape != (1, 1, 1280, 1280):
                raise RuntimeError(
                    f"Unexpected output shape {tuple(prediction.shape)} "
                    f"for {source_path.name}"
                )

            prediction = (
                prediction[0, 0].float().cpu().numpy()
                * target_stats["std"] + target_stats["mean"]
            )

            if not np.isfinite(prediction).all():
                raise RuntimeError(f"Non-finite prediction: {source_path.name}")

            output_mask = np.repeat(
                np.repeat(mask.astype(np.uint8), 5, axis=0), 5, axis=1
            )

            # Rasterio Affine tuple: (pixel_x, rotation_x, origin_x,
            #                         rotation_y, pixel_y, origin_y).
            # Preserve origin; refine pixel vectors 5x.
            output_transform = transform.copy()
            output_transform[0] /= 5.0
            output_transform[1] /= 5.0
            output_transform[3] /= 5.0
            output_transform[4] /= 5.0

            output_name = source_path.stem + "_5x_estimate.npz"
            output_path = output / output_name

            np.savez_compressed(
                output_path,
                predicted_reference_scale=prediction.astype(np.float32),
                valid_mask_5x=output_mask,
                source_row=np.int64(source_row),
                source_col=np.int64(source_col),
                center_longitude=np.float64(center_lon),
                center_latitude=np.float64(center_lat),
                source_transform=transform,
                output_transform=output_transform,
                calibration=np.array("UNVERIFIED_RAW_DN"),
                output_grid=np.array("5x estimated grid"),
            )

            manifest["patches"].append({
                "source_file": source_path.name,
                "output_file": output_name,
                "source_row": source_row,
                "source_col": source_col,
                "center_longitude": center_lon,
                "center_latitude": center_lat,
                "output_shape": [1280, 1280],
                "valid_output_pixels": int(output_mask.sum()),
            })

            if index == 1 or index % 25 == 0 or index == len(source_files):
                print(
                    f"{index}/{len(source_files)} | {source_path.name} | "
                    f"prediction range "
                    f"{prediction.min():.3f} to {prediction.max():.3f}"
                )

    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("\nINFERENCE COMPLETE")
    print("Patches:", len(manifest["patches"]))
    print("Output:", output)
    print("No calibrated uncertainty map was generated.")

if __name__ == "__main__":
    main()
