"""
train.py

CLI entry point. Wraps model.main() (adapted from the original MedNet.py's __main__ block)
with argparse so you can control image size, epochs, batch size, etc. without editing code.

The original repo's entry point looped over [384, 224, 28] x [cbam, nocbam] = 6 full training
runs back-to-back, hardcoded for a GPU. This script runs ONE configuration per invocation,
defaulting to the CPU-friendly 28x28 setting.

Examples:
    # Default: DermaMNIST, 28x28, CBAM on, 70 epochs (with early stopping, patience=10)
    python src/train.py

    # Quicker sanity-check run
    python src/train.py --epochs 10

    # Ablation: same run without CBAM attention, for comparison
    python src/train.py --no_cbam

    # BloodMNIST instead (remember to run prepare_dataset.py --dataset bloodmnist first,
    # and set --num_classes 8)
    python src/train.py --data_root data/bloodmnist --num_classes 8 --run_name bloodmnist
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import main as run_training  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(
        description="Train MedNet (CBAM-augmented lightweight CNN) on a MedMNIST-derived dataset."
    )
    p.add_argument("--data_root", default="data/dermamnist",
                    help="Root dir with train/val/test subfolders, produced by prepare_dataset.py")
    p.add_argument("--img_size", type=int, default=28,
                    help="Input resolution. 28 = fast/CPU-friendly, matches paper's own ablation. "
                         "224/384 = paper's higher-resolution settings, GPU strongly recommended.")
    p.add_argument("--num_classes", type=int, default=7, help="7 for DermaMNIST, 8 for BloodMNIST, 4 for OCTMNIST")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=70, help="Paper default. Early stopping (patience=10) usually cuts this short.")
    p.add_argument("--runs", type=int, default=1, help="Paper used 3 seeded runs; default 1 for a first CPU pass.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_cbam", action="store_true", help="Disable CBAM attention (ablation, matches paper's 'nocbam' variant)")
    p.add_argument("--run_name", default="dermamnist", help="Prefix used for checkpoint/log filenames")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--tb_dir", default="runs")
    return p.parse_args()


def main():
    args = parse_args()
    train_path = os.path.join(args.data_root, "train")
    val_path = os.path.join(args.data_root, "val")
    test_path = os.path.join(args.data_root, "test")

    for path, name in [(train_path, "train"), (val_path, "val"), (test_path, "test")]:
        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"Missing {name} split at '{path}'.\n"
                f"Did you run prepare_dataset.py first? e.g.\n"
                f"  python src/prepare_dataset.py --dataset dermamnist --size {args.img_size}"
            )

    run_training(
        DATASET_PATH=train_path,
        VALID_PATH=val_path,
        TEST_PATH=test_path,
        IMG_SIZE=args.img_size,
        num_classes=args.num_classes,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_epochs=args.epochs,
        runs=args.runs,
        seed=args.seed,
        use_cbam=not args.no_cbam,
        run_name=args.run_name,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        tb_dir=args.tb_dir,
    )


if __name__ == "__main__":
    main()
