"""
prepare_dataset.py

NOT part of the original MedNet repository (https://github.com/Md-Ferdous/MedNet).

The original repo's `preprocessing.py` expects a generic folder of raw images already
organized by class, and does not know about MedMNIST specifically. Since the paper's
Table 1 reports results on DermaMNIST/BloodMNIST/OCTMNIST at 28x28, 224x224 and 384x384,
this script downloads a chosen MedMNIST dataset (via the official `medmnist` pip package)
and converts it into the `torchvision.datasets.ImageFolder` layout that model.py's
`main()` expects:

    data/<dataset>/train/<class_name>/*.png
    data/<dataset>/val/<class_name>/*.png
    data/<dataset>/test/<class_name>/*.png

Usage:
    python src/prepare_dataset.py --dataset dermamnist --size 28
    python src/prepare_dataset.py --dataset bloodmnist --size 28
    python src/prepare_dataset.py --dataset octmnist --size 28

This matches the three MedMNIST datasets used in the paper. Default is DermaMNIST at
28x28, which is the fastest option on a CPU-only laptop and is one of the exact
configurations the paper itself reports in its resolution ablation (Table 1).
"""

import argparse
import os

import medmnist
from medmnist import INFO


def safe_name(s: str) -> str:
    return s.strip().replace(" ", "_").replace("/", "-")


def export_split(dataset, split_name: str, out_root: str, class_names):
    split_dir = os.path.join(out_root, split_name)
    os.makedirs(split_dir, exist_ok=True)

    counts = {}
    for i in range(len(dataset)):
        img, label = dataset[i]
        # medmnist labels come back as a length-1 array for single-label tasks
        label_idx = int(label[0]) if hasattr(label, "__len__") else int(label)
        class_folder = os.path.join(split_dir, class_names[label_idx])
        os.makedirs(class_folder, exist_ok=True)
        img.save(os.path.join(class_folder, f"{split_name}_{i:05d}.png"))
        counts[class_names[label_idx]] = counts.get(class_names[label_idx], 0) + 1

    return counts


def main():
    parser = argparse.ArgumentParser(description="Convert a MedMNIST dataset into ImageFolder format.")
    parser.add_argument("--dataset", default="dermamnist",
                         choices=["dermamnist", "bloodmnist", "octmnist"],
                         help="Which MedMNIST dataset to prepare (the three used in the MedNet paper).")
    parser.add_argument("--size", type=int, default=28, choices=[28, 64, 128, 224],
                         help="MedMNIST image resolution. 28 is fastest and matches the paper's "
                              "own low-resolution ablation - recommended for CPU-only laptops.")
    parser.add_argument("--out", default="data", help="Output root directory.")
    args = parser.parse_args()

    info = INFO[args.dataset]
    DataClass = getattr(medmnist, info["python_class"])
    class_names = [safe_name(info["label"][str(i)]) for i in range(len(info["label"]))]

    out_root = os.path.join(args.out, args.dataset)
    print(f"Dataset: {args.dataset} | Classes ({len(class_names)}): {class_names}")
    print(f"Downloading + exporting at {args.size}x{args.size} to: {out_root}")

    for split in ["train", "val", "test"]:
        ds = DataClass(split=split, download=True, size=args.size, root=os.path.join(args.out, "_medmnist_cache"))
        counts = export_split(ds, split, out_root, class_names)
        print(f"  {split}: {len(ds)} images -> {counts}")

    print("\nDone.")
    print(f"Pass this as --data_root when training: {out_root}")
    print(f"Pass this as --num_classes when training: {len(class_names)}")


if __name__ == "__main__":
    main()
