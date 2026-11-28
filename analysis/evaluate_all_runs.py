"""
Loads every trained checkpoint, re-runs test-set inference, and writes a single
JSON of per-run metrics: overall accuracy, macro-OVR AUC, per-class
precision/recall/F1/support, and the confusion matrix.

Overall accuracy alone cannot answer the question this study asks -- whether
inverse-frequency weighting helps the underrepresented classes the original
paper flagged as its main weakness. That needs per-class recall/F1, which the
training loop never recorded, so it is recomputed here from the saved weights.
"""

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets

import albumentations as A
from albumentations.pytorch import ToTensorV2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))
from model import Darma, AlbumentationsTransform  # noqa: E402

IMG_SIZE = 28
BATCH_SIZE = 128

# (label, dataset, num_classes, use_cbam, checkpoint path, technique, epochs)
RUNS = [
    ("dermamnist_baseline", "dermamnist", 7, True,
     "checkpoints/dermamnist_cbam_earlystop_model_cbam_best_size28.pt", "none (early-stopped)", 26),
    ("dermamnist_cbam_combined", "dermamnist", 7, True,
     "checkpoints/dermamnist_cbam_model_cbam_best_size28.pt", "sampler+alpha", 70),
    ("dermamnist_nocbam_alpha", "dermamnist", 7, False,
     "checkpoints/dermamnist_nocbam_model_nocbam_best_size28.pt", "alpha", 70),
    ("dermamnist_cbam_uniform", "dermamnist", 7, True,
     "checkpoints/dermamnist_cbam_uniform_model_cbam_best_size28.pt", "none", 70),
    ("dermamnist_cbam_alpha", "dermamnist", 7, True,
     "checkpoints/dermamnist_cbam_alpha_model_cbam_best_size28.pt", "alpha", 70),
    ("bloodmnist_cbam_alpha", "bloodmnist", 8, True,
     "checkpoints/bloodmnist_cbam_model_cbam_best_size28.pt", "alpha", 70),
    ("bloodmnist_nocbam_alpha", "bloodmnist", 8, False,
     "checkpoints/bloodmnist_nocbam_model_nocbam_best_size28.pt", "alpha", 70),
    ("octmnist_cbam_alpha", "octmnist", 4, True,
     "checkpoints/octmnist_cbam_model_cbam_best_size28.pt", "alpha", 15),
    ("octmnist_nocbam_alpha", "octmnist", 4, False,
     "checkpoints/octmnist_nocbam_model_nocbam_best_size28.pt", "alpha", 15),
]

test_tfms = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])


def evaluate(dataset, num_classes, use_cbam, ckpt_path, device):
    test_dir = os.path.join(PROJECT_ROOT, "data", dataset, "test")
    ds = datasets.ImageFolder(test_dir, transform=AlbumentationsTransform(test_tfms))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = Darma(num_classes=num_classes, use_cbam=use_cbam).to(device)
    model.load_state_dict(torch.load(os.path.join(PROJECT_ROOT, ckpt_path), map_location=device))
    model.eval()

    probs_all, labels_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs, _ = model(images.to(device))
            probs_all.append(torch.softmax(outputs, dim=1).cpu().numpy())
            labels_all.append(labels.numpy())

    probs = np.concatenate(probs_all)
    labels = np.concatenate(labels_all)
    preds = probs.argmax(axis=1)

    prec, rec, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), zero_division=0
    )
    macro_f1 = float(np.mean(f1))
    # Balanced accuracy == macro-averaged recall; the key metric when classes are skewed.
    balanced_acc = float(np.mean(rec))

    return {
        "classes": ds.classes,
        "accuracy": float(accuracy_score(labels, preds) * 100),
        "balanced_accuracy": balanced_acc * 100,
        "macro_f1": macro_f1,
        "auc": float(roc_auc_score(labels, probs, multi_class="ovr")),
        "per_class": {
            c: {"precision": float(prec[i]), "recall": float(rec[i]),
                "f1": float(f1[i]), "support": int(support[i])}
            for i, c in enumerate(ds.classes)
        },
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
    }


def main():
    device = torch.device("cpu")
    results = {}
    for label, dataset, num_classes, use_cbam, ckpt, technique, epochs in RUNS:
        full_ckpt = os.path.join(PROJECT_ROOT, ckpt)
        if not os.path.exists(full_ckpt):
            print(f"SKIP {label}: checkpoint not found ({ckpt})")
            continue
        print(f"Evaluating {label} ...", flush=True)
        r = evaluate(dataset, num_classes, use_cbam, ckpt, device)
        r.update({"dataset": dataset, "use_cbam": use_cbam,
                  "technique": technique, "epochs": epochs})
        results[label] = r
        print(f"  acc={r['accuracy']:.2f}%  bal_acc={r['balanced_accuracy']:.2f}%  "
              f"macro_F1={r['macro_f1']:.4f}  AUC={r['auc']:.4f}", flush=True)

    out = os.path.join(PROJECT_ROOT, "analysis", "per_class_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
