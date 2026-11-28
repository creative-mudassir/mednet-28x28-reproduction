"""
Generates one training notebook per (dataset, cbam variant) run.

Extends the paper's own reproduction to all three MedMNIST datasets it uses
(DermaMNIST, BloodMNIST, OCTMNIST) at 28x28, with both CBAM and no-CBAM
variants (6 notebooks total) -- matching the paper's own ablation structure.

Two deliberate departures from plain train.py, per user request:
  1. Class-imbalance handling (the paper's own stated future work): a
     WeightedRandomSampler over the training set AND inverse-frequency
     FocalLoss alpha weights, combined.
  2. Early stopping disabled (monkeypatched to a no-op) so the full epoch
     budget always runs to completion instead of stopping at a plateau.
     OCTMNIST gets a smaller fixed epoch budget (15) instead, sized to its
     ~14x larger training set (97k vs ~7-12k images) -- not early stopping,
     just a smaller fixed budget so a single run stays practical.

src/model.py itself is not modified; the notebooks monkeypatch model.tqdm
and model.EarlyStopping after import, the same pattern already used in
train_dermamnist.ipynb to silence per-batch progress bars.
"""

import os
import nbformat as nbf

NOTEBOOKS_DIR = os.path.dirname(os.path.abspath(__file__))

RUNS = [
    # Controls added to de-confound imbalance technique from CBAM and epoch budget:
    # both hold architecture (CBAM on) and budget (70 epochs, no early stopping) fixed.
    {"dataset": "dermamnist", "num_classes": 7, "use_cbam": True, "epochs": 70, "technique": "none",
     "suffix": "_uniform"},
    {"dataset": "dermamnist", "num_classes": 7, "use_cbam": True, "epochs": 70, "technique": "alpha_only",
     "suffix": "_alpha"},
]


def build_notebook(dataset, num_classes, use_cbam, epochs, technique="both", suffix=""):
    use_sampler = technique in ("both", "sampler_only")
    use_alpha = technique in ("both", "alpha_only")
    cbam_flag = "cbam" if use_cbam else "nocbam"
    run_name = f"{dataset}_{cbam_flag}{suffix}"
    title = dataset.replace("mnist", "MNIST").capitalize() if False else dataset
    display_name = {"dermamnist": "DermaMNIST", "bloodmnist": "BloodMNIST", "octmnist": "OCTMNIST"}[dataset]

    nb = nbf.v4.new_notebook()
    cells = []

    technique_desc = {
        "both": "- A `WeightedRandomSampler` over the training set, so minority classes "
                "are seen as often as majority classes.\n"
                "- Inverse-frequency FocalLoss `alpha` weights (instead of uniform).\n",
        "alpha_only": "- Inverse-frequency FocalLoss `alpha` weights (instead of uniform). "
                      "The natural (unmodified) sampling distribution is kept — no "
                      "oversampling — after an earlier combined-technique run on "
                      "DermaMNIST showed the sampler + alpha together over-corrected "
                      "(val accuracy plateaued far below the un-weighted baseline, a "
                      "classic overfit-to-oversampled-minority-images signature).\n",
        "sampler_only": "- A `WeightedRandomSampler` over the training set, so minority "
                        "classes are seen as often as majority classes. Uniform FocalLoss "
                        "alpha (no additional loss reweighting).\n",
        "none": "- **None — this is the control run.** Uniform FocalLoss alpha and the "
                "natural sampling distribution, exactly as in the original paper. It exists "
                "to isolate the effect of the imbalance techniques from the effects of CBAM "
                "and of the epoch budget, which are held fixed across this comparison.\n",
    }[technique]

    cells.append(nbf.v4.new_markdown_cell(
        f"# MedNet on {display_name} (28x28, {'CBAM' if use_cbam else 'no CBAM'}) "
        f"— Extended Reproduction\n\n"
        f"Extends *MedNet: a lightweight attention-augmented CNN for medical image "
        f"classification* (Ferdous et al., 2025) to {display_name}, reusing "
        f"`src/model.py` unchanged.\n\n"
        f"**Change(s) from the base reproduction, addressing the paper's own "
        f"stated future work** (class imbalance, since Focal Loss alone left "
        f"underrepresented classes weak):\n"
        f"{technique_desc}\n"
        f"**Early stopping is disabled** (monkeypatched to a no-op) so the full "
        f"epoch budget ({epochs} epochs{' — capped due to OCTMNIST being ~14x larger than DermaMNIST/BloodMNIST' if dataset == 'octmnist' else ''}) "
        f"always runs to completion.\n\n"
        f"Run: **{display_name}**, CBAM = **{use_cbam}**, epochs = **{epochs}**, "
        f"imbalance technique = **{technique}**."
    ))

    cells.append(nbf.v4.new_markdown_cell("## 1. Setup"))
    cells.append(nbf.v4.new_code_cell(
        "import os\n"
        "import sys\n"
        "\n"
        "def find_project_root(start):\n"
        "    d = os.path.abspath(start)\n"
        "    for _ in range(6):\n"
        "        if os.path.isdir(os.path.join(d, \"src\")) and os.path.isfile(os.path.join(d, \"requirements.txt\")):\n"
        "            return d\n"
        "        parent = os.path.dirname(d)\n"
        "        if parent == d:\n"
        "            break\n"
        "        d = parent\n"
        "    raise RuntimeError(f\"Could not locate project root starting from {start}\")\n"
        "\n"
        "PROJECT_ROOT = find_project_root(os.getcwd())\n"
        "SRC_DIR = os.path.join(PROJECT_ROOT, \"src\")\n"
        "if SRC_DIR not in sys.path:\n"
        "    sys.path.append(SRC_DIR)\n"
        "os.chdir(PROJECT_ROOT)\n"
        "\n"
        "import torch\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "\n"
        "print(\"Project root:\", PROJECT_ROOT)\n"
        "print(\"Torch:\", torch.__version__)\n"
        "device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n"
        "print(\"Device:\", device)"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        f"## 2. Dataset — {display_name} at 28x28\n\n"
        f"Downloads (or reuses a cached copy of) {display_name} via the `medmnist` "
        f"package and exports it into the `ImageFolder` layout `model.py` expects."
    ))
    cells.append(nbf.v4.new_code_cell(
        f"DATASET = \"{dataset}\"\n"
        f"IMG_SIZE = 28\n"
        f"NUM_CLASSES = {num_classes}\n"
        "\n"
        "DATA_ROOT = os.path.join(PROJECT_ROOT, \"data\", DATASET)\n"
        "train_dir = os.path.join(DATA_ROOT, \"train\")\n"
        "val_dir = os.path.join(DATA_ROOT, \"val\")\n"
        "test_dir = os.path.join(DATA_ROOT, \"test\")\n"
        "\n"
        "if not (os.path.isdir(train_dir) and os.path.isdir(val_dir) and os.path.isdir(test_dir)):\n"
        "    print(\"Dataset not found locally — downloading and exporting now...\")\n"
        "    import medmnist\n"
        "    from medmnist import INFO\n"
        "    from prepare_dataset import export_split, safe_name\n"
        "\n"
        "    os.makedirs(os.path.join(PROJECT_ROOT, \"data\", \"_medmnist_cache\"), exist_ok=True)\n"
        "    info = INFO[DATASET]\n"
        "    DataClass = getattr(medmnist, info[\"python_class\"])\n"
        "    class_names = [safe_name(info[\"label\"][str(i)]) for i in range(len(info[\"label\"]))]\n"
        "    for split in [\"train\", \"val\", \"test\"]:\n"
        "        ds = DataClass(split=split, download=True, size=IMG_SIZE,\n"
        "                        root=os.path.join(PROJECT_ROOT, \"data\", \"_medmnist_cache\"))\n"
        "        counts = export_split(ds, split, DATA_ROOT, class_names)\n"
        "        print(f\"  {split}: {len(ds)} images -> {counts}\")\n"
        "else:\n"
        "    print(\"Found existing dataset at\", DATA_ROOT)\n"
        "\n"
        "class_names = sorted(os.listdir(train_dir))\n"
        "print(f\"\\nClasses ({len(class_names)}):\")\n"
        "class_counts = {}\n"
        "for c in class_names:\n"
        "    n_train = len(os.listdir(os.path.join(train_dir, c)))\n"
        "    n_val = len(os.listdir(os.path.join(val_dir, c)))\n"
        "    n_test = len(os.listdir(os.path.join(test_dir, c)))\n"
        "    class_counts[c] = n_train\n"
        "    print(f\"  {c:65s} train={n_train:5d}  val={n_val:5d}  test={n_test:5d}\")"
    ))

    cells.append(nbf.v4.new_markdown_cell("### 2a. Sample images"))
    cells.append(nbf.v4.new_code_cell(
        "from PIL import Image\n"
        "\n"
        "fig, axes = plt.subplots(1, len(class_names), figsize=(2.6 * len(class_names), 2.8))\n"
        "for ax, c in zip(axes, class_names):\n"
        "    class_dir = os.path.join(train_dir, c)\n"
        "    sample_file = sorted(os.listdir(class_dir))[0]\n"
        "    img = Image.open(os.path.join(class_dir, sample_file))\n"
        "    ax.imshow(img)\n"
        "    ax.set_title(c, fontsize=7)\n"
        "    ax.axis(\"off\")\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 3. Model, class-imbalance handling, data loaders\n\n"
        "Uses `src/model.py`'s classes/functions unmodified. Two changes for class "
        "imbalance (the paper's own stated future work):\n"
        "- `WeightedRandomSampler` (inverse class-frequency sample weights) for the "
        "training loader.\n"
        "- Inverse-frequency `alpha` passed into `FocalLoss` (instead of uniform "
        "weights).\n\n"
        "Also monkeypatches `model.tqdm` (silence per-batch progress bars — clean "
        "per-epoch output) and `model.EarlyStopping` (no-op — never stops early, "
        "so the full epoch budget always completes). `src/model.py` itself is "
        "untouched."
    ))
    cells.append(nbf.v4.new_code_cell(
        "import torch.nn as nn\n"
        "import torch.optim as optim\n"
        "import albumentations as A\n"
        "from albumentations.pytorch import ToTensorV2\n"
        "from torchvision import datasets\n"
        "from torch.utils.data import DataLoader, WeightedRandomSampler\n"
        "\n"
        "import model as _model_module\n"
        "from model import (\n"
        "    Darma, FocalLoss, AlbumentationsTransform, train_model, test_model, set_seed,\n"
        ")\n"
        "\n"
        "# --- Keep only epoch-level summary prints (silence per-batch progress bars) ---\n"
        "from tqdm import tqdm as _tqdm\n"
        "def _silent_tqdm(*args, **kwargs):\n"
        "    kwargs[\"disable\"] = True\n"
        "    return _tqdm(*args, **kwargs)\n"
        "_model_module.tqdm = _silent_tqdm\n"
        "\n"
        "# --- Disable early stopping: never trigger, run the full epoch budget ---\n"
        "class _NoEarlyStopping:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        self.early_stop = False\n"
        "    def __call__(self, *args, **kwargs):\n"
        "        pass\n"
        "_model_module.EarlyStopping = _NoEarlyStopping\n"
        "\n"
        f"BATCH_SIZE = 64\n"
        f"LR = 3e-4\n"
        f"WEIGHT_DECAY = 1e-4\n"
        f"NUM_EPOCHS = {epochs}\n"
        f"SEED = 42\n"
        f"USE_CBAM = {use_cbam}\n"
        f"RUN_NAME = \"{run_name}\"\n"
        "CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, \"checkpoints\")\n"
        "LOG_DIR = os.path.join(PROJECT_ROOT, \"logs\")\n"
        "TB_DIR = os.path.join(PROJECT_ROOT, \"runs\")\n"
        "\n"
        "set_seed(SEED)\n"
        "\n"
        "model = Darma(num_classes=NUM_CLASSES, use_cbam=USE_CBAM).to(device)\n"
        "n_params = sum(p.numel() for p in model.parameters())\n"
        "print(f\"Model parameters: {n_params:,} ({n_params / 1e6:.2f}M)\")\n"
        "\n"
        "counts_by_idx = [class_counts[c] for c in class_names]  # ImageFolder sorts classes the same way\n"
        "print(\"Per-class train counts:\", dict(zip(class_names, counts_by_idx)))\n"
        "\n"
        f"USE_ALPHA = {use_alpha}\n"
        "if USE_ALPHA:\n"
        "    # Inverse-frequency FocalLoss alpha (normalized to mean 1)\n"
        "    inv_freq = np.array([1.0 / c for c in counts_by_idx])\n"
        "    alpha_weights = inv_freq / inv_freq.mean()\n"
        "    print(\"FocalLoss alpha (inverse-frequency, normalized):\", np.round(alpha_weights, 3))\n"
        "    weights_t = torch.tensor(alpha_weights, dtype=torch.float32).to(device)\n"
        "else:\n"
        "    weights_t = torch.ones(NUM_CLASSES).to(device)\n"
        "    print(\"FocalLoss alpha: uniform (imbalance handled via sampler only)\")\n"
        "criterion = FocalLoss(gamma=2, alpha=weights_t)\n"
        "\n"
        "optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)\n"
        "scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)\n"
        "\n"
        "train_tfms = A.Compose([\n"
        "    A.Resize(IMG_SIZE, IMG_SIZE),\n"
        "    A.HorizontalFlip(p=0.5),\n"
        "    A.VerticalFlip(p=0.5),\n"
        "    A.RandomBrightnessContrast(p=0.2),\n"
        "    A.ShiftScaleRotate(0.1, 0.1, 20, p=0.5),\n"
        "    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),\n"
        "    ToTensorV2(),\n"
        "])\n"
        "test_tfms = A.Compose([\n"
        "    A.Resize(IMG_SIZE, IMG_SIZE),\n"
        "    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),\n"
        "    ToTensorV2(),\n"
        "])\n"
        "\n"
        "train_dataset = datasets.ImageFolder(train_dir, transform=AlbumentationsTransform(train_tfms))\n"
        "val_dataset = datasets.ImageFolder(val_dir, transform=AlbumentationsTransform(test_tfms))\n"
        "test_dataset = datasets.ImageFolder(test_dir, transform=AlbumentationsTransform(test_tfms))\n"
        "\n"
        f"USE_SAMPLER = {use_sampler}\n"
        "if USE_SAMPLER:\n"
        "    # WeightedRandomSampler: inverse-frequency sample weights (oversample minority classes)\n"
        "    sample_weights = [1.0 / counts_by_idx[label] for _, label in train_dataset.samples]\n"
        "    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)\n"
        "else:\n"
        "    sampler = None\n"
        "    print(\"Sampler: natural (unmodified) class distribution (imbalance handled via alpha only)\")\n"
        "\n"
        "num_workers = 0 if device.type == \"cpu\" else 4\n"
        "train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,\n"
        "                           shuffle=(sampler is None), num_workers=num_workers)\n"
        "val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers)\n"
        "test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers)\n"
        "\n"
        "print(f\"Train/Val/Test batches: {len(train_loader)}/{len(val_loader)}/{len(test_loader)}\")"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        f"## 4. Train\n\n"
        f"One summary line per epoch. Early stopping disabled — runs the full "
        f"{epochs}-epoch budget."
    ))
    cells.append(nbf.v4.new_code_cell(
        "from torch.utils.tensorboard import SummaryWriter\n"
        "\n"
        "cbam_flag = \"cbam\" if USE_CBAM else \"nocbam\"\n"
        "tb_writer = SummaryWriter(log_dir=os.path.join(TB_DIR, f\"{RUN_NAME}_{IMG_SIZE}_notebook\"))\n"
        "\n"
        "best_val_acc, duration, best_ckpt_path = train_model(\n"
        "    model, train_loader, val_loader, criterion, optimizer, scheduler,\n"
        "    device, tb_writer, IMG_SIZE, USE_CBAM, NUM_EPOCHS, run=1,\n"
        "    run_name=RUN_NAME, checkpoint_dir=CHECKPOINT_DIR, log_dir=LOG_DIR,\n"
        ")\n"
        "tb_writer.close()\n"
        "\n"
        "print(f\"\\nBest validation accuracy: {best_val_acc:.2f}%\")\n"
        "print(f\"Training time: {duration / 60:.2f} min\")\n"
        "print(f\"Best checkpoint: {best_ckpt_path}\")"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 5. Training curves"))
    cells.append(nbf.v4.new_code_cell(
        "import pandas as pd\n"
        "\n"
        "epoch_log_path = os.path.join(LOG_DIR, f\"{RUN_NAME}_epoch_log.csv\")\n"
        "hist = pd.read_csv(epoch_log_path)\n"
        "hist = hist[hist[\"Run\"] == 1]\n"
        "\n"
        "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
        "axes[0].plot(hist[\"Epoch\"], hist[\"Train_Loss\"], label=\"Train Loss\")\n"
        "axes[0].plot(hist[\"Epoch\"], hist[\"Val_Loss\"], label=\"Val Loss\")\n"
        "axes[0].set_xlabel(\"Epoch\"); axes[0].set_ylabel(\"Loss\"); axes[0].legend(); axes[0].set_title(\"Loss\")\n"
        "\n"
        "axes[1].plot(hist[\"Epoch\"], hist[\"Train_Acc\"], label=\"Train Acc\")\n"
        "axes[1].plot(hist[\"Epoch\"], hist[\"Val_Acc\"], label=\"Val Acc\")\n"
        "axes[1].set_xlabel(\"Epoch\"); axes[1].set_ylabel(\"Accuracy (%)\"); axes[1].legend(); axes[1].set_title(\"Accuracy\")\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 6. Test set evaluation — final accuracy / AUC"))
    cells.append(nbf.v4.new_code_cell(
        "model.load_state_dict(torch.load(best_ckpt_path, map_location=device))\n"
        "test_acc, test_auc, test_loss = test_model(model, test_loader, criterion, device)\n"
        "\n"
        "print(\"=\" * 50)\n"
        f"print(f\"FINAL TEST RESULTS ({display_name}, 28x28, CBAM={{USE_CBAM}})\")\n"
        "print(\"=\" * 50)\n"
        "print(f\"Test Accuracy : {test_acc:.2f}%\")\n"
        "print(f\"Test AUC      : {test_auc:.4f}\")\n"
        "print(f\"Test Loss     : {test_loss:.4f}\")\n"
        "\n"
        "results_csv = os.path.join(LOG_DIR, f\"{RUN_NAME}_results_log.csv\")\n"
        "import csv\n"
        "if not os.path.exists(results_csv):\n"
        "    with open(results_csv, \"w\", newline=\"\") as f:\n"
        "        csv.writer(f).writerow(\n"
        "            [\"Run\", \"IMG_SIZE\", \"Use_CBAM\", \"Best_Val_Acc\", \"Test_Acc\", \"Test_AUC\", \"Test_Loss\", \"Train_Time(min)\"]\n"
        "        )\n"
        "with open(results_csv, \"a\", newline=\"\") as f:\n"
        "    csv.writer(f).writerow(\n"
        "        [1, IMG_SIZE, USE_CBAM, f\"{best_val_acc:.2f}\", f\"{test_acc:.2f}\",\n"
        "         f\"{test_auc:.4f}\", f\"{test_loss:.4f}\", f\"{duration / 60:.2f}\"]\n"
        "    )"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 7. Confusion matrix"))
    cells.append(nbf.v4.new_code_cell(
        "from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay\n"
        "\n"
        "model.eval()\n"
        "all_preds, all_labels = [], []\n"
        "with torch.no_grad():\n"
        "    for images, labels in test_loader:\n"
        "        images = images.to(device)\n"
        "        outputs, _ = model(images)\n"
        "        preds = torch.argmax(outputs, dim=1).cpu().numpy()\n"
        "        all_preds.extend(preds)\n"
        "        all_labels.extend(labels.numpy())\n"
        "\n"
        "cm = confusion_matrix(all_labels, all_preds)\n"
        "fig, ax = plt.subplots(figsize=(8, 8))\n"
        "disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)\n"
        "disp.plot(ax=ax, xticks_rotation=90, colorbar=False)\n"
        f"plt.title(\"{display_name} test set confusion matrix ({{'CBAM' if USE_CBAM else 'no CBAM'}})\")\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "MedNet venv", "language": "python", "name": "mednet-venv"},
        "language_info": {"name": "python", "version": "3.12.0"},
    }
    return nb, run_name


if __name__ == "__main__":
    for run in RUNS:
        nb, run_name = build_notebook(run["dataset"], run["num_classes"], run["use_cbam"], run["epochs"],
                                       run.get("technique", "both"), run.get("suffix", ""))
        out_path = os.path.join(NOTEBOOKS_DIR, f"train_{run_name}.ipynb")
        nbf.write(nb, out_path)
        print(f"Wrote {out_path}")
