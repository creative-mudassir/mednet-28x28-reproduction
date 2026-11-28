"""
MedNet architecture + training/testing loop.

SOURCE: Adapted from the official code release for
  Ferdous, M., Mahmud, S., & Shimul, M. E. Z. (2025).
  "MedNet: a lightweight attention-augmented CNN for medical image classification."
  Scientific Reports, 15, 41936. https://doi.org/10.1038/s41598-025-25857-w
  Original repo: https://github.com/Md-Ferdous/MedNet (MedNet.py)

CHANGES MADE FROM THE ORIGINAL FILE (documented for transparency in a reproduction project):
  1. Mixed-precision (AMP) is now gated on `device.type == "cuda"`. The original file
     unconditionally used `torch.cuda.amp.autocast()` / `GradScaler()`, which is a no-op-safe
     pattern on CPU as long as `enabled=False` is passed explicitly - the original code did not
     pass this flag, which is harmless on modern PyTorch but we make it explicit here.
  2. The original `main()` default was `batch_size=32 * torch.cuda.device_count()`, which
     evaluates to 0 on a CPU-only machine (no GPUs) and would crash. Default is now a plain
     integer, overridable from the CLI (see train.py).
  3. `alpha_weights` (per-class Focal Loss weighting) was hardcoded as an 8-element tensor
     tuned for the authors' BloodMNIST run. It is now sized automatically to `num_classes`,
     defaulting to uniform weights (1.0 for every class) unless overridden.
  4. Removed the unused `import timm` (never called anywhere in the original file) to avoid
     an unnecessary heavy dependency on a CPU-only laptop.
  5. File/log naming was hardcoded with a "blood_" prefix (leftover from the authors' BloodMNIST
     experiment script). This is now parameterized via `run_name` so it matches whatever dataset
     you actually run (e.g. "dermamnist").
  6. Everything else - the CBAM module, DepthwiseSeparableConv, ResidualDSCBAMBlock, the
     `Darma` model class (this is the authors' internal class name for what the paper calls
     MedNet - kept as-is for fidelity, aliased below as `MedNet`), FocalLoss, EarlyStopping,
     and the train/validate/test loop logic - is unchanged in substance from the original file.
"""

import os
import csv
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets
from torch.utils.data import DataLoader

import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from sklearn.metrics import roc_auc_score


# ============================ #
# Albumentations wrapper
# ============================ #
class AlbumentationsTransform:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        augmented = self.transform(image=image)
        return augmented["image"]


# ============================ #
# Focal Loss
# ============================ #
class FocalLoss(nn.Module):
    def __init__(self, gamma=2, alpha=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            focal_loss = focal_loss * self.alpha[targets]
        return focal_loss.mean() if self.reduction == "mean" else focal_loss.sum()


# ============================ #
# CBAM Attention
# ============================ #
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.sharedMLP = nn.Sequential(
            nn.Linear(in_planes, max(in_planes // ratio, 1)),
            nn.ReLU(),
            nn.Linear(max(in_planes // ratio, 1), in_planes),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_pool = torch.mean(x, dim=(2, 3)).view(b, c)
        max_pool = torch.amax(x, dim=(2, 3)).view(b, c)
        out = self.sigmoid(self.sharedMLP(avg_pool) + self.sharedMLP(max_pool)).view(b, c, 1, 1)
        return x * out


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        out = self.conv(torch.cat([avg_pool, max_pool], dim=1))
        return x * self.sigmoid(out)


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        return self.sa(self.ca(x))


# ============================ #
# Residual + Depthwise Separable Conv
# ============================ #
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.pointwise(self.depthwise(x))))


class ResidualDSCBAMBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, use_cbam=True):
        super().__init__()
        self.conv = nn.Sequential(
            DepthwiseSeparableConv(in_channels, out_channels, stride),
            DepthwiseSeparableConv(out_channels, out_channels),
        )
        self.cbam = CBAM(out_channels) if use_cbam else nn.Identity()
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        return self.cbam(self.conv(x)) + self.shortcut(x)


# ============================ #
# Backbone and model (paper name: MedNet; authors' internal class name: Darma)
# ============================ #
class ResidualCBAMBackbone(nn.Module):
    def __init__(self, in_channels=3, use_cbam=True):
        super().__init__()
        self.stage1 = ResidualDSCBAMBlock(in_channels, 64, 1, use_cbam)
        self.stage2 = ResidualDSCBAMBlock(64, 128, 2, use_cbam)
        self.stage3 = ResidualDSCBAMBlock(128, 256, 2, use_cbam)
        self.stage4 = ResidualDSCBAMBlock(256, 512, 2, use_cbam)
        self.stage5 = ResidualDSCBAMBlock(512, 1024, 2, use_cbam)

    def forward(self, x):
        activations = []
        for stage in [self.stage1, self.stage2, self.stage3, self.stage4, self.stage5]:
            x = stage(x)
            activations.append(x)
        return x, activations


class Darma(nn.Module):
    """This is the authors' internal class name for the architecture the paper calls MedNet."""

    def __init__(self, num_classes, use_cbam=True):
        super().__init__()
        self.backbone = ResidualCBAMBackbone(use_cbam=use_cbam)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.4)
        self.fc1 = nn.Linear(1024, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x, activations = self.backbone(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(self.fc1(x))
        return self.fc2(x), activations


# Friendlier alias matching the paper's terminology.
MedNet = Darma


# ============================ #
# Early Stopping
# ============================ #
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_acc):
        if self.best_score is None:
            self.best_score = val_acc
        elif val_acc < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_acc
            self.counter = 0


# ============================ #
# Utilities
# ============================ #
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Seed set to {seed}")


# ============================ #
# Train + Validate
# ============================ #
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, writer,
                 IMG_SIZE, use_cbam, num_epochs, run, run_name, checkpoint_dir, log_dir):
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    cbam_flag = "cbam" if use_cbam else "nocbam"
    best_val_acc = 0.0
    early_stopping = EarlyStopping(patience=10, min_delta=0.001)
    start_time = time.time()

    train_loss_list, val_loss_list, train_acc_list, val_acc_list = [], [], [], []

    epoch_csv = f"{run_name}_epoch_log.csv"
    os.makedirs(log_dir, exist_ok=True)
    epoch_csv_path = os.path.join(log_dir, epoch_csv)
    if not os.path.exists(epoch_csv_path):
        with open(epoch_csv_path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["IMG_SIZE", "Use_CBAM", "Run", "Epoch", "Train_Loss", "Val_Loss", "Train_Acc", "Val_Acc"]
            )

    best_ckpt_path = os.path.join(checkpoint_dir, f"{run_name}_model_{cbam_flag}_best_size{IMG_SIZE}.pt")

    for epoch in range(num_epochs):
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}]", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs, _ = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix(loss=loss.item(), acc=100 * correct / total)

        scheduler.step()
        train_acc = 100 * correct / total
        avg_train_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs, _ = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = 100 * correct / total
        avg_val_loss = val_loss / len(val_loader)

        train_loss_list.append(avg_train_loss)
        val_loss_list.append(avg_val_loss)
        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)

        if writer is not None:
            writer.add_scalar("Loss/train", avg_train_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("Loss/val", avg_val_loss, epoch)
            writer.add_scalar("Accuracy/val", val_acc, epoch)

        with open(epoch_csv_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [IMG_SIZE, cbam_flag, run, epoch + 1, avg_train_loss, avg_val_loss, train_acc, val_acc]
            )

        print(f"Epoch {epoch + 1:03d} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save(model.state_dict(), best_ckpt_path)

        early_stopping(val_acc)
        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break

    duration = time.time() - start_time
    print(f"Training complete. Best Val Accuracy: {best_val_acc:.2f}% | Time: {duration / 60:.2f} min")
    return best_val_acc, duration, best_ckpt_path


# ============================ #
# Test
# ============================ #
def test_model(model, test_loader, criterion, device):
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0.0
    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images, labels = images.to(device), labels.to(device)
            outputs, _ = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(probs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    acc = float(np.mean(np.array(all_preds) == np.array(all_labels)) * 100)
    try:
        auc = roc_auc_score(np.array(all_labels), np.array(all_probs), multi_class="ovr")
    except ValueError:
        auc = float("nan")
    avg_test_loss = total_loss / len(test_loader)
    return acc, auc, avg_test_loss


# ============================ #
# Main Runner
# ============================ #
def main(DATASET_PATH, VALID_PATH, TEST_PATH, IMG_SIZE, num_classes,
         batch_size=64, lr=3e-4, weight_decay=1e-4, num_epochs=70, runs=1,
         seed=42, use_cbam=True, run_name="dermamnist",
         checkpoint_dir="checkpoints", log_dir="logs", tb_dir="runs", alpha_weights=None):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    cbam_flag = "cbam" if use_cbam else "nocbam"

    os.makedirs(log_dir, exist_ok=True)
    run_csv = os.path.join(log_dir, f"{run_name}_results_log.csv")
    if not os.path.exists(run_csv):
        with open(run_csv, "w", newline="") as f:
            csv.writer(f).writerow(
                ["Run", "IMG_SIZE", "Use_CBAM", "Best_Val_Acc", "Test_Acc", "Test_AUC", "Test_Loss", "Train_Time(min)"]
            )

    for run in range(runs):
        print(f"\n===== Run {run + 1}/{runs} | CBAM: {use_cbam} | IMG_SIZE: {IMG_SIZE} =====")
        set_seed(seed + run)

        model = Darma(num_classes=num_classes, use_cbam=use_cbam).to(device)
        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs for training...")
            model = nn.DataParallel(model)

        if alpha_weights is None:
            weights = torch.ones(num_classes).to(device)
        else:
            weights = torch.tensor(alpha_weights, dtype=torch.float32).to(device)
        criterion = FocalLoss(gamma=2, alpha=weights)

        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)

        tb_writer = SummaryWriter(log_dir=os.path.join(tb_dir, f"{run_name}_{cbam_flag}_{IMG_SIZE}_run{run + 1}"))

        train_tfms = A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.ShiftScaleRotate(0.1, 0.1, 20, p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
        test_tfms = A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

        train_dataset = datasets.ImageFolder(DATASET_PATH, transform=AlbumentationsTransform(train_tfms))
        val_dataset = datasets.ImageFolder(VALID_PATH, transform=AlbumentationsTransform(test_tfms))
        test_dataset = datasets.ImageFolder(TEST_PATH, transform=AlbumentationsTransform(test_tfms))

        num_workers = 0 if device.type == "cpu" else 4
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        best_val_acc, duration, best_ckpt_path = train_model(
            model, train_loader, val_loader, criterion, optimizer, scheduler,
            device, tb_writer, IMG_SIZE, use_cbam, num_epochs, run + 1,
            run_name, checkpoint_dir, log_dir,
        )

        model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
        acc, auc, test_loss = test_model(model, test_loader, criterion, device)

        with open(run_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [run + 1, IMG_SIZE, use_cbam, f"{best_val_acc:.2f}", f"{acc:.2f}",
                 f"{auc:.4f}", f"{test_loss:.4f}", f"{duration / 60:.2f}"]
            )

        print(f"\n>>> Run {run + 1} test results: Accuracy={acc:.2f}%  AUC={auc:.4f}  Loss={test_loss:.4f}")
        tb_writer.close()
