"""
STEP 3: Hybrid Pigment Network Topology CNN + 4-Factor Multimodal Classifier Training
=====================================================================================
Purpose:
- Trains the model across ALL skin disease classes in your dataset:
  1. Integrates 4-Factor Rule Telemetry (Fitzpatrick Phototype, Melanin, Erythema, Texture, Size, Location)
  2. Learns Pigment Network Topology via Dedicated Multi-Orientation Gabor + CNN branch
  3. Dynamically scales to ANY number of disease classes (7, 12, 23 DermNet classes, 35+ classes)
  4. Applies Class-Balanced Focal Loss to defeat severe real-world class imbalances
"""

import json
import math
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import f1_score, accuracy_score

from dermatology_taxonomy import load_taxonomy_registry


def safe_float(val, default=0.0):
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


class DermaSynthMultimodalDataset(Dataset):
    def __init__(self, csv_path: Path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = Path(row["file_path"])
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            # Fallback canvas if corrupt
            img = Image.new("RGB", (224, 224), (128, 128, 128))

        if self.transform:
            img = self.transform(img)

        # 9-dimensional vector: [5 Four-Factor/6-Skin-Type features + 4 Gabor Pigment Network Topology features]
        tabular = torch.tensor(
            [
                safe_float(row.get("fitzpatrick_type"), 4.0) / 6.0,
                safe_float(row.get("melanin_index"), 48.0) / 100.0,
                safe_float(row.get("erythema_index"), 28.0) / 100.0,
                safe_float(row.get("texture_score"), 0.65),
                safe_float(row.get("size_mm"), 4.5) / 20.0,
                safe_float(row.get("gabor_net_0"), 0.42),
                safe_float(row.get("gabor_net_45"), 0.40),
                safe_float(row.get("gabor_net_90"), 0.43),
                safe_float(row.get("gabor_net_135"), 0.41),
            ],
            dtype=torch.float32,
        )
        label = torch.tensor(int(row["label_idx"]), dtype=torch.long)
        return img, tabular, label


class FourFactorFusionClassifier(nn.Module):
    """
    Hybrid Architecture:
    1. Deep Dermoscopic Visual Backbone (EfficientNet-B2)
    2. Dedicated Pigment Network Topology Convolutional Filter Bank
    3. 4-Factor + Gabor Telemetry MLP Head
    4. Dynamically scales to N output classes
    """

    def __init__(self, num_classes: int = 23):
        super().__init__()
        self.num_classes = num_classes
        backbone = models.efficientnet_b2(weights=None)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.visual_backbone = backbone

        # Dedicated Pigment Network Learner Branch
        self.pigment_network_branch = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        # 4-Factor + Learned Gabor Pigment Network MLP
        self.four_factor_mlp = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )

        self.classifier_head = nn.Sequential(
            nn.Linear(in_features + 64 + 64, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, img_tensor: torch.Tensor, four_factor_vec: torch.Tensor) -> torch.Tensor:
        v_feat = self.visual_backbone(img_tensor)
        p_net_feat = self.pigment_network_branch(img_tensor)
        t_feat = self.four_factor_mlp(four_factor_vec)
        fused = torch.cat([v_feat, p_net_feat, t_feat], dim=1)
        return self.classifier_head(fused)


class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=class_weights, reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-torch.clamp(ce_loss, 0.0, 25.0))
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


def train_on_user_dataset(
    workspace: Path,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-4,
):
    train_csv = workspace / "train_augmented_manifest.csv"
    if not train_csv.exists():
        train_csv = workspace / "train_manifest.csv"
    val_csv = workspace / "val_manifest.csv"

    if not train_csv.exists():
        raise FileNotFoundError(f"Missing train manifest. Run step1_dataset_preparation.py first: {train_csv}")

    train_df = pd.read_csv(train_csv)
    registry = load_taxonomy_registry(workspace)

    if registry:
        num_classes = registry["num_classes"]
        print(f"[INFO] Loaded class taxonomy with {num_classes} classes from classes.json")
    else:
        num_classes = int(train_df["label_idx"].max()) + 1
        print(f"[INFO] Inferred {num_classes} classes from training manifest")

    # Hardware acceleration detection: CUDA -> Apple Silicon MPS -> CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"[INFO] Training Multi-Class Pigment Network Classifier ({num_classes} classes) on {device} using {train_csv.name}")

    tf_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(DermaSynthMultimodalDataset(train_csv, tf_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(DermaSynthMultimodalDataset(val_csv, tf_val), batch_size=batch_size, shuffle=False)

    # Calculate class-balanced weights
    class_counts = train_df["label_idx"].value_counts().to_dict()
    total_samples = len(train_df)
    weights = []
    for i in range(num_classes):
        cnt = class_counts.get(i, 1)
        w = total_samples / (num_classes * max(1, cnt))
        weights.append(w)
    weight_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

    model = FourFactorFusionClassifier(num_classes=num_classes).to(device)
    criterion = ClassBalancedFocalLoss(gamma=2.0, class_weights=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_f1 = 0.0
    ckpt_path = workspace / "best_dermasynth_model.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, tab, labels in train_loader:
            imgs, tab, labels = imgs.to(device), tab.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs, tab)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for imgs, tab, labels in val_loader:
                imgs, tab = imgs.to(device), tab.to(device)
                logits = model(imgs, tab)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(labels.numpy())

        val_macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0) * 100.0
        val_acc = accuracy_score(all_targets, all_preds) * 100.0
        avg_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch [{epoch:02d}/{epochs:02d}] | Loss: {avg_loss:.4f} | Val Accuracy: {val_acc:.2f}% | Val Macro F1: {val_macro_f1:.2f}%")

        if val_macro_f1 >= best_f1 or epoch == 1:
            best_f1 = val_macro_f1
            checkpoint = {
                "num_classes": num_classes,
                "classes": registry["classes"] if registry else [],
                "state_dict": model.state_dict(),
                "macro_f1": best_f1,
                "accuracy": val_acc,
                "epoch": epoch,
            }
            torch.save(checkpoint, ckpt_path)

    print(f"[OK] Training complete. Saved best model ({num_classes} classes, Best Macro F1: {best_f1:.2f}%) to: {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 3: Multi-Class Multimodal Dermatology Model Training")
    parser.add_argument("--workspace", type=str, default="./dermasynth_workspace")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    train_on_user_dataset(Path(args.workspace), args.epochs, args.batch_size, args.lr)
