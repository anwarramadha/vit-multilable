import os
import json
import numpy as np
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm


# ===========================
# 1. LABEL DEFINITIONS
# ===========================

STRUCTURE_LABELS = ["mailer_box", "fold_box", "sleeve_box"]

LID_TYPE_LABELS = [
  "window_lid",
  "gable_handle",
  "four_corner",
  "food_pail",
  "mailer"
]

N_STRUCTURE = len(STRUCTURE_LABELS)
N_LID = len(LID_TYPE_LABELS)

NUM_LABELS = N_STRUCTURE + N_LID  # multi-label output


# ===========================
# 2. CONFIG
# ===========================

@dataclass
class Config:
    dataset_root: str = "datasets"
    images_dir: str = "datasets/preprocessed"
    labels_path: str = "datasets/labels.jsonl"

    img_size: int = 224
    batch_size: int = 8
    num_epochs: int = 30
    lr: float = 3e-4
    num_workers: int = 4

    train_val_split: float = 0.1  # 10% validation
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


cfg = Config()


# ===========================
# 3. DATASET CLASS
# ===========================

def encode_multilabel(structure_list, lid_list):
    vec = np.zeros(NUM_LABELS, dtype=np.float32)

    # encode structure
    for s in structure_list:
        idx = STRUCTURE_LABELS.index(s)
        vec[idx] = 1.0

    # encode lid type
    offset = N_STRUCTURE
    for l in lid_list:
        idx = offset + LID_TYPE_LABELS.index(l)
        vec[idx] = 1.0

    return vec


class BoxDataset(Dataset):
    def __init__(self, samples, images_dir, transform=None):
        self.samples = samples
        self.images_dir = images_dir
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        img = Image.open(os.path.join(self.images_dir, item["image"])).convert("RGB")
        img = np.array(img)

        if self.transform:
            img = self.transform(image=img)["image"]

        target = encode_multilabel(
            item["structure"],
            item["lid_type"]
        )

        return img, torch.tensor(target, dtype=torch.float32)


# ===========================
# 4. TRANSFORMS
# ===========================
def get_train_transform():
    return A.Compose([
        A.RandomResizedCrop(
            size=(cfg.img_size, cfg.img_size),
            scale=(0.8, 1.0),
            ratio=(0.75, 1.333),
            p=1.0
        ),

        A.HorizontalFlip(p=0.5),

        A.ShiftScaleRotate(
            shift_limit=0.03,
            scale_limit=0.05,
            rotate_limit=10,
            p=0.6
        ),

        A.RandomBrightnessContrast(0.2, 0.2, p=0.7),
        A.ColorJitter(0.15, 0.15, 0.15, 0.05, p=0.4),

        A.GaussNoise(p=0.2),
        A.ImageCompression(quality_lower=70, quality_upper=100, p=0.3),

        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),

        ToTensorV2(),
    ])

def get_val_transform():
    return A.Compose([
        A.Resize(
            height=cfg.img_size,
            width=cfg.img_size
        ),

        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),

        ToTensorV2(),
    ])

# ===========================
# 5. MODEL
# ===========================

class EfficientNetMultiLabel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            num_classes=NUM_LABELS  # multi-label
        )

    def forward(self, x):
        return self.model(x)


# ===========================
# 6. TRAINING LOOP
# ===========================

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(imgs)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)

    return total_loss / len(loader.dataset)


def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            logits = model(imgs)
            loss = criterion(logits, labels)

            total_loss += loss.item() * imgs.size(0)

    return total_loss / len(loader.dataset)


# ===========================
# 7. MAIN TRAINING
# ===========================

def main():
    # load samples
    with open(cfg.labels_path, "r") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    # split
    train_samples, val_samples = train_test_split(
        samples,
        test_size=cfg.train_val_split,
        shuffle=True
    )

    train_ds = BoxDataset(train_samples, cfg.images_dir, transform=get_train_transform())
    val_ds = BoxDataset(val_samples, cfg.images_dir, transform=get_val_transform())

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    # model
    model = EfficientNetMultiLabel().to(cfg.device)

    # loss (multi-label)
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    best_val = 9999

    for epoch in range(cfg.num_epochs):
        print(f"\nEpoch {epoch+1}/{cfg.num_epochs}")

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, cfg.device)
        val_loss = eval_one_epoch(model, val_loader, criterion, cfg.device)

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "best_cnn_multilabel.pth")
            print("✅ Saved best model")

    print("Training finished!")


if __name__ == "__main__":
    main()
