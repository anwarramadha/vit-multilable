import os
import json
from dataclasses import dataclass
from typing import List, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import timm
from torchvision import transforms
from tqdm.auto import tqdm
from PIL import Image


# =========================
# 1. KONFIGURASI DATASET
# =========================

# Label space yang kita sepakati
LABEL_SPACES: Dict[str, List[str]] = {
    "material": ["kraft", "duplex", "ivory"],
    "structure": ["mailer_box", "fold_box", "sleeve_box"],
    "lid_type": [
        "window_lid",
        "gable_handle",
        "four_corner",
        "food_pail",
        "mailer"
    ],
    # untuk printed dan has_window kita buat 1 dimensi masing-masing
    "printed": ["printed"],
    "has_window": ["has_window"],
}

# Flatten jadi 1 vector multi-label
ALL_LABELS: List[str] = []
LABEL_OFFSET: Dict[str, int] = {}  # offset index per group

offset = 0
for group, values in LABEL_SPACES.items():
    LABEL_OFFSET[group] = offset
    ALL_LABELS.extend([f"{group}:{v}" for v in values])
    offset += len(values)

NUM_LABELS = len(ALL_LABELS)


@dataclass
class Config:
    dataset_root: str = "datasets"
    images_dir: str = "datasets/preprocessed"
    labels_path: str = "datasets/labels.jsonl"
    model_name: str = "vit_base_patch16_224"
    img_size: int = 224
    batch_size: int = 8
    num_epochs: int = 10
    lr: float = 3e-5
    weight_decay: float = 1e-4
    train_split: float = 0.9
    num_workers: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


cfg = Config()


# =========================
# 2. DATASET KUSTOM
# =========================

class BoxMultiLabelDataset(Dataset):
    def __init__(self, images_dir: str, labels_path: str, transform=None):
        self.images_dir = images_dir
        self.transform = transform
        self.samples = []

        # Baca labels.jsonl
        with open(labels_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                self.samples.append(item)

        print(f"Loaded {len(self.samples)} samples from {labels_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def _encode_labels(self, item: Dict[str, Any]) -> torch.Tensor:
        """
        Encode fields:
        - material: ["kraft"]
        - structure: ["cake_box"]
        - lid_type: ["tuck_in"]
        - printed: bool
        - has_window: bool

        Menjadi vector multi-hot panjang NUM_LABELS
        """
        vec = torch.zeros(NUM_LABELS, dtype=torch.float32)

        # material (1 pilihan)
        if "material" in item:
            for val in item["material"]:
                idx = LABEL_OFFSET["material"] + LABEL_SPACES["material"].index(val)
                vec[idx] = 1.0

        # structure (1 pilihan)
        if "structure" in item:
            for val in item["structure"]:
                idx = LABEL_OFFSET["structure"] + LABEL_SPACES["structure"].index(val)
                vec[idx] = 1.0

        # lid_type (1 pilihan)
        if "lid_type" in item:
            for val in item["lid_type"]:
                idx = LABEL_OFFSET["lid_type"] + LABEL_SPACES["lid_type"].index(val)
                vec[idx] = 1.0

        return vec

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        img_name = item["image"]
        img_path = os.path.join(self.images_dir, img_name)

        # Load image
        img = Image.open(img_path).convert("RGB")
        # img = remove(img)
        # img = img.convert("RGBA")
        # white_bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        # img = Image.alpha_composite(white_bg, img).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        labels = self._encode_labels(item)
        return img, labels


# =========================
# 3. MODEL ViT MULTI-LABEL
# =========================

class ViTMultiLabel(nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        # pakai timm.create_model
        self.backbone = timm.create_model(
            model_name,
            pretrained=True,
            num_classes=num_labels,  # langsung output num_labels
        )

    def forward(self, x):
        # Output logits (belum sigmoid)
        return self.backbone(x)


# =========================
# 4. TRAINING & VALIDATION
# =========================

def get_transforms(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        # Normalisasi standar ImageNet
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    epoch_loss = 0.0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * images.size(0)

    return epoch_loss / len(loader.dataset)


def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    epoch_loss = 0.0

    # bisa ditambah metric seperti mAP, F1, dll
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Val", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)
            epoch_loss += loss.item() * images.size(0)

    return epoch_loss / len(loader.dataset)


def main():
    device = cfg.device
    print(f"Using device: {device}")

    transform = get_transforms(cfg.img_size)

    dataset = BoxMultiLabelDataset(
        images_dir=cfg.images_dir,
        labels_path=cfg.labels_path,
        transform=transform,
    )


    n_train = int(cfg.train_split * len(dataset))
    n_val = len(dataset) - n_train
    print(f"Dataset split: {n_train} train / {n_val} val")
    train_dataset, val_dataset = random_split(dataset, [n_train, n_val])

    # Split train/val
    train_ds = train_dataset
    val_ds = val_dataset
    print(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    model = ViTMultiLabel(cfg.model_name, NUM_LABELS).to(device)

    # Multi-label → pakai BCEWithLogitsLoss
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    best_val_loss = float("inf")
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, cfg.num_epochs + 1):
        print(f"\nEpoch {epoch}/{cfg.num_epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = eval_one_epoch(model, val_loader, criterion, device)

        print(f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join("checkpoints", "vit_multilabel_best.pth")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg.__dict__,
                    "label_spaces": LABEL_SPACES,
                },
                ckpt_path,
            )
            print(f"✅ Best model saved to {ckpt_path}")

    print("Training finished.")


if __name__ == "__main__":
    main()
