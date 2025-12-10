import torch
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from preprocess_for_inference import preprocess_for_inference

from train_cnn_multilabel import (
    EfficientNetMultiLabel,
    STRUCTURE_LABELS,
    LID_TYPE_LABELS,
    N_STRUCTURE,
    cfg
)

def get_val_transform():
    return A.Compose([
        A.Resize(cfg.img_size, cfg.img_size),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])

def decode_multilabel(vec):
    vec = (vec >= 0.5).astype(int)

    structure = []
    lid_type = []

    # structure labels
    for i, name in enumerate(STRUCTURE_LABELS):
        if vec[i] == 1:
            structure.append(name)

    # lid type labels
    offset = N_STRUCTURE
    for j, name in enumerate(LID_TYPE_LABELS):
        if vec[offset + j] == 1:
            lid_type.append(name)

    return {
        "structure": structure,
        "lid_type": lid_type
    }

def predict(img_path):
    img = Image.open(img_path).convert("RGB")
    tensor, _ = preprocess_for_inference(img)

    model = EfficientNetMultiLabel().to(cfg.device)
    model.load_state_dict(torch.load("best_cnn_multilabel.pth"))
    model.eval()

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    return decode_multilabel(probs)


print(predict("datasets/random_images/random_image_2.jpeg"))
