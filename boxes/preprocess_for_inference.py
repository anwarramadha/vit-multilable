from rembg import remove
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
import cv2

IMG_SIZE = 224  # atur sesuai training
RGB_COLOR_GRAY = (200, 200, 200)  # abu-abu muda

import numpy as np
from PIL import Image

def pad_to_square(img, size, bg_color=(200,200,200)):
    """
    img: numpy array (H,W,3)
    size: final size, e.g. 224
    """

    h, w = img.shape[:2]

    # Resize keeping aspect ratio
    scale = size / max(h, w)
    new_h = int(h * scale)
    new_w = int(w * scale)

    img_resized = np.array(Image.fromarray(img).resize((new_w, new_h), Image.LANCZOS))

    # Prepare square canvas
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:, :] = bg_color

    # Center the resized image
    top = (size - new_h) // 2
    left = (size - new_w) // 2

    canvas[top:top+new_h, left:left+new_w] = img_resized

    return canvas


# Transform setelah crop
inference_transform = A.Compose([
    A.LongestMaxSize(max_size=IMG_SIZE),
    A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),
    ToTensorV2(),
])


def preprocess_for_inference(pil_img):
    """
    1. remove background → RGBA
    2. crop bounding box dari alpha mask
    3. tempel ke background abu-abu
    4. resize + padding
    5. normalize + tensor
    """

    # Step 1 — rembg
    rgba = remove(pil_img).convert("RGBA")
    arr = np.array(rgba)

    # Step 2 — crop berdasarkan alpha channel
    alpha = arr[:, :, 3]
    coords = np.column_stack(np.where(alpha > 10))

    if len(coords) == 0:
        raise ValueError("Tidak ditemukan foreground — rembg gagal.")

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    # Crop foreground only
    cropped_rgba = rgba.crop((x0, y0, x1, y1))

    # Step 3 — tempel ke background abu-abu
    bg = Image.new("RGBA", cropped_rgba.size, (*RGB_COLOR_GRAY, 255))
    merged = Image.alpha_composite(bg, cropped_rgba).convert("RGB")

    # Step 4 — Albumentations resize + pad
    img_np = np.array(merged)

    img_square = pad_to_square(img_np, size=IMG_SIZE, bg_color=RGB_COLOR_GRAY)

    tensor = inference_transform(image=img_square)["image"]
    tensor = tensor.unsqueeze(0)

    return tensor, merged  # merged = gambar setelah crop (bisa kamu save)

def save_preprocessed_image(tensor, save_path):
    """
    tensor: [1,3,224,224] hasil preprocess_for_inference
    """
    img = tensor.squeeze(0).cpu().numpy()  # [3,224,224]

    # unnormalize supaya warna kembali seperti foto
    mean = np.array([0.485, 0.456, 0.406]).reshape(3,1,1)
    std  = np.array([0.229, 0.224, 0.225]).reshape(3,1,1)

    img = img * std + mean
    img = img.clip(0,1)

    img = (img * 255).astype(np.uint8)
    img = img.transpose(1,2,0)  # CHW → HWC

    Image.fromarray(img).save(save_path)
    print(f"Saved final preprocessed image: {save_path}")
