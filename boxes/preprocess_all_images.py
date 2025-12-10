import os
from rembg import remove
from PIL import Image
import numpy as np

INPUT_DIR = "datasets/images"
OUTPUT_DIR = "datasets/preprocessed"
OUTPUT_SIZE = 224
BG_COLOR = (200, 200, 200)  # abu-abu muda


def crop_foreground(pil_img):
    """Crop hanya area foreground berdasarkan alpha mask rembg."""
    rgba = remove(pil_img).convert("RGBA")
    arr = np.array(rgba)
    alpha = arr[:, :, 3]

    coords = np.column_stack(np.where(alpha > 10))
    if coords.size == 0:
        # fallback: jika gagal crop, pakai gambar asli
        return pil_img.convert("RGB")

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    # crop
    cropped_rgba = rgba.crop((x0, y0, x1, y1))

    # tempel ke background abu-abu
    bg = Image.new("RGBA", cropped_rgba.size, (*BG_COLOR, 255))
    merged = Image.alpha_composite(bg, cropped_rgba).convert("RGB")

    return merged


def pad_to_square(img_np, size, bg_color=(200,200,200)):
    """Resize keep aspect ratio + padding abu-abu agar menjadi size x size."""
    h, w = img_np.shape[:2]
    scale = size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)

    img_resized = np.array(
        Image.fromarray(img_np).resize((new_w, new_h), Image.LANCZOS)
    )

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:, :] = bg_color

    top = (size - new_h) // 2
    left = (size - new_w) // 2

    canvas[top : top + new_h, left : left + new_w] = img_resized
    return canvas


def preprocess_image(pil_img):
    """Crop foreground → pad → return final 224x224 numpy."""
    cropped = crop_foreground(pil_img)
    cropped_np = np.array(cropped)

    squared = pad_to_square(cropped_np, OUTPUT_SIZE, BG_COLOR)
    return squared


def preprocess_all():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files = [f for f in os.listdir(INPUT_DIR)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    print(f"Processing {len(files)} images...")

    for idx, fname in enumerate(files, 1):
        in_path = os.path.join(INPUT_DIR, fname)
        out_path = os.path.join(OUTPUT_DIR, fname)

        try:
            pil_img = Image.open(in_path)
            processed_np = preprocess_image(pil_img)
            Image.fromarray(processed_np).save(out_path)

            print(f"[{idx}/{len(files)}] Saved: {out_path}")

        except Exception as e:
            print(f"ERROR on {fname}: {e}")


if __name__ == "__main__":
    preprocess_all()
