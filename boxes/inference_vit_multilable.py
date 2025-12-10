import torch
from PIL import Image
from train_vit_multilabel import (
    ViTMultiLabel,
    NUM_LABELS,
    get_transforms,
    cfg,
)
from decode_labels import decode_multilabel_output
from PIL import Image

# Load model
ckpt = torch.load("checkpoints/vit_multilabel_best.pth", map_location="cpu")
model = ViTMultiLabel(cfg.model_name, NUM_LABELS)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

transform = get_transforms(cfg.img_size)

# remove background
path = "datasets/random_images/download.jpeg"
img = Image.open(path).convert("RGB")
 # Pastikan mode RGBA
# img = img.convert("RGBA")

# img = remove(img)

# Buat background putih
# white_bg = Image.new("RGBA", img.size, (255, 255, 255, 255))

# Gabungkan foreground & white background
# final_img = Image.alpha_composite(white_bg, img).convert("RGB")
img = transform(img).unsqueeze(0)

with torch.no_grad():
    logits = model(img)
    probs = torch.sigmoid(logits)[0]  # [num_labels]

# threshold
threshold = 0.5
pred_indices = (probs >= threshold).nonzero(as_tuple=True)[0].tolist()

print("Predicted attributes:")
for idx in pred_indices:
    print(f"- {idx}: prob={probs[idx].item():.3f}")

decoded_output = decode_multilabel_output(probs, threshold=threshold)
print("\nDecoded output:")
print(decoded_output)