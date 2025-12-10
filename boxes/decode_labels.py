import torch
from typing import Dict, Any
from train_vit_multilabel import (
    LABEL_SPACES,
    LABEL_OFFSET,
)

# Pastikan variabel LABEL_SPACES, LABEL_OFFSET, NUM_LABELS sudah diimport dari training script.


def decode_multilabel_output(probs: torch.Tensor, threshold: float = 0.5) -> Dict[str, Any]:
    """
    Decode vector probabilitas bernilai sigmoid (0–1) menjadi struktur JSON
    sesuai definisi LABEL_SPACES dan LABEL_OFFSET.

    probs: Tensor shape [NUM_LABELS]
    """
    result = {}

    for group, labels in LABEL_SPACES.items():
        start = LABEL_OFFSET[group]
        end = start + len(labels)

        group_probs = probs[start:end]

        # ==== CASE 1: BOOLEAN LABEL (printed, has_window) ====
        if len(labels) == 1:
            # printed: [printed]
            value = group_probs[0].item() >= threshold
            result[group] = value
            continue

        # ==== CASE 2: SINGLE-CHOICE (material, structure, lid_type) ====
        if group in ["material", "structure", "lid_type"]:
            # pilih label dengan probabilitas tertinggi
            idx = torch.argmax(group_probs).item()
            result[group] = labels[idx]
            continue

        # ==== CASE 3: MULTI-LABEL (finishing) ====
        if group == "finishing":
            selected = [
                labels[i]
                for i, p in enumerate(group_probs)
                if p.item() >= threshold
            ]
            # Jika tidak lulus threshold sama sekali, ambil probabilitas tertinggi saja
            if not selected:
                idx = torch.argmax(group_probs).item()
                selected = [labels[idx]]

            result[group] = selected
            continue

    return result
