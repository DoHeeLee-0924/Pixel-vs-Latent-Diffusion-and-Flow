"""Frozen BloodMNIST CNN scoring for generated 32×32 images."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from generation_adapter import CLASS_NAMES, DATA, crop_native


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
CHECKPOINT = ROOT / "checkpoints" / "bloodmnist_resnet9_seed42.pt"
UNKNOWN_THRESHOLD = 0.80


def _to_model(images: torch.Tensor) -> torch.Tensor:
    return images.float().div(127.5).sub(1.0)


def load_classifier(device: torch.device):
    """Load the held-out-test CNN without retraining or modifying its weights."""
    gm_root = str(PROJECT / "Generate_Model")
    if gm_root not in sys.path:
        sys.path.insert(0, gm_root)
    from gm.classifier import ResNet9

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Frozen classifier checkpoint is missing: {CHECKPOINT}")
    state = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model = ResNet9(in_ch=3, n_class=len(CLASS_NAMES)).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model


@torch.no_grad()
def score_generated(model, images_32: torch.Tensor, labels: torch.Tensor,
                    device: torch.device, batch: int = 512) -> dict[str, float | int]:
    """Score conditional samples; confidence <0.80 is unknown and not correct."""
    native = crop_native(images_32)
    prediction, confidence = [], []
    for start in range(0, len(native), batch):
        logits = model(_to_model(native[start:start + batch].to(device))).float()
        probability = logits.softmax(dim=1)
        prediction.append(probability.argmax(dim=1).cpu())
        confidence.append(probability.max(dim=1).values.cpu())
    prediction = torch.cat(prediction)
    confidence = torch.cat(confidence)
    labels = labels.cpu()
    unknown = confidence < UNKNOWN_THRESHOLD
    correct = prediction.eq(labels)
    known = ~unknown
    return {
        "raw_argmax_accuracy": float(correct.float().mean()),
        "strict_accuracy": float((correct & known).float().mean()),
        "unknown_rate": float(unknown.float().mean()),
        "known_only_accuracy": float(correct[known].float().mean()) if int(known.sum()) else float("nan"),
        "classified_images": int(known.sum()),
        "unknown_images": int(unknown.sum()),
    }


@torch.no_grad()
def real_test_score(model, device: torch.device) -> dict[str, float | int]:
    """Repeat the exact frozen-CNN score that defines this experiment's target."""
    if not DATA.exists():
        raise FileNotFoundError(f"BloodMNIST data is missing: {DATA}")
    with np.load(DATA, allow_pickle=False) as source:
        images = torch.from_numpy(np.ascontiguousarray(source["test_images"].transpose(0, 3, 1, 2)))
        labels = torch.from_numpy(source["test_labels"].reshape(-1).astype(np.int64))
    # score_generated expects the engine's padded representation.  Padding is
    # immediately cropped inside the function, so no original pixel changes.
    padded = torch.nn.functional.pad(images, (2, 2, 2, 2), mode="reflect")
    return score_generated(model, padded, labels, device)
