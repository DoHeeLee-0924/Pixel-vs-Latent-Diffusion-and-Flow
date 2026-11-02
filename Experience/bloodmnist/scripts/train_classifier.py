"""Train a held-out-test ResNet-9 baseline for the official BloodMNIST split."""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / "Generate_Model"))
from gm.classifier import ResNet9  # noqa: E402

DATA = ROOT / "data" / "bloodmnist.npz"
CHECKPOINT = ROOT / "checkpoints" / "bloodmnist_resnet9_seed42.pt"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CLASS_NAMES = [
    "Basophil", "Eosinophil", "Erythroblast", "Immature granulocyte",
    "Lymphocyte", "Monocyte", "Neutrophil", "Platelet",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load(split: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(DATA, allow_pickle=False) as source:
        images = source[f"{split}_images"].transpose(0, 3, 1, 2)
        labels = source[f"{split}_labels"].reshape(-1)
    # Keep the official native 28×28 values; no resize or interpolation.
    x = torch.from_numpy(np.ascontiguousarray(images)).to(device)
    y = torch.from_numpy(labels.astype(np.int64)).to(device)
    return x, y


def to_model(x: torch.Tensor) -> torch.Tensor:
    return x.float().div(127.5).sub(1.0)


def augment(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Small translation and horizontal/vertical flips preserve cell identity."""
    batch, channels, height, width = x.shape
    padded = F.pad(x, (3, 3, 3, 3), mode="reflect")
    offset_y = torch.randint(0, 7, (batch,), generator=generator, device=x.device)
    offset_x = torch.randint(0, 7, (batch,), generator=generator, device=x.device)
    rows = (offset_y[:, None] + torch.arange(height, device=x.device))[..., None]
    rows = rows[:, None].expand(batch, channels, height, width + 6)
    cropped = torch.take_along_dim(padded, rows, dim=2)
    columns = (offset_x[:, None] + torch.arange(width, device=x.device))[:, None, None, :]
    columns = columns.expand(batch, channels, height, width)
    cropped = torch.take_along_dim(cropped, columns, dim=3)
    horizontal = torch.rand(batch, generator=generator, device=x.device) < .5
    vertical = torch.rand(batch, generator=generator, device=x.device) < .5
    cropped = torch.where(horizontal[:, None, None, None], cropped.flip(-1), cropped)
    return torch.where(vertical[:, None, None, None], cropped.flip(-2), cropped)


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    probabilities: list[torch.Tensor] = []
    for start in range(0, len(x), batch):
        logits = model(to_model(x[start:start + batch])).float()
        probabilities.append(logits.softmax(dim=1))
    probability = torch.cat(probabilities)
    return probability.argmax(dim=1), probability.max(dim=1).values


def make_confusion(true: np.ndarray, predicted: np.ndarray, path: Path) -> None:
    matrix = confusion_matrix(true, predicted, labels=np.arange(len(CLASS_NAMES)), normalize="true") * 100
    figure, axis = plt.subplots(figsize=(9, 8), constrained_layout=True)
    image = axis.imshow(matrix, vmin=0, vmax=100, cmap="Blues")
    figure.colorbar(image, ax=axis, label="actual-class percentage")
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=40, ha="right")
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_xlabel("CNN prediction")
    axis.set_ylabel("Actual BloodMNIST class")
    axis.set_title("BloodMNIST ResNet-9: independent test confusion matrix")
    for row in range(len(CLASS_NAMES)):
        for column in range(len(CLASS_NAMES)):
            color = "white" if matrix[row, column] > 60 else "black"
            axis.text(column, row, f"{matrix[row, column]:.1f}", ha="center", va="center", fontsize=8, color=color)
    figure.savefig(path, dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    if not torch.cuda.is_available() and arguments.device.startswith("cuda"):
        raise RuntimeError("CUDA is unavailable. Run with the PyTorch CUDA 12.8 environment.")
    if not DATA.exists():
        raise FileNotFoundError(f"Download BloodMNIST first: {DATA}")
    set_seed(arguments.seed)
    device = torch.device(arguments.device)
    train_x, train_y = load("train", device)
    val_x, val_y = load("val", device)
    test_x, test_y = load("test", device)
    model = ResNet9(in_ch=3, n_class=len(CLASS_NAMES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    total_steps = arguments.epochs * int(np.ceil(len(train_x) / arguments.batch))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, total_steps=total_steps, pct_start=.2)
    generator = torch.Generator(device=device).manual_seed(arguments.seed)
    best_accuracy, best_epoch, best_state = -1.0, -1, None
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()
    for epoch in range(1, arguments.epochs + 1):
        model.train()
        total_loss = 0.0
        for _ in range(int(np.ceil(len(train_x) / arguments.batch))):
            index = torch.randint(0, len(train_x), (arguments.batch,), device=device, generator=generator)
            x = augment(to_model(train_x[index]), generator)
            y = train_y[index]
            optimizer.zero_grad(set_to_none=True)
            # FP32 is intentional here.  The shared RTX A6000 host returned
            # a cuBLAS BF16 error under concurrent jobs; this small baseline
            # fits comfortably in full precision and remains deterministic.
            loss = F.cross_entropy(model(x), y, label_smoothing=.05)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        validation_prediction, _ = predict(model, val_x)
        validation_accuracy = float((validation_prediction == val_y).float().mean())
        history.append({"epoch": epoch, "train_loss": total_loss / int(np.ceil(len(train_x) / arguments.batch)), "validation_accuracy": validation_accuracy})
        if validation_accuracy > best_accuracy:
            best_accuracy, best_epoch = validation_accuracy, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0 or epoch == arguments.epochs:
            print(f"epoch {epoch:3d}/{arguments.epochs}: loss={history[-1]['train_loss']:.4f}, val_acc={validation_accuracy:.2%}, best={best_accuracy:.2%} (epoch {best_epoch})", flush=True)

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    test_prediction, confidence = predict(model, test_x)
    test_accuracy = float((test_prediction == test_y).float().mean())
    per_class = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        mask = test_y == class_id
        per_class.append({
            "class_id": class_id,
            "class": class_name,
            "test_images": int(mask.sum()),
            "accuracy": float((test_prediction[mask] == test_y[mask]).float().mean()),
            "mean_confidence": float(confidence[mask].mean()),
        })
    macro_accuracy = float(np.mean([item["accuracy"] for item in per_class]))
    target_95 = test_accuracy * .95
    duration = time.perf_counter() - started
    CHECKPOINT.parent.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    torch.save({
        "model": best_state, "seed": arguments.seed, "best_validation_accuracy": best_accuracy,
        "best_epoch": best_epoch, "test_accuracy": test_accuracy, "class_names": CLASS_NAMES,
    }, CHECKPOINT)
    make_confusion(test_y.cpu().numpy(), test_prediction.cpu().numpy(), FIGURES / "bloodmnist_resnet9_confusion.png")
    result = {
        "dataset": "official BloodMNIST 28x28 RGB",
        "model": "ResNet-9 from scratch",
        "seed": arguments.seed,
        "training": {"epochs": arguments.epochs, "batch": arguments.batch, "seconds": duration, "best_validation_accuracy": best_accuracy, "best_epoch": best_epoch},
        "independent_test": {"accuracy": test_accuracy, "macro_accuracy": macro_accuracy, "generation_target_accuracy_95_percent_of_real": target_95, "per_class": per_class},
        "notes": ["The official validation split selected the epoch; the test split was evaluated once after selection.", "The 95% target is a later generative-model criterion, not this CNN's training objective."],
    }
    (RESULTS / "bloodmnist_resnet9_seed42.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    lines = [
        "# BloodMNIST CNN 기준선", "",
        "공식 train/validation/test 분할을 사용했다. validation 정확도가 가장 높은 epoch을 고르고, 그때의 모델을 독립 test에 한 번 평가했다.", "",
        f"- 모델: ResNet-9, RGB 28×28 입력, seed {arguments.seed}",
        f"- 최고 validation 정확도: {best_accuracy:.2%} (epoch {best_epoch})",
        f"- 독립 test 정확도: **{test_accuracy:.2%}**",
        f"- 클래스 균등 평균 정확도: {macro_accuracy:.2%}",
        f"- 이후 생성 실험의 95% 목표: **{target_95:.2%}** (= 실제 test CNN 정확도 × 0.95)",
        "", "| 클래스 | test 장수 | 정확도 | 평균 confidence |", "|---|---:|---:|---:|",
    ]
    for item in per_class:
        lines.append(f"| {item['class']} | {item['test_images']:,} | {item['accuracy']:.2%} | {item['mean_confidence']:.3f} |")
    lines += ["", "![독립 test 혼동행렬](../figures/bloodmnist_resnet9_confusion.png)"]
    (RESULTS / "bloodmnist_resnet9_결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
