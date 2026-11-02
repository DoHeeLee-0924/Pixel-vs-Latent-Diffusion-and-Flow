"""Re-evaluate the frozen BloodMNIST CNN with a fixed confidence unknown rule."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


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


def load_test(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(DATA, allow_pickle=False) as source:
        images = source["test_images"].transpose(0, 3, 1, 2)
        labels = source["test_labels"].reshape(-1).astype(np.int64)
    return torch.from_numpy(np.ascontiguousarray(images)).to(device), torch.from_numpy(labels).to(device)


def to_model(images: torch.Tensor) -> torch.Tensor:
    return images.float().div(127.5).sub(1.0)


@torch.no_grad()
def predict(model: ResNet9, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities = []
    for start in range(0, len(images), 512):
        probabilities.append(model(to_model(images[start:start + 512])).float().softmax(dim=1))
    probability = torch.cat(probabilities)
    return probability.argmax(dim=1), probability.max(dim=1).values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=.8)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    if not 0 < arguments.threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    if arguments.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing trained CNN checkpoint: {CHECKPOINT}")
    device = torch.device(arguments.device)
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model = ResNet9(in_ch=3, n_class=len(CLASS_NAMES)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    images, labels = load_test(device)
    prediction, confidence = predict(model, images)
    unknown = confidence < arguments.threshold
    correct = prediction == labels
    known = ~unknown

    per_class = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        mask = labels == class_id
        known_mask = mask & known
        per_class.append({
            "class_id": class_id,
            "class": class_name,
            "test_images": int(mask.sum()),
            "raw_argmax_accuracy": float(correct[mask].float().mean()),
            "unknown_rate": float(unknown[mask].float().mean()),
            "strict_accuracy_unknown_is_not_correct": float((correct[mask] & known[mask]).float().mean()),
            "known_only_accuracy": float(correct[known_mask].float().mean()) if int(known_mask.sum()) else None,
            "mean_confidence": float(confidence[mask].mean()),
        })

    result = {
        "dataset": "official BloodMNIST 28x28 RGB independent test split",
        "model": "frozen ResNet-9 seed 42",
        "unknown_rule": f"unknown when maximum softmax confidence < {arguments.threshold:.2f}",
        "all_test": {
            "images": int(len(labels)),
            "raw_argmax_accuracy": float(correct.float().mean()),
            "unknown_rate": float(unknown.float().mean()),
            "strict_accuracy_unknown_is_not_correct": float((correct & known).float().mean()),
            "known_only_accuracy": float(correct[known].float().mean()),
            "classified_images": int(known.sum()),
            "unknown_images": int(unknown.sum()),
            "generation_target_strict_accuracy_95_percent_of_real": float((correct & known).float().mean() * .95),
        },
        "per_class": per_class,
    }
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    suffix = f"{arguments.threshold:.2f}".replace(".", "")
    (RESULTS / f"bloodmnist_unknown_{suffix}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    positions = np.arange(len(CLASS_NAMES))
    figure, axis = plt.subplots(figsize=(12, 5), constrained_layout=True)
    axis.bar(positions - .22, [entry["strict_accuracy_unknown_is_not_correct"] * 100 for entry in per_class], .42, label="correct and classified")
    axis.bar(positions + .22, [entry["unknown_rate"] * 100 for entry in per_class], .42, label="unknown (<0.80)", color="#d95f02")
    axis.set_xticks(positions, CLASS_NAMES, rotation=25, ha="right")
    axis.set_ylim(0, 105)
    axis.set_ylabel("test-image percentage")
    axis.set_title("BloodMNIST CNN with a fixed confidence < 0.80 unknown rule")
    axis.legend()
    figure.savefig(FIGURES / f"bloodmnist_unknown_{suffix}.png", dpi=200)

    overall = result["all_test"]
    lines = [
        f"# BloodMNIST CNN: confidence < {arguments.threshold:.2f}이면 unknown", "",
        "기존 ResNet-9을 다시 학습하지 않고, 고정된 CNN의 test softmax 결과에만 이 규칙을 적용했다.", "",
        f"- 전체 test: {overall['images']:,}장",
        f"- raw argmax 정확도: {overall['raw_argmax_accuracy']:.2%}",
        f"- unknown: **{overall['unknown_images']:,}장 ({overall['unknown_rate']:.2%})**",
        f"- strict 정확도: **{overall['strict_accuracy_unknown_is_not_correct']:.2%}** (unknown을 정답으로 세지 않음)",
        f"- known-only 정확도: {overall['known_only_accuracy']:.2%}",
        f"- 이 unknown 규칙을 생성 평가에도 고정할 때의 95% 목표: **{overall['generation_target_strict_accuracy_95_percent_of_real']:.2%}**",
        "", "| 클래스 | test 장수 | raw 정확도 | unknown | strict 정확도 | known-only 정확도 |", "|---|---:|---:|---:|---:|---:|",
    ]
    for entry in per_class:
        known_only = "-" if entry["known_only_accuracy"] is None else f"{entry['known_only_accuracy']:.2%}"
        lines.append(f"| {entry['class']} | {entry['test_images']:,} | {entry['raw_argmax_accuracy']:.2%} | {entry['unknown_rate']:.2%} | {entry['strict_accuracy_unknown_is_not_correct']:.2%} | {known_only} |")
    lines += ["", f"![클래스별 classified/unknown](../figures/bloodmnist_unknown_{suffix}.png)"]
    (RESULTS / f"bloodmnist_unknown_{suffix}_결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
