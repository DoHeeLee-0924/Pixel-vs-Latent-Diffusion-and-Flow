"""Inspect the official BloodMNIST 28×28 RGB distribution and save a class grid."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bloodmnist.npz"
FIGURE = ROOT / "figures" / "bloodmnist_8classes_real_samples.png"
SUMMARY = ROOT / "DATASET.md"
CLASS_NAMES = [
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Immature granulocyte",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet",
]


def counts(labels: np.ndarray) -> list[int]:
    return [int((labels.reshape(-1) == index).sum()) for index in range(len(CLASS_NAMES))]


def main() -> None:
    if not DATA.exists():
        raise FileNotFoundError(f"Missing official data file: {DATA}")
    data = np.load(DATA, allow_pickle=False)
    expected = {f"{split}_{kind}" for split in ("train", "val", "test") for kind in ("images", "labels")}
    if set(data.files) != expected:
        raise ValueError(f"Unexpected keys: {data.files}")
    images = {split: data[f"{split}_images"] for split in ("train", "val", "test")}
    labels = {split: data[f"{split}_labels"].reshape(-1) for split in ("train", "val", "test")}
    if any(array.shape[1:] != (28, 28, 3) for array in images.values()):
        raise ValueError({split: array.shape for split, array in images.items()})

    figure, axes = plt.subplots(4, 2, figsize=(12, 6), constrained_layout=True)
    for class_index, name in enumerate(CLASS_NAMES):
        example_indices = np.flatnonzero(labels["train"] == class_index)[:6]
        montage = np.concatenate([images["train"][image_index] for image_index in example_indices], axis=1)
        axis = axes.flat[class_index]
        axis.imshow(montage)
        axis.set_title(name, fontsize=12, weight="bold")
        axis.axis("off")
    figure.suptitle("BloodMNIST: real 28×28 RGB blood-cell images (six training examples per class)", fontsize=15)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE, dpi=200, bbox_inches="tight")

    split_counts = {split: counts(value) for split, value in labels.items()}
    rows = [
        "# BloodMNIST 데이터 확인",
        "",
        "공식 MedMNIST 28×28 RGB BloodMNIST 파일을 그대로 사용했다. 이 데이터는 혈액세포 현미경 이미지의 8개 클래스 분류 자료이며, 단일세포 RNA 또는 세포 분화 시간자료가 아니다.",
        "",
        "| 클래스 | train | validation | test |",
        "|---|---:|---:|---:|",
    ]
    for index, name in enumerate(CLASS_NAMES):
        rows.append(f"| {name} | {split_counts['train'][index]:,} | {split_counts['val'][index]:,} | {split_counts['test'][index]:,} |")
    rows += [
        "",
        f"- 이미지 형태: `{images['train'].shape[1:]}` RGB uint8",
        f"- 분할 크기: train {len(images['train']):,}, validation {len(images['val']):,}, test {len(images['test']):,}",
        "- 공식 데이터: https://github.com/MedMNIST/MedMNIST",
        "- 다음 단계: 실제 test 이미지 CNN 기준선을 측정하고, 그 정확도의 95%를 생성 목표로 고정한다.",
    ]
    SUMMARY.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"images: { {split: value.shape for split, value in images.items()} }")
    print(f"labels: {split_counts}")
    print(FIGURE)
    print(SUMMARY)


if __name__ == "__main__":
    main()
