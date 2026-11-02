"""BloodMNIST를 기존 32×32 생성 실험 엔진에 연결하는 어댑터.

생성 엔진은 모든 이미지가 32×32라고 가정한다. BloodMNIST 원본은 28×28이므로
보간으로 크기를 바꾸지 않고, 가장자리 2픽셀을 반사 패딩한다. 생성물을 채점할
때는 그 패딩을 다시 잘라 내므로 분류 CNN은 처음 검증했던 원본 28×28 규격만 본다.

이 모듈은 ``gm.data``를 실행 중에만 확장한다. 따라서 기존 MNIST/Fashion/CIFAR
실험 코드와 데이터 파일은 변경하지 않는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
DATA = ROOT / "data" / "bloodmnist.npz"
DATASET = "bloodmnist"
CLASS_NAMES = [
    "Basophil", "Eosinophil", "Erythroblast", "Immature granulocyte",
    "Lymphocyte", "Monocyte", "Neutrophil", "Platelet",
]


def load_32(train: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """공식 train/test split을 (N, 3, 32, 32) uint8로 반환한다.

    train=True는 생성 모델 및 AE 학습용 공식 train split이고, train=False는
    실제 이미지 CNN 기준을 재측정할 때만 쓴다. validation은 CNN checkpoint를
    고르는 데 이미 사용했으며 생성 모델 학습에는 섞지 않는다.
    """
    if not DATA.exists():
        raise FileNotFoundError(f"BloodMNIST data is missing: {DATA}")
    split = "train" if train else "test"
    with np.load(DATA, allow_pickle=False) as source:
        images = source[f"{split}_images"].transpose(0, 3, 1, 2)
        labels = source[f"{split}_labels"].reshape(-1).astype(np.int64)
    # Reflect padding preserves all original pixels exactly.  Zero padding was
    # appropriate for MNIST's black canvas but creates an artificial border in
    # microscopy images, whose backgrounds are not uniformly black.
    images = np.pad(images, ((0, 0), (0, 0), (2, 2), (2, 2)), mode="reflect")
    return np.ascontiguousarray(images, dtype=np.uint8), labels


def crop_native(images: torch.Tensor) -> torch.Tensor:
    """32×32 generator representation → original BloodMNIST 28×28 field."""
    if images.ndim != 4 or tuple(images.shape[-2:]) != (32, 32):
        raise ValueError(f"Expected [N,C,32,32], received {tuple(images.shape)}")
    return images[..., 2:30, 2:30]


def register() -> None:
    """Add BloodMNIST to the shared generator data registry for this process."""
    gm_root = str(PROJECT / "Generate_Model")
    if gm_root not in sys.path:
        sys.path.insert(0, gm_root)
    from gm import data as D

    if getattr(D, "_bloodmnist_registered", False):
        return
    original_load = D.load

    def load(name: str, train: bool = True):
        return load_32(train) if name == DATASET else original_load(name, train)

    D.load = load
    D.SPEC[DATASET] = dict(ch=3, n_class=len(CLASS_NAMES), hflip=True)
    D.CLASS_NAMES[DATASET] = CLASS_NAMES
    D._bloodmnist_registered = True
