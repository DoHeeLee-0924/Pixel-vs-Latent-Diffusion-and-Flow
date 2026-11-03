#!/usr/bin/env python3
"""Measure the BloodMNIST AE reconstruction diagnostic under the frozen CNN rule.

The latent generative runs are only interpretable after separating two errors:
information discarded by the AE and errors made by the flow/diffusion model.
This script feeds real test images through encode→decode once, then applies the
same central-28×28 crop, frozen CNN, and confidence<0.80 unknown rule used for
generated images.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from generation_adapter import CLASS_NAMES, ROOT, crop_native, register
from generation_evaluator import UNKNOWN_THRESHOLD, load_classifier, real_test_score, score_generated


PROJECT = ROOT.parents[1]
GM_ROOT = PROJECT / "Generate_Model"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results" / "time_to_target"
FIGURES = ROOT / "figures" / "time_to_target"
DATASET = "bloodmnist"


def space_tag(arguments: argparse.Namespace) -> str:
    return f"ae{arguments.z_ch}x{arguments.z_hw}" + ("kl" if arguments.kl > 0 else "")


def save_comparison_grid(real_32: torch.Tensor, reconstructed_32: torch.Tensor,
                         labels: torch.Tensor, path: Path) -> None:
    """Eight class rows; each real/reconstruction pair shares its source image."""
    from PIL import Image, ImageDraw

    real, reconstructed = crop_native(real_32).numpy(), crop_native(reconstructed_32).numpy()
    tile, gap, label_width = 28, 2, 155
    # Four (real, reconstructed) pairs per class.
    width = label_width + 8 * (tile + gap) + gap
    height = len(CLASS_NAMES) * (tile + gap) + gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    for class_id, name in enumerate(CLASS_NAMES):
        selected = torch.where(labels == class_id)[0][:4].tolist()
        y = gap + class_id * (tile + gap)
        draw.text((4, y + 8), name, fill="black")
        for pair, index in enumerate(selected):
            for kind, array in enumerate((real, reconstructed)):
                image = Image.fromarray(array[index].transpose(1, 2, 0))
                x = label_width + gap + (2 * pair + kind) * (tile + gap)
                canvas.paste(image, (x, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main(arguments: argparse.Namespace) -> None:
    if arguments.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    sys.path.insert(0, str(GM_ROOT))
    register()
    from gm import data as D
    from gm import latent as L

    device = torch.device(arguments.device)
    L.HERE = str(ARTIFACTS)
    # This is the exact cached AE selected by the corresponding latent run.
    space = L.make_space(DATASET, "latent", z_ch=arguments.z_ch, z_hw=arguments.z_hw,
                         width=arguments.ae_width, ae_epochs=arguments.ae_epochs,
                         kl_weight=arguments.kl, latent_scale=arguments.latent_scale,
                         device=device, force=False, log=lambda *_: None)
    classifier = load_classifier(device)
    real_score = real_test_score(classifier, device)
    images, labels_np = D.load(DATASET, train=False)
    original = torch.from_numpy(images)
    labels = torch.from_numpy(labels_np)
    reconstructed_model, squared_error, absolute_error, n_values = [], 0.0, 0.0, 0
    for start in range(0, len(original), arguments.batch):
        source = D.to_model(original[start:start + arguments.batch].to(device))
        reconstructed = space.decode(space.encode(source))
        # The fixed CNN sees only the original 28×28 content, so reconstruction
        # fidelity is also calculated on that region rather than padded edges.
        source_native, reconstructed_native = crop_native(source), crop_native(reconstructed)
        difference = reconstructed_native.float() - source_native.float()
        squared_error += float(difference.square().sum())
        absolute_error += float(difference.abs().sum())
        n_values += difference.numel()
        reconstructed_model.append(D.to_image(reconstructed).cpu())
    reconstructed = torch.cat(reconstructed_model)
    reconstructed_score = score_generated(classifier, reconstructed, labels, device)
    mse = squared_error / n_values
    mae = absolute_error / n_values
    psnr = 10 * math.log10(4.0 / max(mse, 1e-12))
    result = {
        "dataset": "official BloodMNIST 28x28 RGB independent test split",
        "space": space.config(),
        "evaluation": {
            "test_images": int(len(labels)),
            "region": "central native 28x28; the 32x32 reflect-padding border is excluded",
            "classifier": "frozen ResNet-9 seed 42",
            "unknown_rule": f"maximum softmax confidence < {UNKNOWN_THRESHOLD:.2f} is unknown and incorrect",
        },
        "real_test": real_score,
        "ae_encode_decode_once": {
            **reconstructed_score,
            "mse_model_range_minus1_to1": mse,
            "mae_model_range_minus1_to1": mae,
            "psnr_db": psnr,
            "strict_accuracy_drop_from_real_percentage_points":
                (float(real_score["strict_accuracy"]) - float(reconstructed_score["strict_accuracy"])) * 100,
        },
        "interpretation": (
            "This measures label information retained by real images after one fixed AE round trip. "
            "It is a reconstruction diagnostic, not a mathematical upper bound on arbitrary generated images."
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = space_tag(arguments)
    output_json = RESULTS / f"bloodmnist_{tag}_reconstruction_ceiling_seed{arguments.seed}.json"
    output_md = RESULTS / f"bloodmnist_{tag}_reconstruction_ceiling_seed{arguments.seed}.md"
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    figure = FIGURES / f"bloodmnist_{tag}_reconstruction_comparison.png"
    save_comparison_grid(original, reconstructed, labels, figure)
    ceiling = result["ae_encode_decode_once"]
    lines = [
        f"# BloodMNIST AE {arguments.z_ch}×{arguments.z_hw} 복원 진단 (seed {arguments.seed})", "",
        "공식 test 이미지가 AE를 한 번 encode→decode한 결과를, 생성물과 동일한 중앙 28×28 crop·고정 CNN·confidence `<0.80` unknown 규칙으로 채점했다.", "",
        f"- 실제 test strict 정확도: **{real_score['strict_accuracy']:.2%}**",
        f"- AE 왕복 strict 정확도: **{ceiling['strict_accuracy']:.2%}**",
        f"- 왕복으로 인한 strict 정확도 감소: **{ceiling['strict_accuracy_drop_from_real_percentage_points']:.2f}%p**",
        f"- AE 왕복 raw 정확도: {ceiling['raw_argmax_accuracy']:.2%}",
        f"- AE 왕복 unknown: {ceiling['unknown_rate']:.2%}",
        f"- 중앙 28×28 복원 PSNR: {ceiling['psnr_db']:.2f} dB", "",
        "이 값은 실제 이미지의 라벨 정보가 AE 왕복 뒤 얼마나 남는지 보여 주는 복원 진단값이다. 임의의 생성물이 이를 절대 넘을 수 없다는 수학적 상한은 아니지만, 생성 목표보다 크게 낮다면 해당 AE 압축이 목표 달성에 강한 제약을 준다는 뜻이다.", "",
        f"![실제(왼쪽)·AE 복원(오른쪽) 쌍](../../figures/time_to_target/{figure.name})",
    ]
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--z-ch", type=int, default=4)
    parser.add_argument("--z-hw", type=int, default=8)
    parser.add_argument("--ae-width", type=int, default=128)
    parser.add_argument("--ae-epochs", type=int, default=30)
    parser.add_argument("--kl", type=float, default=1e-6)
    parser.add_argument("--latent-scale", default=1.0)
    main(parser.parse_args())
