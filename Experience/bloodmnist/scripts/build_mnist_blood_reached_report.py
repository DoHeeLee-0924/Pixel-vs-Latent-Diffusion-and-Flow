#!/usr/bin/env python3
"""Create a concise MNIST/BloodMNIST report using successful conditions only."""
from __future__ import annotations

import csv
import os
import subprocess
from pathlib import Path

# Keep Matplotlib caches inside a writable project-local location before import.
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
OUT = ROOT / "reports" / "mnist_blood_reached_20261104"
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties


MNIST_TARGET = 94.7055
BLOOD_TARGET = 0.9300058633089066

# Every MNIST row below reached the raw target in all five generation-model
# seeds. Values are the final project's reported mean ± sample SD (minutes).
MNIST = [
    ("Pixel", 3.15, 0.09, 3.18, 0.11),
    ("AE 1×16 + KL", 1.51, 0.19, 1.47, 0.08),
    ("AE 2×8", 1.85, 0.21, 1.95, 0.28),
    ("AE 2×8 + KL", 1.85, 0.20, 1.88, 0.19),
    ("AE 4×8 + KL", 1.99, 0.32, 1.90, 0.34),
    ("UMAP 32", 1.21, 0.35, 0.72, 0.11),
]


def korean_font() -> FontProperties:
    path = subprocess.check_output(["fc-match", "-f", "%{file}", "Noto Sans CJK KR"], text=True).strip()
    font_manager.fontManager.addfont(path)
    return FontProperties(fname=path)


def blood_crossing(filename: str) -> dict[str, float]:
    path = ROOT / "results" / "time_to_target" / filename
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if float(row["raw_argmax_accuracy"]) >= BLOOD_TARGET:
                return {key: float(row[key]) for key in [
                    "step", "train_seconds", "raw_argmax_accuracy", "strict_accuracy", "unknown_rate",
                ]}
    raise RuntimeError(f"No raw target crossing in {path}")


def build_markdown(blood: dict[str, dict[str, float]]) -> str:
    mnist_rows = "\n".join(
        f"| {name} | {d:.2f} ± {ds:.2f}분 (5/5) | {f:.2f} ± {fs:.2f}분 (5/5) |"
        for name, d, ds, f, fs in MNIST
    )
    blood_rows = "\n".join(
        f"| {name} | {int(value['step']):,} | {value['train_seconds'] / 60:.2f}분 | "
        f"{value['raw_argmax_accuracy'] * 100:.2f}% | {value['strict_accuracy'] * 100:.2f}% | "
        f"{value['unknown_rate'] * 100:.2f}% |"
        for name, value in blood.items()
    )
    return f"""# MNIST·BloodMNIST 도달 조건 비교 보고서

2026-11-04 · **raw 정확도 목표에 도달한 조건만** 수록

## 목적과 공통 기준

MNIST와 BloodMNIST에서 Pixel, Autoencoder latent, UMAP latent으로 Diffusion과 Flow Matching을 학습하고, 실제 test 이미지의 **raw argmax CNN 정확도 × 0.95**에 처음 도달한 순수 학습시간을 비교했다.

- 시간에는 평가용 생성, 체크포인트 저장, AE 학습·latent 사전 인코딩 시간을 넣지 않았다.
- 평가는 클래스 균등 생성 이미지 10,000장, NFE 100, CFG 1.0으로 수행했다.
- MNIST 수치는 생성모델 seed 0~4의 평균 ± 표본 표준편차다. BloodMNIST는 현재 seed 42 한 번의 측정이므로 변동성을 주장하지 않는다.
- BloodMNIST의 strict 정확도와 unknown은 보조 신뢰도 지표다. 도달 판정은 두 데이터 모두 raw 정확도로 통일했다.

| 데이터 | 실제 CNN raw 정확도 | raw 목표 |
|---|---:|---:|
| MNIST | 99.69% | {MNIST_TARGET:.4f}% |
| BloodMNIST | 97.90% | {BLOOD_TARGET * 100:.4f}% |

## MNIST: 도달 조건 전체

| 표현 | Diffusion 도달시간 | Flow 도달시간 |
|---|---:|---:|
{mnist_rows}

MNIST에서는 표에 있는 모든 조건이 두 방법 모두 5개 seed에서 도달했다. UMAP 32는 Flow 0.72분, Diffusion 1.21분으로 가장 빨랐고, AE `1×16 + KL`도 Pixel의 약 절반 시간에 안정적으로 도달했다.

## BloodMNIST: 도달 조건 전체

| 표현·방법 | 도달 step | 순수 학습시간 | raw 정확도 | strict 정확도 | unknown |
|---|---:|---:|---:|---:|---:|
{blood_rows}

BloodMNIST에서는 Pixel과 AE `4×16×16 + KL`만 raw 목표에 도달했다. `4×16`은 Flow·Diffusion 모두 Pixel보다 약 1분 30초 빠르게 도달했다. 반면 strict 정확도는 Pixel보다 낮고 unknown 비율은 높아, 목표 클래스는 맞히지만 CNN 신뢰도가 낮은 생성물이 더 많았다.

`4×16`의 BloodMNIST 수치는 기존에 저장한 동일 seed의 전체 학습 궤적에서 raw 목표를 처음 넘은 10,000 step을 다시 읽은 값이다. 평가 전후 난수 상태를 보존하도록 구현되어 있어, 해당 시점까지의 학습 궤적은 새 raw 종료 규칙과 같다.

## 핵심 비교

| 데이터 | Pixel 대비 가장 빠른 도달 조건 | Diffusion 시간비 | Flow 시간비 |
|---|---|---:|---:|
| MNIST | UMAP 32 | 0.38배 | 0.23배 |
| BloodMNIST | AE `4×16×16 + KL` | 0.90배 | 0.90배 |

MNIST는 여러 latent 표현에서 큰 시간 이득이 재현됐다. BloodMNIST는 현재 `4×16`에서만 약 10% 시간 이득이 확인됐다. BloodMNIST 결과는 1개 generation seed이므로, 이 차이를 데이터셋 일반 특성으로 확정하려면 같은 조건의 추가 seed 반복이 필요하다.

## 범위

이 보고서는 사용자의 요청대로 **도달 조건만** 담았다. 따라서 여기서 빠진 latent가 영구적으로 불가능하다는 뜻은 아니며, 아직 진행 중이거나 시간 상한 안에 미도달한 조건은 별도 원시 결과에 남아 있다.

### 원자료

- MNIST: `Latent_Generalization/온라인TTA_최종결과.md`
- BloodMNIST: `Experience/bloodmnist/results/time_to_target/*.csv`
"""


def add_page_text(pdf: PdfPages, font: FontProperties, title: str, paragraphs: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    fig.text(.08, .93, title, fontproperties=font, fontsize=22, weight="bold", color="#13233A")
    y = .86
    for heading, text in zip(paragraphs[::2], paragraphs[1::2]):
        fig.text(.08, y, heading, fontproperties=font, fontsize=13, weight="bold", color="#176B87")
        y -= .035
        fig.text(.08, y, text, fontproperties=font, fontsize=10.5, color="#263238", wrap=True)
        y -= .105
    fig.text(.08, .05, "MNIST·BloodMNIST 도달 조건 비교 · 2026-11-04", fontproperties=font, fontsize=8, color="#607D8B")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_table_page(pdf: PdfPages, font: FontProperties, blood: dict[str, dict[str, float]]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(.08, .94, "도달 조건 표", fontproperties=font, fontsize=21, weight="bold", color="#13233A")
    ax1 = fig.add_axes([.08, .53, .84, .33]); ax1.axis("off")
    mnist_cells = [[name, f"{d:.2f}±{ds:.2f}", f"{f:.2f}±{fs:.2f}"] for name, d, ds, f, fs in MNIST]
    table1 = ax1.table(cellText=mnist_cells, colLabels=["MNIST 표현", "Diffusion 분", "Flow 분"], cellLoc="center", loc="center")
    table1.auto_set_font_size(False); table1.set_fontsize(9); table1.scale(1, 1.7)
    for (row, _), cell in table1.get_celld().items():
        cell.get_text().set_fontproperties(font)
        if row == 0: cell.set_facecolor("#176B87"); cell.get_text().set_color("white")
        elif row % 2 == 0: cell.set_facecolor("#EAF4F4")
    fig.text(.08, .89, "MNIST — 평균 ± 표본 표준편차, 모든 행 5/5 seed 도달", fontproperties=font, fontsize=11, weight="bold", color="#176B87")

    ax2 = fig.add_axes([.08, .16, .84, .22]); ax2.axis("off")
    blood_cells = [[name, f"{int(v['step']):,}", f"{v['train_seconds']/60:.2f}", f"{v['raw_argmax_accuracy']*100:.2f}", f"{v['strict_accuracy']*100:.2f}", f"{v['unknown_rate']*100:.2f}"] for name, v in blood.items()]
    table2 = ax2.table(cellText=blood_cells, colLabels=["BloodMNIST", "step", "학습 분", "raw %", "strict %", "unknown %"], cellLoc="center", loc="center")
    table2.auto_set_font_size(False); table2.set_fontsize(8.5); table2.scale(1, 1.8)
    for (row, _), cell in table2.get_celld().items():
        cell.get_text().set_fontproperties(font)
        if row == 0: cell.set_facecolor("#176B87"); cell.get_text().set_color("white")
        elif row % 2 == 0: cell.set_facecolor("#EAF4F4")
    fig.text(.08, .41, "BloodMNIST — seed 42, raw 목표 도달 시점", fontproperties=font, fontsize=11, weight="bold", color="#176B87")
    fig.text(.08, .06, "시간은 순수 학습시간이며, 평가·생성·AE 준비 시간은 제외했다.", fontproperties=font, fontsize=9, color="#455A64")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_chart_page(pdf: PdfPages, font: FontProperties, blood: dict[str, dict[str, float]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig.subplots_adjust(wspace=.36, top=.84, bottom=.18)
    fig.suptitle("Pixel 대비 도달 학습시간", fontproperties=font, fontsize=21, weight="bold", color="#13233A")

    labels = ["Pixel", "AE 1×16", "UMAP 32"]
    mnist_d = [3.15, 1.51, 1.21]; mnist_f = [3.18, 1.47, .72]
    x = list(range(len(labels))); width = .36
    axes[0].bar([v - width / 2 for v in x], mnist_d, width, label="Diffusion", color="#457B9D")
    axes[0].bar([v + width / 2 for v in x], mnist_f, width, label="Flow", color="#E76F51")
    axes[0].set_xticks(x, labels, fontproperties=font); axes[0].set_ylabel("순수 학습시간 (분)", fontproperties=font)
    axes[0].set_title("MNIST 대표 도달 조건", fontproperties=font); axes[0].legend(prop=font); axes[0].grid(axis="y", alpha=.25)

    labels = ["Pixel", "AE 4×16"]
    blood_d = [blood["Pixel Diffusion"]["train_seconds"] / 60, blood["AE 4×16 Diffusion"]["train_seconds"] / 60]
    blood_f = [blood["Pixel Flow"]["train_seconds"] / 60, blood["AE 4×16 Flow"]["train_seconds"] / 60]
    x = list(range(len(labels)))
    axes[1].bar([v - width / 2 for v in x], blood_d, width, label="Diffusion", color="#457B9D")
    axes[1].bar([v + width / 2 for v in x], blood_f, width, label="Flow", color="#E76F51")
    axes[1].set_xticks(x, labels, fontproperties=font); axes[1].set_ylabel("순수 학습시간 (분)", fontproperties=font)
    axes[1].set_title("BloodMNIST 도달 조건", fontproperties=font); axes[1].legend(prop=font); axes[1].grid(axis="y", alpha=.25)

    fig.text(.08, .07, "MNIST: 여러 latent가 5개 seed에서 도달했다.  BloodMNIST: 현재 도달 확인은 seed 42의 Pixel과 AE 4×16 조건이다.", fontproperties=font, fontsize=10, color="#455A64")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    blood = {
        "Pixel Flow": blood_crossing("bloodmnist_flow_pixel_seed42.csv"),
        "Pixel Diffusion": blood_crossing("bloodmnist_diffusion_pixel_seed42.csv"),
        "AE 4×16 Flow": blood_crossing("bloodmnist_flow_latent4x16kl_seed42.csv"),
        "AE 4×16 Diffusion": blood_crossing("bloodmnist_diffusion_latent4x16kl_seed42.csv"),
    }
    (OUT / "MNIST_BloodMNIST_도달조건_보고서.md").write_text(build_markdown(blood), encoding="utf-8")
    font = korean_font()
    with PdfPages(OUT / "MNIST_BloodMNIST_도달조건_보고서.pdf") as pdf:
        add_page_text(pdf, font, "MNIST·BloodMNIST 도달 조건 비교", [
            "질문", "Pixel과 latent 표현에서 Diffusion·Flow Matching이 raw 정확도 목표에 얼마나 빨리 도달하는가.",
            "통일 기준", "실제 test raw CNN 정확도 × 0.95. 생성 10,000장, NFE 100, 클래스 균등 평가. 시간은 학습 update만 센다.",
            "핵심 결과", "MNIST는 여러 latent에서 큰 시간 이득이 재현됐다. BloodMNIST에서는 AE 4×16에서만 현재 Pixel보다 약 10% 빠른 도달이 확인됐다.",
            "해석 범위", "MNIST는 generation seed 5회 평균이다. BloodMNIST는 seed 42 한 번이므로, 시간 차이의 안정성은 추가 seed 반복으로 확인해야 한다.",
        ])
        add_table_page(pdf, font, blood)
        add_chart_page(pdf, font, blood)
    print(OUT / "MNIST_BloodMNIST_도달조건_보고서.md")
    print(OUT / "MNIST_BloodMNIST_도달조건_보고서.pdf")


if __name__ == "__main__":
    main()
