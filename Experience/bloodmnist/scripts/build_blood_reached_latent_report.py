#!/usr/bin/env python3
"""Build a BloodMNIST-only latent report and 5-image-per-class galleries."""
from __future__ import annotations

import csv
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "blood_reached_latents_20261104"
FIGURES = ROOT / "figures" / "time_to_target"
RESULTS = ROOT / "results" / "time_to_target"
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".matplotlib"))

from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from generation_evaluator import UNKNOWN_THRESHOLD, _to_model, load_classifier


TARGET = .9300058633089066
CLASS_NAMES = [
    "Basophil", "Eosinophil", "Erythroblast", "Immature granulocyte",
    "Lymphocyte", "Monocyte", "Neutrophil", "Platelet",
]


def font() -> FontProperties:
    path = subprocess.check_output(["fc-match", "-f", "%{file}", "Noto Sans CJK KR"], text=True).strip()
    font_manager.fontManager.addfont(path)
    return FontProperties(fname=path)


def raw_crossing(filename: str) -> dict[str, float]:
    with (RESULTS / filename).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if float(row["raw_argmax_accuracy"]) >= TARGET:
                return {key: float(row[key]) for key in [
                    "step", "train_seconds", "raw_argmax_accuracy", "strict_accuracy", "unknown_rate",
                ]}
    raise RuntimeError(f"No raw target crossing in {filename}")


def terminal(filename: str) -> dict[str, float]:
    with (RESULTS / filename).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = rows[-1]
    return {key: float(row[key]) for key in [
        "step", "train_seconds", "raw_argmax_accuracy", "strict_accuracy", "unknown_rate",
    ]}


def gallery(source_name: str, destination_name: str) -> Path:
    """Keep the first five saved samples from each of the eight class rows."""
    source = Image.open(FIGURES / source_name).convert("RGB")
    tile, source_pad, source_label = 28, 2, 130
    n, pad, label_width = 5, 4, 165
    canvas = Image.new("RGB", (label_width + n * (tile + pad) + pad, len(CLASS_NAMES) * (tile + pad) + pad), "white")
    draw = ImageDraw.Draw(canvas)
    for row, class_name in enumerate(CLASS_NAMES):
        y0 = source_pad + row * (tile + source_pad)
        draw.text((5, pad + row * (tile + pad) + 8), class_name, fill="black")
        for column in range(n):
            x0 = source_label + source_pad + column * (tile + source_pad)
            cell = source.crop((x0, y0, x0 + tile, y0 + tile))
            canvas.paste(cell, (label_width + pad + column * (tile + pad), pad + row * (tile + pad)))
    result = OUT / destination_name
    canvas.resize((canvas.width * 2, canvas.height * 2), Image.Resampling.NEAREST).save(result)
    return result


def classified_gallery(source_name: str, destination_name: str, csv_name: str, classifier) -> tuple[Path, dict[str, int]]:
    """Draw a CNN decision border around the first five samples of each class."""
    source = Image.open(FIGURES / source_name).convert("RGB")
    tile, source_pad, source_label = 28, 2, 130
    n, pad, label_width = 5, 4, 165
    crops, expected = [], []
    for row in range(len(CLASS_NAMES)):
        y0 = source_pad + row * (tile + source_pad)
        for column in range(n):
            x0 = source_label + source_pad + column * (tile + source_pad)
            crops.append(np.asarray(source.crop((x0, y0, x0 + tile, y0 + tile)), dtype=np.uint8))
            expected.append(row)
    images = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).contiguous()
    with torch.no_grad():
        probability = classifier(_to_model(images)).float().softmax(dim=1).cpu()
    prediction = probability.argmax(dim=1).tolist()
    confidence = probability.max(dim=1).values.tolist()

    canvas = Image.new("RGB", (label_width + n * (tile + pad) + pad, len(CLASS_NAMES) * (tile + pad) + pad), "white")
    draw = ImageDraw.Draw(canvas)
    rows, counts = [], {"정상 분류": 0, "오분류": 0, "unknown": 0}
    for index, (cell, condition, predicted, conf) in enumerate(zip(crops, expected, prediction, confidence)):
        row, column = divmod(index, n)
        if conf < UNKNOWN_THRESHOLD:
            status, color = "unknown", "#F39C12"
        elif predicted == condition:
            status, color = "정상 분류", "#1E9B4B"
        else:
            status, color = "오분류", "#D64541"
        counts[status] += 1
        x, y = label_width + pad + column * (tile + pad), pad + row * (tile + pad)
        canvas.paste(Image.fromarray(cell), (x, y))
        draw.rectangle((x, y, x + tile - 1, y + tile - 1), outline=color, width=2)
        rows.append({
            "condition_class": CLASS_NAMES[condition], "sample_column": column + 1,
            "predicted_class": CLASS_NAMES[predicted], "confidence": f"{conf:.6f}", "decision": status,
        })
    for row, class_name in enumerate(CLASS_NAMES):
        draw.text((5, pad + row * (tile + pad) + 8), class_name, fill="black")
    result = OUT / destination_name
    canvas.resize((canvas.width * 2, canvas.height * 2), Image.Resampling.NEAREST).save(result)
    with (OUT / csv_name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    return result, counts


def rec(name: str, method: str, status: str, value: dict[str, float] | None, note: str = "") -> dict:
    return dict(latent=name, method=method, status=status, value=value, note=note)


def records() -> list[dict]:
    return [
        rec("AE 4×16×16 + KL", "Flow", "도달", raw_crossing("bloodmnist_flow_latent4x16kl_seed42.csv")),
        rec("AE 4×16×16 + KL", "Diffusion", "도달", raw_crossing("bloodmnist_diffusion_latent4x16kl_seed42.csv")),
        rec("AE 3×16×16 + KL", "Flow", "미도달", terminal("bloodmnist_flow_latent3x16kl_seed42.csv")),
        rec("AE 3×16×16 + KL", "Diffusion", "미도달", terminal("bloodmnist_diffusion_latent3x16kl_seed42.csv")),
        rec("AE 1×32×32 + KL", "Flow", "미도달", terminal("bloodmnist_flow_latent1x32kl_seed42.csv")),
        rec("AE 1×32×32 + KL", "Diffusion", "미도달", terminal("bloodmnist_diffusion_latent1x32kl_seed42.csv")),
        rec("AE 12×8×8 + KL", "Flow", "미도달", terminal("bloodmnist_flow_latent12x8kl_seed42.csv")),
        rec("AE 12×8×8 + KL", "Diffusion", "미도달", terminal("bloodmnist_diffusion_latent12x8kl_seed42.csv")),
        rec("AE 16×8×8 + KL", "Flow", "도달", raw_crossing("bloodmnist_flow_latent16x8kl_seed42.csv")),
        rec("AE 16×8×8 + KL", "Diffusion", "미도달", terminal("bloodmnist_diffusion_latent16x8kl_seed42.csv")),
        rec("AE 4×8×8 + KL", "공통", "생성 학습 제외", None, "AE 왕복 raw 87.31% (< 목표)"),
    ]


def table_rows(items: list[dict]) -> list[list[str]]:
    rows = []
    for item in items:
        value = item["value"]
        if value is None:
            rows.append([item["latent"], item["method"], item["status"], "—", "—", "—", "—", item["note"]])
            continue
        delta = (value["raw_argmax_accuracy"] - TARGET) * 100
        rows.append([
            item["latent"], item["method"], item["status"], f"{int(value['step']):,}",
            f"{value['train_seconds'] / 60:.2f}", f"{value['raw_argmax_accuracy'] * 100:.2f}",
            f"{value['strict_accuracy'] * 100:.2f} / {value['unknown_rate'] * 100:.2f}",
            f"raw 목표 대비 {delta:+.2f}%p",
        ])
    return rows


def markdown(items: list[dict], flow_gallery: Path, diffusion_gallery: Path,
             flow16_gallery: Path, pixel_flow: Path, pixel_diffusion: Path) -> str:
    rows = "\n".join("| " + " | ".join(row) + " |" for row in table_rows(items))
    return f"""# BloodMNIST latent 도달 조건 보고서

2026-11-04 · seed 42 · **raw 정확도 목표에 도달한 latent만 생성 이미지 수록**

## 기준

- 실제 BloodMNIST test raw CNN 정확도: 97.8954%
- raw 도달 목표: 실제 정확도의 95% = **93.0006%**
- 시간은 순수 학습 update만 측정했다. AE 준비, 생성·평가, 저장 시간은 제외했다.
- strict 정확도는 `정답 AND confidence ≥ 0.80`, unknown은 confidence `< 0.80` 비율이다. 둘은 도달 판정이 아닌 보조 신뢰도 지표다.
- 생성 평가는 클래스 균등 10,000장, NFE 100, CFG 1.0이다.

## latent별 정확도·도달 여부·시간

| latent | 방법 | 상태 | step | 학습 분 | raw % | strict % / unknown % | 비고 |
|---|---|---|---:|---:|---:|---:|---|
{rows}

## 도달한 latent의 생성 이미지

raw 목표에 도달한 조건은 AE `4×16×16 + KL`의 Flow·Diffusion과 AE `16×8×8 + KL`의 Flow다. 각 조건에서 8개 혈액세포 클래스별 생성 이미지 5장을 수록했다.

테두리는 고정 CNN의 판정이다. **초록**은 조건 클래스와 일치하고 confidence가 0.80 이상인 정상 분류, **빨강**은 confidence 0.80 이상이지만 다른 클래스로 분류된 오분류, **주황**은 confidence 0.80 미만이라 unknown 처리된 이미지다. 각 타일의 조건·예측 클래스·confidence는 같은 폴더의 `*_CNN판정.csv`에 저장했다.

![AE 4×16 Flow, 클래스별 5장]({flow_gallery.name})

![AE 4×16 Diffusion, 클래스별 5장]({diffusion_gallery.name})

![AE 16×8 Flow, 클래스별 5장]({flow16_gallery.name})

## Pixel 기준 생성 이미지

비교 기준인 Pixel 공간에서도 Flow와 Diffusion의 8개 클래스별 생성 이미지 5장을 함께 수록했다. Pixel 이미지는 기존 실험에서 strict 기준에 도달해 저장된 10,000 step 출력이다. 이들은 latent 도달 시간 표에 사용한 raw 목표 최초 도달 시점(5,000 step) 이미지가 아니다.

![Pixel Flow, 클래스별 5장]({pixel_flow.name})

![Pixel Diffusion, 클래스별 5장]({pixel_diffusion.name})

### 이미지의 학습 시점

도달 시간·정확도 표는 raw 목표를 **처음 넘은 10,000 step**에서의 값이다. 저장돼 있던 원본 생성 그리드는 이전 strict 기준 실행이 22,000 step까지 계속된 뒤 저장된 것이므로, 위 이미지는 해당 도달 조건의 후속 생성물이다. 도달 판정 시점의 생성물이라고 해석하지 않는다.

## 현재 해석

AE `4×16×16 + KL`은 Flow 12.76분, Diffusion 12.72분에 raw 목표에 도달했다. Pixel raw 기준 시간은 Flow 14.23분, Diffusion 14.21분이므로 약 10% 빠르다. AE `16×8×8 + KL` Flow도 raw 93.04%로 도달했으나, Pixel 기준 시간 상한인 14.23분까지 학습한 뒤의 결과라 시간 이점은 확인되지 않았다. 두 도달 latent 모두 Pixel보다 strict 정확도는 낮고 unknown은 높다.

이 보고서는 요청대로 도달 조건의 이미지만 넣었다. `3×16`, `1×32`, `12×8`, `16×8 Diffusion`의 미도달 기록은 위 표에 상태만 표시한다.
"""


def page_text(pdf: PdfPages, fp: FontProperties) -> None:
    fig = plt.figure(figsize=(8.27, 11.69)); fig.patch.set_facecolor("white")
    fig.text(.08, .93, "BloodMNIST latent 도달 조건", fontproperties=fp, fontsize=22, weight="bold", color="#13233A")
    blocks = [
        ("공통 목표", "실제 test raw CNN 정확도 97.90%의 95%, 즉 raw 93.0006%에 처음 도달한 학습시간을 비교했다."),
        ("현재 도달 latent", "AE 4×16×16 + KL의 Flow·Diffusion은 12.7분대에 도달했다. AE 16×8×8 + KL의 Flow도 14.23분에 도달했으나, Pixel 시간 상한과 같다."),
        ("신뢰도 보조 지표", "도달 조건은 raw 목표를 넘었지만 strict 정확도는 86.98~87.53%, unknown은 9.74~10.06%다. raw 도달과 확신도는 별개로 읽어야 한다."),
        ("이미지 수록 범위", "다음 세 페이지에는 도달한 AE 4×16 Flow·Diffusion과 AE 16×8 Flow의 생성물을 클래스별 5장씩 수록했다."),
    ]
    y = .84
    for heading, body in blocks:
        fig.text(.08, y, heading, fontproperties=fp, fontsize=13, weight="bold", color="#176B87"); y -= .035
        fig.text(.08, y, body, fontproperties=fp, fontsize=10.5, color="#263238", wrap=True); y -= .12
    fig.text(.08, .05, "BloodMNIST latent 보고서 · 2026-11-04 · seed 42", fontproperties=fp, fontsize=8, color="#607D8B")
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def page_table(pdf: PdfPages, fp: FontProperties, items: list[dict]) -> None:
    fig = plt.figure(figsize=(11.69, 8.27)); fig.patch.set_facecolor("white")
    fig.text(.06, .93, "latent별 정확도와 도달 상태", fontproperties=fp, fontsize=21, weight="bold", color="#13233A")
    ax = fig.add_axes([.04, .14, .92, .70]); ax.axis("off")
    headers = ["latent", "방법", "상태", "step", "학습 분", "raw %", "strict / unknown %", "비고"]
    table = ax.table(cellText=table_rows(items), colLabels=headers, cellLoc="center", loc="center",
                     colWidths=[.20, .09, .10, .08, .09, .08, .14, .22])
    table.auto_set_font_size(False); table.set_fontsize(7.4); table.scale(1, 1.72)
    for (row, _), cell in table.get_celld().items():
        cell.get_text().set_fontproperties(fp)
        if row == 0:
            cell.set_facecolor("#176B87"); cell.get_text().set_color("white")
        elif row in (1, 2): cell.set_facecolor("#DDEFF0")
        elif row % 2 == 0: cell.set_facecolor("#F4F7F7")
    fig.text(.06, .06, "도달 판정은 raw 정확도만 사용한다. strict·unknown은 confidence 0.80 기준의 보조 지표다.", fontproperties=fp, fontsize=9, color="#455A64")
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def page_gallery(pdf: PdfPages, fp: FontProperties, image_path: Path, title: str,
                 subtitle: str, footnote: str) -> None:
    fig = plt.figure(figsize=(8.27, 11.69)); fig.patch.set_facecolor("white")
    fig.text(.08, .94, title, fontproperties=fp, fontsize=19, weight="bold", color="#13233A")
    fig.text(.08, .90, subtitle, fontproperties=fp, fontsize=10, color="#176B87")
    fig.text(.08, .865, "초록: 정상 분류 (정답·confidence ≥ 0.80)   빨강: 오분류   주황: unknown (confidence < 0.80)", fontproperties=fp, fontsize=8.5, color="#455A64")
    ax = fig.add_axes([.08, .15, .84, .68]); ax.imshow(Image.open(image_path)); ax.axis("off")
    fig.text(.08, .07, footnote, fontproperties=fp, fontsize=8.5, color="#455A64", wrap=True)
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    classifier = load_classifier(torch.device("cpu"))
    flow, flow_counts = classified_gallery(
        "bloodmnist_flow_latent4x16kl_seed42_time_limit.png", "AE4x16_Flow_CNN판정_클래스별5장.png", "AE4x16_Flow_CNN판정.csv", classifier)
    diffusion, diffusion_counts = classified_gallery(
        "bloodmnist_diffusion_latent4x16kl_seed42_time_limit.png", "AE4x16_Diffusion_CNN판정_클래스별5장.png", "AE4x16_Diffusion_CNN판정.csv", classifier)
    flow16, flow16_counts = classified_gallery(
        "bloodmnist_flow_latent16x8kl_seed42_reached.png", "AE16x8_Flow_CNN판정_클래스별5장.png", "AE16x8_Flow_CNN판정.csv", classifier)
    pixel_flow, pixel_flow_counts = classified_gallery(
        "bloodmnist_flow_pixel_seed42_reached.png", "Pixel_Flow_CNN판정_클래스별5장.png", "Pixel_Flow_CNN판정.csv", classifier)
    pixel_diffusion, pixel_diffusion_counts = classified_gallery(
        "bloodmnist_diffusion_pixel_seed42_reached.png", "Pixel_Diffusion_CNN판정_클래스별5장.png", "Pixel_Diffusion_CNN판정.csv", classifier)
    items = records()
    (OUT / "BloodMNIST_latent_도달조건_보고서.md").write_text(
        markdown(items, flow, diffusion, flow16, pixel_flow, pixel_diffusion), encoding="utf-8")
    fp = font()
    with PdfPages(OUT / "BloodMNIST_latent_도달조건_보고서.pdf") as pdf:
        page_text(pdf, fp)
        page_table(pdf, fp, items)
        page_gallery(pdf, fp, flow, "도달 latent 생성 이미지 — Flow",
                     f"AE 4×16×16 + KL · 각 혈액세포 클래스별 5장 · 정상 {flow_counts['정상 분류']} / 오분류 {flow_counts['오분류']} / unknown {flow_counts['unknown']}",
                     "이미지는 저장된 원본 그리드의 처음 5장을 재배치한 것이다. 생성 조건은 raw 목표 도달 latent이나, 그림 자체는 이후 strict 기준 실행 종료 시점의 출력이다.")
        page_gallery(pdf, fp, diffusion, "도달 latent 생성 이미지 — Diffusion",
                     f"AE 4×16×16 + KL · 각 혈액세포 클래스별 5장 · 정상 {diffusion_counts['정상 분류']} / 오분류 {diffusion_counts['오분류']} / unknown {diffusion_counts['unknown']}",
                     "이미지는 저장된 원본 그리드의 처음 5장을 재배치한 것이다. 생성 조건은 raw 목표 도달 latent이나, 그림 자체는 이후 strict 기준 실행 종료 시점의 출력이다.")
        page_gallery(pdf, fp, flow16, "도달 latent 생성 이미지 — Flow",
                     f"AE 16×8×8 + KL · 각 혈액세포 클래스별 5장 · 정상 {flow16_counts['정상 분류']} / 오분류 {flow16_counts['오분류']} / unknown {flow16_counts['unknown']}",
                     "이 그림은 raw 목표 도달 시점(16,299 step, 14.23분)에 저장된 생성물이다. Pixel 시간 상한에서 처음 도달했으므로 시간 절감은 확인되지 않았다.")
        page_gallery(pdf, fp, pixel_flow, "Pixel 기준 생성 이미지 — Flow",
                     f"Pixel 3×32×32 · 각 혈액세포 클래스별 5장 · 정상 {pixel_flow_counts['정상 분류']} / 오분류 {pixel_flow_counts['오분류']} / unknown {pixel_flow_counts['unknown']}",
                     "Pixel 기준 이미지는 기존 strict 목표 실행이 10,000 step에서 끝난 뒤 저장된 출력이다. raw 목표의 최초 도달 시점은 5,000 step이므로, 시간 비교용 최초 도달 이미지와는 다르다.")
        page_gallery(pdf, fp, pixel_diffusion, "Pixel 기준 생성 이미지 — Diffusion",
                     f"Pixel 3×32×32 · 각 혈액세포 클래스별 5장 · 정상 {pixel_diffusion_counts['정상 분류']} / 오분류 {pixel_diffusion_counts['오분류']} / unknown {pixel_diffusion_counts['unknown']}",
                     "Pixel 기준 이미지는 기존 strict 목표 실행이 10,000 step에서 끝난 뒤 저장된 출력이다. raw 목표의 최초 도달 시점은 5,000 step이므로, 시간 비교용 최초 도달 이미지와는 다르다.")
    print(OUT / "BloodMNIST_latent_도달조건_보고서.md")
    print(OUT / "BloodMNIST_latent_도달조건_보고서.pdf")


if __name__ == "__main__":
    main()
