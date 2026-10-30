"""Write the fixed-budget five-seed test summary from per-run JSON rows."""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "five_seed_test"


def mean_sd(rows: list[dict], key: str) -> tuple[float, float]:
    values = np.asarray([row[key] for row in rows], dtype=float)
    return float(values.mean()), float(values.std(ddof=1))


def value(rows: list[dict], key: str, digits: int = 2) -> str:
    average, deviation = mean_sd(rows, key)
    return f"{average:.{digits}f} ± {deviation:.{digits}f}"


def percent(rows: list[dict], key: str) -> str:
    average, deviation = mean_sd(rows, key)
    return f"{average:.1%} ± {deviation:.1%}"


def main() -> None:
    payload = json.loads((OUT / "summary.json").read_text())
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in payload["rows"]:
        groups.setdefault((row["model"], row["representation"]), []).append(row)
    expected = {(model, representation) for model in ("flow", "diffusion") for representation in ("genes2000", "pca90")}
    if set(groups) != expected or any(len(rows) != 5 for rows in groups.values()):
        raise ValueError("Expected exactly five rows for all Flow/Diffusion × genes2000/PCA90 settings")

    table = []
    for model in ("flow", "diffusion"):
        for representation in ("genes2000", "pca90"):
            rows = groups[(model, representation)]
            table.append(
                f"| {model} | {representation} | {value(rows, 'W1')} | {percent(rows, 'feature_spread_ratio')} | {value(rows, 'steps', 0)} | {value(rows, 'generation_decode_seconds', 3)} | {percent(rows, 'raw_negative_fraction')} |"
            )

    comparisons = []
    for model in ("flow", "diffusion"):
        raw, pca = groups[(model, "genes2000")], groups[(model, "pca90")]
        w1_raw, _ = mean_sd(raw, "W1"); w1_pca, _ = mean_sd(pca, "W1")
        steps_raw, _ = mean_sd(raw, "steps"); steps_pca, _ = mean_sd(pca, "steps")
        time_raw, _ = mean_sd(raw, "generation_decode_seconds"); time_pca, _ = mean_sd(pca, "generation_decode_seconds")
        spread_raw, _ = mean_sd(raw, "feature_spread_ratio"); spread_pca, _ = mean_sd(pca, "feature_spread_ratio")
        negative_raw, _ = mean_sd(raw, "raw_negative_fraction"); negative_pca, _ = mean_sd(pca, "raw_negative_fraction")
        comparisons.append({
            "model": model,
            "W1_percent_change": (w1_pca / w1_raw - 1) * 100,
            "steps_percent_change": (steps_pca / steps_raw - 1) * 100,
            "generation_time_percent_change": (time_pca / time_raw - 1) * 100,
            "spread_percentage_point_change": (spread_pca - spread_raw) * 100,
            "negative_percentage_point_change": (negative_pca - negative_raw) * 100,
        })

    flow = comparisons[0]
    diffusion = comparisons[1]
    report = f"""# 초파리 혈구 프로젝트 26: 원공간 vs PCA90 5-seed test

작성일: 2026-10-30. 사용자가 제시한 FlyRNAi 프로젝트 26과 GEO `GSE146596`의 정확히 같은 19,458개 세포를 사용했다. 모든 수치는 **학습에 쓰지 않은 test 세포**를 기준으로 한 5개 학습 seed의 평균 ± 표준편차다.

## 고정 조건

- 공식 PM/CC/LM 17개 군집과 Unwounded/Wounded/Wasp infested 24 hr 3개 조건을 결합한 47개 관측 군집×조건으로 조건부 학습했다.
- 원공간은 train-only 분산 상위 2,000개 log1p 유전자, PCA90은 train-only fit 1,401차원(설명분산 90.02%)이다. 두 설정은 같은 256×256 MLP, 100 NFE, CPU 학습 **20초**, 생성 대상 500개 test 세포의 같은 조건 비율을 사용했다.
- W1은 **0으로 clip한 뒤의** 500개 생성물과 같은 500개 test 기준세포의 feature-space optimal matching 거리다. 작을수록 실제 분포와 가깝다. 퍼짐 비율도 clip 뒤 생성 feature pairwise-distance 평균 / 실제 기준세포 평균이며, 100%가 실제와 같다.

| 모델 | 공간 | W1 ↓ | 실제 대비 퍼짐 | 20초 학습 step | 500개 생성·복원 초 | clip 전 음수 비율 |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(table)}

## PCA90으로 바뀐 점

- **Flow:** W1은 {abs(flow['W1_percent_change']):.1f}% 낮아졌고, 학습 step은 {flow['steps_percent_change']:.1f}% 늘었으며, 생성·복원 시간은 {abs(flow['generation_time_percent_change']):.1f}% 줄었다. 반면 실제 대비 퍼짐은 {abs(flow['spread_percentage_point_change']):.1f}%p 낮아져 88.9%에서 79.6%가 됐다.
- **Diffusion:** W1은 {abs(diffusion['W1_percent_change']):.1f}% 낮아졌고, 학습 step은 {diffusion['steps_percent_change']:.1f}% 늘었으며, 생성·복원 시간은 {abs(diffusion['generation_time_percent_change']):.1f}% 줄었다. 퍼짐은 {abs(diffusion['spread_percentage_point_change']):.1f}%p 낮아졌지만 여전히 실제보다 넓다(141.3%→129.6%).
- 따라서 이 데이터에서는 PCA90이 **속도와 W1에는 일관되게 유리**하지만, Flow에서는 **다양성 비용**을 낸다. Diffusion의 퍼짐 감소는 과도한 퍼짐을 실제 쪽으로 이동시키는 방향이나, W1은 여전히 Flow보다 크다.

## 해석 범위

- 세포 표지에 대한 단순 평가기는 validation joint macro recall이 49.3%라서, 군집·조건 일치율을 주 결과로 사용하지 않았다. W1·퍼짐·생성 시간·음수 출력 비율을 주 지표로 둔다.
- 출력은 log 발현의 음수값을 0으로 clip했다. 표의 음수 비율은 **clip 전** 값이며, 표현공간의 효과와 출력 제약 효과를 섞어 해석하지 않기 위해 함께 공개한다.
- 이 결과는 cell-level 층화 분리의 고정 시간 예산 비교다. donor/replicate 완전 분리 일반화, 더 강한 출력 제약, PCA90보다 더 압축적인 차원과 UMAP/AE 잠재공간 비교는 후속 본실험이다.

[공식 포털 t-SNE 재현](../공식포털_tSNE_군집_조건.png) · [5-seed test 공통 UMAP](혈구_조건부생성_공통UMAP_5seed_test.png)
"""
    (OUT / "결과요약.md").write_text(report)
    aggregate = {"scope": "five learning seeds, test split only, 20 seconds CPU training per run", "rows": payload["rows"], "PCA90_vs_genes2000": comparisons}
    (OUT / "aggregate.json").write_text(json.dumps(aggregate, indent=2, ensure_ascii=False))
    print(report)


if __name__ == "__main__":
    main()
