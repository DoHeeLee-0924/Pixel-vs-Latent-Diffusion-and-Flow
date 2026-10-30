"""Write a short, evidence-bound PBMC3k pilot report from saved summaries."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    prep = json.loads((ROOT / "manifests" / "preparation.json").read_text())
    reconstruction = json.loads((ROOT / "results" / "reconstruction_control.json").read_text())
    pilot = json.loads((ROOT / "results" / "pilot_generators" / "summary.json").read_text())
    constraint = json.loads((ROOT / "results" / "pilot_generators" / "output_constraint.json").read_text())
    rows = {f"{row['model']}/{row['representation']}": row for row in pilot["rows"]}
    clipped = {f"{row['model']}/{row['representation']}": row for row in constraint["rows"]}
    flow_raw, flow_pca = rows["flow/genes2000"], rows["flow/pca90"]
    diffusion_raw, diffusion_pca = rows["diffusion/genes2000"], rows["diffusion/pca90"]
    text = [
        "# PBMC3k 일반 single-cell data 파일럿 결과",
        "",
        "작성일: 2026-10-30. 이 문서는 설정 확인용 단일 seed CPU 파일럿이며, 최종 5-seed·동일 총시간·최종 평가 결과가 아니다.",
        "",
        "## 데이터와 공간",
        "",
        f"- 10x PBMC3k 2,700개 세포에서 표준 QC 후 **{prep['qc']['cells_after_qc']:,}개 세포**, {prep['qc']['genes_after_qc']:,}개 유전자가 남았다.",
        f"- 원공간은 학습 세포에서 고른 log 발현 고변이 유전자 2,000개다. train/validation/test는 {prep['split']['counts']['train']:,}/{prep['split']['counts']['validation']:,}/{prep['split']['counts']['test']:,}개다.",
        f"- PCA90은 학습 데이터 기준 **{prep['pca90']['n_components']}차원**에서 누적 설명분산 {prep['pca90']['cumulative_explained_variance']:.2%}에 도달했다.",
        "- KMeans 군집과 UMAP 색은 시각화용이며 세포 종류 정답·분류 정확도가 아니다.",
        "",
        "## PCA 자체의 정보 손실 — 검증 세포 198개",
        "",
        "| 공간 | 복원 MSE ↓ | 복원 뒤 퍼짐/실제 퍼짐 | 동일 세포 복원 W1 ↓ |",
        "|---|---:|---:|---:|",
    ]
    for row in reconstruction["rows"]:
        text.append(f"| PCA{row['dimension']} | {row['reconstruction_mse']:.3f} | {row['feature_spread_ratio']:.1%} | {row['paired_reconstruction_W1']:.2f} |")
    text += [
        "",
        "PCA90도 복원 퍼짐이 75.6%이므로, 생성 모델의 다양성 저하는 모델만의 효과로 해석할 수 없다.",
        "",
        "## 생성 파일럿 — 각 조건 학습 20초, 검증 세포 150개",
        "",
        "| 모델 | 공간 | 입력 차원 | 파라미터 수 | 학습 step | 생성·복원 초 | clip0 W1 ↓ | clip0 퍼짐 비율 | raw 음수 비율 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(pilot["rows"], key=lambda item: (item["model"], item["representation"])):
        limited = clipped[f"{row['model']}/{row['representation']}"]
        text.append(f"| {row['model']} | {row['representation']} | {row['input_dimension']} | {row['parameter_count']:,} | {row['steps']:,} | {row['generation_seconds']:.3f} | {limited['validation_W1_after_clip']:.2f} | {limited['feature_spread_ratio_after_clip']:.1%} | {limited['raw_negative_fraction']:.1%} |")
    text += [
        "",
        "## 지금 확인된 것",
        "",
        f"- PCA90은 원공간보다 입력 차원이 {1 - flow_pca['input_dimension'] / flow_raw['input_dimension']:.1%} 작고, 같은 MLP의 파라미터 수도 {1 - flow_pca['parameter_count'] / flow_raw['parameter_count']:.1%} 작았다. 같은 20초에 Flow는 {flow_raw['steps']:,}→{flow_pca['steps']:,} step, Diffusion은 {diffusion_raw['steps']:,}→{diffusion_pca['steps']:,} step으로 증가했다.",
        f"- non-negative support를 적용한 clip0 평가에서 PCA90의 검증 W1은 Flow {clipped['flow/genes2000']['validation_W1_after_clip']:.2f}→{clipped['flow/pca90']['validation_W1_after_clip']:.2f}, Diffusion {clipped['diffusion/genes2000']['validation_W1_after_clip']:.2f}→{clipped['diffusion/pca90']['validation_W1_after_clip']:.2f}로 작았다.",
        "- clip0는 log 발현의 비음수 조건으로 고정한 후처리이며, W1을 보고 선택한 방법이 아니다. 원래 출력의 음수 비율은 함께 보고한다. clipping이 0 값을 인위적으로 늘릴 수 있으므로 이 단일 파일럿만으로 ‘PCA90이 더 좋은 생물학적 생성’이라고 결론 내릴 수 없다.",
        "",
        "## 다음 실행에서 고정할 것",
        "",
        "1. 생성 후 decoded log 발현값을 0 이상으로 clip하는 규칙과 그 시간을 모든 조건에 적용한다. raw 음수 비율과 clip 뒤 0 비율도 항상 함께 기록한다.",
        "2. 그 설정으로 같은 총시간 예산의 후보 생성·Density 선택과 Random 대조군을 구현한다.",
        "3. 설정을 고정한 뒤 5개 학습 seed와 별도 test 세트에서 W1, coverage, 퍼짐, 유전자별 평균·분산을 평가한다.",
        "",
        "[실제 세포 공통 UMAP](PBMC3k_실제_공통UMAP.png) · [파일럿 생성 공통 UMAP](pilot_generators/PBMC3k_생성_공통UMAP_파일럿.png)",
    ]
    (ROOT / "results" / "결과요약.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()
