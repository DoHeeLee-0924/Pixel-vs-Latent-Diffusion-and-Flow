"""Write a concise report for the project-26-aligned pilot."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    prep = json.loads((ROOT / "manifests" / "preparation.json").read_text())
    recon = json.loads((ROOT / "results" / "reconstruction_control.json").read_text())
    pilot = json.loads((ROOT / "results" / "conditional_pilot" / "summary.json").read_text())
    rows = {f"{row['model']}/{row['representation']}": row for row in pilot["rows"]}
    text = [
        "# 초파리 혈구 프로젝트 26: 조건부 생성 파일럿",
        "",
        "작성일: 2026-10-30. 사용자가 제시한 FlyRNAi 프로젝트 26과 동일한 세포 ID, PM/CC/LM 주석, 조건을 사용한 단일 seed·CPU 검증 파일럿이다. 최종 5-seed 및 test 결과가 아니다.",
        "",
        "## 데이터",
        "",
        f"- GEO `GSE146596`의 {prep['cells']:,}개 세포 × {prep['genes_in_GEO_count_matrix']:,}개 유전자 count matrix와 포털 API 주석을 cell ID로 100% 결합했다.",
        f"- 공식 주석은 {len(prep['official_portal_clusters'])}개 군집(PM1–12, CC1–2, LM1–2, non-hemo), 조건은 {', '.join(f'{name} {count:,}' for name, count in prep['conditions'].items())}이다.",
        f"- train/validation/test는 군집×조건 층화 분리로 {prep['split']['counts']['train']:,}/{prep['split']['counts']['validation']:,}/{prep['split']['counts']['test']:,}개다. PM6×Unwounded 3개는 train-only다.",
        f"- 원공간은 train-only 분산 상위 2,000 유전자의 library-normalized log1p 값이며, PCA90은 **{prep['pca90']['n_components']:,}차원**({prep['pca90']['cumulative_explained_variance']:.2%})이다.",
        "",
        "## PCA 정보 손실 — 실제 검증 세포 500개",
        "",
        "| 공간 | 복원 MSE ↓ | 복원 퍼짐/실제 퍼짐 | 동일 세포 복원 W1 ↓ |",
        "|---|---:|---:|---:|",
    ]
    for row in recon["rows"]:
        text.append(f"| PCA{row['dimension']} | {row['mse']:.3f} | {row['spread_ratio']:.1%} | {row['paired_reconstruction_W1']:.2f} |")
    text += [
        "",
        "PCA90은 설명분산 기준 90%이지만 실제 세포 간 평균 거리 기준 퍼짐은 91.4%다. 두 수치는 같은 지표가 아니며, 이 값을 생성 다양성으로 직접 해석하지 않는다.",
        "",
        "## 군집×조건 조건부 생성 — 조건별 학습 20초, 검증 세포 500개",
        "",
        "| 모델 | 공간 | 입력 차원 | 파라미터 | 학습 step | 생성·복원 초 | W1 ↓ | 퍼짐 비율 | 조건 일치율* | 군집 일치율* |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(pilot["rows"], key=lambda item: (item["model"], item["representation"])):
        text.append(f"| {row['model']} | {row['representation']} | {row['input_dimension']:,} | {row['parameter_count']:,} | {row['steps']:,} | {row['generation_decode_seconds']:.3f} | {row['W1']:.2f} | {row['feature_spread_ratio']:.1%} | {row['condition_agreement']:.1%} | {row['cluster_agreement']:.1%} |")
    text += [
        "",
        f"*군집×조건 평가기의 validation joint macro recall은 {pilot['evaluator']['validation_joint_macro_recall']:.1%}뿐이다. 따라서 일치율은 생성 품질의 주 결과가 아니라 보조 진단값이다.",
        "",
        "## 현재 해석",
        "",
        f"- 같은 20초에서 PCA90은 원공간보다 입력이 29.9% 작고, Flow는 {rows['flow/genes2000']['steps']:,}→{rows['flow/pca90']['steps']:,} step, Diffusion은 {rows['diffusion/genes2000']['steps']:,}→{rows['diffusion/pca90']['steps']:,} step으로 증가했다.",
        f"- PCA90의 W1은 Flow {rows['flow/genes2000']['W1']:.2f}→{rows['flow/pca90']['W1']:.2f}, Diffusion {rows['diffusion/genes2000']['W1']:.2f}→{rows['diffusion/pca90']['W1']:.2f}로 낮았다. 다만 Flow의 퍼짐은 {rows['flow/genes2000']['feature_spread_ratio']:.1%}→{rows['flow/pca90']['feature_spread_ratio']:.1%}로 줄었다.",
        "- 생성값은 log 발현의 비음수 조건에 맞춰 0으로 clip했다. 이 첫 파일럿은 clipping 전 음수 비율을 저장하지 않았으므로, 본실험에서는 raw 음수 비율과 clip 뒤 0 비율을 반드시 함께 기록한다.",
        "",
        "## 본실험 전 남은 고정 작업",
        "",
        "1. W1·coverage·군집/조건 비율 오차·군집 내부 퍼짐을 공통 평가 지표로 확정한다. 군집 평가기는 보조값으로만 둔다.",
        "2. 원공간 모델의 학습+생성 시간을 기준 예산으로 두고, PCA90에서 더 많이 생성한 후보의 Random/Density 선택을 비교한다.",
        "3. 설정 고정 후 5개 학습 seed와 test 세트로 재측정한다.",
        "",
        "[공식 포털 t-SNE 재현](공식포털_tSNE_군집_조건.png) · [조건부 생성 공통 UMAP](conditional_pilot/혈구_조건부생성_공통UMAP_파일럿.png)",
    ]
    (ROOT / "results" / "결과요약.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__": main()
