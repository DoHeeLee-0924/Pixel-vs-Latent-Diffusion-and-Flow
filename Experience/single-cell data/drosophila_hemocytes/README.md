# 초파리 혈구: 포털 프로젝트 26과 같은 일반 single-cell 실험

이 실험은 사용자가 제시한 DRSC/FlyRNAi 포털의 프로젝트 26을 기준으로 한다. 원자료는 Tattikota et al.의 GEO `GSE146596` count matrix이며, 포털 API에서 동일 세포의 공식 PM/CC/LM 군집명·조건·t-SNE 좌표를 받는다.

포털 그림의 점 하나는 세포 하나다. `PM1`–`PM12`, `CC1`–`CC2`, `LM1`–`LM2`, `non-hemo`는 KMeans처럼 새로 만든 군집이 아니라 저자들이 통합 분석 뒤 부여한 17개 군집 주석이다. 조건도 `Unwounded`, `Wounded`, `Wasp infested 24 hr`로 주어져 있다.

## 이 데이터로 바뀌는 점

| PBMC3k 파일럿 | 프로젝트 26 혈구 데이터 |
|---|---|
| 라벨 없는 단일 조건 데이터 | 17개 공식 군집과 3개 실험 조건 |
| 시각화용 KMeans | 포털·논문의 PM/CC/LM 주석 |
| 무조건 생성만 가능 | 군집·조건 조건부 생성 가능 |
| 군집 정확도 평가 불가 | 생성물의 군집/조건 비율, 클래스별 coverage, 경계 분석 가능 |

## 고정할 1차 비교

1. 원공간: 원 count를 library-size 10,000 정규화하고 `log1p`한 뒤, **학습 세포에서만** 고른 분산 상위 2,000개 유전자.
2. PCA90: 같은 학습 세포의 표준화 전 log 발현값으로 PCA를 fit하여 누적 설명분산 90%에 처음 도달한 차원.
3. 두 공간에서 Flow Matching·Diffusion을 모두 `공식 군집 × 실험 조건`으로 조건부 학습한다.
4. 생성물은 원공간으로 복원해 실제 test 세포와 비교한다. 주 지표는 W1, coverage, 클래스·조건 비율 오차, 클래스 내부 퍼짐이다.
5. 포털 Harmony t-SNE는 실제 데이터의 참조 그림으로 보관한다. 생성 데이터를 그 좌표계로 억지로 투영하지 않으며, 생성 비교용 지도는 학습 세포에만 fit한 별도 UMAP으로 만든다.

저자들은 3개 조건, 3–4개 replicate, 총 19,458개 세포를 통합했고 batch effect를 Harmony로 보정했다. 이 실험에서 Harmony t-SNE를 원공간 생성 품질 지표로 쓰지 않는 이유다.

## 상태

`prepare_drosophila.py`가 GEO count matrix와 포털 주석을 세포 ID로 정확히 결합한다. 원자료·중간 배열은 Git에서 제외하고, 출처 해시·분리·결과 요약·그림·코드만 기록한다.

원공간과 PCA90의 고정 20초 예산 5-seed test 비교를 완료했다. PCA90은 두 모델의 W1과 생성·복원 시간을 낮췄지만, Flow의 실제 대비 퍼짐은 88.9%에서 79.6%로 낮아졌다. 전체 수치와 해석은 [5-seed 결과 요약](results/five_seed_test/결과요약.md), 실제·생성 분포의 공통 지도는 [test UMAP](results/five_seed_test/혈구_조건부생성_공통UMAP_5seed_test.png)에 있다.

동일 실행은 아래처럼 재현한다. `SC_PY`에는 NumPy·PyTorch·UMAP이 설치된 Python 경로를 둔다.

```bash
SC_PY=/home/ldh3122/anaconda3/envs/이도희/bin/python \
  bash scripts/run_five_seed_test.sh
```

출처: [포털 프로젝트 26](https://www.flyrnai.org/tools/rna_seq_base/web/showProject/26/plot_coord=0/sample_id=all), [GEO GSE146596](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE146596), [원 논문](https://elifesciences.org/articles/54818).
