# PBMC3k: 일반 single-cell data 확장 실험

이 폴더는 10x Genomics PBMC3k 원시 count 행렬을 이용해, 이미지 연구의 `픽셀 공간 대 latent 공간` 비교를 일반 single-cell 데이터로 확장한다.

한 행은 세포, 한 열은 유전자이며, UMAP의 한 점은 세포 하나다. UMAP은 원본·복원·생성 세포를 같은 지도 위에서 보여 주는 보조 시각화다. 모델이 학습하거나 품질을 판정하는 주 공간은 QC·정규화·log 변환 뒤의 고변이 유전자 발현 공간이다.

## 고정한 1차 설정

- 원자료: 10x Genomics PBMC3k filtered gene-count matrix (hg19), 2,700개 세포.
- QC: 검출 유전자 200개 이상, 2,500개 미만, 미토콘드리아 count 비율 5% 미만인 세포만 유지한다. 남은 세포에서 3개 이상 세포에 나타난 유전자만 유지한다.
- 입력: library-size 10,000 정규화 후 `log1p`한 값.
- 원공간: 학습 세포의 log 발현 분산 상위 2,000개 유전자. 이는 전체 유전자 원자료가 아니라, 재현 가능한 생성 기준 공간이다.
- PCA: 학습 세포의 **표준화 전** log 발현값으로 fit하고, 누적 설명분산 90%에 처음 도달하는 차원을 `PCA90`으로 쓴다. 모델 안정화를 위한 표준화는 PCA 좌표를 얻은 뒤 별도로 한다.
- 분리: cell 수준 70/15/15, seed 20261030. 세포 종류의 신뢰 가능한 정답 라벨이 원자료에 없으므로 무작위 분리다.

## 비교 순서

1. `genes2000` 원공간과 PCA50/PCA400/PCA90의 복원 손실을 검증 세포에서 측정한다.
2. 원공간과 PCA90에서 Flow Matching 및 Diffusion CPU 파일럿을 실행한다. 이 단계의 모델 선택·시간 예산은 검증 집합만 사용한다.
3. 파일럿 설정을 고정한 뒤 동일 학습/생성 시간, 후보 수, Density 선택, 5개 학습 seed를 비교한다.
4. 최종 평가 집합은 3단계가 끝날 때 한 번만 사용한다.

PBMC3k 원자료에는 신뢰할 수 있는 세포 종류 정답이 함께 제공되지 않는다. 따라서 그림의 KMeans 군집은 보기 위한 색일 뿐, 분류 정확도나 생물학적 cell-type 정확도로 보고하지 않는다. 세포 종류별 평가가 필요하면 marker 기반 주석을 사전에 고정하거나 독립 주석이 있는 PBMC 자료를 추가해야 한다.

## 실행

현재 서버의 Python 환경은 `/home/ldh3122/anaconda3/envs/이도희/bin/python`이다.

```bash
PBMC_PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
"$PBMC_PY" scripts/prepare_pbmc3k.py
MPLCONFIGDIR=/tmp/mpl_pbmc NUMBA_CACHE_DIR=/tmp/numba_pbmc "$PBMC_PY" scripts/visualize_real_umap.py
"$PBMC_PY" scripts/reconstruction_control.py
"$PBMC_PY" scripts/pilot_generators.py --seconds 30
```

대용량 원자료, 중간 배열, 생성 샘플 및 checkpoint는 `.gitignore` 대상이다. 작은 manifest, 요약 JSON, 그림과 코드만 Git에 포함한다.
