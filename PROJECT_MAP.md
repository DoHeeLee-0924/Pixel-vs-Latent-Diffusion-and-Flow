# SCLAB 2026FW — 프로젝트 지도

최종 갱신: 2026-08-19

---

## 1. 무엇을 하려던 프로젝트인가

> **UMAP 잠재공간에서 확산모델을 돌리면 픽셀공간보다 "시간 대비 정확도"가 유리한가?**

이 질문이 원래 목표다. 중간에 여러 갈래(코어 학습, truncation, guidance)로 번졌다가
검증 과정에서 대부분 무너졌고, **원래 질문만 남았다.**

---

## 2. 최종 결론

### ✅ 살아남은 주장

> UMAP 잠재 확산(center guidance λ=6 + RF 샘플러)은 픽셀 확산 대비
> **MNIST 에서 동등한 정확도를 학습 17배·생성 32배 빠르게** 낸다.
> 이 이점의 상한은 **디코더 천장**이 정하며, 천장이 낮은 데이터셋에서는 무너진다.

| 데이터셋 | 디코더 천장 | 픽셀 | 잠재 | Δ | p | 학습 | 생성 |
|---|---|---|---|---|---|---|---|
| **MNIST** | 97.0% | 98.57±0.67 | 98.27±0.35 | **−0.30%p** | **0.528 (동등)** | **17.1배** | **31.8배** |
| **Fashion** | 76.4% | 86.53±2.69 | 77.13±1.53 | **−9.40%p** | **0.006 (열세)** | 재측정 중 | 재측정 중 |
| CIFAR-10 | 16.7% | — | — | 파이프라인 불가 | — | — | — |

- seed 0·42·100, 양쪽 100,000 step 통일, DDPM·RF 모두 EMA(0.999)
- 잠재 실측이 항상 **천장에 붙는다** (MNIST 98.27 vs 97.0, Fashion 77.13 vs 76.4)

### 같이 보고해야 할 비용
- 다양성 coverage **−21.6%**, 분포 면적 **1/6 수축** (cov_area_ratio 0.157)
- Fashion 에서 confidence≥0.80 기준 격차는 **−22.7%p** (흐린 이미지)
- 1회성 인프라 **63분** (UMAP fit + 디코더 학습쌍 + 디코더 학습)
- 샘플러가 공간에 따라 뒤바뀜: **픽셀=DDPM, 잠재=RF**

### ❌ 검증을 통과하지 못한 것 (되살리지 말 것)

| 주장 | 판정 | 근거 |
|---|---|---|
| 코어 학습이 정확도를 올린다 | 사실상 폐기 | λ=0 에서만 +24.9%p, **λ=6 에서 −17%p 역전**. 무학습 `real_core`(99.0% @ 학습 0초)에 파레토 열세 |
| 사후 truncation 이 해로운 아티팩트를 만든다 | 무해 | shell 92% 여도 정확도·다양성 우수. 해롭다는 증거 없음 |
| 샘플링 가이던스 > 사후 truncation | 반증 | 동일 coverage 보간 시 4모델 중 3개 음수 |
| `gstop`(가이던스 조기종료)이 독립 손잡이 | 반증 | gstop=1 대비 전 조건 음수. shell 감소는 `outside_frac` 0.54 교란 |
| 조건부 디코더로 천장 돌파 | 부정행위 | `z`=클래스중심 상수로도 **100.0%**, 무작위 `z` 로도 88.4% → 생성모델 무의미 |
| 국소 평균 닫힘이 천장을 예측 | 부분 반증 | MNIST·CIFAR 는 ±3.5%p 로 맞지만 **Fashion 에서 18.5%p 과대추정** |
| CIFAR 로 확장 | 중단 | 잠재 기하는 성립(ViT 특징 purity 0.959)하나 **디코딩 불가**(16.7%). 원인은 UMAP 이 가역압축이 아니기 때문 |

---

## 3. 부수적으로 얻은 것 (재사용 가치)

| 발견 | 수치 | 쓸모 |
|---|---|---|
| **표현이 UMAP 튜닝을 압도** | 튜닝 기여 0.055 vs 추출기 교체 0.48 (purity 0.141→0.959) | UMAP 쓰는 모든 연구 |
| **국소 평균 닫힘** | MNIST 96.1% / Fashion 84.3% / CIFAR 17.5% 유지율 | UMAP 역변환 가능성 진단 |
| **ball purity** | 반경 공이 그 클래스로 채워진 비율 | 반경 기반 방법의 전제 검증 |
| **z 무력화 테스트** | 조건부 디코더의 부정행위 판별 | 잠재 생성 연구 전반 |
| **근사 디코더** | `inverse_transform` 대비 2~4만 배 빠르고 0.4~0.8%p 손실 | 이 주장의 전제 |
| **Fourier 대역폭 × 차원 버그** | 고정 scale 시 k=2 81% → k=8 12% 붕괴 | 저차원 잠재 + Fourier 쓰는 누구나 |
| **측정 프로토콜 교정** | 라운드로빈 타이밍, 표본수 매칭 NN 지표 | 벤치마크 설계 |

---

## 4. 파일 지도

### 4-1. 주 실험 (루트, 살아있음)

| 파일 | 역할 |
|---|---|
| `run_baseline_vs_umap.py` | **핵심.** MNIST 픽셀 vs 잠재 시간-정확도. 다른 스크립트가 정의를 import |
| `run_fashion_pipeline.py` | Fashion 잠재 인프라 구축 (UMAP → 학습쌍 → 디코더) |
| `run_fashion_speed.py` | Fashion 픽셀 vs 잠재 시간-정확도 |
| `run_final_eval.py` | 정확도·다양성·시간 통합 평가 (32조건) |
| `gen_decoder_pairs_parallel.py` | 디코더 학습쌍 생성 (`inverse_transform` 병렬) |
| `train_decoder_v2_kl.py` | 디코더 학습 (MSE + 분류기 KL) |

### 4-2. 진단 도구 (루트, 재사용 가치)

| 파일 | 무엇을 진단 |
|---|---|
| `run_closure_test.py` | 국소 평균 닫힘 (UMAP 역변환 가능성) |
| `run_premise_diagnostics.py` | ball purity / concentration / 다봉성 / silhouette |
| `run_feature_sweep.py` | 표현(특징추출기) 6종이 purity 에 미치는 영향 |
| `run_oracle_sampling.py` | 무학습 null baseline 5종 (real/gauss/kde × full/core) |
| `run_decoder_dim_sweep.py` | 잠재 차원 × 복원 품질 |
| `run_ae_latent.py` | AE 잠재 (복원 ✓ / purity ✗ 이분법) |

### 4-3. 결과는 폐기됐으나 코드는 남김 (루트)

| 파일 | 왜 남기나 |
|---|---|
| `run_sampling_guidance.py` | 가이던스 스케줄 하니스 (404조건). 설계 자체가 재사용 가능 |
| `run_guidance_signals.py` | 신호 교체(radius/classifier/density/knn) 공통 인터페이스 |
| `run_core_training.py` | core vs random-n 짝지은 대조군 설계 |
| `report_truncation_alternatives.py` | 위 결과들의 그림 생성 |

### 4-4. 아카이브 `archive/2026FW/`

| 디렉터리 | 내용 |
|---|---|
| `01_deprecated_radius/` | 반경 기반 대규모 스윕 (center v2, radius hinge, reduced lambda, truncation sweep) |
| `02_deprecated_cifar/` | CIFAR 속도 실험 (과소전력으로 중단) |
| `03_superseded/` | 상위 스크립트로 대체된 것 |
| `04_old_notebooks/` | 초기 노트북 |
| `05_legacy_workers/` | 대규모 스윕 전용 워커·머지 유틸 |

### 4-5. 노트북 (루트)

| 노트북 | 내용 |
|---|---|
| **`2026.08.18_latent_speed_results.ipynb`** | **주 결과 시각화** (그림 6장) |
| `2026.08.16_cifar_umap_tuning.ipynb` | CIFAR UMAP 설정 32종 + 표현 비교 |
| `2026.08.13_truncation_alternatives_viewer.ipynb` | truncation 대안 3종 비교 (착지점·경로·이미지) |
| `2026.08.12_truncation_visualization.ipynb` | truncation q 별 시각화 |
| `2026.07.30_results_viewer_fixed.ipynb` | 초기 결과 뷰어 |
| `2026.08.06_umap_decoder_gpu.ipynb` | 디코더 개발 |

---

## 5. 결과 CSV 지도 (`experiment_results/`)

| 파일 | 내용 | 시드 |
|---|---|---|
| `baseline_vs_umap_pixel*.csv` | **MNIST 픽셀** 시간-정확도 (100k step) | 3 |
| `baseline_vs_umap_latent_cg6*.csv` | **MNIST 잠재** 시간-정확도 | 3 |
| `fashion_speed_*.csv` | **Fashion** 시간-정확도 | 3 |
| `closure_test.csv` | 국소 평균 닫힘 (3 데이터셋) | 3회 반복 |
| `premise_diagnostics*.csv` | ball purity 등 진단 | 1 |
| `feature_sweep.csv` | 추출기 6종 × purity | 1 |
| `umap_tuning_sweep.csv` | UMAP 설정 32종 | 1 |
| `oracle_sampling.csv` | 무학습 baseline 11조건 | 1 |
| `decoder_dim_sweep*.csv`, `ae_latent*.csv` | 디코더/잠재 차원 | 1 |
| `final_eval.csv` | 정확도·다양성·시간 32조건 | 1 |
| `sampling_guidance.csv` (404행), `guidance_signals.csv` (162행) | 가이던스 (결과 폐기) | 1 |
| `core_training.csv` (324행) | 코어 학습 (결과 폐기) | 3 |
| `pre_rfema/` | RF-EMA 수정 이전 결과 (비교용) | — |
| `pixel45k/` | 픽셀 45k step 결과 (연장 이전) | — |
| `contaminated_timing/` | GPU 경합으로 오염된 Fashion 픽셀 타이밍 | — |

---

## 6. 알려진 한계

- **단일 시드**: `final_eval`, `sampling_guidance`, `guidance_signals`, `premise_diagnostics`,
  `feature_sweep`, `oracle_sampling` 은 반복 없음. 시드 3개는 속도 실험과 `core_training` 뿐
- **다중비교 무보정**: `sampling_guidance` 404행. n=1000 에서 정확도 97% 이항 SE ≈ 0.54%p →
  1%p 미만 결론은 노이즈 이내
- **λ 스케줄 불안정**: 진행률 90% 에서 λ 1.2→6.0 급상승. 그 직후 정확도 6%p 점프하고
  변동폭 3.6배. **집계 방식에 결과가 민감**
- **coverage 상한**: 실제 데이터 자체가 0.2999 → 모든 coverage 는 ~0.30 이 천장

---

## 7. 재현 방법

```bash
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"

# MNIST 시간-정확도 (시드 3)
GPU=1 ./launch_speed_seeds.sh

# Fashion 인프라 → 속도 실험
$PY run_fashion_pipeline.py --target 66000 --workers 8
GPU=0 ./launch_fashion_speed.sh

# 진단
$PY run_closure_test.py          # 국소 평균 닫힘
$PY run_premise_diagnostics.py   # ball purity
$PY run_feature_sweep.py         # 표현 비교
$PY run_oracle_sampling.py       # 무학습 baseline

# 결과 시각화
jupyter nbconvert --to notebook --execute --inplace 2026.08.18_latent_speed_results.ipynb
```

**주의**: 시간을 측정하는 실험은 **반드시 단독 실행**할 것.
GPU 를 나눠도 CPU/PCIe 경합으로 오염된다 (실측: 편차 34%, 생성시간 5배 차이).
