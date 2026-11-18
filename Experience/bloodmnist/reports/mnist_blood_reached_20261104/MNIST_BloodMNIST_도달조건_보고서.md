# MNIST·BloodMNIST 도달 조건 비교 보고서

2026-11-04 · **raw 정확도 목표에 도달한 조건만** 수록

## 목적과 공통 기준

MNIST와 BloodMNIST에서 Pixel, Autoencoder latent, UMAP latent으로 Diffusion과 Flow Matching을 학습하고, 실제 test 이미지의 **raw argmax CNN 정확도 × 0.95**에 처음 도달한 순수 학습시간을 비교했다.

- 시간에는 평가용 생성, 체크포인트 저장, AE 학습·latent 사전 인코딩 시간을 넣지 않았다.
- 평가는 클래스 균등 생성 이미지 10,000장, NFE 100, CFG 1.0으로 수행했다.
- MNIST 수치는 생성모델 seed 0~4의 평균 ± 표본 표준편차다. BloodMNIST는 현재 seed 42 한 번의 측정이므로 변동성을 주장하지 않는다.
- BloodMNIST의 strict 정확도와 unknown은 보조 신뢰도 지표다. 도달 판정은 두 데이터 모두 raw 정확도로 통일했다.

| 데이터 | 실제 CNN raw 정확도 | raw 목표 |
|---|---:|---:|
| MNIST | 99.69% | 94.7055% |
| BloodMNIST | 97.90% | 93.0006% |

## MNIST: 도달 조건 전체

| 표현 | Diffusion 도달시간 | Flow 도달시간 |
|---|---:|---:|
| Pixel | 3.15 ± 0.09분 (5/5) | 3.18 ± 0.11분 (5/5) |
| AE 1×16 + KL | 1.51 ± 0.19분 (5/5) | 1.47 ± 0.08분 (5/5) |
| AE 2×8 | 1.85 ± 0.21분 (5/5) | 1.95 ± 0.28분 (5/5) |
| AE 2×8 + KL | 1.85 ± 0.20분 (5/5) | 1.88 ± 0.19분 (5/5) |
| AE 4×8 + KL | 1.99 ± 0.32분 (5/5) | 1.90 ± 0.34분 (5/5) |
| UMAP 32 | 1.21 ± 0.35분 (5/5) | 0.72 ± 0.11분 (5/5) |

MNIST에서는 표에 있는 모든 조건이 두 방법 모두 5개 seed에서 도달했다. UMAP 32는 Flow 0.72분, Diffusion 1.21분으로 가장 빨랐고, AE `1×16 + KL`도 Pixel의 약 절반 시간에 안정적으로 도달했다.

## BloodMNIST: 도달 조건 전체

| 표현·방법 | 도달 step | 순수 학습시간 | raw 정확도 | strict 정확도 | unknown |
|---|---:|---:|---:|---:|---:|
| Pixel Flow | 5,000 | 14.23분 | 94.06% | 88.96% | 8.55% |
| Pixel Diffusion | 5,000 | 14.21분 | 94.47% | 89.20% | 8.61% |
| AE 4×16 Flow | 10,000 | 12.76분 | 93.01% | 86.98% | 10.02% |
| AE 4×16 Diffusion | 10,000 | 12.72분 | 93.35% | 87.53% | 9.74% |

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
