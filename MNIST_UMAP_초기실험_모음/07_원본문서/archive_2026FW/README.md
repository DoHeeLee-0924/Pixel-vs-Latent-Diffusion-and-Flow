# archive/2026FW — 폐기·대체된 코드

전체 지도는 프로젝트 루트의 `PROJECT_MAP.md` 를 볼 것.
여기 있는 것은 **검증을 통과하지 못했거나 상위 스크립트로 대체된** 코드다.
지우지 않은 이유는 (a) 판정 근거를 재현할 수 있어야 하고 (b) 같은 시도를
반복하지 않기 위해서다.

## 01_deprecated_radius — 반경 기반 가설

| 파일 | 무엇이었나 | 왜 폐기 |
|---|---|---|
| `run_long_center_ddpm_generalized_v2.py` (55KB) | center guidance λ 대규모 스윕 | λ 자체는 살아남았으나 이 스윕의 해석(정확도-다양성 곡선 상승)이 반증됨 |
| `run_long_center_ddpm_v2_worker.py` (56KB) | 위의 워커 버전 | 〃 |
| `run_long_reduced_lambda_experiments.py` (47KB) | 데이터 비율 × λ 스윕 | 결과(데이터 양 무관)는 `core_training` 이 더 깔끔하게 재현 |
| `run_reduced_lambda_worker.py` (47KB) | 위의 워커 | 〃 |
| `run_radius_hinge_full.py` (35KB) | hinge center loss 90모델 스윕 | hinge > mse 는 사실이나 반경 전제가 CIFAR 로 이전 안 됨 |
| `run_radius_hinge_pilot.py` (34KB) | 위의 파일럿 | 〃 |
| `run_truncation_sweep.py` | 사후 truncation 최초 스윕 | `run_final_eval.py` / `run_sampling_guidance.py` 로 대체 |
| `report_center_v2_figures.py` | 위 결과 그림 | 〃 |
| `launch_radius_hinge_full.sh` | 실행기 | 〃 |

**핵심 판정**: 반경 기반 방법(코어 학습 / truncation / center guidance)은
잠재공간에서 "반경 = 클래스"가 성립해야 작동한다. 그 전제는 MNIST(ball purity 0.965)
에서만 성립하고 Fashion(0.665) 에서 약해지며 CIFAR raw pixel(0.142) 에서 무너진다.
게다가 MNIST 에서조차 무학습 복원추출(`real_core`, 99.0% @ 학습 0초)에 파레토 열세다.

## 02_deprecated_cifar — CIFAR 속도 실험

| 파일 | 왜 중단 |
|---|---|
| `run_cifar_speed.py` | 설계가 약 100배 과소전력. 2.93M/13.1M 파라미터 × 40k step 으로는 픽셀·잠재 **양쪽 다 무작위(10~16%)** 수준. 제대로 하려면 35~60M + attention + 300k step 필요 |
| `launch_cifar_speed.sh` | 〃 |

이 과정에서 고친 실제 버그 두 개는 코드에 주석으로 남아 있다: EMA 누락, 잠재 채널별 정규화.

## 03_superseded — 상위 스크립트로 대체

| 파일 | 대체된 곳 |
|---|---|
| `run_decoder_train_validate.py` | `train_decoder_v2_kl.py` |
| `run_decoder_v2_validate.py` | 〃 |
| `fix_stale_quick10k.py` | 일회성 데이터 정리 유틸 |

## 04_old_notebooks — 초기 노트북

`2026.06.10.ipynb`, `report.ipynb`, `INR_sine_activation.ipynb`,
`Center_DDPM_Generalized_v2_results_viewer_fixed.ipynb`, `2026.08.06_radius_hinge_center.ipynb`

## 05_legacy_workers — 대규모 스윕 전용 유틸

`make_center_v2_worker.py`, `merge_center_v2_results.py`,
`make_reduced_lambda_worker.py`, `merge_reduced_lambda_workers.py`,
`watch_stop_center_v2_main.py`, `run_hybrid_background.sh`

멀티프로세스 스윕을 쪼개고 합치는 도구. 해당 스윕이 폐기되어 같이 이동.
