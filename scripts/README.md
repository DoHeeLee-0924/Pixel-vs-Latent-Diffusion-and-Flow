# scripts/ — 실험·진단 스크립트

전체 맥락과 결론은 루트의 `PROJECT_MAP.md` 를 먼저 볼 것. 여기는 **어느 파일이 무엇인지**만 정리한다.

## 실행 규칙

```bash
cd /home/ldh3122/SCLAB_2026FW          # 항상 루트에서
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
$PY scripts/run_cifar_reducer.py       # 직접 실행
GPU=1 ./scripts/launch/launch_cifar_div.sh   # 백그라운드 실행기
```

**이 폴더는 일부러 평평하다.** 스크립트끼리 모듈로 import 하므로(아래 의존 그래프)
하위 폴더로 쪼개면 import 가 깨진다. 분류는 이 표로 대신한다.

```
run_baseline_vs_umap  ← run_reducer_sweep ← run_final_comparison
                      ← run_diversity     ← run_diversity
                      ← run_guidance_signals
                      ← run_retrieval_decoder
                      ← run_decoder_gan_cycle (+ run_fashion_pipeline)
run_cifar_speed       ← run_cifar_quality        (데이터·AE·Probe·UNet 정의만 재사용)
```

경로는 위치와 무관하다. 대부분 `ROOT="/home/ldh3122/SCLAB_2026FW"` 를 코드에 박아두고,
`run_fashion_pipeline` · `train_decoder_v2_kl` · `gen_decoder_pairs_parallel` 은
`__file__` 의 **상위** 디렉터리에서 루트를 유도한다 (2026-09-17 이동 시 수정).

---

## 1. 주 실험 — 살아있는 결론의 근거

| 파일 | 역할 | 실행기 |
|---|---|---|
| `run_baseline_vs_umap.py` | **핵심.** MNIST 픽셀 vs 잠재 시간-정확도. 다른 스크립트가 정의를 import | `launch/launch_speed_seeds.sh`, `launch/launch_pixel100k.sh`, `launch/launch_rfema_rerun.sh` |
| `run_fashion_pipeline.py` | Fashion 잠재 인프라 (UMAP → 학습쌍 → 디코더) | 직접 |
| `run_fashion_speed.py` | Fashion 픽셀 vs 잠재 시간-정확도 | `launch/launch_fashion_speed.sh`, `launch/launch_fashion_pixel_retime.sh` |
| `run_final_eval.py` | 정확도·다양성·시간 통합 평가 (32조건) | 직접 |
| `run_final_comparison.py` | 픽셀 / UMAP / PCA / AE 를 **같은 step·시드·분류기**로 한 표에 | `launch/launch_final_comparison.sh` |
| `run_reducer_sweep.py` | 축소법 × 차원 — 이점이 UMAP 때문인가 '작은 잠재' 때문인가 | `launch/launch_reducer_sweep.sh`, `launch/launch_reducer_confirm.sh` |
| `run_cifar_curve.py` | **CIFAR 주 실험.** 시간-정확도 곡선 + 다양성, CFG w 그리드, λ 옵션 | `launch/launch_cifar_curve.sh`, `launch_cifar_div.sh`, `launch_cifar_lam.sh`, `launch_cifar_pca.sh` |
| `run_cifar_reducer.py` | CIFAR 축소법 복원천장 스윕 (UMAP/PCA/AE-flat/AE-공간) | 직접 |
| `cifar_diversity.py` | CIFAR 다양성 지표 (ViT 특징공간 PRDC + spread), 표본수 매칭 | import 용 |
| `gen_decoder_pairs_parallel.py` | 디코더 학습쌍 생성 (`inverse_transform` 병렬) | 직접 |
| `train_decoder_v2_kl.py` | 디코더 학습 (MSE + 분류기 KL) | 직접 |

## 2. 진단 도구 — 다른 연구에도 재사용 가치

| 파일 | 무엇을 진단 |
|---|---|
| `run_cifar_diag.py` | **샘플러 버그 분리.** 1-step x0 복원(모델) vs 샘플러 vs CFG. "학습량을 늘려도 지표가 안 움직인다" 를 만나면 여기부터 |
| `run_closure_test.py` | 국소 평균 닫힘 (UMAP 역변환 가능성) |
| `run_premise_diagnostics.py` | ball purity / concentration / 다봉성 / silhouette |
| `run_feature_sweep.py` | 표현(특징추출기) 6종이 purity 에 미치는 영향 |
| `run_oracle_sampling.py` | 무학습 null baseline 5종 (real/gauss/kde × full/core) |
| `run_decoder_dim_sweep.py` | 잠재 차원 × 복원 품질 |
| `run_ae_latent.py` | AE 잠재 (복원 ✓ / purity ✗ 이분법) |
| `run_timing_interleaved.py` | 공유 GPU 혼잡에 강한 배속 측정 (라운드로빈 타이밍) |
| `run_cifar_perclass_decode.py` | CIFAR 클래스별 purity ↔ 복원 상관 |

## 3. 품질·다양성 측정 (정확도가 못 보는 축)

| 파일 | 내용 |
|---|---|
| `run_diversity.py` | λ 가 정확도를 얻는 대가 — coverage/recall/density/spread |
| `run_fid.py` | FID — 분류 정확도가 못 보는 그림 품질 |
| `run_cifar_quality.py` | CIFAR 생성물의 FID·다양성. CFG 가 분류기만 속인 것인지 판별 |

## 4. 디코더 천장 돌파 시도 (전부 실패, 코드는 보존)

| 파일 | 시도 | 결과 |
|---|---|---|
| `run_retrieval_decoder.py` | 검색 기반 디코더로 국소 평균 제거 | 실패 (k=1 이 더 나쁨) |
| `run_decoder_gan_cycle.py` | MSE + 국소 판별손실 + cycle | 실패 |

## 5. 결과는 폐기, 코드만 남김

| 파일 | 왜 남기나 |
|---|---|
| `run_cifar_speed.py` | **결과 폐기** (샘플러·shape 버그 — `deprecated/cifar_full_*`, `cifar_ratio_*`, `cifar_speed_*`). 데이터·AE·Probe·UNet 정의는 살아 있어 `run_cifar_curve.py` 가 import 한다. **직접 실행하지 말 것** |
| `run_sampling_guidance.py` | 가이던스 스케줄 하니스 (404조건). 설계는 재사용 가능 |
| `run_guidance_signals.py` | 신호 교체(radius/classifier/density/knn) 공통 인터페이스 |
| `run_core_training.py` | core vs random-n 짝지은 대조군 설계 |

## 6. 리포트 생성

| 파일 | 산출물 |
|---|---|
| `report_truncation_alternatives.py` | truncation 대안 그림 → `report_outputs/` |
| `report_perclass_decode.py` | 클래스별 디코딩 그림·표 → `report_outputs/` |

## 7. `launch/` — 백그라운드 실행기

전부 루트로 `cd` 한 뒤 `scripts/run_*.py` 를 nohup 으로 띄우고 `logs/` 에 기록한다.
PID 파일도 `logs/` 에 남는다.

| 실행기 | 띄우는 것 |
|---|---|
| `launch_speed_seeds.sh` | MNIST 시간-정확도 시드 3개 |
| `launch_pixel100k.sh` · `launch_rfema_rerun.sh` | 픽셀 100k step 연장 / RF-EMA 수정 후 재실행 |
| `launch_fashion_speed.sh` · `launch_fashion_pixel_retime.sh` | Fashion 속도 / 픽셀 타이밍 재측정 |
| `launch_reducer_sweep.sh` · `launch_reducer_confirm.sh` | 축소법 스윕 / 확인 실행 |
| `launch_final_comparison.sh` | 종합 비교 (다른 `run_*.py` 가 돌고 있으면 대기) |
| `launch_cifar_curve.sh` · `launch_cifar_div.sh` · `launch_cifar_lam.sh` · `launch_cifar_pca.sh` | CIFAR 곡선 / 다양성 / λ 검정 / PCA |
| `launch_cifar_diag.sh` | CIFAR 샘플러 진단 |
| `launch_cifar_full.sh` | **폐기된 `run_cifar_speed.py` 용.** 버그 결과를 낸다 |
| `launch_truncation_alternatives.sh` | 폐기된 가이던스·코어학습 실험 2종 |

**주의**: 시간을 재는 실험은 반드시 단독 실행할 것. GPU 를 나눠도 CPU/PCIe 경합으로 오염된다.
