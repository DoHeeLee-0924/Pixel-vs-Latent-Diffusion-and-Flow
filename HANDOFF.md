# SCLAB_2026FW 작업 인계

작성 기준: **2026-11-05, Asia/Seoul**. 로컬 작업 경로: `/home/ldh3122/SCLAB_2026FW`.
브랜치 `main`, 확인한 HEAD `726c93a` (`experiment: add BloodMNIST 4x16 latent results`, 2026-11-03).

## 1. 새 세션이 먼저 알아야 할 것

이 프로젝트는 **원본 공간과 압축 표현공간에서 Diffusion/Flow를 학습할 때 목표 정확도 도달시간, 생성 비용, 다양성이 어떻게 달라지는가**를 연구한다. UMAP 자체의 우월성을 입증하는 프로젝트가 아니다. 실패와 미도달도 보존한다.

현재 가장 최근의 작업은 **Imagenette 256×256 Pixel→AE latent 자동 실험**이다. 분류기는 준비되었고 Pixel 두 방법을 교대로 학습 중인 기록이 있다. 아직 고해상도 생성 실험의 최종 성공·속도 이득 결론은 없다.

중요한 최신 사용자 지시는 Imagenette에서 **latent의 학습 상한을 같은 방법 Pixel의 목표 도달 학습시간으로 설정**하는 것이다. Flow는 Pixel Flow 시간, Diffusion은 Pixel Diffusion 시간을 사용한다. 이전 BloodMNIST/기존 5-seed 실험의 `max(Pixel Flow, Pixel Diffusion)` 공통 상한과 다르다.

**이 파일만 새 저장소로 옮기면 재개할 수 없다.** Imagenette 코드 전체를 포함한 많은 결과·코드가 미추적 상태이고, 공용 엔진 `Generate_Model`은 Git에서 제외된 외부 경로 심볼릭 링크다. 아래 이전 체크리스트를 먼저 수행해야 한다.

### 기록의 신뢰 범위

- 이 문서는 현재 파일, Git 이력·diff, 결과 JSON/CSV 및 보고서를 조사해 작성했다. 이전 모든 채팅의 전체 기록을 읽은 것은 아니다.
- 과거 수행 내용은 저장된 보고서/산출물 근거다. 이번 인계 작성 중 학습이나 테스트를 새로 실행한 것은 아니다.
- 진행 상태는 읽은 순간의 스냅샷이다. 새 세션에서는 `status.json`, 평가 기록, 실제 실행 환경을 다시 확인한다.
- 문서가 충돌하면 해당 실험의 현재 코드·고정 config·원시 측정값·최신 보고서를 대조한다. `PROJECT_MAP.md`는 9월 문서이며 폐기된 과거 결론도 포함한다.

## 2. 지금 실행 중인 Imagenette

### 확인한 상태

`Experience/imagenette/artifacts/automatic_v1/`에서 확인:

| 항목 | 확인값 |
|---|---|
| 상태 파일 | `stage=pixel_diffusion`, `status=training`, step 2400 |
| 상태 시각 | `updated_unix=1793881045.2705557` |
| 기록된 PID | 2852436 |
| 해당 Diffusion 누적 순수 학습 | 1486.79초 |
| 마지막 완료 Flow 평가 | step 2500, 학습 1547.81초, scan 정확도 59.2% |
| 마지막 완료 Diffusion 평가 | step 2000, 학습 1239.19초, scan 정확도 39.6% |
| 두 평가 상태 | `not_reached_continuing`, confirm 없음 |
| 실제 validation 정확도 | 89.651531% (947장) |
| 생성 목표 | 85.168955% = 실제 validation 정확도 × 0.95 |
| 보조 unknown threshold | validation confidence 하위 5% 값 0.77007884 |

위 학습 step과 마지막 평가 step은 서로 다른 시점의 값이다. 파일이 조사 도중에도 갱신되었다. 현재 샌드박스의 `ps`에서는 호스트 작업이 직접 보이지 않아 PID 생존 자체를 검증하지는 못했다. `status.json` 갱신과 호스트 GPU/프로세스 상태를 함께 확인한다.

1,000장 scan 한 번에도 약 1,172초가 기록되어 있다. 학습시간과 실제 경과시간은 크게 다를 수 있으며, 평가 중 상태 갱신 간격만으로 정지를 판단하면 안 된다.

### 데이터와 고정 실험 규약

- 공식 Imagenette `imagenette2-320.tgz`, 10클래스. MD5 검증, 13,394장 전체 디코딩, SHA256 기준 중복 0건.
- train 8,522 / validation 947 / test 3,925. 공식 train에서 클래스별 10%를 validation으로 분리(seed42), 공식 val은 test로 보존.
- RGB → 짧은 변 256 bicubic → 중앙 256 crop. 32 대조군은 같은 crop을 32로 축소한다.
- `manifests/split.json`으로 경로·라벨·해시 고정. 현재 config의 manifest SHA256은 `60bc6978df40b24af338d5a1730b0dd870001010ff1ac07e6482b0f2c1a37433`.
- 분류기: ResNet18 scratch, augmented 60 epochs, crop/flip, cosine LR. 기존 30epoch baseline 별도 보존. validation best 선택, test는 목표 설정에 사용하지 않는다.
- seed42, batch16, base64, mult=(1,2,2,2), num_res2, attention16/8, EMA0.9999, AdamW 2e-4, warmup1000, FP32.
- Pixel Flow/Diffusion을 500 updates씩 교대로 실행. 매 500 updates에 1,000장 scan, 목표 이상이면 별도 난수의 10,000장 confirm.
- NFE100, CFG1, DDPM eta1 / Euler-SDE churn0.760, 클래스 균등 평가.
- Pixel 두 방법이 모두 도달한 뒤 AE `4×64×64`, width64, KL1e-6, 30epochs 준비와 복원 진단, train-only latent 인코딩, latent 두 방법 실행.
- AE 복원 정확도가 목표보다 낮아도 진단만 기록하고 latent 학습은 진행한다.
- **latent 시간 상한은 방법별 Pixel 도달시간.** 상한에서는 scan과 관계없이 10,000장 최종 평가. 업데이트 경계 초과량은 `cap_overshoot_seconds`에 기록.
- Pixel은 목표 도달까지 계속한다. 하나라도 계속 미도달이면 latent는 대기한다. 임의로 성공 처리하거나 시간 상한을 만들지 않는다.
- 시간은 데이터 로딩+학습 업데이트. AE 준비·인코딩·생성평가·저장은 별도 비용이다.
- 100 updates마다 모델/EMA/optimizer/RNG를 원자적으로 저장. 평가 후 학습 RNG 복구. 재개는 마지막 저장점부터이며 미저장 update는 재실행된다.

### 코드와 산출물

| 경로 (`Experience/imagenette/` 기준) | 역할 |
|---|---|
| `README.md` | 설계·운영·수정된 시간 상한 규약 |
| `scripts/prepare.py` | 다운로드·검증·분할 준비 |
| `scripts/data.py` | 고정 split, 32/256 대응 이미지 로딩 |
| `scripts/train_preparation.py` | classifier/AE 준비, resume |
| `scripts/smoke.py` | AE/생성기 backward와 샘플링 확인 |
| `scripts/automatic.py` | Pixel→AE→latent 상태 전이와 재개 |
| `scripts/launch.py` | GPU 지정, detached 실행, 중복 방지 lock |
| `tests/check_pipeline.py` | 임시 모델로 재개·confirm·미도달·완료 분기 검증 |
| `artifacts/automatic_v1/config.json` | 현재 고정 설정 |
| `artifacts/automatic_v1/protocol_changes.jsonl` | 같은 방법 Pixel 상한으로 수정한 이력 |
| `artifacts/automatic_v1/reference.json` | 분류기·validation 목표 |
| `artifacts/automatic_v1/status.json`, `pipeline.log` | 최신 진행 상태와 로그 |
| `artifacts/automatic_v1/{pixel,latent}_{flow,diffusion}.jsonl` | 누적 평가 기록 |
| `artifacts/automatic_v1/*_latest.pt`, `*_latest.png` | 재개 체크포인트와 최근 생성 이미지 |

`reference.json`의 classifier 경로는 기존 서버 절대경로다. 이전 후 경로가 유효한지 점검한다. README 앞부분의 “전체 학습은 실행하지 않았다”는 준비 시점 문장이므로 현재 상태 설명으로 쓰지 않는다.

## 3. 지금까지 완료한 주요 연구

### 3.1 MNIST/Fashion/CIFAR 일반화와 온라인 TTA

- 초기 MNIST UMAP 실험, 디코더 복원 진단, PCA/AE 대조, CIFAR 공간형 AE/UNet 비교를 진행했다.
- 고정 step 비교 이후 시간 보정과 온라인 목표 도달시간 비교로 발전했다.
- 최신 5-seed TTA: **46조건 × 5 seed = 230개 완료, 도달 99개 / 시간 내 미도달 131개**.
- MNIST AE·UMAP은 두 방법 모두 5/5 도달, 준비를 제외한 학습시간 이득. Patch PCA는 미도달.
- Fashion은 안정적인 시간 이득을 확인하지 못했다. AE 1×16×16 두 방법은 각각 4/5 도달.
- CIFAR AE 4×16×16은 두 방법 모두 5/5 도달. 같은 seed·방법 Pixel 대비 시간 비율 평균 Diffusion 0.748, Flow 0.799. 다른 latent는 시간 내 미도달.
- 목표: 실제 test 정확도×0.95, MNIST 94.7055%, Fashion 90.3735%, CIFAR 89.3665%.
- 기존 TTA는 seed별 Pixel 두 방법 시간의 최댓값을 공통 상한으로 사용한다. Imagenette 규약을 과거 결과에 소급하지 않는다.
- 성공 실행만의 도달시간 평균이며 ±는 표본 SD(ddof=1). 미도달을 성공 평균에 섞지 않는다. 표현 캐시/분류기를 고정한 생성모델 학습 seed 반복이다.

우선 읽을 파일:

- `Latent_Generalization/온라인TTA_최종결과.md`
- `Latent_Generalization/온라인TTA_5seed_요약.md`
- `Latent_Generalization/RQ1_압축공간.md`, `전체결과.md`
- `Latent_Generalization/results/online_tta_5seed/`
- 실행 계열: `Latent_Generalization/scripts/online_tta.py`, `launch_online_tta.py`, `queue_online_tta.py`, `run_five_seeds.py`, `build_tta_final.py`

### 3.2 동일 시간 예산 생성 후 선택·다양성

- 2026-10-22 동일 시간 예산 비교: 예정/기록 300개, 정상 완료 294개. latent 주 분석180 + Pixel90 + 보조30.
- 이전 TTA 학습시간과 새 생성·선택시간을 합한 비교이며 연속 end-to-end 재학습 실험이 아니다.
- 클래스 내부 선택은 정확도를 높였지만 다양성 손실과 함께 읽는다. CIFAR density 선택은 정확도를 낮춘 반면 내부 선택은 Pixel 대비 약 +5.13%p였다.
- 생성 반복 3회를 seed 안에서 평균한 뒤 학습 seed 간 통계 계산. Fashion 6개 미도달 기록을 성공으로 바꾸지 않는다.
- 10/27 통합 보고서·밀도·내부선택 다양성 및 생성 이미지 보고서 작성 완료.

관련 파일: `Latent_Generalization/reports/20261022_equal_budget/동일시간예산_실험결과.md`, `reports/20261027_final/안내.md`, `reports/20261027_final/integrated/`, `scripts/equal_budget_selection.py`, `scripts/interior_diversity.py`, `scripts/latent_boundary*.py`, `scripts/latent_distribution.py`.

### 3.3 BloodMNIST

- 8종 RGB 혈액세포 이미지 확장. ResNet9 seed42 실제 test raw 정확도 97.8954%.
- 처음 strict 목표로 실행했으나 기존 이미지 실험과 맞추기 위해 **raw 목표 93.0006%**로 수정했다. confidence<0.80 unknown, strict/known-only는 보조 지표다.
- 28×28 원본을 반사 패딩해 32×32에서 생성하고 중앙 28×28을 CNN에 넣는다.
- raw 기준 첫 Pixel 도달: Flow5000 step 853.9초, Diffusion5000 step 852.8초. 새 latent 공통 상한은 853.9초.
- 4×16×16+KL은 기존 strict 실행의 CSV에서 raw 최초 도달을 재해석: Flow10000 step 765.5초/93.01%, Diffusion10000 step 763.2초/93.35%. 새 raw 실행과 구분한다.
- raw 통일 재실행: 3×16, 1×32, 12×8 두 방법 모두 시간 내 미도달. 16×8 Flow는 93.04% 도달, Diffusion은 92.63% 미도달.
- 초기 4×8×8 AE는 raw 복원 87.31%로 정보 손실이 컸다. 4×16×16+KL raw 복원97.54%, strict95.35%로 보존이 개선되었다. 복원 정확도는 생성물이 절대 넘지 못하는 수학적 상한이 아니다.
- strict 시절 Pixel 약28분 및 latent 미도달 기록은 역사적 기록으로 보존. 최신 raw 상한 약14분과 섞지 않는다.

관련 파일: `Experience/bloodmnist/EXPERIMENT.md`, `results/time_to_target/요약.md`, `results/time_to_target/기존_이미지_실험과의_차이_점검.md`, `scripts/online_tta_bloodmnist.py`, `scripts/run_remaining_latents.sh`, `scripts/wait_then_run_remaining_latents.sh`, `reports/blood_reached_latents_20261104/`, `reports/mnist_blood_reached_20261104/`.

### 3.4 Single-cell 및 분화 파일럿

- CITE 31,240세포×22,050유전자, 7종, 한 donor. train-only 유전자 선택/PCA와 Flow, AE/UMAP 복원 대조 완료.
- GPU queue는 문서의 대기 설명과 달리 **`pilot_completed`, GPU1, returncode0**다. `results/pilot_gpu/summary.json` 확인: 공간별300초, W1 genes1000=86.47 / PCA50=61.77 / PCA100=63.65, 퍼짐1.058/0.520/0.559. 아직 파일럿이다.
- PCA의 W1 감소를 품질 향상으로 단정하지 않는다. 실제 복원 대조에서도 퍼짐이 감소했고 음수 발현이 남는다.
- PBMC3k QC 후2,638세포. 임의 KMeans 군집은 정답 cell-type 라벨이 아니다.
- 초파리 GSE146596은 19,458 cell ID와 공식17군집·3조건 주석 결합. 5-seed/20초 CPU 비교에서 PCA90 W1 개선(Flow6.7%, Diffusion11.0%)과 생성시간 감소, Flow 퍼짐 감소를 함께 보고.
- LARRY 분화: day2 source→같은 clone의 day6 target, clone-disjoint split. 동일 물리 세포의 추적이라고 표현하지 않는다. seed42 GPU45초 파일럿에서 PCA90 Flow W1=1.09, 계통일치96.9%; 이는 외부 분류기 정확도가 아니라 계통 중심점 기준이다.
- LARRY Diffusion의 초기 DDIM 폭주에 대해 train target 0.1–99.9% reconstruction clipping+ancestral DDPM 적용. 여러 seed·긴 학습 확인이 남아 있다.

관련 문서: `Experience/single-cell data/진행상황.md`, `results/reconstruction_control/결과요약.md`, `drosophila_hemocytes/results/five_seed_test/결과요약.md`, `Experience/single-cell differentiation/larry/results/결과요약.md`.

### 3.5 초기 실험과 발표 자료

`notebooks/`, `MNIST_UMAP_초기실험_모음/`, `MNIST_UMAP_초기실험_보고서/`, 대응 ZIP, `poster_figures/`에 이전 실험·보고 자료가 있다. 초기 보고서는 최신 TTA/Imagenette 결론과 구분한다. 루트와 `notebooks/`에 동명의 `2026.07.16_final report.ipynb`가 있으므로 한쪽을 임의로 덮어쓰지 않는다.

## 4. 해결·수정한 오류와 재발 방지

| 문제 | 수정 또는 확인된 대응 | 근거/주의 |
|---|---|---|
| BloodMNIST strict/raw 기준 불일치 | 목표·종료판정을 raw로 통일, Pixel CSV 최초 raw 통과로 상한 계산 | 현재 `online_tta_bloodmnist.py` diff. 구 strict `.done.json`만 읽어 상한 결정하지 말 것 |
| Imagenette latent 공통 상한 해석 오류 | 방법별 Pixel 시간 상한으로 수정 | `automatic.py`, `config.json`, `protocol_changes.jsonl` |
| Imagenette CUDA 미인식 | README에 샌드박스 밖 동일 서버 GPU 접근 확인 기록 | GPU 부재와 접근 제한을 구분. 이번 문서 작업에서 재검증한 것은 아님 |
| Imagenette BF16 backward 오류 | 자동 러너 FP32 사용 | 기존 README와 config. 검증 없이 BF16로 되돌리지 말 것 |
| 중단·중복 실행 및 평가 RNG 영향 | lock, 원자적 최신 checkpoint, optimizer/RNG 복원, 평가 RNG 분리 | Imagenette 실행기/러너 구현 |
| 과거 CIFAR AE_HW=12 shape 불일치 | 실제16×16 학습/12×12 생성의 무효 비교 식별, 새 하니스 사용 | `PROJECT_MAP.md`, `scripts/README.md`. 12×12 최적 주장 폐기 |
| 과거 cosine 끝단 sampler 폭발 | 해당 구형 실험에서 시작 timestep/clamp/ancestral sampler 수정 | 구 실험의 수정이며 최신 v/zero-SNR 엔진에 임의 이식 금지 |
| LARRY DDIM 고차원 폭주 | train 범위 clipping과 ancestral DDPM | LARRY 결과요약. 파일럿 한계 유지 |
| 9/17 폴더 이동으로 경로/import 문제 | 일부 ROOT 유도를 상위 디렉터리로 변경, 폐기 launcher guard 보완 | `docs/CLEANUP_20260917.md` |

이번 인계에서는 위 문제를 새로 수정하거나 재현하지 않았다. 확인된 현재 코드와 과거 문서의 해결 내역을 정리한 것이다.

## 5. 수정 파일과 미커밋 상태

인계 작성 직전 추적 파일 변경은 **10개**였다. 사용자 기존 변경을 보존했고 이번 작업은 `HANDOFF.md`만 추가한다.

| 추적 파일 | 변경 내용/확인 범위 |
|---|---|
| `Experience/bloodmnist/scripts/online_tta_bloodmnist.py` | raw 목표, CSV 최초 raw 통과 기반 cap, raw 종료판정·로그/메타데이터 |
| `Experience/bloodmnist/EXPERIMENT.md` | raw 주 기준 및 후속 latent 규약 |
| `Experience/bloodmnist/results/time_to_target/요약.md` | raw 결과·기존 궤적 재해석 및 새 후보 결과 |
| `Experience/single-cell data/manifests/gpu_queue.json` | waiting→pilot_completed |
| `Latent_Generalization/RQ1_압축공간.md` | 시간보정/최종 TTA 업데이트 |
| `Latent_Generalization/전체결과.md` | 후속 결과 추가 |
| `Latent_Generalization/보고서_RQ1.ipynb` | 보고서 변경, 상세 cell별 이력은 diff 확인 필요 |
| `Latent_Generalization/보고서_RQ1.pdf` | 바이너리 변경, 전체 내용 재검증 안 함 |
| `Latent_Generalization/보고서_RQ1_코드포함.pdf` | 바이너리 변경, 전체 내용 재검증 안 함 |
| `notebooks/2026.07.16_final report.ipynb` | notebook 변경, 상세 cell별 이력은 diff 확인 필요 |

미추적 파일은 매우 많으므로 새 세션에서 전체 목록을 다시 얻는다. 주요 묶음:

- **`Experience/imagenette/` 전체**: 최신 자동 실험 코드·manifest·README·검증 코드. Git clone만으로는 빠진다.
- BloodMNIST 추가 latent CSV/done JSON/복원진단/그림, 보고서 생성 스크립트2개, 나머지 latent 실행 shell2개, reports.
- single-cell `results/pilot_gpu/`.
- `Latent_Generalization/scripts/`의 온라인 TTA/시간보정/5seed/분포/경계/동일예산/다양성 분석과 보고서 스크립트 다수.
- `Latent_Generalization/results/`의 온라인TTA/5seed/동일예산/분포/경계/생성시간 결과, figures, reports, checkpoints 디렉터리 일부.
- 최신 시간보정·온라인TTA·잠재경계·분포 관련 Markdown, 초기 MNIST 보고서·모음 ZIP, 루트 notebook, notebooks/figures, poster_figures.

```bash
git -c core.quotePath=false status --short
git diff --stat
git -c core.quotePath=false ls-files --others --exclude-standard
```

마지막 주요 커밋: `726c93a` Blood4×16 결과, `1bc6aaf` CIFAR형 latent, `6c942d3` 복원진단, `4be143e` 시간보정 결과, `1156f0e` Blood TTA 통합, `95113dc` clone-linked 분화, `ba76f07` CUDA preflight, `cde7b86` 초파리5seed. 최신 raw 기준 변경과 Imagenette는 이 커밋들에 포함되지 않는다.

## 6. 새 환경으로 이전할 때 반드시 필요한 것

### 6.1 Git 밖의 공용 엔진과 데이터

현재 루트의 링크:

| 링크 | 실제 경로 |
|---|---|
| `Generate_Model` | `/data/ldh3122/SCLAB_2026FW/Generate_Model` |
| `data` | `/data/ldh3122/SCLAB_2026FW/data` |
| `saved_models` | `/data/ldh3122/SCLAB_2026FW/saved_models` |
| `eval_cache` | `/data/ldh3122/SCLAB_2026FW/eval_cache` |

`Generate_Model/gm/`에는 `unet.py`, `latent.py`, `diffusion.py`, `flow.py`, `utils.py` 등의 실제 공용 소스가 있다. Imagenette `automatic.py`도 이를 import한다. 루트 `.gitignore`는 `/Generate_Model` 링크 자체를 제외한다. **공용 소스를 별도로 확보하고 새 환경에서 같은 논리적 위치로 연결/복사해야 한다.** 링크만 전달하면 대상이 없어 실행되지 않는다. 이 문서 작성에서는 외부 엔진을 복사하거나 Git에 추가하지 않았다.

Imagenette의 `data/`, `artifacts/`도 하위 `.gitignore`로 제외되어 있다. 정확한 이어하기에는 최소한 다음을 옮긴다:

1. Imagenette 전체 소스·tests·manifest.
2. `Generate_Model/gm/`와 실제 import에 필요한 공용 소스/설정.
3. `Experience/imagenette/data/imagenette2-320/` 또는 동일 검증 원본으로 복원할 자료.
4. `artifacts/classifier_256_resnet18_scratch_seed42_augmented/`의 best/last 및 완료·설정 기록.
5. `artifacts/automatic_v1/`의 config/reference/protocol_changes/status, 모든 평가 JSON/JSONL, 두 Pixel 최신 checkpoint와 로그. 이후 생성된 AE/latent 캐시도 포함.
6. 과거 실험을 다시 분석할 경우 해당 분류기·표현 캐시·체크포인트와 결과를 추가 이전.

실행 중인 checkpoint 복사는 파일별 시점이 다를 수 있다. 정확한 스냅샷 이전이 필요하면 아래 STOP 절차로 저장 완료를 확인한 뒤 복사한다. 이번 인계 작성은 실행 중단을 요청하거나 STOP을 만들지 않았다.

### 6.2 환경과 검증

- 문서상 기존 Python: `/home/ldh3122/anaconda3/envs/이도희/bin/python`.
- 기존 서버 GPU: RTX A6000 48GB 2장, Imagenette는 물리GPU1. launcher가 `CUDA_VISIBLE_DEVICES=1`로 지정하므로 프로세스 내부 `cuda:0`은 물리GPU1이다.
- 새 환경의 GPU/데이터 접근 및 패키지 버전은 확인되지 않았다. 기존 conda 환경과 서버 경로가 그대로 있다고 가정하지 않는다.
- 핵심 의존은 PyTorch/torchvision/Pillow 및 각 실험 NumPy·SciPy·scikit-learn·UMAP 등이다. 정확한 버전 lock은 이번에 추출하지 않았으므로 기존 환경의 export/freeze를 이전 자료에 포함하는 것이 후속 작업이다.
- 구형 `scripts/`에는 서버 절대경로가 하드코딩되어 있다. 실행 대상의 경로부터 점검한다. 공용 모듈 import 때문에 구형 스크립트 디렉터리를 임의 재배치하지 않는다.

새 환경에서 저장소 루트 기준으로 실행할 점검 예시:

```bash
git status --short
ls -ld Generate_Model data saved_models eval_cache
python scripts/check_cuda.py
python Experience/imagenette/scripts/smoke.py --device cpu
```

GPU가 사용 가능하고 다른 타이밍 실험과 겹치지 않는 시점에:

```bash
python Experience/imagenette/tests/check_pipeline.py cuda:0
```

저장된 `results/smoke.json`은 `status=passed`, `device=cuda:0`이며 작은 무학습 모델/NFE2의 AE 및 Pixel/latent 두 방법 backward+sample 통과를 기록한다. README에는 CPU smoke 통과도 기록되어 있다. 이는 생성 품질 검증이 아니다. 이번 인계에서 smoke/통합 테스트를 다시 돌리지는 않았다.

### 6.3 재개·관찰·일시정지

먼저 같은 데이터 경로와 기존 호스트의 실행 여부를 확인한다. 독립 환경의 lock은 원래 서버 프로세스를 보호하지 못한다.

```bash
cat Experience/imagenette/artifacts/automatic_v1/status.json
tail -n 30 Experience/imagenette/artifacts/automatic_v1/pipeline.log
python Experience/imagenette/scripts/launch.py --gpu 1
```

새 환경의 물리 GPU 번호가 다르면 `--gpu`를 맞춘다. 기존 설정·manifest·checkpoint를 보존한다. 재부팅 자동 시작 서비스는 없으며 재개 시 launch를 다시 실행한다.

일시정지 요청:

```bash
touch Experience/imagenette/artifacts/automatic_v1/STOP
```

학습 update 경계에서 저장 후 멈춘다. 준비/평가 중이면 해당 단계가 끝난 뒤 반영된다. 멈춤과 저장을 확인한 다음 이전한다. 재개할 때만 STOP을 제거하고 launch한다:

```bash
rm Experience/imagenette/artifacts/automatic_v1/STOP
python Experience/imagenette/scripts/launch.py --gpu 1
```

## 7. 앞으로 해야 할 일

### 최우선: 현재 Imagenette 실행 이어가기

1. 미커밋 코드·결과와 Git 밖 공용 엔진/데이터/checkpoint를 새 세션에 전달한다. 현재 인계 작업은 commit/push/업로드를 수행하지 않았다.
2. 최신 status/평가 JSONL과 config를 확인하고 중복 실행 없이 기존 checkpoint에서 계속한다.
3. Pixel 두 방법의 10,000장 confirm 도달을 기다린다. 미도달이면 계속 상태를 기록하며 임계값을 사후 낮추지 않는다.
4. AE 준비·복원 진단과 train 인코딩 후 latent가 **같은 방법 Pixel 시간 상한**을 쓰는지 확인한다.
5. latent 도달 또는 time_limit 최종10,000장 평가까지 완료한다. Pixel/latent 정확도·unknown·시간·AE 준비비·생성/평가 비용과 실패를 함께 보고한다.
6. Imagenette README의 오래된 “전체 학습 미실행” 문장을 최신 결과에 맞춰 갱신한다.

### 그 다음: 계획된 연구 확장

- Imagenette 32 대응 대조군, AE 공간축소8배 후보, 동일 총시간 후보 선택/무작위 대조/coverage 평가. 현재 자동256 파일럿의 완료 항목으로 간주하지 않는다.
- 설정을 확정한 뒤 5 learning seeds 반복. 단일 seed 분류 정확도 도달만으로 고품질·다양성 동등성을 주장하지 않는다.
- BloodMNIST는 raw/strict 표기와 기존 궤적 재해석/새 실행의 구분을 유지해 보고서 통합. 추가 seed 검증은 향후 연구다.
- Single-cell은 출력의 음수 발현 처리 정책, 같은 총시간 선택 대조군·공통 공간 평가, GPU 공존 확인 및 반복 설계가 남았다. 오래된 진행상황의 GPU 대기 문구도 완료 상태와 맞춰 갱신한다.
- LARRY는 5seed, 더 긴/목표도달 시간 비교, marker-gene 변화와 조건부 다양성 분석이 남았다.
- 미추적 연구 코드·결과·문서의 버전 관리 범위를 정리하고 대용량 artifact는 별도 보존한다. 무차별 `git add -A`로 대용량 결과와 환경 자료를 넣지 않는다.

## 8. 해석과 작업 원칙

- “목표95%”는 실제 이미지 정확도의95%이며 절대정확도95%가 아니다.
- 분류 정확도와 분포 품질/다양성은 별개다. 복원 진단값을 엄밀한 생성 상한이라 부르지 않는다.
- 검증/시험 데이터 역할, raw/strict, scan/confirm, 학습시간/총비용, 재해석/재실행을 명시한다.
- 타이밍 비교는 다른 GPU/CPU/PCIe 작업과의 경합을 확인한다. 학습시간을 실험 총 소요시간으로 쓰지 않는다.
- 오래된 실패·폐기 결과를 최신 결론으로 복원하지 않는다. `scripts/run_cifar_speed.py`와 관련 폐기 launcher는 직접 실행하지 않는다.
- 기존 사용자 변경, 원시 CSV/JSON, 재개 checkpoint를 덮어쓰거나 정리 명목으로 삭제하지 않는다.

## 9. 새 세션에 바로 붙여 넣을 요청

> 저장소 루트의 HANDOFF.md를 먼저 읽고 기존 변경을 보존해 작업을 이어가세요. 가장 최근 작업은 Experience/imagenette의 256×256 자동 생성 실험입니다. Git 밖 Generate_Model/gm, 데이터, classifier 및 automatic_v1 체크포인트가 전달되었는지 먼저 확인하세요. 최신 status/config/평가 JSONL을 읽고 기존 실행과 중복되지 않게 재개하세요. latent Flow/Diffusion 상한은 각각 같은 방법 Pixel의 목표 도달 학습시간입니다. 목표는 frozen validation raw 정확도의95%이며 test를 목표 설정에 쓰지 않습니다. Pixel 두 방법 도달 후 AE 준비·복원진단·latent 두 방법의 도달 또는 시간상한 최종평가까지 진행하고, 학습시간과 준비/생성/평가 비용 및 미도달을 구분해 보고하세요. 아직 없는 데이터나 GPU/checkpoint는 있다고 가정하지 말고 구체적으로 확인하세요.
