# Imagenette: 256×256 확장 실험

2026-11-05. Imagenette 10개 클래스의 고해상도 생성 실험 준비.
자동 실행 코드를 추가했다. 생성 품질·시간 이득 결과는 아직 없다.

실행 완료: 공식 아카이브 다운로드/MD5 검증, 13,394장 전체 디코딩,
파일 SHA256 기준 중복 0건, train 8,522 / validation 947 / test 3,925장.
CPU에서 실제 256 입력으로 AE 역전파, Pixel/latent Diffusion·Flow 역전파 및
2-step 샘플링을 통과했다(`results/smoke.json`). ResNet18 256 입력 역전파와
32/256 데이터셋의 경로·라벨 일치도 확인했다. 전체 학습은 실행하지 않았다.

## 데이터

- 공식 출처: https://github.com/fastai/imagenette
- `imagenette2-320.tgz`: 짧은 변 320px, 비율 유지. torchvision의 공식 MD5로 다운로드 검증.
- 오염된 라벨 CSV는 사용하지 않고 공식 클래스 폴더 라벨을 사용한다.
- RGB 변환 → 짧은 변 256 bicubic → 중앙 256 정사각형 크롭.
- 32 대조군은 위의 동일한 256 크롭을 32로 축소한다. 새로운 장면/분할을 쓰지 않는다.
- 공식 train의 클래스별 10%를 validation으로 분리(seed 42), 공식 val은 최종 test로 보존한다.
- `manifests/split.json`에 경로, 라벨, 파일 SHA256을 고정한다. 파일이 달라지면 덮어쓰지 않는다.
- 원본과 체크포인트는 이 폴더의 gitignore 대상이다. 기존 `data/` 마운트는 수정하지 않는다.

## 질문과 후속 비교

해상도가 32에서 256으로 증가할 때 Pixel 대비 AE latent의 목표 도달시간,
동일 총시간 후보 선택의 정확도 이득, 다양성 손실이 어떻게 달라지는가?

Pixel / AE에서 Diffusion(v, cosine, zero-terminal SNR)와 Flow를 비교한다.
최종 생성은 NFE100, CFG1, DDPM eta1 / Euler-SDE churn0.760으로 기존 규약과 연결한다.
AE는 우선 공간 축소 4배(`4×64×64`), 비교 후보는 8배(`4×32×32`).
32 대조군에서도 같은 공간 축소율을 쓴다. 이 설정의 성공을 미리 가정하지 않는다.

AE 복원 MSE·클래스 일치율을 먼저 검사한다. 복원 정확도는 엄밀한 생성 상한이 아니다.
고해상도 분류기는 ResNet18 scratch를 준비한다. 기존 ResNet9와 다른 평가기임을 명시하고
각 해상도의 실제 이미지 기준선을 별도로 보고한다. 검증셋 기준으로 목표·임계값을 고정한 후
최종 test는 평가에만 사용한다. 기존 test 기반 목표 규약과는 구분해서 보고한다.

GPU 파일럿으로 배치·메모리·처리량과 모델 용량을 확인한 뒤 본 비교 예산을 고정한다.
최종 결과에는 순수 생성모델 학습시간과 AE 준비/인코딩/디코딩/선택을 포함한 총비용을 모두 기록한다.
선택 전·동일 후보 무작위·내부 선택을 비교하고, 정확도 외 분포 품질과 coverage를 보고한다.
1 seed 파일럿 이후 확정 조건은 5 seed 반복한다. 생성 학습 러너는 `automatic.py`이며
동일 예산 후보 선택/coverage 평가는 후속 단계다.

## 실행

프로젝트 루트에서 기존 PyTorch 환경으로 실행한다.

```bash
python Experience/imagenette/scripts/prepare.py
python Experience/imagenette/scripts/smoke.py --device cpu
python Experience/imagenette/scripts/train_preparation.py --task classifier --device cuda:0
python Experience/imagenette/scripts/train_preparation.py --task ae --device cuda:0
```

`smoke.py`는 실제 이미지 한 장으로 AE 복원 역전파와 Pixel/latent 양쪽 Diffusion/Flow
역전파·샘플링을 검사한다. 축소 모델(base16), 무학습 AE, NFE2를 사용하므로 연구 결과가 아니다.
`train_preparation.py`는 validation으로 best를 선택하며 test를 읽지 않는다.
`--resume`이면 동일 설정의 마지막 완료 epoch에서 재개한다. 설정 변경은 거부한다.
기존 baseline 결과는 유지하고 augmented 분류기는 별도 폴더에 저장한다.

## 실행 환경

초기 CUDA 미인식은 실행 샌드박스 제한이었다. 같은 서버 `math-server2`에서 샌드박스 밖
GPU 접근을 확인했다. RTX A6000 48GB 두 장 중 GPU 1을 사용한다.
GPU 통합 검증에서 BF16 backward 오류가 발생해 자동 러너는 FP32를 사용한다.

## 백그라운드 자동 실행 (2026-11-05)

```bash
python Experience/imagenette/scripts/launch.py --gpu 1
tail -f Experience/imagenette/artifacts/automatic_v1/pipeline.log
```

터미널 종료 후에도 작업은 유지된다. 중복 실행은 파일 잠금으로 차단한다.
재부팅/프로세스 오류 후에는 위 launch 명령을 다시 실행하면 체크포인트에서 재개한다.
재부팅 시 자동 시작 서비스는 설치하지 않는다.

1. ResNet18 scratch 분류기: 60 epochs, 개별 이미지 crop/flip, cosine LR. 기존 30epoch baseline 보존.
2. 검증 정확도 ×0.95를 생성 목표로 고정, 검증 confidence 하위 5%를 보조 unknown 임계값으로 고정.
3. Pixel Flow와 Diffusion을 500 updates씩 번갈아 학습. 도달한 방법은 보존하고 나머지를 계속한다.
4. 두 Pixel 모두 도달하면 AE `4×64×64`, width64, KL 1e-6, 30epochs를 학습하고 복원 진단.
5. train만 인코딩하여 채널 표준화와 픽셀 표준편차 스케일을 고정. latent 두 방법 학습.

**수정된 사용자 지시: latent의 상한은 같은 생성 방법 Pixel의 목표 도달 학습시간이다.**
목표는 실제 validation 이미지의 고정 CNN raw 정확도 ×0.95다(절대 정확도 95%가 아님).
Latent Diffusion은 Pixel Diffusion의 시간, latent Flow는 Pixel Flow의 시간을 각각 사용한다.
두 Pixel 중 느린 쪽의 시간을 공통 상한으로 쓰지 않는다.
Latent는 먼저 목표에 도달하면 `reached`, 자신의 시간 상한에서 미도달하면 `time_limit`으로 종료한다.
상한에서는 scan 결과와 무관하게 10,000장 최종 평가를 수행한다.
상한은 업데이트 경계에서 검사하며 마지막 한 업데이트의 초과량을 `cap_overshoot_seconds`로 기록한다.
상한에 AE 학습/인코딩/평가/저장 비용은 포함하지 않고 별도 기록한다.
Pixel 기준선은 목표 도달시간을 측정하기 위해 도달할 때까지 학습한다.
AE 복원 정확도가 목표보다 낮아도 진단만 기록하며 latent 학습을 막지 않는다.
Pixel 중 하나가 계속 미도달이면 Pixel 단계가 계속되고 latent 단계는 대기한다.
명시적 중단 요청/비정상 수치/장비 오류는 별도 상태로 남긴다.
Pixel 두 기준선 도달 후 latent 두 실행이 각각 도달 또는 시간 상한으로 종료되면 완료된다.

생성기: 동일 base64, mult=(1,2,2,2), num_res2, attention16/8, EMA0.9999,
batch16, AdamW 2e-4 및 1000step warmup. 공간별 parameter 수를 기록한다.
500updates마다 1,000장 scan; 목표 이상이면 다른 난수의 10,000장으로 confirm한다.
NFE100, CFG1, DDPM eta1 / Euler-SDE churn0.760. class-balanced 평가.
고정 검증 분류기를 쓰는 1seed 탐색이며 분류 정확도 달성만으로 고품질/다양성을 주장하지 않는다.

100updates마다 모델/EMA/optimizer/RNG 체크포인트를 원자적으로 교체한다.
평가 전 RNG를 저장하므로 생성평가가 이후 학습 난수열을 바꾸지 않는다.
재시작은 마지막 체크포인트부터이며 이후 미저장 업데이트는 재실행된다.
학습시간은 데이터 로딩+업데이트이며 평가·저장 시간은 제외한다. 평가 시간은 각 행에 별도 기록한다.
전처리 시간은 해당 preparation history/done 및 latent cache에 기록한다.

- `artifacts/automatic_v1/status.json`: 현재 단계와 상태
- `pipeline.log`: 분류기/AE epoch 및 생성기 100step 진행 로그
- `{pixel,latent}_{flow,diffusion}.jsonl`: 누적 평가 기록
- `*_latest.pt`: 재개 가능한 최근 체크포인트 (무제한 누적 안 함)
- `*_latest.png`: 최근 생성 샘플
- `reference.json`, `reconstruction.json`: 고정 기준과 AE 복원 진단

안전한 일시정지: `touch Experience/imagenette/artifacts/automatic_v1/STOP`.
생성 학습 업데이트 경계에서 저장 후 멈춘다. 준비/평가 실행 중에는 해당 단계 종료 후 반영된다.
재개하려면 STOP 파일을 제거한 뒤 launch 명령을 실행한다.

검증: `tests/check_pipeline.py cuda:0`은 임시 폴더에서 실제 이미지로 Pixel/latent 두 방법의
학습·샘플링, 미도달 지속, checkpoint 재개, confirm, 도달 조건 건너뛰기를 검사한다.
검증용 작은 모델/NFE와 강제 분기용 임계값은 실제 실험 결과에 섞이지 않는다.

## 정체 진단 추가 (2026-11-10)

사용자 요청으로 `plateau.py`를 추가했다. 기존 time-to-target 판정은 변경하지 않는다.
진단은 GPU 1에서 본 학습과 순차 실행하므로 측정 학습시간에 동시 GPU 부하를 주지 않는다.
진단 비용은 순수 학습시간/latent 상한에 포함하지 않는다. 전체 경과시간은 늘어난다.

- 최초 보관: Pixel Flow 72,000step / Pixel Diffusion 71,500step의 EMA 가중치.
- 이후 각 모델별 최초 보관 시점부터 5,000updates 이상 증가할 때 추가 보관.
- 고정 평가 seed: 31001, 31002, 31003, 31004, 31005. 각 1,000장(클래스당100).
- NFE100, 배치16, 기존 샘플러/CFG/분류기 고정. 분류기 파일 SHA256도 기록.
- `artifacts/automatic_v1/plateau/<space>_<method>/step_*/ema.pt`: 덮어쓰지 않는 평가용 가중치.
- 동일 폴더 `seed_*.json`: seed별 정확도·unknown·클래스별 정확도·평가시간.
- `summary.json`: 5seed 평균·표본표준편차. `comparison.json`: 같은 seed의 시점 간 paired 변화.
- 첫/마지막 체크포인트가 15,000updates 이상 떨어진 후, 개선의 paired t 95% 구간 상한이
  1%p 미만이면 그 구간에서 1%p 이상 개선의 근거가 부족하다는 진단을 표시한다.
  5개 평가 seed의 불확실성만 반영하며 학습 seed 변동이나 미래 개선 불가능을 뜻하지 않는다.
  5seed 표본은 작으므로 정체 판정을 확정적인 결론으로 읽지 않는다.
- 중단 시 완료 seed는 재사용하고 누락된 seed만 실행한다. 과거 덮어쓴 모델은 복원할 수 없다.
- 추가 비용은 현재 속도 기준 체크포인트당 약 98분(5×19.5분), 두 모델 한 쌍 약 3시간15분.

적용 시 진행 중이던 Flow 72,000step 일반 평가를 중단하고 저장된 체크포인트에서 재개했다.
해당 미완료 평가를 결과로 사용하지 않으며, 학습 업데이트는 손실되지 않았다.
`protocol_changes.jsonl`에 변경을 기록했다. 단위 검증은 `tests/check_plateau.py`.

## 평가 간격 변경 (2026-11-11, 최신 규칙)

사용자 요청으로 일반 평가를 500에서 **5,000 step 간격**으로 변경했다.
Flow 82,000 / Diffusion 81,000의 저장 체크포인트에서 재개하며 두 모델 모두
다음 평가는 **85,000**, 이후 **90,000·95,000…**이다. 재개 step에 5,000을
단순 가산하지 않고 절대 step 경계에 맞춘다. latent 시간 상한의 최종 평가는 유지한다.
고정 5seed 진단 역시 85,000부터 동일 경계에 맞춘다.
Flow 82,000 진단의 완료된 4seed와 EMA는 보존하고, 중단된 5번째 평가는 재실행하지 않는다.
현재 프로토콜 변경 이전 완료 기록은 그대로 유지하므로 평가 밀도가 달라진 구간을 구분해서 읽는다.
1,000장 scan / 필요시 10,000장 confirm, 목표 85.17%, 방법별 latent 시간 상한,
100step마다 재개용 저장은 바뀌지 않는다. 변경 이력은 `protocol_changes.jsonl`에 저장한다.

## Pixel 보류 / latent 먼저 탐색 (2026-11-13)

사용자 요청으로 Pixel 프로세스를 보류하고 별도 `latent_first_v1` 실행을 시작했다.
Pixel Flow 115,000step / 71,234.50초, Diffusion 110,000step / 68,142.54초의
모델·optimizer·EMA·RNG 체크포인트 및 평가/진단 기록을 원래 폴더에 보존한다.
Flow 115,000의 미완료 진단도 완료 seed 파일만 보존한다.

둘 다 목표 미도달이므로 이 시간은 **목표 도달시간이 아니다**.
Latent 탐색은 각각의 Pixel 누적 학습시간을 임시 상한으로 사용한다.
원래 목표 도달시간 비교 실험과 혼합하지 않도록 별도 결과 폴더와
`paused_pixel_*_elapsed_NOT_time_to_target` cap_source를 기록한다.

순서: AE 4×64×64(width64, KL1e-6) 30epochs → validation 복원 진단 → train 인코딩 →
latent Flow/Diffusion. 목표 85.17%, 5,000step 일반 평가, 상한 최종 평가,
고정 5seed 진단을 유지한다. 목표 도달 시 조기 종료, 미도달 시 방법별 임시 상한에서 종료한다.
AE 준비·평가·인코딩 시간은 생성 학습 상한에서 제외한다.

- Pixel 보류 정보: `artifacts/automatic_v1/pixel_hold.json`, `STOP`
- Latent 진행: `artifacts/latent_first_v1/status.json`, `pipeline.log`
- Latent 설정: `artifacts/latent_first_v1/config.json`
- 실행 코드: `scripts/latent_first.py`; GPU1에서 독립 백그라운드 실행.
- 두 파이프라인은 원래 pipeline.lock을 공유하므로 동시 실행을 차단한다.
- Pixel은 사용자 재개 지시 전까지 보류한다. 재개 시 해당 STOP 파일을 명시적으로 해제해야 한다.

## 2026-11-15 생성 형태 진단

원본/AE 복원, 샘플링 수식, 고정 노이즈 체크포인트 및 sampler/CFG 비교를
`scripts/diagnose_visual.py`로 수행했다. 네 모델 26조건, 총 520장 생성 진단은
`artifacts/visual_diagnosis_v1/`에 저장했다. 기존 학습·목표 도달 기록은 변경하지 않았다.
기본 수식 검사와 복원에서는 심한 형태 붕괴를 설명하는 오류가 발견되지 않았지만,
생성 모델의 구조 왜곡은 남았다. Pixel/Latent attention 배치 차이도 확인했다.
해석과 제한사항은 [진단 보고서](reports/visual_diagnosis_20261115.md)에 기록했다.
