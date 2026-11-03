# BloodMNIST: 기존 시간 보정 생성 실험 편입

BloodMNIST는 단일 세포 RNA 자료나 분화 시간자료가 아니라, 혈액세포 현미경 이미지 8종으로 이루어진 RGB 이미지 자료다. 따라서 이 Experience에서는 기존 MNIST/FashionMNIST/CIFAR 실험의 **이미지 생성 일반화 검증**으로 사용한다.

## 고정 기준

- 실제 이미지 기준 CNN: 공식 train/validation으로 학습하고 독립 test에서 한 번 평가한 ResNet-9 (`seed=42`)
- unknown 규칙: 최대 softmax confidence가 `0.80` 미만이면 unknown이며 정답으로 세지 않는다.
- 실제 test strict 정확도: `95.8492%`
- 생성 목표: 실제 strict 정확도 × 0.95 = **`91.0567%`**
- 생성 평가: 클래스 균등 10,000장, NFE 100, CFG 1.0
- 표본기: Diffusion은 DDPM, Flow Matching은 Euler-SDE (`churn=0.760`)
- 평가 간격: RGB 32×32인 CIFAR와 같은 5,000 update마다 한 번. 정확도가 목표 이상인 첫 측정 시점에서 멈춘다.

## 표현과 공정한 시간 비교

BloodMNIST 원본은 28×28 RGB다. 공용 생성 엔진의 32×32 규격에 맞추기 위해 원본 가장자리를 반사해 2픽셀씩만 패딩한다. 크기 보간은 하지 않는다. 생성 모델이 낸 32×32 결과는 중앙 28×28만 잘라, 이미 고정한 원본 규격 CNN에 넣는다.

1. 같은 seed에서 Pixel Flow와 Pixel Diffusion을 독립 실행한다. 각각 목표에 처음 도달한 학습시간을 기록한다.
2. latent를 학습하기 전에 실제 test 이미지를 AE `encode→decode`로 한 번 왕복시키고 같은 strict CNN 규칙으로 채점한다. 이는 AE가 라벨 정보를 얼마나 보존하는지 보는 복원 진단값이다. 생성 목표보다 크게 낮다면 그 압축 설정은 목표 달성에 불리하다고 표시한다.
3. 둘 다 도달하면, 더 오래 걸린 Pixel 모델의 시간이 AE latent Flow/Diffusion의 동일 seed 학습 상한이 된다.
4. AE 학습과 전체 train set의 latent 사전 인코딩 시간은 `prep_seconds`로 따로 기록하고, time-to-target에는 넣지 않는다. 생성·CNN 평가·체크포인트 저장 시간도 분리 기록한다.
5. Pixel 둘 중 하나라도 목표에 도달하지 못하면 latent 상한을 임의로 정하지 않는다.

실행 코드는 [online_tta_bloodmnist.py](scripts/online_tta_bloodmnist.py)이고, 큰 AE/생성 체크포인트는 `artifacts/`, 측정표와 종료 기록은 `results/time_to_target/`에 저장한다.

## 실행 순서

```bash
python Experience/bloodmnist/scripts/online_tta_bloodmnist.py --method flow --space pixel --seed 42 --device cuda:0
python Experience/bloodmnist/scripts/online_tta_bloodmnist.py --method diffusion --space pixel --seed 42 --device cuda:0
# 위 두 결과가 모두 status=reached일 때만 아래를 실행한다.
python Experience/bloodmnist/scripts/online_tta_bloodmnist.py --method flow --space latent --seed 42 --device cuda:0
python Experience/bloodmnist/scripts/online_tta_bloodmnist.py --method diffusion --space latent --seed 42 --device cuda:0
```

`--dry-run`은 데이터 어댑터, 고정 CNN 점수, 모델 구성, 시간 상한 규칙만 검사하며 학습하지 않는다.

## BloodMNIST 후속 latent 후보

첫 `4×8×8` AE는 12배 압축이고, 실제 이미지 AE 왕복 strict 정확도가 82.14%로 크게 낮았다. CIFAR에서 두 방법 모두 목표에 도달했던 `4×16×16 + KL`은 RGB 원본 대비 3배 압축이므로, BloodMNIST의 다음 후보로 사용한다. 이 조건은 `--z-ch 4 --z-hw 16 --kl 1e-6`으로 실행하며, 먼저 같은 복원 진단을 통과한 뒤 Flow와 Diffusion을 Pixel의 28분 8.9초 상한으로 비교한다.
