# BloodMNIST AE 16×8 복원 진단 (seed 42)

공식 test 이미지가 AE를 한 번 encode→decode한 결과를, 생성물과 동일한 중앙 28×28 crop·고정 CNN·confidence `<0.80` unknown 규칙으로 채점했다.

- 실제 test strict 정확도: **95.85%**
- AE 왕복 strict 정확도: **94.94%**
- 왕복으로 인한 strict 정확도 감소: **0.91%p**
- AE 왕복 raw 정확도: 97.34%
- AE 왕복 unknown: 4.15%
- 중앙 28×28 복원 PSNR: 37.24 dB

이 값은 실제 이미지의 라벨 정보가 AE 왕복 뒤 얼마나 남는지 보여 주는 복원 진단값이다. 임의의 생성물이 이를 절대 넘을 수 없다는 수학적 상한은 아니지만, 생성 목표보다 크게 낮다면 해당 AE 압축이 목표 달성에 강한 제약을 준다는 뜻이다.

![실제(왼쪽)·AE 복원(오른쪽) 쌍](../../figures/time_to_target/bloodmnist_ae16x8kl_reconstruction_comparison.png)
