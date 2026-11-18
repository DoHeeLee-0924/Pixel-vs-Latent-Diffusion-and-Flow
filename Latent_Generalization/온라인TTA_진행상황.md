# 온라인 목표 정확도 도달 시간 실험

완료 46/46조건 (도달 또는 시간 상한 종료).
목표: 실제 테스트 분류 정확도 × 0.95. 각 공간의 확산·흐름을 독립 측정한다.

MNIST/Fashion 1,000 step, CIFAR 5,000 step 간격으로 10,000장 평가(NFE 100, CFG 1). 첫 도달 시 종료하며 학습시간에서 평가·저장·표현공간 준비 비용은 제외한다. 시간 상한은 데이터셋별 픽셀 두 방법의 도달 시간 중 최댓값이다. 상한에 도달하면 step 간격과 무관하게 최종 평가한다. 픽셀의 6시간 한도는 운영상 안전장치이며 미도달 시 해당 데이터셋의 잠재 실험을 진행하지 않는다.

seed 0, 공통 warmup MNIST/Fashion 1500, CIFAR 5000. 기존 105k 시간맞춤 결과는 이 프로토콜의 결과가 아니다. 관측 간격 사이의 정확한 도달 시점은 알 수 없으며 첫 관측 도달 시각을 보고한다.

| 조건 | 상태 | step | 학습(분) | 평가(분) | 정확도 | 목표 | 상한(분) |
|---|---|---:|---:|---:|---:|---:|---:|
| cifar_diffusion-gpca1024_seed0 | time_limit | 370589 | 112.01 | 5.56 | 23.07% | 89.37% | 112.01 |
| cifar_diffusion-lat12x8kl_seed0 | time_limit | 131859 | 112.01 | 25.72 | 78.77% | 89.37% | 112.01 |
| cifar_diffusion-lat16x8kl_seed0 | time_limit | 143505 | 112.01 | 27.61 | 79.75% | 89.37% | 112.01 |
| cifar_diffusion-lat1x32kl_seed0 | time_limit | 40178 | 112.01 | 82.91 | 87.59% | 89.37% | 112.01 |
| cifar_diffusion-lat3x16kl_seed0 | time_limit | 99861 | 112.01 | 66.13 | 88.42% | 89.37% | 112.01 |
| cifar_diffusion-lat4x16kl_seed0 | reached | 85000 | 95.42 | 56.21 | 89.75% | 89.37% | 112.01 |
| cifar_diffusion-pca4x8_seed0 | time_limit | 135754 | 112.01 | 26.41 | 36.01% | 89.37% | 112.01 |
| cifar_diffusion-umap32_seed0 | time_limit | 417809 | 112.01 | 5.81 | 15.39% | 89.37% | 112.01 |
| cifar_diffusion_seed0 | reached | 40000 | 111.76 | 73.64 | 89.66% | 89.37% | 360.00 |
| cifar_flow-gpca1024_seed0 | time_limit | 378808 | 112.01 | 4.75 | 21.97% | 89.37% | 112.01 |
| cifar_flow-lat12x8kl_seed0 | time_limit | 134596 | 112.01 | 25.72 | 78.42% | 89.37% | 112.01 |
| cifar_flow-lat16x8kl_seed0 | time_limit | 139181 | 112.01 | 26.65 | 79.55% | 89.37% | 112.01 |
| cifar_flow-lat1x32kl_seed0 | time_limit | 40143 | 112.01 | 83.06 | 87.13% | 89.37% | 112.01 |
| cifar_flow-lat3x16kl_seed0 | time_limit | 99657 | 112.01 | 66.21 | 87.80% | 89.37% | 112.01 |
| cifar_flow-lat4x16kl_seed0 | reached | 90000 | 101.14 | 59.57 | 89.54% | 89.37% | 112.01 |
| cifar_flow-pca4x8_seed0 | time_limit | 140766 | 112.01 | 27.31 | 35.53% | 89.37% | 112.01 |
| cifar_flow-umap32_seed0 | time_limit | 407742 | 112.01 | 5.10 | 15.15% | 89.37% | 112.01 |
| cifar_flow_seed0 | reached | 40000 | 112.01 | 73.81 | 89.78% | 89.37% | 360.00 |
| fashion_diffusion-lat1x16kl_seed0 | reached | 5000 | 5.82 | 16.54 | 90.96% | 90.37% | 5.92 |
| fashion_diffusion-lat2x8_seed0 | time_limit | 7404 | 5.92 | 7.66 | 89.16% | 90.37% | 5.92 |
| fashion_diffusion-lat2x8kl_seed0 | time_limit | 7619 | 5.92 | 7.67 | 90.01% | 90.37% | 5.92 |
| fashion_diffusion-lat4x8kl_seed0 | reached | 7928 | 5.92 | 7.67 | 90.42% | 90.37% | 5.92 |
| fashion_diffusion-pca2x8_seed0 | time_limit | 7328 | 5.92 | 7.55 | 58.18% | 90.37% | 5.92 |
| fashion_diffusion-umap32_seed0 | time_limit | 21594 | 5.92 | 1.52 | 63.19% | 90.37% | 5.92 |
| fashion_diffusion_seed0 | reached | 2000 | 5.92 | 18.46 | 91.78% | 90.37% | 360.00 |
| fashion_flow-lat1x16kl_seed0 | time_limit | 4982 | 5.92 | 16.59 | 90.16% | 90.37% | 5.92 |
| fashion_flow-lat2x8_seed0 | time_limit | 7605 | 5.92 | 7.61 | 89.40% | 90.37% | 5.92 |
| fashion_flow-lat2x8kl_seed0 | time_limit | 7657 | 5.92 | 7.61 | 89.58% | 90.37% | 5.92 |
| fashion_flow-lat4x8kl_seed0 | time_limit | 7569 | 5.92 | 7.61 | 89.64% | 90.37% | 5.92 |
| fashion_flow-pca2x8_seed0 | time_limit | 7429 | 5.92 | 7.53 | 56.91% | 90.37% | 5.92 |
| fashion_flow-umap32_seed0 | time_limit | 21611 | 5.92 | 1.37 | 63.48% | 90.37% | 5.92 |
| fashion_flow_seed0 | reached | 2000 | 5.89 | 18.51 | 91.69% | 90.37% | 360.00 |
| mnist_diffusion-lat1x16kl_seed0 | reached | 1000 | 1.41 | 3.34 | 95.32% | 94.71% | 3.10 |
| mnist_diffusion-lat2x8_seed0 | reached | 2000 | 1.76 | 1.96 | 96.74% | 94.71% | 3.10 |
| mnist_diffusion-lat2x8kl_seed0 | reached | 2000 | 1.67 | 1.94 | 96.93% | 94.71% | 3.10 |
| mnist_diffusion-lat4x8kl_seed0 | reached | 2000 | 1.88 | 1.94 | 95.97% | 94.71% | 3.10 |
| mnist_diffusion-pca2x8_seed0 | time_limit | 3813 | 3.10 | 3.81 | 77.28% | 94.71% | 3.10 |
| mnist_diffusion-umap32_seed0 | reached | 3000 | 0.77 | 0.22 | 94.86% | 94.71% | 3.10 |
| mnist_diffusion_seed0 | reached | 1000 | 3.10 | 9.29 | 96.20% | 94.71% | 360.00 |
| mnist_flow-lat1x16kl_seed0 | reached | 1000 | 1.39 | 3.37 | 95.82% | 94.71% | 3.10 |
| mnist_flow-lat2x8_seed0 | reached | 2000 | 1.73 | 1.93 | 96.84% | 94.71% | 3.10 |
| mnist_flow-lat2x8kl_seed0 | reached | 2000 | 1.77 | 1.95 | 96.73% | 94.71% | 3.10 |
| mnist_flow-lat4x8kl_seed0 | reached | 2000 | 1.67 | 1.93 | 95.96% | 94.71% | 3.10 |
| mnist_flow-pca2x8_seed0 | time_limit | 3667 | 3.10 | 3.79 | 77.21% | 94.71% | 3.10 |
| mnist_flow-umap32_seed0 | reached | 3000 | 0.76 | 0.19 | 95.34% | 94.71% | 3.10 |
| mnist_flow_seed0 | reached | 1000 | 3.09 | 9.31 | 96.41% | 94.71% | 360.00 |
