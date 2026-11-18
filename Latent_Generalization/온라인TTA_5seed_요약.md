# 5-seed 재현성 요약

도달 시간은 성공 실행만의 조건부 통계이며 미도달을 0 또는 상한 도달로 대체하지 않는다. 도달 수와 완료 수를 함께 읽는다. 픽셀 대비 비율은 동일 seed·동일 방법의 픽셀 도달 시간을 분모로 쓴다.

| 조건 | 완료/5 | 도달/완료 | 미도달 | 성공 실행 평균 학습(분) | 성공 실행 평균 픽셀 대비 비율 |
|---|---:|---:|---:|---:|---:|
| cifar_diffusion | 5/5 | 5/5 | 0 | 121.03 | 1.000 |
| cifar_diffusion-gpca1024 | 5/5 | 0/5 | 5 | — | — |
| cifar_diffusion-lat12x8kl | 5/5 | 0/5 | 5 | — | — |
| cifar_diffusion-lat16x8kl | 5/5 | 0/5 | 5 | — | — |
| cifar_diffusion-lat1x32kl | 5/5 | 0/5 | 5 | — | — |
| cifar_diffusion-lat3x16kl | 5/5 | 0/5 | 5 | — | — |
| cifar_diffusion-lat4x16kl | 5/5 | 5/5 | 0 | 89.61 | 0.748 |
| cifar_diffusion-pca4x8 | 5/5 | 0/5 | 5 | — | — |
| cifar_diffusion-umap32 | 5/5 | 0/5 | 5 | — | — |
| cifar_flow | 5/5 | 5/5 | 0 | 120.40 | 1.000 |
| cifar_flow-gpca1024 | 5/5 | 0/5 | 5 | — | — |
| cifar_flow-lat12x8kl | 5/5 | 0/5 | 5 | — | — |
| cifar_flow-lat16x8kl | 5/5 | 0/5 | 5 | — | — |
| cifar_flow-lat1x32kl | 5/5 | 0/5 | 5 | — | — |
| cifar_flow-lat3x16kl | 5/5 | 0/5 | 5 | — | — |
| cifar_flow-lat4x16kl | 5/5 | 5/5 | 0 | 95.75 | 0.799 |
| cifar_flow-pca4x8 | 5/5 | 0/5 | 5 | — | — |
| cifar_flow-umap32 | 5/5 | 0/5 | 5 | — | — |
| fashion_diffusion | 5/5 | 5/5 | 0 | 5.94 | 1.000 |
| fashion_diffusion-lat1x16kl | 5/5 | 4/5 | 1 | 5.64 | 0.947 |
| fashion_diffusion-lat2x8 | 5/5 | 0/5 | 5 | — | — |
| fashion_diffusion-lat2x8kl | 5/5 | 0/5 | 5 | — | — |
| fashion_diffusion-lat4x8kl | 5/5 | 1/5 | 4 | 5.92 | 1.000 |
| fashion_diffusion-pca2x8 | 5/5 | 0/5 | 5 | — | — |
| fashion_diffusion-umap32 | 5/5 | 0/5 | 5 | — | — |
| fashion_flow | 5/5 | 5/5 | 0 | 5.94 | 1.000 |
| fashion_flow-lat1x16kl | 5/5 | 4/5 | 1 | 5.95 | 1.000 |
| fashion_flow-lat2x8 | 5/5 | 0/5 | 5 | — | — |
| fashion_flow-lat2x8kl | 5/5 | 0/5 | 5 | — | — |
| fashion_flow-lat4x8kl | 5/5 | 0/5 | 5 | — | — |
| fashion_flow-pca2x8 | 5/5 | 0/5 | 5 | — | — |
| fashion_flow-umap32 | 5/5 | 0/5 | 5 | — | — |
| mnist_diffusion | 5/5 | 5/5 | 0 | 3.15 | 1.000 |
| mnist_diffusion-lat1x16kl | 5/5 | 5/5 | 0 | 1.51 | 0.478 |
| mnist_diffusion-lat2x8 | 5/5 | 5/5 | 0 | 1.85 | 0.586 |
| mnist_diffusion-lat2x8kl | 5/5 | 5/5 | 0 | 1.85 | 0.585 |
| mnist_diffusion-lat4x8kl | 5/5 | 5/5 | 0 | 1.99 | 0.629 |
| mnist_diffusion-pca2x8 | 5/5 | 0/5 | 5 | — | — |
| mnist_diffusion-umap32 | 5/5 | 5/5 | 0 | 1.21 | 0.384 |
| mnist_flow | 5/5 | 5/5 | 0 | 3.18 | 1.000 |
| mnist_flow-lat1x16kl | 5/5 | 5/5 | 0 | 1.47 | 0.464 |
| mnist_flow-lat2x8 | 5/5 | 5/5 | 0 | 1.95 | 0.612 |
| mnist_flow-lat2x8kl | 5/5 | 5/5 | 0 | 1.88 | 0.589 |
| mnist_flow-lat4x8kl | 5/5 | 5/5 | 0 | 1.90 | 0.598 |
| mnist_flow-pca2x8 | 5/5 | 0/5 | 5 | — | — |
| mnist_flow-umap32 | 5/5 | 5/5 | 0 | 0.72 | 0.229 |
