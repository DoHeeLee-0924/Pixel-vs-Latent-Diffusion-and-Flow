# BloodMNIST CNN 기준선

공식 train/validation/test 분할을 사용했다. validation 정확도가 가장 높은 epoch을 고르고, 그때의 모델을 독립 test에 한 번 평가했다.

- 모델: ResNet-9, RGB 28×28 입력, seed 42
- 최고 validation 정확도: 98.66% (epoch 49)
- 독립 test 정확도: **97.90%**
- 클래스 균등 평균 정확도: 97.90%
- 이후 생성 실험의 95% 목표: **93.00%** (= 실제 test CNN 정확도 × 0.95)

| 클래스 | test 장수 | 정확도 | 평균 confidence |
|---|---:|---:|---:|
| Basophil | 244 | 97.54% | 0.935 |
| Eosinophil | 624 | 100.00% | 0.954 |
| Erythroblast | 311 | 97.75% | 0.948 |
| Immature granulocyte | 579 | 94.47% | 0.931 |
| Lymphocyte | 243 | 99.18% | 0.945 |
| Monocyte | 284 | 96.48% | 0.937 |
| Neutrophil | 666 | 97.75% | 0.944 |
| Platelet | 470 | 100.00% | 0.953 |

![독립 test 혼동행렬](../figures/bloodmnist_resnet9_confusion.png)
