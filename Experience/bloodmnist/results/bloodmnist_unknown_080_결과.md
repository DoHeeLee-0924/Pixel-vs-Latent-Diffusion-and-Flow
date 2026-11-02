# BloodMNIST CNN: confidence < 0.80이면 unknown

기존 ResNet-9을 다시 학습하지 않고, 고정된 CNN의 test softmax 결과에만 이 규칙을 적용했다.

- 전체 test: 3,421장
- raw argmax 정확도: 97.90%
- unknown: **106장 (3.10%)**
- strict 정확도: **95.85%** (unknown을 정답으로 세지 않음)
- known-only 정확도: 98.91%
- 이 unknown 규칙을 생성 평가에도 고정할 때의 95% 목표: **91.06%**

| 클래스 | test 장수 | raw 정확도 | unknown | strict 정확도 | known-only 정확도 |
|---|---:|---:|---:|---:|---:|
| Basophil | 244 | 97.54% | 6.15% | 93.44% | 99.56% |
| Eosinophil | 624 | 100.00% | 0.64% | 99.36% | 100.00% |
| Erythroblast | 311 | 97.75% | 2.57% | 96.46% | 99.01% |
| Immature granulocyte | 579 | 94.47% | 6.74% | 90.50% | 97.04% |
| Lymphocyte | 243 | 99.18% | 4.12% | 95.88% | 100.00% |
| Monocyte | 284 | 96.48% | 5.63% | 91.55% | 97.01% |
| Neutrophil | 666 | 97.75% | 2.10% | 96.70% | 98.77% |
| Platelet | 470 | 100.00% | 0.00% | 100.00% | 100.00% |

![클래스별 classified/unknown](../figures/bloodmnist_unknown_080.png)
