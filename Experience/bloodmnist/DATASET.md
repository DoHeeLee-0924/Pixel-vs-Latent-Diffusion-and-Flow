# BloodMNIST 데이터 확인

공식 MedMNIST 28×28 RGB BloodMNIST 파일을 그대로 사용했다. 이 데이터는 혈액세포 현미경 이미지의 8개 클래스 분류 자료이며, 단일세포 RNA 또는 세포 분화 시간자료가 아니다.

| 클래스 | train | validation | test |
|---|---:|---:|---:|
| Basophil | 852 | 122 | 244 |
| Eosinophil | 2,181 | 312 | 624 |
| Erythroblast | 1,085 | 155 | 311 |
| Immature granulocyte | 2,026 | 290 | 579 |
| Lymphocyte | 849 | 122 | 243 |
| Monocyte | 993 | 143 | 284 |
| Neutrophil | 2,330 | 333 | 666 |
| Platelet | 1,643 | 235 | 470 |

- 이미지 형태: `(28, 28, 3)` RGB uint8
- 분할 크기: train 11,959, validation 1,712, test 3,421
- 공식 데이터: https://github.com/MedMNIST/MedMNIST
- 다음 단계: 실제 test 이미지 CNN 기준선을 측정하고, 그 정확도의 95%를 생성 목표로 고정한다.
