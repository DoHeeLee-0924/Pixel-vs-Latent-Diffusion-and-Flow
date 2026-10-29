# Image data: 압축·복원 진단

2026-10-29. MNIST·Fashion-MNIST·CIFAR-10의 기존 표현 모델 20개를 재사용해 실제 이미지의 압축·복원 결과를 평가했다. 데이터셋마다 클래스별 50장×3묶음×10클래스 = 1,500장이다. 생성 모델 학습이나 새 샘플 생성은 수행하지 않았다.

- [전체 결과 및 원본·복원 예시](results/reconstruction/결과요약.md)
- [비교 CSV](results/reconstruction/summary.csv)
- [평가 프로토콜](results/reconstruction/protocol.json)
- [평가 코드](scripts/reconstruction.py)

AE는 원본 특징 퍼짐을 대체로 유지했다. 일부 PCA·UMAP에서 퍼짐이 커졌지만 분류 정확도가 하락했으므로 왜곡에 의한 거리 증가를 다양성 개선으로 해석하지 않는다. single-cell과 평가 공간·비율의 기준이 다르며 직접 수치 비교를 피한다.
