# 발표용 노트북·그림

- 01: 230개 원시 기록과 46조건 DataFrame, 전체 조건 시간/정확도 별도 그래프.
- 02: 한 번 이상 도달한 조건과 5/5 도달한 조건의 시간/정확도 별도 그래프.
- 03: 목표 도달 체크포인트에서 후속 생성한 Pixel/latent 이미지. 같은 방법·학습 seed, 생성 반복 0. 가용 68개 latent 성공 실행 모두 PNG 저장; 노트북에는 조건별 최소 유효 seed 표시.
- 04: 동일 시간 예산에서 Pixel/latent 무작위/밀도/내부 점수의 500장 정확도, 대응 정확도 상승(%p), 학습·생성 시간, 선택별 이미지 예시.

각 노트북은 셀 실행 결과를 포함한다. figures의 PNG는 PPT용, SVG는 확대·편집용이다. tables는 UTF-8 BOM CSV다. 노트북 재실행에는 서버 SCLAB_2026FW 원자료와 numpy/pandas/matplotlib/IPython이 필요하다. 작업 디렉터리는 프로젝트 또는 하위 폴더로 설정한다.

시간은 생성모델 학습시간이며 준비·평가·저장은 제외한다. TTA 목표는 실제 테스트 이미지 정확도의 95%, 상한은 seed별 Pixel 두 방법 도달시간 중 최댓값이다. 전체 그래프는 조기 성공 종료와 상한 실패 종료를 함께 표시한다. 도달 그래프는 성공 seed만의 조건부 평균이므로 n/5를 함께 읽는다.

선택 실험 예산은 같은 방법·seed Pixel 학습+500장 생성시간이다. 3회 생성 반복을 학습 seed 안에서 먼저 평균한다. Fashion 선택은 4/5 성공 seed의 보조 분석이다. 밀도 선택은 CIFAR에서 정확도를 낮추며 내부 점수 선택의 정확도 향상에는 특징 다양성 감소가 동반된다.

이미지는 TTA 평가의 10,000장 자체가 아닌 동일 도달 체크포인트의 후속 생성 결과다. Fashion Diffusion AE4×8×8+KL seed0의 후속 NPZ는 없어 manifest에 누락을 명시했다. 새 학습·샘플링은 하지 않았다.

## 이미지 CNN 판정 추가

03·04의 생성 이미지에는 Correct(초록), Wrong(빨강), Unknown(주황), 예측 클래스 pred, 최대 softmax 확률 p를 표시했다. Unknown 판정을 먼저 적용한다. Correct는 기존 Normal과 같으며 전체 Accuracy와 다르다. 그래프 Accuracy에는 낮은 confidence의 정답도 포함한다.

원래 임계값 실수는 NPZ에 저장되지 않았으므로 모든 완료 실행의 confidence 순위와 Unknown 개수로 판정이 동일한 구간을 복원했다. 294개 완료 실행, 996개 전체/선택 평가군에서 accuracy/normal/wrong/unknown을 원기록과 대조했다. 추정 구간의 중간값은 저장 표본의 판정을 정확히 재현하지만 원래 테스트 분위수의 정확한 실수값이라고 주장하지 않는다. 검증 자료는 tables/cnn_annotation_threshold_audit.json, 이미지별 추적 표는 03_image_cnn_annotations.csv 및 04_image_cnn_annotations.csv다.

## 03 최신 배치

03 노트북은 데이터셋×생성모델별 총 6장으로 변경했다. 왼쪽 Pixel, 오른쪽 목표 도달 latent 조건을 한 열씩 배치하고 행은 클래스 0~9, 클래스별 한 장이다. 같은 그림 안에서는 같은 학습 seed를 사용한다. 가용 latent 조건 수가 가장 많은 seed(동률이면 최소)를 사용하며 정확도로 고르지 않는다. 최신 PPT 이미지는 figures/03_side_by_side/, 이전 샘플 3장 배치는 figures/03_generated/에 보존한다. 현재 배치의 출처·판정은 tables/03_side_by_side_columns.csv와 03_side_by_side_cnn_annotations.csv다.

## 최신 표시 방식: 색상만
03_side_by_side 및 04_images 그림은 CNN 판정을 테두리 색으로만 표시한다(초록 Correct, 빨강 Wrong, 주황 Unknown). 개별 이미지 아래 판정 글자·예측 클래스·confidence는 제거했고, 그림 하단에 색상 범례만 남겼다. 수치와 원시 판정은 CSV에 유지한다. 03_generated는 이전 배치 보존본이다.

## 04 최신 통합 배치
04 노트북은 mnist_diffusion / mnist_flow / fashion_diffusion / fashion_flow / cifar_diffusion / cifar_flow의 6개 묶음이다. 각 묶음에서 latent 조건들을 함께 비교하는 정확도·상승폭·시간 그래프와 통합 이미지가 순서대로 나온다. 이미지는 Pixel 한 열 + latent별 무작위/밀도/내부 점수 세 열이며 클래스별 한 장이다. 판정은 색으로만 표시한다. 최신 파일: figures/04_grouped/. 기존 조건별 파일은 이전 배치로 보존한다.

## 05 다양성 통합 시각화
05_다양성_정확도_통합시각화.ipynb: 전체 14조건 변화 요약, 정확도–특징 퍼짐 관계, 데이터셋×모델별 6개 대시보드. Pixel/무작위/밀도/내부 점수를 동일 500장 기준으로 비교한다. seed 평균±표준편차이며 Fashion은 4/5 seed다. 최신 그래프 8장은 figures/05_diversity/에 PNG·SVG로 저장했다. 전체 DF는 tables/diversity_*.csv에 저장했다. 다양성은 동일 CNN 특징 기반 지표이며 가까운 이웃 비율은 이미지 복제율이 아니다. 참조 커버리지의 이론적 상한은 50%다.
