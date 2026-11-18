# MNIST 손글씨 UMAP 초기 실험 모음

정리일: 2026-10-30. Fashion-MNIST·CIFAR-10 확장 이전의 MNIST UMAP 연구 계보를 모았다. 원본을 이동하거나 수정하지 않고 복사했으며, 노트북에 저장된 출력도 보존했다.

## 먼저 볼 파일

1. [2026.06.10.ipynb](01_UMAP_DDPM_RF/2026.06.10.ipynb): 초기 UMAP + DDPM/Rectified Flow 비교 정리본.
2. [2026.07.16_final report.ipynb](02_Center_Loss/2026.07.16_final%20report.ipynb): Center Loss 실험, λ 변화, 생성 정확도와 경로 분석.
3. [2026.07.30_results_viewer_fixed.ipynb](02_Center_Loss/2026.07.30_results_viewer_fixed.ipynb): 데이터 비율·λ·seed 반복 결과와 통계 시각화.
4. [Center_DDPM_Generalized_v2_results_viewer_fixed.ipynb](03_Center_Guidance/Center_DDPM_Generalized_v2_results_viewer_fixed.ipynb): Center Guidance 결과 확인.

## 구성

| 폴더 | 내용 |
|---|---|
| 01_UMAP_DDPM_RF | 4/30~6/10 MNIST UMAP 기반 DDPM/RF 노트북 |
| 02_Center_Loss | 6/30~7/30 Center Loss, 데이터 비율·λ 실험과 보고서 |
| 03_Center_Guidance | generalized/strict/100k Center Guidance 및 결과 뷰어 |
| 04_결과표 | 위 실험의 CSV, 요약, 통계, 관련 상태 파일. before_ 파일은 이전버전_참고로 분리 |
| 05_그림과표 | 노트북 소스에서 파일명으로 참조하는 기존 보고서 그림과 표 |
| 06_당시실행코드_참고 | 노트북에서 추출된 장시간 학습·워커·그림 생성 스크립트 |
| 07_원본문서 | 원래 아카이브 설명과 하이브리드 노트북 안내 |

## 결과 파일을 읽는 법

- exp0716_*: 초기 Center Loss λ·데이터 비율 실험.
- generalization_repeated_results*: MNIST 내부의 데이터 비율·seed 반복 실험. 여기서 generalization은 Fashion/CIFAR 확장을 뜻하지 않는다.
- generalization_mean_std_ci95.csv: 평균·표준편차·신뢰구간 요약.
- Center_DDPM_Generalized_100k_v2_*: 100k step Center Guidance 조건별 결과 및 요약.
- CSV에는 정확도, unknown, 목표 군집 도달률, 경로 길이·굴곡도, λ, 데이터 비율 등이 파일별로 저장되어 있다.

## 범위와 보존 상태

이 모음은 초기 연구 주제를 기준으로 묶은 현재 파일의 사본이며, 특정 과거 날짜의 Git 스냅샷은 아니다. 8월 이후 재실행·병합·수정된 결과와 경로 수정본도 포함한다. 옛 실행 당시 수치와 현재 수치가 같다고 보장하지 않는다.

루트와 notebooks의 7/16 final report는 서로 다른 파일이어서 둘 다 보존했다. 루트 버전은 02_Center_Loss/루트별도버전에 있다. 원본 경로와 SHA-256은 파일목록.csv에서 확인할 수 있다.

당시 실행 코드 일부는 현재 archive/2026FW/01_deprecated_radius에 보관되어 있다. 기존 해석이 반증되거나 다른 실험으로 대체된 이력이 있으므로 최신 결론으로 간주하지 않는다. 자세한 이력은 07_원본문서의 archive_2026FW/README.md에 있다.

## 실행 및 외부 의존 파일

읽기·검토용 자료 모음이며 이번 정리에서는 학습이나 평가를 실행하지 않았다. 노트북은 기존 프로젝트의 data/, saved_models/, eval_cache/ 등을 참조한다. 대용량 데이터·모델·캐시는 복사하지 않았으므로 이 폴더만으로 독립 재현할 수는 없다.

원래 프로젝트 루트: /home/ldh3122/SCLAB_2026FW

재실행 시 기존 경로 앵커 또는 EXPERIMENT_ROOT를 확인한다. 일부 옛 노트북은 작업 디렉터리에 의존하므로 프로젝트 루트를 기준으로 실행해야 한다. 학습 플래그가 켜진 스크립트도 있으므로 결과를 읽으려는 경우 먼저 저장된 출력과 CSV를 확인한다.
