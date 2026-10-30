# Single-cell data

목적: 유전자 발현 공간과 차원 축소 공간에서 생성 모델의 시간·품질을 비교하고, 같은 시간에 생성한 후보를 점수로 선택했을 때 실제 분포와 다양성이 함께 개선되는지 검증한다.

- [상세 실험 설계](실험설계.md)
- [논문 및 연구 배경](../Experience.md)

현재 상태: CITE 데이터 확보·분리·PCA 준비 완료. CPU 파일럿 완료 및 GPU 파일럿 대기 중이며 본실험 결과는 아직 없다.

일반 single-cell 기준 확장으로 [PBMC3k 실험](pbmc3k/README.md)을 추가했다. 이 실험은 시간 정보가 없는 표준 10x PBMC 자료에서 원공간·PCA90·생성 모델 비교와 공통 UMAP 시각화를 수행한다.

사용자가 제시한 그림과 정확히 대응하는 데이터는 [초파리 혈구 프로젝트 26 실험](drosophila_hemocytes/README.md)으로 별도 구성했다. 이 실험은 공식 PM/CC/LM 군집과 상처·기생벌 조건을 사용하므로, 현재 single-cell 확장의 주 실험으로 둔다.

[진행상황 및 실행 설정](진행상황.md)을 참고한다.

실행 순서는 데이터 확인 → 분리 및 전처리 → 복원 오차 확인 → 원공간/PCA 생성 파일럿 → 시간 예산 확정 → 5개 seed 비교다. 논문과 같은 중간 시점 복원은 별도의 후속 실험으로 구분한다.

- [AE·UMAP 비교 파일럿](results/nonlinear_pilot/결과요약.md)

- [PCA·AE 200/400차원 복원 결과](results/reconstruction_dimensions/결과요약.md)

- [UMAP 200/400차원 복원 결과 및 전체 비교](results/umap_reconstruction_dimensions/결과요약.md)
- [실제·PCA400·AE400 공통 UMAP 시각화](results/common_umap_visualization/결과요약.md)
