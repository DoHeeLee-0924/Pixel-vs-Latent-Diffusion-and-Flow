# Single-cell differentiation Experience

## 질문

초기 조혈 전구세포의 발현값을 조건으로 주었을 때, Diffusion과 Flow Matching이 무작위 noise에서 출발해 **같은 clone의 미래 분화세포 발현 분포**를 생성할 수 있는가? 또한 원 발현공간과 PCA 잠재공간 중 어느 공간이 분화 결과의 품질·다양성·시간 효율을 더 잘 보존하는가?

이는 이미지 실험의 `noise → 이미지`를 다음처럼 바꾼 조건부 생성 문제다.

```text
초기 전구세포 발현 + 미래 계열 라벨 + 무작위 noise → 미래 분화세포 발현
```

초기 세포는 noise가 아니라 **조건**이다. 같은 초기 상태도 여러 가능한 결과를 낼 수 있으므로, noise는 별도로 남긴다.

## 주 데이터: LARRY mouse hematopoiesis in vitro

Weinreb et al.의 LARRY 자료는 마우스 골수 조혈 전구세포를 barcode로 추적하며 day 2, 4, 6에 단일세포 RNA-seq를 측정했다. expression matrix, clone barcode, time point, 성숙 세포 유형 주석을 함께 제공하므로, 일반적인 t-SNE 근접 쌍 대신 **day 2와 day 6에 모두 관측된 같은 clone**으로 source–target 관계를 만든다.

- 공식 data README: <https://github.com/AllonKleinLab/paper-data/tree/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation>
- 원 논문: <https://pmc.ncbi.nlm.nih.gov/articles/PMC7608074/>
- 원자료: 정규화 UMI 행렬, gene names, clone matrix, metadata.

## 고정 설계

1. day 2 `Undifferentiated` 세포를 source, 같은 clone의 day 6 성숙 세포를 target으로 짝짓는다.
2. clone ID를 기준으로 train/validation/test를 분리한다. 따라서 test clone의 source·target은 학습에 섞이지 않는다.
3. target의 공식 성숙 세포 유형을 조건으로 준다. 이것은 “어느 분화 가지를 생성할 것인가”를 지정하는 입력이다.
4. `Flow`, `Diffusion`을 각각 원공간(HVG log-expression)과 train-only PCA90에서 학습한다.
5. test source와 계열 라벨에서 복수의 미래 세포를 생성해 실제 target과 비교한다.

## 지표

- target 발현 분포 W1 및 계열별 W1
- 실제 target 대비 feature spread: 생성 다양성
- train target centroid 기반 계열 일치: 보조 진단
- `generated − source` 변화량과 `target − source` 변화량의 거리: 분화 변화 재현
- 학습 step·생성 시간

생성물이 실제 세포로 분화했다는 뜻은 아니다. 생성된 결과는 발현 분포에 관한 가설이며, clone-disjoint test와 marker/계열 지표로 검증한다.

## 현재 파일럿 결과

LARRY 전체 자료에서 clone-disjoint source–target 쌍을 만들었다. 130,887개 세포·5,864개 clone 중 조건을 만족하는 6,241쌍을 사용했고, 680/146/146 clone을 학습/검증/시험으로 완전히 분리했다. 45초 학습 예산의 첫 시드 비교에서는 **PCA90 + Flow Matching**이 원 발현공간과 Diffusion보다 가장 낮은 실제 target 분포 거리와 가장 높은 계열 일치를 보였다.

자세한 수치와 해석은 [LARRY 결과 요약](larry/results/결과요약.md)에, 공통 UMAP 그림은 [여기](larry/results/conditional_generation_common_umap.png)에 있다. 기존 `single-cell data/drosophila_hemocytes`는 정적 세포 상태 분포 생성 파일럿으로 유지하며, 이 폴더가 분화 전이 Experience의 본 실험이다.
