# MNIST UMAP 초기 실험 상세 보고서

먼저 `MNIST_UMAP_상세보고서.pdf`를 읽으세요. 같은 내용의 Markdown 및 HTML도 포함되어 있습니다.

- figures/: 원본 노트북 추출 이미지와 원자료로 새로 그린 비교 그래프
- tables/: 본문 표 CSV 및 초기 노트북 저장 출력 발췌
- audit.json: 원자료 해시와 수치 검증 결과
- build_report.py: 자료 검증·표·그림·보고서 생성 코드

보고서를 다시 생성하려면 이 폴더와 기존 `MNIST_UMAP_초기실험_모음` 폴더가 같은 상위 폴더에 있어야 합니다. Python 패키지는 pandas, numpy, scipy, matplotlib, weasyprint와 한글 Noto 글꼴이 필요합니다. 이 스크립트는 모델 학습을 실행하지 않습니다.

보고서는 기존 기록의 재분석입니다. 생성모델 재학습·재평가 없이 원본 CSV와 저장된 출력으로 작성했습니다.
