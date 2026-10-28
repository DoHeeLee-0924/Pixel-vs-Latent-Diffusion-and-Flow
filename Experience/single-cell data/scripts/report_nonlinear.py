import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'results/nonlinear_pilot'
pca=json.loads((ROOT/'results/reconstruction_control/summary.json').read_text())['rows']
lines=['# AE·UMAP 및 PCA 비교 파일럿','', '같은 CITE 학습/검증 분리 및 유전자 1,000개를 사용했다. 500개 검증 참조는 PCA 실험과 동일하다. 최종 평가 데이터는 사용하지 않았다. 단일 seed의 CPU 탐색 실험이며 동일 총시간 비교나 최종 성능 결론이 아니다.','', '| 표현 | 복원 퍼짐 | 생성 퍼짐 | 복원 W1 ↓ | 생성 W1 ↓ | 표현 준비 초 |','|---|---:|---:|---:|---:|---:|']
for r in pca:
 lines.append(f"| PCA {r['dimension']} | {r['reconstruction_spread_ratio']:.1%} | {r['generated_spread_ratio']:.1%} | {r['paired_reconstruction_W1']:.2f} | {r['generated_W1_to_original']:.2f} | 별도 기록 |")
for method in ('ae','umap'):
 for d in (50,100):
  p=out/f'{method}{d}.json'
  if not p.exists():continue
  r=json.loads(p.read_text());lines.append(f"| {method.upper()} {d} | {r['reconstruction_spread_ratio']:.1%} | {r['generated_spread_ratio']:.1%} | {r['reconstruction_W1']:.2f} | {r['generated_W1']:.2f} | {r['representation_seconds']:.1f} |")
lines+=['','## 설정과 해석 범위','','- AE: 1000→512→latent→512→1000, SiLU, 표준화 공간 MSE, AdamW lr 0.001, 30 epochs.','- UMAP: n_neighbors=15, min_dist=0.1, n_epochs=100, 학습 데이터 전체에서 fit. 학습 쌍으로 latent→512→1000 MLP decoder 30 epochs. 검증 데이터는 transform만 수행.','- 검증 MSE가 가장 낮은 epoch를 선택한다. 이는 탐색용 checkpoint 선택이며 별도의 최종 평가가 필요하다.','- Flow: 클래스 조건부 모델, 30초 CPU 학습, Euler 100 NFE, 500개 생성. 표현 준비 비용을 따로 기록하며 동일 총시간 예산 결과로 해석하지 않는다.','- PCA·AE·UMAP 모두 clipping 없이 같은 발현 공간에서 평가. 음수 출력 비율은 각 JSON에 기록.','- 전체 퍼짐은 평균 쌍별 거리로 계산하며 생물학적 다양성 전체를 뜻하지 않는다. 세포 종류별 복원 퍼짐도 JSON에 기록한다.','- UMAP은 위치/이웃 관계를 학습하므로 원공간 복원 보존을 자동 보장하지 않는다. 본 결과는 UMAP과 학습 디코더의 결합 성능이다.','- 고차원 소표본 W1은 좁은 분포에 더 작은 점수를 줄 수 있으므로 거리만으로 순위를 정하지 않는다.','- CPU 사용 환경과 표현 준비 비용이 달라 GPU 본실험의 속도 우열을 주장하지 않는다.','']
lines += ['## 관찰 결과', '', '현재 설정의 AE50/100 복원 퍼짐은 PCA와 비슷하다. UMAP+decoder는 복원 퍼짐이 더 작아, 표현 방법을 바꾸는 것만으로 원공간 퍼짐 보존이 개선되지 않았다. 이는 선택한 구조와 학습 설정의 결과이며 AE/UMAP 전체에 대한 결론이 아니다.', '', 'AE의 검증 MSE는 초반에 가장 낮고 이후 증가했다. 단순히 더 오래 학습하기보다 표현 차원을 늘리는 대조군, 모델 용량 및 생물학적 구조 보존 지표를 함께 확인할 필요가 있다. UMAP은 학습 디코더의 한계도 포함되므로 embedding과 decoder 영향을 분리할 여지가 있다.', '', '퍼짐을 인위적으로 키우는 후처리는 적용하지 않았다. 노이즈를 더해 수치만 맞추는 대신 세포 종류 내부 변동과 종류 사이 구조, 발현 패턴의 보존으로 개선을 판단해야 한다.', '']
lines += ['## 참고', '', '- 기존 이미지 구현: Generate_Model/gm/umap_space.py (UMAP + 실제 학습 쌍 기반 근사 디코더).', '- UMAP 공식 역변환 설명: https://umap-learn.readthedocs.io/en/latest/inverse_transform.html', '']
(out/'결과요약.md').write_text('\n'.join(lines))
print('\n'.join(lines[:15]))
