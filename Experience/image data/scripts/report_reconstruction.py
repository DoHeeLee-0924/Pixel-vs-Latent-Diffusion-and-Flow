import json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'Experience/image data/results/reconstruction'
rows=[]
for p in OUT.glob('*.json'):
 r=json.loads(p.read_text())
 if 'summary' in r:rows.append(r)
rows.sort(key=lambda r:(r['dataset'],r['tag']))
def title(r):
 s=r['space_cfg'];kind=s['space']
 if kind=='latent':return f"AE {s['z_ch']}×{s['z_hw']}²"+(' KL' if r['kl'] else '')
 if kind=='pca':return f"패치 PCA {s['z_ch']}×{s['z_hw']}²"
 return ('전역 PCA ' if kind=='gpca' else 'UMAP ')+str(s['k'])
lines=['# 이미지 압축·복원: MNIST / Fashion-MNIST / CIFAR-10','', '2026-10-29. 기존 생성 연구의 저장된 표현 모델을 재사용한 진단 실험이다. 실제 테스트 이미지를 encode→decode했으며 새 생성 또는 학습은 수행하지 않았다.','', '데이터셋마다 클래스별 50장×10종류×3묶음 = 1,500장. 모든 표현은 동일한 원본을 사용한다. Diffusion/Flow의 표현 설정이 일치하는 것을 확인해 같은 압축 모델은 한 번만 평가했다.','', '퍼짐 = 기존 고정 평가 분류기 ResNet9의 512차원 특징을 이미지별 L2 정규화한 뒤 클래스 내부 평균 쌍별 거리. 복원/동일 원본 비율을 클래스별 계산한 후 평균한다. 기존 선택/무작위 비율이나 single-cell 발현 벡터 거리와 다른 분모·공간임을 주의한다.','']
flat=[]
for ds in ('mnist','fashion','cifar'):
 refpath=OUT/f'{ds}_reference.json'
 if not refpath.exists():continue
 ref=json.loads(refpath.read_text());lines += [f'## {ds}', '',f"원본 1,500장 분류 정확도: **{100*ref['original_accuracy']:.2f}%**. 퍼짐 100%를 기준으로 비교한다.",'','| 공간 | 복원 퍼짐 % ± 표본묶음 SD | 복원 정확도 % | 픽셀 MSE ↓ | PSNR dB ↑ | 특징 W1 ↓ |','|---|---:|---:|---:|---:|---:|']
 for r in [r for r in rows if r['dataset']==ds]:
  s=r['summary'];m=lambda k:s[k]['mean']
  lines.append(f"| {title(r)} | {100*m('spread_ratio'):.1f} ± {100*s['spread_ratio']['sd_across_subsets']:.1f} | {100*m('reconstruction_accuracy'):.2f} | {m('pixel_mse'):.5f} | {m('psnr_db'):.2f} | {m('feature_W1'):.4f} |")
  flat.append({'dataset':ds,'space':title(r),'tag':r['tag'],**{k:v['mean'] for k,v in s.items()}})
 lines+=['']
lines+=['## 해석과 한계','','- 퍼짐이 100%보다 크다고 더 좋다는 뜻은 아니다. 복원 왜곡 때문에 특징 거리가 커질 수도 있으므로 원본·복원 정확도와 픽셀 오차를 함께 본다.','- 현재 수치는 압축·복원 단계만의 변화다. 기존 이미지 선택 후 퍼짐 감소를 이 수치로 대체하거나 직접 빼서 원인을 분해하지 않는다.','- 같은 분류기의 특징과 정확도이므로 독립 평가가 아니다. 원본/복원 이미지도 함께 확인한다.','- 실제 테스트 데이터의 사후 분석이며 이 결과로 모델을 선택하면 별도 독립 최종 평가가 필요하다.','- 표본묶음 SD는 학습 seed 간 SD가 아니다. 3개의 서로 겹치지 않는 클래스별 50장 묶음 변동이다.','- 픽셀 MSE는 [0,1] 범위이며 MNIST/Fashion은 패딩을 제외한 28×28, CIFAR는32×32. PSNR은 각 클래스의 MSE로 계산한 뒤 평균했다.','- UMAP은 저장된 reducer와 기존 학습 디코더를 함께 평가했다. transform은 테스트 원본만 입력하며 재학습하지 않는다.','- 같은 세포/이미지 복원에서 구한 특징 W1을 새로운 생성 분포 평가와 동일한 난도의 과제로 비교하지 않는다.','', '## 원본·복원 예시', '', '각 그림은 클래스 0–9 열, 원본 행과 복원 행이 번갈아 배치된 3쌍이다.']
lines += ['', '### 주요 관찰', '', '- AE는 MNIST 특징 퍼짐을 거의 그대로 유지했고 Fashion/CIFAR에서도 약 103–108%였다. 현재 지표에서는 single-cell처럼 압축·복원 단계에서 큰 퍼짐 감소가 관찰되지 않았다.', '- UMAP32는 세 데이터셋 모두 특징 퍼짐이 100%를 넘지만 복원 정확도는 낮아졌다. 특히 CIFAR 원본 94.20%에서 복원 15.60%로 하락했으며 예시에서도 심한 흐림을 확인했다. 큰 퍼짐을 다양성 개선으로 해석하지 않는다.', '- CIFAR 전역 PCA1024와 패치 PCA4×8²는 다른 표현이다. 전역 PCA는 정확도93.20%를 유지했지만 패치 PCA는35.53%였다. PCA라는 이름만으로 결과를 묶지 않는다.', '- 기존 선택 후 유지율(예: MNIST UMAP 약40%)은 내부선택/무작위생성 비교다. 본 결과인 복원/원본 비율과 혼동하지 않는다.', '- single-cell은 발현 공간의 전체 쌍별 거리, 이미지는 CNN 특징 공간의 같은 클래스 거리이므로 두 수치의 직접적인 우열 비교는 하지 않는다.', '']
for r in rows:lines+=['',f"### {r['dataset']} — {title(r)}",'',f"![원본과 복원]({r['tag']}.png)"]
(OUT/'결과요약.md').write_text('\n'.join(lines))
if flat:
 with (OUT/'summary.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=flat[0]);w.writeheader();w.writerows(flat)
print('Reported',len(rows),'conditions')
