from pathlib import Path
import csv,json,statistics as st,zipfile
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mistune
from weasyprint import HTML,CSS
from pypdf import PdfReader
B=Path(__file__).resolve().parents[1];R=B/'results/interior_diversity_20261027';O=B/'reports/20261027_interior_diversity';A=O/'assets';A.mkdir(exist_ok=True)
rs=[json.loads(p.read_text()) for p in R.glob('*_rep*.json')];assert len(rs)==294 and (R/'COMPLETE.json').exists();lookup={(r['run'],r['repeat']):r for r in rs};latent=[r for r in rs if r['group']!='pixel'];assert len(latent)==204
keys=['accuracy_pct','pair_distance_ratio','near_duplicate_pct','real_feature_coverage_pct','exact_duplicate_pct','correct_pair_distance_ratio']
raw=[];classes=[]
for r in latent:
 pixel=lookup[(f"{r['dataset']}_{r['method']}_seed{r['training_seed']}_online",r['repeat'])]['metrics']['pixel']
 for strategy,m in {**r['metrics'],'pixel':pixel}.items():
  row=dict(condition=r['run'].split('_seed')[0],group=r['group'],seed=r['training_seed'],repeat=r['repeat'],strategy=strategy,**{k:m[k] for k in keys},prediction_mismatch_count=m['prediction_mismatch_count']);raw.append(row)
  for cl in m['class_metrics']:classes.append(dict(condition=row['condition'],group=r['group'],seed=r['training_seed'],repeat=r['repeat'],strategy=strategy,**cl))
def save(name,rows):
 with (O/name).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
save('repeat_metrics.csv',raw);save('class_metrics.csv',classes)
g=defaultdict(list)
for r in raw:g[(r['condition'],r['group'],r['seed'],r['strategy'])].append(r)
seedrows=[]
for (c,group,seed,strategy),v in sorted(g.items()):
 assert len(v)==3;seedrows.append(dict(condition=c,group=group,seed=seed,strategy=strategy,**{k:st.mean(r[k] for r in v) for k in keys}))
save('seed_metrics.csv',seedrows);g=defaultdict(list)
for r in seedrows:g[(r['condition'],r['group'],r['strategy'])].append(r)
summary=[]
for (c,group,strategy),v in sorted(g.items()):
 row=dict(condition=c,group=group,strategy=strategy,n_seeds=len(v))
 for k in keys:row[k]=st.mean(r[k] for r in v);row[k+'_sd']=st.stdev(r[k] for r in v)
 summary.append(row)
save('condition_metrics.csv',summary);by={(r['condition'],r['strategy']):r for r in summary};conds=sorted(set(r['condition'] for r in summary));paired=[]
for c in conds:
 vv=[r for r in seedrows if r['condition']==c and r['strategy']=='boundary']
 for baseline in ['pixel','random','density']:
  row=dict(condition=c,baseline=baseline,n_seeds=len(vv))
  for k in keys:
   ds=[r[k]-next(s[k] for s in seedrows if s['condition']==c and s['seed']==r['seed'] and s['strategy']==baseline) for r in vv]
   row[k+'_delta']=st.mean(ds);row[k+'_delta_sd']=st.stdev(ds);row[k+'_positive_seeds']=sum(v>0 for v in ds)
  paired.append(row)
save('paired_differences.csv',paired)
name=lambda c:c.replace('mnist','MNIST').replace('fashion','Fashion').replace('cifar','CIFAR').replace('diffusion','확산').replace('flow','흐름').replace('lat4x16kl','AE4×16²').replace('lat1x16kl','AE1×16²').replace('umap32','UMAP32').replace('lat2x8kl','AE2×8² KL').replace('lat4x8kl','AE4×8² KL').replace('lat2x8','AE2×8²')
def table(h,rows):return '| '+' | '.join(h)+' |\n|'+'|'.join(['---']*len(h))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def f(c,strategy,k,d=2):return f"{by[(c,strategy)][k]:.{d}f}"
selected=['mnist_diffusion-umap32','mnist_flow-umap32','fashion_diffusion-lat1x16kl','fashion_flow-lat1x16kl','cifar_diffusion-lat4x16kl','cifar_flow-lat4x16kl']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,3,figsize=(12,4));x=np.arange(6);width=.19
for ax,k,title in zip(axs,['pair_distance_ratio','near_duplicate_pct','real_feature_coverage_pct'],['Within-class feature spread / real','Near-neighbor flag (%)','Real-feature reference coverage (%)']):
 for j,strategy in enumerate(['pixel','random','density','boundary']):ax.bar(x+(j-1.5)*width,[by[(c,strategy)][k] for c in selected],width,label=strategy)
 ax.set_title(title,fontsize=9);ax.set_xticks(x,['M D','M F','F D','F F','C D','C F']);ax.grid(axis='y',alpha=.15)
axs[0].legend(fontsize=7);fig.tight_layout();fig.savefig(A/'diversity_comparison.png',dpi=180);plt.close(fig)
mismatches=sum(r['metrics'][k]['prediction_mismatch_count'] for r in rs for k in r['metrics'])
page=[]
page.append(('클래스 내부 선택 — 정확도와 다양성 재측정','''**2026-10-27 | 동일 저장 후보·선택 이미지 재평가**

이번에는 ‘목표 클래스에 가깝고 다른 클래스와 상대적으로 잘 분리된 표본’ 기준을 중심으로 검산했다. 각 클래스의 d_same/(d_same+d_other)가 작은 50장씩, 총 500장을 사용한다. 고밀도·무작위·픽셀도 각각 같은 클래스 수와 이미지 수로 비교했다.

새로 학습하거나 후보를 다시 샘플링한 실험이 아니다. 기존 204회 latent 실행의 세 선택 집합과 픽셀 90회, 총 702개 500장 집합을 다시 평가했다. 전체 후보의 경계 점수 순위와 저장 선택 인덱스 일치를 확인했다.

**측정 결과:** 14개 조건 모두(주 분석 12개, Fashion 보조 2개)에서 내부 선택의 정확도가 각 유효 학습 seed에서 무작위·픽셀보다 높았다. 동시에 14개 조건의 평균 특징 퍼짐은 줄고, 매우 가까운 이웃 비율은 늘었다. 정확도와 다양성의 교환관계가 확인됐다.

MNIST UMAP 확산은 무작위 대비 특징 퍼짐이 1.335→0.539로 줄었고, 매우 가까운 이웃 비율이 28.68%→92.93%로 증가했다. CIFAR 확산은 1.059→0.895, 5.37%→23.73%였다. 완전 중복이 없어도 특징 분포가 좁아질 수 있다. 이 이웃 비율을 실제 복제 이미지 비율로 해석하지 않는다.

## 정확도 재확인
'''+table(['조건','seed','픽셀 %','무작위 %','고밀도 %','클래스 내부 %'],[[name(c),str(by[(c,'boundary')]['n_seeds'])+'/5']+[f(c,k,'accuracy_pct') for k in ['pixel','random','density','boundary']] for c in conds])+f'''
기존 저장 예측과 이번 재계산 예측이 다른 표본: **{mismatches}개**. 모든 평균은 생성 반복 3회를 각 학습 seed에서 먼저 평균한 후 계산했다. Fashion은 성공한 4개 seed의 보조 분석이며 픽셀도 동일 성공 seed에 맞췄다.

다양성 평가는 사후 평가 비용이다. 기존 시간 예산에는 이 추가 측정 시간을 넣지 않았으며, 후보 생성·선택 시간과 선택 집합은 바꾸지 않았다.
'''))
page.append(('1. 다양성 지표의 의미','''이미지를 고정 평가 분류기의 마지막 분류층 직전 512차원 특징으로 바꾸고, 이미지마다 L2 정규화했다. 같은 클래스 내에서만 거리를 계산해 클래스 간 차이가 다양성을 부풀리지 않도록 했다.

| 지표 | 측정 방법 | 해석 |
|---|---|---|
| 특징 퍼짐 비율 | 클래스별 50장의 모든 1,225쌍 특징 거리 평균 / 실제 이미지 기준 평균 | 1은 실제 기준 수준. 작으면 같은 클래스의 특징들이 더 좁게 모임 |
| 매우 가까운 이웃 비율 | 같은 클래스 최근접 거리 < 실제 50장 집합 최근접 거리의 하위 5% 임계 | 클수록 실제 기준보다 서로 매우 유사한 특징의 표본이 많음 |
| 실제 특징 참조 커버리지 | 같은 클래스 실제 참조 100개 중 생성 50장의 최근접 참조로 사용된 고유 비율 | 같은 수의 생성 표본에서 높을수록 더 여러 참조를 덮음 |
| 완전 중복률 | 클래스별 uint8 이미지가 바이트 단위로 동일한 비율 | 0이어도 시각적으로 유사한 이미지가 많을 수 있음 |
| 정답 표본 특징 퍼짐 | 분류기 정답 표본만의 쌍 거리 / 같은 실제 기준 | 오분류가 특징 퍼짐을 부풀리는지 확인하는 보조 지표 |

실제 기준은 클래스별 테스트 이미지 100개 참조와, 겹치지 않는 50장 집합 3개로 고정했다(난수 2026102701). 참조·임계는 선택에 사용하지 않고 사후 평가에만 사용했다. 원본 실제 이미지 인덱스는 calibration JSON에 남겼다.

**주의:** ‘매우 가까운 이웃’은 임계 기반 진단이지 사람이 판단한 복제 이미지 비율이 아니다. 특징 공간에 따라 결과가 달라질 수 있다. 정답 표본 지표는 조건별 유효 장수가 다르며 최근접 지표를 정답 표본에 재적용하지 않았다.

정확도가 높은 모델은 전형적인 정답 특징에 모일 수 있고, 오분류·잡음이 많으면 퍼짐이 커질 수도 있다. 따라서 퍼짐이 클수록 무조건 좋거나 작을수록 실패라고 판단하지 않는다. 이 지표는 정확도와 함께 봐야 한다.

**평가의 한계:** 정확도와 동일한 분류기의 특징을 사용했다. 독립적인 시각적 품질·의미 다양성 검증이나 LPIPS/FID 측정은 아니다. 기존 latent 참조 커버리지와 이번 이미지 특징 참조 커버리지는 공간과 참조가 다르므로 수치를 직접 비교하면 안 된다.
'''))
page.append(('2. 특징 퍼짐과 비슷한 표본의 비율','![다양성 비교](assets/diversity_comparison.png)\n\nM=MNIST UMAP, F=Fashion AE1×16², C=CIFAR AE4×16². D=확산, F=흐름. 모든 비교군은 클래스당 50장이다.\n\n'+table(['조건','퍼짐: 무작위→내부','매우 가까운 이웃 %: 무작위→내부','참조 커버리지 %: 무작위→내부'],[[name(c)]+[f(c,'random',k,3 if k=='pair_distance_ratio' else 1)+' → '+f(c,'boundary',k,3 if k=='pair_distance_ratio' else 1) for k in ['pair_distance_ratio','near_duplicate_pct','real_feature_coverage_pct']] for c in conds])+ '\n조건별·학습 seed별 표본 SD와 paired 차이는 CSV에 제공했다. 실제 참조 커버리지는 클래스별 50개 생성물이 100개 참조를 찾으므로 이론적 상한이 50%다.\n'))
page.append(('3. 정답 표본과 완전 중복 점검',table(['조건','완전 중복 %: 무작위 / 내부','정답만 퍼짐: 무작위','정답만 퍼짐: 내부','전체 퍼짐: 픽셀','전체 퍼짐: 내부'],[[name(c),f(c,'random','exact_duplicate_pct')+' / '+f(c,'boundary','exact_duplicate_pct'),f(c,'random','correct_pair_distance_ratio',3),f(c,'boundary','correct_pair_distance_ratio',3),f(c,'pixel','pair_distance_ratio',3),f(c,'boundary','pair_distance_ratio',3)] for c in conds])+'''
정답 표본만의 퍼짐도 함께 작아지면, 오분류 제거만으로 전체 퍼짐 감소를 설명하기 어렵고 정답 집합 자체가 더 좁은 특징 범위에 집중됐을 가능성을 시사한다. 하지만 원인에 대한 확증은 아니며 고정 분류기 특징의 한계가 남는다.

## 재현 자료

- `repeat_metrics.csv`: 실행·선택법별 정확도 및 다양성.
- `seed_metrics.csv`, `condition_metrics.csv`: 생성 반복을 먼저 평균한 학습 seed·조건 집계.
- `paired_differences.csv`: 내부 선택 − 픽셀/무작위/고밀도 차이 및 seed별 방향.
- `class_metrics.csv`: 클래스별 수치와 정답 표본 수.
- calibration JSON: 고정 실제 참조·실제 50장 기준 집합·임계.

원래 500장 선택을 다양성으로 재정렬하지 않았다. 이번 지표를 이용해 새 선택 정책을 만들 경우 별도의 검증이 필요하다.
'''))
md='\n\n---\n\n'.join('# '+t+'\n\n'+s for t,s in page);(O/'클래스내부선택_정확도_다양성.md').write_text(md)
convert=mistune.create_markdown(plugins=['table']);doc='<meta charset="utf-8">'+''.join('<section>'+convert('# '+t+'\n\n'+s)+'</section>' for t,s in page)
css='''@page{size:A4;margin:14mm 12mm;@bottom-right{content:counter(page);font-size:8pt}}body{font-family:"Noto Sans CJK KR";font-size:9pt;line-height:1.5;color:#243746}section{break-before:page}section:first-child{break-before:auto}h1{font-size:18pt;color:#12627a;margin:0 0 12pt}h2{font-size:12pt;color:#12627a}table{width:100%;border-collapse:collapse;font-size:7pt;line-height:1.3}td,th{padding:4pt 2pt;border-bottom:.4pt solid #d5e1e7}th{background:#e7f0f3}tr{break-inside:avoid}img{max-width:100%;display:block;margin:auto}'''
HTML(string=doc,base_url=str(O)).write_pdf(O/'클래스내부선택_정확도_다양성.pdf',stylesheets=[CSS(string=css)])
import shutil
for p in [R/'protocol.json',*R.glob('*_calibration.json'),B/'scripts/interior_diversity.py',Path(__file__)]:shutil.copy2(p,O/p.name)
with zipfile.ZipFile(O/'클래스내부선택_다양성_전체.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in O.rglob('*'):
  if p.suffix in ['.md','.pdf','.csv','.png','.json','.py']:z.write(p,p.relative_to(O))
print('PDF pages',len(PdfReader(O/'클래스내부선택_정확도_다양성.pdf').pages),'mismatches',mismatches)
for c in selected:
 for strategy in ['pixel','random','density','boundary']:print(c,strategy,{k:round(by[(c,strategy)][k],4) for k in keys})
print('COMPLETE')
