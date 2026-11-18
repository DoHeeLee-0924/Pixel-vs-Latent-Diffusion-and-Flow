from pathlib import Path
import csv,json,statistics as st
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mistune
from weasyprint import HTML,CSS
from pypdf import PdfReader
B=Path('/home/ldh3122/SCLAB_2026FW/Latent_Generalization');O=Path(__file__).parent;A=O/'assets';A.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
def csvread(p):return list(csv.DictReader(p.open()))
def save(name,rows):
 with (O/name).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def table(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def label(c):return c.replace('diffusion','확산').replace('flow','흐름').replace('mnist','MNIST').replace('fashion','Fashion').replace('cifar','CIFAR').replace('lat4x16kl','AE4×16²').replace('lat1x16kl','AE1×16²').replace('umap32','UMAP32')
# Per-class real train LOO vs held-out real test: same fixed reference as prior experiments.
refs={};refrows=[];oldrows=[];real_geometry=[]
for p in sorted((B/'results/latent_distribution').glob('*_seed0_online.npz')):
 c=p.stem.split('_seed')[0]
 with np.load(p) as a:
  real=a['real'];test=a['test'];yr=a['real_labels'];yt=a['test_labels']
  info={}
  for cl in range(10):
   rr=real[yr==cl];tt=test[yt==cl];dr=cdist(rr,rr);np.fill_diagonal(dr,np.inf);dr=np.partition(dr,4,axis=1)[:,:5].mean(1);dt=cdist(tt,rr);dt=np.partition(dt,4,axis=1)[:,:5].mean(1)
   info[cl]=dict(train=dr,test=dt,median=float(np.median(dt)),p5=float(np.quantile(dt,.05)))
   for population,x in [('real_train_loo',dr),('real_test',dt)]:
    refrows.append(dict(condition=c,cls=cl,population=population,n=len(x),q01=np.quantile(x,.01),q05=np.quantile(x,.05),q25=np.quantile(x,.25),median=np.median(x),q75=np.quantile(x,.75),q95=np.quantile(x,.95),q99=np.quantile(x,.99)))
 refs[c]=info
 dist=cdist(test,real);knn=np.column_stack([np.partition(dist[:,yr==cl],4,axis=1)[:,:5].mean(1) for cl in range(10)])
 own=knn[np.arange(len(yt)),yt].copy();knn[np.arange(len(yt)),yt]=np.inf;rb=own/(own+knn.min(1))
 real_geometry.append(dict(condition=c,real_test_other_class_closer_pct=100*np.mean(rb>.5),real_test_boundary_median=np.median(rb)))
 for seed in range(5):
  rows=csvread(B/'results/latent_boundary_5seed'/f'{c}_seed{seed}_online_points.csv')
  for cl in range(10):
   rr=[r for r in rows if int(r['target_class'])==cl];x=np.array([float(r['same_class_knn5']) for r in rr]);correct=np.array([r['target_class']==r['predicted_class'] for r in rr])
   oldrows.append(dict(condition=c,seed=seed,cls=cl,generated_median=np.median(x),median_ratio_to_real_test=np.median(x)/info[cl]['median'],below_real_test_p5_pct=100*np.mean(x<info[cl]['p5']),accuracy_pct=100*correct.mean()))
assert len(refs)==40 and len(oldrows)==2000
save('real_test_class_geometry.csv',real_geometry);save('real_density_quantiles.csv',refrows);save('original_generated_density_by_seed_class.csv',oldrows)
print('REAL/ORIGINAL audit complete: 40 conditions, 200 model distributions',flush=True)
R=B/'results/equal_budget_20261022';runs=[json.loads(p.read_text()) for p in R.glob('*_rep*.json')];runs=[r for r in runs if r['status']=='complete' and r['group']!='pixel'];assert len(runs)==204
sel=['mnist_diffusion-umap32','mnist_flow-umap32','fashion_diffusion-lat1x16kl','fashion_flow-lat1x16kl','cifar_diffusion-lat4x16kl','cifar_flow-lat4x16kl'];fractions=[.001,.005,.01,.02,.05,.1,.2,.4,.6,.8,1.]
curves=[];distrows=[];classrows=[];hist=defaultdict(list);edges=np.linspace(0,2.5,101);cifar_examples={}
for r in runs:
 c=r['run'].split('_seed')[0];seed=r['training_seed'];rep=r['repeat'];p=R/f"{r['run']}_rep{rep}.npz";info=refs[c]
 with np.load(p) as a:
  x=a['density'];y=a['labels'];b=a['boundary'];pred=a['pred'];conf=a['confidence'];correct=pred==y
  meta=json.loads((B/'results/latent_boundary_5seed'/(r['run']+'.json')).read_text());thr=meta['threshold'];unknown=conf<thr;wrong=(pred!=y)&~unknown
  ratio=x/np.array([info[k]['median'] for k in y]);p5=np.array([info[k]['p5'] for k in y]);classids=[np.flatnonzero(y==cl) for cl in range(10)];orders=[ix[np.lexsort((ix,x[ix]))] for ix in classids]
  groups={'all':np.arange(len(y)),'random':a['selected_random'],'density':a['selected_density'],'boundary':a['selected_boundary']}
  for key,ids in groups.items():
   item=dict(condition=c,seed=seed,repeat=rep,population=key,n=len(ids),accuracy_pct=100*correct[ids].mean(),normal_pct=100*np.mean(correct[ids]&~unknown[ids]),unknown_pct=100*unknown[ids].mean(),wrong_pct=100*wrong[ids].mean(),median_normalized_distance=np.median(ratio[ids]),below_real_test_p5_pct=100*np.mean(x[ids]<p5[ids]),other_class_closer_pct=100*np.mean(b[ids]>.5),median_boundary_score=np.median(b[ids]))
   distrows.append(item)
   if c in sel:
    counts,_=np.histogram(ratio[ids],bins=edges);hist[(c,key)].append(counts/len(ids))
   for cl in range(10):
    ix=ids[y[ids]==cl];classrows.append(dict(condition=c,seed=seed,repeat=rep,cls=cl,population=key,n=len(ix),native_median=np.median(x[ix]),median_ratio=np.median(ratio[ix]),accuracy_pct=100*correct[ix].mean(),other_class_closer_pct=100*np.mean(b[ix]>.5)))
  for fraction in fractions:
   ids=np.concatenate([order[:max(1,int(np.floor(len(order)*fraction)))] for order in orders])
   curves.append(dict(condition=c,seed=seed,repeat=rep,selected_fraction=fraction,n=len(ids),accuracy_pct=100*correct[ids].mean(),unknown_pct=100*unknown[ids].mean(),wrong_pct=100*wrong[ids].mean(),other_class_closer_pct=100*np.mean(b[ids]>.5)))
  if c.startswith('cifar') and seed==0 and rep==0:
   cifar_examples[c]=dict(x=x.copy(),y=y.copy(),density=groups['density'].copy(),boundary=groups['boundary'].copy(),correct=correct.copy())
print('BUDGET audit complete: 204 trials, density tails and selection curves',flush=True)
save('budget_density_repeat_distributions.csv',distrows);save('budget_density_class_distributions.csv',classrows);save('density_selection_fraction_curves.csv',curves)
# Each group has exactly 3 repeats per valid training seed; aggregate equal weights.
agg=[]
for c in sorted(refs):
 for key in ['all','random','density','boundary']:
  rr=[r for r in distrows if r['condition']==c and r['population']==key]
  if not rr:continue
  out=dict(condition=c,population=key,n_seeds=len(set(r['seed'] for r in rr)))
  for k in ['accuracy_pct','unknown_pct','wrong_pct','median_normalized_distance','below_real_test_p5_pct','other_class_closer_pct','median_boundary_score']:
   vals=[st.mean(r[k] for r in rr if r['seed']==seed) for seed in sorted(set(r['seed'] for r in rr))];out[k]=st.mean(vals);out[k+'_sd']=st.stdev(vals)
  agg.append(out)
save('density_distribution_summary.csv',agg)
fig,axs=plt.subplots(3,2,figsize=(11,10),sharex=True);centers=(edges[1:]+edges[:-1])/2
for ax,c in zip(axs.flat,sel):
 for key,color in [('all','#777777'),('density','#dc762c'),('boundary','#2579ae')]:ax.plot(centers,np.mean(hist[(c,key)],axis=0),label=key,color=color)
 for key,style in [('test','--'),('train',':')]:
  v=np.concatenate([refs[c][cl][key]/refs[c][cl]['median'] for cl in range(10)]);counts,_=np.histogram(v,bins=edges);ax.plot(centers,counts/len(v),style,label='real '+key,color='black',alpha=.7)
 ax.set_title(c.replace('diffusion','D').replace('flow','F'));ax.set_ylabel('Fraction per bin');ax.set_xlim(0,2.5)
for ax in axs[-1]:ax.set_xlabel('5-NN distance / same-class real-test median (lower = denser)')
axs[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(A/'density_distributions.png',dpi=170);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,4),sharey=False)
for ax,ds in zip(axs,['mnist','fashion','cifar']):
 for c in [c for c in sel if c.startswith(ds)]:
  means=[];sds=[]
  for f in fractions:
   rr=[r for r in curves if r['condition']==c and r['selected_fraction']==f];values=[st.mean(r['accuracy_pct'] for r in rr if r['seed']==s) for s in sorted(set(r['seed'] for r in rr))];means.append(st.mean(values));sds.append(st.stdev(values))
  ax.plot(np.array(fractions)*100,means,'o-',label='Diffusion' if 'diffusion' in c else 'Flow');ax.fill_between(np.array(fractions)*100,np.array(means)-sds,np.array(means)+sds,alpha=.15)
 ax.set_xscale('log');ax.set_title(ds);ax.set_xlabel('Densest retained fraction (%)');ax.set_ylabel('Classifier accuracy (%)');ax.legend(fontsize=8);ax.grid(alpha=.15)
fig.tight_layout();fig.savefig(A/'selection_fraction_accuracy.png',dpi=180);plt.close(fig)
for c,v in cifar_examples.items():
 fig,axs=plt.subplots(2,5,figsize=(13,5.5))
 for cl,ax in enumerate(axs.flat):
  groups={'real test':refs[c][cl]['test'],'all':v['x'][v['y']==cl],'dense':v['x'][v['density'][v['y'][v['density']]==cl]],'interior':v['x'][v['boundary'][v['y'][v['boundary']]==cl]]}
  lo=min(x.min() for x in groups.values());hi=max(np.quantile(x,.995) for x in groups.values());bins=np.linspace(lo,hi,30)
  for key,x in groups.items():ax.hist(x,bins=bins,weights=np.ones(len(x))/len(x),histtype='step',label=key,lw=1.3)
  ax.set_title('Class '+str(cl));ax.set_xlabel('Native 5-NN distance')
 axs[0,0].legend(fontsize=7);fig.suptitle(c+' | training seed 0 / repeat 0',fontsize=11);fig.tight_layout();fig.savefig(A/(c+'_classes.png'),dpi=170);plt.close(fig)
# Full original-space overview: median per-class normalized distances, not raw distance across spaces.
oldsummary=[]
for c in sorted(refs):
 rr=[r for r in oldrows if r['condition']==c];vals=[st.mean(r['median_ratio_to_real_test'] for r in rr if r['seed']==s) for s in range(5)];tails=[st.mean(r['below_real_test_p5_pct'] for r in rr if r['seed']==s) for s in range(5)]
 oldsummary.append(dict(condition=c,median_ratio_mean=st.mean(vals),median_ratio_sd=st.stdev(vals),below_real_test_p5_pct=st.mean(tails)))
save('original_density_summary_40conditions.csv',oldsummary)
page=[]
page.append(('밀도 분포 점검 — 핵심 결과','''**MNIST·Fashion과 CIFAR는 고밀도 꼬리에서 서로 다른 경향을 보였다.**

- **MNIST UMAP:** 밀도가 높은 작은 부분만 선택해도 정답률이 유지되거나 높아졌다. 확산의 고밀도 상위 1% 정확도는 약 99.98%, 전체는 94.81%였다.
- **Fashion AE 1×16²:** 성공한 4개 seed의 보조 분석에서 고밀도 선택이 전체보다 높았다. 극소 비율은 클래스별 표본 수가 매우 적으므로 변동성을 함께 봐야 한다.
- **CIFAR AE 4×16²:** 고밀도 상위 20%에서는 전체보다 조금 좋아졌지만, 상위 1%·0.1%처럼 밀집한 끝부분만 남기면 두 방법 모두 정확도가 떨어졌다. 이전 Q1(20%) 분석과 이번 수백~수천 배 후보에서 50장만 선택한 결과가 달라질 수 있음을 보여준다.

## CIFAR 선택 비율별 정확도

| 남기는 고밀도 비율 | 확산 | 흐름 |
|---|---:|---:|
| 100% (전체) | 89.36% | 89.30% |
| 상위 20% | 90.33% | 90.21% |
| 상위 5% | 89.33% | 88.89% |
| 상위 1% | 87.25% | 85.94% |
| 상위 0.1% | 81.99% | 80.56% |

## 실제 데이터와 비교해서 해석하기

CIFAR 고밀도 선택 500장은 두 방법 모두 실제 테스트의 같은 클래스 5-NN 거리 하위 5%보다 더 작은 거리에 100% 들어갔다. 매우 강한 꼬리 선택이다. 다만 MNIST UMAP도 비슷하게 극단적인 거리를 선택하면서 높은 정확도를 보이므로, 실제보다 작은 거리 자체를 실패 원인으로 단정할 수 없다.

CIFAR 실제 테스트 표본에서도 **71.1%가 이 거리 기준으로 다른 클래스에 더 가까웠다.** 전체 생성 후보도 약 71%였고, 고밀도 선택은 약 66%였다. 따라서 이 절대 비율을 곧바로 생성 실패의 원인으로 해석하면 안 된다. 현재 latent 유클리드 거리와 100개 참조만으로는 클래스 구분이 충분하지 않다는 제한을 함께 보여준다.

**확인한 사실:** CIFAR는 고밀도 정도와 정확도의 관계가 단조롭지 않다. **아직 미확인:** 그 원인이 디코더·참조 표본 부족·latent 거리 척도·시각적 다양성 중 무엇인지. 다음 검증은 참조 수와 거리 정의를 바꿔 이 꼬리 악화가 유지되는지 확인하는 것이다.
'''))
page.append(('실제·생성 latent 밀도 분포 점검','''**2026-10-27 | 추가 학습·생성 없이 기존 원자료 재분석**

40개 잠재조건의 실제 학습·테스트 분포와 기존 200모델의 생성 분포를 점검했다. 이어 동일 시간 예산 실험의 204회 후보군에서 고밀도 끝부분과 정확도의 관계를 분석했다. 실제 참조는 클래스당 100개다.

밀도의 대리 지표는 목표 클래스 실제 참조의 5-NN 평균 거리이며 **작을수록 고밀도**다. 실제 학습 표본은 자기 자신을 이웃에서 제외(leave-one-out)했고, 실제 테스트와 생성 표본은 고정 학습 참조를 사용했다.

서로 다른 latent의 원래 거리를 직접 비교하지 않는다. 요약 그래프에서는 각 목표 클래스의 실제 테스트 5-NN 거리 중앙값으로 나눈 상대 거리를 쓴다. 1은 실제 테스트 중앙값 수준이고, 1보다 작으면 해당 기준보다 참조에 가깝다. 이것이 곧 좋은 이미지라는 뜻은 아니다.

## 고밀도 선택 표본은 얼마나 내부에 있는가?
'''+table(['대표 조건','표본','상대거리 중앙값¹','실제 test 하위5%보다 작은 비율','정확도 %'],[[label(c),{'all':'전체','density':'고밀도','boundary':'클래스 내부'}[key],f"{r['median_normalized_distance']:.3f}",f"{r['below_real_test_p5_pct']:.1f}%",f"{r['accuracy_pct']:.2f}"] for c in sel for key in ['all','density','boundary'] for r in agg if r['condition']==c and r['population']==key])+'''
¹ 실행별 중앙값을 생성 3회, 학습 seed 순으로 평균했다. Fashion은 목표 도달한 4개 seed의 보조 분석이다. 상대 거리가 매우 작더라도 참조 학습 표본에 가깝다는 뜻이며 자연스러운 생성물임을 보장하지 않는다.
'''))
page.append(('1. 실제 분포와 생성 분포의 비교','![밀도 분포](assets/density_distributions.png)\n\n실제 학습(자기 제외)·테스트, 생성 후보 전체, 고밀도 및 클래스 내부 선택의 상대 거리 히스토그램이다. 각 실행을 확률로 정규화한 후 동일 가중 평균했다. 검정은 실제 분포, 회색은 전체 후보, 주황은 고밀도, 파랑은 클래스 내부 선택이다. x축의 왼쪽이 더 고밀도다.\n\n전체와 선택 분포가 얼마나 이동하는지 보되, 기준값·좌표 차원·참조 수에 의존하는 최근접 거리임을 유의한다. 그래프 표시 범위는 상대 거리 0~2.5이며 원자료 분위수 CSV에는 원래 거리 범위를 보존했다.\n'))
page.append(('2. 가장 밀집한 일부만 남길수록 좋아지는가?','![선택률 정확도](assets/selection_fraction_accuracy.png)\n\n같은 후보에서 클래스별로 고밀도 상위 0.1%, 0.5%, 1%, 2%, 5%, 10%, 20%, 40%, 60%, 80%, 100%를 남긴 사후 진단이다. 선은 학습 seed 평균, 음영은 학습 seed 간 표본 SD다. 분류기 결과는 순위를 만드는 데 사용하지 않았다.\n\n선택률마다 장수는 달라지므로 이 그래프 자체는 동일한 500장 비교가 아니다. 클래스별 최소 1장을 보장했기 때문에 후보가 적은 조건의 극소 비율은 실제 선택 비율과 다를 수 있다. 표본 수는 CSV에 기록했다. 이 진단으로 새 최적 비율을 선택해 확증적 성능으로 주장하지 않는다.\n'+table(['대표 조건','고밀도 1% 정확도','고밀도 20% 정확도','전체 정확도'],[[label(c)]+[f"{st.mean(r['accuracy_pct'] for r in curves if r['condition']==c and r['selected_fraction']==f):.2f}%" for f in [.01,.2,1.]] for c in sel])))
page.append(('3. CIFAR 고밀도와 클래스 경계의 관계',table(['방법','표본','정확도 %','다른 클래스가 더 가까운 비율','경계점수 중앙값'],[[('확산' if 'diffusion' in c else '흐름'),{'all':'전체','random':'무작위','density':'고밀도','boundary':'클래스 내부'}[key],f"{r['accuracy_pct']:.2f}",f"{r['other_class_closer_pct']:.2f}%",f"{r['median_boundary_score']:.3f}"] for c in sel if c.startswith('cifar') for key in ['all','random','density','boundary'] for r in agg if r['condition']==c and r['population']==key])+'''
경계점수는 d_same/(d_same+d_other)다. 0.5를 초과하면 다른 클래스의 5-NN 평균 거리가 목표 클래스보다 작다. 절대 거리가 작아도 다른 클래스가 더 가까울 수 있으므로 밀도와 상대적 클래스 분리를 함께 확인한다.

실제 테스트의 다른 클래스가 더 가까운 비율은 대표 MNIST UMAP 6.5%, Fashion AE 1×16² 21.4%, CIFAR AE 4×16² 71.1%였다. CIFAR에서는 실제 데이터도 유사한 기하 구조를 보이므로, 높은 비율 자체를 생성 실패의 원인이라고 해석하지 않는다. 전체 40조건의 실제 기준은 real_test_class_geometry.csv에 저장했다.

이 표는 관찰된 연관성을 보여준다. 고밀도 선택의 실패가 특정 원인 때문에 발생했다고 입증하지는 않는다. 분류기의 판정과 다른 공간의 이웃 거리는 서로 다른 지표다.

다음 두 장은 CIFAR 각 클래스의 원래 거리 분포를 보여준다. 공통 학습 seed 0·생성 반복 0의 예시이며, 전체 seed·클래스 수치는 CSV에서 확인할 수 있다. 고밀도 선택과 클래스 내부 선택이 같은 분포 구간을 택하는지 비교한다.
'''))
for c in cifar_examples:page.append((label(c)+' — 클래스별 원래 거리',f'![클래스별 분포](assets/{c}_classes.png)\n\n실제 테스트·전체 후보·고밀도 선택·클래스 내부 선택의 5-NN 거리 분포. 각 집합의 히스토그램은 자체 표본 수로 정규화했다. 상단 꼬리는 가독성을 위해 집합별 99.5분위의 최댓값까지 표시한다.\n\nCIFAR 클래스: 0 비행기, 1 자동차, 2 새, 3 고양이, 4 사슴, 5 개, 6 개구리, 7 말, 8 배, 9 트럭.\n'))
page.append(('부록. 전체 40조건의 기존 생성 밀도',table(['조건','실제 test 대비 거리 중앙값 비율¹','실제 test 하위5%보다 작은 생성 비율'],[[label(r['condition']),f"{r['median_ratio_mean']:.3f} ± {r['median_ratio_sd']:.3f}",f"{r['below_real_test_p5_pct']:.1f}%"] for r in oldsummary])+ '\n¹ 클래스별 생성 거리 중앙값 / 같은 클래스 실제 테스트 중앙값을 먼저 계산해 클래스·seed 평균했다. ±는 학습 seed 간 SD다. 앞의 대규모 시간 예산 후보가 아닌 기존 모델당 1,000장 분석이다.\n'))
md='\n\n---\n\n'.join('# '+t+'\n\n'+s for t,s in page);(O/'밀도분포_점검보고서.md').write_text(md)
convert=mistune.create_markdown(plugins=['table']);doc='<meta charset="utf-8">'+''.join('<section>'+convert('# '+t+'\n\n'+s)+'</section>' for t,s in page)
css='''@page{size:A4;margin:14mm 12mm;@bottom-right{content:counter(page);font-size:8pt}}body{font-family:"Noto Sans CJK KR";font-size:9pt;line-height:1.5;color:#243746}section{break-before:page}section:first-child{break-before:auto}h1{font-size:18pt;color:#12627a;margin:0 0 12pt}h2{font-size:12pt;color:#12627a}table{width:100%;border-collapse:collapse;font-size:7pt;line-height:1.2}td,th{padding:3pt 2pt;border-bottom:.4pt solid #d5e1e7}th{background:#e7f0f3}tr{break-inside:avoid}img{max-width:100%;max-height:205mm;display:block;margin:auto}'''
HTML(string=doc,base_url=str(O)).write_pdf(O/'밀도분포_점검보고서.pdf',stylesheets=[CSS(string=css)])
print('PDF pages',len(PdfReader(O/'밀도분포_점검보고서.pdf').pages))
for r in agg:
 if r['condition'] in sel and r['population'] in ['all','density','boundary']:print(json.dumps(r,default=float),flush=True)
print('COMPLETE',flush=True)
