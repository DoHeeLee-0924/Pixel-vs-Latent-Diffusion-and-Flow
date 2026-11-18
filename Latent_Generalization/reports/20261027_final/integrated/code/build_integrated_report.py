from pathlib import Path
import csv,json,re,statistics as st,shutil,zipfile,html
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
import mistune
from weasyprint import HTML,CSS
from pypdf import PdfReader
B=Path('/home/ldh3122/SCLAB_2026FW/Latent_Generalization');O=Path(__file__).parent;A=O/'assets';A.mkdir(exist_ok=True);DATA=O/'data';DATA.mkdir(exist_ok=True);SRC=O/'code';SRC.mkdir(exist_ok=True)
def csvread(p):return list(csv.DictReader(p.open()))
tta=csvread(B/'reports/20261020/tta_all_runs.csv');timing=csvread(B/'reports/20261022/generation_timing_summary.csv');bounds=csvread(B/'reports/20261020/boundary_5seed_summary.csv');seeds=csvread(B/'reports/20261022_equal_budget/seed_results.csv');summary=csvread(B/'reports/20261022_equal_budget/condition_summary.csv')
R=B/'results/equal_budget_20261022';runs=[json.loads(p.read_text()) for p in sorted(R.glob('*_rep*.json'))];valid=[r for r in runs if r['status']=='complete' and r['group']!='pixel'];lookup={(r['run'],r['repeat']):r for r in runs};conds=sorted(set(r['run'].split('_seed')[0] for r in valid))
assert len(tta)==230 and len(timing)==46 and len(bounds)==80 and len(runs)==300 and len(valid)==204
assert sum(r['status']=='complete' for r in runs)==294
assert all(r['slack_seconds']>=0 for r in valid)
assert len(conds)==14
labels={'':'픽셀','lat1x16kl':'AE 1×16² KL','lat2x8':'AE 2×8²','lat2x8kl':'AE 2×8² KL','lat4x8kl':'AE 4×8² KL','pca2x8':'패치PCA 2×8²','umap32':'UMAP 32','gpca1024':'전역PCA 1024','lat12x8kl':'AE 12×8² KL','lat16x8kl':'AE 16×8² KL','lat1x32kl':'AE 1×32² KL','lat3x16kl':'AE 3×16² KL','lat4x16kl':'AE 4×16² KL','pca4x8':'패치PCA 4×8²'}
def label(c):
 ds,m=c.split('_',1);met,_,space=m.partition('-');return {'mnist':'MNIST','fashion':'Fashion','cifar':'CIFAR'}[ds],labels[space],{'diffusion':'확산','flow':'흐름'}[met]
def name(c):return ' · '.join(label(c))
def cond(r):return r['run'].split('_seed')[0]
def fmt(v,d=2):return f'{float(v):.{d}f}'
def ms(v,d=2):return f'{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}' if len(v)>1 else f'{v[0]:.{d}f} (n=1)'
def table(h,rows):return '\n| '+' | '.join(h)+' |\n|'+'|'.join(['---']*len(h))+'|\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)+'\n'
def savecsv(n,rows):
 with (DATA/n).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def pic(path,caption):return f'\n![{caption}](assets/{path})\n\n{caption}\n'
# Verify every persisted selection, balanced classes, exact raw rank and reported accuracy.
classrows=[]
for r in valid:
 tag=f"{r['run']}_rep{r['repeat']}";p=R/(tag+'.npz')
 with np.load(p) as z:
  assert len(z['pred'])==r['n_candidates']
  for key in ['density','boundary','random']:
   ids=z['selected_'+key];assert len(np.unique(ids))==500 and np.all(np.bincount(z['labels'][ids],minlength=10)==50)
   assert abs(float((z['pred'][ids]==z['labels'][ids]).mean())-r['metrics'][key]['accuracy'])<1e-10
   if key!='random':
    for cl in range(10):
     ix=np.flatnonzero(z['labels']==cl);want=ix[np.lexsort((ix,z[key][ix]))[:50]];assert np.array_equal(ids[cl*50:(cl+1)*50],want)
  for strategy,m in r['metrics'].items():
   for cl in m['per_class']:classrows.append(dict(condition=cond(r),seed=r['training_seed'],repeat=r['repeat'],strategy=strategy,cls=cl['cls'],n=cl['n'],accuracy_pct=100*cl['accuracy']))
  pr=lookup[(f"{r['dataset']}_{r['method']}_seed{r['training_seed']}_online",r['repeat'])]
  for cl in pr['metrics']['pixel']['per_class']:classrows.append(dict(condition=cond(r),seed=r['training_seed'],repeat=r['repeat'],strategy='pixel',cls=cl['cls'],n=cl['n'],accuracy_pct=100*cl['accuracy']))
savecsv('class_repeat_results.csv',classrows)
print('AUDIT passed 204 latent trials: budget, class balance, rankings, accuracies',flush=True)
# Equal weighting: repeats within seed, then seeds within condition.
def mean_seed(rs,fn):
 g=defaultdict(list)
 for r in rs:g[r['training_seed']].append(fn(r))
 return st.mean(st.mean(v) for v in g.values())
def classavg(c,key,cl):
 rs=[r['accuracy_pct'] for r in classrows if r['condition']==c and r['strategy']==key and r['cls']==cl];return st.mean(rs)
byc={c:[r for r in valid if cond(r)==c] for c in conds}
resultrows=[];countrows=[];divrows=[]
for c,rs in byc.items():
 result=dict(condition=c,n_seeds=len(set(r['training_seed'] for r in rs)))
 for k in ['all','random','density','boundary']:result[k]=mean_seed(rs,lambda r:100*r['metrics'][k]['accuracy'])
 result['pixel']=mean_seed(rs,lambda r:100*lookup[(f"{r['dataset']}_{r['method']}_seed{r['training_seed']}_online",r['repeat'])]['metrics']['pixel']['accuracy'])
 resultrows.append(result)
 nums=[r['n_candidates'] for r in rs]
 countrows.append(dict(condition=c,repeats=len(rs),n_mean=st.mean(nums),n_min=min(nums),n_max=max(nums),selected_fraction_mean_pct=st.mean(500/n*100 for n in nums),training_min=st.mean(r['training_seconds']/60 for r in rs),generation_min=st.mean(r['generation_and_selection_seconds']/60 for r in rs),budget_min=st.mean(r['total_budget_seconds']/60 for r in rs),slack_sec_max=max(r['slack_seconds'] for r in rs)))
 for key in ['random','density','boundary']:
  divrows.append(dict(condition=c,selection=key,accuracy_pct=result[key],normal_pct=mean_seed(rs,lambda r:100*r['metrics'][key]['normal']),unknown_pct=mean_seed(rs,lambda r:100*r['metrics'][key]['unknown']),wrong_pct=mean_seed(rs,lambda r:100*r['metrics'][key]['wrong']),duplicate_pct=mean_seed(rs,lambda r:100*r['metrics'][key]['exact_duplicate_fraction']),reference_coverage_pct=mean_seed(rs,lambda r:100*r['metrics'][key]['real_reference_coverage'])))
savecsv('five_group_accuracy.csv',resultrows);savecsv('candidate_counts_and_budget.csv',countrows);savecsv('selection_diversity.csv',divrows)
for path in [B/'reports/20261020/tta_all_runs.csv',B/'reports/20261020/boundary_5seed_summary.csv',B/'reports/20261022/generation_timing_summary.csv',B/'reports/20261022/generation_timing_repeats.csv',B/'reports/20261022_equal_budget/repeat_results.csv',B/'reports/20261022_equal_budget/seed_results.csv',B/'reports/20261022_equal_budget/condition_summary.csv']:
 shutil.copy2(path,DATA/path.name)
shutil.copy2(R/'protocol.json',DATA/'equal_budget_protocol.json')
boundary_seed_rows=[]
for p in sorted((B/'results/latent_boundary_5seed').glob('*_online.json')):
 r=json.loads(p.read_text())
 for metric in ['density','boundary']:
  m=r['metrics'][metric]['failure']
  boundary_seed_rows.append(dict(run=r['run'],metric=metric,normal=r['normal'],unknown=r['unknown'],wrong=r['wrong'],low_failure=m['low'],high_failure=m['high'],delta=m['delta']))
assert len(boundary_seed_rows)==400
savecsv('boundary_seed_results.csv',boundary_seed_rows)
# Scientific figures: plain labels to avoid environment-specific CJK font fallback.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
selected=['mnist_diffusion-umap32','mnist_flow-umap32','fashion_diffusion-lat1x16kl','fashion_flow-lat1x16kl','cifar_diffusion-lat4x16kl','cifar_flow-lat4x16kl']
fig,ax=plt.subplots(figsize=(11,4.3));x=np.arange(6);width=.15
for j,key in enumerate(['pixel','all','random','density','boundary']):
 vals=[next(r for r in resultrows if r['condition']==c)[key] for c in selected];ax.bar(x+(j-2)*width,vals,width,label=key)
ax.set_xticks(x,['MNIST D','MNIST F','Fashion D','Fashion F','CIFAR D','CIFAR F']);ax.set_ylim(75,101);ax.set_ylabel('Classifier accuracy (%)');ax.legend(ncol=5,loc='lower left');fig.tight_layout();fig.savefig(A/'accuracy.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,5.2),sharey=True)
for ax,key in zip(axs,['density','boundary']):
 for i,c in enumerate(conds):
  vals=[float(r['vs_pixel_pp']) for r in seeds if r['condition']==c and r['selection']==key];ax.scatter(vals,np.full(len(vals),i),s=24,alpha=.7)
 ax.axvline(0,color='gray',ls='--');ax.set_title(key+' selection');ax.set_xlabel('Accuracy gain vs pixel (pp)')
axs[0].set_yticks(range(len(conds)),[c.replace('diffusion','D').replace('flow','F') for c in conds],fontsize=8);fig.tight_layout();fig.savefig(A/'seed_deltas.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4));cm=None
for ax,key in zip(axs,['density','boundary']):
 vals=np.array([[classavg(c,key,k)-classavg(c,'pixel',k) for k in range(10)] for c in selected]);cm=ax.imshow(vals,cmap='RdBu',vmin=-25,vmax=25,aspect='auto');ax.set_yticks(range(6),['MNIST D','MNIST F','Fashion D','Fashion F','CIFAR D','CIFAR F']);ax.set_xticks(range(10));ax.set_xlabel('Target class');ax.set_title(key+' minus pixel (pp)')
 for i in range(6):
  for j in range(10):ax.text(j,i,f'{vals[i,j]:.0f}',ha='center',va='center',fontsize=7,color='black' if abs(vals[i,j])<16 else 'white')
fig.colorbar(cm,ax=axs.ravel().tolist(),shrink=.7);fig.savefig(A/'class_deltas.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(11,4));candidates=[next(r for r in countrows if r['condition']==c) for c in selected];x=np.arange(6)
ax.bar(x,[r['training_min'] for r in candidates],label='Historical training');ax.bar(x,[r['generation_min'] for r in candidates],bottom=[r['training_min'] for r in candidates],label='New generation + selection');ax.set_xticks(x,['MNIST D','MNIST F','Fashion D','Fashion F','CIFAR D','CIFAR F']);ax.set_ylabel('Minutes');ax.legend();fig.tight_layout();fig.savefig(A/'time_budget.png',dpi=180);plt.close(fig)
# All 14 eligible condition galleries, same seed 4/repeat 0; median original index, not success-based.
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
cnames={'mnist':[str(i) for i in range(10)],'fashion':['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot'],'cifar':['Airplane','Automobile','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck']}
# Thresholds are recovered exactly from saved prior boundary analysis of the same classifier.
galleryrecords=[]
for c in conds:
 rn=f'{c}_seed4_online';r=lookup[(rn,0)];ds=r['dataset'];pn=f"{ds}_{r['method']}_seed4_online";z=np.load(R/(rn+'_rep0.npz'));pz=np.load(R/(pn+'_rep0.npz'))
 thr=json.loads((B/'results/latent_boundary_5seed'/(rn+'.json')).read_text())['threshold']
 canvas=Image.new('RGB',(820,1380),'white');draw=ImageDraw.Draw(canvas);draw.text((15,8),c+' | training seed 4 / repeat 0',font=font,fill='#18364c')
 for j,h in enumerate(['Pixel','Random latent','Dense latent','Interior latent']):draw.text((160+j*160,40),h,font=font,fill='#18364c')
 for cls in range(10):
  for col,key in enumerate(['pixel','random','density','boundary']):
   a=pz if key=='pixel' else z;ids=a['selected_'+key];positions=np.flatnonzero(a['labels'][ids]==cls);positions=positions[np.argsort(ids[positions],kind='stable')];pos=int(positions[len(positions)//2]);idx=int(ids[pos]);im=a['images_'+key][pos];pred=int(a['pred'][idx]);conf=float(a['confidence'][idx]);status='unknown' if conf<thr else ('normal' if pred==cls else 'wrong');color={'normal':'#17806d','unknown':'#d99b16','wrong':'#c64242'}[status]
   x=160+col*160;y=75+cls*128
   if col==0:draw.text((10,y+25),f'{cls}: '+cnames[ds][cls],font=small,fill='black')
   im=im.transpose(1,2,0);im=im[:,:,0] if im.shape[-1]==1 else im
   canvas.paste(Image.fromarray(im).convert('RGB').resize((82,82),Image.Resampling.NEAREST),(x,y));draw.rectangle((x-2,y-2,x+83,y+83),outline=color,width=3)
   draw.text((x,y+87),f'T{cls} P{pred} {conf:.0%}',font=small,fill='black');draw.text((x,y+103),f'{status} #{idx}',font=small,fill=color)
   galleryrecords.append(dict(condition=c,training_seed=4,repeat=0,strategy=key,cls=cls,index=idx,prediction=pred,confidence=conf,status=status,threshold=thr))
 canvas.save(A/(c+'.png'));z.close();pz.close()
savecsv('gallery_selection.csv',galleryrecords);assert len(galleryrecords)==560
print('FIGURES and 560 gallery tiles complete',flush=True)
# Content: explicit pages, appendices separate from the main narrative.
pages=[]
def page(title,body,kind=''):pages.append((title,body,kind))
page('잠재공간 생성모델 통합 실험 보고서','''**학습시간 · 생성시간 · 분포의 밀도와 클래스 경계 · 동일 시간 예산 선택**

2026-10-27 | MNIST · Fashion-MNIST · CIFAR-10 | 확산 · 흐름

## 연구 질문

잠재공간을 사용하면 목표 정확도까지의 학습과 이미지 생성이 빨라지는가? 생성 실패는 밀도가 낮거나 클래스 경계에 가까운 곳에 집중되는가? 절약한 시간으로 후보를 더 생성하고 선택하면, 같은 시간 예산의 픽셀 모델보다 더 정확한 500장을 얻는가?

## 핵심 결과

- 학습시간 이득은 데이터·공간에 따라 달랐다. MNIST는 여러 잠재공간에서, CIFAR는 AE 4×16² KL에서 5개 seed 모두 목표에 도달했다.
- 생성시간은 별도로 측정했다. 대표 AE는 픽셀보다 약 2.5배, MNIST UMAP은 약 57~66배 빠른 처리량을 보였다. 이는 배치 100·100 NFE의 조건부 결과다.
- 기존 분포 분석에서는 40조건 중 31조건의 밀도 축, 38조건의 클래스 경계 축에서 5개 seed 모두 Q5 실패율이 Q1보다 높았다.
- 동일 예산 선택 실험에서 MNIST는 고밀도 선택으로 개선됐지만 **CIFAR는 고밀도 선택 시 악화**됐다. 반면 **클래스 내부 선택은 CIFAR에서도 픽셀 대비 약 +5.13%p 개선**됐다.

**추가 다양성 재측정:** 내부 선택은 14조건 모두에서 정확도를 개선했지만 평균 특징 퍼짐은 감소했다. 완전 중복률 0%만으로 다양성 보존을 주장할 수 없다.

**결론:** “고밀도이면 항상 좋다”는 가설은 지지되지 않았다. 이번 조건에서는 다른 클래스와의 상대적 분리를 이용한 선택이 더 일관적으로 개선됐다.

## 구성

본문: 공통 조건 → 학습시간 → 생성시간 → 밀도·경계 → 동일 예산 결과 → 재현성·클래스·다양성 → 한계.

부록: 학습 seed별 원자료, 조건별 클래스 정확도, 전체 14조건의 클래스별 생성 이미지. 코드 포함판에는 실행·분석 코드가 추가된다.
''')
page('1. 공통 조건과 지표','''## 실험 규모
'''+table(['실험','조건·반복','핵심 표본'],[['목표 도달 학습시간','46조건 × 학습 seed 5개','230회: 도달 99 / 미도달 131'],['생성시간','46조건 × 학습 seed 0 × 생성 3회','138회; 매회 100장'],['밀도·경계 분석','40잠재조건 × 학습 seed 5개','200모델 × 1,000장 = 200,000장'],['동일 시간 예산','학습 seed 5개 × 생성 반복 3회','300기록: 정상 294 / 기존 학습 미도달 6']])+'''
**공간:** AE 표기는 채널×공간크기²이다. 예를 들어 AE 4×16²는 1,024차원이다. KL은 1e-6 KL 정규화다. UMAP은 32차원, Global PCA는 이미지 전체, Patch PCA는 패치 단위 표현이다.

**목표:** 실제 테스트 이미지 분류 정확도 × 0.95. MNIST 94.7055%, Fashion 90.3735%, CIFAR 89.3665%. 고정된 분류기·표현공간을 사용하고 생성모델 학습 seed를 0~4로 바꿨다.

**정확도:** 목표 클래스와 분류기 예측이 일치하는 비율. **unknown**은 신뢰도가 실제 테스트 이미지 신뢰도의 하위 5% 임계 미만인 표본. **정상**은 임계 이상이며 정답, **오분류**는 임계 이상이며 오답이다. 따라서 정확도는 정상 비율과 다르며 unknown 중 정답도 포함한다.

**통계:** 학습시간의 ±는 학습 seed 간 표본 SD, 생성시간의 ±는 동일 seed 0 체크포인트의 3회 측정 SD다. 선택 실험은 생성 3회 평균을 각 학습 seed에서 구한 뒤 seed 간 평균·SD를 계산한다. 반복 15개를 독립 학습 seed 15개처럼 취급하지 않는다.

**시간 구분:** 학습시간은 평가·준비·저장을 제외한다. 생성시간은 샘플링·디코딩·uint8 변환·CPU 반환을 포함한다. 선택 실험은 이에 참조 거리 계산·세 가지 선택 비용까지 포함한다.
''')
for ds in ['mnist','fashion','cifar']:
 data=[];g=defaultdict(list)
 for r in tta:
  if r['dataset']==ds:g[cond(r)].append(r)
 for c,rs in g.items():
  ok=[r for r in rs if r['status']=='reached'];ratio=[]
  for r in ok:
   pn=f"{ds}_{r['method']}_seed"+r['run'].split('_seed')[1];pr=next(x for x in tta if x['run']==pn);ratio.append(float(r['train_seconds'])/float(pr['train_seconds']))
  data.append([label(c)[1],label(c)[2],f'{len(ok)}/5',ms([float(r['train_seconds'])/60 for r in ok]) if ok else '—',ms(ratio) if ratio else '—',ms([100*float(r['accuracy']) for r in rs])])
 page('2. 목표 정확도 도달 학습시간 — '+{'mnist':'MNIST','fashion':'Fashion-MNIST','cifar':'CIFAR-10'}[ds],table(['공간','방법','도달','학습시간(분)','픽셀 대비 비율','종료 정확도 %'],data)+'''
학습시간은 성공 seed만의 평균 ± SD다. 종료 정확도는 성공·미도달을 모두 포함한 5개 seed의 종료 시점 결과이며, 동일 시간 정확도 비교가 아니다. 픽셀 비율은 같은 seed·같은 방법의 픽셀을 분모로 한다.

평가 간격은 MNIST/Fashion 1,000 step, CIFAR 5,000 step이고 매번 10,000장을 평가했다. 목표에 처음 도달한 평가 시점에 중단한다. 잠재공간의 시간 상한은 같은 데이터·seed의 픽셀 확산/흐름 중 더 긴 도달시간이다. 정확한 최초 도달 시각은 평가 간격 사이에 있을 수 있다.
''')
page('3. 이미지 생성시간 — 학습시간과 별도의 측정','''같은 RTX A6000(GPU 1), 배치 100장, 100 step/100 NFE, guidance=1을 사용했다. 확산은 DDPM eta=1, 흐름은 Euler SDE churn=.760이다. seed 0 EMA 모델을 100장 워밍업한 뒤 3회 측정했다. 모델은 FP32와 기존 TF32 허용 설정을 사용한다.

GPU 동기화 후 샘플링·디코딩·CPU 반환을 분리해 벽시계 시간을 측정했다. 아래는 100장 실측을 1,000장당 초로 환산한 값이다. 1장 요청의 지연시간과 다르다.
'''+table(['공간','방법','픽셀 초/천장','잠재 초/천장','픽셀 대비 속도'],[[name(c).replace(' · 확산','').replace(' · 흐름',''),label(c)[2],fmt(next(r for r in timing if r['condition']==c.split('-')[0])['total_sec_per_1000_mean']),fmt(next(r for r in timing if r['condition']==c)['total_sec_per_1000_mean']),fmt(next(r for r in timing if r['condition']==c)['speedup_vs_pixel'])+'배'] for c in selected])+'''
**해석:** Fashion AE의 학습시간 이득은 작았지만 생성은 약 2.5배 빨랐다. 학습속도와 생성속도는 별개의 실측 지표다. UMAP처럼 작은 표현은 매우 빠르지만, 다른 데이터에서 목표 정확도에 도달하지 못한 경우를 속도만으로 우수하다고 볼 수 없다.

모델 로드·표현공간 준비·분류·파일 저장은 제외했다. 공유 GPU 부하·클록 변동의 영향을 완전히 제거하지 못하며, 이번 결과는 단일 GPU·배치·샘플러 설정에 한정된다. 모든 조건의 반복별 원시 시간은 data/generation_timing_repeats.csv에 포함했다.
''')
page('3-1. 전체 46조건의 생성시간',table(['조건','샘플링¹','디코딩¹','총시간¹ ± SD','장/초'],[[name(r['condition']),fmt(r['sample_sec_per_1000_mean']),fmt(r['decode_sec_per_1000_mean']),fmt(r['total_sec_per_1000_mean'])+' ± '+fmt(r['total_sec_per_1000_sd']),fmt(r['images_per_second'],1)] for r in timing])+ '\n¹ 초/1,000장. 총시간은 변환·CPU 반환도 포함한다. 반올림 때문에 작은 SD는 0.00으로 표시될 수 있다.\n','compact')
page('4. 원래 latent의 밀도와 클래스 경계','''2차원 시각화 대신 원래 정규화 latent 좌표에서 실제 학습 참조 표본(클래스당 100개)을 사용했다. 모델당 생성 1,000장, 클래스당 100장을 평가했다.

- **밀도:** 같은 클래스 실제 5-NN까지의 평균 거리 d_same. 작을수록 밀집된 영역으로 해석한다.
- **경계:** d_same / (d_same + d_other). d_other는 다른 클래스별 5-NN 평균 거리 중 최솟값이다. 작을수록 목표 클래스가 상대적으로 잘 분리된 내부, 클수록 다른 클래스에 가깝다.
- 클래스별 점수 순위를 5분위로 나누고 Q1과 Q5의 실패율(unknown+오분류)을 비교했다. Q1은 기하학적 무게중심을 뜻하지 않으며 Q5도 실제 분포 밖임을 보장하지 않는다.

**재현성:** 밀도 축 31/40조건, 경계 축 38/40조건에서 5개 seed 모두 Q5 실패율이 Q1보다 높았다. 평균 증가폭이 양수인 조건은 각각 36/40, 40/40이었다.
'''+table(['대표 조건','축','Q1 실패 %','Q5 실패 %','증가폭 pp ± SD'],[[name(c),('밀도' if metric=='density' else '경계'),fmt(r['low_failure_pct'],1),fmt(r['high_failure_pct'],1),fmt(r['delta_mean_pp'],1)+' ± '+fmt(r['delta_sd_pp'],1)] for c in ['mnist_diffusion-umap32','fashion_diffusion-lat2x8kl','cifar_diffusion-lat4x16kl','cifar_flow-lat4x16kl'] for metric in ['density','boundary'] for r in bounds if r['condition']==c and r['metric']==metric])+'''
MNIST UMAP 확산의 경계 Q1→Q5에서 unknown은 6.7%→37.9%, 오분류는 0.0%→9.5%였다. 기존 관찰은 이 조건에서 재현됐다. 그러나 이러한 Q1/Q5 차이는 극단적인 상위 소수만 선택했을 때도 같은 효과가 난다는 보장이 아니다.
''')
page('4-1. 기존 경계 결과와 후속 선택 실험의 차이',table(['항목','기존 분포 분석','동일 예산 선택'],[['표본','모델당 1,000장','시간 예산에 따라 수천~수십만 장'],['선택 범위','클래스별 Q1 20% 대 Q5 20%','클래스별 점수 상위 50장'],['주 지표','실패=unknown+오분류','정답률 및 정상/unknown/오분류'],['목적','분포 위치와 실패의 연관성','실제 선택 정책의 예산 내 성능']])+'''
**CIFAR의 결과가 달라진 이유를 해석할 때:** 기존의 넓은 Q1 구간 비교와 이번의 매우 작은 선택 비율은 서로 다른 질문이다. 고밀도 극단부가 전형적인 정답 이미지를 보장하지 않으며, 고정 참조 수·좌표 스케일·디코더의 특성도 영향을 줄 수 있다.

이번 데이터만으로 악화의 원인을 특정하지 않는다. 확인된 사실은 고밀도 선택이 두 방법의 5개 seed 모두에서 정확도를 낮췄고, 상대적인 클래스 내부 선택은 개선했다는 것이다. 원인 규명에는 선택 비율별 성능 곡선, 참조 표본 수·거리 정의 변화, 추가 분류기 평가가 필요하다.

**두 분석의 공통 통제:** 표현공간과 분류기는 고정했다. 기존 경계 분석은 생성 난수 20261016과 실제 참조를 고정하고 학습 seed만 바꿨다. 후속 실험은 학습 seed마다 생성 난수 3개를 추가했다.

기존 분석의 전체 80행(40조건×2축)은 data/boundary_5seed_summary.csv에 제공한다. 상세 수치와 생성물 부록을 함께 해석해야 한다.
''')
page('5. 동일 시간 예산 실험 설계','''**기준 시간 T = 같은 데이터·학습 seed·방법의 픽셀 목표 도달 학습시간 + 클래스당 50장(총 500장) 생성시간.**

latent는 이미 목표에 도달한 체크포인트를 사용하고, T에서 해당 모델의 학습시간을 뺀 나머지를 후보 생성·디코딩·반환·거리 계산·선택에 사용한다. 생성은 100장 단위이며 각 클래스에 10장씩 추가한다.

주 분석은 기존 5개 seed 모두 목표에 도달한 MNIST 10조건과 CIFAR 2조건이다. Fashion AE 1×16² KL 두 방법은 4/5회 도달했으므로 보조 분석으로 분리했다. Fashion 흐름 seed 0, 확산 seed 1의 각 3반복은 기존 학습 미도달로 남겼다.

후보 전체와, 같은 후보에서 목표 클래스별 50장씩 고른 세 집합을 비교한다.
'''+table(['집합','선택 규칙'],[['전체 후보','시간 예산 내 생성된 모든 후보'],['무작위 500장','독립 균등 난수 키로 각 클래스에서 50장'],['고밀도 500장','d_same이 작은 50장'],['클래스 내부 500장','경계 점수가 작은 50장'],['픽셀 500장','선택 없이 생성한 기준 결과']])+'''
정답·분류 신뢰도는 후보 생성과 선택이 끝난 뒤에만 평가한다. 실제 참조는 기존 분석의 학습 표본으로 고정했다. 거리 계산과 세 가지 온라인 선택 비용을 모두 부과하므로 한 선택법만 실행하는 것보다 보수적인 비용이다.

최근 10배치의 최대 비용×1.25와 마지막 이미지 구성을 위한 1초를 남겨 중단했다. 실제 초과·500장 미만은 실패로 처리하도록 설계했다. 정상 latent 204회 모두 예산을 준수했다.

**중요:** 학습을 다시 수행한 연속 실험이 아니다. 기존 실측 학습시간과 새 생성·선택 실측시간을 합산했다. 모델/표현공간 준비·워밍업·분류평가·저장 비용은 제외한다.
''')
page('6. 실제 후보 수와 선택 비율',table(['조건','후보 평균','최소–최대','500장 선택률¹'],[[name(r['condition']),f"{r['n_mean']:,.0f}",f"{r['n_min']:,}–{r['n_max']:,}",fmt(r['selected_fraction_mean_pct'],2)+'%'] for r in countrows])+'''
¹ 각 실행의 500/N을 평균한 값이며, 500/평균 N과 다를 수 있다. 후보는 모든 클래스에 동일 수로 생성되므로 클래스당 수는 총 후보 수의 1/10이다. MNIST·CIFAR는 15회 평균, Fashion은 성공 12회 평균이다.

후보 수가 많은 이유는 생성 속도뿐 아니라 **학습에서 절약한 시간도 생성에 투입**했기 때문이다. UMAP 흐름은 평균 약 20만 장에서 500장을 선택한다. 따라서 개선은 매우 강한 선택과 전형적인 표본 편중을 동반할 수 있으며 원래 생성분포 전체의 품질 개선과 같지 않다.
''')
page('6-1. 시간 예산의 실제 사용',pic('time_budget.png','대표 공간의 평균 시간 구성. D=확산, F=흐름. 학습은 기존 실측값, 생성·선택은 새 실측값이다.')+table(['조건','기준 T(분)','학습(분)','생성·선택(분)','최대 잔여(초)'],[[name(r['condition']),fmt(r['budget_min']),fmt(r['training_min']),fmt(r['generation_min']),fmt(r['slack_sec_max'])] for r in countrows])+ '\n기준은 동일 방법의 픽셀이다. 앞선 TTA 실험의 잠재공간 학습 상한(max 픽셀 확산·흐름)과 혼동하지 않는다.\n','compact')
page('7. 정확도 비교 — 다섯 집합',pic('accuracy.png','대표 조건의 정답률. 전체 후보와 무작위 표본, 두 선택법, 같은 시간 예산 픽셀을 비교한다.')+table(['조건','픽셀','전체','무작위','고밀도','클래스 내부'],[[name(r['condition'])]+[fmt(r[k]) for k in ['pixel','all','random','density','boundary']] for r in resultrows])+ '\n단위 %. 생성 3회를 seed별 평균한 뒤 학습 seed를 동일 가중치로 평균했다. Fashion 픽셀도 성공한 동일 seed에 맞춰 비교한 보조 수치다.\n','compact')
page('7-1. 개선폭과 가설의 판단',table(['조건','선택','전체 대비 pp','무작위 대비 pp','픽셀 대비 pp'],[[name(r['condition']),'고밀도' if r['selection']=='density' else '내부']+[fmt(r[k+'_mean'])+' ± '+fmt(r[k+'_sd']) for k in ['vs_all_pp','vs_random_pp','vs_pixel_pp']] for r in summary])+'''
**MNIST:** 10조건×5개 seed 모두 고밀도 및 내부 선택의 정확도가 전체 후보와 픽셀보다 높았다.

**CIFAR:** 고밀도는 두 방법×5개 seed 모두 전체 후보와 픽셀보다 낮았다. 내부 선택은 모두 높았다. 공간 내 밀도와 다른 클래스와의 분리는 구분해야 한다.

**Fashion:** 성공한 두 방법×4개 seed에서는 개선됐다. 미도달 seed를 포함한 안정적인 5-seed 성능으로 일반화하지 않는다.
''','compact')
page('8. 학습 seed별 재현성',pic('seed_deltas.png','각 점은 학습 seed 하나이며 생성 3회 평균의 픽셀 대비 정확도 차이(%p)다.')+'''
독립적인 생성 반복 3개를 각각 독립 학습 실험으로 계산하지 않았다. 조건별 평균 차이와 표본 SD, 95% paired t 구간은 data/condition_summary.csv에 저장한다. 작은 seed 수와 다중 조건 비교를 고려해, 보정 전 구간만으로 확증적 유의성을 주장하지 않는다.

원자료의 선택 인덱스·클래스 균형·정확도를 전부 재검산했다. 모든 선택 집합은 고유한 후보 인덱스 500개를 포함하며 각 목표 클래스가 정확히 50개다. 고밀도·내부 선택은 전체 후보를 점수와 원본 인덱스로 정렬한 상위 50개와 일치했다.
''')
page('9. 클래스별 개선과 악화',pic('class_deltas.png','대표 조건의 클래스별 정확도 차이: 선택 500장 중 각 클래스 50장의 정답률에서 동일 클래스 픽셀을 뺀 값. 반복·seed 평균.')+'''
숫자는 %p다. MNIST의 클래스 번호는 숫자 0~9다. Fashion은 0 티셔츠/탑, 1 바지, 2 풀오버, 3 드레스, 4 코트, 5 샌들, 6 셔츠, 7 스니커즈, 8 가방, 9 앵클부츠다. CIFAR는 0 비행기, 1 자동차, 2 새, 3 고양이, 4 사슴, 5 개, 6 개구리, 7 말, 8 배, 9 트럭이다.

클래스당 선택 표본은 50장이라 1회 정확도는 2%p 단위다. 작은 차이에 과도한 의미를 부여하지 않는다. 전체 조건·클래스별 수치는 부록과 data/class_repeat_results.csv에 포함했다.

이미지 부록은 모든 조건에서 공통으로 완료된 학습 seed 4·생성 반복 0을 사용한다. 각 클래스·선택 집합 안에서 원본 생성 인덱스의 중앙 순위 표본을 골라 성공 여부에 따른 선별을 피했다. 이미지 예시는 통계 전체를 대체하지 않는다.
''')
page('10. 정상·unknown·오분류와 다양성',table(['대표 조건','선택','정상 %','unknown %','오분류 %','중복 %','참조 커버리지 %'],[[name(r['condition']),{'random':'무작위','density':'고밀도','boundary':'내부'}[r['selection']]]+[fmt(r[k],1) for k in ['normal_pct','unknown_pct','wrong_pct','duplicate_pct','reference_coverage_pct']] for r in divrows if r['condition'] in selected])+'''
**정확도와 정상 비율:** unknown에서도 목표 라벨을 맞힐 수 있으므로 두 비율은 다르다. 정확도 개선만으로 분류기 신뢰도까지 동일하게 개선됐다고 주장하지 않는다.

**관찰된 변화:** CIFAR 확산의 참조 커버리지는 무작위 24.20%에서 고밀도 6.81%, 내부 선택 10.66%로 감소했다. 흐름도 24.58%에서 7.01%, 10.89%로 감소했다. 따라서 내부 선택의 정확도 개선도 참조 표본의 더 좁은 영역에 집중되는 변화와 함께 나타났다.

**중복률:** 선택된 uint8 이미지가 바이트 단위로 완전히 같은 비율이다. 0%라도 시각적으로 매우 유사한 표본이 많을 수 있다.

**참조 커버리지:** 선택 결과의 같은 클래스 최근접 참조로 쓰인 실제 학습 표본의 고유 개수/1,000. 세 선택법 모두 500장이라 표본 수는 같다. 선택으로 커버리지가 줄어들면 일부 참조 주변에 집중됐음을 시사하지만, 이 지표만으로 의미적 다양성을 완전히 평가할 수 없다. 전체 42행은 data/selection_diversity.csv에 제공한다.
''','compact')
page('11. 종합 결론과 한계','''## 확인된 결과

1. 잠재공간의 학습시간·생성시간 이득은 별개이며 데이터와 표현에 따라 달랐다.
2. 기존 Q1/Q5 분석은 위치와 실패의 연관성을 보였다. 이는 극단적인 표본 선택의 보편적 성공을 보장하지 않았다.
3. 같은 계산 예산의 후보 선택에서 고밀도는 MNIST에서 개선됐지만 CIFAR에서 악화됐다.
4. 목표 클래스와 다른 클래스의 상대적 분리를 이용한 내부 선택은 이번 대상 조건에서 더 일관적인 정확도 개선을 보였다.

## 해석의 범위

- 결과는 고정된 분류기의 정답률이다. 사람의 시각적 품질 판단, 독립 분류기, FID·다양성 평가와 동일하지 않다.
- 실제 참조 클래스당 100개, 유클리드 거리, 기존 latent 정규화, 5-NN에 의존한다. 거리 척도나 참조 수를 바꾸면 순위가 달라질 수 있다.
- 표현공간·분류기는 고정했고 생성모델 학습 seed만 5개다. 표현공간 자체의 재학습 변동성은 포함하지 않는다.
- 후속 선택 실험은 목표 도달 공간에 한정된 정책 평가다. 실패 공간 전체에 일반화하지 않는다. Fashion은 4/5 성공의 보조 결과다.
- 시간은 과거 학습 실측값과 새 생성 실측값의 합이다. 날짜·장비 부하가 다를 수 있으며 전체 연속 wall-clock 비용을 재측정한 실험이 아니다.
- 생성시간은 batch 100·100 NFE·공유 RTX A6000 조건이다. 전처리·모델 로드·평가·파일 저장 비용은 포함하지 않는다.
- 후보 수와 선택 비율이 조건마다 다르다. 매우 낮은 선택 비율은 생성분포의 일부만 남겨 정확도를 높일 수 있다.

## 다음 검증

선택 비율을 고정한 정확도·다양성 곡선, 참조 표본 수와 거리 기준의 민감도, 독립 분류기·시각적 평가, 동일 환경에서 재학습부터 시작하는 총시간 실험을 수행하면 원인과 일반화 범위를 더 분명히 할 수 있다.
''')
# Latest image-feature diversity audit and density-tail diagnosis.
DREPORT=B/'reports/20261027_interior_diversity'
diversity=csvread(DREPORT/'condition_metrics.csv');dv={(r['condition'],r['strategy']):r for r in diversity}
for src in DREPORT.glob('*.csv'):shutil.copy2(src,DATA/('image_diversity_'+src.name))
for src in (B/'reports/20261027_density').glob('*.csv'):shutil.copy2(src,DATA/('density_audit_'+src.name))
shutil.copy2(DREPORT/'assets/diversity_comparison.png',A/'image_diversity.png')
shutil.copy2(B/'reports/20261027_density/assets/selection_fraction_accuracy.png',A/'density_tail_accuracy.png')
page('12. 밀도 끝부분 재분석 — CIFAR가 달라진 이유',pic('density_tail_accuracy.png','같은 후보의 고밀도 상위 비율을 바꾼 사후 진단. 선은 seed 평균, 음영은 seed 간 SD. 비교 표본 수는 비율에 따라 달라진다.')+'''CIFAR AE 4×16² 확산의 정확도는 전체 89.36%, 고밀도 상위 20% 90.33%, 1% 87.25%, 0.1% 81.99%였다. 흐름은 각각 89.30%, 90.21%, 85.94%, 80.56%였다. 넓은 밀집 구간과 극단적인 꼬리만 선택하는 것은 다른 결과를 낳았다.

실제 CIFAR 테스트에서도 현재 5-NN 거리 기준으로 71.1%는 다른 클래스에 더 가까웠다. 따라서 이 비율만으로 생성 실패의 원인을 단정하지 않는다. 거리 척도·참조 수·디코더 특성을 구분하는 추가 검증이 필요하다.

이 선택률 곡선은 기존 후보의 사후 진단이며 최적 비율을 새로 골라 확증적 성능으로 제시한 실험이 아니다. 원자료는 data/density_audit_*.csv에 포함했다.
''')
page('13. 점수 기준 내부 선택과 이미지 다양성','''**선택 점수 = d_same / (d_same + d_other)**가 작은 순서로 클래스당 50장씩 선택한다. 두 거리는 원래 latent에서 실제 학습 참조 5-NN으로 계산한다. 정답·신뢰도를 선택에 사용하지 않는다.

반면 **특징 퍼짐은 선택된 생성 이미지**를 고정 평가 분류기의 512차원 특징으로 바꾼 뒤 계산한다. 이미지별 L2 정규화 후 같은 클래스 50장의 1,225쌍 평균 유클리드 거리를 사용한다. 선택 공간과 다양성 평가 공간을 구분한다.

아래 ‘퍼짐 유지율’은 내부 선택 / 무작위 선택 ×100이며, **같은 후보에서 각각 선택한 500장**의 비교다.
'''+table(['조건','픽셀 정확도 %','내부 정확도 %','퍼짐 유지율 %','가까운 이웃 %: 무작위→내부'],[[name(c),fmt(dv[c,'pixel']['accuracy_pct']),fmt(dv[c,'boundary']['accuracy_pct']),fmt(100*float(dv[c,'boundary']['pair_distance_ratio'])/float(dv[c,'random']['pair_distance_ratio']),1),fmt(dv[c,'random']['near_duplicate_pct'],1)+' → '+fmt(dv[c,'boundary']['near_duplicate_pct'],1)] for c in conds])+'''
실제 테스트 이미지로 클래스별 참조 100개와 겹치지 않는 50장 보정 집합 3개를 고정했다. 가까운 이웃 비율은 보정 집합의 최근접 특징 거리 하위 5% 임계보다 가까운 표본의 비율이다. 실제 복제 이미지 비율이 아니다.

294회 저장 결과에서 픽셀·무작위·고밀도·내부의 총 702개 500장 집합을 재평가했고 기존 예측과 불일치는 0개였다. 후보를 새로 만들거나 재학습하지 않았다. 추가 다양성 평가는 사후 비용으로 기존 생성·선택 시간 예산에는 넣지 않았다.
''')
page('13-1. 다양성의 변화와 해석',pic('image_diversity.png','픽셀·무작위·고밀도·내부 선택의 이미지 특징 다양성. M=MNIST UMAP, F=Fashion AE1×16², C=CIFAR AE4×16²; D=확산, F=흐름.')+table(['대표 조건','정답만 퍼짐¹: 무작위→내부','특징 참조 커버리지 %: 무작위→내부','완전 중복 %'],[[name(c),fmt(dv[c,'random']['correct_pair_distance_ratio'],3)+' → '+fmt(dv[c,'boundary']['correct_pair_distance_ratio'],3),fmt(dv[c,'random']['real_feature_coverage_pct'],1)+' → '+fmt(dv[c,'boundary']['real_feature_coverage_pct'],1),fmt(dv[c,'boundary']['exact_duplicate_pct'],1)] for c in selected])+'''
¹ 정답 표본만의 클래스 내 쌍 거리 / 실제 보정 집합 평균 거리. 정답 표본 수는 조건별로 다르다. 정답 표본에서도 퍼짐이 감소해, 전체 퍼짐 감소가 오분류 제거만의 효과라고 단정하기 어렵다.

**확인한 교환관계:** 14조건 모두 유효 학습 seed별 내부 선택 정확도가 무작위·픽셀보다 높았다. 동시에 14조건 평균 특징 퍼짐은 줄고 가까운 이웃 비율은 늘었다. 완전 중복률은 0%였지만 특징 분포는 좁아졌다.

**주의:** 이 특징은 정확도에 사용한 동일 분류기에서 나왔다. 독립 분류기·사람 판단·LPIPS/FID 검증은 아니다. 오분류·노이즈도 퍼짐을 키울 수 있으므로 퍼짐이 클수록 무조건 좋은 것은 아니다. 기존 latent 참조 커버리지와 새로운 이미지 특징 참조 커버리지는 공간·참조가 달라 수치를 직접 비교하지 않는다.

따라서 현재 결론은 ‘정확도와 다양성을 모두 개선했다’가 아니라 **‘내부 선택으로 정확도는 개선됐고 특징 다양성 손실이 함께 나타났다’**다.
''')

main_count=len(pages)
page('부록 A. 원자료와 재현 경로','''모든 집계는 저장된 원자료에서 계산했으며 이번 보고서를 위해 모델을 새로 학습하거나 새로운 이미지를 샘플링하지 않았다.

- `data/tta_all_runs.csv`: 학습 230회 전체 실행.
- `data/generation_timing_summary.csv`, `generation_timing_repeats.csv`: 생성시간 46조건·138회.
- `data/boundary_5seed_summary.csv`: 이전 밀도·경계 80행. `boundary_seed_results.csv`에는 200모델×2축의 seed별 400행을 제공한다.
- `data/repeat_results.csv`, `seed_results.csv`, `condition_summary.csv`: 동일 예산 선택의 반복·seed·조건 집계.
- `data/candidate_counts_and_budget.csv`: 실제 후보 수·선택률·시간 사용량.
- `data/class_repeat_results.csv`: 전체 조건·클래스별 정답률.
- `data/selection_diversity.csv`: 정상/unknown/오분류·중복률·참조 커버리지.
- `data/gallery_selection.csv`: 보고서 이미지 560개 타일의 원본 인덱스·판정·신뢰도.
- `data/equal_budget_protocol.json`: 실행 전에 고정한 예산·선택 규칙.

원본 동일 예산 JSON/NPZ는 `Latent_Generalization/results/equal_budget_20261022`에 있다. 300기록 중 픽셀 90회와 latent 204회가 정상 완료됐고, Fashion 기존 미도달 6회는 생성하지 않았다. 정상 latent 204회에서 시간 예산 준수와 클래스 균형, 점수 정렬 및 정확도를 검증했다.

별도 ZIP은 MD의 상대 경로 이미지, CSV, 실행·분석 코드를 함께 포함한다. 코드를 실행하려면 기존 프로젝트의 gm 모듈·모델 체크포인트·데이터와 Python 환경이 필요하며, ZIP 자체가 모델 가중치까지 포함하는 독립 실행 패키지는 아니다. 코드 미포함판과 포함판의 본문·결과·이미지는 동일하다. 코드 포함판에만 소스 부록을 추가한다.
''')
for seed in range(5):
 rows=[r for r in tta if f'_seed{seed}_' in r['run']]
 page(f'부록 B. 학습 seed {seed} — 전체 학습 결과',table(['조건','상태','학습 분','평가 분','종료 정확도 %'],[[name(cond(r)),'도달' if r['status']=='reached' else '미도달',fmt(float(r['train_seconds'])/60),fmt(float(r['eval_seconds'])/60),fmt(100*float(r['accuracy']))] for r in rows]),'compact')
 page(f'부록 C. 학습 seed {seed} — 선택 실험',table(['조건','선택','후보 평균','정확도 %','전체 대비','무작위 대비','픽셀 대비'],[[name(r['condition']),'고밀도' if r['selection']=='density' else '내부',fmt(r['n_candidates'],0)]+[fmt(r[k]) for k in ['accuracy_pct','vs_all_pp','vs_random_pp','vs_pixel_pp']] for r in seeds if int(r['seed'])==seed])+ '\n각 행은 생성 3회 평균. 차이 단위는 %p. 미도달 Fashion seed는 아래 표에 포함되지 않으며 미도달 기록으로 유지한다.\n','compact')
for c in conds:
 page('부록 D. 클래스별 정확도 — '+name(c),table(['클래스','픽셀','전체 후보','무작위','고밀도','내부'],[[cnames[c.split('_')[0]][k]]+[fmt(classavg(c,key,k)) for key in ['pixel','all','random','density','boundary']] for k in range(10)])+'\n단위 %. 생성 반복·학습 seed 평균. Fashion은 목표 도달한 4개 seed만 포함한 보조 결과다.\n')
 page('부록 E. 클래스별 생성물 — '+name(c),pic(c+'.png','학습 seed 4·생성 반복 0. 왼쪽부터 픽셀·무작위 latent·고밀도 latent·클래스 내부 latent. 초록=정상, 노랑=unknown, 빨강=오분류. T=목표, P=예측, #=원본 인덱스.'),'gallery')
for seed in range(5):
 dr=csvread(DREPORT/'seed_metrics.csv');dd={(r['condition'],r['strategy']):r for r in dr if int(r['seed'])==seed}
 page(f'부록 F. seed {seed} — 이미지 다양성',table(['조건','내부 정확도 %','퍼짐 유지율 %','가까운 이웃 %','특징 커버리지 %'],[[name(c),fmt(dd[c,'boundary']['accuracy_pct']),fmt(100*float(dd[c,'boundary']['pair_distance_ratio'])/float(dd[c,'random']['pair_distance_ratio']),1),fmt(dd[c,'boundary']['near_duplicate_pct'],1),fmt(dd[c,'boundary']['real_feature_coverage_pct'],1)] for c in conds if (c,'boundary') in dd])+ '\n생성 3회 평균. 퍼짐 유지율의 분모는 동일 seed·후보의 무작위 500장이다. 나머지 열은 내부 선택 500장의 지표다. Fashion 미도달 seed는 포함하지 않았다.\n')

md='\n\n---\n\n'.join('# '+title+'\n\n'+body for title,body,kind in pages)
(O/'통합실험보고서_코드없음.md').write_text(md)
convert=mistune.create_markdown(plugins=['table'])
body=''.join(f'<section class="{kind}">{convert("# "+title+chr(10)+chr(10)+text)}</section>' for title,text,kind in pages)
css='''@page{size:A4;margin:13mm 12mm 15mm;@bottom-right{content:counter(page);font-size:8pt;color:#597482}@bottom-left{content:"SCLAB · 통합 실험 보고서 · 2026-10-27";font-size:8pt;color:#597482}}body{font-family:"Noto Sans CJK KR",sans-serif;font-size:9pt;line-height:1.5;color:#243746}section{break-before:page}section:first-child{break-before:auto}h1{font-size:18pt;line-height:1.3;color:#12627a;margin:0 0 12pt}h2{font-size:12pt;color:#12627a;margin:12pt 0 6pt;break-after:avoid}p{margin:6pt 0}table{width:100%;border-collapse:collapse;font-size:8pt;line-height:1.3;margin:8pt 0}td,th{padding:4pt 3pt;border-bottom:.4pt solid #d5e1e7;text-align:left}th{background:#e7f0f3;color:#13556b}tr:nth-child(even){background:#f5f8fa}tr{break-inside:avoid}img{max-width:100%;max-height:125mm;display:block;margin:auto}.compact table{font-size:6.8pt;line-height:1.16}.compact td,.compact th{padding:2.2pt 2pt}.compact h1{font-size:16pt}.gallery img{height:226mm;max-height:226mm;max-width:100%}.gallery p{font-size:8pt}.gallery h1{font-size:15pt}pre{font-family:"DejaVu Sans Mono",monospace;font-size:6.5pt;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.3}li{margin:4pt 0}'''
codefiles=['online_tta.py','latent_distribution.py','latent_boundary.py','latent_boundary_five_seeds.py','benchmark_generation.py','report_generation_timing.py','equal_budget_selection.py','summarize_equal_budget.py','interior_diversity.py','report_interior_diversity.py']
codeblocks=[]
for f in codefiles:
 src=B/'scripts'/f;shutil.copy2(src,SRC/f);codeblocks.append((f,src.read_text()))
density_source=B/'reports/20261027_density/analyze_density.py';shutil.copy2(density_source,SRC/density_source.name);codeblocks.append((density_source.name,density_source.read_text()))
shutil.copy2(Path(__file__),SRC/Path(__file__).name);codeblocks.append((Path(__file__).name,Path(__file__).read_text()))
cmd=md+'\n\n---\n\n# 부록 G. 실행·분석 코드\n\n'+''.join('## '+n+'\n\n```python\n'+s+'\n```\n\n' for n,s in codeblocks)
(O/'통합실험보고서_코드있음.md').write_text(cmd)
codehtml=''.join('<section><h1>코드 부록 · '+html.escape(n)+'</h1><pre>'+html.escape(s)+'</pre></section>' for n,s in codeblocks)
for tag,contents in [('코드없음',body),('코드있음',body+codehtml)]:
 doc='<html lang="ko"><meta charset="utf-8"><body>'+contents+'</body></html>'
 (O/f'통합실험보고서_{tag}.html').write_text(doc);pdf=O/f'통합실험보고서_{tag}.pdf';HTML(string=doc,base_url=str(O)).write_pdf(pdf,stylesheets=[CSS(string=css)]);reader=PdfReader(pdf)
 print(tag,'pages',len(reader.pages),'bytes',pdf.stat().st_size,flush=True)
 if tag=='코드없음':
  indices={}
  for i,p in enumerate(reader.pages):
   txt=p.extract_text()
   for key in ['3-1. 전체','7. 정확도','10. 정상','부록 E. 클래스별 생성물','부록 A. 원자료']:
    if key in txt:indices.setdefault(key,i+1)
  (O/'page_index.json').write_text(json.dumps(indices,ensure_ascii=False,indent=2));print(indices,flush=True)
assert cmd.startswith(md)
with zipfile.ZipFile(O/'통합실험보고서_전체묶음.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in O.rglob('*'):
  if p.is_file() and p.suffix in ['.md','.pdf','.png','.csv','.json','.py']:z.write(p,p.relative_to(O))
(O/'validation.json').write_text(json.dumps(dict(tta_runs=230,generation_conditions=46,generation_repeats=138,boundary_models=200,boundary_points=200000,equal_budget_records=300,valid_latent_trials=204,pixel_trials=90,training_target_failures=6,gallery_tiles=560,main_sections=main_count,selection_and_budget_audit='passed'),indent=2))
print('COMPLETE',flush=True)
