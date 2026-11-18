"""Separate MNIST/Fashion/CIFAR PDFs: frozen TTA metrics, originals, inference previews."""
import base64,hashlib,html,io,json,re,statistics,sys,zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from torchvision import datasets
from weasyprint import HTML

ROOT=Path(__file__).resolve().parents[2];B=ROOT/'Latent_Generalization'
OUT=B/'reports/20261116_dataset_comparisons';ASSETS=OUT/'assets'
sys.path.insert(0,str(ROOT/'Generate_Model'))
from gm.data import CLASS_NAMES

CSS='''
@page{size:A4;margin:16mm 16mm 17mm;@bottom-left{content:"Pixel·Latent 생성 실험 비교 | 2026-11-16";font-size:8pt;color:#64748b}@bottom-right{content:counter(page) " / " counter(pages);font-size:8pt;color:#64748b}}
body{font-family:"Noto Sans CJK KR",sans-serif;color:#18263c;font-size:10pt;line-height:1.6;margin:0}section{break-before:page}section:first-child{break-before:auto}h1{font-size:26pt;line-height:1.25;margin:4mm 0 5mm}h2{font-size:19pt;margin:0 0 4mm}h3{font-size:12pt;margin:4mm 0 2mm}p{margin:2mm 0 3mm}.eyebrow{font-size:9pt;font-weight:bold;color:#26689d;letter-spacing:1px}.box{background:#edf4fa;border-left:3px solid #2d6f9e;padding:3mm 4mm;margin:4mm 0}.warn{background:#fff6e7;border-color:#ba7c23}.caption,.small{font-size:8.5pt;color:#52647a}table{width:100%;border-collapse:collapse;font-size:8.5pt;margin:3mm 0}th,td{padding:1.8mm;border-bottom:1px solid #dce4ec;text-align:left;vertical-align:top}th{background:#eaf0f6}img{width:100%;height:auto;display:block;margin:2mm 0}.source{font-family:monospace;font-size:7.5pt;overflow-wrap:anywhere}.dense{font-size:9pt}.dense li{margin:3mm 0}.metrics{font-size:9pt}
'''
TITLE={'mnist':'MNIST','fashion':'Fashion-MNIST','cifar':'CIFAR-10'}

def dur(s):
 h,r=divmod(s,3600);m,s=divmod(r,60)
 return (f'{int(h)}시간 ' if h else '')+f'{int(m)}분 {s:04.1f}초'

def pc(x,n=2):return f'{100*x:.{n}f}%'

def space_label(key):
 if not key:return 'Pixel'
 m=re.fullmatch(r'lat(\d+)x(\d+)(kl)?',key)
 if m:return f'AE {m[1]}×{m[2]}×{m[2]}'+(' + KL' if m[3] else ' (KL 없음)')
 m=re.fullmatch(r'pca(\d+)x(\d+)',key)
 if m:return f'Patch PCA {m[1]}×{m[2]}×{m[2]}'
 if key.startswith('gpca'):return 'Global PCA '+key[4:]+'차원'
 if key.startswith('umap'):return 'UMAP '+key[4:]+'차원'
 raise ValueError(key)

def key_of(row):
 condition=re.sub(r'_seed\d+_online$','',row['run'])
 return condition.split('-',1)[1] if '-' in condition else ''

def picture(arr,labels):
 font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',12)
 canvas=Image.new('RGB',(1280,280),'white');d=ImageDraw.Draw(canvas)
 for i,(a,c) in enumerate(zip(arr,labels)):
  if a.ndim==3:a=a.transpose(1,2,0)
  if a.ndim==3 and a.shape[2]==1:a=a[:,:,0]
  tile=Image.fromarray(a).convert('RGB').resize((128,128),Image.Resampling.NEAREST)
  x=(i%10)*128;y=(i//10)*140
  canvas.paste(tile,(x,y+12));d.text((x+2,y-2),str(c),font=font,fill='#24334c')
 stream=io.BytesIO();canvas.save(stream,format='PNG')
 return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()

allrows=[json.loads(p.read_text()) for p in sorted((B/'results/online_tta_5seed').glob('*.done.json'))]
assert len(allrows)==230
expected={}
for ds in TITLE:
 print('BUILD',ds,flush=True)
 rows=[r for r in allrows if r['dataset']==ds]
 seed0=[r for r in rows if '_seed0_' in r['run']]
 keys=sorted(set(key_of(r) for r in rows),key=lambda k:(bool(k),not k.startswith('lat'),k))
 by={(key_of(r),r['method']):r for r in seed0}
 clfpath=ROOT/'Generate_Model/checkpoints'/f'clf_{ds}.pt'
 clf=torch.load(clfpath,map_location='cpu',weights_only=False)
 baseline=float(clf['test_acc']);target=baseline*.95
 assert all(abs(r['target']-target)<1e-9 for r in rows)
 ctor={'mnist':datasets.MNIST,'fashion':datasets.FashionMNIST,'cifar':datasets.CIFAR10}[ds]
 data=ctor(str(ROOT/'data'),train=True,download=False)
 raw=np.asarray(data.data);ys=np.asarray(data.targets)
 if ds=='cifar':raw=raw.transpose(0,3,1,2)
 else:raw=raw[:,None]
 indices=[int(np.flatnonzero(ys==c)[i]) for i in range(2) for c in range(10)]
 chosen=raw[indices];inputs=np.pad(chosen,((0,0),(0,0),(2,2),(2,2))) if ds!='cifar' else chosen
 names=CLASS_NAMES[ds]*2
 source=picture(chosen,names);inp=picture(inputs,names)
 pages=[]
 intro='원본 28×28 흑백 이미지에 테두리 2픽셀을 추가해 32×32로 학습했습니다.' if ds!='cifar' else '원본과 학습 입력 모두 32×32 RGB 이미지입니다.'
 pages.append(f'''<section><div class="eyebrow">EXPERIMENT REPORT · 2026-11-16</div><h1>{TITLE[ds]}<br>Pixel·Latent 생성 실험 비교</h1>
<p>기존 최종 온라인 목표 도달 시간(TTA) 실험을 정리했습니다. 원본 이미지와 CNN 기준, 모든 공간 조건의 학습 시간·정확도, seed 0 생성 결과를 포함합니다.</p>
<div class="box"><b>원본 CNN 정확도 {pc(baseline)} → 목표 {pc(target,4)}</b><br>목표 = 실제 test 이미지 분류 정확도 × 0.95<br>{pc(baseline,4)} × 0.95 = {pc(target,4)}. 절대 정확도 95%가 아닙니다.</div>
<h3>원본 데이터 예시</h3><img src="{source}"><p class="caption">학습 데이터에서 클래스별 첫 2장씩 선택했습니다. 위 이미지는 원본 CNN 정확도를 계산한 test 표본과는 별개입니다.</p>
<h3>실제 모델 입력</h3><img src="{inp}"><p>{intro} 표시를 위해 최근접 보간으로 확대했으며 고해상도 이미지로 복원한 것이 아닙니다.</p>
<p class="small">분류기: 고정 ResNet-9. 원본 정확도는 test 10,000장 기준입니다. train은 {len(ys):,}장입니다. Imagenette 보고서의 validation 기준과 분할 방식이 다릅니다.</p>
<p class="small">보고서 범위: {len(seed0)}개 조건 × 학습 seed 0–4 = {len(rows)}개 완료 기록. 생성 그림은 seed 0의 동일 종료 체크포인트에서 새로 추론한 예시입니다. 기존 학습·평가 기록은 변경하지 않았습니다.</p></section>''')
 table=''
 for key in keys:
  for method in ['diffusion','flow']:
   r=by[key,method]
   table+=f'<tr><td>{space_label(key)}</td><td>{method.title()}</td><td>{r["step"]:,}</td><td>{dur(r["train_seconds"])}</td><td>{pc(r["accuracy"])}</td><td>{"도달" if r["status"]=="reached" else "시간 내 미도달"}</td></tr>'
 pages.append(f'''<section><div class="eyebrow">01 · SEED 0 RESULTS</div><h2>생성 결과와 대응하는 정확도·시간</h2><p>다음 생성 이미지와 같은 학습 seed 0 및 종료 체크포인트의 기록입니다. 목표는 <b>{pc(target,4)}</b>입니다.</p>
<table><tr><th>공간</th><th>방법</th><th>종료 step</th><th>누적 학습 시간</th><th>CNN accuracy</th><th>판정</th></tr>{table}</table>
<div class="box">모든 accuracy는 기존 <b>생성 이미지 10,000장</b> 평가에서 지정 클래스를 CNN이 맞힌 비율입니다. 뒤에 실은 예시 20장만의 정확도가 아닙니다.</div>
<p>학습 시간은 학습 단계의 누적 시간이며 평가·저장·표현공간 준비 비용을 제외합니다. 미도달 실행의 시간은 상한까지 사용한 시간이며 목표 도달시간으로 해석하면 안 됩니다.</p>
<p class="small">MNIST/Fashion은 1,000 step, CIFAR는 5,000 step마다 평가했습니다. 최초 관측 도달 시 종료하며, 실제 임계 통과 시각은 평가 간격 사이에 있을 수 있습니다. 잠재공간은 같은 학습 seed의 Pixel Diffusion·Flow 도달 시간 중 큰 값을 공통 상한으로 사용했습니다.</p></section>''')
 table=''
 aggregate=[]
 for key in keys:
  for method in ['diffusion','flow']:
   group=[r for r in rows if key_of(r)==key and r['method']==method]
   assert len(group)==5
   hits=[r for r in group if r['status']=='reached']
   acc=[100*r['accuracy'] for r in group];time=[r['train_seconds']/60 for r in hits]
   tm=(f'{statistics.mean(time):.2f} ± {statistics.stdev(time):.2f}' if len(time)>1 else f'{time[0]:.2f} (1회)' if time else '—')
   table+=f'<tr><td>{space_label(key)}</td><td>{method.title()}</td><td>{len(hits)}/5</td><td>{tm}</td><td>{statistics.mean(acc):.2f} ± {statistics.stdev(acc):.2f}</td></tr>'
   aggregate.append(dict(space=key,method=method,n=5,reached=len(hits),hit_minutes=time,final_accuracy_percent=acc))
 pages.append(f'''<section><div class="eyebrow">02 · FIVE TRAINING SEEDS</div><h2>5개 학습 seed 반복 결과</h2><table><tr><th>공간</th><th>방법</th><th>도달 횟수</th><th>도달 시간 평균 ± SD<br>(분, 성공 실행만)</th><th>종료 정확도 평균 ± SD<br>(%, 전체 5회)</th></tr>{table}</table>
<div class="box warn">도달 시간은 <b>성공한 실행만의 조건부 평균</b>입니다. 실패를 0이나 도달 시간으로 바꾸지 않았습니다. 도달 횟수와 함께 읽어야 하며, 1회 성공이면 SD를 계산하지 않았습니다.</div>
<p class="small">SD는 표본 표준편차(ddof=1)이며 신뢰구간이 아닙니다. 종료 정확도는 성공·미도달을 모두 포함하지만 종료 시간은 실행마다 다릅니다. 따라서 동일 시간 예산에서의 정확도 비교 표는 아닙니다.</p>
<p class="small">표현공간 캐시와 분류기는 고정한 채 생성모델 학습 seed를 0–4로 바꾼 실험입니다. 표현학습의 변동성까지 포함한 5회 반복은 아닙니다.</p></section>''')
 evidence=[]
 for key in keys:
  panels=''
  for method in ['diffusion','flow']:
   r=by[key,method];name=r['run']
   preview=torch.load(ASSETS/(name+'.pt'),map_location='cpu',weights_only=False)
   meta=json.loads((ASSETS/(name+'.json')).read_text())
   assert meta['step']==r['step']
   assert preview['images'].shape[0]==20 and preview['labels'].tolist()==list(range(10))*2
   image=picture(preview['images'].numpy(),names)
   panels+=f'''<h3>{method.title()} · {"목표 도달" if r['status']=='reached' else "시간 상한 내 미도달"}</h3>
<table class="metrics"><tr><th>종료 step</th><th>학습 시간</th><th>CNN 정확도 (10,000장)</th><th>목표</th></tr><tr><td>{r['step']:,}</td><td>{dur(r['train_seconds'])}</td><td><b>{pc(r['accuracy'])}</b></td><td>{pc(target,4)}</td></tr></table>
<img src="{image}"><p class="caption">표현공간 준비 비용 기록: {dur(r['prep_seconds'])}. 학습 시간과 별도입니다.</p>'''
   evidence.append(dict(record=r,preview=meta))
  pages.append(f'''<section><div class="eyebrow">GENERATED RESULTS · TRAINING SEED 0</div><h2>{space_label(key)} 생성 결과</h2>
<p class="caption">방법별 클래스당 2장, 총 20장입니다. 같은 종류의 이미지만 선별하지 않았습니다. 각 행은 클래스 0–9 순서입니다.</p>{panels}
<div class="box"><b>그림과 수치의 연결:</b> 그림은 해당 종료 체크포인트에서 NFE=100, CFG=1, 생성 seed=0, 배치 20으로 새로 추론했습니다. 기존 10,000장 평가의 배치 500과 달라 동일 표본을 재현한 것은 아닙니다. 학습 가중치와 샘플러 조건은 같습니다.</div>
<p class="small">Diffusion: DDPM / Flow: Euler-SDE, churn=0.760. CNN 정확도는 지정 클래스 일치율이며 육안 품질이나 다양성을 직접 측정한 수치가 아닙니다.</p></section>''')
 conclusions={'mnist':'AE와 UMAP은 두 방법 모두 5/5회 목표에 도달했습니다. Patch PCA는 두 방법 모두 시간 상한 내 미도달했습니다.',
 'fashion':'AE 1×16×16 + KL은 두 방법 각각 4/5회 도달했습니다. AE 4×8×8 + KL의 Diffusion은 1/5회 도달했고, 다른 잠재 조건은 모두 미도달했습니다. 안정적인 학습시간 이득이 확인됐다고 단정하기 어렵습니다.',
 'cifar':'AE 4×16×16 + KL은 두 방법 모두 5/5회 목표에 도달했습니다. 다른 잠재 조건은 모두 시간 상한 내 미도달했습니다. 압축 정도와 표현공간 선택에 따라 결과가 크게 달랐습니다.'}
 pages.append(f'''<section class="dense"><div class="eyebrow">INTERPRETATION & SOURCES</div><h2>해석 범위와 근거</h2><p>{conclusions[ds]}</p>
<ul><li>현재 보고서는 기존 32×32 입력 실험의 결과를 정리합니다. Imagenette 256×256 실험과 해상도·분류기·시간 상한 규칙이 다르므로 수치를 동일 조건처럼 직접 비교하지 않습니다.</li>
<li>목표 통과는 CNN 조건 일치율의 목표 달성입니다. 생성 이미지의 자연스러움, 다양성, 학습 이미지 암기 여부는 별도의 평가가 필요합니다.</li>
<li>학습 seed 0 이미지는 전체 반복 결과의 한 실행입니다. 5개 학습 seed의 도달 횟수·시간 변동성을 함께 제시하여 좋은 실행만 선택하는 해석을 피했습니다.</li>
<li>새 생성 예시는 추론만 수행했습니다. 보고서 작성 중 모델을 다시 학습하거나 기존 평가 accuracy와 시간을 변경하지 않았습니다.</li>
<li>AE·PCA·UMAP 준비 비용은 캐시에 기록된 비용입니다. 이번 보고서를 만드는 데 새로 지출한 비용이나 전체 벽시계 시간으로 합산하지 않습니다.</li></ul>
<h3>실험 설정</h3><p>학습 배치 128, AdamW, EMA, 고정 평가 NFE=100 및 CFG=1. 세부 backbone·정밀도·모델 수·표현공간 설정은 첨부 evidence JSON의 체크포인트 cfg에 보존했습니다. 고차원 공간은 UNet, 평평한 공간은 체크포인트에 지정된 backbone을 복원했습니다.</p>
<h3>원자료</h3><p class="source">Generate_Model/checkpoints/clf_{ds}.pt<br>Latent_Generalization/results/online_tta_5seed/{ds}_*.done.json<br>Latent_Generalization/checkpoints/online_tta_20261010/{ds}_*_seed0_online_latest.pt<br>Latent_Generalization/scripts/online_tta.py<br>Generate_Model/gm/data.py · gm/classifier.py · gm/sampling.py</p>
<p>데이터셋별 evidence JSON에 전체 실행 기록, 생성 그림의 체크포인트 SHA-256, 예시 선택 인덱스를 저장했습니다. HTML에는 이미지를 포함해 단독 열람할 수 있습니다.</p></section>''')
 doc='<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>'+TITLE[ds]+' Pixel·Latent 비교</title><style>'+CSS+'</style></head><body>'+''.join(pages)+'</body></html>'
 stem=OUT/(TITLE[ds]+'_Pixel_Latent_보고서')
 stem.with_suffix('.html').write_text(doc)
 HTML(string=doc,base_url=str(OUT)).write_pdf(stem.with_suffix('.pdf'))
 evidence_obj=dict(dataset=ds,baseline=baseline,target=target,rows=rows,aggregate=aggregate,previews=evidence,
     original_train_indices=indices,class_names=CLASS_NAMES[ds],expected_pages=len(pages),
     classifier_sha256=hashlib.sha256(clfpath.read_bytes()).hexdigest(),
     source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (B/'results/online_tta_5seed').glob(ds+'*.done.json')})
 (OUT/(ds+'_evidence.json')).write_text(json.dumps(evidence_obj,ensure_ascii=False,indent=2))
 expected[ds]=len(pages)
 print('DONE',stem,'pages',len(pages),flush=True)
(OUT/'expected_pages.json').write_text(json.dumps(expected))
with zipfile.ZipFile(OUT/'MNIST_Fashion_CIFAR_보고서_묶음.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(OUT.iterdir()):
  if p.suffix in ['.pdf','.html'] or p.name.endswith('_evidence.json'):z.write(p,p.name)
