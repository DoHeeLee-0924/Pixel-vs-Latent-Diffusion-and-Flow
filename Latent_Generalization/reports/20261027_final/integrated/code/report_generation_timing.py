import csv,json,re,statistics as st
from pathlib import Path
from collections import defaultdict
import mistune
from weasyprint import HTML,CSS
from pypdf import PdfReader
B=Path(__file__).resolve().parents[1];R=B/'results/generation_timing_20261022';O=B/'reports/20261022';O.mkdir(exist_ok=True)
files=sorted(R.glob('*_online.json'));assert len(files)==46,len(files)
tta=list(csv.DictReader((B/'reports/20261020/tta_all_runs.csv').open()));summ=[];raw=[]
for p in files:
 d=json.loads(p.read_text());ms=d['measurements'];assert len(ms)==3
 c=re.sub('_seed0_online$','',d['run']);tr=[t for t in tta if re.sub(r'_seed\d+_online$','',t['run'])==c];assert len(tr)==5
 r=dict(condition=c,dataset=d['dataset'],method=d['method'],space=d['space'],train_seed=0,nfe=100,batch=100,repeats=3)
 for key in ['sample','decode','return','total']:
  vals=[m[key+'_seconds']*10 for m in ms];r[key+'_sec_per_1000_mean']=st.mean(vals);r[key+'_sec_per_1000_sd']=st.stdev(vals)
 r['images_per_second']=1000/r['total_sec_per_1000_mean'];r['repeat_cv_pct']=100*r['total_sec_per_1000_sd']/r['total_sec_per_1000_mean']
 r['seed0_tta_accuracy_pct']=100*float(next(t['accuracy'] for t in tr if '_seed0_' in t['run']));r['tta_reached_of5']=sum(t['status']!='time_limit' for t in tr)
 for m in ms:
  assert m['stats']['nfe']==100
  assert abs(m['total_seconds']-sum(m[k+'_seconds'] for k in ['sample','decode','return']))<1e-7
  raw.append(dict(condition=c,repeat=m['repeat'],**{k:m[k] for k in ['sample_seconds','decode_seconds','return_seconds','total_seconds','gpu_before','gpu_after']}))
 summ.append(r)
by={r['condition']:r for r in summ}
for r in summ:
 pixel=by[r['dataset']+'_'+r['method']];r['pixel_time_ratio']=r['total_sec_per_1000_mean']/pixel['total_sec_per_1000_mean'];r['speedup_vs_pixel']=1/r['pixel_time_ratio']
for name,records in [('generation_timing_summary.csv',summ),('generation_timing_repeats.csv',raw)]:
 with (O/name).open('w') as f:w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
labels={'':'픽셀','lat1x16kl':'AE1×16² KL','lat2x8':'AE2×8²','lat2x8kl':'AE2×8² KL','lat4x8kl':'AE4×8² KL','pca2x8':'패치PCA2×8²','umap32':'UMAP32','gpca1024':'전역PCA1024','lat12x8kl':'AE12×8² KL','lat16x8kl':'AE16×8² KL','lat1x32kl':'AE1×32² KL','lat3x16kl':'AE3×16² KL','lat4x16kl':'AE4×16² KL','pca4x8':'패치PCA4×8²'}
def lab(r):return [{'mnist':'MNIST','fashion':'Fashion','cifar':'CIFAR'}[r['dataset']],labels[r['condition'].partition('-')[2]],'확산' if r['method']=='diffusion' else '흐름']
def table(h,rows):return '| '+' | '.join(h)+' |\n|'+'|'.join(['---']*len(h))+'|\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)
selected=[]
for ds,space in [('mnist','umap32'),('fashion','lat1x16kl'),('cifar','lat4x16kl')]:
 for method in ['diffusion','flow']:
  r=by[ds+'_'+method+'-'+space];p=by[ds+'_'+method]
  selected.append(lab(r)+[f"{p['total_sec_per_1000_mean']:.2f}",f"{r['total_sec_per_1000_mean']:.2f} ± {r['total_sec_per_1000_sd']:.2f}",f"{r['speedup_vs_pixel']:.2f}배",f"{r['tta_reached_of5']}/5"])
first='''# 생성시간 측정 결과

**2026-10-22 · 46개 전체 조건 · 학습 seed 0 · 조건당 3회 반복**

## 학습시간과 별도로 측정한 생성 비용

아래 시간은 **샘플링 + 이미지 디코딩 + uint8 변환 및 CPU 반환**을 포함한다. 모델 로드·표현공간 준비·분류기 평가·파일 저장은 제외했다. 100장 배치의 실측값을 1,000장당 초로 환산했다. 단일 이미지 요청 지연시간과는 다르다.

## 대표 공간과 픽셀 비교

'''+table(['데이터','공간','방법','픽셀 초/천장','잠재 초/천장 ± SD','속도비','TTA 도달'],selected)+'''
**속도비 = 픽셀 생성시간 ÷ 잠재 생성시간.** 1보다 크면 잠재가 빠르다. ±는 동일 체크포인트 3회 측정의 표본 표준편차이며, 학습 seed 간 변동성이 아니다. TTA 도달은 기존 5개 학습 seed의 목표 도달 횟수다.

## 측정 조건과 해석 범위

- 동일 NVIDIA RTX A6000(GPU 1), 배치 100장, 클래스 균등 배치, 100 step / 100 NFE, guidance=1.
- 확산: DDPM, eta=1. 흐름: Euler SDE, churn=0.760. 기존 TTA 평가와 동일한 샘플러 설정이다.
- seed 0 EMA 체크포인트를 사용하고 조건마다 100장 워밍업 후 생성 난수 seed 20261022~20261024로 3회 반복했다. 조건 순서는 고정 난수로 섞었다.
- GPU 동기화 후 벽시계 시간 측정. 샘플링·디코딩·CPU 반환을 구분하기 위한 동기화 비용이 포함된다. 모델은 FP32, 기존 cuda_setup의 TF32 허용 설정을 따른다.
- 공유 GPU에서 측정했으므로 다른 작업·클록 변동의 영향을 완전히 배제하지 못한다. GPU 상태와 반복별 원시 시간을 CSV에 남겼다.
- 빨리 생성해도 목표 정확도에 도달하지 못한 공간이 있다. 속도와 정확도를 함께 판단해야 하며, 동일 품질을 보장한 최적 속도 비교는 아니다.

다음 표는 모든 조건의 생성비용을 분해한다. 종료 정확도는 기존 seed 0 TTA 평가의 10,000장 결과이며 이번 속도 측정 표본을 재분류한 값이 아니다.
'''
allrows=[]
for ds in ['mnist','fashion','cifar']:
 for method in ['diffusion','flow']:
  for r in summ:
   if r['dataset']!=ds or r['method']!=method:continue
   allrows.append(lab(r)+[f"{r['sample_sec_per_1000_mean']:.2f}",f"{r['decode_sec_per_1000_mean']:.2f}",f"{r['total_sec_per_1000_mean']:.2f} ± {r['total_sec_per_1000_sd']:.2f}",f"{r['images_per_second']:.1f}",f"{r['seed0_tta_accuracy_pct']:.2f}"])
second='# 전체 조건의 생성시간\n\n'+table(['데이터','공간','방법','샘플링¹','디코딩¹','총시간¹ ± SD','장/초','정확도²'],allrows)+'\n¹ 단위: 초/1,000장. 총시간은 CPU 반환·변환도 포함. ² 기존 seed 0 종료 정확도(%). 표의 ±는 생성 3회 반복 SD.\n'
md=first+'\n---\n\n'+second
(O/'생성시간_측정결과.md').write_text(md)
convert=mistune.create_markdown(plugins=['table']);html='<meta charset="utf-8">'+''.join('<section>'+convert(x)+'</section>' for x in [first,second])
css='''@page{size:A4;margin:12mm;@bottom-right{content:counter(page);font-size:8pt}}body{font-family:"Noto Sans CJK KR";font-size:9pt;line-height:1.55;color:#243746}section{break-before:page}section:first-child{break-before:auto}h1{font-size:19pt;color:#12627a;margin:0 0 10pt}h2{font-size:12pt;color:#12627a;margin:12pt 0 5pt}table{width:100%;border-collapse:collapse;font-size:7pt;line-height:1.22}td,th{padding:2.5pt 2pt;border-bottom:.4pt solid #d5e1e7}th{background:#e7f0f3}tr:nth-child(even){background:#f5f8fa}tr{break-inside:avoid}li{margin:4pt 0}'''
HTML(string=html).write_pdf(O/'생성시간_측정결과.pdf',stylesheets=[CSS(string=css)])
print('pages',len(PdfReader(O/'생성시간_측정결과.pdf').pages))
for row in selected:print(row)
print('max_repeat_cv_pct',max(r['repeat_cv_pct'] for r in summ))
