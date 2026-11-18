from pathlib import Path
import csv,json,statistics as st,zipfile
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import mistune
from weasyprint import HTML,CSS
from pypdf import PdfReader
B=Path('/home/ldh3122/SCLAB_2026FW/Latent_Generalization');O=Path(__file__).parent;A=O/'images';A.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open()))
tta=read(B/'reports/20261020/tta_all_runs.csv');gen=read(B/'reports/20261022/generation_timing_summary.csv');eq=read(B/'reports/20261026_integrated/data/five_group_accuracy.csv');R=B/'results/equal_budget_20261022';runs=[json.loads(p.read_text()) for p in R.glob('*_rep*.json')];g={r['condition']:r for r in gen};e={r['condition']:r for r in eq}
labels={'':'픽셀','lat1x16kl':'AE 1×16² KL','lat2x8':'AE 2×8²','lat2x8kl':'AE 2×8² KL','lat4x8kl':'AE 4×8² KL','pca2x8':'패치 PCA 2×8²','umap32':'UMAP 32','gpca1024':'전역 PCA 1024','lat12x8kl':'AE 12×8² KL','lat16x8kl':'AE 16×8² KL','lat1x32kl':'AE 1×32² KL','lat3x16kl':'AE 3×16² KL','lat4x16kl':'AE 4×16² KL','pca4x8':'패치 PCA 4×8²'}
def cname(c):return labels[c.partition('-')[2]]
def method(c):return '확산' if 'diffusion' in c else '흐름'
def table(h,rs):return '| '+' | '.join(h)+' |\n|'+'|'.join(['---']*len(h))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rs)
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',18);small=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',13)
div={(r['condition'],r['strategy']):r for r in read(B/'reports/20261027_interior_diversity/condition_metrics.csv')}
pages=[];records=[]
for ds,title in [('mnist','MNIST'),('fashion','Fashion-MNIST'),('cifar','CIFAR-10')]:
 cs=[r['condition'] for r in gen if r['dataset']==ds];rows=[]
 cs.sort(key=lambda c:('flow' in c,c.partition('-')[2]!='',c))
 for c in cs:
  rs=[r for r in tta if r['run'].split('_seed')[0]==c];ok=[r for r in rs if r['status']=='reached']
  train=f"{st.mean(float(r['train_seconds'])/60 for r in ok):.2f}" if ok else '—'
  acc=f"{st.mean(100*float(r['accuracy']) for r in rs):.2f}"
  if c in e:before=f"{float(e[c]['all']):.2f}";after=f"{float(e[c]['boundary']):.2f}"+('⁴' if ds=='fashion' else '')
  elif '-' not in c:
   a=[r['metrics']['pixel']['accuracy']*100 for r in runs if r['run'].split('_seed')[0]==c and r['status']=='complete'];before=f'{st.mean(a):.2f}';after='선택 없음'
  else:before='미실험';after='미실험'
  spread=f"{100*float(div[(c,'boundary')]['pair_distance_ratio'])/float(div[(c,'random')]['pair_distance_ratio']):.1f}%" if c in e else '—'
  rows.append([cname(c),method(c),f'{len(ok)}/5',train,f"{float(g[c]['total_sec_per_1000_mean']):.2f}",acc,before,after,spread])
 intro='''**학습·생성시간 및 정확도 요약 | 2026-10-27**

학습 목표는 실제 테스트 분류 정확도의 95%. 시간 예산 실험은 **픽셀 학습+500장 생성 시간** 안에서 latent 후보를 더 생성하고, 아래 점수가 작은 순으로 **클래스당 50장·총 500장**을 선택했다.

**점수 = 같은 클래스 거리 / (같은 클래스 거리 + 가장 가까운 다른 클래스 거리).** 원래 latent에서 실제 학습 참조의 5-NN 평균 거리를 쓴다.

'''
 body=intro+table(['공간','방법','도달','학습¹ 분','생성² 초/천장','종료 정확도 %','예산실험 선택 전 %','내부 500장 %','퍼짐³'],rows)
 body+='''
**표 읽기:** 학습¹은 목표에 도달한 seed만의 평균이다. 미도달 공간의 도달시간은 —로 표시했다. 생성²는 학습 seed 0 모델을 100장 배치로 3회 측정한 값을 1,000장으로 환산했으며 디코딩·CPU 반환까지 포함한다.

**퍼짐³ = 내부 선택 500장의 특징 퍼짐 / 무작위 500장의 특징 퍼짐 × 100.** 낮을수록 같은 클래스 이미지 특징이 더 좁게 모인다. 선택 점수는 latent, 퍼짐은 생성 이미지의 분류기 특징 공간에서 측정했다.

종료 정확도는 기존 5개 학습 seed의 TTA 종료 시점 평가 평균이다. 예산실험의 선택 전은 새로 생성한 후보 전체의 정확도이며, 픽셀 행은 500장 기준이다. 두 정확도 열은 다른 생성 표본으로 평가했다. 점수 기준 내부 500장은 같은 후보군에서 선택한 결과다. 예산실험은 학습 seed별 생성 3회 평균 후 seed 평균을 사용한다.

미실험은 기존 목표 도달 조건을 충족하지 않아 선택 실험에 넣지 않은 공간이다. 학습시간은 기존 실측값을 재사용했으며 재학습하지 않았다. 거리 계산·선택 비용은 예산에 포함하고 준비·워밍업·분류평가·저장은 제외했다.
'''
 if ds=='mnist':body+='\n**결과:** 모든 대상 latent에서 점수 기준 내부 선택이 개선됐다. UMAP은 평균 후보 약 14.4만 장(확산), 20.6만 장(흐름)에서 500장을 선택한 결과다.\n'
 if ds=='fashion':body+='\n**⁴ 보조 결과:** 점수 기준 내부·선택 전 수치는 목표에 도달한 4개 seed만 포함한다. 픽셀 행은 전체 5개 seed 평균이므로 엄밀한 paired 비교와 다르다. 동일 성공 seed의 픽셀 대비 개선은 확산·흐름 모두 약 +6.05%p다.\n'
 if ds=='cifar':body+='\n**결과:** 점수 기준 내부 선택은 확산 94.87%, 흐름 94.81%로 개선됐다. 다만 특징 퍼짐은 무작위 선택의 약 84.5%, 84.4%로 감소했다. 이전 고밀도 선택과 다른 기준이다.\n'
 pages.append((title+' — 결과 요약',body,'tablepage'))
 # All eligible latent conditions and pixel baselines, 10 target classes per row.
 imagecs=[c for c in cs if c in e or '-' not in c]
 canvas=Image.new('RGB',(1000,75+len(imagecs)*90),'white');draw=ImageDraw.Draw(canvas)
 draw.text((12,8),title+' | 학습 seed 4 · 생성 반복 0',font=font,fill='#165d73')
 for cl in range(10):draw.text((265+cl*73,40),str(cl),font=font,fill='#243746')
 for row,c in enumerate(imagecs):
  pixel='-' not in c;key='pixel' if pixel else 'boundary';tag=c+'_seed4_online_rep0'
  with np.load(R/(tag+'.npz')) as z:
   ids=z['selected_'+key];meta_c=c if not pixel else next(q for q in imagecs if q in e)
   thr=json.loads((B/'results/latent_boundary_5seed'/(meta_c+'_seed4_online.json')).read_text())['threshold']
   y=70+row*90;draw.text((10,y+10),cname(c)+' · '+method(c),font=font,fill='#243746');draw.text((10,y+36),'픽셀 기준 500장' if pixel else '점수 기준 내부 선택 500장',font=small,fill='#596c77')
   for cl in range(10):
    positions=np.flatnonzero(z['labels'][ids]==cl);positions=positions[np.argsort(ids[positions],kind='stable')];pos=int(positions[len(positions)//2]);idx=int(ids[pos]);im=z['images_'+key][pos].transpose(1,2,0);im=im[:,:,0] if im.shape[-1]==1 else im
    pred=int(z['pred'][idx]);conf=float(z['confidence'][idx]);status='unknown' if conf<thr else ('normal' if pred==cl else 'wrong');color={'normal':'#17806d','unknown':'#d99b16','wrong':'#c64242'}[status];x=252+cl*73
    canvas.paste(Image.fromarray(im).convert('RGB').resize((58,58),Image.Resampling.NEAREST),(x,y));draw.rectangle((x-2,y-2,x+59,y+59),outline=color,width=2);draw.text((x,y+61),f'P{pred} {conf:.0%}',font=small,fill=color)
    records.append(dict(condition=c,training_seed=4,repeat=0,selection=key,cls=cl,index=idx,prediction=pred,confidence=conf,status=status))
 canvas.save(A/(ds+'_class_images.png'))
 caption='''각 열은 목표 클래스 0~9, 각 행은 픽셀 또는 점수 기준 내부 선택 결과다. 픽셀·각 선택 집합에서 클래스별 원본 생성 인덱스 중앙 순위 표본을 한 장씩 표시했다. 성공 여부로 고르지 않았으며 새로 생성한 이미지가 아닌 실제 실험 저장 결과다.

초록=정상, 노랑=unknown, 빨강=오분류. P는 분류기 예측, %는 신뢰도다. 예시 한 장이 해당 조건의 전체 정확도를 대표하지는 않는다. 미실험 공간은 이 점수 기준 내부 이미지 도판에 포함하지 않았다.
'''
 if ds=='fashion':caption+='\n클래스: 0 티셔츠/탑, 1 바지, 2 풀오버, 3 드레스, 4 코트, 5 샌들, 6 셔츠, 7 스니커즈, 8 가방, 9 앵클부츠.\n'
 if ds=='cifar':caption+='\n클래스: 0 비행기, 1 자동차, 2 새, 3 고양이, 4 사슴, 5 개, 6 개구리, 7 말, 8 배, 9 트럭.\n'
 pages.append((title+' — 클래스별 실제 생성 이미지',f'![{title} 생성물](images/{ds}_class_images.png)\n\n'+caption,'images'))
with (O/'이미지_선택내역.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
assert len(records)==200
md='\n\n---\n\n'.join('# '+t+'\n\n'+b for t,b,k in pages);(O/'결과요약_내부선택_다양성_생성이미지.md').write_text(md)
convert=mistune.create_markdown(plugins=['table']);doc='<meta charset="utf-8">'+''.join(f'<section class="{k}">'+convert('# '+t+'\n\n'+b)+'</section>' for t,b,k in pages)
css='''@page{size:A4;margin:13mm 11mm 14mm;@bottom-right{content:counter(page);font-size:8pt}@bottom-left{content:"SCLAB · 간략 결과 · 2026-10-27";font-size:8pt;color:#627784}}body{font-family:"Noto Sans CJK KR";font-size:8.5pt;line-height:1.45;color:#243746}section{break-before:page}section:first-child{break-before:auto}h1{font-size:18pt;color:#12627a;margin:0 0 12pt}table{width:100%;border-collapse:collapse;font-size:6.7pt;line-height:1.3}td,th{padding:4pt 2pt;border-bottom:.4pt solid #d5e1e7}th{background:#e7f0f3;color:#13556b}tr:nth-child(even){background:#f5f8fa}tr{break-inside:avoid}p{margin:9pt 0}img{max-width:100%;max-height:215mm;display:block;margin:auto}.images p{font-size:8pt}.tablepage strong{color:#164a5c}'''
(O/'결과요약_내부선택_다양성_생성이미지.html').write_text(doc);HTML(string=doc,base_url=str(O)).write_pdf(O/'결과요약_내부선택_다양성_생성이미지.pdf',stylesheets=[CSS(string=css)])
r=PdfReader(O/'결과요약_내부선택_다양성_생성이미지.pdf');print('pages',len(r.pages),'tiles',len(records));assert len(r.pages)==6
with zipfile.ZipFile(O/'결과요약_내부선택_이미지묶음.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in [O/'결과요약_내부선택_다양성_생성이미지.pdf',O/'결과요약_내부선택_다양성_생성이미지.md',O/'이미지_선택내역.csv',*A.glob('*.png')]:z.write(p,p.relative_to(O))
print('COMPLETE')
