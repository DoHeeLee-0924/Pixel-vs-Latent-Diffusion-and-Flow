import sys,csv,json,gc
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
ROOT=Path('/home/ldh3122/SCLAB_2026FW');B=ROOT/'Latent_Generalization';OUT=Path(__file__).parent;A=OUT/'class_assets';A.mkdir(exist_ok=True)
sys.path[:0]=[str(ROOT/'Generate_Model'),str(B)]
from eval_baseline import rebuild
from gm.utils import load_ckpt
from gm import data as D
import mistune
from weasyprint import HTML,CSS
from pypdf import PdfReader
torch.set_num_threads(4)
conditions=['mnist_diffusion-umap32','mnist_flow-umap32','fashion_diffusion-lat2x8kl','fashion_flow-lat2x8kl','cifar_diffusion-lat4x16kl','cifar_flow-lat4x16kl']
labels={'mnist':[str(i) for i in range(10)],'fashion':['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot'],'cifar':['Airplane','Automobile','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck']}
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
colors={'normal':'#17806d','unknown':'#d99b16','wrong':'#c64242'}
appendix='''# 클래스별 실제 생성 이미지

압축 보고서의 경계 비교에 사용한 대표 6조건(3데이터 × 확산·흐름)에 대해 **전체 10개 클래스**를 표시했다. **학습 seed 0**의 기존 생성 latent를 복원했으며 새로 학습하거나 샘플링하지 않았다. 이미지는 전체 seed의 대표성을 보장하지 않으므로 통계는 앞의 5-seed 결과로 판단한다.

각 행은 목표 클래스, 열은 **밀집부(Q1) / 희박한 외곽(Q5) / 클래스 내부(Q1) / 클래스 경계(Q5)**다. 해당 클래스·구간의 점수 중앙 순위 표본을 선택했으며 정상/실패 여부로 고르지 않았다. 두 기준이 겹치면 같은 이미지가 반복될 수 있다.

**초록 테두리=정상, 노랑=unknown, 빨강=오분류.** T=목표 클래스, P=분류기 예측 클래스, %=신뢰도, #=원본 생성점 인덱스. 각 도판의 CSV에는 선택 근거와 원래 점수를 저장했다.

Fashion은 경계 효과 설명에 사용한 AE 2×8² KL, CIFAR는 5/5회 목표 도달한 AE 4×16² KL, MNIST는 관찰의 출발점인 UMAP 32를 제시한다. 다른 잠재조건과 seed의 도판은 기존 전체 보고서에 포함되어 있다.
'''
sections=[]
for c in conditions:
 name=c+'_seed0_online';src=B/'results/latent_distribution'
 meta=json.loads((src/(name+'.json')).read_text());ck=load_ckpt(meta['checkpoint'],'cpu');net,method,space=rebuild(ck['cfg'],'cpu');del net,method,ck
 rows=list(csv.DictReader((B/'results/latent_boundary_5seed'/(name+'_points.csv')).open()))
 chosen=[];records=[]
 for cls in range(10):
  for metric,q in [('density',1),('density',5),('boundary',1),('boundary',5)]:
   field='same_class_knn5' if metric=='density' else 'boundary_score'
   group=sorted([r for r in rows if int(r['target_class'])==cls and int(r[metric+'_bin'])==q],key=lambda r:(float(r[field]),int(r['index'])))
   r=group[len(group)//2];chosen.append(r);records.append(dict(condition=c,seed=0,region=f'{metric}_Q{q}',**r))
 z=np.load(src/(name+'.npz'))['generated'][[int(r['index']) for r in chosen]]
 with torch.no_grad():ims=D.to_image(space.decode(torch.from_numpy(z).reshape((-1,)+tuple(meta['shape'])))).cpu().numpy()
 canvas=Image.new('RGB',(820,1380),'white');draw=ImageDraw.Draw(canvas)
 draw.text((16,8),c+' | seed 0',font=font,fill='#18364c')
 for j,h in enumerate(['Dense Q1','Sparse Q5','Interior Q1','Boundary Q5']):draw.text((160+j*160,40),h,font=font,fill='#18364c')
 for i,(im,r) in enumerate(zip(ims,chosen)):
  cls,col=divmod(i,4);x=160+160*col;y=75+128*cls
  if col==0:draw.text((12,y+24),f'{cls}: '+labels[c.split('_')[0]][cls],font=small,fill='#18364c')
  im=im.transpose(1,2,0)
  if im.shape[-1]==1:im=im[:,:,0]
  pic=Image.fromarray(im).convert('RGB').resize((82,82),Image.Resampling.NEAREST);canvas.paste(pic,(x,y));draw.rectangle((x-2,y-2,x+83,y+83),outline=colors[r['status']],width=3)
  draw.text((x,y+87),f"T{cls} P{r['predicted_class']} {float(r['confidence']):.0%}",font=small,fill='black')
  draw.text((x,y+104),f"{r['status']} #{r['index']}",font=small,fill=colors[r['status']])
 canvas.save(A/(c+'.png'))
 with (A/(c+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
 title={'mnist':'MNIST · UMAP 32','fashion':'Fashion-MNIST · AE 2×8² KL','cifar':'CIFAR-10 · AE 4×16² KL'}[c.split('_')[0]]+' · '+('확산' if 'diffusion' in c else '흐름')
 sections.append(f'## {title}\n\n![{title} 클래스별 생성 이미지](class_assets/{c}.png)\n\n[선택 표본과 점수 CSV](class_assets/{c}.csv) · seed 0 · 각 클래스의 구간 중앙 순위 표본\n')
 del space;gc.collect();print('done',c,flush=True)
base=(OUT/'시간_정확도_가장자리_압축보고서.md').read_text()
text=base+'\n\n---\n\n'+appendix+'\n\n'+ '\n\n'.join(sections)
stem='시간_정확도_가장자리_클래스이미지_보고서';(OUT/(stem+'.md')).write_text(text)
# Keep the already verified three-page body, append one guide page and six image pages.
basehtml=(OUT/'시간_정확도_가장자리_압축보고서.html').read_text()
md=mistune.create_markdown(plugins=['table'])
html=basehtml.replace('</body>', '<section>'+md(appendix)+'</section>'+''.join('<section class="gallery">'+md(s)+'</section>' for s in sections)+'</body>')
# Reuse exact original print CSS.
import ast
module=ast.parse((OUT/'build_brief.py').read_text());css=next(ast.literal_eval(n.value) for n in module.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='css' for t in n.targets))
css+=' .gallery h2{font-size:17pt;margin:0 0 5pt}.gallery img{display:block;max-width:100%;height:230mm;margin:auto}.gallery p{font-size:8pt;margin:4pt 0}'
HTML(string=html,base_url=str(OUT)).write_pdf(OUT/(stem+'.pdf'),stylesheets=[CSS(string=css)])
print('pages',len(PdfReader(OUT/(stem+'.pdf')).pages))
import zipfile
with zipfile.ZipFile(OUT/(stem+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
 for p in [OUT/(stem+'.md'),OUT/(stem+'.pdf'),*A.iterdir()]:z.write(p,p.relative_to(OUT))
