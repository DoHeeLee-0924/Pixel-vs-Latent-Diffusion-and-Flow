"""Decode deterministic example selections from analyzed latents, not new samples."""
import argparse,csv,json,sys,gc
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];B=ROOT/'Latent_Generalization';GM=ROOT/'Generate_Model';R=B/'reports/20261020'
sys.path[:0]=[str(GM),str(B)]
from eval_baseline import rebuild
from gm.utils import cuda_setup,load_ckpt
from gm import data as D
COLORS={'normal':'#17806d','unknown':'#d99b16','wrong':'#c64242'}
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',11)

def build(condition):
 dst=R/'assets'/(condition+'.png');selpath=dst.with_suffix('.csv')
 if dst.exists() and selpath.exists():return
 records=[];tiles=[];space=None
 for seed in range(5):
  name=f'{condition}_seed{seed}_online'
  src=B/'results'/('latent_distribution' if seed==0 else 'latent_distribution_5seed')
  meta=json.loads((src/(name+'.json')).read_text())
  if space is None:
   ck=load_ckpt(meta['checkpoint'],'cpu');net,method,space=rebuild(ck['cfg'],'cuda');del net,method,ck;gc.collect();torch.cuda.empty_cache()
  rows=list(csv.DictReader((B/'results/latent_boundary_5seed'/(name+'_points.csv')).open()))
  chosen=[]
  for metric,q in [('density',1),('density',5),('boundary',1),('boundary',5)]:
   for cls in [0,6]:
    choices=[r for r in rows if int(r['target_class'])==cls and int(r[metric+'_bin'])==q]
    # Select the middle rank within the designated class/quintile, with stable index tie break.
    field='same_class_knn5' if metric=='density' else 'boundary_score'
    choices.sort(key=lambda r:(float(r[field]),int(r['index'])))
    r=choices[len(choices)//2];chosen.append(r)
    records.append(dict(condition=condition,seed=seed,region=f'{metric}_Q{q}',**r))
  z=np.load(src/(name+'.npz'))['generated'][[int(r['index']) for r in chosen]]
  with torch.no_grad():images=D.to_image(space.decode(torch.from_numpy(z).cuda().reshape((-1,)+tuple(meta['shape'])))).cpu().numpy()
  tiles.append((images,chosen))
 canvas=Image.new('RGB',(1080,690),'white');draw=ImageDraw.Draw(canvas)
 draw.text((15,8),condition,fill='#18364c',font=font)
 headers=['Dense Q1','Dense Q1','Sparse Q5','Sparse Q5','Interior Q1','Interior Q1','Boundary Q5','Boundary Q5']
 for col,h in enumerate(headers):draw.text((75+col*124,34),h,fill='black',font=small)
 for seed,(images,rows) in enumerate(tiles):
  yy=60+seed*120;draw.text((8,yy+32),f'seed {seed}',fill='black',font=font)
  for col,(im,r) in enumerate(zip(images,rows)):
   xx=75+col*124;im=im.transpose(1,2,0)
   if im.shape[-1]==1:im=im[:,:,0]
   pic=Image.fromarray(im).convert('RGB').resize((72,72),Image.Resampling.NEAREST)
   canvas.paste(pic,(xx,yy));draw.rectangle((xx-2,yy-2,xx+73,yy+73),outline=COLORS[r['status']],width=3)
   draw.text((xx,yy+78),f"T{r['target_class']} P{r['predicted_class']} {float(r['confidence']):.0%}",fill='black',font=small)
   draw.text((xx,yy+94),f"{r['status']} #{r['index']}",fill=COLORS[r['status']],font=small)
 draw.text((15,665),'Green: normal | amber: unknown | red: wrong. Fixed targets 0 and 6; median within each class/quintile.',fill='#444444',font=small)
 canvas.save(dst)
 with selpath.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 print('GALLERY',condition,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--method',required=True);a=p.parse_args();cuda_setup();torch.set_num_threads(4)
 manifest=json.loads((B/'results/online_tta_20261010/manifest.json').read_text())
 for r in manifest:
  if r['method']==a.method and r['space']!='pixel':build(r['source'].replace('_seed0',''))
