"""Frozen image representation round-trip evaluation; no training or generation."""
import os
os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/image_reconstruction_numba')
import sys,json,csv,time,gc,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import pdist,cdist
from scipy.optimize import linear_sum_assignment
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];G=ROOT/'Generate_Model';B=ROOT/'Latent_Generalization'
OUT=ROOT/'Experience/image data/results/reconstruction';OUT.mkdir(parents=True,exist_ok=True)
os.environ['UMAP_CACHE']=str(B/'cache');sys.path.insert(0,str(G))
from gm import data as D,classifier as C
from gm.latent import AE,LatentSpace,PCASpace,GlobalPCASpace,ae_path
from gm.utils import cuda_setup
cuda_setup();torch.set_num_threads(2);DEV='cuda'
assert torch.cuda.is_available()
def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,content):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(content,indent=2,default=float));temp.replace(path)
def tensor(a):return torch.as_tensor(a,device=DEV)
def checkpoint(row):return B/'checkpoints/online_tta_20261010'/(row['run']+'_latest.pt')
def space(cfg):
 ds=cfg['dataset'];s=cfg['space_cfg'];kind=s['space'];paths=[]
 if kind=='latent':
  p=Path(ae_path(ds,s['z_ch'],s['z_hw'],cfg.get('ae_width',128),cfg.get('kl',0)));assert p.exists();paths=[p]
  st=torch.load(p,map_location=DEV,weights_only=False);net=AE(D.SPEC[ds]['ch'],s['z_ch'],s['z_hw'],cfg.get('ae_width',128),kl=cfg.get('kl',0)>0).to(DEV);net.load_state_dict(st['model']);net.eval()
  obj=LatentSpace(ds,net,tensor(st['mu']),tensor(st['sd']),float(st['x_clip']),st['seconds'],scale=s.get('latent_scale',1))
 elif kind in ('pca','gpca'):
  p=G/'checkpoints'/(f"pca_{ds}_z{s['z_ch']}x{s['z_hw']}.pt" if kind=='pca' else f"gpca_{ds}_k{s['k']}.pt");assert p.exists();paths=[p]
  st=torch.load(p,map_location=DEV,weights_only=False);values=[tensor(st[k]) for k in ('mean','V','mu','sd')]+[float(st['x_clip']),float(st['seconds'])]
  obj=PCASpace(ds,s['z_ch'],s['z_hw'],*values) if kind=='pca' else GlobalPCASpace(ds,s['k'],*values)
 elif kind=='umap':
  import joblib
  from gm.umap_space import _Decoder,UMAPSpace
  tag=f"umap_{ds}_k{s['k']}_n{s.get('n_fit',20000)}_{s.get('pairs','real')}"
  rp=B/'cache'/(tag+'_reducer.joblib');dp=B/'cache'/(tag+'_dec.pt');assert rp.exists() and dp.exists();paths=[rp,dp]
  reducer=joblib.load(rp);z=torch.from_numpy(np.asarray(reducer.embedding_,dtype=np.float32));mu=z.mean(0,keepdim=True);sd=z.std(0,keepdim=True).clamp_min(1e-6)
  dec=_Decoder(s['k'],D.SPEC[ds]['ch']).to(DEV);st=torch.load(dp,map_location=DEV,weights_only=False);dec.load_state_dict(st['model']);dec.eval()
  obj=UMAPSpace(ds,reducer,dec,mu.to(DEV),sd.to(DEV),st.get('seconds',0),s.get('pairs','real'),x_clip=s.get('x_clip',1))
 else:raise ValueError(kind)
 return obj,[{'path':str(p.resolve()),'sha256':sha(p)} for p in paths]
@torch.no_grad()
def features(net,ims):
 fs=[];pred=[]
 for i in range(0,len(ims),50):
  f=net.features(D.to_model(torch.from_numpy(ims[i:i+50]).to(DEV))).float();pred.append((net.fc(f)*.125).argmax(1).cpu().numpy());fs.append(torch.nn.functional.normalize(f,dim=1).cpu().numpy())
 return np.concatenate(fs),np.concatenate(pred)
def gallery(original,reconstructed,path):
 # Three sample rows, each followed by its reconstruction; ten true classes.
 canvas=Image.new('RGB',(32*10,32*6),'white')
 for j in range(3):
  for c in range(10):
   idx=c*50+j
   for r,ims in enumerate((original,reconstructed)):
    im=ims[idx].transpose(1,2,0)
    if im.shape[2]==1:im=np.repeat(im,3,axis=2)
    canvas.paste(Image.fromarray(im),(32*c,32*(j*2+r)))
 canvas.resize((960,576),Image.Resampling.NEAREST).save(path)
rows=list(csv.DictReader((B/'reports/20261020/tta_all_runs.csv').open()))
rows=[r for r in rows if '_seed0_' in r['run'] and r['method']=='diffusion' and r['space']!='pixel'];assert len(rows)==20
save(OUT/'protocol.json',{'date':'2026-10-29','scope':'20 existing image representations; frozen round-trip only; same representation shared by diffusion/flow','n_per_dataset':1500,'repeats':3,'n_per_class_per_repeat':50,'reference':'existing interior_diversity_20261027 calibration_indices, test split; model selection/training not performed','feature':'frozen ResNet9 512-D L2-normalized; within true-class mean pairwise Euclidean distance','ratio':'reconstructed/original same 50 images per class, then mean classes; not selected/random ratio','pixel_metrics':'uint8 decoded image, [0,1] MSE and PSNR; native28 crop for MNIST/Fashion,32 for CIFAR','warning':'shared classifier metric not independent biological/semantic validity; repeats are image subsets not training seeds','UMAP':'cached reducer transform, existing learned decoder; no inverse_transform or refit'})
for ds in ('mnist','fashion','cifar'):
 cp=Path(C.CKPT)/f'clf_{ds}.pt';assert cp.exists();net,_=C.get(ds,DEV);net.eval();images,labels=D.load(ds,False)
 cal=json.loads((B/'results/interior_diversity_20261027'/f'{ds}_calibration.json').read_text())
 ids=np.array([row['calibration_indices'][rep*50+j] for rep in range(3) for row in cal for j in range(50)])
 assert len(np.unique(ids))==1500
 originals=images[ids];ys=labels[ids];assert np.array_equal(ys,np.tile(np.repeat(np.arange(10),50),3))
 originalf,originalpred=features(net,originals)
 save(OUT/f'{ds}_reference.json',{'indices':ids.tolist(),'classifier_path':str(cp.resolve()),'classifier_sha256':sha(cp),'original_accuracy':float((originalpred==ys).mean()),'feature_dimension':originalf.shape[1]})
 for row in [r for r in rows if r['dataset']==ds]:
  tag=row['run'].split('_seed0_')[0].replace('_diffusion','');dest=OUT/(tag+'.json')
  if dest.exists():print('SKIP',tag,flush=True);continue
  print('START',tag,flush=True)
  ck=torch.load(checkpoint(row),map_location='cpu',weights_only=False,mmap=True);cfg=ck['cfg'];del ck
  # Verify the paired Flow run references the same representation definition.
  flowrow={**row,'run':row['run'].replace('_diffusion','_flow')};fc=torch.load(checkpoint(flowrow),map_location='cpu',weights_only=False,mmap=True)['cfg']
  for k in ('space','shape','z_ch','z_hw','k','n_fit','pairs','latent_scale'):assert cfg['space_cfg'].get(k)==fc['space_cfg'].get(k),(tag,k)
  assert cfg.get('kl',0)==fc.get('kl',0);del fc
  obj,artifacts=space(cfg);reconstructed=[];start=time.perf_counter()
  with torch.no_grad():
   if row['space']=='umap':
    z=obj.encode(D.to_model(torch.from_numpy(originals).to(DEV)))
    for i in range(0,len(z),50):reconstructed.append(D.to_image(obj.decode(z[i:i+50])).cpu().numpy())
   else:
    for i in range(0,len(originals),50):
     t=D.to_model(torch.from_numpy(originals[i:i+50]).to(DEV));reconstructed.append(D.to_image(obj.decode(obj.encode(t))).cpu().numpy())
  reconstructed=np.concatenate(reconstructed);torch.cuda.synchronize();sec=time.perf_counter()-start
  assert reconstructed.shape==originals.shape
  rf,rpred=features(net,reconstructed);reps=[]
  for rep in range(3):
   clrows=[]
   for cl in range(10):
    sl=slice(rep*500+cl*50,rep*500+(cl+1)*50);f=originalf[sl];r=rf[sl];dist=cdist(f,r);ii,jj=linear_sum_assignment(dist)
    orig=originals[sl].astype(float)/255;rec=reconstructed[sl].astype(float)/255
    if ds!='cifar':orig=D.crop28(orig);rec=D.crop28(rec)
    mse=float(np.mean((orig-rec)**2));pair=float(pdist(f).mean());rpair=float(pdist(r).mean())
    clrows.append({'class':cl,'spread_ratio':rpair/pair,'original_pair_distance':pair,'reconstructed_pair_distance':rpair,'feature_W1':float(dist[ii,jj].mean()),'pixel_mse':mse,'psnr_db':float(-10*np.log10(max(mse,1e-12))),'original_accuracy':float((originalpred[sl]==cl).mean()),'reconstruction_accuracy':float((rpred[sl]==cl).mean()),'prediction_agreement':float((rpred[sl]==originalpred[sl]).mean())})
   reps.append({'repeat':rep,**{k:float(np.mean([c[k] for c in clrows])) for k in ('spread_ratio','feature_W1','pixel_mse','psnr_db','original_accuracy','reconstruction_accuracy','prediction_agreement')},'classes':clrows})
  summary={k:{'mean':float(np.mean([r[k] for r in reps])),'sd_across_subsets':float(np.std([r[k] for r in reps],ddof=1))} for k in ('spread_ratio','feature_W1','pixel_mse','psnr_db','original_accuracy','reconstruction_accuracy','prediction_agreement')}
  save(dest,{'dataset':ds,'tag':tag,'space_cfg':cfg['space_cfg'],'kl':cfg.get('kl',0),'artifacts':artifacts,'roundtrip_seconds_not_benchmark':sec,'summary':summary,'repeats':reps})
  np.savez(OUT/(tag+'.npz'),original=originals,reconstructed=reconstructed,indices=ids,labels=ys,original_features=originalf,reconstruction_features=rf)
  gallery(originals[:500],reconstructed[:500],OUT/(tag+'.png'));print('DONE',tag,'spread',summary['spread_ratio']['mean'],'accuracy',summary['reconstruction_accuracy']['mean'],flush=True)
  del obj;gc.collect();torch.cuda.empty_cache()
 del net;gc.collect();torch.cuda.empty_cache()
save(OUT/'COMPLETE.json',{'conditions':20,'datasets':3,'n_per_condition':1500,'completed_unix':time.time()})
