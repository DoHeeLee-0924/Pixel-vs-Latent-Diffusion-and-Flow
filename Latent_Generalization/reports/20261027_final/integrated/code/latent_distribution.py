"""Compare real and generated latents within each fixed representation; no decoding."""
import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]; B=ROOT/'Latent_Generalization';GM=ROOT/'Generate_Model'
sys.path[:0]=[str(GM),str(B)]
from gm import data as D
from gm.utils import cuda_setup,load_ckpt
from eval_baseline import rebuild
OUT=B/'results/latent_distribution';FIG=B/'figures/latent_distribution'

def balanced(ds,train):
 x,y=D.load(ds,train=train);rng=np.random.default_rng(20261016 if train else 20261017)
 ids=np.concatenate([rng.choice(np.flatnonzero(y==c),100,replace=False) for c in range(10)])
 return x[ids],y[ids],ids

def spectrum(x):
 s=np.linalg.svd(x-x.mean(0),compute_uv=False);v=s*s
 if v.sum()==0:return 0.,0
 return float(v.sum()**2/(v@v)),int(np.searchsorted(np.cumsum(v)/v.sum(),.9)+1)

def compare(real,test,gen,yr,yt,yg):
 from scipy.spatial.distance import cdist
 rv=real.var(0,ddof=1);gv=gen.var(0,ddof=1);tv=test.var(0,ddof=1)
 active=rv>max(float(rv.max())*1e-8,1e-12)
 rr,r90=spectrum(real);gr,g90=spectrum(gen);tr,t90=spectrum(test)
 per=[]
 for c in range(10):
  a,b,g=real[yr==c],test[yt==c],gen[yg==c];center=a.mean(0)
  db=cdist(b,a);dg=cdist(g,a);base=db.min(1);generated=dg.min(1)
  br=np.linalg.norm(b-center,axis=1);gg=np.linalg.norm(g-center,axis=1)
  bcover=len(np.unique(db.argmin(1)))/len(a);gcover=len(np.unique(dg.argmin(1)))/len(a)
  per.append(dict(cls=c,radius_ratio=float(gg.mean()/br.mean()),
   centroid_shift=float(np.linalg.norm(g.mean(0)-center)/br.mean()),
   test_centroid_shift=float(np.linalg.norm(b.mean(0)-center)/br.mean()),
   nn_ratio=float(generated.mean()/base.mean()),
   outside_test95=float((generated>np.quantile(base,.95)).mean()),
   ref_hit_ratio=float(gcover/bcover),ref_hit_gen=gcover,ref_hit_test=bcover))
 metrics=dict(dim=real.shape[1],n_real=len(real),n_test=len(test),n_generated=len(gen),
  rank_real=rr,rank_test=tr,rank_generated=gr,pca90_real=r90,pca90_test=t90,pca90_generated=g90,
  variance_ratio=float(gv.sum()/rv.sum()),test_variance_ratio=float(tv.sum()/rv.sum()),
  collapsed_axis_fraction=float((gv[active]/rv[active]<.1).mean()),active_axes=int(active.sum()))
 for k in ['radius_ratio','centroid_shift','test_centroid_shift','nn_ratio','outside_test95','ref_hit_ratio']:
  metrics[k]=float(np.mean([r[k] for r in per]))
 return metrics,per,rv,gv,tv

def one(spec):
 name=spec['run'];out=OUT/(name+'.json')
 if out.exists():return
 path=B/'checkpoints/online_tta_20261010'/(name+'_latest.pt')
 ck=load_ckpt(str(path),'cpu');cfg=ck['cfg'];ds=cfg['dataset']
 net,method,space=rebuild(cfg,'cuda');net.load_state_dict(ck['ema']);net.eval()
 arrays=[];labels=[];ids=[]
 with torch.no_grad():
  for train in [True,False]:
   x,y,idx=balanced(ds,train);z=[]
   for i in range(0,len(x),500):z.append(space.encode(D.to_model(torch.from_numpy(x[i:i+500]).cuda())).flatten(1).cpu().numpy())
   arrays.append(np.concatenate(z));labels.append(y);ids.append(idx)
  gen=[];yg=torch.arange(1000,device='cuda')%10;g=torch.Generator(device='cuda').manual_seed(20261016)
  sampler='ddpm' if cfg['method']=='diffusion' else 'euler_sde'
  kw={'eta':1.} if sampler=='ddpm' else {'churn':.760}
  for i in range(0,1000,500):
   z,_=method.sample(net,(500,)+tuple(space.shape),y=yg[i:i+500],steps=100,sampler=sampler,w=1.,generator=g,device='cuda',**kw)
   gen.append(z.flatten(1).cpu().numpy())
 real,test=arrays;gen=np.concatenate(gen);yr,yt=labels;yg=yg.cpu().numpy()
 assert real.shape==test.shape==gen.shape and np.isfinite(gen).all()
 metrics,per,rv,gv,tv=compare(real,test,gen,yr,yt,yg)
 tta=json.loads((B/'results/online_tta_20261010'/(name+'.done.json')).read_text())
 metrics.update(run=name,dataset=ds,method=cfg['method'],space=cfg['space'],shape=list(space.shape),
  checkpoint=str(path),step=ck['step'],train_minutes=ck['seconds']/60,tta_status=tta['status'],tta_accuracy=tta['accuracy'])
 # Preserve arrays and sample indices to make all diagnostics reproducible.
 np.savez_compressed(OUT/(name+'.npz'),real=real,test=test,generated=gen,real_labels=yr,test_labels=yt,generated_labels=yg,train_indices=ids[0],test_indices=ids[1])
 with (OUT/(name+'_classes.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=per[0]);w.writeheader();w.writerows(per)
 with (OUT/(name+'_axes.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['axis','real_mean','test_mean','generated_mean','real_variance','test_variance','generated_variance'])
  w.writerows(zip(range(real.shape[1]),real.mean(0),test.mean(0),gen.mean(0),rv,tv,gv))
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 # Fit projection on real reference only; identical coordinates for all three sets.
 _,_,v=np.linalg.svd(real-real.mean(0),full_matrices=False);basis=v[:2].T
 fig,axs=plt.subplots(1,3,figsize=(12,3.6),sharex=True,sharey=True)
 for ax,z,y,title in zip(axs,[real,test,gen],[yr,yt,yg],['Train reference','Real test','Generated']):
  p=(z-real.mean(0))@basis;ax.scatter(p[:,0],p[:,1],c=y,cmap='tab10',s=4,alpha=.4,vmin=0,vmax=9);ax.set_title(title);ax.set_xlabel('Real PC1')
 axs[0].set_ylabel('Real PC2');fig.suptitle(name,fontsize=9);fig.tight_layout();fig.savefig(FIG/(name+'.png'),dpi=130);plt.close(fig)
 out.write_text(json.dumps(metrics,indent=2)+'\n')
 print(name,json.dumps({k:metrics[k] for k in ['dim','variance_ratio','radius_ratio','nn_ratio','outside_test95','ref_hit_ratio']}),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--method',choices=['diffusion','flow'],required=True);a=p.parse_args()
 cuda_setup();torch.set_num_threads(4)
 manifest=json.loads((B/'results/online_tta_20261010/manifest.json').read_text())
 specs=[r for r in manifest if r['space']!='pixel' and r['method']==a.method]
 specs.sort(key=lambda r:(['mnist','fashion','cifar'].index(r['dataset']),r['source']))
 for spec in specs:
  print('START',spec['run'],flush=True)
  one(spec)
  import subprocess
  subprocess.run([sys.executable,str(B/'scripts/summarize_latent_distribution.py')],check=True)
 print('COMPLETE',a.method,flush=True)
