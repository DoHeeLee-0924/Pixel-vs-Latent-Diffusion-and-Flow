"""Link native latent local density / interclass boundary to decoded outcomes."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[2];B=ROOT/'Latent_Generalization';GM=ROOT/'Generate_Model'
sys.path[:0]=[str(GM),str(B)]
import torch
from gm import data as D,classifier as C
from gm.utils import cuda_setup,load_ckpt
from eval_baseline import rebuild
from evalcnn import thresholds,softmax_max
SRC=B/'results/latent_distribution';OUT=B/'results/latent_boundary';OUT.mkdir(exist_ok=True)

def neighbors(query,ref,refy,k=5):
 d=cdist(query,ref)
 return np.column_stack([np.partition(d[:,refy==c],k-1,axis=1)[:,:k].mean(1) for c in range(10)])

def geometry(real,test,gen,yr,yt,yg):
 gd=neighbors(gen,real,yr);td=neighbors(test,real,yr)
 own=gd[np.arange(len(gen)),yg];t_own=td[np.arange(len(test)),yt]
 gd[np.arange(len(gen)),yg]=np.inf;td[np.arange(len(test)),yt]=np.inf
 other=gd.min(1);t_other=td.min(1)
 boundary=own/(own+other+1e-12);tb=t_own/(t_own+t_other+1e-12)
 density_pct=np.zeros(len(gen));boundary_pct=np.zeros(len(gen));bins={}
 for metric,v,baseline in [('density',own,t_own),('boundary',boundary,tb)]:
  group=np.zeros(len(gen),int)
  for c in range(10):
   idx=np.flatnonzero(yg==c);order=idx[np.argsort(v[idx],kind='stable')]
   group[order]=np.arange(len(idx))*5//len(idx)
   pct=np.searchsorted(np.sort(baseline[yt==c]),v[idx],side='right')/sum(yt==c)
   if metric=='density':density_pct[idx]=pct
   else:boundary_pct[idx]=pct
  bins[metric]=group
 return own,other,boundary,density_pct,boundary_pct,bins

def contrasts(status,labels,bins):
 # Resample within class AND endpoint group; inference conditional on this checkpoint/reference.
 rng=np.random.default_rng(20261016);out={}
 for key in ['failure','unknown','wrong']:
  vals=(status!='normal') if key=='failure' else status==key
  low=np.array([vals[(labels==c)&(bins==0)] for c in range(10)])
  high=np.array([vals[(labels==c)&(bins==4)] for c in range(10)])
  boot=np.zeros(2000)
  for c in range(10):
   boot+=high[c][rng.integers(0,len(high[c]),(2000,len(high[c])))].mean(1)/10
   boot-=low[c][rng.integers(0,len(low[c]),(2000,len(low[c])))].mean(1)/10
  out[key]=dict(low=float(low.mean()),high=float(high.mean()),delta=float(high.mean()-low.mean()),
    ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),
    positive_classes=int(sum(high.mean(1)>low.mean(1))))
 return out

def one(p):
 name=p.stem;out=OUT/(name+'.json')
 if out.exists():return
 data=np.load(p);real,test,gen=[data[k] for k in ['real','test','generated']]
 yr,yt,yg=[data[k] for k in ['real_labels','test_labels','generated_labels']]
 meta=json.loads((SRC/(name+'.json')).read_text());ds=meta['dataset'];ck=load_ckpt(meta['checkpoint'],'cpu')
 net,method,space=rebuild(ck['cfg'],'cuda');del net,method,ck
 clf,_=C.get(ds,'cuda');thr,*_=thresholds(clf,ds,'cuda',.05)
 imgs=[]
 with torch.no_grad():
  for i in range(0,len(gen),250):
   z=torch.from_numpy(gen[i:i+250]).cuda().reshape((-1,)+tuple(meta['shape']))
   imgs.append(D.to_image(space.decode(z)).cpu())
  pred,conf=softmax_max(clf,torch.cat(imgs),'cuda')
 pred=pred.numpy();conf=conf.numpy()
 status=np.where(conf<thr,'unknown',np.where(pred==yg,'normal','wrong'))
 own,other,boundary,dp,bp,bins=geometry(real,test,gen,yr,yt,yg)
 with (OUT/(name+'_points.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['index','target_class','predicted_class','confidence','status','same_class_knn5','other_class_knn5','boundary_score','density_test_percentile','boundary_test_percentile','density_bin','boundary_bin'])
  w.writerows(zip(range(len(gen)),yg,pred,conf,status,own,other,boundary,dp,bp,bins['density']+1,bins['boundary']+1))
 binned=[];summary={}
 for metric,group in bins.items():
  summary[metric]=contrasts(status,yg,group)
  for q in range(5):
   sel=group==q
   binned.append(dict(metric=metric,bin=q+1,n=int(sel.sum()),normal=float(np.mean(status[sel]=='normal')),
    unknown=float(np.mean(status[sel]=='unknown')),wrong=float(np.mean(status[sel]=='wrong'))))
 with (OUT/(name+'_bins.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=binned[0]);w.writeheader();w.writerows(binned)
 result=dict(run=name,dataset=ds,method=meta['method'],dim=meta['dim'],n=len(gen),threshold=float(thr),
  tta_status=meta['tta_status'],normal=float(np.mean(status=='normal')),unknown=float(np.mean(status=='unknown')),
  wrong=float(np.mean(status=='wrong')),other_closer_fraction=float(np.mean(boundary>.5)),metrics=summary)
 out.write_text(json.dumps(result,indent=2)+'\n')
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axs=plt.subplots(1,2,figsize=(10,3.5),sharey=True)
 for ax,metric in zip(axs,['density','boundary']):
  rs=[r for r in binned if r['metric']==metric];bottom=np.zeros(5)
  for key,color in [('normal','#2a9d8f'),('unknown','#e9c46a'),('wrong','#e76f51')]:
   v=np.array([r[key] for r in rs]);ax.bar(range(1,6),v,bottom=bottom,label=key,color=color);bottom+=v
  ax.set_xticks(range(1,6));ax.set_ylim(0,1);ax.set_title('Dense -> sparse' if metric=='density' else 'Separated -> boundary / other class');ax.set_xlabel('Within-class quintile')
 axs[0].set_ylabel('Fraction');axs[1].legend(loc='upper left',bbox_to_anchor=(1,1));fig.suptitle(name,fontsize=8);fig.tight_layout()
 fig.savefig(OUT/(name+'.png'),dpi=140);plt.close(fig)
 print(name,'density delta',summary['density']['failure']['delta'],'boundary delta',summary['boundary']['failure']['delta'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--method',required=True);a=p.parse_args();cuda_setup();torch.set_num_threads(4)
 for p in sorted(SRC.glob(f'*_{a.method}*_seed0_online.npz')):one(p)
 print('COMPLETE',a.method,flush=True)
