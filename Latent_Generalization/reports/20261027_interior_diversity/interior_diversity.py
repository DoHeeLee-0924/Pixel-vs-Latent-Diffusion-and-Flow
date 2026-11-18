"""Post-hoc remeasurement on identical stored 500-image subsets, no resampling."""
import sys,json,csv,time,hashlib,gc
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import pdist,squareform,cdist
ROOT=Path(__file__).resolve().parents[2];B=ROOT/'Latent_Generalization';R=B/'results/equal_budget_20261022';O=B/'results/interior_diversity_20261027';O.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'Generate_Model'))
from gm import data as D,classifier as C
from gm.utils import cuda_setup
cuda_setup();torch.set_num_threads(4)
@torch.no_grad()
def features(net,images):
 fs=[];pred=[]
 for i in range(0,len(images),100):
  x=D.to_model(torch.from_numpy(images[i:i+100]).cuda());f=net.features(x).float();logits=net.fc(f)*.125
  fs.append(torch.nn.functional.normalize(f,dim=1).cpu().numpy());pred.append(logits.argmax(1).cpu().numpy())
 return np.concatenate(fs),np.concatenate(pred)
def geometry(f):
 pair=pdist(f);d=squareform(pair);np.fill_diagonal(d,np.inf);return float(pair.mean()),d.min(1)
def save(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,default=float));t.replace(p)
protocol=dict(date='2026-10-27',input='existing equal_budget_20261022 selected uint8 images; no new candidates/training',n=500,n_per_class=50,groups=['pixel','random','density','boundary'],feature='same frozen evaluation ResNet9 512-D penultimate features; L2 normalized per image',distance='Euclidean on unit-normalized features',pairwise='within target-class mean of 1225 pair distances, divided by class real-calibration mean; average over ten classes',near_duplicate='within-class nearest neighbor distance below class real-calibration NN distance 5th percentile; descriptive threshold not universal duplicate label',coverage='fraction of fixed 100 real test references/class used as same-class nearest neighbor among selected 50; average classes',calibration='per class fixed disjoint real-test 100 reference + 3x50 calibration; RNG 2026102701',correct_only='pair-distance ratio among classifier-correct samples, report class support; not same sample count for NN so correct-only NN omitted',budget='post-hoc evaluation excluded; historical generation/selection time unchanged',uncertainty='mean repeats within training seed then SD across seeds; shared classifier is not independent validation')
save(O/'protocol.json',protocol)
records=[json.loads(p.read_text()) for p in R.glob('*_rep*.json')];records=[r for r in records if r['status']=='complete'];assert len(records)==294
for ds in ['mnist','fashion','cifar']:
 net,_=C.get(ds,'cuda');net.eval();x,y=D.load(ds,train=False);rng=np.random.default_rng(2026102701);realref={};calibration={};calrows=[]
 for cl in range(10):
  ids=rng.permutation(np.flatnonzero(y==cl))[:250];f,p=features(net,x[ids]);realref[cl]=f[:100];pair=[];nn=[];covers=[]
  for j in range(3):
   ff=f[100+j*50:150+j*50];pp,near=geometry(ff);pair.append(pp);nn.extend(near);covers.append(len(np.unique(cdist(ff,realref[cl]).argmin(1)))/100)
  calibration[cl]=dict(pair_mean=float(np.mean(pair)),nn_p5=float(np.quantile(nn,.05)),coverage_mean=float(np.mean(covers)),ref_indices=ids[:100].tolist(),calibration_indices=ids[100:].tolist())
  calrows.append(dict(cls=cl,**calibration[cl]))
 save(O/(ds+'_calibration.json'),calrows)
 for r in sorted([r for r in records if r['dataset']==ds],key=lambda r:(r['run'],r['repeat'])):
  tag=f"{r['run']}_rep{r['repeat']}";dest=O/(tag+'.json')
  if dest.exists():continue
  print('START',tag,flush=True);out={};npz=R/(tag+'.npz')
  with np.load(npz) as a:
   for key in (['pixel'] if r['group']=='pixel' else ['random','density','boundary']):
    ids=a['selected_'+key];ims=a['images_'+key];labels=a['labels'][ids];savedpred=a['pred'][ids]
    assert len(ims)==500 and np.all(np.bincount(labels,minlength=10)==50)
    if key in ['density','boundary']:
     scores=a[key];alllabels=a['labels']
     for cl in range(10):
      ix=np.flatnonzero(alllabels==cl);want=ix[np.lexsort((ix,scores[ix]))[:50]];assert set(ids[labels==cl])==set(want)
    f,pred=features(net,ims);mismatch=int(np.sum(pred!=savedpred));clstats=[]
    for cl in range(10):
     m=labels==cl;ff=f[m];pair,nn=geometry(ff);cal=calibration[cl];correct=pred[m]==cl;good=ff[correct]
     correct_pair=float(pdist(good).mean()/cal['pair_mean']) if len(good)>1 else None
     hashes=[hashlib.blake2b(im.tobytes(),digest_size=16).digest() for im in ims[m]]
     clstats.append(dict(cls=cl,n=50,n_correct=int(correct.sum()),accuracy_pct=float(correct.mean()*100),pair_distance_ratio=pair/cal['pair_mean'],near_duplicate_pct=float(np.mean(nn<cal['nn_p5'])*100),real_feature_coverage_pct=float(len(np.unique(cdist(ff,realref[cl]).argmin(1)))),exact_duplicate_pct=float((1-len(set(hashes))/50)*100),correct_pair_distance_ratio=correct_pair))
    metrics={k:float(np.mean([v[k] for v in clstats])) for k in ['accuracy_pct','pair_distance_ratio','near_duplicate_pct','real_feature_coverage_pct','exact_duplicate_pct']}
    supported=[v['correct_pair_distance_ratio'] for v in clstats if v['correct_pair_distance_ratio'] is not None];metrics['correct_pair_distance_ratio']=float(np.mean(supported)) if supported else None;metrics['correct_pair_classes']=len(supported);metrics['prediction_mismatch_count']=mismatch;metrics['class_metrics']=clstats;out[key]=metrics
  save(dest,dict(run=r['run'],repeat=r['repeat'],dataset=ds,method=r['method'],group=r['group'],training_seed=r['training_seed'],n_candidates=r['n_candidates'],metrics=out))
  print('DONE',tag,{k:dict(accuracy=round(v['accuracy_pct'],2),spread=round(v['pair_distance_ratio'],3),near=round(v['near_duplicate_pct'],2)) for k,v in out.items()},flush=True)
 del net;gc.collect();torch.cuda.empty_cache()
save(O/'COMPLETE.json',dict(time=time.time(),n=294));print('ALL COMPLETE',flush=True)
