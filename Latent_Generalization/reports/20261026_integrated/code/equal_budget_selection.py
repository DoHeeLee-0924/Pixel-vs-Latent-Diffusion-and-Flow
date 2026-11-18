"""Resumable, preregistered equal-budget generation and class-balanced selection.
Historical measured TTA training + newly timed generation/scoring/selection.
No classifier feedback is available until candidate generation has stopped.
"""
import argparse,csv,gc,json,os,random,sys,time,hashlib,subprocess
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];B=ROOT/'Latent_Generalization';O=B/'results/equal_budget_20261022'
sys.path[:0]=[str(ROOT/'Generate_Model'),str(B)]
from eval_baseline import rebuild
from evalcnn import softmax_max,thresholds
from gm import data as D,classifier as C
from gm.utils import cuda_setup,load_ckpt
REPEATS=3;BATCH=100;PER_CLASS=50;RESERVE=1.0

def atomic(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,default=str)+'\n');tmp.replace(path)
def ckpath(name):
 return (B/'checkpoints/online_tta_20261010' if '_seed0_' in name else ROOT/'Generate_Model/checkpoints/online_tta_5seed')/(name+'_latest.pt')
def sources():
 rows=list(csv.DictReader((B/'reports/20261020/tta_all_runs.csv').open()));groups={}
 for r in rows:groups.setdefault(r['run'].split('_seed')[0],[]).append(r)
 primary=[c for c,rs in groups.items() if rs[0]['space']!='pixel' and all(r['status']=='reached' for r in rs)]
 secondary=[c for c,rs in groups.items() if rs[0]['space']!='pixel' and sum(r['status']=='reached' for r in rs)==4]
 assert len(primary)==12 and len(secondary)==2
 return {r['run']:r for r in rows},primary,secondary

def select_update(previous,values,offset):
 # 100 labels always cycle 0..9; keep only 50 best candidates per class.
 out=[]
 for cls in range(10):
  newidx=offset+np.arange(cls,BATCH,10);v=np.asarray(values)[cls::10]
  old=previous[cls] if previous else (np.empty(0,dtype=np.int64),np.empty(0))
  ids=np.concatenate([old[0],newidx]);scores=np.concatenate([old[1],v]);order=np.lexsort((ids,scores))[:PER_CLASS]
  out.append((ids[order],scores[order]))
 return out

def take_images(blocks,ids):
 return torch.stack([blocks[int(i)//BATCH][int(i)%BATCH] for i in ids])

def metrics(pred,conf,labels,thr,ids,images=None,nearest=None):
 p=pred[ids];c=conf[ids];y=labels[ids];unknown=c<thr
 r=dict(n=len(ids),accuracy=float(np.mean(p==y)),normal=float(np.mean((p==y)&~unknown)),unknown=float(unknown.mean()),wrong=float(np.mean((p!=y)&~unknown)))
 r['per_class']=[dict(cls=k,n=int(sum(y==k)),accuracy=float(np.mean(p[y==k]==k))) for k in range(10)]
 if images is not None:
  hashes=[hashlib.blake2b(im.numpy().tobytes(),digest_size=16).digest() for im in images]
  r['exact_duplicate_fraction']=1-len(set(hashes))/len(hashes)
 if nearest is not None:r['real_reference_coverage']=float(len(np.unique(nearest[ids]))/1000)
 return r

@torch.no_grad()
def run_one(row,repeat,group,clf,thr,pixel=None):
 name=row['run'];tag=f'{name}_rep{repeat}';dst=O/(tag+'.json')
 if dst.exists():return json.loads(dst.read_text())
 if row['status']!='reached':
  result=dict(run=name,repeat=repeat,group=group,status='training_target_not_reached',training_seconds=float(row['train_seconds']))
  atomic(dst,result);return result
 ck=load_ckpt(str(ckpath(name)),'cpu');cfg=ck['cfg'];net,method,space=rebuild(cfg,'cuda');net.load_state_dict(ck['ema']);net.eval()
 assert int(ck['step'])==int(row['step'])
 assert abs(float(ck['seconds'])-float(row['train_seconds']))<1.
 del ck
 ispixel=row['space']=='pixel';g=torch.Generator(device='cuda').manual_seed(2026102200+repeat)
 y=torch.arange(BATCH,device='cuda')%10;extra={'eta':1.} if cfg['method']=='diffusion' else {'churn':.760};sampler='ddpm' if cfg['method']=='diffusion' else 'euler_sde'
 ref=None
 if not ispixel:
  reference=B/'results/latent_distribution'/(name.split('_seed')[0]+'_seed0_online.npz')
  with np.load(reference) as a:
   assert np.array_equal(a['real_labels'],np.repeat(np.arange(10),100))
   ref=torch.from_numpy(a['real']).cuda().float()
 def sample():
  z,_=method.sample(net,(BATCH,)+tuple(space.shape),y=y,steps=100,sampler=sampler,w=1.,generator=g,device='cuda',**extra)
  return z,D.to_image(space.decode(z)).cpu()
 # Full same-shape warmup; excluded as setup. Reset RNG before measured generation.
 warmz,warmx=sample();torch.cuda.synchronize();del warmz,warmx;g.manual_seed(2026102200+repeat)
 if ispixel:budget=None
 else:
  assert pixel is not None and pixel['status']=='complete'
  budget=pixel['total_budget_seconds']-float(row['train_seconds'])
  if budget<=0:
   result=dict(run=name,repeat=repeat,group=group,status='no_generation_budget',remaining_seconds=budget)
   atomic(dst,result);del net,method,space;gc.collect();torch.cuda.empty_cache();return result
 blocks=[];dens=[];bound=[];near=[];pools={k:None for k in ['density','boundary','random']};rng=np.random.default_rng(730000+repeat)
 elapsed=0.;costs=[];sampletime=0.;scoretime=0.;n=0
 while True:
  if ispixel and n>=500:break
  if not ispixel:
   # Conservative forecast; if the first batch alone exceeds budget the trial fails explicitly.
   nextcost=max(costs[-10:])*1.25 if costs else 0.
   if elapsed+nextcost+RESERVE>=budget:break
  torch.cuda.synchronize();start=time.perf_counter();z,images=sample();torch.cuda.synchronize();sample_end=time.perf_counter()
  if not ispixel:
   dist=torch.cdist(z.flatten(1).float(),ref).reshape(BATCH,10,100)
   knn=dist.topk(5,dim=2,largest=False).values.mean(2);own=knn[torch.arange(BATCH,device='cuda'),y]
   nearest=(dist[torch.arange(BATCH,device='cuda'),y].argmin(1)+100*y).cpu().numpy()
   knn[torch.arange(BATCH,device='cuda'),y]=torch.inf;other=knn.min(1).values
   density=own.cpu().numpy();boundary=(own/(own+other+1e-12)).cpu().numpy()
   assert np.isfinite(density).all() and np.isfinite(boundary).all()
   values={'density':density,'boundary':boundary,'random':rng.random(BATCH)}
   for key in pools:pools[key]=select_update(pools[key],values[key],n)
   dens.append(density);bound.append(boundary);near.append(nearest)
  blocks.append(images);n+=BATCH
  del z
  torch.cuda.synchronize();end=time.perf_counter();cost=end-start;elapsed+=cost;costs.append(cost);sampletime+=sample_end-start;scoretime+=end-sample_end
  if len(blocks)%100==0:print('PROGRESS',tag,'n',n,'used',round(elapsed,1),'budget',round(budget or 0,1),flush=True)
 # Materialize all selected output images inside the budget; classifier remains unused.
 torch.cuda.synchronize();start=time.perf_counter()
 selections={};selected_images={}
 if ispixel:
  selections['pixel']=np.arange(n);selected_images['pixel']=torch.cat(blocks)
 elif n>=500:
  for key,pool in pools.items():
   ids=np.concatenate([item[0] for item in pool]);assert len(ids)==500 and np.all(np.bincount(ids%10,minlength=10)==50)
   selections[key]=ids;selected_images[key]=take_images(blocks,ids)
 torch.cuda.synchronize();finish=time.perf_counter()-start;elapsed+=finish
 status='complete' if ispixel or (n>=500 and elapsed<=budget) else ('insufficient_candidates' if n<500 else 'budget_overrun')
 result=dict(run=name,repeat=repeat,group=group,status=status,training_seed=int(cfg['seed']),generation_seed=2026102200+repeat,dataset=cfg['dataset'],method=cfg['method'],space=cfg['space'],n_candidates=n,training_seconds=float(row['train_seconds']),generation_and_selection_seconds=elapsed,sample_decode_return_seconds=sampletime,geometry_selection_seconds=scoretime+finish,remaining_budget_seconds=budget,total_budget_seconds=(float(row['train_seconds'])+elapsed if ispixel else pixel['total_budget_seconds']),slack_seconds=(None if ispixel else budget-elapsed),metrics={})
 del net,method,space,ref;gc.collect();torch.cuda.empty_cache()
 # Classification/analysis are post-hoc and excluded equally for pixel and latent.
 if n:
  pred=[];conf=[]
  for block in blocks:
   pp,cc=softmax_max(clf,block,'cuda');pred.append(pp.numpy());conf.append(cc.numpy())
  pred=np.concatenate(pred);conf=np.concatenate(conf);labels=np.arange(n)%10;nearest=np.concatenate(near) if near else None
  result['metrics']['all']=metrics(pred,conf,labels,thr,np.arange(n),nearest=nearest)
  for key,ids in selections.items():result['metrics'][key]=metrics(pred,conf,labels,thr,ids,selected_images[key],nearest)
  arrays=dict(pred=pred,confidence=conf,labels=labels)
  if dens:arrays.update(density=np.concatenate(dens),boundary=np.concatenate(bound),nearest_reference=nearest)
  for key,ids in selections.items():arrays['selected_'+key]=ids;arrays['images_'+key]=selected_images[key].numpy()
  np.savez_compressed(O/(tag+'.npz'),**arrays)
 atomic(dst,result)
 print('DONE',tag,status,'n',n,'accuracy',{k:round(v['accuracy'],4) for k,v in result['metrics'].items()},flush=True)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--max-new',type=int,default=0);a=p.parse_args()
 O.mkdir(exist_ok=True);rows,primary,secondary=sources();cuda_setup();torch.set_num_threads(4)
 for c in primary+secondary:
  for seed in range(5):assert ckpath(f'{c}_seed{seed}_online').exists()
 atomic(O/'protocol.json',dict(primary=primary,secondary=secondary,training_seeds=list(range(5)),generation_repeats=REPEATS,batch=BATCH,nfe=100,per_class_selected=50,reference_per_class=100,reference='fixed real training latents from original density analysis',timing='historical measured TTA training + new synchronized warm generation/decode/CPU return/geometry/three selections; setup/evaluation/storage excluded',budget='pixel same dataset/method/training seed/repeat training time + 500 new images',repeat_seed_base=2026102200,selection='same candidate pool, within target class: 5NN distance / relative other-class boundary / independent uniform random keys',forecast='max last 10 batches *1.25 plus 1 second final materialization reserve; actual overshoots explicitly invalid',precision='FP32 with existing cuda_setup TF32 settings',gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,primary_inference='mean generation repeats within each training seed, then paired differences over five training seeds',shared_gpu=True))
 count=0
 for ds in ['mnist','cifar','fashion']:
  clf,_=C.get(ds,'cuda');thr,*_=thresholds(clf,ds,'cuda',.05)
  for seed in range(5):
   for method in ['diffusion','flow']:
    conditions=[c for c in primary+secondary if c.startswith(ds+'_'+method+'-')]
    if not conditions:continue
    # Pixel precedes its dependent latent trials; matched hardware and generation seeds.
    for repeat in range(REPEATS):
     pixelname=f'{ds}_{method}_seed{seed}_online'
     jobs=[(pixelname,'pixel')]+[(f'{c}_seed{seed}_online','primary' if c in primary else 'secondary') for c in conditions]
     pixel=None
     for name,group in jobs:
      dst=O/f'{name}_rep{repeat}.json';exists=dst.exists()
      atomic(O/'STATE.json',dict(run=name,repeat=repeat,group=group,updated_at=time.time(),pid=os.getpid()))
      print('START',name,'repeat',repeat,group,flush=True)
      result=run_one(rows[name],repeat,group,clf,thr,pixel)
      if group=='pixel':pixel=result
      if not exists:
       count+=1
       subprocess.run([sys.executable,str(B/'scripts/summarize_equal_budget.py')],check=True)
      if a.max_new and count>=a.max_new:return
  del clf;gc.collect();torch.cuda.empty_cache()
 atomic(O/'COMPLETE.json',dict(completed_at=time.time()))
 subprocess.run([sys.executable,str(B/'scripts/summarize_equal_budget.py'),'--pdf'],check=True)
 print('ALL COMPLETE',flush=True)
if __name__=='__main__':main()
