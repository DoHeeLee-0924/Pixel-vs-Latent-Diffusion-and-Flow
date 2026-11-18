"""Online TTA: fixed step evaluations; stop at first measured target crossing."""
import argparse, copy, csv, json, os, random, runpy, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]; GM=ROOT/'Generate_Model'; LG=ROOT/'Latent_Generalization'
sys.path[:0]=[str(GM),str(LG)]
from gm import train as training, sampling as S, classifier as C
from gm.utils import EMA, save_ckpt
from eval_baseline import rebuild
from evalcnn import thresholds, softmax_max, score
OUT=LG/'results'/os.environ.get('TTA_OUTPUT','online_tta_20261010'); OUT.mkdir(exist_ok=True)

def stop_reason(acc,target,elapsed,cap):
    if acc>=target:return 'reached'
    if elapsed>=cap:return 'time_limit'
    return None

def train(net,method,batches,steps,out_prefix,lr=2e-4,warmup=None,batch=128,
          p_uncond=.1,ema_decay=.9999,grad_clip=1.,cfg=None,amp=True,guide=None,**kw):
    ds=cfg['dataset']; name=cfg['name']; dev=next(net.parameters()).device
    interval=1000 if ds!='cifar' else 5000
    pixel=cfg['space']=='pixel'
    if pixel:cap=6*3600. # operational guard only; never substituted for a reached pixel baseline
    else:
        refs=[json.loads((OUT/f"{ds}_{m}_seed{cfg['seed']}_online.done.json").read_text()) for m in ['diffusion','flow']]
        assert all(r['status']=='reached' for r in refs),'Pixel target not reached: cannot define cap'
        cap=max(r['train_seconds'] for r in refs)
    cfg['online_protocol']=dict(target_fraction=.95,eval_every_steps=interval,n=10000,nfe=100,
        cap_seconds=cap,cap_kind='pixel_guard' if pixel else 'max_pixel_reach',
        timing='training only, includes first-step startup; evaluation/prep/storage excluded')
    eval_net,_,space=rebuild(cfg,dev)
    clf,real_acc=C.get(ds,dev);thr,*_=thresholds(clf,ds,dev,.05)
    target=float(real_acc)*.95
    sampler='ddpm' if cfg['method']=='diffusion' else 'euler_sde'
    extra={'churn':.760} if sampler=='euler_sde' else {}
    opt=torch.optim.AdamW(net.parameters(),lr=lr,betas=(.9,.999),weight_decay=0.)
    ema=EMA(net,ema_decay);elapsed=0.;eval_seconds=0.;storage_seconds=0.;rows=[]
    warmup=1500 if ds!='cifar' else 5000
    net.train()
    for step in range(1,steps+1):
        torch.cuda.synchronize();start=time.perf_counter()
        for group in opt.param_groups:group['lr']=training.lr_at(step-1,lr,warmup)
        x,y=batches()
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
            loss=method.training_loss(net,x,y,p_uncond=p_uncond,guide=guide,step=step-1,max_steps=steps)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),grad_clip);opt.step();ema.update(net,step-1)
        torch.cuda.synchronize();elapsed+=time.perf_counter()-start
        if step%interval and elapsed<cap:continue
        # Evaluation must not change training RNG, weights, optimizer, or mode.
        cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all()
        np_rng=np.random.get_state();py_rng=random.getstate()
        start=time.perf_counter()
        try:
            eval_net.load_state_dict(ema.state_dict());eval_net.eval()
            with torch.no_grad():
                xx,yy,_=S.generate(eval_net,method,10000,ds,w=1.,steps=100,
                    sampler=sampler,seed=0,batch=500,device=dev,space=space,**extra)
                pred,conf=softmax_max(clf,xx,dev)
                scores=score(pred,conf,yy,thr);r=scores[scores.cls.astype(str)=='ALL'].iloc[0]
                acc=float(r.acc);unknown=float(r.unknown)
            torch.cuda.synchronize()
        finally:
            torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(gpu_rng)
            np.random.set_state(np_rng);random.setstate(py_rng)
        eval_seconds+=time.perf_counter()-start
        status=stop_reason(acc,target,elapsed,cap)
        row=dict(run=name,dataset=ds,method=cfg['method'],space=cfg['space'],step=step,
            train_seconds=elapsed,eval_seconds=eval_seconds,storage_seconds=storage_seconds,
            prep_seconds=cfg.get('prep_seconds',0.),target=target,accuracy=acc,unknown=unknown,
            cap_seconds=cap,status=status or 'running',eval_every_steps=interval,n=10000)
        rows.append(row)
        start=time.perf_counter()
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(rows)
        # Retain the latest evaluated checkpoint without accumulating multi-GB histories.
        tmp=Path(out_prefix+'_latest.tmp');save_ckpt(str(tmp),net,ema,cfg,step,elapsed)
        tmp.replace(out_prefix+'_latest.pt')
        storage_seconds+=time.perf_counter()-start
        print(f'[{name}] step={step} train={elapsed/60:.2f}min eval={eval_seconds/60:.2f}min accuracy={acc:.4%} target={target:.4%} {status or "running"}',flush=True)
        if status:
            row['storage_seconds']=storage_seconds
            tmp=OUT/f'{name}.done.tmp';tmp.write_text(json.dumps(row,indent=2)+'\n');tmp.replace(OUT/f'{name}.done.json')
            import pandas as pd
            return ema,elapsed,pd.DataFrame(rows)
    raise RuntimeError('Step guard exhausted without stopping')

if __name__=='__main__':
    # Reuse the original parser and setup; only replace its training function.
    training.train=train
    runpy.run_path(str(GM/'train_baseline.py'),run_name='__main__')
