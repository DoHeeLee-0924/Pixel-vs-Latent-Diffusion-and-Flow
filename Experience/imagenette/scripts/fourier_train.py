"""Fourier diagnostic: three losses x diffusion/flow, identical original inputs.

All six runs are fresh and share architecture, initial seed, training budget,
batch indices and evaluation noise. Evaluation never changes training RNG.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision.utils import save_image
import automatic as a
import overfit1000 as old
from fourier_objective import make_method, experiment_config, denoising_diagnostic

BASE=Path('/data/ldh3122/imagenette_fourier_v1')
RUN=BASE/'pixel_runs'
CONDITIONS=['spectral','uniform','original']
SEEDS=[31001,31002,31003]
MAX_STEPS=20000
INTERVAL=5000

@torch.no_grad()
def accuracy(clf, x, labels):
    values=[]
    for j in range(0,len(x),20):
        inp=F.interpolate(x[j:j+20],size=(256,256),mode='bicubic',align_corners=False).clamp(-1,1)
        values.append(clf(inp).argmax(1).eq(labels[j:j+20]))
    return torch.cat(values).float().mean().item()

@torch.no_grad()
def evaluate(net,method,ema,truth,clf,folder,kind,step,seconds):
    folder.mkdir(parents=True,exist_ok=True)
    started=time.time(); rows=[]
    a.save(folder/'ema.pt',dict(ema=ema.state_dict(),step=step,train_seconds=seconds))
    # Deterministic comparison without consuming the training RNG stream.
    with torch.random.fork_rng(devices=[0]):
        for weights in ['raw','ema']:
            if weights=='ema': ema.copy_to(net)
            net.eval()
            for seed in SEEDS:
                g=torch.Generator(device='cuda').manual_seed(seed)
                y=torch.arange(10,device='cuda'); images=[]
                kw=dict(sampler='ddpm',eta=1.) if kind=='diffusion' else dict(sampler='euler_sde',churn=.760)
                for _ in range(10):
                    gen,_=method.sample(net,(10,3,64,64),y=y,steps=100,w=1.,generator=g,**kw)
                    if not torch.isfinite(gen).all(): raise RuntimeError('Nonfinite generation')
                    images.append(gen.float().clamp(-1,1))
                x=torch.cat(images); labels=y.repeat(10)
                nearest=torch.empty(100,dtype=torch.long,device='cuda'); mse=torch.empty(100,device='cuda')
                matched=torch.empty_like(x)
                for c in range(10):
                    sel=labels==c; targets=truth[c*100:(c+1)*100]
                    distances=(x[sel,None]-targets[None]).square().flatten(2).mean(2)
                    mse[sel], ii=distances.min(1); nearest[sel]=ii+c*100; matched[sel]=targets[ii]
                score=accuracy(clf,x,labels)
                save_image(torch.cat([matched[:10],x[:10]]),folder/f'{weights}_seed{seed}.png',nrow=10,normalize=True,value_range=(-1,1))
                save_image(x,folder/f'{weights}_seed{seed}_all100.png',nrow=10,normalize=True,value_range=(-1,1))
                a.save(folder/f'{weights}_seed{seed}_samples.pt',dict(images=x.half().cpu(),labels=labels.cpu(),nearest_indices=nearest.cpu()))
                rows.append(dict(weights=weights,seed=seed,n=100,cnn_accuracy=score,
                    nearest_psnr=(10*torch.log10(4/mse.clamp_min(1e-12))).mean().item(),
                    nearest_indices=nearest.tolist(),nearest_unique=len(nearest.unique())))
    frequency=denoising_diagnostic(net,method,truth)
    result=dict(step=step,train_seconds=seconds,evaluation_seconds=time.time()-started,results=rows,frequency_denoising=frequency,
        warning='Nearest PSNR measures resemblance to training data, not generalization. Paired denoising frequency errors do not by themselves measure generated object structure.')
    a.write_json(folder/'summary.json',result)
    return result

def chunk(condition,kind,truth,clf):
    root=RUN/condition/kind; root.mkdir(parents=True,exist_ok=True); path=root/'latest.pt'
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    net=old.make_net(); opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=0.); ema=a.EMA(net,.9999)
    method=make_method(kind,condition)
    g=torch.Generator().manual_seed(1042); step=0;seconds=0.
    if path.exists():
        c=a.load(path,'cuda'); net.load_state_dict(c['model']);opt.load_state_dict(c['optimizer'])
        for k in ema.shadow: ema.shadow[k].copy_(c['ema'][k])
        for k in ema.other: ema.other[k].copy_(c['ema'][k])
        step=c['step'];seconds=c['train_seconds'];g.set_state(c['batch_rng'].cpu())
        torch.set_rng_state(c['cpu_rng'].cpu());torch.cuda.set_rng_state(c['cuda_rng'].cpu());del c
    def checkpoint():
        a.save(path,dict(model=net.state_dict(),optimizer=opt.state_dict(),ema=ema.state_dict(),step=step,
            train_seconds=seconds,batch_rng=g.get_state(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            condition=condition,kind=kind))
    def evaluation():
        a.status('evaluating',condition=condition,method=kind,step=step,train_seconds=seconds)
        result=evaluate(net,method,ema,truth,clf,root/f'step_{step:09d}',kind,step,seconds)
        with (root/'metrics.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
    if step and step%INTERVAL==0 and not (root/f'step_{step:09d}/summary.json').exists():
        evaluation();net.load_state_dict(a.load(path,'cuda')['model'])
    if step>=MAX_STEPS:return True
    end=min((step//INTERVAL+1)*INTERVAL,MAX_STEPS);net.train()
    while step<end:
        if (BASE/'STOP').exists(): checkpoint();raise InterruptedError('STOP requested')
        torch.cuda.synchronize();start=time.perf_counter()
        ids=torch.randint(1000,(16,),generator=g).cuda(); x=truth[ids]; labels=ids//100
        for group in opt.param_groups:group['lr']=2e-4*min(1.,(step+1)/1000)
        opt.zero_grad(set_to_none=True);loss=method.training_loss(net,x,labels,p_uncond=.1)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
        opt.step();ema.update(net,step);step+=1;torch.cuda.synchronize();seconds+=time.perf_counter()-start
        if step%100==0:
            checkpoint();a.status('training',condition=condition,method=kind,step=step,train_seconds=seconds,loss=loss.item(),fft=getattr(method,'last_fft',None))
    checkpoint();evaluation()
    return step>=MAX_STEPS

def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');args=p.parse_args();RUN.mkdir(parents=True,exist_ok=True)
    if args.launch:
        with (RUN/'launch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with (RUN/'pipeline.lock').open('a') as active:fcntl.flock(active,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (RUN/'pipeline.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,'-u',__file__],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    cwd=a.PROJECT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1'),start_new_session=True)
            (RUN/'pid').write_text(str(proc.pid)); print(json.dumps(dict(pid=proc.pid,run=str(RUN))))
        return
    torch.set_num_threads(4);a.RUN=RUN
    with (RUN/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if (BASE/'STOP').exists():raise InterruptedError('STOP requested')
            if not (BASE/'diagnosis.json').exists():raise RuntimeError('Missing frozen frequency diagnosis')
            viewpath=Path('/data/ldh3122/imagenette_object_focus_v1/dataset/views64.pt');data=a.load(viewpath)
            data={name:data['original'] for name in CONDITIONS}|{'labels':data['labels']}
            assert data['labels'].tolist()==[c for c in range(10) for _ in range(100)]
            for name in CONDITIONS:
                assert data[name].shape==(1000,3,64,64) and torch.isfinite(data[name]).all()
            config=dict(conditions=CONDITIONS,methods=['flow','diffusion'],max_steps=MAX_STEPS,interval=INTERVAL,
                eval_seeds=SEEDS,eval_images_per_seed=100,batch=16,seed=42,lr=2e-4,warmup=1000,ema=.9999,
                nfe=100,guidance=1.,p_uncond=.1,architecture='overfit1000.make_net, 12.24M expanded U-Net',
                dataset_sha256=hashlib.sha256(viewpath.read_bytes()).hexdigest(),
                evaluation_preserves_training_rng=True,scope='original64, base vs uniform clean-image auxiliary vs frequency-weighted auxiliary',fourier=experiment_config(),
                latent_followup='Not part of this diagnostic.')
            if (RUN/'config.json').exists() and json.loads((RUN/'config.json').read_text())!=config:raise RuntimeError('Frozen config differs')
            a.write_json(RUN/'config.json',config)
            clf=resnet18(weights=None,num_classes=10).cuda().eval()
            clf.load_state_dict(a.load(a.ROOT/'artifacts/classifier_256_resnet18_scratch_seed42/best.pt')['model'])
            reference={}
            for name in CONDITIONS:
                truth=data[name].cuda();reference[name]=dict(cnn_accuracy=accuracy(clf,truth,data['labels'].cuda()),n=1000,split='training subset, not validation')
                save_image(truth[::10],RUN/f'{name}_training_targets.png',nrow=10,normalize=True,value_range=(-1,1))
            a.write_json(RUN/'input_reference.json',reference)
            while True:
                done=[]
                for name in CONDITIONS:
                    truth=data[name].cuda()
                    for kind in ['flow','diffusion']:
                        done.append(chunk(name,kind,truth,clf));torch.cuda.empty_cache()
                if all(done):break
            a.status('completed',note='Six Fourier diagnostic runs finished. Latent training not started.')
        except InterruptedError as e:a.status('paused',reason=str(e))
        except Exception as e:a.status('error',error=repr(e));raise

if __name__=='__main__':main()
