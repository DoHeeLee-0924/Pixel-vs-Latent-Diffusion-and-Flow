"""One thousand fixed training images, one hundred per class. Memorization diagnostic, not generalization."""
import argparse, fcntl, hashlib, json, os, subprocess, sys, time
import torch
from torchvision.utils import save_image
import automatic as a

RUN=a.ROOT/'artifacts/overfit1000_64_v1'
SEEDS=[31001,31002,31003]

def make_net():
    return a.UNet(in_ch=3,base=64,mult=(1,2,2,2,2),num_res=2,attn_res=(4,2),img_size=64).cuda()

@torch.no_grad()
def evaluate(net,method,truth,kind,step,seconds,ema):
    folder=RUN/kind/f'step_{step:09d}';folder.mkdir(parents=True,exist_ok=True)
    if step%5000==0:
        a.save(folder/'ema.pt',dict(ema=ema.state_dict(),step=step,train_seconds=seconds))
    rows=[]
    # Raw and EMA distinguish moving-average lag from inability to memorize.
    for weights in ['raw','ema']:
        if weights=='ema':ema.copy_to(net)
        net.eval()
        for seed in SEEDS:
            g=torch.Generator(device='cuda').manual_seed(seed)
            kw=dict(sampler='ddpm',eta=1.) if kind=='diffusion' else dict(sampler='euler_sde',churn=.760)
            generated=[]
            for repeat in range(10):
                y=torch.arange(10,device='cuda')
                gen,_=method.sample(net,(10,3,64,64),y=y,steps=100,w=1.,generator=g,**kw)
                assert torch.isfinite(gen).all()
                generated.append(gen.float().clamp(-1,1))
            x=torch.cat(generated)
            labels=torch.arange(10,device='cuda').repeat(10)
            # truth is grouped by class: one hundred training examples per class.
            # Classwise distances avoid allocating [100,100,3,64,64].
            mse=torch.empty(100,device='cuda');nearest=torch.empty(100,device='cuda',dtype=torch.long)
            matched=torch.empty_like(x)
            for c in range(10):
                mask=labels==c;targets=truth[c*100:(c+1)*100]
                distances=(x[mask,None]-targets[None]).square().flatten(2).mean(2)
                mse[mask],nearest[mask]=distances.min(1)
                matched[mask]=targets[nearest[mask]]
            psnr=10*torch.log10(4/mse.clamp_min(1e-12))
            save_image(torch.cat([matched[:10],x[:10]]),folder/f'{weights}_seed{seed}.png',nrow=10,normalize=True,value_range=(-1,1))
            save_image(x,folder/f'{weights}_seed{seed}_all100.png',nrow=10,normalize=True,value_range=(-1,1))
            if step%5000==0: a.save(folder/f'{weights}_seed{seed}_samples.pt',dict(images=x.half().cpu(),labels=labels.cpu(),nearest_indices=(labels*100+nearest).cpu()))
            coverage=[len(set(nearest[labels==c].tolist())) for c in range(10)]
            rows.append(dict(weights=weights,seed=seed,mse=mse.mean().item(),mean_psnr=psnr.mean().item(),
                per_sample_psnr=psnr.tolist(),nearest_training_indices=(labels*100+nearest).tolist(),
                per_class_nearest_coverage=coverage,n=100))
    a.write_json(folder/'summary.json',dict(step=step,train_seconds=seconds,results=rows,
        interpretation='row1: nearest same-class training image; row2: first10 generated; nearest PSNR is memorization only, not paired reconstruction or generalization'))
    return rows

def chunk(kind,truth):
    path=RUN/f'{kind}_latest.pt'
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    net=make_net();opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=0.);ema=a.EMA(net,.9999)
    method=a.FlowMatching(device='cuda') if kind=='flow' else a.Diffusion(device='cuda',x0_clip=1.)
    step=0;seconds=0.;g=torch.Generator().manual_seed(1042)
    if path.exists():
        c=a.load(path,'cuda');net.load_state_dict(c['model']);opt.load_state_dict(c['optimizer'])
        for k in ema.shadow:ema.shadow[k].copy_(c['ema'][k])
        for k in ema.other:ema.other[k].copy_(c['ema'][k])
        step=c['step'];seconds=c['train_seconds'];g.set_state(c['batch_rng'].cpu())
        torch.set_rng_state(c['cpu_rng'].cpu());torch.cuda.set_rng_state(c['cuda_rng'].cpu());del c
    def checkpoint():
        a.save(path,dict(model=net.state_dict(),optimizer=opt.state_dict(),ema=ema.state_dict(),step=step,train_seconds=seconds,
            batch_rng=g.get_state(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            architecture=dict(in_ch=3,base=64,mult=[1,2,2,2,2],num_res=2,attn_res=[4,2],img_size=64)))
    # Complete evaluation after a possible interruption before training more.
    if step and step%1000==0 and not (RUN/kind/f'step_{step:09d}/summary.json').exists():
        evaluate(net,method,truth,kind,step,seconds,ema)
        net.load_state_dict(a.load(path,'cuda')['model'])
    if step>=20000:return True
    end=min((step//1000+1)*1000,20000);net.train()
    a.status(kind,status='training',step=step,train_seconds=seconds)
    while step<end:
        if (RUN/'STOP').exists():checkpoint();raise InterruptedError('STOP requested')
        torch.cuda.synchronize();start=time.perf_counter()
        ids=torch.randint(1000,(16,),generator=g).cuda();x=truth[ids];labels=ids//100
        for group in opt.param_groups:group['lr']=2e-4*min(1.,(step+1)/1000)
        opt.zero_grad(set_to_none=True);loss=method.training_loss(net,x,labels,p_uncond=.1)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
        opt.step();ema.update(net,step);step+=1;torch.cuda.synchronize();seconds+=time.perf_counter()-start
        if step%100==0:
            checkpoint();a.status(kind,status='training',step=step,train_seconds=seconds,loss=loss.item())
    checkpoint();a.status(kind,status='evaluating',step=step,train_seconds=seconds)
    rows=evaluate(net,method,truth,kind,step,seconds,ema)
    with (RUN/f'{kind}.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,train_seconds=seconds,results=rows))+'\n')
    del net,opt,ema;torch.cuda.empty_cache()
    return step>=20000

def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');o=p.parse_args();RUN.mkdir(parents=True,exist_ok=True)
    if o.launch:
        with (RUN/'launch.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with (RUN/'pipeline.lock').open('a') as w:fcntl.flock(w,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (RUN/'pipeline.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,'-u',__file__],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='1'),start_new_session=True,cwd=a.PROJECT)
            (RUN/'pid').write_text(str(proc.pid));print(json.dumps(dict(pid=proc.pid,run=str(RUN))))
        return
    a.RUN=RUN;torch.set_num_threads(4)
    with (RUN/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if (RUN/'STOP').exists():raise InterruptedError('STOP requested')
            ds=a.Images('train',size=64);idx=[i for c in range(10) for i in [j for j,r in enumerate(ds.rows) if r['label']==c][:100]]
            cfg=dict(train_indices=idx,rows=[ds.rows[i] for i in idx],seed=42,batch=16,max_steps=20000,interval=1000,
                eval_seeds=SEEDS,eval_images_per_seed=100,archive_interval=5000,sample_storage="float16 every5000",nfe=100,guidance=1.,p_uncond=.1,dropout=.1,lr=2e-4,ema=.9999,
                manifest_sha256=hashlib.sha256(a.MANIFEST.read_bytes()).hexdigest(),
                scope='same64px architecture/objectives, only training subset1000 images; no validation/test samples')
            cp=RUN/'config.json'
            if cp.exists() and json.loads(cp.read_text())!=cfg:raise RuntimeError('Frozen config differs')
            a.write_json(cp,cfg)
            truth=torch.stack([ds[i][0] for i in idx]).cuda()
            assert truth.shape==(1000,3,64,64) and [ds[i][1] for i in idx]==[c for c in range(10) for _ in range(100)]
            save_image(truth,RUN/'training_targets.png',nrow=10,normalize=True,value_range=(-1,1))
            while True:
                done=[chunk(k,truth) for k in ['flow','diffusion']]
                if all(done):break
            a.status('completed')
        except InterruptedError as e:a.status('paused',reason=str(e))
        except Exception as e:a.status('error',error=repr(e));raise

if __name__=='__main__':main()
