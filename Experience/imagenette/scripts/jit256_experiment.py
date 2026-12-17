"""Official JiT core, single-GPU Imagenette adapter. Artifacts stay on /data."""
import os
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')
import sys, json, time, random, copy, subprocess, argparse, fcntl, hashlib
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[3]
OUT = Path('/data/ldh3122/imagenette_jit256_v1')
sys.path.insert(0, str(OUT / 'upstream'))
import numpy as np
import torch
from PIL import Image
from torchvision import transforms, models
from torchvision.utils import save_image
from torch.utils.data import Dataset, DataLoader
from denoiser import Denoiser
from util.crop import center_crop_arr
from util.lr_sched import adjust_learning_rate
BASE = ROOT / 'Experience/imagenette'
CFG = dict(model='JiT-B/16', img_size=256, class_num=10, attn_dropout=0., proj_dropout=0.,
           label_drop_prob=.1, P_mean=-.8, P_std=.8, t_eps=.05, noise_scale=1.,
           ema_decay1=.9999, ema_decay2=.9996, sampling_method='heun', num_sampling_steps=50,
           cfg=3., interval_min=.1, interval_max=1., lr=5e-5, warmup_epochs=5,
           lr_schedule='constant', min_lr=0., epochs=600)

def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def atomic_json(path, value):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)

class Images(Dataset):
    def __init__(self, split, augment=False):
        self.rows=json.loads((BASE/'manifests/split.json').read_text())['splits'][split]
        self.augment=augment
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row=self.rows[i]
        with Image.open(BASE/'data/imagenette2-320'/row['path']) as im:
            im=center_crop_arr(im.convert('RGB'),256)
            if self.augment and torch.rand(()) < .5: im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            x=transforms.functional.pil_to_tensor(im)
        return x,row['label']

def classifier():
    net=models.resnet18(weights=None,num_classes=10).cuda().eval()
    ck=torch.load(BASE/'artifacts/classifier_256_resnet18_scratch_seed42/best.pt',map_location='cpu',weights_only=False)
    net.load_state_dict(ck['model']); return net

@torch.no_grad()
def evaluate(model, cnn, folder, mapping=None, count=100):
    folder.mkdir(parents=True,exist_ok=True)
    model.eval(); results=[]
    for s in [31001,31002,31003]:
        seed(s); imgs=[]; hits=0; per=[0]*10
        for start in range(0,count,10):
            labels=torch.arange(10,device='cuda')
            cond=labels if mapping is None else torch.tensor(mapping,device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16): x=model.generate(cond)
            if not torch.isfinite(x).all(): raise RuntimeError('Nonfinite samples')
            x=x.float().clamp(-1,1)
            pred=cnn(x).argmax(1); ok=(pred==labels).cpu()
            hits+=int(ok.sum()); per=[a+int(b) for a,b in zip(per,ok)]
            imgs.append(x.cpu())
        images=torch.cat(imgs)
        save_image((images+1)/2,folder/f'seed_{s}.png',nrow=10)
        torch.save({'images':images,'labels':torch.arange(10).repeat(count//10)},folder/f'seed_{s}.pt')
        results.append(dict(seed=s,correct=hits,total=count,accuracy=hits/count,per_class_correct=per))
        print('EVAL_SEED',s,hits,count,flush=True)
    result=dict(seeds=results,accuracy=sum(r['correct'] for r in results)/(3*count),cfg=3.,steps=50)
    atomic_json(folder/'metrics.json',result)
    print('EVALUATION',str(folder),result['accuracy'],flush=True)
    return result

def main(args):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=open(OUT/'run.lock','a')
    print('Waiting for experiment lock' if args.wait else 'Acquiring experiment lock',flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX if args.wait else fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(8); seed(42)
    cnn=classifier()
    if args.mode=='pretrained':
        # Canonical ImageNet-1k indices, verified by synset mapping before this mode.
        cfg=SimpleNamespace(**(CFG|{'class_num':1000}))
        model=Denoiser(cfg).cuda()
        ck=torch.load(OUT/'pretrained.pth',map_location='cpu',weights_only=False)
        state=ck['model']; state.update(ck['model_ema1']); model.load_state_dict(state)
        del ck,state
        evaluate(model,cnn,OUT/'pretrained_reference',mapping=[0,217,482,491,497,566,569,571,574,701])
        return
    cfg=SimpleNamespace(**CFG)
    model=Denoiser(cfg).cuda()
    model.ema_params1=[p.detach().clone() for p in model.parameters()]
    model.ema_params2=[p.detach().clone() for p in model.parameters()]
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,betas=(.9,.95),weight_decay=0.)
    train=Images('train',True)
    batches=len(train)//256
    metadata=dict(configuration=CFG,microbatch=args.microbatch,effective_batch=256,
                  upstream_commit=subprocess.check_output(['git','-C',str(OUT/'upstream'),'rev-parse','HEAD'],text=True).strip(),
                  train_images=len(train),updates_per_epoch=batches,total_updates=batches*cfg.epochs,
                  parameters=sum(p.numel() for p in model.parameters()),torch=torch.__version__,
                  manifest_sha256=hashlib.sha256((BASE/'manifests/split.json').read_bytes()).hexdigest(),
                  notes=['Scratch; no external pretrained initialization','Single GPU gradient accumulation; bf16; torch.compile disabled',
                         'Official architecture, loss, crop, EMA decays and Heun sampler unchanged',
                         'Effective batch 256 versus official 1024; lr follows official linear scaling',
                         'CNN is an auxiliary class metric, not a visual quality metric'])
    atomic_json(OUT/'config.json',metadata)
    start_epoch=0; step=0; train_seconds=0.
    checkpoint=OUT/'checkpoint-last.pt'
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        model.ema_params1=[p.cuda() for p in ck['ema1']]; model.ema_params2=[p.cuda() for p in ck['ema2']]
        start_epoch=ck['epoch']+1; step=ck['step']; train_seconds=ck['train_seconds']
        torch.set_rng_state(ck['rng']); torch.cuda.set_rng_state_all(ck['cuda_rng']); random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng']); del ck
    else:
        # Real validation calibration under the official 256-pixel crop.
        correct=0; total=0
        with torch.no_grad():
            for x,y in DataLoader(Images('validation'),batch_size=32,num_workers=4):
                pred=cnn(x.cuda().float()/127.5-1).argmax(1).cpu()
                correct+=int((pred==y).sum()); total+=len(y)
        atomic_json(OUT/'real_validation.json',dict(correct=correct,total=total,accuracy=correct/total,target_95_percent_of_real=.95*correct/total))
        print('REAL_VALIDATION',correct,total,flush=True)
    print('START',metadata,flush=True)
    for epoch in range(start_epoch,cfg.epochs):
        gen=torch.Generator().manual_seed(42000+epoch)
        loader=DataLoader(train,batch_size=args.microbatch,shuffle=True,drop_last=True,num_workers=4,pin_memory=True,generator=gen)
        iterator=iter(loader); model.train()
        for batch in range(batches):
            begin=time.monotonic(); opt.zero_grad(set_to_none=True)
            lr=adjust_learning_rate(opt,epoch+batch/batches,cfg); loss_sum=0.
            for _ in range(256//args.microbatch):
                x,y=next(iterator); x=x.cuda(non_blocking=True).float()/127.5-1; y=y.cuda(non_blocking=True)
                with torch.autocast('cuda',dtype=torch.bfloat16): loss=model(x,y)/(256//args.microbatch)
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
                loss.backward(); loss_sum+=float(loss.detach())
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise RuntimeError('Nonfinite gradients')
            opt.step(); model.update_ema(); torch.cuda.synchronize()
            train_seconds+=time.monotonic()-begin; step+=1
            status=dict(epoch=epoch+1,batch=batch+1,step=step,loss=loss_sum,lr=lr,train_seconds=train_seconds,updated_at=time.time())
            atomic_json(OUT/'status.json',status)
            with open(OUT/'train.jsonl','a') as f: f.write(json.dumps(status)+'\n')
            if batch%5==0: print('TRAIN',status,flush=True)
        del iterator,loader
        ck=dict(model=model.state_dict(),optimizer=opt.state_dict(),ema1=model.ema_params1,ema2=model.ema_params2,
                epoch=epoch,step=step,train_seconds=train_seconds,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),numpy_rng=np.random.get_state())
        torch.save(ck,OUT/'checkpoint.tmp'); (OUT/'checkpoint.tmp').replace(checkpoint)
        if (epoch+1)%50==0:
            archive=OUT/f'checkpoint-epoch-{epoch+1:04d}.pt'
            if not archive.exists(): os.link(checkpoint,archive)
            raw=[p.detach().clone() for p in model.parameters()]
            rng=torch.get_rng_state(); crng=torch.cuda.get_rng_state_all(); prng=random.getstate(); nrng=np.random.get_state()
            for tag,ema in [('ema1',model.ema_params1),('ema2',model.ema_params2)]:
                with torch.no_grad():
                    for p,e in zip(model.parameters(),ema): p.copy_(e)
                evaluate(model,cnn,OUT/f'eval_epoch_{epoch+1:04d}'/tag)
            with torch.no_grad():
                for p,r in zip(model.parameters(),raw): p.copy_(r)
            del raw
            torch.set_rng_state(rng); torch.cuda.set_rng_state_all(crng); random.setstate(prng); np.random.set_state(nrng)
        if (OUT/'STOP').exists():
            print('STOP requested; saved epoch boundary',flush=True); return
    atomic_json(OUT/'complete.json',dict(step=step,train_seconds=train_seconds))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['train','pretrained'],default='train'); p.add_argument('--microbatch',type=int,default=32); p.add_argument('--launch',action='store_true'); p.add_argument('--wait',action='store_true'); args=p.parse_args()
    if 256%args.microbatch: p.error('microbatch must divide 256')
    if args.launch:
        OUT.mkdir(parents=True,exist_ok=True)
        env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']='1'; env['PYTHONUNBUFFERED']='1'
        log=open(OUT/f'{args.mode}.log','a')
        command=[sys.executable,__file__,'--mode',args.mode,'--microbatch',str(args.microbatch)]
        if args.wait: command.append('--wait')
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env=env)
        print(proc.pid)
    else: main(args)
