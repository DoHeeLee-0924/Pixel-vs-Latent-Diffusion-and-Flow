"""Isolated pixel architecture ablation; frozen data, objectives and evaluation."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import torch
import automatic as a

RUN = a.ROOT / 'artifacts' / 'pixel_unet16_v1'

def main():
    global RUN
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--variant', choices=['structure','schedule','multiscale'], default='structure')
    parser.add_argument('--gpu', default='1')
    opts = parser.parse_args()
    if opts.variant != 'structure':
        from highres_objectives import install, PROTOCOLS
        install(a, opts.variant)
        RUN = a.ROOT / 'artifacts' / f'pixel_unet16_{opts.variant}_v1'
    RUN.mkdir(parents=True, exist_ok=True)
    if opts.launch:
        with (RUN/'launch.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with (RUN/'pipeline.lock').open('a') as worker:
                fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (RUN/'pipeline.log').open('a') as log:
                proc = subprocess.Popen([sys.executable, '-u', __file__, '--variant', opts.variant, '--gpu', opts.gpu], stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=opts.gpu), cwd=a.PROJECT)
            (RUN/'pid').write_text(str(proc.pid))
            print(json.dumps({'pid':proc.pid,'run':str(RUN)}))
        return
    torch.set_num_threads(4)
    a.RUN = RUN
    args = argparse.Namespace(device='cuda:0', seed=42, batch=16, base=64, interval=5000,
        scan=1000, confirm=10000, nfe=100, mult=(1,2,2,2,2), max_steps=110000, stop_on_target=False)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if opts.smoke:
        from gm.unet import Attn
        torch.manual_seed(args.seed)
        net = a.UNet(in_ch=3,base=64,mult=args.mult,num_res=2,attn_res=(16,8),img_size=256).cuda()
        x=torch.stack([a.Images('train')[i][0] for i in range(16)]).cuda()
        y=torch.arange(16,device='cuda')%10
        result={}
        for method in [a.FlowMatching(device='cuda'),a.Diffusion(device='cuda')]:
            net.zero_grad(set_to_none=True)
            loss=method.training_loss(net,x,y)
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
            result[method.NAME]=float(loss.detach())
        result.update(params=sum(p.numel() for p in net.parameters()),attention_modules=sum(isinstance(m,Attn) for m in net.modules()),peak_memory=torch.cuda.max_memory_allocated())
        a.write_json(RUN/'smoke.json',result)
        print(result)
        return
    with (RUN/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if (RUN/'STOP').exists():
                raise InterruptedError('STOP requested')
            reference=json.loads((a.ROOT/'artifacts/automatic_v1/reference.json').read_text())
            config=dict(vars(args),mult=list(args.mult),manifest_sha256=hashlib.sha256(a.MANIFEST.read_bytes()).hexdigest(),
                classifier_sha256=hashlib.sha256(Path(reference['classifier']).read_bytes()).hexdigest(),
                comparison='architecture only; added 16x16 level; depth, parameter count and attention jointly change',
                stop_policy='110000 steps each; CNN target recorded, not a visual-quality stop',
                precision='float32',fixed_evaluation_seeds=[31001,31002,31003,31004,31005])
            cp=RUN/'config.json'
            if opts.variant != 'structure':
                config.update(variant=opts.variant, physical_gpu=opts.gpu, objective=PROTOCOLS[opts.variant],
                    comparison='same expanded U-Net; change schedule OR multiscale loss; fresh seed42 initialization',
                    objective_source_sha256=hashlib.sha256((a.ROOT/'scripts/highres_objectives.py').read_bytes()).hexdigest())
            if cp.exists() and json.loads(cp.read_text()) != config:
                raise RuntimeError('Frozen configuration differs')
            a.write_json(cp,config)
            a.write_json(RUN/'reference.json',reference)
            a.write_json(RUN/'plateau_enabled.json',{'aligned_from_step':5000})
            clf=a.resnet18(weights=None,num_classes=10).cuda().eval()
            clf.load_state_dict(a.load(reference['classifier'])['model'])
            for p in clf.parameters(): p.requires_grad_(False)
            while True:
                done=[a.train_chunk(kind,'pixel',clf,reference,args) for kind in ('flow','diffusion')]
                if all(done): break
            a.status('completed',note='Both architecture ablations reached planned step budget; assess images separately.')
        except InterruptedError as exc:
            a.status('paused',reason=str(exc))
        except Exception as exc:
            a.status('error',error=repr(exc))
            raise

if __name__=='__main__': main()
