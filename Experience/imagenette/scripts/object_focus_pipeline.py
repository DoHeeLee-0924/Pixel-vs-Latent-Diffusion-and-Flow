"""Detached preprocessing -> quality checks -> six matched pixel experiments."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE=Path('/data/ldh3122/imagenette_object_focus_v1')
HERE=Path(__file__).resolve().parent

def status(stage,**extra):
    record=dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**extra)
    tmp=BASE/'pipeline_status.tmp';tmp.write_text(json.dumps(record,indent=2));tmp.replace(BASE/'pipeline_status.json')
    print(json.dumps(record),flush=True)

def audit_ae():
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from torchvision.utils import save_image
    import automatic as a
    torch.set_num_threads(4)
    ae=a.AE(3,4,64,width=64,img=256,kl=True).cuda().eval()
    ae.load_state_dict(a.load(a.ROOT/'artifacts/ae_256_z4x64_w64_seed42/best.pt')['model'])
    out=BASE/'ae_precheck';out.mkdir(exist_ok=True);report={}
    positions=[c*100+j for c in range(10) for j in range(3)]
    with torch.inference_mode():
        for condition in ['original','crop','isolated']:
            x=torch.stack([to_tensor(Image.open(BASE/'dataset'/condition/f'{pos:04d}.png').convert('RGB'))*2-1 for pos in positions]).cuda()
            rec=torch.cat([ae(x[j:j+5]) for j in range(0,len(x),5)])
            if not torch.isfinite(rec).all():raise RuntimeError('Nonfinite AE reconstruction')
            mse=(x-rec).square().flatten(1).mean(1)
            report[condition]=dict(n=len(x),mse=mse.mean().item(),mean_psnr=(10*torch.log10(4/mse.clamp_min(1e-12))).mean().item())
            save_image(torch.stack([x,rec],dim=1).flatten(0,1),out/f'{condition}_reconstruction.png',nrow=6,normalize=True,value_range=(-1,1))
    a.write_json(out/'summary.json',dict(results=report,scope='30-image reconstruction precheck only; no latent generative training; PSNR across preprocessing conditions is not comparable'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');args=p.parse_args();BASE.mkdir(exist_ok=True)
    if args.launch:
        with (BASE/'launch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with (BASE/'pipeline.lock').open('a') as active:fcntl.flock(active,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (BASE/'pipeline.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,'-u',__file__],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='1'),cwd=HERE.parents[2],start_new_session=True)
            (BASE/'pid').write_text(str(proc.pid));print(json.dumps(dict(pid=proc.pid,root=str(BASE))))
        return
    with (BASE/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if (BASE/'STOP').exists():raise RuntimeError('STOP exists')
            if not (BASE/'pilot_review.json').exists():raise RuntimeError('Missing pilot visual review')
            status('preparing_dataset',total=1000)
            if not (BASE/'dataset/manifest.json').exists():
                subprocess.run([sys.executable,'-u',str(HERE/'object_focus_prepare.py')],check=True)
            manifest=json.loads((BASE/'dataset/manifest.json').read_text())
            records=manifest['records']
            assert len(records)==1000 and [r['position'] for r in records]==list(range(1000))
            counts={c:sum(not r['applied'] for r in records if r['label']==c) for c in range(10)}
            if manifest['fallback_count']>300 or max(counts.values())>60:
                raise RuntimeError(f'Too many automatic mask failures; review before training: {counts}')
            review=dict(pilot_review=json.loads((BASE/'pilot_review.json').read_text()),fallback_count=manifest['fallback_count'],
                per_class_fallback=counts,all_1000_visually_reviewed=False,
                warning='Exploratory pseudo-mask experiment. Partial objects and segmentation errors remain possible. No examples dropped.',
                manifest_sha256=hashlib.sha256((BASE/'dataset/manifest.json').read_bytes()).hexdigest())
            (BASE/'dataset/quality_review.json').write_text(json.dumps(review,indent=2))
            status('ae_reconstruction_precheck',fallback_count=manifest['fallback_count'])
            audit_ae()
            status('pixel_training',runs=6,steps_per_run=20000)
            subprocess.run([sys.executable,'-u',str(HERE/'object_focus_train.py')],check=True)
            status('completed',note='Pixel comparison complete; AE precheck saved, latent generation not launched.')
        except Exception as e:status('error',error=repr(e));raise

if __name__=='__main__':main()
