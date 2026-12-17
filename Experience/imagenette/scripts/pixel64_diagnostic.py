"""Paired Imagenette 64px diagnostic, preserving expanded U-Net topology.
Frozen 256px CNN receives upsampled 64px images; recalibrate validation
reference on identically degraded real inputs. CNN remains secondary to visuals.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import automatic as a

RUN=a.ROOT/'artifacts/pixel64_diagnostic_v1'

class UpsampledClassifier(torch.nn.Module):
    def __init__(self, classifier):
        super().__init__(); self.classifier=classifier
    def forward(self,x):
        return self.classifier(F.interpolate(x,size=(256,256),mode='bicubic',align_corners=False).clamp(-1,1))

@torch.no_grad()
def reference_score(clf,args,path):
    hits=n=0;conf=[]
    for x,y in DataLoader(a.Images('validation',size=64),batch_size=16):
        p=clf(x.cuda()).softmax(1);hits+=int((p.argmax(1)==y.cuda()).sum());n+=len(y)
        conf.extend(p.max(1).values.cpu().tolist())
    return dict(accuracy=hits/n,n=n,target=.95*hits/n,confidence_q05=torch.tensor(conf).quantile(.05).item(),
                classifier=str(path),split='validation',evaluation_input='64px bicubic-upsampled to256, clamped [-1,1]',
                note='resolution-specific diagnostic reference, not original256 target')

def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--smoke',action='store_true');o=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    if o.launch:
        with (RUN/'launch.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with (RUN/'pipeline.lock').open('a') as w:fcntl.flock(w,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (RUN/'pipeline.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,'-u',__file__],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1'),cwd=a.PROJECT)
            (RUN/'pid').write_text(str(proc.pid));print(json.dumps(dict(pid=proc.pid,run=str(RUN))))
        return
    torch.set_num_threads(4);a.RUN=RUN
    args=argparse.Namespace(device='cuda:0',seed=42,batch=16,base=64,interval=5000,scan=1000,confirm=10000,nfe=100,
        mult=(1,2,2,2,2),attn_res=(4,2),image_size=64,max_steps=110000,stop_on_target=False)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if o.smoke:
        from gm.unet import Attn
        torch.manual_seed(42)
        net=a.UNet(in_ch=3,base=64,mult=args.mult,num_res=2,attn_res=args.attn_res,img_size=64).cuda()
        x=torch.stack([a.Images('train',size=64)[i][0] for i in range(16)]).cuda();y=torch.arange(16,device='cuda')%10
        results={}
        for method in [a.FlowMatching(device='cuda'),a.Diffusion(device='cuda')]:
            net.zero_grad(set_to_none=True);loss=method.training_loss(net,x,y);loss.backward()
            assert torch.isfinite(loss) and all(v.grad is None or torch.isfinite(v.grad).all() for v in net.parameters())
            net.eval()
            with torch.no_grad():
                samples,_=method.sample(net,(2,3,64,64),y=y[:2],steps=4)
                assert samples.shape==(2,3,64,64) and torch.isfinite(samples).all()
            net.train();results[method.NAME]=loss.item()
        results.update(params=sum(p.numel() for p in net.parameters()),attention_modules=sum(isinstance(m,Attn) for m in net.modules()))
        a.write_json(RUN/'smoke.json',results);print(results);return
    with (RUN/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if (RUN/'STOP').exists():raise InterruptedError('STOP requested')
            original=json.loads((a.ROOT/'artifacts/automatic_v1/reference.json').read_text());cp=original['classifier']
            config=json.loads(json.dumps(vars(args)))
            config.update(manifest_sha256=hashlib.sha256(a.MANIFEST.read_bytes()).hexdigest(),
                classifier_sha256=hashlib.sha256(open(cp,'rb').read()).hexdigest(),physical_gpu=1,
                data='same train/validation split, same256 center crop then bicubic64',
                model='same expanded topology and parameter count, attention at corresponding relative levels (4,2 vs16,8)',
                objective='baseline diffusion cosine-v-zeroSNR / RF uniform; no schedule shift or multiscale loss',
                stop='110000 updates each; CNN target is diagnostic only',original256_target=original['target'],test_accessed=False)
            cf=RUN/'config.json'
            if cf.exists() and json.loads(cf.read_text())!=config:raise RuntimeError('Frozen config differs')
            a.write_json(cf,config)
            net=a.resnet18(weights=None,num_classes=10).cuda().eval();net.load_state_dict(a.load(cp)['model'])
            clf=UpsampledClassifier(net).eval()
            for param in clf.parameters():param.requires_grad_(False)
            rp=RUN/'reference.json'
            if rp.exists():ref=json.loads(rp.read_text())
            else:
                a.status('validation_reference');ref=reference_score(clf,args,cp);a.write_json(rp,ref)
            a.write_json(RUN/'plateau_enabled.json',dict(aligned_from_step=5000))
            while True:
                done=[a.train_chunk(k,'pixel',clf,ref,args) for k in ['flow','diffusion']]
                if all(done):break
            a.status('completed')
        except InterruptedError as e:a.status('paused',reason=str(e))
        except Exception as e:
            a.status('error',error=repr(e));raise

if __name__=='__main__':main()
