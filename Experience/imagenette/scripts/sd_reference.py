"""Official CompVis model + PLMS sampler, fixed Imagenette class prompts; no finetuning."""
import os,sys,json,time,subprocess,argparse,fcntl,hashlib
from pathlib import Path
ROOT=Path('/data/ldh3122/imagenette_sd_v1'); UP=ROOT/'upstream'
os.environ.setdefault('HF_HOME',str(ROOT/'hf_cache')); os.environ.setdefault('TORCH_HOME',str(ROOT/'torch_cache'))
sys.path.insert(0,str(UP))
import torch
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from ldm.models.diffusion.plms import PLMSSampler
from torchvision.utils import save_image
from torchvision import models
BASE=Path(__file__).resolve().parents[1]
PROMPTS=['a photo of a tench fish','a photo of an English springer spaniel','a photo of a cassette player','a photo of a chain saw','a photo of a church','a photo of a French horn','a photo of a garbage truck','a photo of a gas pump','a photo of a golf ball','a photo of a parachute']
def main():
 lock=open(ROOT/'reference.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 torch.set_num_threads(8)
 cfg=OmegaConf.load(UP/'configs/stable-diffusion/v1-inference.yaml')
 cfg.model.params.cond_stage_config.params={'version':str(ROOT/'clip')}
 model=instantiate_from_config(cfg.model)
 ck=torch.load(ROOT/'sd-v1-4.ckpt',map_location='cpu',weights_only=False)
 missing,unexpected=model.load_state_dict(ck['state_dict'],strict=False)
 if missing: raise RuntimeError(f'Missing model weights: {missing}')
 del ck
 model=model.cuda().eval(); sampler=PLMSSampler(model)
 cnn=models.resnet18(weights=None,num_classes=10).cuda().eval()
 cnn.load_state_dict(torch.load(BASE/'artifacts/classifier_256_resnet18_scratch_seed42/best.pt',map_location='cpu',weights_only=False)['model'])
 out=ROOT/'pretrained_reference_512';out.mkdir(exist_ok=True)
 meta=dict(pretrained=True,training_performed=False,model='CompVis SD v1.4',resolution=512,sampler='official PLMS',steps=50,cfg=7.5,prompts=PROMPTS,seeds=[31001,31002,31003],upstream_commit=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip(),checkpoint_revision='f0bb45b49990512c454cf2c5670b0952ef2f9c71',classifier_input='512 generated pixels resized to 256, range [-1,1]',note='External LAION pretraining; not a scratch training-time comparison',unexpected_checkpoint_keys=unexpected)
 (out/'config.json').write_text(json.dumps(meta,indent=2))
 results=[];start=time.monotonic()
 with torch.no_grad(),torch.autocast('cuda'):
  uc=model.get_learned_conditioning(['']*5)
  for seed in meta['seeds']:
   torch.manual_seed(seed);torch.cuda.manual_seed_all(seed); images=[];correct=0;per=[0]*10
   for j in range(0,100,5):
    labels=torch.arange(j,j+5,device='cuda')%10
    c=model.get_learned_conditioning([PROMPTS[int(i)] for i in labels])
    z,_=sampler.sample(S=50,conditioning=c,batch_size=5,shape=[4,64,64],verbose=False,unconditional_guidance_scale=7.5,unconditional_conditioning=uc,eta=0.)
    x=model.decode_first_stage(z).float().clamp(-1,1)
    if not torch.isfinite(x).all(): raise RuntimeError('nonfinite samples')
    y=torch.nn.functional.interpolate(x,size=(256,256),mode='bilinear',align_corners=False,antialias=True)
    with torch.autocast('cuda',enabled=False): pred=cnn(y.float()).argmax(1)
    hits=(pred==labels)
    correct+=int(hits.sum())
    for l,h in zip(labels.tolist(),hits.tolist()):per[l]+=int(h)
    images.append(x.cpu())
    (out/'status.json').write_text(json.dumps(dict(seed=seed,images_completed=j+5,elapsed_seconds=time.monotonic()-start)))
   x=torch.cat(images);save_image((x+1)/2,out/f'seed_{seed}.png',nrow=10)
   torch.save(dict(images=x,labels=torch.arange(100)%10),out/f'seed_{seed}.pt')
   results.append(dict(seed=seed,correct=correct,total=100,per_class_correct=per));print('SEED RESULT',results[-1],flush=True)
 (out/'metrics.json').write_text(json.dumps(dict(seeds=results,accuracy=sum(r['correct'] for r in results)/300,wall_seconds=time.monotonic()-start),indent=2))
 # AE reconstruction diagnostic: fixed validation images, one per class, 256px.
 from PIL import Image
 from torchvision.transforms.functional import pil_to_tensor
 sys.path.insert(0,'/data/ldh3122/imagenette_jit256_v1/upstream')
 from util.crop import center_crop_arr
 manifest=json.loads((BASE/'manifests/split.json').read_text()); chosen=[]
 for label in range(10):
  row=next(r for r in manifest['splits']['validation'] if r['label']==label)
  with Image.open(BASE/'data/imagenette2-320'/row['path']) as im: chosen.append(pil_to_tensor(center_crop_arr(im.convert('RGB'),256)))
 x=torch.stack(chosen).cuda().float()/127.5-1
 with torch.no_grad(),torch.autocast('cuda'):
  z=model.encode_first_stage(x).mode()*model.scale_factor
  recon=model.decode_first_stage(z).float().clamp(-1,1)
 save_image((torch.cat([x,recon])+1)/2,out/'original_and_ae_reconstruction.png',nrow=10)
 (ROOT/'reference_complete.json').write_text(json.dumps(dict(completed_at=time.time())))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
 if a.launch:
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='1',PYTHONUNBUFFERED='1',HF_HOME=str(ROOT/'hf_cache'),TORCH_HOME=str(ROOT/'torch_cache'))
  with open(ROOT/'reference.log','a') as log:
   proc=subprocess.Popen([sys.executable,__file__],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
  print(proc.pid)
 else:main()
