"""Pixel control for scratch CompVis LDM: identity first stage, 3-channel 256px input.
Unchanged U-Net width, depth, attention locations and class conditioning.
SDPA and non-reentrant checkpointing implement memory-efficient equivalent operations.
"""
import os,sys,time,json,argparse,subprocess,fcntl,math,gc
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as checkpoint_modern
import sd_scratch as s
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
import ldm.modules.attention as att
import ldm.modules.diffusionmodules.openaimodel as om
ROOT=Path('/data/ldh3122/imagenette_sd_pixel_v1')
def attention(self,x,context=None,mask=None):
 context=x if context is None else context;b,n,_=x.shape;h=self.heads
 q=self.to_q(x).view(b,n,h,-1).transpose(1,2)
 k=self.to_k(context).view(b,-1,h,q.shape[-1]).transpose(1,2)
 v=self.to_v(context).view(b,-1,h,q.shape[-1]).transpose(1,2)
 m=None if mask is None else mask.reshape(b,1,1,-1).bool()
 out=F.scaled_dot_product_attention(q,k,v,attn_mask=m,dropout_p=0.)
 return self.to_out(out.transpose(1,2).reshape(b,n,-1))
def checkpoint(fn,inputs,params,flag):
 return checkpoint_modern(fn,*inputs,use_reentrant=False) if flag else fn(*inputs)
def install():att.CrossAttention.forward=attention;att.checkpoint=checkpoint;om.checkpoint=checkpoint

def config():
 cfg=s.gen_config(None,1.);p=cfg.params;p.image_size=256;p.channels=3
 p.first_stage_config={'target':'ldm.models.autoencoder.IdentityFirstStage'}
 p.unet_config.params.in_channels=3;p.unet_config.params.out_channels=3;p.unet_config.params.use_checkpoint=True
 return cfg

def main(args):
 ROOT.mkdir(parents=True,exist_ok=True);s.ROOT=ROOT;os.chdir(ROOT)
 lock=open(ROOT/'run.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 torch.set_num_threads(8);torch.cuda.set_per_process_memory_fraction(.80);s.seed(42);install()
 cfg=config();OmegaConf.save(cfg,ROOT/'model.yaml');model=instantiate_from_config(cfg).cuda();model.logvar=model.logvar.cuda()
 params=list(model.model.parameters())+list(model.cond_stage_model.parameters());opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
 if args.smoke:
  x,y=next(iter(s.loader('train',1)));x=x.cuda();y=y.cuda();tick=time.monotonic()
  with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model(x,{'class':y})
  loss.backward()
  assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
  opt.step();model.model_ema(model.model);torch.cuda.synchronize()
  s.jwrite(ROOT/'smoke.json',dict(loss=float(loss),seconds=time.monotonic()-tick,peak_gib=torch.cuda.max_memory_allocated()/2**30,parameters=sum(p.numel() for p in params)))
  print('PIXEL SMOKE PASS',flush=True);return
 stage=ROOT/'diffusion';stage.mkdir(exist_ok=True);cnn=s.cnn_load()
 step=0;seconds=0.;start_epoch=0;start_update=0;last=stage/'last.pt'
 if last.exists():
  ck=torch.load(last,map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict']);opt.load_state_dict(ck['optimizer']);step=ck['step'];seconds=ck['train_seconds'];start_epoch=ck['epoch_index'];start_update=ck['next_update'];s.restore(ck['rng']);del ck
 meta=dict(resolution=256,space='pixel',first_stage='identity, no AE',effective_batch=32,microbatch=1,lr=1e-4,maximum_epochs=600,train_time_cap_seconds=51826,cap_reason='Prior official JiT pixel run wall time 14:23:46, provisional diagnostic cap; not a measured time-to-target for this model',target_accuracy=.95*754/947,target_note='Existing frozen CNN real validation accuracy 754/947; argmax metric, confidence-aware research protocol still separate',class_dropout=.1,initialization='random',attention='SDPA equivalent attention with non-reentrant checkpointing',gpu=0,checkpoint_every_updates=10,evaluation_every_updates=50,notes=['All U-Net sizes and attention locations match scratch latent model except input/output channels','Memory runtime differs from currently queued latent driver; time attribution needs matched runtime audit','AE/latent experiment continues independently on GPU1'])
 s.jwrite(ROOT/'config.json',meta)
 def save_state(epoch,next_update):
  s.save(last,dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),epoch_index=epoch,next_update=next_update,step=step,train_seconds=seconds,rng=s.rng()))
 def evaluate():
  r=s.rng();pixel_eval(model,step,cnn,count=10);s.restore(r)
  m=json.loads((ROOT/'generation'/f'step_{step:06d}'/'metrics.json').read_text())
  if m['accuracy']>=meta['target_accuracy']:
   r=s.rng();pixel_eval(model,step,cnn,count=100);s.restore(r)
   m=json.loads((ROOT/'generation'/f'step_{step:06d}'/'metrics.json').read_text())
   return m['accuracy']>=meta['target_accuracy']
  return False
 for epoch in range(start_epoch,600):
  dl=s.loader('train',1,epoch);it=iter(dl);updates=len(dl)//32;offset=start_update if epoch==start_epoch else 0
  if offset:
   r=s.rng()
   for _ in range(offset*32):next(it)
   s.restore(r)
  model.train()
  for update in range(offset,updates):
   tick=time.monotonic();opt.zero_grad(set_to_none=True);total=0.
   for micro in range(32):
    x,y=next(it);x=x.cuda(non_blocking=True);y=y.cuda();y=torch.where(torch.rand(len(y),device='cuda')<.1,10,y)
    with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model(x,{'class':y})
    if not torch.isfinite(loss):raise RuntimeError('nonfinite pixel loss')
    (loss/32).backward();total+=float(loss.detach())/32
   opt.step();model.model_ema(model.model);torch.cuda.synchronize();seconds+=time.monotonic()-tick;step+=1
   s.log('pixel',epoch=epoch+1,update=update+1,step=step,loss=total,train_seconds=seconds)
   final=seconds>=meta['train_time_cap_seconds'] or (ROOT/'STOP').exists()
   if step%10==0 or final:save_state(epoch,update+1)
   if step%50==0 or final:
    reached=evaluate();model.train()
    if reached or final:
     save_state(epoch,update+1);s.jwrite(ROOT/'complete.json',dict(step=step,train_seconds=seconds,target_reached=reached,reason='target' if reached else 'STOP' if (ROOT/'STOP').exists() else 'time_cap'));return
  save_state(epoch+1,0);del it,dl
 s.jwrite(ROOT/'complete.json',dict(step=step,train_seconds=seconds,reason='epoch_cap'))

@torch.no_grad()
def pixel_eval(model,step,cnn,count=10):
 from ldm.models.diffusion.plms import PLMSSampler
 from torchvision.utils import save_image
 model.eval();folder=ROOT/'generation'/f'step_{step:06d}';folder.mkdir(parents=True,exist_ok=True);sampler=PLMSSampler(model);results=[];tick=time.monotonic()
 with model.ema_scope():
  for seed in [31001,31002,31003]:
   s.seed(seed);images=[];correct=0
   for j in range(count):
    labels=torch.tensor([j%10],device='cuda');c=model.get_learned_conditioning({'class':labels});uc=model.get_learned_conditioning({'class':torch.full_like(labels,10)})
    with torch.autocast('cuda',dtype=torch.bfloat16):x,_=sampler.sample(S=50,conditioning=c,batch_size=1,shape=[3,256,256],verbose=False,unconditional_guidance_scale=3.,unconditional_conditioning=uc,eta=0.)
    x=x.float().clamp(-1,1);correct+=int((cnn(x).argmax(1)==labels).sum());images.append(x.cpu())
   save_image((torch.cat(images)+1)/2,folder/f'seed_{seed}.png',nrow=10);results.append(dict(seed=seed,correct=correct,total=count))
 s.jwrite(folder/'metrics.json',dict(seeds=results,accuracy=sum(r['correct'] for r in results)/(3*count),evaluation_seconds=time.monotonic()-tick,cfg=3.,steps=50,diagnostic_only=count<100))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--launch',action='store_true');args=p.parse_args()
 if args.launch:
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
  with open(ROOT/'train.log','a') as f:proc=subprocess.Popen([sys.executable,__file__],env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
  print(proc.pid)
 else:main(args)
