"""Scratch class-conditional CompVis LDM: AE -> reconstruction audit -> frozen AE + U-Net.
Official model/loss modules unchanged; experiment-specific single-GPU orchestration.
LPIPS/VGG are pretrained frozen loss networks, never initialization for AE/U-Net.
"""
import os,sys,json,time,random,math,subprocess,fcntl,argparse,gc
from pathlib import Path
ROOT=Path('/data/ldh3122/imagenette_sd_scratch_v1')
UP=Path('/data/ldh3122/imagenette_sd_v1/upstream')
BASE=Path(__file__).resolve().parents[1]
os.environ.setdefault('TORCH_HOME',str(ROOT/'torch_cache'))
sys.path.insert(0,str(UP))
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from torchvision.utils import save_image
from torchvision import models
from ldm.util import instantiate_from_config
from ldm.models.diffusion.plms import PLMSSampler
sys.path.append('/data/ldh3122/imagenette_jit256_v1/upstream')
from util.crop import center_crop_arr
AE_EPOCHS=100
GEN_EPOCHS=600

def jwrite(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def save(p,x):
 t=p.with_suffix('.tmp');torch.save(x,t);t.replace(p)
def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def rng():return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),python=random.getstate(),numpy=np.random.get_state())
def restore(r):torch.set_rng_state(r['torch']);torch.cuda.set_rng_state_all(r['cuda']);random.setstate(r['python']);np.random.set_state(r['numpy'])
def log(stage,**kw):
 v=dict(stage=stage,time=time.time(),**kw);jwrite(ROOT/'status.json',v)
 with open(ROOT/f'{stage}.jsonl','a') as f:f.write(json.dumps(v)+'\n')
 print(v,flush=True)
class Images(Dataset):
 def __init__(self,split,augment=False):self.rows=json.loads((BASE/'manifests/split.json').read_text())['splits'][split];self.augment=augment
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i]
  with Image.open(BASE/'data/imagenette2-320'/r['path']) as im:
   im=center_crop_arr(im.convert('RGB'),256)
   if self.augment and torch.rand(())<.5:im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
   x=pil_to_tensor(im).float()/127.5-1
  return x,r['label']
def loader(split,bs,epoch=0):return DataLoader(Images(split,split=='train'),batch_size=bs,shuffle=split=='train',drop_last=split=='train',num_workers=4,pin_memory=True,generator=torch.Generator().manual_seed(42+epoch))
def ae_config(loss=True):
 c=OmegaConf.load(UP/'configs/autoencoder/autoencoder_kl_32x32x4.yaml').model
 if loss:c.params.lossconfig.params.disc_start=5000
 else:c.params.lossconfig={'target':'torch.nn.Identity'}
 return c
def gen_config(ae_path,scale):
 c=OmegaConf.load(UP/'configs/stable-diffusion/v1-inference.yaml').model
 p=c.params;p.first_stage_key='image';p.cond_stage_key='class';p.cond_stage_trainable=True;p.image_size=32;p.scale_factor=scale;p.use_ema=True
 p.cond_stage_config={'target':'ldm.modules.encoders.modules.ClassEmbedder','params':{'embed_dim':768,'n_classes':11,'key':'class'}}
 p.first_stage_config=ae_config(False)
 if ae_path is not None:p.first_stage_config.params.ckpt_path=str(ae_path)
 # Disable legacy activation checkpointing: its recompute does not preserve AMP context.
 p.unet_config.params.use_checkpoint=False
 if 'scheduler_config' in p:del p.scheduler_config
 return c
def cnn_load():
 c=models.resnet18(weights=None,num_classes=10).cuda().eval()
 c.load_state_dict(torch.load(BASE/'artifacts/classifier_256_resnet18_scratch_seed42/best.pt',map_location='cpu',weights_only=False)['model']);return c
@torch.no_grad()
def ae_eval(ae,epoch,cnn):
 ae.eval();sq=0.;ma=0.;n=0;correct=0;original_correct=0;examples={}
 for x,y in loader('validation',8):
  x=x.cuda();recon=ae.decode(ae.encode(x).mode()).clamp(-1,1)
  sq+=float(((recon-x)/2).square().mean((1,2,3)).sum());ma+=float(((recon-x)/2).abs().mean((1,2,3)).sum());n+=len(x)
  correct+=int((cnn(recon).argmax(1).cpu()==y).sum());original_correct+=int((cnn(x).argmax(1).cpu()==y).sum())
  for i,label in enumerate(y.tolist()):
   if label not in examples:examples[label]=(x[i].cpu(),recon[i].cpu())
 folder=ROOT/'ae_evaluations'/f'epoch_{epoch:04d}';folder.mkdir(parents=True,exist_ok=True)
 save_image((torch.stack([examples[i][j] for j in [0,1] for i in range(10)])+1)/2,folder/'original_reconstruction.png',nrow=10)
 result=dict(epoch=epoch,images=n,psnr=-10*math.log10(sq/n),mae=ma/n,reconstructed_cnn_accuracy=correct/n,original_cnn_accuracy=original_correct/n)
 jwrite(folder/'metrics.json',result);print('AE_EVAL',result,flush=True);return result

def train_ae():
 stage=ROOT/'ae';stage.mkdir(exist_ok=True);seed(42)
 model=instantiate_from_config(ae_config()).cuda();model.learning_rate=7.2e-5
 opts,_=model.configure_optimizers();opt,disc=opts
 start=0;step=0;seconds=0.;best=float('inf')
 last=stage/'last.pt'
 if last.exists():
  ck=torch.load(last,map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict']);opt.load_state_dict(ck['optimizer']);disc.load_state_dict(ck['discriminator_optimizer']);start=ck['epoch'];step=ck['step'];seconds=ck['train_seconds'];best=ck['best'];restore(ck['rng']);del ck
 cnn=cnn_load()
 for epoch in range(start,AE_EPOCHS):
  model.train();model.loss.perceptual_loss.eval();batches=0
  dl=loader('train',8,epoch);it=iter(dl)
  for update in range(len(dl)//2):
   tick=time.monotonic();opt.zero_grad(set_to_none=True);disc.zero_grad(set_to_none=True);total=0.;rec=0.
   for micro in range(2):
    x,_=next(it);x=x.cuda(non_blocking=True)
    recon,posterior=model(x)
    # Frozen discriminator for AE gradients; retain gradients through its inputs.
    for p in model.loss.discriminator.parameters():p.requires_grad_(False)
    loss,stats=model.loss(x,recon,posterior,0,step,last_layer=model.get_last_layer())
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite AE loss')
    (loss/2).backward();total+=float(loss)/2;rec+=float(stats['train/rec_loss'])/2
    for p in model.loss.discriminator.parameters():p.requires_grad_(True)
    if step>=5000:
     dloss,_=model.loss(x,recon.detach(),posterior,1,step,last_layer=model.get_last_layer());(dloss/2).backward()
   opt.step()
   if step>=5000:disc.step()
   model.loss.logvar.grad=None
   torch.cuda.synchronize();seconds+=time.monotonic()-tick;step+=1
   if step%10==0 or step==1:log('ae',epoch=epoch+1,step=step,loss=total,reconstruction_loss=rec,train_seconds=seconds)
  del it,dl
  if epoch==0 or (epoch+1)%5==0:
   r=rng();metric=ae_eval(model,epoch+1,cnn);restore(r)
   if metric['mae']<best:
    best=metric['mae'];save(stage/'best.ckpt',{'state_dict':{k:v for k,v in model.state_dict().items() if not k.startswith('loss.')},'epoch':epoch+1,'metric':metric})
  save(last,dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),discriminator_optimizer=disc.state_dict(),epoch=epoch+1,step=step,train_seconds=seconds,best=best,rng=rng()))
  if (ROOT/'STOP').exists():return False
 jwrite(stage/'complete.json',dict(epoch=AE_EPOCHS,step=step,train_seconds=seconds));return True

@torch.no_grad()
def scale_from_train(ae):
 total=0.;squares=0.;n=0;seed(123)
 for i,(x,y) in enumerate(loader('train',8)):
  z=ae.encode(x.cuda()).sample().double();total+=float(z.sum());squares+=float(z.square().sum());n+=z.numel()
  if i==63:break
 std=math.sqrt(squares/n-(total/n)**2)
 if not math.isfinite(std) or std<=0:raise RuntimeError('Invalid latent scale')
 return 1/std
@torch.no_grad()
def gen_eval(model,epoch,cnn):
 model.eval();folder=ROOT/'generation'/f'epoch_{epoch:04d}';folder.mkdir(parents=True,exist_ok=True);results=[]
 sampler=PLMSSampler(model)
 with model.ema_scope():
  for s in [31001,31002,31003]:
   seed(s);images=[];correct=0
   for j in range(0,100,2):
    labels=torch.arange(j,j+2,device='cuda')%10
    c=model.get_learned_conditioning({'class':labels});uc=model.get_learned_conditioning({'class':torch.full_like(labels,10)})
    with torch.autocast('cuda',dtype=torch.bfloat16):
     z,_=sampler.sample(S=50,conditioning=c,batch_size=2,shape=[4,32,32],verbose=False,unconditional_guidance_scale=3.,unconditional_conditioning=uc,eta=0.)
    x=model.decode_first_stage(z.float()).clamp(-1,1);correct+=int((cnn(x).argmax(1)==labels).sum());images.append(x.cpu())
   save_image((torch.cat(images)+1)/2,folder/f'seed_{s}.png',nrow=10);results.append(dict(seed=s,correct=correct,total=100))
 jwrite(folder/'metrics.json',dict(seeds=results,accuracy=sum(r['correct'] for r in results)/300,cfg=3.,steps=50))

def train_gen():
 seed(42);stage=ROOT/'diffusion';stage.mkdir(exist_ok=True)
 # The only model checkpoint read is our just-trained AE, never SD pretrained weights.
 ae=instantiate_from_config(ae_config(False)).cuda().eval()
 ae.load_state_dict(torch.load(ROOT/'ae/best.ckpt',map_location='cpu',weights_only=False)['state_dict'])
 scale=scale_from_train(ae);del ae;gc.collect();torch.cuda.empty_cache();seed(42)
 cfg=gen_config(ROOT/'ae/best.ckpt',scale);OmegaConf.save(cfg,stage/'model.yaml')
 model=instantiate_from_config(cfg).cuda()
 model.logvar=model.logvar.cuda()
 for module in model.modules():
  if module.__class__.__name__=='BasicTransformerBlock':module.checkpoint=False
 params=list(model.model.parameters())+list(model.cond_stage_model.parameters());opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
 cnn=cnn_load();start=0;step=0;seconds=0.;last=stage/'last.pt'
 if last.exists():
  ck=torch.load(last,map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict']);opt.load_state_dict(ck['optimizer']);start=ck['epoch'];step=ck['step'];seconds=ck['train_seconds'];restore(ck['rng']);del ck
 for epoch in range(start,GEN_EPOCHS):
  model.train();dl=loader('train',2,epoch);it=iter(dl)
  for update in range(len(dl)//16):
   tick=time.monotonic();opt.zero_grad(set_to_none=True);total=0.
   for micro in range(16):
    x,labels=next(it);x=x.cuda(non_blocking=True);labels=labels.cuda()
    with torch.no_grad():z=model.get_first_stage_encoding(model.encode_first_stage(x))
    labels=torch.where(torch.rand(len(labels),device='cuda')<.1,10,labels)
    with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model(z,{'class':labels})
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite diffusion loss')
    (loss/16).backward();total+=float(loss)/16
   opt.step();model.model_ema(model.model);torch.cuda.synchronize();seconds+=time.monotonic()-tick;step+=1
   if step%10==0 or step==1:log('diffusion',epoch=epoch+1,step=step,loss=total,train_seconds=seconds)
  del it,dl
  save(last,dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1,step=step,train_seconds=seconds,rng=rng()))
  if (epoch+1)%50==0 or epoch==0:
   archive=stage/f'epoch_{epoch+1:04d}.pt'
   if not archive.exists():os.link(last,archive)
   r=rng();gen_eval(model,epoch+1,cnn);restore(r)
  if (ROOT/'STOP').exists():return
 jwrite(ROOT/'complete.json',dict(completed_at=time.time(),diffusion_train_seconds=seconds,step=step))

def smoke():
 seed(42);model=instantiate_from_config(ae_config()).cuda();model.learning_rate=7.2e-5;opts,_=model.configure_optimizers();opt=opts[0]
 x,_=next(iter(loader('train',8)));x=x.cuda();tick=time.monotonic();recon,posterior=model(x)
 loss,_=model.loss(x,recon,posterior,0,0,last_layer=model.get_last_layer());loss.backward();opt.step();torch.cuda.synchronize()
 assert torch.isfinite(loss);assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
 jwrite(ROOT/'ae_smoke.json',dict(loss=float(loss),seconds=time.monotonic()-tick,peak_gib=torch.cuda.max_memory_allocated()/2**30));print('AE smoke passed',flush=True)

def gen_smoke():
 seed(42);model=instantiate_from_config(gen_config(None,1.)).cuda();model.logvar=model.logvar.cuda()
 for module in model.modules():
  if module.__class__.__name__=='BasicTransformerBlock':module.checkpoint=False
 params=list(model.model.parameters())+list(model.cond_stage_model.parameters())
 opt=torch.optim.AdamW(params,lr=1e-4)
 z=torch.randn(2,4,32,32,device='cuda');labels=torch.tensor([0,1],device='cuda');tick=time.monotonic()
 with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model(z,{'class':labels})
 loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
 opt.step();model.model_ema(model.model);torch.cuda.synchronize()
 jwrite(ROOT/'diffusion_smoke.json',dict(loss=float(loss),seconds=time.monotonic()-tick,peak_gib=torch.cuda.max_memory_allocated()/2**30));print('Diffusion smoke passed',flush=True)

def main():
 os.chdir(ROOT);torch.set_num_threads(8);seed(42)
 lock=open(ROOT/'run.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if args.smoke:smoke();return
 if args.gen_smoke:gen_smoke();return
 meta=dict(ae_epochs=AE_EPOCHS,diffusion_epochs=GEN_EPOCHS,resolution=256,latent_shape=[4,32,32],train_images=8522,validation_images=947,seed=42,ae_effective_batch=16,diffusion_effective_batch=32,ae_lr=7.2e-5,diffusion_lr=1e-4,ae_disc_start=5000,ae_initialization='random',unet_initialization='random',conditioning='random trainable 11-entry class embedding (10 classes + null), no CLIP',external_pretraining='Frozen VGG/LPIPS in AE loss and frozen evaluation CNN only',upstream_commit=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip(),notes=['Official CompVis AutoencoderKL, reconstruction/adversarial/KL loss and SD v1 U-Net modules unchanged','Custom dataset and orchestration; not an exact SD text-to-image recipe reproduction','AE best checkpoint selected by validation MAE','Latent scale estimated from training data, not SD pretrained scaling constant','AE time and diffusion time recorded separately; this is not yet a matched pixel/latent comparison'])
 jwrite(ROOT/'config.json',meta)
 if not (ROOT/'ae/complete.json').exists():
  if not train_ae():return
 gc.collect();torch.cuda.empty_cache();train_gen()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--gen-smoke',action='store_true');args=p.parse_args()
 if args.launch:
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='1',PYTHONUNBUFFERED='1',TORCH_HOME=str(ROOT/'torch_cache'))
  with open(ROOT/'train.log','a') as f:
   proc=subprocess.Popen([sys.executable,__file__],env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
  print(proc.pid)
 else:main()
