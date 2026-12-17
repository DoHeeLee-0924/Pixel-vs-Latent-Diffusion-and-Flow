"""Paired 20k->30k ADM continuation: label dropout 0 vs .1; EMA CFG sweep.
Source optimizer and RNG are preserved. No evaluator gradients enter training.
"""
import argparse,fcntl,gc,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision.utils import save_image
import official_adm64 as src
import automatic as a
BASE=src.BASE/'cfg_v1'
SOURCE=src.RUN/'resume_step_000020000.pt'
SCALES=[1.,1.5,2.,3.]

def status(root,stage,**kw):
 row=dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**kw)
 a.write_json(root/'status.json',row);print(json.dumps(row),flush=True)

def guided(net,x,t,y,scale):
 conditional=net(x,t,y=y)
 if scale==1.:return conditional
 unconditional=net(x,t,y=torch.full_like(y,10))
 # Only epsilon is guided. Learned variance remains the conditional output.
 eps=unconditional[:,:3]+scale*(conditional[:,:3]-unconditional[:,:3])
 return torch.cat([eps,conditional[:,3:]],dim=1)

def extend(tensor):
 return torch.cat([tensor,tensor.mean(0,keepdim=True)],dim=0)

def config():
 return dict(source=str(SOURCE),source_step=20000,target_step=30000,additional_steps=10000,
  upstream_commit=src.COMMIT,source_config=json.loads((src.RUN/'config.json').read_text()),
  arms={'control':0.,'cfg':.1},null_label=10,null_initialization='mean of ten class embeddings, separately for raw and EMA',
  optimizer='original state retained; new null embedding moments zero; lr2e-4 unchanged',
  effective_batch=16,microbatch=2,ema='source EMA retained, absolute step used',
  dropout_rng_seed=77101,eval_seeds=src.SEEDS,eval_n_per_seed=100,eval_interval=5000,
  eval_weights='EMA; raw weights also archived',scales=SCALES,scale_definition='eps_uncond + scale*(eps_cond-eps_uncond); scale1 is conditional',
  sampling_steps=100,variance='conditional learned variance, no guidance',
  control_architecture='same 11-row embedding; null row never used in control training',
  safeguards='training RNG restored after eval; label masks use separate CPU generator; same data/t/noise streams across arms',
  scope='same 1000-image subset; CNN agreement is not morphology or generalization; no classifier guidance')

@torch.no_grad()
def evaluate(root,arm,net,ema,truth,step,seconds):
 folder=root/f'step_{step:09d}';folder.mkdir(exist_ok=True)
 raw={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
 a.save(folder/'weights.pt',dict(model=raw,ema={k:v.cpu() for k,v in ema.state_dict().items()},step=step,additional_train_seconds=seconds))
 results=[];start=time.perf_counter()
 try:
  with torch.random.fork_rng(devices=[0]):
   clf=resnet18(weights=None,num_classes=10).cuda().eval()
   clf.load_state_dict(a.load(a.ROOT/'artifacts/classifier_256_resnet18_scratch_seed42/best.pt')['model'])
   ema.copy_to(net);net.eval()
   sampler=src.official.create_gaussian_diffusion(steps=1000,learn_sigma=True,noise_schedule='cosine',timestep_respacing='100')
   for scale in (SCALES if arm=='cfg' else [1.]):
    for seed in src.SEEDS:
     if (BASE/'STOP').exists():raise InterruptedError('STOP during evaluation')
     torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
     g=torch.Generator(device='cuda').manual_seed(seed)
     labels=torch.arange(10,device='cuda').repeat(10);images=[]
     for i in range(0,100,2):
      if (BASE/'STOP').exists():raise InterruptedError('STOP during sampling')
      noise=torch.randn(2,3,64,64,device='cuda',generator=g)
      def model(x,t,y):return guided(net,x,t,y,scale)
      images.append(sampler.p_sample_loop(model,noise.shape,noise=noise,model_kwargs={'y':labels[i:i+2]},device='cuda').clamp(-1,1))
      if i%20==0:status(root,'evaluating',arm=arm,step=step,scale=scale,seed=seed,images_completed=i+2)
     x=torch.cat(images)
     if not torch.isfinite(x).all():raise RuntimeError('Nonfinite samples')
     pred=[]
     for i in range(0,100,20):
      z=F.interpolate(x[i:i+20],(256,256),mode='bicubic',align_corners=False).clamp(-1,1)
      pred.append(clf(z).argmax(1))
     pred=torch.cat(pred);nearest=torch.empty(100,dtype=torch.long,device='cuda');mse=torch.empty(100,device='cuda');diversity=[]
     for c in range(10):
      sel=labels==c;targets=truth[c*100:(c+1)*100]
      distances=(x[sel,None]-targets[None]).square().flatten(2).mean(2)
      mse[sel],indices=distances.min(1);nearest[sel]=indices+c*100
      diversity.append(x[sel].var(0,unbiased=False).mean().item())
     prefix=f'cfg{scale:g}_seed{seed}'
     save_image(x,folder/f'{prefix}_all100.png',nrow=10,normalize=True,value_range=(-1,1))
     save_image(torch.cat([truth[nearest[:10]],x[:10]]),folder/f'{prefix}_nearest.png',nrow=10,normalize=True,value_range=(-1,1))
     a.save(folder/f'{prefix}_samples.pt',dict(images=x.half().cpu(),labels=labels.cpu(),predictions=pred.cpu(),nearest_indices=nearest.cpu()))
     row=dict(scale=scale,seed=seed,n=100,cnn_accuracy=pred.eq(labels).float().mean().item(),per_class_accuracy=[pred[labels==c].eq(c).float().mean().item() for c in range(10)],nearest_unique=len(nearest.unique()),nearest_psnr=(10*torch.log10(4/mse.clamp_min(1e-12))).mean().item(),within_class_pixel_variance=diversity)
     results.append(row);a.write_json(folder/'partial_results.json',results)
     status(root,'evaluating',arm=arm,step=step,**row)
   if arm=='cfg':
    for seed in src.SEEDS:
     parts=[a.load(folder/f'cfg{s:g}_seed{seed}_samples.pt')['images'][:10].float() for s in SCALES]
     save_image(torch.cat(parts),folder/f'scale_comparison_seed{seed}.png',nrow=10,normalize=True,value_range=(-1,1))
  a.write_json(folder/'summary.json',dict(arm=arm,step=step,additional_train_seconds=seconds,evaluation_seconds=time.perf_counter()-start,results=results,warning='Pixel variance/nearest PSNR are diagnostics, not semantic diversity or morphology scores.'))
 finally:
  net.load_state_dict(raw);net.train()

def worker(arm,until,smoke):
 root=BASE/('smoke_'+arm if smoke else arm);root.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;torch.backends.cuda.preferred_blas_library('cublaslt')
 expected=config()
 if not SOURCE.exists():raise RuntimeError('Source missing')
 if subprocess.check_output(['git','-C',str(src.UPSTREAM),'rev-parse','HEAD'],text=True).strip()!=src.COMMIT:raise RuntimeError('Wrong upstream commit')
 cp=root/'config.json'
 if cp.exists() and json.loads(cp.read_text())!=expected:raise RuntimeError('Frozen config changed')
 a.write_json(cp,expected)
 status(root,'loading',arm=arm)
 data=a.load(src.DATA);truth=data['original'].cuda();assert data['labels'].tolist()==[c for c in range(10) for _ in range(100)];del data
 if hashlib.sha256(src.DATA.read_bytes()).hexdigest()!=expected['source_config']['dataset_sha256']:raise RuntimeError('Dataset changed')
 src.official.NUM_CLASSES=11
 net,diffusion=src.official.create_model_and_diffusion(**expected['source_config']['model_diffusion']);net=net.cuda().train()
 opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=0.);ema=a.EMA(net,.9999)
 g=torch.Generator();maskgen=torch.Generator().manual_seed(77101)
 latest=root/'latest.pt';resume=latest.exists() and not smoke
 c=a.load(latest if resume else SOURCE)
 if not resume:
  assert c['step']==20000 and c['config']==expected['source_config']
  for name in ['model','ema']:c[name]['label_emb.weight']=extend(c[name]['label_emb.weight'])
 else:
  if c['experiment_config']!=expected:raise RuntimeError('Checkpoint config differs')
 net.load_state_dict(c['model']);opt.load_state_dict(c['optimizer'])
 if not resume:
  state=opt.state[net.label_emb.weight]
  for key in ['exp_avg','exp_avg_sq']:
   assert state[key].shape[0]==10
   state[key]=torch.cat([state[key],torch.zeros_like(state[key][:1])],0)
 for k in ema.shadow:ema.shadow[k].copy_(c['ema'][k])
 for k in ema.other:ema.other[k].copy_(c['ema'][k])
 step=c['step'];seconds=c.get('additional_train_seconds',0.)
 g.set_state(c['batch_rng']);torch.set_rng_state(c['cpu_rng']);torch.cuda.set_rng_state(c['cuda_rng'])
 if resume:maskgen.set_state(c['mask_rng'])
 del c
 def checkpoint():
  a.save(latest,dict(model=net.state_dict(),optimizer=opt.state_dict(),ema=ema.state_dict(),step=step,additional_train_seconds=seconds,batch_rng=g.get_state(),mask_rng=maskgen.get_state(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),experiment_config=expected))
 if not smoke and step>20000 and step%5000==0 and not (root/f'step_{step:09d}/summary.json').exists():evaluate(root,arm,net,ema,truth,step,seconds)
 end=step+2 if smoke else until
 while step<end:
  if (BASE/'STOP').exists():
   if not smoke:checkpoint()
   raise InterruptedError('STOP')
  torch.cuda.synchronize();start=time.perf_counter()
  ids=torch.randint(1000,(16,),generator=g).cuda();x=truth[ids];labels=ids//100
  t=torch.randint(1000,(16,),device='cuda');noise=torch.randn_like(x)
  mask=torch.rand(16,generator=maskgen)<expected['arms'][arm]
  y=labels.clone();y[mask.cuda()]=10
  if step==20000:
   digest=hashlib.sha256(ids.cpu().numpy().tobytes()+t.cpu().numpy().tobytes()+noise.cpu().numpy().tobytes()).hexdigest()
   a.write_json(root/'first_batch.json',dict(hash=digest,ids=ids.tolist(),t=t.tolist(),masked=int(mask.sum())))
  opt.zero_grad(set_to_none=True);total=0.
  for i in range(0,16,2):
   loss=diffusion.training_losses(net,x[i:i+2],t[i:i+2],noise=noise[i:i+2],model_kwargs={'y':y[i:i+2]})['loss'].sum()/16
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   loss.backward();total+=loss.item()
  norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
  if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
  if smoke and mask.any() and arm=='cfg':assert net.label_emb.weight.grad[10].abs().sum()>0
  opt.step();ema.update(net,step);step+=1;torch.cuda.synchronize();seconds+=time.perf_counter()-start
  if smoke or step%10==0:
   row=dict(arm=arm,step=step,target_step=30000,loss=total,additional_train_seconds=seconds,masked=int(mask.sum()))
   status(root,'training',**row)
   with (root/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  if not smoke and step%100==0:checkpoint()
  if not smoke and step%5000==0:evaluate(root,arm,net,ema,truth,step,seconds)
 if smoke:
  net.eval()
  with torch.no_grad():
   xx=torch.randn(2,3,64,64,device='cuda');tt=torch.tensor([500,500],device='cuda');yy=torch.tensor([0,1],device='cuda')
   cond=net(xx,tt,y=yy);plain=guided(net,xx,tt,yy,1.);strong=guided(net,xx,tt,yy,2.)
   assert torch.equal(cond,plain) and torch.equal(cond[:,3:],strong[:,3:])
   sampler=src.official.create_gaussian_diffusion(steps=1000,learn_sigma=True,noise_schedule='cosine',timestep_respacing='100')
   def model(x,t,y):return guided(net,x,t,y,2.)
   result=sampler.p_sample_loop(model,(2,3,64,64),model_kwargs={'y':yy},device='cuda')
   assert torch.isfinite(result).all()
  status(root,'smoke_passed',arm=arm,checks='optimizer migration, effective batch training, CFG scale1 equivalence, conditional variance preservation, 100-step guided sampling')
 else:status(root,'completed' if step==30000 else 'chunk_completed',arm=arm,step=step,additional_train_seconds=seconds)

def main():
 p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--arm',choices=['control','cfg']);p.add_argument('--until',type=int,default=25000);p.add_argument('--smoke',action='store_true');args=p.parse_args();BASE.mkdir(parents=True,exist_ok=True)
 if args.arm:
  try:worker(args.arm,args.until,args.smoke)
  except Exception as e:
   root=BASE/('smoke_'+args.arm if args.smoke else args.arm);status(root,'failed',error=repr(e));raise
  return
 if args.launch:
  with (BASE/'launch.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   with (BASE/'pipeline.lock').open('a') as active:
    fcntl.flock(active,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (BASE/'pipeline.log').open('a') as log:
     proc=subprocess.Popen([sys.executable,'-u',__file__],cwd=a.PROJECT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (BASE/'pid').write_text(str(proc.pid))
   print('launched',proc.pid,BASE)
  return
 with (BASE/'pipeline.lock').open('a') as lock:
  for attempt in range(20):
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:
    if attempt==19:raise RuntimeError('Already running')
    time.sleep(.1)
  try:
   for until in [25000,30000]:
    for arm in ['cfg','control']:
     if (BASE/'STOP').exists():raise InterruptedError('STOP')
     status(BASE,'running',arm=arm,target_step=until)
     subprocess.run([sys.executable,'-u',__file__,'--arm',arm,'--until',str(until)],check=True)
   status(BASE,'completed')
  except Exception as e:status(BASE,'stopped',error=repr(e));raise
if __name__=='__main__':main()
