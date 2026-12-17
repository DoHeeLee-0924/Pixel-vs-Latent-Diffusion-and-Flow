"""Frozen EMA checkpoints; respaced DDPM 100/250/1000; no training."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision.utils import save_image
import official_adm64 as src
import automatic as a
OUT=src.BASE/'sampling_steps_v1'

def status(stage,**kw):
 a.write_json(OUT/'status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**kw))
 print(stage,kw,flush=True)

def run():
 torch.set_num_threads(4)
 torch.backends.cudnn.benchmark=True
 torch.backends.cuda.preferred_blas_library('cublaslt')
 commit=subprocess.check_output(['git','-C',str(src.UPSTREAM),'rev-parse','HEAD'],text=True).strip()
 if commit!=src.COMMIT:raise RuntimeError('Upstream commit changed')
 cfg=json.loads((src.RUN/'config.json').read_text())
 config=dict(checkpoints=[20000,50000],weights='ema',sample_steps=[100,250,1000],seeds=src.SEEDS,n_per_seed=100,batch=2,upstream_commit=commit,training=False,initial_noise='same CUDA generator seed and chunk shape in every condition',reverse_noise='same global seed, but different step counts consume different trajectories; not identical reverse noise paths',source_config=cfg)
 cp=OUT/'config.json'
 if cp.exists() and json.loads(cp.read_text())!=config:raise RuntimeError('Config changed')
 a.write_json(cp,config)
 src.official.NUM_CLASSES=10
 net,_=src.official.create_model_and_diffusion(**cfg['model_diffusion']);net=net.cuda().eval()
 clf=resnet18(weights=None,num_classes=10).cuda().eval()
 clf.load_state_dict(a.load(a.ROOT/'artifacts/classifier_256_resnet18_scratch_seed42/best.pt')['model'])
 labels=torch.arange(10,device='cuda').repeat(10)
 allrows=[]
 with torch.inference_mode():
  for step in [20000,50000]:
   checkpoint=src.RUN/f'step_{step:09d}/weights.pt'
   c=a.load(checkpoint);assert c['step']==step
   net.load_state_dict(c['ema']);del c
   for count in [100,250,1000]:
    sampler=src.official.create_gaussian_diffusion(steps=1000,learn_sigma=True,noise_schedule='cosine',timestep_respacing=str(count))
    folder=OUT/f'step_{step:09d}'/f'nfe_{count}';folder.mkdir(parents=True,exist_ok=True)
    for seed in src.SEEDS:
     resultpath=folder/f'seed{seed}.json'
     if resultpath.exists():allrows.append(json.loads(resultpath.read_text()));continue
     torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
     gen=torch.Generator(device='cuda').manual_seed(seed)
     images=[];noisehash=hashlib.sha256();torch.cuda.synchronize();started=time.perf_counter()
     for i in range(0,100,2):
      if (OUT/'STOP').exists():raise InterruptedError('STOP requested; completed seeds retained')
      noise=torch.randn(2,3,64,64,device='cuda',generator=gen)
      noisehash.update(noise.cpu().numpy().tobytes())
      x=sampler.p_sample_loop(net,noise.shape,noise=noise,model_kwargs={'y':labels[i:i+2]},device='cuda',clip_denoised=True)
      if not torch.isfinite(x).all():raise RuntimeError('Nonfinite samples')
      images.append(x.clamp(-1,1))
      if i%10==0:status('sampling',checkpoint=step,sampling_steps=count,seed=seed,images_completed=i+2)
     torch.cuda.synchronize();seconds=time.perf_counter()-started;x=torch.cat(images)
     predictions=[];probabilities=[]
     for i in range(0,100,20):
      z=F.interpolate(x[i:i+20],(256,256),mode='bicubic',align_corners=False).clamp(-1,1)
      p=clf(z).softmax(1);predictions.append(p.argmax(1));probabilities.append(p.gather(1,labels[i:i+20,None]).flatten())
     pred=torch.cat(predictions);prob=torch.cat(probabilities)
     row=dict(checkpoint=step,sampling_steps=count,seed=seed,n=100,cnn_accuracy=pred.eq(labels).float().mean().item(),per_class_accuracy=[pred[labels==c].eq(c).float().mean().item() for c in range(10)],generation_seconds=seconds,initial_noise_sha256=noisehash.hexdigest())
     if count==100:
      old=a.load(src.RUN/f'step_{step:09d}/ema_seed{seed}_samples.pt')['images'].float().cuda()
      row['baseline_mean_absolute_difference']=(x-old).abs().mean().item()
      if row['baseline_mean_absolute_difference']>.02:raise RuntimeError('100-step baseline reproduction differs; investigate before comparison')
     else:
      ref=json.loads((folder.parent/'nfe_100'/f'seed{seed}.json').read_text())
      assert row['initial_noise_sha256']==ref['initial_noise_sha256']
     save_image(x,folder/f'seed{seed}_all100.png',nrow=10,normalize=True,value_range=(-1,1))
     a.save(folder/f'seed{seed}_samples.pt',dict(images=x.half().cpu(),labels=labels.cpu(),predictions=pred.cpu(),target_probability=prob.cpu()))
     a.write_json(resultpath,row);allrows.append(row)
     a.write_json(OUT/'results.json',allrows)
     status('evaluated',**row)
    # Rows: same ten samples at 100,250,1000 steps. Full grids retained above.
    for seed in src.SEEDS:
     counts=[n for n in [100,250,1000] if n<=count]
     parts=[a.load(folder.parent/f'nfe_{n}'/f'seed{seed}_samples.pt')['images'][:10].float() for n in counts]
     save_image(torch.cat(parts),folder.parent/f'comparison_seed{seed}.png',nrow=10,normalize=True,value_range=(-1,1))
  a.write_json(OUT/'results.json',allrows)
 status('completed',conditions=6,images=1800)

def main():
 p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 if args.launch:
  with (OUT/'launch.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   with (OUT/'run.lock').open('a') as active:
    fcntl.flock(active,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (OUT/'pipeline.log').open('a') as log:
     proc=subprocess.Popen([sys.executable,'-u',__file__],cwd=a.PROJECT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (OUT/'pid').write_text(str(proc.pid))
   print('launched',proc.pid,OUT)
  return
 with (OUT/'run.lock').open('a') as lock:
  for attempt in range(20):
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:
    if attempt==19:raise RuntimeError('Already running')
    time.sleep(.1)
  try:run()
  except InterruptedError as e:status('paused',error=str(e))
  except Exception as e:status('failed',error=repr(e));raise
if __name__=='__main__':main()
