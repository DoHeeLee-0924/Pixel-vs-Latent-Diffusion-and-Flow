"""Frozen 25k EMA, CFG 2/3/4/5, identical seeds; no training."""
import argparse,fcntl,json,os,subprocess,sys,time
import torch
import adm_cfg_experiment as experiment
from adm_cfg_experiment import a,src
OUT=src.BASE/'cfg_strength_v1'
SOURCE=experiment.BASE/'cfg/step_000025000/weights.pt'

def run():
 torch.set_num_threads(4)
 torch.backends.cudnn.benchmark=True
 torch.backends.cuda.preferred_blas_library('cublaslt')
 if subprocess.check_output(['git','-C',str(src.UPSTREAM),'rev-parse','HEAD'],text=True).strip()!=src.COMMIT:raise RuntimeError('Upstream commit mismatch')
 base=json.loads((src.RUN/'config.json').read_text())
 config=dict(source=str(SOURCE),checkpoint=25000,weights='ema',training=False,scales=[2.,3.,4.,5.],sampling_steps=100,seeds=src.SEEDS,n_per_seed=100,batch=2,upstream_commit=src.COMMIT,source_config=base,noise='same initial noise and reverse-noise RNG seeds, same shapes and step count',guidance='epsilon only; conditional variance retained',interpretation='CNN agreement, qualitative morphology and diversity diagnostics must be considered separately')
 if (OUT/'config.json').exists() and json.loads((OUT/'config.json').read_text())!=config:raise RuntimeError('Frozen config differs')
 a.write_json(OUT/'config.json',config)
 experiment.status(OUT,'loading')
 src.official.NUM_CLASSES=11
 net,_=src.official.create_model_and_diffusion(**base['model_diffusion']);net=net.cuda().eval()
 c=a.load(SOURCE);assert c['step']==25000
 net.load_state_dict(c['model']);ema=a.EMA(net,.9999)
 for k in ema.shadow:ema.shadow[k].copy_(c['ema'][k])
 for k in ema.other:ema.other[k].copy_(c['ema'][k])
 seconds=c['additional_train_seconds'];del c
 data=a.load(src.DATA);truth=data['original'].cuda();assert data['labels'].tolist()==[c for c in range(10) for _ in range(100)];del data
 experiment.BASE=OUT;experiment.SCALES=[2.,3.,4.,5.]
 experiment.evaluate(OUT,'cfg',net,ema,truth,25000,seconds)
 # Verify reproduced reference conditions rather than silently changing them.
 folder=OUT/'step_000025000';old=SOURCE.parent
 deltas=[]
 for scale in [2,3]:
  for seed in src.SEEDS:
   name=f'cfg{scale}_seed{seed}_samples.pt'
   x=a.load(folder/name)['images'].float();y=a.load(old/name)['images'].float()
   deltas.append(dict(scale=scale,seed=seed,mean_absolute_difference=(x-y).abs().mean().item()))
 a.write_json(OUT/'baseline_reproduction.json',deltas)
 if any(v['mean_absolute_difference']>.02 for v in deltas):raise RuntimeError('Baseline reproduction differs; review before interpretation')
 experiment.status(OUT,'completed',conditions=4,images=1200)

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
  except Exception as e:experiment.status(OUT,'stopped',error=repr(e));raise
if __name__=='__main__':main()
