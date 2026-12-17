"""Supervisor only: launches unchanged upstream main_jit.py, then evaluates separately."""
import os,sys,json,time,subprocess,argparse,fcntl,hashlib
from pathlib import Path
ROOT=Path('/data/ldh3122/imagenette_jit_official_main_v1')
UP=ROOT/'upstream'
PYTHON=ROOT/'env/bin/python'
WORK=Path(__file__).resolve().parents[4]
p=argparse.ArgumentParser(); p.add_argument('--launch',action='store_true'); a=p.parse_args()
env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='1',TORCHDYNAMO_DISABLE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8')
if a.launch:
 with open(ROOT/'supervisor.log','a') as log:
  proc=subprocess.Popen([str(PYTHON),__file__],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 print(proc.pid); sys.exit()
lock=open(ROOT/'supervisor.lock','a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not subprocess.check_output(['git','-C',str(UP),'diff','HEAD'],text=True).strip()
cmd=[str(PYTHON),'-m','torch.distributed.run','--standalone','--nproc_per_node=1','main_jit.py','--model','JiT-B/16','--proj_dropout','0.0','--P_mean','-0.8','--P_std','0.8','--img_size','256','--noise_scale','1.0','--batch_size','128','--blr','5e-5','--epochs','600','--warmup_epochs','5','--class_num','10','--seed','42','--num_workers','4','--save_last_freq','1','--log_freq','20','--cfg','3.0','--interval_min','0.1','--interval_max','1.0','--output_dir',str(ROOT/'training'),'--resume',str(ROOT/'training'),'--data_path',str(ROOT/'dataset')]
meta=dict(command=cmd,environment={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','TORCHDYNAMO_DISABLE','OMP_NUM_THREADS']},upstream_commit=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip(),train_images=8522,class_num=10,epochs=600,updates_per_epoch=66,total_updates=39600,effective_batch=128,learning_rate=2.5e-5,notes=['Unmodified main_jit.py and engine_jit.py','compile disabled through environment, same as prior experiment','No gradient accumulation; official batch-scaled learning rate','ImageNet FID online evaluation disabled; separate frozen CNN evaluation after training'],started_at=time.time())
(ROOT/'run.json').write_text(json.dumps(meta,indent=2)); print('Launching',cmd,flush=True)
with open(ROOT/'train.log','a') as log:
 result=subprocess.run(cmd,cwd=UP,env=env,stdout=log,stderr=subprocess.STDOUT)
if result.returncode:
 (ROOT/'failed.json').write_text(json.dumps(dict(returncode=result.returncode,time=time.time()))); sys.exit(result.returncode)
(ROOT/'training_complete.json').write_text(json.dumps(dict(wall_seconds=time.time()-meta['started_at'],completed_at=time.time())))
# Only after the unmodified training command exits do we import evaluation helpers.
sys.path.insert(0,str(WORK/'Experience/imagenette/scripts'))
from jit256_experiment import CFG,Denoiser,SimpleNamespace,classifier,evaluate
import torch
cfg=SimpleNamespace(**CFG); model=Denoiser(cfg).cuda(); cnn=classifier()
ck=torch.load(ROOT/'training/checkpoint-last.pth',map_location='cpu',weights_only=False)
for tag in ['model_ema1','model_ema2']:
 state=ck['model'].copy(); state.update(ck[tag]); model.load_state_dict(state)
 evaluate(model,cnn,ROOT/'final_evaluation'/tag)
(ROOT/'complete.json').write_text(json.dumps(dict(completed_at=time.time())))
