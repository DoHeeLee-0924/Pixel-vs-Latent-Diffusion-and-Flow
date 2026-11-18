import json,os,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1];L=B/'logs'/'online_tta_5seed';L.mkdir(exist_ok=True)
f=L/'pids.json'
if f.exists():
 for pid in json.loads(f.read_text()).values():
  try:
   cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
  except FileNotFoundError:continue
  if b'run_five_seeds.py' in cmd:raise SystemExit(f'Already running: {pid}')
pids={}
for gpu,method in enumerate(['diffusion','flow']):
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TTA_OUTPUT='online_tta_5seed',TTA_CHECKPOINT_ROOT='/data/ldh3122/SCLAB_2026FW/Generate_Model/checkpoints')
 with (L/f'queue_{method}.log').open('a') as log:
  p=subprocess.Popen([sys.executable,'-u',str(B/'scripts'/'run_five_seeds.py'),'--method',method],env=env,cwd=B.parent,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 pids[method]=p.pid
f.write_text(json.dumps(pids)+'\n');print(pids)
