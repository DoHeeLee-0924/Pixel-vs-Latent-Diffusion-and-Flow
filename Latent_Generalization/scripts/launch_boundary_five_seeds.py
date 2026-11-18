import json,os,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1];L=B/'logs/latent_boundary_5seed';L.mkdir(exist_ok=True)
f=L/'pids.json'
if f.exists():
 for pid in json.loads(f.read_text()).values():
  try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
  except FileNotFoundError:continue
  if b'latent_boundary_five_seeds.py' in cmd:raise SystemExit(f'Already running {pid}')
pids={}
for gpu,m in enumerate(['diffusion','flow']):
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMBA_NUM_THREADS='4',MPLBACKEND='Agg')
 with (L/(m+'.log')).open('a') as log:
  p=subprocess.Popen([sys.executable,'-u',str(B/'scripts/latent_boundary_five_seeds.py'),'--method',m],env=env,cwd=B.parent,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 pids[m]=p.pid
f.write_text(json.dumps(pids)+'\n');print(pids)
