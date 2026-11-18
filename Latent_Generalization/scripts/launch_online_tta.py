import os,json,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1];log=B/'logs'/'online_tta_20261010';log.mkdir(exist_ok=True)
pidfile=log/'pids.json'
if pidfile.exists():
    for pid in json.loads(pidfile.read_text()).values():
        try:os.kill(pid,0)
        except ProcessLookupError:continue
        raise SystemExit(f'Existing queue process {pid}; inspect instead of duplicating')
pids={}
for gpu,method in enumerate(['diffusion','flow']):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (log/f'queue_{method}.log').open('a') as f:
        p=subprocess.Popen([sys.executable,'-u',str(B/'scripts'/'queue_online_tta.py'),'--method',method],cwd=B.parent,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    pids[method]=p.pid
pidfile.write_text(json.dumps(pids)+'\n');print(pids)
