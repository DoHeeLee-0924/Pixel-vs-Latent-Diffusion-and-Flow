import os, subprocess, json
from pathlib import Path
base=Path(__file__).resolve().parents[1]
py='/home/ldh3122/anaconda3/envs/이도희/bin/python'
pids={}
for gpu,ds in enumerate(['mnist','fashion']):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (base/'logs'/f'timecorrect20261007_{ds}.log').open('w') as log:
        p=subprocess.Popen([py,'-u',str(base/'scripts'/'timecorrect_20261007.py'),'--dataset',ds],cwd=base.parent,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    pids[ds]=p.pid
(base/'logs'/'timecorrect20261007_pids.json').write_text(json.dumps(pids)+'\n')
print(pids)
