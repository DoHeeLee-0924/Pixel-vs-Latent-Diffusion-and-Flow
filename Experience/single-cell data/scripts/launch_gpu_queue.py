import subprocess,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
with (ROOT/'logs/queue.log').open('a') as log:
 p=subprocess.Popen([sys.executable,str(ROOT/'scripts/wait_gpu_pilot.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(ROOT/'manifests/queue_pid.json').write_text(json.dumps({'pid':p.pid}))
print(p.pid)
