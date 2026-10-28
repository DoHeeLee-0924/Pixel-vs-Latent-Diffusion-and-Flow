"""Wait for a GPU with no compute jobs, then run the validation pilot once."""
import json,subprocess,time,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
status=ROOT/'manifests/gpu_queue.json'
def write(state,**kw):
 status.write_text(json.dumps({'state':state,'updated_unix':time.time(),**kw},indent=2))
write('waiting_for_idle_gpu')
while True:
 try:
  gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader,nounits'],text=True)
  available=[]
  for line in gpus.strip().splitlines():
   idx,uuid,util=[s.strip() for s in line.split(',')]
   if uuid not in busy and int(util)<10:available.append(idx)
  if available:
   gpu=available[-1];write('running_gpu_pilot',gpu=gpu)
   env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu;env['OPENBLAS_NUM_THREADS']='4';env['OMP_NUM_THREADS']='4'
   with (ROOT/'logs/gpu_pilot.log').open('w') as log:
    run=subprocess.run([sys.executable,str(ROOT/'scripts/pilot_flow.py'),'--seconds','300','--device','cuda'],env=env,stdout=log,stderr=subprocess.STDOUT)
   write('pilot_completed' if run.returncode==0 else 'pilot_failed',gpu=gpu,returncode=run.returncode)
   break
  write('waiting_for_idle_gpu')
 except Exception as e:write('waiting_gpu_query_error',error=str(e))
 time.sleep(60)
