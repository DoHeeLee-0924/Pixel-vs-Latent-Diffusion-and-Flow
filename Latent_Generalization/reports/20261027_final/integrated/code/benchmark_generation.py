"""Warm generation benchmark: fixed seed-0 EMA checkpoints, equal batch/NFE."""
import csv,json,sys,time,gc,subprocess,random
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];B=ROOT/'Latent_Generalization';OUT=B/'results/generation_timing_20261022'
sys.path[:0]=[str(ROOT/'Generate_Model'),str(B)]
from eval_baseline import rebuild
from gm.utils import load_ckpt,cuda_setup
from gm import data as D
cuda_setup();torch.set_num_threads(4)
manifest=json.loads((B/'results/online_tta_5seed/manifest.json').read_text())
specs=[s for s in manifest if '_seed0_' in s['run']]
assert len(specs)==46
random.Random(20261022).shuffle(specs)
def gpu():
 return subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=name,uuid,temperature.gpu,utilization.gpu,memory.used,clocks.sm,power.draw','--format=csv,noheader'],text=True).strip()
protocol=dict(training_seed=0,batch=100,n_per_repeat=100,repeats=3,warmup_batches=1,steps=100,guidance=1,flow_churn=.760,diffusion_eta=1,precision='float32; TF32 follows cuda_setup',device=torch.cuda.get_device_name(),torch_version=torch.__version__,cuda=torch.version.cuda,excludes=['checkpoint load','representation setup','classification','disk save'],timing='synchronized wall time; sample + decode + uint8 CPU return',shared_gpu=True)
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
@torch.no_grad()
def measure(net,method,space,seed):
 y=torch.arange(100,device='cuda')%10;g=torch.Generator(device='cuda').manual_seed(seed)
 sampler='ddpm' if method.NAME=='diffusion' else 'euler_sde';extra={'eta':1.} if method.NAME=='diffusion' else {'churn':.760}
 torch.cuda.synchronize();start=time.perf_counter()
 z,stats=method.sample(net,(100,)+tuple(space.shape),y=y,steps=100,sampler=sampler,w=1.,generator=g,device='cuda',**extra)
 torch.cuda.synchronize();ts=time.perf_counter()
 x=space.decode(z);torch.cuda.synchronize();td=time.perf_counter()
 out=D.to_image(x).cpu();torch.cuda.synchronize();end=time.perf_counter()
 assert len(out)==100
 return dict(sample_seconds=ts-start,decode_seconds=td-ts,return_seconds=end-td,total_seconds=end-start,output_shape=list(out.shape),stats=stats)
for j,s in enumerate(specs):
 name=s['run'];dst=OUT/(name+'.json')
 if dst.exists():continue
 print('START',j+1,46,name,flush=True)
 ck=load_ckpt(str(B/'checkpoints/online_tta_20261010'/(name+'_latest.pt')),'cpu')
 net,method,space=rebuild(ck['cfg'],'cuda');net.load_state_dict(ck['ema']);net.eval();step=ck['step'];del ck
 warm=measure(net,method,space,20261021);records=[]
 for repeat in range(3):
  before=gpu();r=measure(net,method,space,20261022+repeat);r.update(repeat=repeat,gpu_before=before,gpu_after=gpu());records.append(r)
 result=dict(run=name,dataset=s['dataset'],method=s['method'],space=s['space'],step=step,warmup_seconds=warm['total_seconds'],measurements=records)
 tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,default=str));tmp.replace(dst)
 print('DONE',name,[round(r['total_seconds'],3) for r in records],flush=True)
 del net,method,space;gc.collect();torch.cuda.empty_cache()
print('COMPLETE',flush=True)
