"""Extend native-latent density/boundary outcome analysis to all five training seeds.
Reference latents and sampling RNG are fixed across training seeds.
"""
import argparse,json,sys,subprocess
from pathlib import Path
import numpy as np
import torch
import latent_boundary as analysis
from gm.utils import cuda_setup,load_ckpt
from eval_baseline import rebuild
B=analysis.B
SRC=B/'results/latent_distribution_5seed';SRC.mkdir(exist_ok=True)
OUT=B/'results/latent_boundary_5seed';OUT.mkdir(exist_ok=True)
analysis.SRC=SRC;analysis.OUT=OUT
REF=B/'results/latent_distribution'

@torch.no_grad()
def prepare(spec):
 name=spec['run'];seed=int(name.rsplit('_seed',1)[1].split('_')[0])
 path=SRC/(name+'.npz')
 if path.exists() and path.with_suffix('.json').exists():return
 assert seed>0
 base=name.replace(f'_seed{seed}_','_seed0_')
 ref=np.load(REF/(base+'.npz'));meta=json.loads((REF/(base+'.json')).read_text())
 ckpath=Path('/data/ldh3122/SCLAB_2026FW/Generate_Model/checkpoints/online_tta_5seed')/(name+'_latest.pt')
 ck=load_ckpt(str(ckpath),'cpu');cfg=ck['cfg'];assert cfg['seed']==seed
 assert cfg['space_cfg']==load_ckpt(meta['checkpoint'],'cpu')['cfg']['space_cfg'],name
 net,method,space=rebuild(cfg,'cuda');net.load_state_dict(ck['ema']);net.eval()
 assert tuple(space.shape)==tuple(meta['shape'])
 y=torch.arange(1000,device='cuda')%10;g=torch.Generator(device='cuda').manual_seed(20261016)
 sp='ddpm' if cfg['method']=='diffusion' else 'euler_sde';kw={'eta':1.} if sp=='ddpm' else {'churn':.760}
 out=[]
 for i in range(0,1000,500):
  z,_=method.sample(net,(500,)+tuple(space.shape),y=y[i:i+500],steps=100,sampler=sp,w=1.,generator=g,device='cuda',**kw)
  out.append(z.flatten(1).cpu().numpy())
 gen=np.concatenate(out);assert np.isfinite(gen).all()
 np.savez_compressed(path,real=ref['real'],test=ref['test'],generated=gen,real_labels=ref['real_labels'],test_labels=ref['test_labels'],generated_labels=y.cpu().numpy(),train_indices=ref['train_indices'],test_indices=ref['test_indices'])
 tta=json.loads((B/'results/online_tta_5seed'/(name+'.done.json')).read_text())
 path.with_suffix('.json').write_text(json.dumps(dict(run=name,dataset=cfg['dataset'],method=cfg['method'],shape=list(space.shape),dim=gen.shape[1],checkpoint=str(ckpath),step=ck['step'],tta_status=tta['status']),indent=2)+'\n')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--method',required=True);a=p.parse_args()
 cuda_setup();torch.set_num_threads(4)
 manifest=json.loads((B/'results/online_tta_5seed/manifest.json').read_text())
 specs=[r for r in manifest if r['space']!='pixel' and r['method']==a.method and '_seed0_' not in r['run']]
 for spec in specs:
  name=spec['run']
  if (OUT/(name+'.json')).exists():continue
  print('START',name,flush=True);prepare(spec);analysis.one(SRC/(name+'.npz'))
  subprocess.run([sys.executable,str(B/'scripts/summarize_boundary_five_seeds.py')],check=True)
 print('COMPLETE',a.method,flush=True)
