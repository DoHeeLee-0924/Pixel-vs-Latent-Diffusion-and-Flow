"""Inference-only previews from final seed-0 TTA checkpoints, all 46 conditions."""
import gc,json,sys,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
B=ROOT/'Latent_Generalization'; GM=ROOT/'Generate_Model'
sys.path[:0]=[str(GM)]
from eval_baseline import rebuild
from gm import sampling as S
from gm.latent import ae_path
from gm.utils import cuda_setup

OUT=B/'reports/20261116_dataset_comparisons/assets';OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4);cuda_setup()
rows=sorted((B/'results/online_tta_5seed').glob('*_seed0_online.done.json'))
assert len(rows)==46
for p in rows:
 r=json.loads(p.read_text()); name=r['run']
 dest=OUT/(name+'.pt')
 if dest.exists():continue
 ckpath=B/'checkpoints/online_tta_20261010'/(name+'_latest.pt')
 ck=torch.load(ckpath,map_location='cpu',weights_only=False);cfg=ck['cfg'];sc=cfg['space_cfg']
 assert ck['step']==r['step'] and abs(ck['seconds']-r['train_seconds'])<.01,(name,'record mismatch')
 cache=[]
 if sc['space']=='latent':cache=[Path(ae_path(r['dataset'],sc['z_ch'],sc['z_hw'],cfg.get('ae_width',128),cfg.get('kl',0),30))]
 elif sc['space']=='pca':cache=[GM/'checkpoints'/f'pca_{r["dataset"]}_z{sc["z_ch"]}x{sc["z_hw"]}.pt']
 elif sc['space']=='gpca':cache=[GM/'checkpoints'/f'gpca_{r["dataset"]}_k{sc["k"]}.pt']
 elif sc['space']=='umap':
  from gm.umap_space import CACHE
  tag=f'umap_{r["dataset"]}_k{sc["k"]}_n{sc.get("n_fit",20000)}_{sc.get("pairs","real")}'
  cache=[Path(CACHE)/(tag+s) for s in ['_reducer.joblib','_dec.pt']]
 assert all(q.exists() for q in cache),cache # Never allow rebuild to train missing representations.
 print('PREVIEW',name,flush=True)
 net,method,space=rebuild(cfg,'cuda');net.load_state_dict(ck['ema']);net.eval()
 with torch.inference_mode():
  x,y,stats=S.generate(net,method,20,r['dataset'],w=1.,steps=100,
     sampler='ddpm' if r['method']=='diffusion' else 'euler_sde',seed=0,batch=20,device='cuda',space=space,
     **({'churn':.760} if r['method']=='flow' else {}))
 torch.save(dict(images=x,labels=y,stats=stats),dest)
 (OUT/(name+'.json')).write_text(json.dumps(dict(run=name,checkpoint=str(ckpath),step=ck['step'],cfg=cfg,
     checkpoint_sha256=hashlib.sha256(ckpath.read_bytes()).hexdigest(),preview_seed=0,preview_n=20,preview_batch=20,
     note='New inference preview; official accuracy is the archived 10000-image evaluation, not these 20 images.'),indent=2))
 del ck,net,method,space;gc.collect();torch.cuda.empty_cache()
print('COMPLETED 46 previews',flush=True)
