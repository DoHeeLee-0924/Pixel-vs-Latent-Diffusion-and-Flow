"""One dataset per idle GPU; serial training/evaluation, exact time checkpoints."""
import argparse, csv, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
GM=ROOT/'Generate_Model'; LG=ROOT/'Latent_Generalization'
sys.path.insert(0,str(GM))
import train_baseline as baseline
from timecorrect_train import train as original_train
from gm.utils import load_ckpt
TAG='timecorrect20261007'
OUT=LG/'checkpoints'/TAG

def run(ds,method):
    ref=json.loads((GM/'results'/f'{ds}_{method}_seed0_cfg.json').read_text())
    old=json.loads((GM/'results'/f'{ds}_{method}-lat2x8kl_seed0_cfg.json').read_text())
    budget=ref['train_seconds']
    def timed_train(*args,**kw):
        cfg=kw['cfg']; total=budget+ref.get('prep_seconds',0.)
        inclusive=total-cfg['prep_seconds']; assert 0<inclusive<budget
        cfg['time_correction']=dict(reference_train_seconds=budget,total_budget_seconds=total,
            inclusive_train_seconds=inclusive,timing='startup included; checkpoint writes excluded',
            warmup_note='5000 retained from original 105k latent run; pixel 30k uses 1500')
        kw.update(max_seconds=budget,ckpt_hours=[inclusive/3600],ckpt_steps=[],exclude_startup=False)
        return original_train(*args,**kw)
    baseline.train=timed_train
    a=argparse.Namespace(dataset=ds,method=method,space='latent',z_ch=2,z_hw=8,kl=1e-6,
        latent_scale=1.,ae_width=128,ae_epochs=30,force_ae=False,base=128,num_res=2,
        dropout=.1,mlp_width=1152,mlp_depth=6,batch=128,seed=0,device='cuda',T=1000,
        schedule='cosine',pred='v',no_zero_snr=False,sigma_min=0.,ot=False,t_dist='uniform',
        center_lambda=0.,center_k=1,center_mode='mse',tag=TAG,max_minutes=None,
        ckpt_every_min=None,steps=1000000,warmup=min(5000,old['steps']//20),lr=old['lr'],
        p_uncond=old['p_uncond'],ema=old['ema_decay'],no_amp=False,ckpt_dir=str(OUT),
        ckpt_steps=[],ckpt_hours=[],log_every=1000)
    name=baseline.run_name(a);done=LG/'results'/f'{name}_complete.json'
    if done.exists():return
    if list(OUT.glob(f'{name}_*.pt')):raise RuntimeError(f'Partial run exists: {name}')
    baseline.main(a)
    records=[]
    for path in sorted(OUT.glob(f'{name}_*.pt')):
        ck=load_ckpt(str(path),'cpu');cfg=ck['cfg'];meta=cfg['time_correction']
        mode='prep_inclusive' if '_h' in path.stem else 'train_only'
        target=meta['inclusive_train_seconds'] if mode=='prep_inclusive' else budget
        assert abs(ck['seconds']-target)<2,(path,ck['seconds'],target)
        sampler='ddpm' if method=='diffusion' else 'euler_sde'
        cmd=[sys.executable,str(LG/'evalcnn.py'),'--ckpt',str(path),'--sampler',sampler,'--n','10000','--nfe','100']
        if method=='flow':cmd+=['--churn','0.760']
        subprocess.run(cmd,check=True,cwd=LG)
        files=list((LG/'results').glob(f"cnn_{cfg['name']}_s{ck['step']}_{sampler}*.csv"));assert len(files)==1,files
        result=next(r for r in csv.DictReader(files[0].open(encoding='utf-8-sig')) if r['kind']=='gen' and r['cls']=='ALL')
        records.append(dict(dataset=ds,method=method,mode=mode,checkpoint=str(path),
            target_train_seconds=target,actual_train_seconds=ck['seconds'],prep_seconds=cfg['prep_seconds'],
            total_seconds=ck['seconds']+cfg['prep_seconds'],pixel_train_seconds=budget,
            accuracy=float(result['acc']),unknown=float(result['unknown']),result_csv=str(files[0])))
    assert len(records)==2
    done.write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['mnist','fashion'],required=True)
    a=p.parse_args()
    for method in ['diffusion','flow']:run(a.dataset,method)
    subprocess.run([sys.executable,str(LG/'scripts'/'summarize_timecorrect.py')],check=True)
    print('COMPLETE',a.dataset,flush=True)
