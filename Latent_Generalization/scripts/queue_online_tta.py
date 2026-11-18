import argparse,json,os,subprocess,sys,time
from pathlib import Path
B=Path(__file__).resolve().parents[1];GROUP=os.environ.get('TTA_OUTPUT','online_tta_20261010');OUT=B/'results'/GROUP
LOG=B/'logs'/GROUP;LOG.mkdir(exist_ok=True)
CK=Path(os.environ.get('TTA_CHECKPOINT_ROOT',str(B/'checkpoints')))/GROUP;CK.mkdir(exist_ok=True)

def execute(r):
    done=OUT/(r['run']+'.done.json')
    if done.exists():return
    print('START',r['run'],flush=True)
    with (LOG/(r['run']+'.log')).open('a') as f:
        p=subprocess.run([sys.executable,'-u',str(B/'scripts'/'online_tta.py'),*r['args'],'--ckpt-dir',str(CK)],cwd=B.parent,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode or not done.exists():
        (OUT/(r['run']+'.failed.json')).write_text(json.dumps(dict(returncode=p.returncode,log=str(LOG/(r['run']+'.log')))))
        print('FAILED',r['run'],flush=True)
    else:print('DONE',r['run'],flush=True)
    subprocess.run([sys.executable,str(B/'scripts'/'summarize_online_tta.py')],check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--method',required=True,choices=['diffusion','flow']);a=p.parse_args()
    manifest=json.loads((OUT/'manifest.json').read_text())
    mine=sorted([r for r in manifest if r['method']==a.method and int(r['args'][r['args'].index('--seed')+1])==a.seed],key=lambda r: ['mnist','fashion','cifar'].index(r['dataset']))
    # All pixel baselines first, then a per-dataset gate on both methods.
    for r in mine:
        if r['space']=='pixel':execute(r)
    for ds in ['mnist','fashion','cifar']:
        refs=[f'{ds}_{m}_seed{a.seed}_online' for m in ['diffusion','flow']]
        while not all((OUT/(n+'.done.json')).exists() or (OUT/(n+'.failed.json')).exists() for n in refs):time.sleep(20)
        if not all((OUT/(n+'.done.json')).exists() and json.loads((OUT/(n+'.done.json')).read_text())['status']=='reached' for n in refs):
            (OUT/f'{ds}_{a.method}_seed{a.seed}.blocked.json').write_text(json.dumps({'reason':'Both pixel models must reach the target before defining a latent cap'}));continue
        for r in mine:
            if r['dataset']==ds and r['space']!='pixel':execute(r)
    print('QUEUE FINISHED',a.method,flush=True)
