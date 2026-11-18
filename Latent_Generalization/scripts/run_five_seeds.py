import argparse,os,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--method',required=True);a=p.parse_args()
for seed in range(1,5):
 print('SEED START',seed,a.method,flush=True)
 subprocess.run([sys.executable,'-u',str(B/'scripts'/'queue_online_tta.py'),'--method',a.method,'--seed',str(seed)],check=True)
print('ALL SEEDS FINISHED',a.method,flush=True)
