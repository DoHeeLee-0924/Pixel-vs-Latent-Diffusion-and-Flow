"""UMAP 200/400 plus learned decoder; validation reconstruction only."""
import os
os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/single_cell_numba_cache')
import copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import umap,joblib
from threadpoolctl import threadpool_limits
from evaluate_reconstruction import spread,w1
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/umap_reconstruction_dimensions';OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1);threadpool_limits(limits=1)
a=np.load(ROOT/'data/prepared/cite.npz');x=a['x'];tr=a['train'];va=a['val'];rng=np.random.default_rng(20261028)
ids=rng.choice(va,500,replace=False);other=rng.choice(np.setdiff1d(va,ids),500,replace=False)
assert not set(tr)&set(va);assert not set(ids)&set(a['test'])
real=x[ids]*a['scale']+a['mean'];independent=x[other]*a['scale']+a['mean'];labels=a['labels'][ids]
rows=[]
def status(d,stage,**kw):
 (OUT/'status.json').write_text(json.dumps({'dimension':d,'stage':stage,'unix_time':time.time(),**kw},indent=2));print(d,stage,kw,flush=True)
for d in (200,400):
 completed=OUT/f'umap{d}.json'
 if completed.exists():rows.append(json.loads(completed.read_text()));continue
 torch.manual_seed(0);np.random.seed(0);start=time.perf_counter();status(d,'fit_umap')
 mapper=umap.UMAP(n_components=d,n_neighbors=15,min_dist=.1,n_epochs=100,random_state=0,transform_seed=0,n_jobs=1)
 ztr=mapper.fit_transform(x[tr]);fitsec=time.perf_counter()-start;status(d,'transform_validation',fit_seconds=fitsec)
 t=time.perf_counter();zva=mapper.transform(x[va]);transformsec=time.perf_counter()-t
 mu=ztr.mean(0);sd=np.maximum(ztr.std(0),1e-6)
 zt=torch.tensor((ztr-mu)/sd);zv=torch.tensor((zva-mu)/sd);xt=torch.tensor(x[tr]);xv=torch.tensor(x[va])
 # Match earlier UMAP decoder initialization, including its unused encoder RNG draws.
 unused_encoder=nn.Sequential(nn.Linear(1000,512),nn.SiLU(),nn.Linear(512,d));del unused_encoder
 decoder=nn.Sequential(nn.Linear(d,512),nn.SiLU(),nn.Linear(512,1000));opt=torch.optim.AdamW(decoder.parameters(),lr=1e-3,weight_decay=1e-5)
 best=float('inf');history=[];t=time.perf_counter()
 for epoch in range(30):
  decoder.train()
  for batch in torch.randperm(len(tr)).split(256):
   loss=(decoder(zt[batch])-xt[batch]).square().mean();assert torch.isfinite(loss)
   opt.zero_grad();loss.backward();opt.step()
  decoder.eval()
  with torch.no_grad():v=sum(float((decoder(zv[b])-xv[b]).square().sum()) for b in torch.arange(len(va)).split(512))/xv.numel()
  history.append(v)
  if v<best:best=v;bestepoch=epoch+1;beststate=copy.deepcopy(decoder.state_dict())
  if (epoch+1)%5==0:status(d,'decoder_training',epoch=epoch+1,validation_mse=v)
 decodersec=time.perf_counter()-t;decoder.load_state_dict(beststate);decoder.eval();positions=np.array([np.flatnonzero(va==i)[0] for i in ids])
 with torch.no_grad():rec=decoder(zv[positions]).numpy()*a['scale']+a['mean']
 assert rec.shape==real.shape and np.isfinite(rec).all()
 perclass={};centers=[];reccenters=[]
 for label in np.unique(labels):
  mask=labels==label;perclass[str(label)]={'n':int(mask.sum()),'spread_ratio':spread(rec[mask])/spread(real[mask]) if mask.sum()>1 else None,'mse':float(np.mean((rec[mask]-real[mask])**2))}
  if mask.sum()>=10:centers.append(real[mask].mean(0));reccenters.append(rec[mask].mean(0))
 row={'method':'umap','dimension':d,'seed':0,'threads':1,'scope':'validation reconstruction only; learned decoder; no generator or test evaluation','n_train':len(tr),'n_validation':len(va),'n_evaluation':500,'neighbors':15,'min_dist':.1,'umap_epochs':100,'decoder_epochs':30,'best_epoch':bestepoch,'validation_history':history,'fit_seconds':fitsec,'validation_transform_seconds':transformsec,'decoder_seconds':decodersec,'spread_ratio':spread(rec)/spread(real),'paired_W1':w1(real,rec),'independent_W1':w1(independent,rec),'mse_expression':float(np.mean((rec-real)**2)),'negative_fraction':float((rec<0).mean()),'class_centroid_distance_ratio_n_ge_10':spread(np.array(reccenters))/spread(np.array(centers)),'per_class':perclass}
 completed.write_text(json.dumps(row,indent=2));rows.append(row)
 np.savez(OUT/f'umap{d}_reconstruction.npz',reconstructed=rec,reference_ids=ids,latent_mean=mu,latent_scale=sd)
 torch.save(beststate,OUT/f'umap{d}_decoder.pt');joblib.dump(mapper,OUT/f'umap{d}_mapper.joblib')
 status(d,'complete',spread_ratio=row['spread_ratio'],mse=row['mse_expression'])
base=json.loads((ROOT/'results/reconstruction_dimensions/summary.json').read_text())['rows']
for d in (50,100):
 r=json.loads((ROOT/f'results/nonlinear_pilot/umap{d}.json').read_text())
 rows.append({'method':'umap','dimension':d,'spread_ratio':r['reconstruction_spread_ratio'],'paired_W1':r['reconstruction_W1'],'mse_expression':r['reconstruction_mse_expression'],'reused':True})
allrows=sorted(base+rows,key=lambda r:(r['dimension'],r['method']))
lines=['# UMAP 200·400차원 압축·복원 비교','', '2026-10-29. 이전과 동일한 학습 세포 21,868개와 검증 참조 500개. UMAP은 train에서만 fit, validation에는 transform을 적용했다. 실제 embedding/발현값 학습 쌍으로 MLP decoder를 학습했으며 생성 모델은 실행하지 않았다.','', '| 차원 | 방법 | 복원 퍼짐 | 복원 MSE ↓ | 같은 세포 복원 W1 ↓ |','|---|---|---:|---:|---:|']
for r in allrows:lines.append(f"| {r['dimension']} | {r['method'].upper()} | {r['spread_ratio']:.1%} | {r['mse_expression']:.3f} | {r['paired_W1']:.2f} |")
lines+=['','## 조건과 한계','','- UMAP neighbors15, min_dist0.1, 100epochs, seed0. decoder latent→512→1000, SiLU, AdamW1e-3, batch256, 30epochs, 검증 MSE 최저 checkpoint.','- 기본 설정은 기존 UMAP50/100과 동일하며 이번에는 안정성을 위해 CPU 1 thread를 사용했다. 시간값으로 이전 실행과 속도 우열을 판단하지 않는다.','- 원발현 공간의 퍼짐은 평균 쌍별 거리다. 생물학적 다양성 보존율이나 세포 종류 보존율이 아니다. 종류 내부 퍼짐과 중심 거리도 각 JSON에 기록했다.','- 같은 세포 복원 W1은 독립 생성 샘플의 W1과 직접 비교하지 않는다. 고차원 소표본 W1만으로 개선을 결론 내리지 않는다.','- clipping 없음. 음수 비율 기록. 최종 test는 사용하지 않았으며 단일 seed 설정 탐색 결과다.','- 결과는 UMAP과 학습 디코더의 결합 성능이다. 디코더의 일반화와 UMAP 표현 손실을 분리해 확정하지 않는다.','']
(OUT/'결과요약.md').write_text('\n'.join(lines));(OUT/'comparison.json').write_text(json.dumps(allrows,indent=2))
