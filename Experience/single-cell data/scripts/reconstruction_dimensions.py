"""PCA/AE 200,400 reconstruction-only validation study; no generator training."""
import copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from evaluate_reconstruction import w1,spread
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/reconstruction_dimensions';OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
a=np.load(ROOT/'data/prepared/cite.npz');x=a['x'];tr=a['train'];va=a['val']
rng=np.random.default_rng(20261028);ids=rng.choice(va,500,replace=False);other=rng.choice(np.setdiff1d(va,ids),500,replace=False)
assert not set(ids)&set(a['test']);assert not set(tr)&set(va)
real=x[ids]*a['scale']+a['mean'];independent=x[other]*a['scale']+a['mean'];labels=a['labels'][ids]
rows=json.loads((OUT/'summary.json').read_text())['rows'] if (OUT/'summary.json').exists() else []
def done(method,d):return any(r['method']==method and r['dimension']==d for r in rows)
def measure(method,d,rec,extra):
 assert rec.shape==real.shape and np.isfinite(rec).all()
 perclass={};centers=[];reccenters=[]
 for label in np.unique(labels):
  m=labels==label
  perclass[str(label)]={'n':int(m.sum()),'spread_ratio':spread(rec[m])/spread(real[m]) if m.sum()>1 else None,'mse':float(np.mean((rec[m]-real[m])**2))}
  if m.sum()>=10:centers.append(real[m].mean(0));reccenters.append(rec[m].mean(0))
 r={'method':method,'dimension':d,'spread_ratio':spread(rec)/spread(real),'paired_W1':w1(real,rec),'independent_W1':w1(independent,rec),'mse_expression':float(np.mean((rec-real)**2)),'negative_fraction':float((rec<0).mean()),'class_centroid_distance_ratio_n_ge_10':spread(np.array(reccenters))/spread(np.array(centers)),'per_class':perclass,**extra}
 rows[:]=[old for old in rows if (old['method'],old['dimension'])!=(method,d)]
 rows.append(r);(OUT/'summary.json').write_text(json.dumps({'scope':'reconstruction only; seed 0; validation 500; no test evaluation or generated samples','reference_ids':ids.tolist(),'rows':rows},indent=2))
 np.savez(OUT/f'{method}{d}_reconstruction.npz',reconstructed=rec,reference_ids=ids)
 print(json.dumps({k:v for k,v in r.items() if k not in ('per_class','validation_history')}),flush=True)
# Re-evaluate existing baselines with identical additional structure metrics.
for d in (50,100):
 if done('pca',d) and done('ae',d):continue
 rec=(a['pcs'][ids,:d]@a['components'][:d]+a['pca_mean'])*a['scale']+a['mean']
 measure('pca',d,rec,{'reused':True})
 rec=np.load(ROOT/f'results/nonlinear_pilot/ae{d}_samples.npz')['reconstructed']
 measure('ae',d,rec,{'reused':True})
for d in (200,400):
 if done('pca',d) and done('ae',d):continue
 start=time.perf_counter();pca=PCA(n_components=d,svd_solver='randomized',random_state=20261028).fit(x[tr]);fitsec=time.perf_counter()-start
 rec=pca.inverse_transform(pca.transform(x[ids]))*a['scale']+a['mean']
 np.savez(OUT/f'pca{d}_representation.npz',components=pca.components_,mean=pca.mean_)
 measure('pca',d,rec,{'fit_seconds':fitsec,'threads':1,'explained_variance_ratio':float(pca.explained_variance_ratio_.sum()),'reused':False})
 torch.manual_seed(0);encoder=nn.Sequential(nn.Linear(1000,512),nn.SiLU(),nn.Linear(512,d));decoder=nn.Sequential(nn.Linear(d,512),nn.SiLU(),nn.Linear(512,1000))
 opt=torch.optim.AdamW(list(encoder.parameters())+list(decoder.parameters()),lr=1e-3,weight_decay=1e-5)
 xt=torch.tensor(x[tr]);xv=torch.tensor(x[va]);best=float('inf');history=[];start=time.perf_counter()
 for epoch in range(30):
  encoder.train();decoder.train()
  for batch in torch.randperm(len(tr)).split(256):
   loss=(decoder(encoder(xt[batch]))-xt[batch]).square().mean();assert torch.isfinite(loss)
   opt.zero_grad();loss.backward();opt.step()
  encoder.eval();decoder.eval()
  with torch.no_grad():
   v=sum(float((decoder(encoder(xv[b]))-xv[b]).square().sum()) for b in torch.arange(len(va)).split(512))/xv.numel()
  history.append(v)
  if v<best:best=v;bestepoch=epoch+1;state=(copy.deepcopy(encoder.state_dict()),copy.deepcopy(decoder.state_dict()))
  if (epoch+1)%5==0:print(f'AE{d} epoch {epoch+1}: validation MSE {v:.6f}',flush=True)
 fitsec=time.perf_counter()-start;encoder.load_state_dict(state[0]);decoder.load_state_dict(state[1]);encoder.eval();decoder.eval()
 with torch.no_grad():rec=decoder(encoder(torch.tensor(x[ids]))).numpy()*a['scale']+a['mean']
 torch.save({'encoder':state[0],'decoder':state[1],'dimension':d,'best_epoch':bestepoch},OUT/f'ae{d}.pt')
 measure('ae',d,rec,{'fit_seconds':fitsec,'threads':1,'best_epoch':bestepoch,'validation_mse_standardized':best,'validation_history':history,'epochs':30,'reused':False})
lines=['# PCA·AE 200/400차원 압축·복원 비교','', '2026-10-29. 기존과 동일한 학습/검증 분리 및 검증 세포 500개. 생성 모델을 사용하지 않은 복원 실험이다. AE는 기존과 같은 hidden512, AdamW1e-3, batch256, 30epochs 및 검증 MSE 최저 checkpoint를 사용했다. PCA는 각 차원에 대해 train에서 새로 fit했다.','', '| 방법 | 차원 | 퍼짐 유지 | 복원 MSE ↓ | 동일 세포 W1 ↓ | 클래스 중심 간 거리 유지 |','|---|---:|---:|---:|---:|---:|']
for r in sorted(rows,key=lambda r:(r['dimension'],r['method'])):
 lines.append(f"| {r['method'].upper()} | {r['dimension']} | {r['spread_ratio']:.1%} | {r['mse_expression']:.3f} | {r['paired_W1']:.2f} | {r['class_centroid_distance_ratio_n_ge_10']:.1%} |")
lines+=['','## 해석 범위','','- 퍼짐은 원발현 공간의 평균 쌍별 거리다. 생물학적 다양성이나 세포 종류 개수의 보존율이 아니다.','- 클래스 중심 간 거리는 표본 10개 이상인 종류들의 평균 벡터 사이 평균 거리 비율이다. 그 값 하나로 전체 배치나 marker 보존을 보장하지 않는다.','- 종류별 내부 퍼짐과 복원 MSE는 summary.json에 기록했다. BP는 500개 참조에 없고 MoP는 4개라 희귀 상태 평가가 제한된다.','- PCA 분산 설명률은 표준화 공간 기준이며 발현 공간의 퍼짐 비율과 다르다.','- AE hidden512 구조를 유지했으므로 latent 차원 이외의 모델 용량은 충분히 탐색하지 않았다.','- 단일 seed 탐색 실험이며 검증 결과로 checkpoint를 선택했다. 최종 평가 데이터와 생성·선택 실험은 수행하지 않았다.','- 생성된 샘플과 실제 데이터 사이의 거리와 같은 세포를 복원한 거리는 직접 동일한 과제로 해석하지 않는다.','']
(OUT/'결과요약.md').write_text('\n'.join(lines))
