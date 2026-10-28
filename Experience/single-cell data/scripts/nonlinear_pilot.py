"""Train-only nonlinear representations and conditional flow validation pilots."""
import os
os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/single_cell_numba_cache')
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from evaluate_reconstruction import w1,spread
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/nonlinear_pilot';OUT.mkdir(exist_ok=True,parents=True)
p=argparse.ArgumentParser();p.add_argument('--method',choices=['ae','umap'],required=True);p.add_argument('--dim',type=int,required=True);p.add_argument('--epochs',type=int,default=30);p.add_argument('--flow-seconds',type=float,default=30);args=p.parse_args()
tag=f'{args.method}{args.dim}';progress=OUT/f'{tag}_status.json'
def status(stage,**kw):
 progress.write_text(json.dumps({'stage':stage,'time':time.time(),**kw},indent=2));print(stage,kw,flush=True)
torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
a=np.load(ROOT/'data/prepared/cite.npz');tr=a['train'];va=a['val'];x=a['x'];labels,y=np.unique(a['labels'],return_inverse=True)
rng=np.random.default_rng(20261028);ids=rng.choice(va,500,replace=False);other=rng.choice(np.setdiff1d(va,ids),500,replace=False)
# Preserve the exact generation label RNG from the previous pilot.
rng=np.random.default_rng(20261028);rng.choice(va,500,replace=False);gy=rng.choice(y[tr],500,replace=True)
real=x[ids]*a['scale']+a['mean'];independent=x[other]*a['scale']+a['mean']
encoder=nn.Sequential(nn.Linear(1000,512),nn.SiLU(),nn.Linear(512,args.dim))
decoder=nn.Sequential(nn.Linear(args.dim,512),nn.SiLU(),nn.Linear(512,1000))
xt=torch.tensor(x[tr]);xv=torch.tensor(x[va]);start=time.perf_counter();umap_fit=0
if args.method=='umap':
 import umap,joblib
 status('umap_fit',n_train=len(tr),dimension=args.dim)
 mapper=umap.UMAP(n_components=args.dim,n_neighbors=15,min_dist=.1,n_epochs=100,random_state=0,transform_seed=0,n_jobs=1)
 ztr=mapper.fit_transform(x[tr]);umap_fit=time.perf_counter()-start
 status('umap_transform_validation',fit_seconds=umap_fit)
 zva=mapper.transform(x[va]);mu=ztr.mean(0);sd=np.maximum(ztr.std(0),1e-6)
 zt=torch.tensor((ztr-mu)/sd);zv=torch.tensor((zva-mu)/sd)
 joblib.dump(mapper,OUT/f'{tag}_mapper.joblib')
 params=decoder.parameters()
else:params=list(encoder.parameters())+list(decoder.parameters())
opt=torch.optim.AdamW(params,lr=1e-3,weight_decay=1e-5)
best=float('inf');best_state=None;history=[];train_start=time.perf_counter()
for epoch in range(args.epochs):
 encoder.train();decoder.train()
 for batch in torch.randperm(len(tr)).split(256):
  z=encoder(xt[batch]) if args.method=='ae' else zt[batch]
  loss=(decoder(z)-xt[batch]).square().mean();assert torch.isfinite(loss)
  opt.zero_grad();loss.backward();opt.step()
 encoder.eval();decoder.eval()
 with torch.no_grad():
  losses=[]
  for batch in torch.arange(len(va)).split(512):
   z=encoder(xv[batch]) if args.method=='ae' else zv[batch]
   losses.append(float((decoder(z)-xv[batch]).square().sum()))
  v=sum(losses)/xv.numel()
 history.append(v)
 if v<best:best=v;best_state=(copy.deepcopy(encoder.state_dict()),copy.deepcopy(decoder.state_dict()));best_epoch=epoch+1
 if (epoch+1)%5==0:status('representation_training',epoch=epoch+1,validation_mse=v)
encoder.load_state_dict(best_state[0]);decoder.load_state_dict(best_state[1]);encoder.eval();decoder.eval()
with torch.no_grad():
 if args.method=='ae':
  zt=encoder(xt);zv=encoder(xv);mu=zt.mean(0).numpy();sd=np.maximum(zt.std(0,unbiased=False).numpy(),1e-6)
  zt=(zt-torch.tensor(mu))/torch.tensor(sd);zv=(zv-torch.tensor(mu))/torch.tensor(sd)
 def decode(z):return decoder(z*torch.tensor(sd)+torch.tensor(mu)) if args.method=='ae' else decoder(z)
 positions=np.array([np.flatnonzero(va==i)[0] for i in ids])
 rec=decode(zv[positions]).numpy()*a['scale']+a['mean']
prepsec=time.perf_counter()-start
# Same latent generator architecture/sampler as PCA pilot.
torch.manual_seed(0);d=args.dim
net=nn.Sequential(nn.Linear(d+1+len(labels),256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,d))
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-5);yt=torch.tensor(y[tr])
def pred(z,t,lab):return net(torch.cat([z,t,nn.functional.one_hot(lab,len(labels)).float()],1))
status('flow_training');start=time.perf_counter();steps=0
while time.perf_counter()-start<args.flow_seconds:
 batch=torch.randint(len(tr),(256,));target=zt[batch].detach();noise=torch.randn_like(target);t=torch.rand(256,1)
 loss=(pred((1-t)*noise+t*target,t,yt[batch])-(target-noise)).square().mean();assert torch.isfinite(loss)
 opt.zero_grad();loss.backward();opt.step();steps+=1
flowsec=time.perf_counter()-start;net.eval();start=time.perf_counter()
with torch.no_grad():
 z=torch.randn(500,d);lab=torch.tensor(gy)
 for step in range(100):z=z+pred(z,torch.full((500,1),step/100),lab)/100
 gen=decode(z).numpy()*a['scale']+a['mean']
gensec=time.perf_counter()-start
assert np.isfinite(gen).all() and np.isfinite(rec).all()
perclass={}
for label in np.unique(a['labels'][ids]):
 mask=a['labels'][ids]==label
 perclass[str(label)]={'n':int(mask.sum()),'reconstruction_spread_ratio':spread(rec[mask])/spread(real[mask]) if mask.sum()>1 else None}
row={'method':args.method,'dimension':d,'device':'cpu','seed':0,'scope':'validation pilot only; not equal-total-budget or final test','n_train':len(tr),'n_validation':len(va),'n_evaluated':500,'epochs':args.epochs,'best_epoch':best_epoch,'validation_mse_standardized':best,'validation_history':history,'representation_seconds':prepsec,'umap_fit_seconds':umap_fit,'flow_train_seconds':flowsec,'flow_steps':steps,'generation_decode_seconds':gensec,'reconstruction_W1':w1(real,rec),'reconstruction_independent_W1':w1(independent,rec),'reconstruction_mse_expression':float(np.mean((rec-real)**2)),'reconstruction_spread_ratio':spread(rec)/spread(real),'generated_W1':w1(real,gen),'generated_spread_ratio':spread(gen)/spread(real),'generated_to_reconstruction_spread_ratio':spread(gen)/spread(rec),'reconstruction_negative_fraction':float((rec<0).mean()),'generated_negative_fraction':float((gen<0).mean()),'per_class':perclass,'notes':['UMAP uses learned MLP decoder on real training pairs, not inverse_transform','no clipping; same source data and validation reference as PCA','best validation reconstruction checkpoint; no test access','representation fit cost not included in 30s flow budget; end-to-end timing not yet compared']}
(OUT/f'{tag}.json').write_text(json.dumps(row,indent=2));np.savez(OUT/f'{tag}_samples.npz',reconstructed=rec,generated=gen,reference_ids=ids,generated_labels=gy)
torch.save({'encoder':encoder.state_dict(),'decoder':decoder.state_dict(),'flow':net.state_dict(),'latent_mean':mu.tolist(),'latent_scale':sd.tolist()},OUT/f'{tag}.pt')
status('complete',reconstruction_spread=row['reconstruction_spread_ratio'],generated_spread=row['generated_spread_ratio'])
