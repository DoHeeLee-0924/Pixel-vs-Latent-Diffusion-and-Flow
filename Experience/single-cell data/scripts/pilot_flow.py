"""Conditional independent flow-matching pilot; validation only, not final results."""
import argparse,json,time,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import cdist,pdist
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=30);p.add_argument('--device',default='cpu');args=p.parse_args()
torch.set_num_threads(4)
a=np.load(ROOT/'data/prepared/cite.npz');classes,y=np.unique(a['labels'],return_inverse=True)
train=a['train'];val=a['val'];rng=np.random.default_rng(20261028)
real_ids=rng.choice(val,500,replace=False)
real=a['x'][real_ids]*a['scale']+a['mean']
# Matched validation label allocation; pilot diagnostic only, not a production selection quota.
# Generation uses training proportions; validation reference is a random independent sample.
geny=rng.choice(y[train],size=500,replace=True)
out=ROOT/('results/pilot_cpu' if args.device=='cpu' else 'results/pilot_gpu');out.mkdir(parents=True,exist_ok=True)
rows=[]
for dim in (1000,50,100):
 torch.manual_seed(0)
 x=a['x'] if dim==1000 else a['pcs'][:,:dim]
 # Whiten PCA coordinates using training-only variances for similar noise scale.
 latent_scale=np.ones(dim,dtype='float32') if dim==1000 else np.maximum(x[train].std(0),1e-6)
 x=x/latent_scale
 xt=torch.tensor(x[train],device=args.device);yt=torch.tensor(y[train],device=args.device)
 net=nn.Sequential(nn.Linear(dim+1+len(classes),256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,dim)).to(args.device)
 opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-5)
 def predict(z,t,labels):
  return net(torch.cat((z,t,nn.functional.one_hot(labels,len(classes)).float()),1))
 def sync():
  if args.device.startswith('cuda'):torch.cuda.synchronize()
 sync();start=time.perf_counter();steps=0
 while time.perf_counter()-start<args.seconds:
  ids=torch.randint(len(xt),(256,),device=args.device);target=xt[ids];noise=torch.randn_like(target);t=torch.rand(256,1,device=args.device)
  loss=(predict((1-t)*noise+t*target,t,yt[ids])-(target-noise)).square().mean()
  assert torch.isfinite(loss),'Nonfinite loss'
  opt.zero_grad();loss.backward();opt.step();sync();steps+=1
 trainsec=time.perf_counter()-start
 net.eval();sync();start=time.perf_counter()
 with torch.no_grad():
  labels=torch.tensor(geny,device=args.device);z=torch.randn(500,dim,device=args.device)
  for step in range(100):z=z+predict(z,torch.full((500,1),step/100,device=args.device),labels)/100
  sample=z.cpu().numpy()*latent_scale
  if dim!=1000:sample=sample@a['components'][:dim]+a['pca_mean']
  sample=sample*a['scale']+a['mean']
 sync();gensec=time.perf_counter()-start
 assert np.isfinite(sample).all()
 cost=cdist(real,sample);ri,ci=linear_sum_assignment(cost)
 row={'representation':'genes1000' if dim==1000 else f'pca{dim}','device':args.device,'status':'pilot_only','seed':0,'steps':steps,'train_seconds':trainsec,'generation_decode_seconds':gensec,'nfe':100,'n_samples':500,'validation_W1':float(cost[ri,ci].mean()),'feature_spread_ratio':float(pdist(sample).mean()/pdist(real).mean()),'negative_fraction':float((sample<0).mean()),'last_loss':float(loss.detach()),'selection':'none','note':'validation pilot; no final test or selection; no clipping; verify GPU co-tenancy before timing interpretation'}
 rows.append(row);(out/'summary.json').write_text(json.dumps(rows,indent=2))
 np.savez(out/f'samples_{dim}.npz',samples=sample,labels=geny)
 torch.save({'state_dict':net.state_dict(),'dim':dim,'classes':classes.tolist(),'latent_scale':latent_scale.tolist()},out/f'model_{dim}.pt')
 print(json.dumps(row),flush=True)
