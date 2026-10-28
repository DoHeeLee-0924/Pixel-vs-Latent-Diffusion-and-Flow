"""PCA-only controls; fixed validation samples, no final-test evaluation."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist,pdist
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[1]
def w1(a,b):
    cost=cdist(a,b);r,c=linear_sum_assignment(cost)
    return float(cost[r,c].mean())
def spread(a):return float(pdist(a).mean())
def main():
    a=np.load(ROOT/'data/prepared/cite.npz');val=a['val']
    rng=np.random.default_rng(20261028)
    ids=rng.choice(val,500,replace=False) # exact same reference as CPU pilot
    other=rng.choice(np.setdiff1d(val,ids),500,replace=False)
    scale,mean=a['scale'],a['mean']
    real=a['x'][ids]*scale+mean
    independent=a['x'][other]*scale+mean
    labels=a['labels'][ids]
    assert len(set(ids)&set(other))==0
    assert not set(ids)&set(a['test'])
    reference_spread=spread(real)
    rows=[]
    for d in (50,100):
        rec=(a['pcs'][ids,:d]@a['components'][:d]+a['pca_mean'])*scale+mean
        assert np.isfinite(rec).all()
        generated=np.load(ROOT/f'results/pilot_cpu/samples_{d}.npz')['samples']
        perclass={}
        for label in np.unique(labels):
            mask=labels==label
            perclass[str(label)]={'n':int(mask.sum()),'reconstruction_spread_ratio':spread(rec[mask])/spread(real[mask]) if mask.sum()>1 else None}
        rows.append({'dimension':d,'paired_reconstruction_W1':w1(real,rec),'independent_reference_reconstruction_W1':w1(independent,rec),'reconstruction_spread_ratio':spread(rec)/reference_spread,'reconstruction_mse':float(np.mean((rec-real)**2)),'negative_fraction':float((rec<0).mean()),'generated_W1_to_original':w1(real,generated),'generated_W1_to_reconstruction':w1(rec,generated),'generated_spread_ratio':spread(generated)/reference_spread,'generated_to_reconstruction_spread_ratio':spread(generated)/spread(rec),'per_class':perclass})
    result={'scope':'validation diagnostic only; same 500 reference cells as CPU pilot; no PCA refit; no clipping','n':500,'sampling_seed':20261028,'reference_indices':ids.tolist(),'independent_indices':other.tolist(),'identity_W1':w1(real,real),'independent_real_W1':w1(real,independent),'independent_real_spread_ratio':spread(independent)/reference_spread,'rows':rows,'limitations':['paired reconstruction is an easier task than new-sample generation; raw W1 not an additive attribution','spread is mean pairwise distance, not fraction of cell types retained','single validation subsample and one generator training seed; not biological or causal proof']}
    assert result['identity_W1']==0
    out=ROOT/'results/reconstruction_control';out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('indices')},indent=2))
if __name__=='__main__':main()
