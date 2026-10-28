"""Train-only feature selection/PCA; pilot inspects validation, never test values."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.vendor'))
import h5py,numpy as np
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def read_column(group):
 if isinstance(group,h5py.Group):
  cats=group['categories'].asstr()[:] if group['categories'].dtype.kind in 'OS' else group['categories'][:]
  codes=group['codes'][:]
  assert (codes>=0).all(), 'Missing metadata labels require explicit handling'
  return cats[codes]
 return group.asstr()[:] if group.dtype.kind in 'OS' else group[:]

if __name__=='__main__':
 t0=time.perf_counter()
 with h5py.File(ROOT/'data/op_cite_inputs_0.h5ad') as f:
  g=f['X'];shape=tuple(g.attrs['shape'])
  encoding=g.attrs['encoding-type']
  cls=sparse.csr_matrix if encoding=='csr_matrix' else sparse.csc_matrix
  assert encoding in ('csr_matrix','csc_matrix'),encoding
  X=cls((g['data'][:],g['indices'][:],g['indptr'][:]),shape=shape).tocsr()
  y=read_column(f['obs/cell_type']).astype(str)
  day=read_column(f['obs/day']).astype(str)
  donor=read_column(f['obs/donor']).astype(str)
  ids=read_column(f['obs'][f['obs'].attrs['_index']]).astype(str)
  gene_ids=read_column(f['var/_index']).astype(str)
 assert len(np.unique(donor))==1,'Multiple donors: use donor split instead'
 strata=np.char.add(np.char.add(y,'|'),day)
 groups,counts=np.unique(strata,return_counts=True)
 rare=groups[counts<7];eligible=np.flatnonzero(~np.isin(strata,rare));rare_ids=np.flatnonzero(np.isin(strata,rare))
 train,rest=train_test_split(eligible,test_size=.3,random_state=20261028,stratify=strata[eligible])
 val,test=train_test_split(rest,test_size=.5,random_state=20261028,stratify=strata[rest])
 train=np.concatenate([train,rare_ids])
 assert not(set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
 # Input is an already processed artifact: no automatic re-normalization.
 tr=X[train];mean=np.asarray(tr.mean(0)).ravel();variance=np.asarray(tr.power(2).mean(0)).ravel()-mean**2
 genes=np.argsort(variance)[-1000:]
 a=X[:,genes].toarray().astype('float32')
 scaler=StandardScaler().fit(a[train]);z=scaler.transform(a).astype('float32')
 t=time.perf_counter();pca=PCA(n_components=100,svd_solver='randomized',random_state=20261028).fit(z[train]);pca_fit=time.perf_counter()-t
 t=time.perf_counter();pcs=pca.transform(z).astype('float32');transform=time.perf_counter()-t
 root=ROOT/'data/prepared';root.mkdir(exist_ok=True)
 np.savez(root/'cite.npz',x=z,pcs=pcs,labels=y,day=day,donor=donor,cell_ids=ids,train=train,val=val,test=test,gene_ids=gene_ids[genes],mean=scaler.mean_,scale=scaler.scale_,pca_mean=pca.mean_,components=pca.components_)
 metrics={}
 for d in (50,100):
  rec=(pcs[val,:d]@pca.components_[:d]+pca.mean_)*scaler.scale_+scaler.mean_
  metrics[str(d)]={'validation_reconstruction_mse':float(np.mean((rec-a[val])**2)),'explained_variance_ratio':float(pca.explained_variance_ratio_[:d].sum())}
 report={'rare_strata_train_only':rare.tolist(),'rare_strata_cells':len(rare_ids),'n_cells':len(y),'input_genes':X.shape[1],'selected_genes':len(genes),'split_counts':{'train':len(train),'validation':len(val),'test':len(test)},'donors':np.unique(donor).tolist(),'cell_types':np.unique(y).tolist(),'days':np.unique(day).tolist(),'split_seed':20261028,'selection':'top training variance on supplied expression values; NOT scanpy HVG','normalization':'preserve supplied processed expression; no second log/normalization','pca_fit_seconds':pca_fit,'pca_transform_all_seconds':transform,'total_preparation_seconds':time.perf_counter()-t0,'reconstruction':metrics,'limitation':'single donor; upstream preprocessing performed before our split cannot be undone; no strict raw-data end-to-end claim'}
 (ROOT/'manifests/preparation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
