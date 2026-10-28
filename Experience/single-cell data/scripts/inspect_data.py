import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.vendor'))
import h5py,numpy as np
with h5py.File(ROOT/'data/op_cite_inputs_0.h5ad','r') as f:
 out={}
 def visit(name,obj):
  if isinstance(obj,h5py.Dataset):
   out[name]={'shape':list(obj.shape),'dtype':str(obj.dtype)}
   if name.startswith(('obs/','var/','uns/')) and obj.size<100:
    out[name]['values']=obj.asstr()[()].tolist() if obj.dtype.kind in 'OS' else obj[()].tolist()
 f.visititems(visit)
 x=f['X'];out['X_attrs']={k:str(v) for k,v in x.attrs.items()}
 if isinstance(x,h5py.Group):
  a=x['data'][:1000000];out['X_sample']={'min':float(a.min()),'max':float(a.max()),'fraction_noninteger':float(np.mean(a!=np.floor(a)))}
 (ROOT/'manifests/data_inspection.json').write_text(json.dumps(out,indent=2,default=str))
 print(json.dumps(out,indent=2,default=str))
