"""Test retention, fixed seeds, idempotent resumption, and paired reporting."""
import json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import automatic as a
import plateau as p
with tempfile.TemporaryDirectory() as tmp:
 a.RUN=Path(tmp)
 (a.RUN/'plateau_enabled.json').write_text('{}')
 cl=a.RUN/'classifier.pt';cl.write_bytes(b'frozen_classifier_fixture')
 args=SimpleNamespace(base=16,device='cpu',batch=16,nfe=100)
 ref=dict(classifier=str(cl),confidence_q05=.5)
 net=torch.nn.Linear(1,1)
 ck=a.RUN/'pixel_flow_latest.pt'
 calls=[]
 def score(*args,**kwargs):
  calls.append(args[5])
  return dict(accuracy=.8+(args[5]%5)*.001,unknown=.1,evaluation_seconds=1.,per_class_accuracy=[.8]*10),[]
 with patch.object(a,'UNet',side_effect=lambda **kw:torch.nn.Linear(1,1)),patch.object(a,'generated_score',side_effect=score):
  for step in (72000,72000,72500,77000,82000,87000):
   a.save(ck,dict(ema=net.state_dict(),step=step,train_seconds=step/2))
   p.diagnose(a,'pixel_flow',ck,None,ref,args)
  assert calls==p.SEEDS*4
  folder=a.RUN/'plateau'/'pixel_flow'
  assert len(list(folder.glob('step_*/ema.pt')))==4
  comparison=json.loads((folder/'comparison.json').read_text())
  assert comparison['paired_change']['mean']==0.
  assert comparison['paired_change']['to_step']==87000
  # Resume only the missing seed after an interrupted diagnostic.
  latest=folder/'step_000087000'
  (latest/'summary.json').unlink();(latest/f'seed_{p.SEEDS[-1]}.json').unlink()
  p.diagnose(a,'pixel_flow',ck,None,ref,args)
  assert len(calls)==21 and calls[-1]==p.SEEDS[-1]
 print('PASS: immutable interval archives, fixed seeds, no duplicate evaluations, paired summary, partial evaluation resume')
