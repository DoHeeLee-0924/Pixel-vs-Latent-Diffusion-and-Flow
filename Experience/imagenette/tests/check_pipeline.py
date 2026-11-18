"""Bounded integration check with real images; all outputs stay in a temp folder."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import automatic as a
from torchvision.models import resnet18

torch.set_num_threads(4)
device = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
args = SimpleNamespace(device=device, seed=42, batch=2, base=16, interval=1, scan=10, confirm=10, nfe=2)
clf = resnet18(weights=None, num_classes=10).to(device).eval()
with tempfile.TemporaryDirectory(prefix='imagenette_pipeline_') as temp:
    a.RUN = Path(temp)
    reference = dict(target=1.1, confidence_q05=.1)  # Unreachable test sentinel, NOT experiment target.
    assert a.train_chunk('flow', 'pixel', clf, reference, args) is False
    assert a.train_chunk('flow', 'pixel', clf, reference, args) is False
    assert a.load(a.RUN/'pixel_flow_latest.pt')['step'] == 2
    assert len((a.RUN/'pixel_flow.jsonl').read_text().splitlines()) == 2
    assert json.loads((a.RUN/'pixel_flow.json').read_text())['status'] == 'not_reached_continuing'
    reference['target'] = -1.  # Force confirmation branch for integration coverage only.
    assert a.train_chunk('diffusion', 'pixel', clf, reference, args) is True
    assert a.train_chunk('diffusion', 'pixel', clf, reference, args) is True
    assert a.load(a.RUN/'pixel_diffusion_latest.pt')['step'] == 1
    ae = a.AE(3,4,64,width=16,img=256,kl=True).to(device).eval()
    x=torch.stack([a.Images()[i][0] for i in range(2)]).to(device)
    with torch.no_grad(): z=ae.encode(x).cpu()
    mu=z.mean((0,2,3),keepdim=True); sd=z.std((0,2,3),keepdim=True).clamp_min(1e-6)
    cache=dict(z=(z-mu)/sd*.5, y=torch.tensor([a.Images()[i][1] for i in range(2)]),mu=mu,sd=sd,scale=.5)
    for kind in ('flow','diffusion'):
        a.write_json(a.RUN/f'pixel_{kind}.json', dict(status='reached', train_seconds=1000.))
        assert a.train_chunk(kind,'latent',clf,reference,args,ae,cache) is True
        assert json.loads((a.RUN/f'latent_{kind}.json').read_text())['status'] == 'reached'
        (a.RUN/f'latent_{kind}.json').unlink()
        reference['target'] = 1.1
        cap = .000001 if kind == 'flow' else .000002
        a.write_json(a.RUN/f'pixel_{kind}.json', dict(status='reached', train_seconds=cap))
        before = a.load(a.RUN/f'latent_{kind}_latest.pt')['step']
        assert a.train_chunk(kind,'latent',clf,reference,args,ae,cache) is True
        result=json.loads((a.RUN/f'latent_{kind}.json').read_text())
        assert result['status']=='time_limit' and result['cap_seconds']==cap
        assert result['cap_source']==f'pixel_{kind}' and result['confirm'] is not None
        assert a.load(a.RUN/f'latent_{kind}_latest.pt')['step']==before
        assert a.train_chunk(kind,'latent',clf,reference,args,ae,cache) is True
        reference['target']=-1.
print('PASS: pixel continuation/resume; latent early reach; method-matched caps; exhausted-budget resume performs no extra update; final evaluation and terminal skip')
