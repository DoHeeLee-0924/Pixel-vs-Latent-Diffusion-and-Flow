"""Real-data plumbing checks; NOT trained models or scientific performance."""
import argparse
import json
import sys
import time

import torch
from data import ROOT, PROJECT, Images

sys.path.insert(0, str(PROJECT / "Generate_Model"))
from gm.unet import UNet
from gm.latent import AE
from gm.diffusion import Diffusion
from gm.flow import FlowMatching


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    ds = Images()
    x, label = ds[0]
    x = x.unsqueeze(0).to(args.device)
    y = torch.tensor([label], device=args.device)
    rows = []
    start = time.perf_counter()
    ae = AE(3, 4, 32, width=16, img=256, kl=True).to(args.device)
    reconstructed = ae(x)
    loss = (reconstructed - x).square().mean()
    loss.backward()
    assert reconstructed.shape == x.shape and torch.isfinite(loss)
    rows.append(dict(check="AE backward", loss=loss.item(), shape=list(reconstructed.shape)))
    for space, z in [("pixel", x), ("latent_untrained", ae.encode(x).detach())]:
        # Identical topology/width across spaces; small width is smoke-only.
        net = UNet(in_ch=z.shape[1], base=16, mult=(1, 2, 2, 2),
                   num_res=1, attn_res=(), img_size=z.shape[-1]).to(args.device)
        for cls in (Diffusion, FlowMatching):
            method = cls(device=args.device)
            net.zero_grad(set_to_none=True)
            loss = method.training_loss(net, z, y)
            loss.backward()
            assert torch.isfinite(loss)
            assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
            net.eval()
            kwargs = dict(sampler="ddpm", eta=1.) if cls is Diffusion else dict(sampler="euler_sde", churn=.760)
            sample, _ = method.sample(net, tuple(z.shape), y=y, steps=2, **kwargs)
            assert sample.shape == z.shape and torch.isfinite(sample).all()
            net.train()
            rows.append(dict(check=f"{space}/{method.NAME} backward+sample", loss=loss.item(), shape=list(sample.shape)))
    result = dict(status="passed", scope="plumbing only: random AE/UNet, base16, NFE2; NOT quality evaluation",
                  device=args.device, seconds=time.perf_counter()-start, checks=rows)
    (ROOT / "results" / "smoke.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
