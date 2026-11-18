"""Read-only model diagnosis; saves separate artifacts, never updates training state.

Small fixed-seed galleries are qualitative diagnostics, not quality benchmarks.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image

import automatic as a
from gm.unet import Attn


def sheet(path, rows, labels):
    canvas = Image.new('RGB', (2560, len(rows) * 282), 'white')
    draw = ImageDraw.Draw(canvas)
    for j, (row, label) in enumerate(zip(rows, labels)):
        draw.text((6, j * 282 + 6), label, fill='black')
        for i, x in enumerate(row[:10]):
            canvas.paste(to_pil_image((x.cpu().clamp(-1, 1) + 1) / 2), (256*i, 282*j+26))
    canvas.save(path)


def algebra_checks():
    """Known-answer synthetic endpoint tests exercise actual production samplers."""
    target = torch.linspace(-.8, .8, 48).reshape(1, 3, 4, 4)
    flow = a.FlowMatching(device='cpu')
    diffusion = a.Diffusion(device='cpu')

    class FlowOracle(torch.nn.Module):
        def forward(self, x, tau, y=None):
            return (target-x) / tau[:, None, None, None].clamp_min(1e-7)

    class DiffOracle(torch.nn.Module):
        def forward(self, x, tau, y=None):
            t = (tau*diffusion.T).round().long()
            sa = diffusion.sa[t][:, None, None, None]
            s1m = diffusion.s1m[t][:, None, None, None]
            return (sa*x-target) / s1m

    results = {}
    for sampler in ('euler', 'euler_sde', 'midpoint'):
        x, _ = flow.sample(FlowOracle(), target.shape, steps=100, sampler=sampler,
                           churn=.760, generator=torch.Generator().manual_seed(42))
        results['flow_'+sampler+'_endpoint_error'] = (x-target).abs().max().item()
    for sampler in ('ddpm', 'ddim'):
        x, _ = diffusion.sample(DiffOracle(), target.shape, steps=100, sampler=sampler,
                                generator=torch.Generator().manual_seed(42))
        results['diffusion_'+sampler+'_endpoint_error'] = (x-target).abs().max().item()
    results['flow_oracle_training_loss'] = flow.training_loss(FlowOracle(), target, None).item()
    results['diffusion_oracle_training_loss'] = diffusion.training_loss(DiffOracle(), target, None).item()
    x, _ = flow.sample(FlowOracle(), target.shape, sampler='euler', generator=torch.Generator().manual_seed(42))
    z, _ = flow.sample(FlowOracle(), target.shape, sampler='euler_sde', churn=0,
                      generator=torch.Generator().manual_seed(42))
    results['flow_zero_churn_matches_euler'] = torch.equal(x,z)
    assert all(v < 1e-5 for k,v in results.items() if k != 'flow_zero_churn_matches_euler'), results
    assert results['flow_zero_churn_matches_euler']
    return results


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', type=Path, default=a.ROOT/'artifacts/visual_diagnosis_v1')
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    previous = json.loads((out/'results.json').read_text()) if (out/'results.json').exists() else {}
    result = dict(algebra=algebra_checks(), seed=31001, images_per_condition=20,
                  note='Qualitative diagnostic only; no training or official evaluation changes. Each batch seed = 31001 + image offset, so initial noise matches across samplers.',
                  source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in [Path(__file__), a.PROJECT/'Generate_Model/gm/flow.py',
                                 a.PROJECT/'Generate_Model/gm/diffusion.py',
                                 a.PROJECT/'Generate_Model/gm/unet.py']})
    def log(stage, **kw):
        a.write_json(out/'status.json', dict(stage=stage, timestamp=time.time(), **kw))
        print(stage, kw, flush=True)
    log('reconstruction')
    ae = a.AE(3,4,64,width=64,img=256,kl=True).to(args.device).eval()
    ae.load_state_dict(a.load(a.ROOT/'artifacts/ae_256_z4x64_w64_seed42/best.pt')['model'])
    latent_root = a.ROOT/'artifacts/latent_first_v1'
    cache = a.load(latent_root/'train_latents.pt')
    mu, sd, scale = cache['mu'].to(args.device), cache['sd'].to(args.device), cache['scale']
    dataset = a.Images('validation')
    indices = [[i for i,r in enumerate(dataset.rows) if r['label']==c][:2] for c in range(10)]
    indices = [indices[c][rep] for rep in range(2) for c in range(10)]
    originals, recons = [], []
    roundtrip_error = 0.
    for start in range(0,len(indices),4):
        x = torch.stack([dataset[i][0] for i in indices[start:start+4]]).to(args.device)
        raw = ae.encode(x)
        z = (raw-mu)/sd*scale
        restored = z/scale*sd+mu
        roundtrip_error = max(roundtrip_error, (restored-raw).abs().max().item())
        originals.extend(x.cpu().unbind())
        recons.extend(ae.decode(restored).cpu().unbind())
    mse = (torch.stack(originals)-torch.stack(recons)).square().flatten(1).mean(1)
    result['reconstruction'] = dict(split='validation', indices=indices,
        paths=[dataset.rows[i]['path'] for i in indices], mean_mse=mse.mean().item(),
        mean_psnr=(10*torch.log10(4/mse)).mean().item(),
        latent_normalization_roundtrip_max_error=roundtrip_error)
    sheet(out/'reconstruction.png', [originals[:10],recons[:10],originals[10:],recons[10:]],
          ['Validation original - sample 1','AE reconstruction - sample 1',
           'Validation original - sample 2','AE reconstruction - sample 2'])
    # Verify that cached latents and labels correspond to the actual training inputs.
    train = a.Images('train')
    x = torch.stack([train[i][0] for i in range(4)]).to(args.device)
    encoded = (ae.encode(x)-mu)/sd*scale
    result['cache_check'] = dict(first4_max_error=(encoded.cpu()-cache['z'][:4]).abs().max().item(),
                                first4_labels_match=cache['y'][:4].tolist()==[train[i][1] for i in range(4)],
                                scale=scale, sd=sd.cpu().flatten().tolist())
    del cache
    result['models'] = {}
    for space in ('latent', 'pixel'):
        for kind in ('flow','diffusion'):
            name = f'{space}_{kind}'
            if name in previous.get('models',{}) and (out/f'{name}_samplers.png').exists():
                result['models'][name] = previous['models'][name]
                log(name, action='reuse_completed_diagnostic')
                continue
            root = latent_root if space=='latent' else a.ROOT/'artifacts/automatic_v1'
            paths = sorted((root/'plateau'/name).glob('step_*/ema.pt'))
            chosen = [paths[i] for i in sorted(set([0,len(paths)//2,len(paths)-1]))]
            side,ch = (64,4) if space=='latent' else (256,3)
            net = a.UNet(in_ch=ch,base=64,mult=(1,2,2,2),num_res=2,attn_res=(16,8),img_size=side).to(args.device).eval()
            method = a.FlowMatching(device=args.device,x1_clip=1. if space=='pixel' else None) if kind=='flow' else a.Diffusion(device=args.device,x0_clip=1. if space=='pixel' else None)
            model_result = dict(attention_modules=[n for n,m in net.named_modules() if isinstance(m,Attn)],
                                parameters=sum(p.numel() for p in net.parameters()), conditions=[])
            result['models'][name] = model_result
            def sample(sampler, steps=100, w=1.):
                sample_path = out/f'{name}_{ck["step"]}_{sampler}_{steps}_cfg{w}.pt'
                if sample_path.exists():
                    cached = a.load(sample_path)
                    return list(cached['images'].unbind()), cached['stats']
                images, stats = [], []
                started = time.perf_counter()
                for offset in range(0,20,4):
                    g = torch.Generator(device=args.device).manual_seed(result['seed']+offset)
                    y = torch.arange(offset,offset+4,device=args.device)%10
                    kwargs = dict(churn=.760) if kind=='flow' else dict(eta=0. if sampler=='ddim' else 1.)
                    z, st = method.sample(net,(4,ch,side,side),y=y,steps=steps,sampler=sampler,w=w,generator=g,**kwargs)
                    st.update(raw_std=z.std().item(),raw_absmax=z.abs().max().item(),finite=bool(z.isfinite().all()))
                    if space=='latent':
                        z = ae.decode(z/scale*sd+mu)
                    st['image_outside_range'] = (z.abs()>1).float().mean().item()
                    images.extend(z.clamp(-1,1).cpu().unbind()); stats.append(st)
                details = dict(sampler=sampler,steps=steps,guidance=w,batch=4,
                               seconds=time.perf_counter()-started,stats=stats)
                a.save(sample_path,dict(images=torch.stack(images),stats=details))
                return images, details
            timeline, labels = [], []
            standard = 'euler_sde' if kind=='flow' else 'ddpm'
            for ckpath in chosen:
                ck = a.load(ckpath)
                net.load_state_dict(ck['ema'])
                log(name, action='checkpoint',step=ck['step'])
                images, stats = sample(standard)
                stats.update(checkpoint=str(ckpath),step=ck['step'])
                model_result['conditions'].append(stats)
                timeline.extend([images[:10],images[10:]])
                labels.extend([f'{name} step {ck["step"]} / seed 31001 / sample {i+1}' for i in range(2)])
            sheet(out/f'{name}_timeline.png',timeline,labels)
            variants = [('euler',100,1.),('midpoint',50,1.),('euler_sde',400,1.),('euler_sde',100,2.)] if kind=='flow' else [('ddim',100,1.),('ddpm',400,1.),('ddpm',100,2.)]
            rows, labels = [images[:10]], [f'{name} step {ck["step"]}: baseline {standard} steps=100 CFG=1']
            for sampler,steps,w in variants:
                log(name, action='sampler',sampler=sampler,steps=steps,guidance=w)
                images,stats = sample(sampler,steps,w)
                stats.update(checkpoint=str(chosen[-1]),step=ck['step'])
                model_result['conditions'].append(stats)
                rows.append(images[:10]); labels.append(f'{sampler} steps={steps} CFG={w} / same initial noise, sample 1')
            sheet(out/f'{name}_samplers.png',rows,labels)
            del net
            a.write_json(out/'results.json',result)
    log('completed')


if __name__ == '__main__':
    main()
