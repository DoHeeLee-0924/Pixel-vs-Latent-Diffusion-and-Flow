"""Independent fixed-seed diagnostics. Never changes time-to-target decisions."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import t

SEEDS = [31001, 31002, 31003, 31004, 31005]
INTERVAL = 5000


def summarize(folder):
    complete = []
    for path in sorted(folder.glob('step_*/summary.json')):
        complete.append(json.loads(path.read_text()))
    complete.sort(key=lambda x: x['step'])
    if not complete:
        return
    result = {'checkpoints': complete, 'interpretation': 'Need checkpoints spanning at least 15000 updates; no plateau conclusion yet.'}
    if len(complete) > 1:
        first, last = complete[0], complete[-1]
        delta = np.array(last['accuracies']) - np.array(first['accuracies'])
        mean = float(delta.mean())
        half = float(t.ppf(.975, len(delta)-1) * delta.std(ddof=1) / np.sqrt(len(delta)))
        result['paired_change'] = dict(from_step=first['step'], to_step=last['step'], mean=mean,
                                     ci95=[mean-half, mean+half], practical_improvement=.01,
                                     scope='paired evaluation-seed variation, not training-seed uncertainty')
        if last['step'] - first['step'] >= 15000:
            result['interpretation'] = ('Evidence against >=1 percentage point improvement over observed span.'
                if mean+half < .01 else 'Meaningful improvement remains possible; plateau not established.')
    temp = folder / 'comparison.tmp'
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(folder / 'comparison.json')


def diagnose(api, name, checkpoint, clf, reference, args, ae=None, cache=None):
    if not (api.RUN / 'plateau_enabled.json').exists():
        return
    if not checkpoint.exists():
        return
    enabled = json.loads((api.RUN / 'plateau_enabled.json').read_text())
    aligned_from = enabled.get('aligned_from_step')
    aligned_step = None
    if aligned_from is not None:
        current = api.load(checkpoint)
        aligned_step = current['step']
        del current
        if aligned_step < aligned_from or aligned_step % INTERVAL:
            return
    root = api.RUN / 'plateau'
    root.mkdir(exist_ok=True)
    protocol = dict(seeds=SEEDS, images_per_seed=1000, nfe=args.nfe, batch=args.batch,
                    archive_interval_updates=INTERVAL, guidance=1., precision='float32',
                    classifier_sha256=hashlib.sha256(Path(reference['classifier']).read_bytes()).hexdigest(),
                    baseline='first retained checkpoint; older overwritten checkpoints unavailable',
                    target_decisions='unchanged; diagnostics excluded from training time',
                    minimum_span_updates=15000, practical_improvement=.01)
    pp = root / 'protocol.json'
    if pp.exists() and json.loads(pp.read_text()) != protocol:
        raise RuntimeError('Fixed diagnostic protocol differs')
    if not pp.exists():
        api.write_json(pp, protocol)
    folder = root / name
    folder.mkdir(exist_ok=True)
    retained = sorted(folder.glob('step_*'))
    if aligned_step is not None:
        # Preserve older partial diagnostics without running them off schedule.
        retained = [p for p in retained if int(p.name.split('_')[1]) >= aligned_from
                    and int(p.name.split('_')[1]) % INTERVAL == 0]
    # Finish incomplete retained evaluations before taking another checkpoint.
    pending = [p for p in retained if not (p/'summary.json').exists()]
    ck = None
    if not pending:
        ck = api.load(checkpoint)
        step = ck['step']
        if retained and step - int(retained[-1].name.split('_')[1]) < INTERVAL:
            return
        dest = folder / f'step_{step:09d}'
        dest.mkdir(exist_ok=True)
        api.save(dest/'ema.pt', dict(ema=ck['ema'], step=step, train_seconds=ck['train_seconds'],
                                    architecture=ck.get('architecture'),
                                    name=name, base=args.base, protocol=protocol))
        pending = [dest]
        del ck
    for dest in pending:
        ck = api.load(dest/'ema.pt')
        space, kind = name.split('_', 1)
        side,ch = (getattr(args, 'image_size', 256),3) if space=='pixel' else (64,4)
        net = api.UNet(in_ch=ch,base=args.base,mult=getattr(args, 'mult', (1,2,2,2)),num_res=2,
                       attn_res=getattr(args, 'attn_res', (16,8)),img_size=side).to(args.device).eval()
        net.load_state_dict(ck['ema'])
        method = (api.Diffusion(device=args.device,x0_clip=1. if ae is None else None) if kind=='diffusion'
                  else api.FlowMatching(device=args.device,x1_clip=1. if ae is None else None))
        for seed in SEEDS:
            if (api.RUN/'STOP').exists():
                raise InterruptedError('STOP requested during diagnostic')
            output = dest/f'seed_{seed}.json'
            if output.exists():
                continue
            api.status(name,status='plateau_evaluating',step=ck['step'],evaluation_seed=seed,
                       diagnostic_images=1000)
            scored, examples = api.generated_score(net,method,clf,args,1000,seed,reference['confidence_q05'],ae,cache)
            api.save_image(examples, dest/f'seed_{seed}.png', nrow=10, normalize=True, value_range=(-1, 1))
            api.write_json(output,dict(seed=seed,step=ck['step'],**scored))
        rows = [json.loads((dest/f'seed_{seed}.json').read_text()) for seed in SEEDS]
        acc = [row['accuracy'] for row in rows]
        api.write_json(dest/'summary.json',dict(step=ck['step'],train_seconds=ck['train_seconds'],
            seeds=SEEDS,accuracies=acc,mean_accuracy=float(np.mean(acc)),sd_accuracy=float(np.std(acc,ddof=1)),
            mean_unknown=float(np.mean([r['unknown'] for r in rows])),
            evaluation_seconds=sum(r['evaluation_seconds'] for r in rows)))
        summarize(folder)
        del net,ck
        if str(args.device).startswith('cuda'):
            torch.cuda.empty_cache()
