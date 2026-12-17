"""Pinned OpenAI ADM core, adapted to the existing Imagenette-64 diagnostic.

This is a recipe comparison, not a reproduction of ImageNet-scale ADM results.
No pretrained generation weights or classifier guidance are used.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision.utils import save_image
import automatic as a

BASE = Path('/data/ldh3122/imagenette_official_adm64_v1')
RUN = BASE / 'run'
UPSTREAM = BASE / 'upstream'
COMMIT = '22e0df8183507e13a7813f8d38d51b072ca1e67c'
DATA = Path('/data/ldh3122/imagenette_object_focus_v1/dataset/views64.pt')
SEEDS = [31001, 31002, 31003]
sys.path.insert(0, str(UPSTREAM))
from guided_diffusion import script_util as official


def configuration():
    cfg = official.model_and_diffusion_defaults()
    cfg.update(image_size=64, class_cond=True, learn_sigma=True,
               num_channels=192, num_res_blocks=3, attention_resolutions='32,16,8',
               num_head_channels=64, dropout=.1, noise_schedule='cosine',
               diffusion_steps=1000, resblock_updown=True,
               use_new_attention_order=True, use_scale_shift_norm=True,
               use_fp16=False, use_checkpoint=False)
    return dict(upstream_commit=COMMIT, model_diffusion=cfg, classes=10,
                dataset=str(DATA), dataset_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                batch=16, microbatch=2, steps=20000, evaluation_interval=5000,
                lr=2e-4, warmup=1000, weight_decay=0., grad_clip=1.,
                ema='existing diagnostic: min(0.9999, (1+step)/(10+step))',
                init_seed=42, batch_seed=1042, eval_seeds=SEEDS,
                sample_steps=100, eval_images_per_seed=100, weights=['raw', 'ema'],
                baseline='/data/ldh3122/imagenette_fourier_v1/pixel_runs/original/diffusion',
                adaptations=['10 classes instead of 1000; scratch training',
                             'FP32 instead of official FP16 sample flag',
                             'existing diagnostic optimizer, warmup, clip and EMA retained',
                             'batch16 accumulated as 8 microbatches of 2',
                             '1000 training images, 20000 updates, not full ImageNet training',
                             'official conditional model: no class dropout or classifier guidance',
                             'official respaced DDPM 100 steps for comparison'],
                interpretation='Model capacity, diffusion target, variance and conditioning differ together; not a single-factor ablation. CNN accuracy does not establish visual quality or generalization.')


@torch.no_grad()
def accuracy(clf, images, labels):
    scores = []
    for i in range(0, len(images), 20):
        x = F.interpolate(images[i:i+20], (256, 256), mode='bicubic', align_corners=False).clamp(-1, 1)
        scores.append(clf(x).argmax(1).eq(labels[i:i+20]))
    return torch.cat(scores).float().mean().item()


@torch.no_grad()
def evaluate(net, ema, truth, clf, step, seconds):
    folder = RUN / f'step_{step:09d}'
    folder.mkdir(exist_ok=True)
    raw = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    a.save(folder / 'weights.pt', dict(model=raw, ema={k: v.cpu() for k, v in ema.state_dict().items()}, step=step, train_seconds=seconds))
    sampler = official.create_gaussian_diffusion(steps=1000, learn_sigma=True,
        noise_schedule='cosine', timestep_respacing='100')
    started = time.perf_counter()
    rows = []
    try:
        with torch.random.fork_rng(devices=[0]):
            net.eval()
            for weights in ['raw', 'ema']:
                if weights == 'ema':
                    ema.copy_to(net)
                for seed in SEEDS:
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    # A dedicated generator fixes initial noise; internal DDPM noise
                    # uses the separately seeded global stream. Algorithms differ.
                    gen = torch.Generator(device='cuda').manual_seed(seed)
                    labels = torch.arange(10, device='cuda').repeat(10)
                    images = []
                    for i in range(0, 100, 2):
                        noise = torch.randn(2, 3, 64, 64, device='cuda', generator=gen)
                        x = sampler.p_sample_loop(net, noise.shape, noise=noise,
                            model_kwargs={'y': labels[i:i+2]}, device='cuda', clip_denoised=True)
                        if not torch.isfinite(x).all():
                            raise RuntimeError('Nonfinite samples')
                        images.append(x.clamp(-1, 1))
                    x = torch.cat(images)
                    nearest = torch.empty(100, dtype=torch.long, device='cuda')
                    mse = torch.empty(100, device='cuda')
                    for c in range(10):
                        sel = labels == c
                        distances = (x[sel, None] - truth[None, c*100:(c+1)*100]).square().flatten(2).mean(2)
                        mse[sel], ids = distances.min(1)
                        nearest[sel] = ids + c*100
                    score = accuracy(clf, x, labels)
                    save_image(x, folder / f'{weights}_seed{seed}_all100.png', nrow=10, normalize=True, value_range=(-1, 1))
                    save_image(torch.cat([truth[nearest[:10]], x[:10]]), folder / f'{weights}_seed{seed}.png', nrow=10, normalize=True, value_range=(-1, 1))
                    a.save(folder / f'{weights}_seed{seed}_samples.pt', dict(images=x.half().cpu(), labels=labels.cpu(), nearest_indices=nearest.cpu()))
                    rows.append(dict(weights=weights, seed=seed, n=100, cnn_accuracy=score,
                        nearest_psnr=(10*torch.log10(4/mse.clamp_min(1e-12))).mean().item(),
                        nearest_unique=len(nearest.unique())))
                    a.status('evaluating', step=step, weights=weights, seed=seed, cnn_accuracy=score, train_seconds=seconds)
        result = dict(step=step, train_seconds=seconds, evaluation_seconds=time.perf_counter()-started,
                      results=rows, warning='Nearest PSNR is resemblance to training images, not generalization.')
        a.write_json(folder / 'summary.json', result)
        with (RUN / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(result) + '\n')
    finally:
        net.load_state_dict(raw)
        net.train()


def run(smoke=False, max_steps=20000):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.preferred_blas_library('cublaslt')
    actual = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != COMMIT or subprocess.check_output(['git', '-C', str(UPSTREAM), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('Upstream must be the pinned, unmodified commit')
    config = configuration()
    if config['dataset_sha256'] != '8e941c0a3f349afbac503758db1397373193a6431ced28aded7c20bbecbcd226':
        raise RuntimeError('Training dataset changed')
    cp = RUN / 'config.json'
    if cp.exists() and json.loads(cp.read_text()) != config:
        raise RuntimeError('Frozen configuration differs')
    a.write_json(cp, config)
    data = a.load(DATA)
    assert data['labels'].tolist() == [c for c in range(10) for _ in range(100)]
    truth = data['original'].cuda()
    del data
    assert truth.shape == (1000, 3, 64, 64) and torch.isfinite(truth).all()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    official.NUM_CLASSES = 10
    net, diffusion = official.create_model_and_diffusion(**config['model_diffusion'])
    net = net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.)
    ema = a.EMA(net, .9999)
    g = torch.Generator().manual_seed(1042)
    step, seconds = 0, 0.
    latest = RUN / 'latest.pt'
    if max_steps > 20000 and not latest.exists():
        raise RuntimeError('Extension requires the existing training checkpoint')
    if latest.exists() and not smoke:
        c = a.load(latest, 'cpu')
        if c['config'] != config:
            raise RuntimeError('Checkpoint configuration differs')
        net.load_state_dict(c['model'])
        opt.load_state_dict(c['optimizer'])
        for k in ema.shadow:
            ema.shadow[k].copy_(c['ema'][k])
        for k in ema.other:
            ema.other[k].copy_(c['ema'][k])
        step, seconds = c['step'], c['train_seconds']
        g.set_state(c['batch_rng'])
        torch.set_rng_state(c['cpu_rng'])
        torch.cuda.set_rng_state(c['cuda_rng'])
        del c
    if not smoke and max_steps > 20000:
        # Atomic checkpoint replacement makes this hard link an immutable
        # archive of the complete original optimizer/RNG state without a copy.
        archive = RUN / 'resume_step_000020000.pt'
        if not archive.exists():
            if step != 20000:
                raise RuntimeError('Initial extension must start at step 20000')
            os.link(latest, archive)
        extension = RUN / f'extension_{max_steps}.json'
        if not extension.exists():
            a.write_json(extension, dict(from_step=step, target_step=max_steps,
                prior_train_seconds=seconds, created_unix=time.time(),
                note='Only training budget extended; original config and all evaluation conditions retained.'))
        a.status('resumed', step=step, target_step=max_steps, train_seconds=seconds)

    def checkpoint():
        a.save(latest, dict(model=net.state_dict(), optimizer=opt.state_dict(), ema=ema.state_dict(),
            step=step, train_seconds=seconds, batch_rng=g.get_state(), cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(), config=config))

    clf = None
    if not smoke:
        # Classifier initialization must not advance the training RNG on resume.
        with torch.random.fork_rng(devices=[0]):
            clf = resnet18(weights=None, num_classes=10).cuda().eval()
            clf.load_state_dict(a.load(a.ROOT / 'artifacts/classifier_256_resnet18_scratch_seed42/best.pt')['model'])
            a.write_json(RUN / 'input_reference.json', dict(n=1000, cnn_accuracy=accuracy(clf, truth, torch.arange(10, device='cuda').repeat_interleave(100)), split='training subset'))
        save_image(truth[::10], RUN / 'training_targets.png', nrow=10, normalize=True, value_range=(-1, 1))
        if step and step % 5000 == 0 and not (RUN / f'step_{step:09d}/summary.json').exists():
            evaluate(net, ema, truth, clf, step, seconds)
    end = 2 if smoke else max_steps
    while step < end:
        if (BASE / 'STOP').exists():
            if not smoke:
                checkpoint()
            raise InterruptedError('STOP requested')
        torch.cuda.synchronize()
        start = time.perf_counter()
        ids = torch.randint(1000, (16,), generator=g).cuda()
        x, labels = truth[ids], ids // 100
        t = torch.randint(1000, (16,), device='cuda')
        noise = torch.randn_like(x)
        for group in opt.param_groups:
            group['lr'] = 2e-4 * min(1., (step+1)/1000)
        opt.zero_grad(set_to_none=True)
        total = 0.
        for i in range(0, 16, 2):
            losses = diffusion.training_losses(net, x[i:i+2], t[i:i+2], model_kwargs={'y': labels[i:i+2]}, noise=noise[i:i+2])
            loss = losses['loss'].sum() / 16
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if not torch.isfinite(norm):
            raise RuntimeError('Nonfinite gradients')
        opt.step()
        ema.update(net, step)
        step += 1
        torch.cuda.synchronize()
        seconds += time.perf_counter()-start
        if smoke or step == 1 or step % 10 == 0:
            status = dict(step=step, loss=total, train_seconds=seconds, seconds_per_step=seconds/step,
                          parameters=sum(p.numel() for p in net.parameters()), gpu_peak_gb=torch.cuda.max_memory_allocated()/2**30)
            print(json.dumps(status), flush=True)
            if not smoke:
                a.status('training', **status)
                with (RUN / 'training.jsonl').open('a') as f:
                    f.write(json.dumps(status)+'\n')
        if not smoke and step % 100 == 0:
            checkpoint()
        if not smoke and step % 5000 == 0:
            a.status('evaluating', step=step, train_seconds=seconds)
            evaluate(net, ema, truth, clf, step, seconds)
    if smoke:
        net.eval()
        with torch.no_grad():
            sampler = official.create_gaussian_diffusion(steps=1000, learn_sigma=True, noise_schedule='cosine', timestep_respacing='100')
            samples = sampler.p_sample_loop(net, (2, 3, 64, 64), model_kwargs={'y': torch.tensor([0, 1], device='cuda')}, device='cuda')
            assert torch.isfinite(samples).all()
        a.write_json(RUN / 'smoke.json', dict(status='passed', training_steps=step, sample_steps=100, **{k: v for k, v in status.items() if k != 'step'}))
        print('SMOKE PASSED: full effective batch backward, optimizer, EMA and 100-step generation', flush=True)
    else:
        a.status('completed', step=step, train_seconds=seconds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--max-steps', type=int, default=20000)
    args = parser.parse_args()
    if args.max_steps < 20000 or args.max_steps % 5000:
        parser.error('--max-steps must be at least 20000 and a multiple of 5000')
    RUN.mkdir(parents=True, exist_ok=True)
    a.RUN = RUN
    if args.launch:
        with (RUN / 'launch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with (RUN / 'pipeline.lock').open('a') as active:
                fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with (RUN / 'pipeline.log').open('a') as log:
                    proc = subprocess.Popen([sys.executable, '-u', __file__, '--max-steps', str(args.max_steps)], cwd=a.PROJECT,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES='1'), start_new_session=True)
                (RUN / 'pid').write_text(str(proc.pid))
            print(json.dumps(dict(pid=proc.pid, run=str(RUN))))
        return
    with (RUN / 'pipeline.lock').open('a') as lock:
        # A concurrently invoked driver must exit, not queue another run.
        # The launcher briefly holds this lock until its child PID is saved.
        for attempt in range(20):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if attempt == 19:
                    raise RuntimeError('Another ADM experiment is already active')
                time.sleep(.1)
        try:
            run(args.smoke, args.max_steps)
        except InterruptedError as exc:
            a.status('paused', reason=str(exc))
        except Exception as exc:
            a.status('failed', error=repr(exc))
            raise


if __name__ == '__main__':
    main()
