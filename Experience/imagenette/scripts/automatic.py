"""Pixel-first experiment with method-matched latent training time limits.

Rotate pixel methods every evaluation interval; after both reach the frozen
target, train/check AE and rotate latent methods. Exceptions stop visibly.
Latest resumable checkpoints are bounded in number; measurements are append-only.
"""
import argparse
import copy
import fcntl
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision.utils import save_image
from data import ROOT, PROJECT, MANIFEST, Images

sys.path.insert(0, str(PROJECT / "Generate_Model"))
from gm.unet import UNet
from gm.latent import AE
from gm.diffusion import Diffusion
from gm.flow import FlowMatching
from gm.utils import EMA

RUN = ROOT / "artifacts" / "automatic_v1"


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    temp.replace(path)


def save(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def status(stage, **extra):
    record = dict(stage=stage, updated_unix=time.time(), pid=os.getpid(), **extra)
    write_json(RUN / "status.json", record)
    print(json.dumps(record), flush=True)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=False)


@torch.no_grad()
def real_score(clf, args, ae=None):
    correct, total, confidence, mse = 0, 0, [], 0.
    for x, y in DataLoader(Images("validation"), batch_size=args.batch, num_workers=0):
        x, y = x.to(args.device), y.to(args.device)
        if ae is not None:
            recon = ae(x)
            mse += (recon - x).square().flatten(1).mean(1).sum().item()
            x = recon
        probs = clf(x).softmax(1)
        correct += (probs.argmax(1) == y).sum().item()
        total += len(y)
        confidence.extend(probs.max(1).values.cpu().tolist())
    return dict(accuracy=correct / total, n=total, mse=mse / total if ae else None,
                confidence_q05=torch.tensor(confidence).quantile(.05).item())


def preparation(task, args):
    if (RUN / "STOP").exists():
        raise InterruptedError("STOP file requested a pause")
    suffix = "resnet18_scratch" if task == "classifier" else "z4x64_w64"
    recipe = "augmented" if task == "classifier" else "baseline"
    name = f"{task}_256_{suffix}_seed{args.seed}" + ("_augmented" if task == "classifier" else "")
    directory = ROOT / "artifacts" / name
    if not (directory / "done.json").exists():
        status(f"prepare_{task}")
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / "train_preparation.py"),
                        "--task", task, "--device", args.device, "--recipe", recipe,
                        "--seed", str(args.seed), "--epochs", "60" if task == "classifier" else "30",
                        "--batch-size", str(args.batch), "--resume"], check=True)
    return directory / "best.pt"


def latent_cache(ae, args):
    cache_path = RUN / "train_latents.pt"
    if cache_path.exists():
        return load(cache_path)
    status("encode_latent_train")
    started = time.perf_counter()
    zs, ys, count, sums, squares = [], [], 0, 0., 0.
    with torch.no_grad():
        for x, y in DataLoader(Images("train"), batch_size=args.batch, num_workers=0):
            sums += x.double().sum().item()
            squares += x.double().square().sum().item()
            count += x.numel()
            zs.append(ae.encode(x.to(args.device)).cpu())
            ys.append(y)
    z = torch.cat(zs)
    mu = z.mean((0, 2, 3), keepdim=True)
    sd = z.std((0, 2, 3), keepdim=True).clamp_min(1e-6)
    scale = (squares / count - (sums / count)**2)**.5
    result = dict(z=(z - mu) / sd * scale, y=torch.cat(ys), mu=mu, sd=sd,
                  scale=scale, encode_seconds=time.perf_counter()-started)
    save(cache_path, result)
    return result


@torch.no_grad()
def generated_score(net, method, clf, args, n, seed, threshold, ae=None, cache=None):
    g = torch.Generator(device=args.device).manual_seed(seed)
    correct, unknown, total = 0, 0, 0
    per_correct = torch.zeros(10, dtype=torch.long)
    per_total = torch.zeros(10, dtype=torch.long)
    examples = []
    start = time.perf_counter()
    side = getattr(args, "image_size", 256)
    shape = (3, side, side) if ae is None else (4, 64, 64)
    kwargs = dict(sampler="ddpm", eta=1.) if method.NAME == "diffusion" else dict(sampler="euler_sde", churn=.760)
    for offset in range(0, n, args.batch):
        size = min(args.batch, n-offset)
        y = torch.arange(offset, offset+size, device=args.device) % 10
        with torch.autocast("cuda", enabled=False):
            z, _ = method.sample(net, (size, *shape), y=y, steps=args.nfe, w=1., generator=g, **kwargs)
        if ae is not None:
            z = ae.decode(z.float() / cache["scale"] * cache["sd"].to(args.device) + cache["mu"].to(args.device))
        x = z.float().clamp(-1, 1)
        probs = clf(x).softmax(1)
        hit = probs.argmax(1) == y
        correct += int(hit.sum())
        unknown += int((probs.max(1).values < threshold).sum())
        per_total += torch.bincount(y.cpu(), minlength=10)
        per_correct += torch.bincount(y[hit].cpu(), minlength=10)
        total += size
        if offset < 40:
            examples.extend(x[:min(size, 40-offset)].cpu().unbind())
    sync(torch.device(args.device))
    return dict(accuracy=correct/total, unknown=unknown/total, n=total,
                per_class_accuracy=(per_correct/per_total.clamp_min(1)).tolist(),
                evaluation_seconds=time.perf_counter()-start), examples


def train_chunk(kind, space, clf, reference, args, ae=None, cache=None):
    if (RUN / "STOP").exists():
        raise InterruptedError("STOP file requested a pause")
    name = f"{space}_{kind}"
    ckpath = RUN / f"{name}_latest.pt"
    report = RUN / f"{name}.json"
    previous = json.loads(report.read_text()) if report.exists() else {}
    cap = None
    cap_source = None
    if space == "latent":
        exploratory_caps = getattr(args, "exploratory_caps", None)
        if exploratory_caps is not None:
            cap = float(exploratory_caps[kind])
            cap_source = f"paused_pixel_{kind}_elapsed_NOT_time_to_target"
            if cap <= 0:
                raise ValueError("Exploratory cap must be positive")
        else:
            pixel = json.loads((RUN / f"pixel_{kind}.json").read_text())
            if pixel.get("status") != "reached" or pixel["train_seconds"] <= 0:
                raise RuntimeError(f"Latent {kind} requires its own reached Pixel baseline")
            cap = float(pixel["train_seconds"])
            cap_source = f"pixel_{kind}"
    if previous.get("status") in ("reached", "time_limit", "step_limit"):
        return True
    from plateau import diagnose
    diagnose(sys.modules[__name__], name, ckpath, clf, reference, args, ae, cache)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    side, ch = (getattr(args, "image_size", 256), 3) if space == "pixel" else (64, 4)
    net = UNet(in_ch=ch, base=args.base, mult=getattr(args, "mult", (1, 2, 2, 2)), num_res=2,
               attn_res=getattr(args, "attn_res", (16,8)), img_size=side).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.)
    ema = EMA(net, .9999)
    batch_rng = torch.Generator().manual_seed(1000+args.seed)
    step, seconds = 0, 0.
    if ckpath.exists():
        ck = load(ckpath, device)
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        for k in ema.shadow:
            ema.shadow[k].copy_(ck["ema"][k])
        for k in ema.other:
            ema.other[k].copy_(ck["ema"][k])
        step, seconds = ck["step"], ck["train_seconds"]
        batch_rng.set_state(ck["batch_rng"].cpu())
        torch.set_rng_state(ck["cpu_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device)
        del ck
    method = Diffusion(device=device, x0_clip=1. if ae is None else None) if kind == "diffusion" else FlowMatching(device=device, x1_clip=1. if ae is None else None)
    dataset = Images("train", size=side) if cache is None else None

    def checkpoint():
        save(ckpath, dict(model=net.state_dict(), optimizer=optimizer.state_dict(), ema=ema.state_dict(),
                         architecture=dict(base=args.base, mult=list(getattr(args, "mult", (1,2,2,2))),
                                           num_res=2, attn_res=list(getattr(args, "attn_res", (16,8))), img_size=side, in_ch=ch),
                         step=step, train_seconds=seconds, batch_rng=batch_rng.get_state(), cpu_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))

    net.train()
    status(name, status="training", step=step, train_seconds=seconds)
    # Absolute boundaries: e.g. resume 82000 -> 85000, not 87000.
    next_evaluation_step = (step // args.interval + 1) * args.interval
    next_evaluation_step = min(next_evaluation_step, getattr(args, "max_steps", next_evaluation_step))
    for _ in range(next_evaluation_step - step):
        if cap is not None and seconds >= cap:
            break
        sync(device)
        start = time.perf_counter()
        indices = torch.randint(len(dataset) if dataset is not None else len(cache["y"]), (args.batch,), generator=batch_rng)
        if dataset is not None:
            rows = [dataset[int(i)] for i in indices]
            x = torch.stack([r[0] for r in rows]).to(device)
            y = torch.tensor([r[1] for r in rows], device=device)
        else:
            x, y = cache["z"][indices].to(device), cache["y"][indices].to(device)
        for group in optimizer.param_groups:
            group["lr"] = 2e-4 * min(1., (step+1)/1000)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=False):
            loss = method.training_loss(net, x, y, p_uncond=.1)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite {name} loss at {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if not torch.isfinite(norm):
            raise RuntimeError(f"Non-finite {name} gradient at {step}")
        optimizer.step()
        ema.update(net, step)
        step += 1
        sync(device)
        seconds += time.perf_counter()-start
        if step % 100 == 0:
            status(name, status="training", step=step, loss=loss.item(), train_seconds=seconds)
            checkpoint()
        if (RUN / "STOP").exists():
            checkpoint()
            raise InterruptedError("STOP file requested a pause; checkpoints retained")
    checkpoint()  # RNG saved before evaluation, so evaluation never changes training.
    diagnose(sys.modules[__name__], name, ckpath, clf, reference, args, ae, cache)
    ema.copy_to(net)
    net.eval()
    status(name, status="evaluating", step=step, train_seconds=seconds)
    scan, examples = generated_score(net, method, clf, args, args.scan, 70000+step, reference["confidence_q05"], ae, cache)
    confirm = None
    at_cap = cap is not None and seconds >= cap
    if scan["accuracy"] >= reference["target"] or at_cap:
        confirm, examples = generated_score(net, method, clf, args, args.confirm, 900000+step,
                                            reference["confidence_q05"], ae, cache)
    reached = confirm is not None and confirm["accuracy"] >= reference["target"]
    terminal = "reached" if reached else ("time_limit" if at_cap else "not_reached_continuing")
    if not getattr(args, "stop_on_target", True):
        terminal = "step_limit" if step >= args.max_steps else ("target_reached_continuing" if reached else "not_reached_continuing")
    row = dict(status=terminal, step=step,
               cnn_target_reached=reached,
               train_seconds=seconds, target=reference["target"], scan=scan, confirm=confirm,
               cap_seconds=cap, cap_source=cap_source,
               cap_overshoot_seconds=max(0., seconds-cap) if cap is not None else 0.,
               nfe=args.nfe, params=sum(p.numel() for p in net.parameters()), timestamp=time.time())
    with (RUN / f"{name}.jsonl").open("a") as handle:
        handle.write(json.dumps(row)+"\n")
    write_json(report, row)
    save_image(examples, RUN / f"{name}_latest.png", nrow=10, normalize=True, value_range=(-1, 1))
    status(name, **row)
    del net, optimizer, ema
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return terminal in ("reached", "time_limit", "step_limit")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--interval", type=int, default=5000)
    p.add_argument("--scan", type=int, default=1000)
    p.add_argument("--confirm", type=int, default=10000)
    p.add_argument("--nfe", type=int, default=100)
    args = p.parse_args()
    if min(args.batch, args.interval, args.scan, args.confirm, args.nfe) < 1 or args.scan % 10 or args.confirm % 10:
        p.error("Positive parameters and class-balanced evaluation counts required")
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "pipeline.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            if (RUN / "STOP").exists():
                raise InterruptedError("Remove STOP explicitly to resume")
            torch.set_num_threads(4)
            config = dict(vars(args), manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                          time_cap="latent: same-method pixel time-to-target; pixel: until target", precision="float32", stage_order=["classifier", "pixel", "ae_reconstruction", "latent"],
                          target="0.95 * frozen validation accuracy", test_accessed=False,
                          timing="training data loading and updates; evaluation/storage/preparation separate")
            cfgpath = RUN / "config.json"
            if cfgpath.exists() and json.loads(cfgpath.read_text()) != config:
                raise RuntimeError("Frozen pipeline configuration differs")
            write_json(cfgpath, config)
            clfpath = preparation("classifier", args)
            clf = resnet18(weights=None, num_classes=10).to(args.device).eval()
            clf.load_state_dict(load(clfpath)["model"])
            refpath = RUN / "reference.json"
            if refpath.exists():
                reference = json.loads(refpath.read_text())
            else:
                reference = real_score(clf, args)
                reference.update(target=.95*reference["accuracy"], split="validation", classifier=str(clfpath))
                write_json(refpath, reference)
            for space in ("pixel", "latent"):
                ae, cache = None, None
                if space == "latent":
                    aepath = preparation("ae", args)
                    ae = AE(3, 4, 64, width=64, img=256, kl=True).to(args.device).eval()
                    ae.load_state_dict(load(aepath)["model"])
                    for param in ae.parameters():
                        param.requires_grad_(False)
                    recon = real_score(clf, args, ae)
                    recon.update(target=reference["target"], below_target=recon["accuracy"] < reference["target"],
                                 note="diagnostic only, not a hard ceiling and does not stop generation training")
                    write_json(RUN / "reconstruction.json", recon)
                    cache = latent_cache(ae, args)
                while True:
                    reached = [train_chunk(kind, space, clf, reference, args, ae, cache) for kind in ("flow", "diffusion")]
                    if all(reached):
                        break
            status("completed", note="Pixel baselines reached; latent runs reached or exhausted their own method's pixel training time. See individual reports.")
        except InterruptedError as exc:
            status("paused", reason=str(exc))
        except Exception as exc:
            status("error", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
