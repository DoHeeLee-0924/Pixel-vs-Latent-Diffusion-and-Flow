"""Train classifier or AE on train, select on validation, never access test.

These are new high-resolution preparation models, not interchangeable with the
old CIFAR ResNet9/AE checkpoints. GPU is required unless CPU is explicit.
"""
import argparse
import hashlib
import json
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision import transforms
from torchvision.utils import save_image

from data import ROOT, PROJECT, MANIFEST, Images

sys.path.insert(0, str(PROJECT / "Generate_Model"))
from gm.latent import AE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["classifier", "ae"], required=True)
    p.add_argument("--size", type=int, choices=[32, 256], default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ae-width", type=int, default=64)
    p.add_argument("--downsample", type=int, choices=[2, 4, 8], default=4)
    p.add_argument("--z-ch", type=int, default=4)
    p.add_argument("--kl", type=float, default=1e-6)
    p.add_argument("--recipe", choices=["baseline", "augmented"], default="baseline")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no training started. Use a GPU environment.")
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    suffix = "resnet18_scratch" if args.task == "classifier" else f"z{args.z_ch}x{args.size//args.downsample}_w{args.ae_width}"
    run = f"{args.task}_{args.size}_{suffix}_seed{args.seed}"
    if args.recipe != "baseline":
        run += "_" + args.recipe
    out = ROOT / "artifacts" / run
    out.mkdir(parents=True, exist_ok=args.resume)
    config = dict(vars(args), manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                  torch_version=torch.__version__, selection_split="validation", test_accessed=False)
    if (out / "config.json").exists():
        old = json.loads((out / "config.json").read_text())
        if {k:v for k,v in old.items() if k != "resume"} != {k:v for k,v in config.items() if k != "resume"}:
            raise RuntimeError("Resume configuration changed")
    else:
        (out / "config.json").write_text(json.dumps(config, indent=2))
    if (out / "done.json").exists():
        print(f"Already completed: {out}", flush=True)
        return
    loaders = {s: DataLoader(Images(s, args.size), batch_size=args.batch_size,
                            shuffle=s == "train", num_workers=args.workers,
                            pin_memory=device.type == "cuda") for s in ("train", "validation")}
    net = (resnet18(weights=None, num_classes=10) if args.task == "classifier" else
           AE(3, args.z_ch, args.size // args.downsample, width=args.ae_width,
              img=args.size, kl=args.kl > 0)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    augment = transforms.Compose([transforms.RandomCrop(args.size, padding=args.size // 8, padding_mode="reflect"),
                                  transforms.RandomHorizontalFlip()])
    history, best = [], float("inf")
    first_epoch, elapsed_before = 0, 0.
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        history, best, first_epoch = ck["history"], ck["best"], ck["epoch"]
        elapsed_before = history[-1]["elapsed_seconds"]
        torch.set_rng_state(ck["cpu_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device)
    started = time.perf_counter()
    for epoch in range(first_epoch, args.epochs):
        row = {"epoch": epoch + 1}
        for split, loader in loaders.items():
            training = split == "train"
            net.train(training)
            total, correct, count = 0., 0, 0
            for x, y in loader:
                if training and args.task == "classifier" and args.recipe == "augmented":
                    x = torch.stack([augment(im) for im in x])
                x, y = x.to(device), y.to(device)
                with torch.set_grad_enabled(training):
                    if args.task == "classifier":
                        pred = net(x)
                        loss = torch.nn.functional.cross_entropy(pred, y)
                        correct += int((pred.argmax(1) == y).sum())
                    else:
                        mu, lv = net.encode_dist(x)
                        z = mu if not training or lv is None else mu + (lv * .5).exp() * torch.randn_like(mu)
                        recon = net.decode(z)
                        loss = (recon - x).square().mean()
                        # Select by deterministic reconstruction MSE on validation.
                        if training and lv is not None:
                            loss = loss + args.kl * .5 * (mu.square() + lv.exp() - 1 - lv).mean()
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                        optimizer.step()
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")
                total += loss.item() * len(y)
                count += len(y)
            row[f"{split}_loss"] = total / count
            if args.task == "classifier":
                row[f"{split}_accuracy"] = correct / count
        criterion = -row["validation_accuracy"] if args.task == "classifier" else row["validation_loss"]
        if criterion < best:
            best = criterion
            torch.save(dict(model=net.state_dict(), config=config, epoch=epoch + 1,
                            validation=row, optimizer=optimizer.state_dict()), out / "best.tmp")
            (out / "best.tmp").replace(out / "best.pt")
            if args.task == "ae":
                save_image(torch.cat([x[:8], recon[:8]]).detach().cpu(), out / "validation_reconstruction.png",
                           nrow=8, normalize=True, value_range=(-1, 1))
        if args.recipe == "augmented":
            scheduler.step()
        row["elapsed_seconds"] = elapsed_before + time.perf_counter() - started
        history.append(row)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        history=history, best=best, epoch=epoch + 1, cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None), out / "last.tmp")
        (out / "last.tmp").replace(out / "last.pt")
        print(json.dumps(row), flush=True)
    (out / "done.json").write_text(json.dumps(dict(status="completed", seconds=elapsed_before+time.perf_counter()-started,
                                                  test_accessed=False, best_validation_objective=best), indent=2))


if __name__ == "__main__":
    main()
