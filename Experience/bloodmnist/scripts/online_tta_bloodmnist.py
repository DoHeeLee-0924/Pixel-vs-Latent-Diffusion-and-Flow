#!/usr/bin/env python3
"""BloodMNIST time-to-target experiment under the project's fixed online protocol.

Pixel Flow and Pixel Diffusion first run independently until the first measured
crossing of 95% of the real-image raw argmax CNN accuracy.  This is the same
primary criterion used by the MNIST, FashionMNIST, and CIFAR experiments.
After both pixel runs reach the target, their slower training time becomes the
AE-latent time cap.  The confidence-gated strict accuracy and unknown rate are
recorded as secondary recognisability diagnostics, never as the stop rule.
Every row records training wall time only: AE fitting, evaluation, and storage
are measured separately and excluded from the time-to-target value.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from generation_adapter import CLASS_NAMES, ROOT, register
from generation_evaluator import UNKNOWN_THRESHOLD, load_classifier, real_test_score, score_generated


PROJECT = ROOT.parents[1]
GM_ROOT = PROJECT / "Generate_Model"
RESULTS = ROOT / "results" / "time_to_target"
ARTIFACTS = ROOT / "artifacts"
CHECKPOINTS = ARTIFACTS / "checkpoints"
FIGURES = ROOT / "figures" / "time_to_target"
DATASET = "bloodmnist"


def synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_name(arguments: argparse.Namespace) -> str:
    if arguments.space == "pixel":
        return f"{DATASET}_{arguments.method}_pixel_seed{arguments.seed}"
    # Multiple AE shapes are experiments with different representation
    # capacity.  Including the full shape avoids silently overwriting a
    # completed latent result (the earlier 4×8 run is intentionally retained).
    kl = "kl" if arguments.kl > 0 else ""
    return f"{DATASET}_{arguments.method}_latent{arguments.z_ch}x{arguments.z_hw}{kl}_seed{arguments.seed}"


def pixel_done_path(method: str, seed: int) -> Path:
    return RESULTS / f"{DATASET}_{method}_pixel_seed{seed}.done.json"


def time_cap(arguments: argparse.Namespace, raw_target: float) -> tuple[float, str]:
    if arguments.space == "pixel":
        return arguments.pixel_cap_hours * 3600, "pixel_operational_guard"
    reached = []
    for method in ("diffusion", "flow"):
        # Use the first measured raw crossing, not the terminal status.  This
        # also permits a transparent re-analysis of the earlier strict-gated
        # BloodMNIST CSVs without treating their later terminal time as a raw
        # time-to-target measurement.
        path = RESULTS / f"{DATASET}_{method}_pixel_seed{arguments.seed}.csv"
        if not path.exists():
            raise RuntimeError(f"Latent run requires a completed Pixel {method} CSV: {path}")
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        crossing = next((row for row in rows
                         if float(row["raw_argmax_accuracy"]) >= raw_target), None)
        if crossing is None:
            raise RuntimeError(
                f"Latent cap cannot be defined: Pixel {method} has no measured raw crossing of {raw_target:.4%}.")
        reached.append(float(crossing["train_seconds"]))
    return max(reached), "max_pixel_raw_target_time"


def write_grid(images: torch.Tensor, labels: torch.Tensor, path: Path) -> None:
    """Save eight rows (one class each), eight samples per row, at native 28×28."""
    from PIL import Image, ImageDraw
    from generation_adapter import crop_native

    path.parent.mkdir(parents=True, exist_ok=True)
    native = crop_native(images).numpy()
    tile, pad, label_width = 28, 2, 130
    canvas = Image.new("RGB", (label_width + 8 * (tile + pad) + pad, 8 * (tile + pad) + pad), "white")
    draw = ImageDraw.Draw(canvas)
    for class_id, class_name in enumerate(CLASS_NAMES):
        picked = torch.where(labels == class_id)[0][:8].tolist()
        draw.text((4, pad + class_id * (tile + pad) + 8), class_name, fill="black")
        for column, index in enumerate(picked):
            image = Image.fromarray(native[index].transpose(1, 2, 0))
            x = label_width + pad + column * (tile + pad)
            y = pad + class_id * (tile + pad)
            canvas.paste(image, (x, y))
    canvas.save(path)


def atomic_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def make_components(arguments: argparse.Namespace, device: torch.device):
    """Build using the shared engine after registering only this process's adapter."""
    sys.path.insert(0, str(GM_ROOT))
    register()
    from gm import data as D
    from gm import latent as L
    from gm.backbone import build_net
    from gm.diffusion import Diffusion
    from gm.flow import FlowMatching
    from gm.utils import cuda_setup, set_seed

    if device.type == "cuda":
        cuda_setup()
    set_seed(arguments.seed)
    # All cached AE files belong to this Experience rather than Generate_Model.
    L.HERE = str(ARTIFACTS)
    if arguments.space == "pixel":
        space = L.make_space(DATASET, "pixel", device=device)
        batches = D.Batches(DATASET, arguments.batch, device, seed=1000 + arguments.seed)
    else:
        space = L.make_space(DATASET, "latent", z_ch=arguments.z_ch, z_hw=arguments.z_hw,
                             width=arguments.ae_width, ae_epochs=arguments.ae_epochs,
                             kl_weight=arguments.kl, latent_scale=arguments.latent_scale,
                             device=device, force=arguments.force_ae)
        batches = L.LatentBatches(DATASET, arguments.batch, device, space, seed=1000 + arguments.seed)
    net, backbone = build_net(space.shape[0], space.shape[1], base=arguments.base,
                              num_res=arguments.num_res, dropout=arguments.dropout,
                              num_classes=len(CLASS_NAMES), mlp_width=arguments.mlp_width,
                              mlp_depth=arguments.mlp_depth)
    net = net.to(device)
    if arguments.method == "diffusion":
        method = Diffusion(T=1000, schedule="cosine", pred="v", zero_snr=True,
                           x0_clip=space.x_clip, device=device)
    else:
        method = FlowMatching(sigma_min=0.0, ot=False, t_dist="uniform",
                              x1_clip=space.x_clip, device=device)
    return D, L, net, method, space, batches, backbone


def main(arguments: argparse.Namespace) -> None:
    if arguments.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the PyTorch CUDA 12.8 environment or pass --device cpu for a dry run.")
    if arguments.eval_every <= 0 or arguments.n_eval <= 0 or arguments.nfe <= 0:
        raise ValueError("--eval-every, --n-eval, and --nfe must be positive")
    device = torch.device(arguments.device)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    name = run_name(arguments)
    D, _L, net, method, space, batches, backbone = make_components(arguments, device)
    classifier = load_classifier(device)
    real = real_test_score(classifier, device)
    raw_target = float(real["raw_argmax_accuracy"]) * .95
    strict_target = float(real["strict_accuracy"]) * .95
    expected_raw = .930005806684494
    if abs(raw_target - expected_raw) > 1e-7:
        raise RuntimeError(f"Frozen CNN raw target changed unexpectedly: {raw_target:.10f} vs expected {expected_raw:.10f}")
    cap_seconds, cap_kind = time_cap(arguments, raw_target)
    configuration = {
        "run": name, "dataset": "official BloodMNIST 28x28 RGB", "method": arguments.method,
        "space": arguments.space, "seed": arguments.seed, "backbone": backbone,
        "batch": arguments.batch, "max_steps": arguments.steps, "learning_rate": arguments.lr,
        "p_uncond": arguments.p_uncond, "ema_decay": arguments.ema,
        "space_config": space.config(), "prep_seconds": round(space.prep_seconds + getattr(batches, "encode_seconds", 0.0), 3),
        "real_test_raw_argmax_accuracy": real["raw_argmax_accuracy"], "target_raw_argmax_accuracy": raw_target,
        "real_test_strict_accuracy": real["strict_accuracy"], "target_strict_accuracy": strict_target,
        "unknown_rule": f"maximum softmax confidence < {UNKNOWN_THRESHOLD:.2f} is unknown; strict accuracy is diagnostic only",
        "protocol": {
            "primary_target": "raw_argmax_accuracy", "target_fraction_of_real_raw_argmax_accuracy": .95,
            "secondary_diagnostics": ["strict_accuracy", "unknown_rate", "known_only_accuracy"],
            "evaluation_every_steps": arguments.eval_every,
            "generated_images_per_evaluation": arguments.n_eval, "classes": len(CLASS_NAMES),
            "sampling_nfe": arguments.nfe, "diffusion_sampler": "ddpm",
            "flow_sampler": "euler_sde", "flow_churn": .760,
            "cap_seconds": cap_seconds, "cap_kind": cap_kind,
            "timing": "training updates only; evaluation, AE preparation, and checkpoint storage excluded",
            "representation": "28x28 RGB reflect-padded to 32x32 for generation; central 28x28 cropped for frozen CNN",
        },
    }
    print(json.dumps(configuration, ensure_ascii=False, indent=2), flush=True)
    if arguments.dry_run:
        print("dry run complete: data adapter, frozen-CNN target, model, and timing protocol are ready.", flush=True)
        return

    from gm import sampling as S
    from gm.train import lr_at
    from gm.unet import n_params
    from gm.utils import EMA, save_ckpt

    print(f"[{name}] {backbone.upper()} {n_params(net) / 1e6:.2f}M params | raw target={raw_target:.4%} | cap={cap_seconds / 60:.2f} min", flush=True)
    evaluation_net = copy.deepcopy(net).eval()
    optimizer = torch.optim.AdamW(net.parameters(), lr=arguments.lr, betas=(.9, .999), weight_decay=0.0)
    ema = EMA(net, arguments.ema)
    elapsed, evaluation_seconds, storage_seconds = 0.0, 0.0, 0.0
    rows: list[dict] = []
    output_csv = RESULTS / f"{name}.csv"
    checkpoint = CHECKPOINTS / f"{name}_latest.pt"
    net.train()
    for step in range(1, arguments.steps + 1):
        synchronise(device)
        started = time.perf_counter()
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1, arguments.lr, arguments.warmup)
        data, labels = batches()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and not arguments.no_amp):
            loss = method.training_loss(net, data, labels, p_uncond=arguments.p_uncond, step=step - 1, max_steps=arguments.steps)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        ema.update(net, step - 1)
        synchronise(device)
        elapsed += time.perf_counter() - started
        due = step % arguments.eval_every == 0 or elapsed >= cap_seconds
        if not due:
            continue

        # Sampling/evaluation must not alter the next training batch, timestep,
        # noise, network state, or optimizer state.
        cpu_rng, gpu_rng = torch.get_rng_state(), (torch.cuda.get_rng_state_all() if device.type == "cuda" else None)
        numpy_rng, python_rng = np.random.get_state(), random.getstate()
        evaluation_started = time.perf_counter()
        try:
            evaluation_net.load_state_dict(ema.state_dict())
            evaluation_net.eval()
            sampler = "ddpm" if arguments.method == "diffusion" else "euler_sde"
            extra = {} if arguments.method == "diffusion" else {"churn": .760}
            images, generated_labels, generation = S.generate(
                evaluation_net, method, arguments.n_eval, DATASET, w=1.0, steps=arguments.nfe,
                sampler=sampler, seed=0, batch=arguments.sample_batch, device=device, space=space, **extra)
            scored = score_generated(classifier, images, generated_labels, device)
            synchronise(device)
        finally:
            torch.set_rng_state(cpu_rng)
            if gpu_rng is not None:
                torch.cuda.set_rng_state_all(gpu_rng)
            np.random.set_state(numpy_rng)
            random.setstate(python_rng)
        evaluation_seconds += time.perf_counter() - evaluation_started
        if scored["raw_argmax_accuracy"] >= raw_target:
            status = "reached"
        elif elapsed >= cap_seconds:
            status = "time_limit"
        else:
            status = "running"
        row = {
            "run": name, "dataset": DATASET, "method": arguments.method, "space": arguments.space,
            "seed": arguments.seed, "step": step, "train_seconds": elapsed,
            "evaluation_seconds_cumulative": evaluation_seconds, "storage_seconds_cumulative": storage_seconds,
            "prep_seconds": configuration["prep_seconds"],
            "target_raw_argmax_accuracy": raw_target, "target_strict_accuracy": strict_target,
            "strict_accuracy": scored["strict_accuracy"], "raw_argmax_accuracy": scored["raw_argmax_accuracy"],
            "unknown_rate": scored["unknown_rate"], "known_only_accuracy": scored["known_only_accuracy"],
            "classified_images": scored["classified_images"], "unknown_images": scored["unknown_images"],
            "generation_seconds": generation["seconds"], "generation_seconds_per_1000": generation["sec_per_1000"],
            "sampler": sampler, "nfe": generation["nfe"], "cap_seconds": cap_seconds,
            "eval_every_steps": arguments.eval_every, "n_generated": arguments.n_eval,
            "status": status, "loss": float(loss.detach()),
        }
        rows.append(row)
        storage_started = time.perf_counter()
        with output_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        temporary = checkpoint.with_suffix(".tmp")
        save_ckpt(str(temporary), net, ema, configuration, step, elapsed, extra={"last_evaluation": row})
        temporary.replace(checkpoint)
        storage_seconds += time.perf_counter() - storage_started
        row["storage_seconds_cumulative"] = storage_seconds
        print(f"[{name}] step={step} train={elapsed / 60:.2f}m raw={scored['raw_argmax_accuracy']:.3%} "
              f"raw_target={raw_target:.3%} strict={scored['strict_accuracy']:.3%} "
              f"unknown={scored['unknown_rate']:.3%} {status}", flush=True)
        if status != "running":
            final = {**configuration, **row}
            atomic_json(RESULTS / f"{name}.done.json", final)
            write_grid(images, generated_labels, FIGURES / f"{name}_{status}.png")
            return
    # A step guard is not a time-to-target result.  This file intentionally
    # remains distinguishable from 'reached' and cannot define a latent cap.
    final = {**configuration, "status": "step_guard", "step": arguments.steps, "train_seconds": elapsed}
    atomic_json(RESULTS / f"{name}.done.json", final)
    raise RuntimeError("Step guard exhausted before target or time cap.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["diffusion", "flow"])
    parser.add_argument("--space", required=True, choices=["pixel", "latent"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=500_000, help="Safety guard; time cap normally ends the run first.")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=5_000)
    parser.add_argument("--p-uncond", type=float, default=.1)
    parser.add_argument("--ema", type=float, default=.9999)
    parser.add_argument("--base", type=int, default=128)
    parser.add_argument("--num-res", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--mlp-width", type=int, default=1152)
    parser.add_argument("--mlp-depth", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=5_000, help="RGB 32x32/CIFAR-aligned update interval.")
    parser.add_argument("--n-eval", type=int, default=10_000)
    parser.add_argument("--nfe", type=int, default=100)
    parser.add_argument("--sample-batch", type=int, default=500)
    parser.add_argument("--pixel-cap-hours", type=float, default=6.0)
    parser.add_argument("--z-ch", type=int, default=4)
    parser.add_argument("--z-hw", type=int, default=8)
    parser.add_argument("--ae-width", type=int, default=128)
    parser.add_argument("--ae-epochs", type=int, default=30)
    parser.add_argument("--kl", type=float, default=1e-6)
    parser.add_argument("--latent-scale", default=1.0)
    parser.add_argument("--force-ae", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    main(parser.parse_args())
