"""Train conditional Flow Matching or Diffusion on clone-linked LARRY transitions.

The model generates a day-6 expression profile from a day-2
Undifferentiated profile, a requested mature-cell type, and Gaussian noise.
It is a virtual expression-state generator: the source and target are
clonal relatives, not repeat measurements of one physical cell.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wasserstein_distance
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "prepared" / "prepared_larry.npz"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sinusoidal_time(t: torch.Tensor, dimension: int = 32) -> torch.Tensor:
    half = dimension // 2
    frequency = torch.exp(torch.linspace(0, np.log(10_000), half, device=t.device))
    angle = t[:, None] * frequency[None, :]
    return torch.cat((angle.sin(), angle.cos()), dim=1)


class ConditionalVectorField(nn.Module):
    def __init__(self, dimension: int, labels: int, hidden: int = 512) -> None:
        super().__init__()
        self.label_embedding = nn.Embedding(labels, 64)
        self.time_embedding = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.input = nn.Linear(2 * dimension + 128, hidden)
        self.block1 = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.block2 = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(hidden, dimension))

    def forward(self, noisy: torch.Tensor, source: torch.Tensor, label: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        condition = torch.cat((source, self.label_embedding(label), self.time_embedding(sinusoidal_time(t))), dim=1)
        h = self.input(torch.cat((noisy, condition), dim=1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.output(h)


def alpha_bar(t: torch.Tensor) -> torch.Tensor:
    # Smooth cosine VP schedule; t=0 is data and t=1 is nearly Gaussian noise.
    s = 0.008
    return torch.cos(((t + s) / (1 + s)) * np.pi / 2).square().clamp(1e-5, 1.0)


def load_split(data: np.lib.npyio.NpzFile, space: str, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if space == "hvg":
        values = data["x"]
        mean, scale = data["feature_mean"], data["feature_scale"]
    else:
        values = data["pcs"]
        mean = np.zeros(values.shape[1], dtype=np.float32)
        scale = data["pca_scale"]
    source_idx, target_idx = data[f"source_{split}"], data[f"target_{split}"]
    source = ((values[source_idx] - mean) / scale).astype(np.float32)
    target = ((values[target_idx] - mean) / scale).astype(np.float32)
    label = data["target_label_code"][target_idx].astype(np.int64)
    return source, target, label


@torch.no_grad()
def validation_loss(model: nn.Module, source: np.ndarray, target: np.ndarray, labels: np.ndarray, method: str, device: torch.device) -> float:
    model.eval()
    generator = torch.Generator(device=device).manual_seed(909)
    losses: list[float] = []
    for start in range(0, len(source), 256):
        end = start + 256
        s = torch.as_tensor(source[start:end], device=device)
        x = torch.as_tensor(target[start:end], device=device)
        y = torch.as_tensor(labels[start:end], device=device)
        t = torch.rand(len(s), device=device, generator=generator).clamp(.001, .999)
        noise = torch.randn(x.shape, device=device, generator=generator)
        if method == "flow":
            noisy = (1 - t[:, None]) * noise + t[:, None] * x
            truth = x - noise
        else:
            a = alpha_bar(t)[:, None]
            noisy = a.sqrt() * x + (1 - a).sqrt() * noise
            truth = noise
        losses.append(F.mse_loss(model(noisy, s, y, t), truth).item())
    return float(np.mean(losses))


@torch.no_grad()
def generate(model: nn.Module, source: np.ndarray, labels: np.ndarray, method: str, steps: int, device: torch.device, seed: int, data_bounds: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[np.ndarray, float]:
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed + 1_000_003)
    generated: list[np.ndarray] = []
    started = time.perf_counter()
    for start in range(0, len(source), 256):
        end = start + 256
        s = torch.as_tensor(source[start:end], device=device)
        y = torch.as_tensor(labels[start:end], device=device)
        x = torch.randn((len(s), s.shape[1]), device=device, generator=generator)
        if method == "flow":
            grid = torch.linspace(0, 1, steps + 1, device=device)
            for first, second in zip(grid[:-1], grid[1:]):
                t = torch.full((len(s),), first, device=device)
                x = x + (second - first) * model(x, s, y, t)
        else:
            # Ancestral DDPM trajectory.  Unlike a coarse deterministic DDIM
            # path, its posterior variance prevents a small high-noise error
            # from being amplified across thousands of gene dimensions.
            grid = torch.linspace(.999, .001, steps + 1, device=device)
            for first, second in zip(grid[:-1], grid[1:]):
                t = torch.full((len(s),), first, device=device)
                a = alpha_bar(t)[:, None]
                predicted_noise = model(x, s, y, t)
                predicted_data = (x - (1 - a).sqrt() * predicted_noise) / a.sqrt()
                if data_bounds is not None:
                    lower, upper = data_bounds
                    predicted_data = torch.maximum(torch.minimum(predicted_data, upper), lower)
                next_a = alpha_bar(torch.full((len(s),), second, device=device))[:, None]
                alpha = (a / next_a).clamp(1e-5, 1.0)
                beta = 1 - alpha
                mean = (
                    next_a.sqrt() * beta / (1 - a) * predicted_data
                    + alpha.sqrt() * (1 - next_a) / (1 - a) * x
                )
                variance = (beta * (1 - next_a) / (1 - a)).clamp_min(0)
                x = mean + variance.sqrt() * torch.randn(x.shape, device=device, generator=generator)
        generated.append(x.cpu().numpy())
    return np.concatenate(generated), time.perf_counter() - started


def to_hvg(data: np.lib.npyio.NpzFile, generated: np.ndarray, space: str) -> np.ndarray:
    if space == "hvg":
        return generated * data["feature_scale"] + data["feature_mean"]
    pcs = generated * data["pca_scale"]
    return pcs @ data["pca_components"] + data["pca_mean"]


def metrics(data: np.lib.npyio.NpzFile, generated: np.ndarray, source: np.ndarray, target: np.ndarray, labels: np.ndarray, space: str) -> dict[str, float | dict[str, float]]:
    generated_hvg = to_hvg(data, generated, space)
    target_hvg = to_hvg(data, target, space)
    source_hvg = to_hvg(data, source, space)
    w1 = float(np.mean([wasserstein_distance(target_hvg[:, column], generated_hvg[:, column]) for column in range(target_hvg.shape[1])]))
    spread = float(np.mean(generated_hvg.std(axis=0) / np.maximum(target_hvg.std(axis=0), 1e-6)))

    train_source, train_target, train_labels = load_split(data, space, "train")
    allowed = np.array([label for label in np.unique(labels) if (train_labels == label).sum() >= 5])
    centroids = np.stack([train_target[train_labels == label].mean(axis=0) for label in allowed])
    nearest = np.linalg.norm(generated[:, None, :] - centroids[None, :, :], axis=2).argmin(axis=1)
    nearest_label = allowed[nearest]
    conditional_accuracy = float((nearest_label == labels).mean())
    real_nearest = np.linalg.norm(target[:, None, :] - centroids[None, :, :], axis=2).argmin(axis=1)
    real_accuracy = float((allowed[real_nearest] == labels).mean())

    delta_cosines: list[float] = []
    per_fate_w1: dict[str, float] = {}
    names = data["target_label_names"]
    for label in allowed:
        mask = labels == label
        if mask.sum() < 5:
            continue
        expected_delta = (target_hvg[mask] - source_hvg[mask]).mean(axis=0)
        generated_delta = (generated_hvg[mask] - source_hvg[mask]).mean(axis=0)
        denominator = np.linalg.norm(expected_delta) * np.linalg.norm(generated_delta)
        if denominator > 0:
            delta_cosines.append(float(expected_delta @ generated_delta / denominator))
        per_fate_w1[str(names[label])] = float(np.mean([wasserstein_distance(target_hvg[mask, column], generated_hvg[mask, column]) for column in range(target_hvg.shape[1])]))
    return {
        "mean_gene_wasserstein": w1,
        "feature_spread_ratio": spread,
        "conditional_centroid_accuracy": conditional_accuracy,
        "real_test_centroid_accuracy": real_accuracy,
        "mean_branch_delta_cosine": float(np.mean(delta_cosines)) if delta_cosines else float("nan"),
        "per_fate_wasserstein": per_fate_w1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("flow", "diffusion"), required=True)
    parser.add_argument("--space", choices=("hvg", "pca90"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=float, default=45.0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    if arguments.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the PyTorch CUDA 12.8 environment and run nvidia-modprobe if needed.")
    seed_everything(arguments.seed)
    device = torch.device(arguments.device)
    data = np.load(PREPARED, allow_pickle=False)
    source_train, target_train, label_train = load_split(data, arguments.space, "train")
    source_validation, target_validation, label_validation = load_split(data, arguments.space, "validation")
    source_test, target_test, label_test = load_split(data, arguments.space, "test")
    model = ConditionalVectorField(source_train.shape[1], len(data["target_label_names"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
    model.train()
    rng = np.random.default_rng(arguments.seed)
    started = time.perf_counter()
    updates = 0
    while time.perf_counter() - started < arguments.seconds:
        selection = rng.integers(0, len(source_train), size=128)
        source = torch.as_tensor(source_train[selection], device=device)
        target = torch.as_tensor(target_train[selection], device=device)
        labels = torch.as_tensor(label_train[selection], device=device)
        t = torch.rand(len(source), device=device).clamp(.001, .999)
        noise = torch.randn_like(target)
        if arguments.method == "flow":
            noisy = (1 - t[:, None]) * noise + t[:, None] * target
            truth = target - noise
        else:
            a = alpha_bar(t)[:, None]
            noisy = a.sqrt() * target + (1 - a).sqrt() * noise
            truth = noise
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(noisy, source, labels, t), truth)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        updates += 1
    train_seconds = time.perf_counter() - started
    val_loss = validation_loss(model, source_validation, target_validation, label_validation, arguments.method, device)
    bounds = None
    if arguments.method == "diffusion":
        # Reconstruction clipping is the standard safeguard for a finite-step
        # DDPM sampler.  Bounds are learned from training targets only.
        bounds = tuple(torch.as_tensor(np.quantile(target_train, q, axis=0), dtype=torch.float32, device=device) for q in (.001, .999))
    generated, generation_seconds = generate(model, source_test, label_test, arguments.method, arguments.steps, device, arguments.seed, bounds)
    result = {
        "dataset": "LARRY in-vitro mouse hematopoiesis: day-2 Undifferentiated to clone-linked day-6 mature expression",
        "method": arguments.method,
        "space": arguments.space,
        "seed": arguments.seed,
        "device": str(device),
        "train_seconds": train_seconds,
        "updates": updates,
        "validation_loss": val_loss,
        "generation_seconds_for_840": generation_seconds,
        "generation_milliseconds_per_cell": generation_seconds / len(source_test) * 1000,
        "sampling": "Euler (Flow Matching)" if arguments.method == "flow" else "ancestral DDPM reverse process with training-target 0.1%-99.9% reconstruction clipping",
        "samples": {"train": len(source_train), "validation": len(source_validation), "test_generated": len(source_test)},
        "metrics": metrics(data, generated, source_test, target_test, label_test, arguments.space),
    }
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    stem = f"{arguments.method}_{arguments.space}_seed{arguments.seed}"
    np.savez_compressed(output / f"{stem}_generated.npz", generated=generated, source=source_test, target=target_test, labels=label_test)
    (output / f"{stem}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
