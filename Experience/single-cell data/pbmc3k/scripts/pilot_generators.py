"""CPU-only unconditional Flow Matching and DDPM pilot for PBMC3k.

This is intentionally a validation-stage implementation check, not a final
five-seed result.  It compares the same MLP shape in normalized-log gene space
and in PCA90 score space, then evaluates both after decoding in the common
2,000-HVG expression space.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from torch import nn


ROOT = Path(__file__).resolve().parents[1]


class TimeMLP(nn.Module):
    def __init__(self, dimension: int, hidden: int = 256) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimension + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dimension),
        )

    def forward(self, x: torch.Tensor, time_value: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((x, time_value), dim=1))


def w1(a: np.ndarray, b: np.ndarray) -> float:
    cost = cdist(a, b)
    row, col = linear_sum_assignment(cost)
    return float(cost[row, col].mean())


def spread(a: np.ndarray) -> float:
    return float(pdist(a).mean())


def decoded_expression(samples: np.ndarray, representation: str, data: np.lib.npyio.NpzFile) -> np.ndarray:
    if representation == "genes2000":
        return samples * data["feature_scale"] + data["feature_mean"]
    unscaled_pcs = samples * data["pca_scale"]
    return unscaled_pcs @ data["pca_components"] + data["pca_mean"]


def train_and_sample(model_name: str, representation: str, x: np.ndarray, seconds: float, n_samples: int) -> tuple[np.ndarray, dict]:
    torch.manual_seed(0)
    device = torch.device("cpu")
    net = TimeMLP(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
    train = torch.tensor(x, dtype=torch.float32, device=device)
    start = time.perf_counter()
    steps = 0
    last_loss = float("nan")
    # A fixed 100-step schedule makes sampling work comparable within model.
    betas = torch.linspace(1e-4, .02, 100, device=device)
    alphas = 1 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    while time.perf_counter() - start < seconds:
        batch_ids = torch.randint(len(train), (min(128, len(train)),), device=device)
        target = train[batch_ids]
        if model_name == "flow":
            noise = torch.randn_like(target)
            t = torch.rand(len(target), 1, device=device)
            model_input = (1 - t) * noise + t * target
            expected = target - noise
            prediction = net(model_input, t)
        elif model_name == "diffusion":
            time_index = torch.randint(0, len(betas), (len(target),), device=device)
            t = (time_index.float().unsqueeze(1) + 1) / len(betas)
            noise = torch.randn_like(target)
            a_bar = alpha_bars[time_index].unsqueeze(1)
            model_input = a_bar.sqrt() * target + (1 - a_bar).sqrt() * noise
            expected = noise
            prediction = net(model_input, t)
        else:
            raise ValueError(model_name)
        loss = (prediction - expected).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{model_name}/{representation} non-finite loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        steps += 1
    train_seconds = time.perf_counter() - start

    net.eval()
    generation_started = time.perf_counter()
    with torch.no_grad():
        result = torch.randn(n_samples, x.shape[1], device=device)
        if model_name == "flow":
            for step in range(100):
                t = torch.full((n_samples, 1), step / 100, device=device)
                result = result + net(result, t) / 100
        else:
            for step in reversed(range(100)):
                t = torch.full((n_samples, 1), (step + 1) / 100, device=device)
                epsilon = net(result, t)
                alpha, alpha_bar, beta = alphas[step], alpha_bars[step], betas[step]
                result = (result - beta / (1 - alpha_bar).sqrt() * epsilon) / alpha.sqrt()
                if step > 0:
                    result = result + beta.sqrt() * torch.randn_like(result)
    generation_seconds = time.perf_counter() - generation_started
    metadata = {
        "steps": steps,
        "train_seconds": train_seconds,
        "generation_seconds": generation_seconds,
        "last_loss": last_loss,
        "parameter_count": int(sum(parameter.numel() for parameter in net.parameters())),
        "nfe": 100,
    }
    return result.cpu().numpy(), metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--n-samples", type=int, default=300)
    parser.add_argument("--output-policy", choices=("raw", "clip0"), default="clip0")
    parser.add_argument("--models", nargs="+", choices=("flow", "diffusion"), default=("flow", "diffusion"))
    parser.add_argument("--representations", nargs="+", choices=("genes2000", "pca90"), default=("genes2000", "pca90"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = np.load(ROOT / "data" / "prepared_pbmc3k.npz")
    pca90 = data["pcs"].shape[1]
    representations = {
        "genes2000": (data["x"] - data["feature_mean"]) / data["feature_scale"],
        "pca90": data["pcs"] / data["pca_scale"],
    }
    validation = data["validation"]
    rng = np.random.default_rng(20261030)
    n = min(args.n_samples, len(validation) // 2)
    reference_ids = rng.choice(validation, n, replace=False)
    other_ids = rng.choice(np.setdiff1d(validation, reference_ids), n, replace=False)
    real, independent = data["x"][reference_ids], data["x"][other_ids]
    rows = []
    output = ROOT / "results" / "pilot_generators"
    output.mkdir(parents=True, exist_ok=True)
    for model_name in args.models:
        for representation in args.representations:
            values = representations[representation]
            samples, metadata = train_and_sample(model_name, representation, values[data["train"]], args.seconds, n)
            generated = decoded_expression(samples, representation, data)
            raw_negative_fraction = float((generated < 0).mean())
            if args.output_policy == "clip0":
                generated = np.maximum(generated, 0)
            if not np.isfinite(generated).all():
                raise FloatingPointError(f"{model_name}/{representation} produced non-finite values")
            row = {
                "status": "validation_pilot_only",
                "model": model_name,
                "representation": representation,
                "input_dimension": int(values.shape[1]),
                "pca90_dimension": int(pca90),
                "training_seed": 0,
                "generation_seed": 0,
                "n_samples": int(n),
                "validation_W1": w1(real, generated),
                "independent_real_W1": w1(real, independent),
                "feature_spread_ratio": spread(generated) / spread(real),
                "output_policy": args.output_policy,
                "raw_negative_log_expression_fraction": raw_negative_fraction,
                "negative_log_expression_fraction_after_policy": float((generated < 0).mean()),
                "zero_fraction_after_policy": float((generated == 0).mean()),
                **metadata,
            }
            rows.append(row)
            np.savez_compressed(output / f"{model_name}_{representation}_samples.npz", samples=generated)
            print(json.dumps(row), flush=True)
    # Separate process invocations are used on this machine so an interactive
    # command-output limit cannot interrupt later conditions.  Merge rows by
    # model/representation, replacing only the condition just run.
    summary_path = output / "summary.json"
    old_rows = []
    if summary_path.exists():
        old_rows = json.loads(summary_path.read_text()).get("rows", [])
    run_keys = {(row["model"], row["representation"]) for row in rows}
    all_rows = [row for row in old_rows if (row["model"], row["representation"]) not in run_keys] + rows
    result = {
        "scope": "CPU validation pilot. It sets no final hyperparameter, equal-time budget, or conclusion.",
        "hardware": {"device": "cpu", "torch_threads": 4},
        "model": "unconditional MLP, hidden 256 x 2, AdamW lr=1e-3, batch=128",
        "reference": {"split": "validation", "n": int(n), "selection_seed": 20261030},
        "rows": sorted(all_rows, key=lambda row: (row["model"], row["representation"])),
        "limitations": [
            "No labels/conditions are used; KMeans visual clusters are not generation labels.",
            "The test split is unused.",
            "CPU elapsed time is an implementation check, not the final GPU timing comparison.",
        ],
    }
    summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
