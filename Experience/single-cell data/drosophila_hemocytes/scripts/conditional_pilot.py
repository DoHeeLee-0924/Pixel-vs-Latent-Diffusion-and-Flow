"""Conditional Flow/DDPM runs using official cluster × condition labels.

Run ``--mode evaluator`` once, then run one model/representation condition per
process.  The evaluator is selected on validation data; ``--split test`` uses
only a held-out test subset for generator metrics.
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
CHECKPOINT = ROOT / "checkpoints" / "joint_label_evaluator.pt"
OUT = ROOT / "results" / "conditional_pilot"


class Classifier(nn.Module):
    def __init__(self, dim: int, classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TimeConditionalMLP(nn.Module):
    def __init__(self, dim: int, classes: int) -> None:
        super().__init__()
        self.classes = classes
        self.net = nn.Sequential(nn.Linear(dim + 1 + classes, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, dim))

    def forward(self, x: torch.Tensor, time_value: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        one_hot = nn.functional.one_hot(label, self.classes).float()
        return self.net(torch.cat((x, time_value, one_hot), dim=1))


def metric_w1(a: np.ndarray, b: np.ndarray) -> float:
    cost = cdist(a, b)
    rows, columns = linear_sum_assignment(cost)
    return float(cost[rows, columns].mean())


def spread(x: np.ndarray) -> float:
    return float(pdist(x).mean())


def macro_recall(true: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean([np.mean(predicted[true == label] == label) for label in np.unique(true)]))


def train_evaluator(data: np.lib.npyio.NpzFile, epochs: int, out: Path) -> dict:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    x = (data["x"] - data["feature_mean"]) / data["feature_scale"]
    y, train, validation = data["class_condition_code"], data["train"], data["validation"]
    net = Classifier(x.shape[1], len(data["class_condition_names"])).cpu()
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
    x_train, y_train = torch.tensor(x[train]), torch.tensor(y[train], dtype=torch.long)
    x_validation, y_validation = torch.tensor(x[validation]), torch.tensor(y[validation], dtype=torch.long)
    # Balance rarity without treating the 3-cell train-only stratum as a testable class.
    counts = np.bincount(y[train], minlength=len(data["class_condition_names"]))
    weight = torch.tensor(len(train) / np.maximum(counts, 1) / len(counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weight)
    best = -1.0
    history = []
    started = time.perf_counter()
    for epoch in range(epochs):
        net.train()
        for batch in torch.randperm(len(train)).split(256):
            loss = criterion(net(x_train[batch]), y_train[batch])
            optimiser.zero_grad(); loss.backward(); optimiser.step()
        net.eval()
        with torch.no_grad():
            predicted = net(x_validation).argmax(1).numpy()
        score = macro_recall(y[validation], predicted)
        history.append({"epoch": epoch + 1, "validation_joint_accuracy": float(np.mean(predicted == y[validation])), "validation_joint_macro_recall": score})
        if score > best:
            best, best_epoch = score, epoch + 1
            best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
    net.load_state_dict(best_state)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "dim": x.shape[1], "classes": len(data["class_condition_names"]), "best_epoch": best_epoch}, CHECKPOINT)
    result = {"scope": "train/validation evaluator only; test split unused", "best_epoch": best_epoch, "fit_seconds": time.perf_counter() - started, "validation_joint_accuracy": history[best_epoch - 1]["validation_joint_accuracy"], "validation_joint_macro_recall": best, "n_joint_labels": int(len(data["class_condition_names"])), "history": history}
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluator.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def load_evaluator(data: np.lib.npyio.NpzFile) -> Classifier:
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint["dim"] != data["x"].shape[1] or checkpoint["classes"] != len(data["class_condition_names"]):
        raise RuntimeError("Evaluator does not match prepared data")
    net = Classifier(checkpoint["dim"], checkpoint["classes"])
    net.load_state_dict(checkpoint["state"])
    net.eval()
    return net


def decode(samples: np.ndarray, representation: str, data: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray]:
    if representation == "genes2000":
        result = samples * data["feature_scale"] + data["feature_mean"]
    else:
        result = (samples * data["pca_scale"]) @ data["pca_components"] + data["pca_mean"]
    return result, np.maximum(result, 0)


def run_condition(
    data: np.lib.npyio.NpzFile,
    model_name: str,
    representation: str,
    seconds: float,
    samples_count: int,
    seed: int,
    split_name: str,
    out: Path,
) -> dict:
    torch.manual_seed(seed); torch.set_num_threads(4)
    x = (data["x"] - data["feature_mean"]) / data["feature_scale"] if representation == "genes2000" else data["pcs"] / data["pca_scale"]
    y, train, evaluation = data["class_condition_code"], data["train"], data[split_name]
    classes = len(data["class_condition_names"])
    net = TimeConditionalMLP(x.shape[1], classes).cpu()
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
    x_train, y_train = torch.tensor(x[train]), torch.tensor(y[train], dtype=torch.long)
    betas = torch.linspace(1e-4, .02, 100); alphas = 1 - betas; alpha_bars = torch.cumprod(alphas, 0)
    started, steps = time.perf_counter(), 0
    while time.perf_counter() - started < seconds:
        indices = torch.randint(len(train), (256,)); target, labels = x_train[indices], y_train[indices]
        if model_name == "flow":
            noise = torch.randn_like(target); t = torch.rand(len(target), 1)
            prediction = net((1 - t) * noise + t * target, t, labels); expected = target - noise
        else:
            t_index = torch.randint(0, 100, (len(target),)); t = (t_index.float().unsqueeze(1) + 1) / 100
            noise = torch.randn_like(target); a_bar = alpha_bars[t_index].unsqueeze(1)
            prediction = net(a_bar.sqrt() * target + (1 - a_bar).sqrt() * noise, t, labels); expected = noise
        loss = (prediction - expected).square().mean()
        if not torch.isfinite(loss): raise FloatingPointError("non-finite generator loss")
        optimiser.zero_grad(); loss.backward(); optimiser.step(); steps += 1
    train_seconds = time.perf_counter() - started
    # The same intended labels and reference cells across all generator seeds
    # make seed variation directly comparable.  This seed is deliberately
    # independent from the learning seed.
    rng = np.random.default_rng(20261030)
    reference_ids = rng.choice(evaluation, samples_count, replace=False)
    target_labels = torch.tensor(y[reference_ids], dtype=torch.long)
    net.eval(); generation_started = time.perf_counter()
    with torch.no_grad():
        generated = torch.randn(samples_count, x.shape[1])
        if model_name == "flow":
            for step in range(100): generated += net(generated, torch.full((samples_count, 1), step / 100), target_labels) / 100
        else:
            for step in reversed(range(100)):
                epsilon = net(generated, torch.full((samples_count, 1), (step + 1) / 100), target_labels)
                generated = (generated - betas[step] / (1 - alpha_bars[step]).sqrt() * epsilon) / alphas[step].sqrt()
                if step: generated += betas[step].sqrt() * torch.randn_like(generated)
    generation_seconds = time.perf_counter() - generation_started
    unconstrained, raw = decode(generated.numpy(), representation, data)
    evaluator = load_evaluator(data)
    with torch.no_grad(): predicted = evaluator(torch.tensor((raw - data["feature_mean"]) / data["feature_scale"])).argmax(1).numpy()
    names = data["class_condition_names"].astype(str)
    wanted, observed = names[y[reference_ids]], names[predicted]
    wanted_cluster, wanted_condition = np.char.partition(wanted, "|")[:, 0], np.char.partition(wanted, "|")[:, 2]
    observed_cluster, observed_condition = np.char.partition(observed, "|")[:, 0], np.char.partition(observed, "|")[:, 2]
    reference = data["x"][reference_ids]
    row = {
        "scope": f"{split_name}-only CPU run; learning seed {seed}", "learning_seed": int(seed), "model": model_name, "representation": representation, "input_dimension": int(x.shape[1]), "n_joint_labels": int(classes), "n_samples": int(samples_count), "train_seconds": train_seconds, "generation_decode_seconds": generation_seconds, "steps": steps, "nfe": 100, "parameter_count": int(sum(item.numel() for item in net.parameters())),
        "W1": metric_w1(reference, raw), "feature_spread_ratio": spread(raw) / spread(reference),
        "joint_label_agreement": float(np.mean(wanted == observed)), "cluster_agreement": float(np.mean(wanted_cluster == observed_cluster)), "condition_agreement": float(np.mean(wanted_condition == observed_condition)),
        "raw_negative_fraction": float((unconstrained < 0).mean()), "zero_fraction_after_clip": float((raw == 0).mean()), "last_loss": float(loss.detach()),
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{model_name}_{representation}_seed{seed}_samples.npz", samples=raw, intended=target_labels.numpy(), predicted=predicted, reference_ids=reference_ids)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--mode", choices=("evaluator", "pilot"), required=True)
    parser.add_argument("--model", choices=("flow", "diffusion")); parser.add_argument("--representation", choices=("genes2000", "pca90")); parser.add_argument("--seconds", type=float, default=20); parser.add_argument("--samples", type=int, default=500); parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0); parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(); data = np.load(ROOT / "data" / "prepared_drosophila_hemocytes.npz")
    if args.mode == "evaluator": print(json.dumps(train_evaluator(data, args.epochs, args.out), ensure_ascii=False)); return
    if args.model is None or args.representation is None: parser.error("--model and --representation are required for pilot")
    if not CHECKPOINT.exists(): raise FileNotFoundError("Run --mode evaluator first")
    row = run_condition(data, args.model, args.representation, args.seconds, args.samples, args.seed, args.split, args.out)
    summary_path = args.out / "summary.json"; old = json.loads(summary_path.read_text()).get("rows", []) if summary_path.exists() else []
    old = [item for item in old if (item["model"], item["representation"], item.get("learning_seed", 0)) != (row["model"], row["representation"], row["learning_seed"])] + [row]
    evaluator_path = args.out / "evaluator.json"
    evaluator = json.loads(evaluator_path.read_text()) if evaluator_path.exists() else {"scope": "shared evaluator checkpoint; metadata stored in results/conditional_pilot"}
    summary_path.write_text(json.dumps({"evaluator": evaluator, "rows": sorted(old, key=lambda item: (item["model"], item["representation"], item.get("learning_seed", 0)))}, indent=2, ensure_ascii=False))
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__": main()
