"""Show generated samples in a common UMAP map fitted only on training cells."""
import argparse
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_drosophila")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_drosophila")

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "conditional_pilot"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--five-seed", action="store_true")
    args = parser.parse_args()
    data = np.load(ROOT / "data" / "prepared_drosophila_hemocytes.npz")
    pc50 = data["pcs"][:, :50]
    mapper = umap.UMAP(n_components=2, n_neighbors=30, min_dist=.30, metric="euclidean", n_epochs=300, random_state=0, transform_seed=0, n_jobs=1).fit(pc50[data["train"]])
    real_map = mapper.transform(pc50[data[args.split]])
    summary = json.loads((args.out / "summary.json").read_text())
    groups = {}
    for row in summary["rows"]:
        groups.setdefault((row["model"], row["representation"]), []).append(row)
    rows = [(model, representation, sorted(items, key=lambda item: item.get("learning_seed", 0))) for (model, representation), items in sorted(groups.items())]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for axis, (model, representation, group) in zip(axes.flat, rows):
        samples = []
        for row in group:
            suffix = f"_seed{row['learning_seed']}" if "learning_seed" in row else ""
            samples.append(np.load(args.out / f"{model}_{representation}{suffix}_samples.npz")["samples"])
        samples = np.vstack(samples)
        sample_pc50 = (samples - data["pca_mean"]) @ data["pca_components"][:50].T
        sample_map = mapper.transform(sample_pc50)
        axis.scatter(real_map[:, 0], real_map[:, 1], c="#c7c7c7", s=3.5, alpha=.24, linewidths=0, label=f"real {args.split}")
        axis.scatter(sample_map[:, 0], sample_map[:, 1], c="#e45756", s=5, alpha=.30, linewidths=0, label=f"generated ({len(group)} seed)")
        axis.set(title=f"{model.title()} / {representation}\nW1 {np.mean([row['W1'] for row in group]):.2f}, spread {np.mean([row['feature_spread_ratio'] for row in group]):.1%}", xticks=[], yticks=[])
        axis.legend(markerscale=1.8)
    label = "5-seed test" if args.five_seed else "conditional pilot"
    fig.suptitle(f"Drosophila hemocytes: {label} samples in one train-fitted UMAP", fontsize=14)
    figure = args.out / ("혈구_조건부생성_공통UMAP_5seed_test.png" if args.five_seed else "혈구_조건부생성_공통UMAP_파일럿.png")
    fig.savefig(figure, dpi=220, bbox_inches="tight")
    plt.close(fig)
    result = {"figure": figure.name, "evaluation_split": args.split, "seeds_per_panel": len(rows[0][2]), "fit": "UMAP fit on training real cells only, using first 50 PCs from training-fitted PCA", "warning": "The official portal Harmony t-SNE is not used here. UMAP is visual evidence only; W1/coverage/counts remain primary metrics."}
    (args.out / "umap_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__": main()
