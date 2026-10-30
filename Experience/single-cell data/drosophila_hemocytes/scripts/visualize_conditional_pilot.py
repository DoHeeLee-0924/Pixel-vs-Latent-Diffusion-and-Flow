"""Show generated pilot samples in a common train-fitted UMAP map."""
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
    data = np.load(ROOT / "data" / "prepared_drosophila_hemocytes.npz")
    pc50 = data["pcs"][:, :50]
    mapper = umap.UMAP(n_components=2, n_neighbors=30, min_dist=.30, metric="euclidean", n_epochs=300, random_state=0, transform_seed=0, n_jobs=1).fit(pc50[data["train"]])
    validation_map = mapper.transform(pc50[data["validation"]])
    summary = json.loads((OUT / "summary.json").read_text())
    rows = sorted(summary["rows"], key=lambda item: (item["model"], item["representation"]))
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for axis, row in zip(axes.flat, rows):
        samples = np.load(OUT / f"{row['model']}_{row['representation']}_samples.npz")["samples"]
        sample_pc50 = (samples - data["pca_mean"]) @ data["pca_components"][:50].T
        sample_map = mapper.transform(sample_pc50)
        axis.scatter(validation_map[:, 0], validation_map[:, 1], c="#c7c7c7", s=3.5, alpha=.24, linewidths=0, label="real validation")
        axis.scatter(sample_map[:, 0], sample_map[:, 1], c="#e45756", s=8, alpha=.73, linewidths=0, label="generated")
        axis.set(title=f"{row['model'].title()} / {row['representation']}\nW1 {row['W1']:.2f}, spread {row['feature_spread_ratio']:.1%}", xticks=[], yticks=[])
        axis.legend(markerscale=1.8)
    fig.suptitle("Drosophila hemocytes: conditional pilot samples in one train-fitted UMAP", fontsize=14)
    figure = OUT / "혈구_조건부생성_공통UMAP_파일럿.png"
    fig.savefig(figure, dpi=220, bbox_inches="tight")
    plt.close(fig)
    result = {"figure": figure.name, "fit": "UMAP fit on training real cells only, using first 50 PCs from training-fitted PCA", "warning": "The official portal Harmony t-SNE is not used here. UMAP is visual evidence only; W1/coverage/counts remain primary metrics."}
    (OUT / "umap_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__": main()
