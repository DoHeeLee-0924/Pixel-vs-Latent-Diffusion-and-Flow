"""Create one train-fitted UMAP map for PBMC3k real cells.

KMeans labels are used only to make cluster structure visible. They are not
cell-type annotations and never become a generation target or accuracy score.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_pbmc")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_pbmc")

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap
from sklearn.cluster import KMeans


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def main() -> None:
    data = np.load(ROOT / "data" / "prepared_pbmc3k.npz")
    pcs, train = data["pcs"], data["train"]
    pc50 = pcs[:, :min(50, pcs.shape[1])]
    mapper = umap.UMAP(
        n_components=2, n_neighbors=30, min_dist=.30, metric="euclidean",
        n_epochs=300, random_state=0, transform_seed=0, n_jobs=1,
    ).fit(pc50[train])
    coordinates = mapper.transform(pc50)
    kmeans = KMeans(n_clusters=8, random_state=0, n_init=20).fit(pc50[train])
    clusters = kmeans.predict(pc50)
    split = np.full(len(pcs), "test", dtype=object)
    split[data["train"]] = "train"
    split[data["validation"]] = "validation"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    split_colors = {"train": "#4c78a8", "validation": "#f58518", "test": "#54a24b"}
    for name, color in split_colors.items():
        mask = split == name
        axes[0].scatter(coordinates[mask, 0], coordinates[mask, 1], s=7, alpha=.65, c=color, label=name, linewidths=0)
    axes[0].set(title="PBMC3k common UMAP: data split", xticks=[], yticks=[])
    axes[0].legend(title="split", markerscale=2)
    palette = plt.get_cmap("tab10")
    for cluster in range(8):
        mask = clusters == cluster
        axes[1].scatter(coordinates[mask, 0], coordinates[mask, 1], s=7, alpha=.72, c=[palette(cluster)], label=f"cluster {cluster}", linewidths=0)
    axes[1].set(title="PBMC3k common UMAP: KMeans visualization clusters", xticks=[], yticks=[])
    axes[1].legend(title="not cell-type labels", markerscale=2, fontsize=8)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "PBMC3k_실제_공통UMAP.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    np.savez_compressed(OUT / "real_umap_coordinates.npz", coordinates=coordinates, clusters=clusters, split=split)
    report = {
        "purpose": "One fixed UMAP map for real PBMC3k cells; future reconstruction/generation panels transform into this map.",
        "fit": {"split": "train only", "n_train": int(len(train)), "input": "first 50 PCs fitted from training normalized log-expression", "n_neighbors": 30, "min_dist": .30, "random_state": 0},
        "visual_cluster": {"method": "KMeans", "n_clusters": 8, "fit_split": "train only", "warning": "Clusters are not supplied cell-type labels and must not be reported as accuracy."},
        "output": "PBMC3k_실제_공통UMAP.png",
    }
    (OUT / "real_umap_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
