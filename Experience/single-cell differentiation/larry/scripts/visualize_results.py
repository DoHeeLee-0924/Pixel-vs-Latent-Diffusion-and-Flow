"""Create a common real-data UMAP for the LARRY conditional-generation pilot."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
import umap


ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "prepared" / "prepared_larry.npz"
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "conditional_generation_common_umap.png"


def generated_to_hvg(data: np.lib.npyio.NpzFile, generated: np.ndarray, space: str) -> np.ndarray:
    if space == "hvg":
        return generated * data["feature_scale"] + data["feature_mean"]
    pcs = generated * data["pca_scale"]
    return pcs @ data["pca_components"] + data["pca_mean"]


def main() -> None:
    data = np.load(PREPARED, allow_pickle=False)
    train_targets = data["x"][data["target_train"]]
    source = data["x"][data["source_test"]]
    target = data["x"][data["target_test"]]
    labels = data["target_label_code"][data["target_test"]]
    names = [str(value) for value in data["target_label_names"]]

    # UMAP uses only real training targets as its reference manifold.  Test
    # targets, sources, and all generated cells are transformed afterwards.
    reducer = umap.UMAP(n_neighbors=30, min_dist=.25, metric="cosine", random_state=42, transform_seed=42)
    reducer.fit(train_targets)
    source_2d = reducer.transform(source)
    target_2d = reducer.transform(target)

    conditions = [("flow", "hvg"), ("diffusion", "hvg"), ("flow", "pca90"), ("diffusion", "pca90")]
    generated_2d: dict[tuple[str, str], np.ndarray] = {}
    scores: dict[tuple[str, str], dict] = {}
    for method, space in conditions:
        array = np.load(RESULTS / f"{method}_{space}_seed42_generated.npz", allow_pickle=False)
        generated_2d[(method, space)] = reducer.transform(generated_to_hvg(data, array["generated"], space))
        scores[(method, space)] = json.loads((RESULTS / f"{method}_{space}_seed42.json").read_text())

    palette = plt.get_cmap("tab10")
    unique = [label for label in np.unique(labels) if names[label] != "Undifferentiated"]
    colors = {label: palette(index % 10) for index, label in enumerate(unique)}
    figure, axes = plt.subplots(2, 3, figsize=(18, 11), constrained_layout=True)
    axes = axes.ravel()
    for label in unique:
        mask = labels == label
        axes[0].scatter(target_2d[mask, 0], target_2d[mask, 1], c=[colors[label]], s=12, alpha=.75, label=names[label], linewidths=0)
    axes[0].scatter(source_2d[:, 0], source_2d[:, 1], c="#555555", s=6, alpha=.12, label="day-2 source", linewidths=0)
    axes[0].set_title("Real data: day-2 source (gray), day-6 target (color)")
    axes[0].legend(loc="best", fontsize=8, markerscale=1.3)

    for axis, condition in zip(axes[1:5], conditions):
        method, space = condition
        generated = generated_2d[condition]
        for label in unique:
            mask = labels == label
            axis.scatter(target_2d[mask, 0], target_2d[mask, 1], c=[colors[label]], s=9, alpha=.10, linewidths=0)
            axis.scatter(generated[mask, 0], generated[mask, 1], c=[colors[label]], marker="x", s=13, alpha=.70, linewidths=.7)
        metrics = scores[condition]["metrics"]
        axis.set_title(f"{method.title()} · {space}\nW1={metrics['mean_gene_wasserstein']:.2f}, branch match={metrics['conditional_centroid_accuracy']:.1%}")
    axes[5].axis("off")
    lines = [
        "How to read this map",
        "• faint circles: real day-6 test cells",
        "• colored ×: generated day-6 cells with the same requested fate",
        "• all panels share one UMAP fitted only on real training targets",
        "• position is illustrative; quantitative conclusions use W1 and branch metrics",
        "",
        "Dataset: clone-linked LARRY mouse hematopoiesis",
        "day-2 Undifferentiated → day-6 mature cell expression",
    ]
    axes[5].text(.03, .95, "\n".join(lines), va="top", fontsize=12)
    for axis in axes[:5]:
        axis.set_xlabel("UMAP-1")
        axis.set_ylabel("UMAP-2")
    figure.suptitle("Conditional generation of differentiated single-cell expression", fontsize=18)
    figure.savefig(OUTPUT, dpi=200, bbox_inches="tight")
    print(OUTPUT)


if __name__ == "__main__":
    main()
