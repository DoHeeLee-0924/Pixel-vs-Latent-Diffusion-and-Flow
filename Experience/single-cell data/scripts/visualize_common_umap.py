"""Visualize real and reconstructed CITE cells in one train-fitted UMAP map.

This is a descriptive visualization only. It does not supply a latent space to
the generator and its 2-D distances are not used as the primary metric.
"""
import os

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/single_cell_umap_visualization")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/single_cell_matplotlib")

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "common_umap_visualization"
OUT.mkdir(parents=True, exist_ok=True)


def project_standardized(values, pca_mean, components):
    """Map standardized 1,000-gene values to the train-fitted 50-PC space."""
    return (values - pca_mean) @ components.T


def main():
    data = np.load(ROOT / "data" / "prepared" / "cite.npz")
    train, validation = data["train"], data["val"]
    labels = data["labels"].astype(str)
    days = data["day"].astype(str)
    mean, scale = data["mean"], data["scale"]
    pca_mean, components = data["pca_mean"], data["components"][:50]
    pcs50 = data["pcs"][:, :50]

    # Fit only to a fixed subset of training cells. Every other point is
    # transformed into this same coordinate system, so panels are comparable.
    fit_rng = np.random.default_rng(20261029)
    fit_ids = fit_rng.choice(train, size=min(5_000, len(train)), replace=False)
    mapper = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.3,
        metric="euclidean",
        n_epochs=100,
        random_state=0,
        transform_seed=0,
        n_jobs=1,
    ).fit(pcs50[fit_ids])

    control = json.loads(
        (ROOT / "results" / "reconstruction_dimensions" / "summary.json").read_text()
    )
    ids = np.asarray(control["reference_ids"], dtype=int)
    assert set(ids).issubset(set(validation))

    original_z = data["x"][ids]
    original_2d = mapper.transform(pcs50[ids])
    reconstructed = {}
    for method in ("pca", "ae"):
        path = ROOT / "results" / "reconstruction_dimensions" / f"{method}400_reconstruction.npz"
        recovered = np.load(path)["reconstructed"]
        # Reconstructed values are stored in the pre-standardization expression scale.
        recovered_z = (recovered - mean) / scale
        reconstructed[method] = mapper.transform(
            project_standardized(recovered_z, pca_mean, components)
        )

    cell_types = sorted(np.unique(labels[ids]).tolist())
    palette = dict(zip(cell_types, plt.get_cmap("tab10").colors))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    panels = [
        ("Real validation cells", original_2d),
        ("PCA 400 reconstruction", reconstructed["pca"]),
        ("AE 400 reconstruction", reconstructed["ae"]),
    ]
    for ax, (title, coordinates) in zip(axes, panels):
        ax.scatter(
            original_2d[:, 0], original_2d[:, 1], s=6, c="#c8c8c8", alpha=0.35, linewidths=0
        )
        for cell_type in cell_types:
            mask = labels[ids] == cell_type
            ax.scatter(
                coordinates[mask, 0], coordinates[mask, 1],
                s=13, color=palette[cell_type], alpha=0.85, linewidths=0, label=cell_type,
            )
        ax.set(title=title, xticks=[], yticks=[])
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, title="Cell type", loc="center right", bbox_to_anchor=(1.06, .5))
    fig.savefig(OUT / "실제_PCA400_AE400_공통UMAP_세포종류.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    day_values = sorted(np.unique(days[ids]).tolist(), key=int)
    day_palette = dict(zip(day_values, plt.get_cmap("viridis")(np.linspace(.1, .9, len(day_values)))))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    for ax, (title, coordinates) in zip(axes, panels):
        ax.scatter(original_2d[:, 0], original_2d[:, 1], s=6, c="#c8c8c8", alpha=.35, linewidths=0)
        for day in day_values:
            mask = days[ids] == day
            ax.scatter(coordinates[mask, 0], coordinates[mask, 1], s=13, color=day_palette[day], alpha=.85, linewidths=0, label=f"day {day}")
        ax.set(title=title, xticks=[], yticks=[])
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, title="Collection day", loc="center right", bbox_to_anchor=(1.06, .5))
    fig.savefig(OUT / "실제_PCA400_AE400_공통UMAP_시점.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "purpose": "Train-fitted common 2-D UMAP visualization of real and reconstructed validation cells",
        "scope": "Descriptive visualization only; 2-D UMAP distances are not primary quality metrics",
        "fit": {
            "fit_split": "training only",
            "n_fit": int(len(fit_ids)),
            "input": "first 50 PCs from PCA fitted on the training split",
            "n_neighbors": 30,
            "min_dist": .3,
            "random_state": 0,
        },
        "plotted": {
            "n_validation_cells": int(len(ids)),
            "cell_types": cell_types,
            "days": day_values,
        },
        "median_point_displacement_in_2d": {
            method: float(np.median(np.linalg.norm(coordinates - original_2d, axis=1)))
            for method, coordinates in reconstructed.items()
        },
        "mean_point_displacement_in_2d": {
            method: float(np.mean(np.linalg.norm(coordinates - original_2d, axis=1)))
            for method, coordinates in reconstructed.items()
        },
        "interpretation": [
            "Small 2-D displacement means that transform placed a reconstruction close to its original under this particular UMAP map; it is not a proof of biological equivalence.",
            "The same mapper is used for every panel. Separate UMAP fits would not provide coordinate-wise comparable plots.",
            "The map is fitted on real training cells, so test/validation labels do not influence UMAP fitting.",
        ],
    }
    (OUT / "요약.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
