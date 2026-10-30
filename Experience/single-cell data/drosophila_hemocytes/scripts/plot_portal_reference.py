"""Recreate the supplied portal t-SNE from its official public annotations."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_drosophila")

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data = np.load(ROOT / "data" / "prepared_drosophila_hemocytes.npz")
    coordinates, cluster, condition, colors = data["portal_tsne"], data["cluster"].astype(str), data["condition"].astype(str), data["portal_color"].astype(str)
    cluster_names = data["cluster_names"].astype(str)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    for name in cluster_names:
        mask = cluster == name
        axes[0].scatter(coordinates[mask, 0], coordinates[mask, 1], s=3.5, c=colors[mask][0], label=name, linewidths=0, alpha=.82)
    axes[0].set(title="Official FlyRNAi project 26 t-SNE: PM/CC/LM annotation", xlabel="tSNE1", ylabel="tSNE2")
    axes[0].legend(title="official cluster", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7, markerscale=2)
    palette = {"Unwounded": "#4c78a8", "Wounded": "#e45756", "Wasp infested 24 hr": "#54a24b"}
    for name, color in palette.items():
        mask = condition == name
        axes[1].scatter(coordinates[mask, 0], coordinates[mask, 1], s=3.5, c=color, label=name, linewidths=0, alpha=.68)
    axes[1].set(title="Official FlyRNAi project 26 t-SNE: experimental condition", xlabel="tSNE1", ylabel="tSNE2")
    axes[1].legend(title="condition", markerscale=2)
    output = ROOT / "results" / "공식포털_tSNE_군집_조건.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    report = {"figure": output.name, "source": "FlyRNAi project 26 public API", "n_cells": int(len(coordinates)), "warning": "This Harmony-integrated t-SNE is an official reference visualization only. It is not used as a generative latent space or a primary distance metric."}
    (ROOT / "results" / "portal_reference_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
