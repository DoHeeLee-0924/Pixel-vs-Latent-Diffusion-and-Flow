"""Overlay validation cells and every pilot generator on one fixed UMAP map."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_pbmc")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_pbmc")

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pilot_generators"


def main() -> None:
    data = np.load(ROOT / "data" / "prepared_pbmc3k.npz")
    pc50 = data["pcs"][:, :50]
    mapper = umap.UMAP(
        n_components=2, n_neighbors=30, min_dist=.30, metric="euclidean",
        n_epochs=300, random_state=0, transform_seed=0, n_jobs=1,
    ).fit(pc50[data["train"]])
    validation_map = mapper.transform(pc50[data["validation"]])
    summary = json.loads((OUT / "summary.json").read_text())
    rows = sorted(summary["rows"], key=lambda row: (row["model"], row["representation"]))
    if len(rows) != 4:
        raise RuntimeError(f"Expected four pilot rows, received {len(rows)}")
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    components, mean = data["pca_components"][:50], data["pca_mean"]
    panel_info = []
    for axis, row in zip(axes.flat, rows):
        clipped_path = OUT / f"{row['model']}_{row['representation']}_clip0_samples.npz"
        samples = np.load(clipped_path if clipped_path.exists() else OUT / f"{row['model']}_{row['representation']}_samples.npz")["samples"]
        sample_pc50 = (samples - mean) @ components.T
        sample_map = mapper.transform(sample_pc50)
        axis.scatter(validation_map[:, 0], validation_map[:, 1], c="#bcbcbc", s=8, alpha=.36, linewidths=0, label="real validation")
        axis.scatter(sample_map[:, 0], sample_map[:, 1], c="#e45756", s=12, alpha=.76, linewidths=0, label="generated")
        axis.set(title=f"{row['model'].title()} / {row['representation']}", xticks=[], yticks=[])
        axis.legend(loc="best", markerscale=1.2)
        panel_info.append({"model": row["model"], "representation": row["representation"], "n_generated": int(len(samples))})
    fig.suptitle("PBMC3k validation and 20-second pilot samples in one train-fitted UMAP", fontsize=14)
    figure = OUT / "PBMC3k_생성_공통UMAP_파일럿.png"
    fig.savefig(figure, dpi=220, bbox_inches="tight")
    plt.close(fig)
    report = {
        "purpose": "Qualitative common-map overlay for the CPU pilot only.",
        "fit": "UMAP fit only on real training cells from first 50 training PCA coordinates.",
        "panels": panel_info,
        "warning": "2-D UMAP point density and distance are not primary quality metrics. Samples are clipped to the valid non-negative log-expression support; raw invalid fractions remain in output_constraint.json.",
    }
    (OUT / "umap_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
