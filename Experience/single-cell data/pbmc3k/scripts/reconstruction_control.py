"""Measure information loss from PCA only, before any generator is trained."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist


ROOT = Path(__file__).resolve().parents[1]
DATA = np.load(ROOT / "data" / "prepared_pbmc3k.npz")
OUT = ROOT / "results" / "reconstruction_control.json"


def w1(a: np.ndarray, b: np.ndarray) -> float:
    cost = cdist(a, b)
    row, col = linear_sum_assignment(cost)
    return float(cost[row, col].mean())


def spread(a: np.ndarray) -> float:
    return float(pdist(a).mean())


def main() -> None:
    x, pcs = DATA["x"], DATA["pcs"]
    validation = DATA["validation"]
    rng = np.random.default_rng(20261030)
    n = min(350, len(validation) // 2)
    reference_ids = rng.choice(validation, n, replace=False)
    other_ids = rng.choice(np.setdiff1d(validation, reference_ids), n, replace=False)
    real, independent = x[reference_ids], x[other_ids]
    pca_mean, components = DATA["pca_mean"], DATA["pca_components"]
    pca90 = pcs.shape[1]
    dimensions = sorted(set(d for d in (50, 200, 400, pca90) if d <= pca90))
    rows = []
    reference_spread = spread(real)
    for dimension in dimensions:
        recovered = pcs[reference_ids, :dimension] @ components[:dimension] + pca_mean
        rows.append({
            "representation": f"pca{dimension}",
            "dimension": int(dimension),
            "explained_variance_fraction": None if dimension != pca90 else .90,
            "paired_reconstruction_W1": w1(real, recovered),
            "independent_reference_reconstruction_W1": w1(independent, recovered),
            "reconstruction_mse": float(np.mean((real - recovered) ** 2)),
            "feature_spread_ratio": spread(recovered) / reference_spread,
        })
    result = {
        "scope": "Validation-only PCA reconstruction control. No generated samples and no final-test evaluation.",
        "n_validation_cells": int(n),
        "reference_selection_seed": 20261030,
        "pca90_dimension": int(pca90),
        "rows": rows,
        "notes": [
            "Paired reconstruction is easier than generating a new cell; its W1 is not a generator score.",
            "Feature spread is mean pairwise distance in the normalized log-expression HVG space, not biological diversity by itself.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
