"""PCA information-loss controls in the portal-labelled hemocyte data."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist


ROOT = Path(__file__).resolve().parents[1]


def w1(a: np.ndarray, b: np.ndarray) -> float:
    cost = cdist(a, b)
    row, col = linear_sum_assignment(cost)
    return float(cost[row, col].mean())


def spread(a: np.ndarray) -> float:
    return float(pdist(a).mean()) if len(a) > 1 else float("nan")


def main() -> None:
    data = np.load(ROOT / "data" / "prepared_drosophila_hemocytes.npz")
    x, pcs, validation = data["x"], data["pcs"], data["validation"]
    cluster, condition = data["cluster"].astype(str), data["condition"].astype(str)
    rng = np.random.default_rng(20261030)
    n = 500
    reference_ids = rng.choice(validation, n, replace=False)
    other_ids = rng.choice(np.setdiff1d(validation, reference_ids), n, replace=False)
    real, independent = x[reference_ids], x[other_ids]
    pca90 = pcs.shape[1]
    dimensions = sorted(set(value for value in (50, 200, 400, pca90) if value <= pca90))
    pca_mean, components = data["pca_mean"], data["pca_components"]
    rows = []
    for dimension in dimensions:
        recovered = pcs[reference_ids, :dimension] @ components[:dimension] + pca_mean
        per_cluster, per_condition = {}, {}
        for name in np.unique(cluster[reference_ids]):
            mask = cluster[reference_ids] == name
            if mask.sum() >= 10:
                per_cluster[name] = {"n": int(mask.sum()), "mse": float(np.mean((real[mask] - recovered[mask]) ** 2)), "spread_ratio": spread(recovered[mask]) / spread(real[mask])}
        for name in np.unique(condition[reference_ids]):
            mask = condition[reference_ids] == name
            per_condition[name] = {"n": int(mask.sum()), "mse": float(np.mean((real[mask] - recovered[mask]) ** 2)), "spread_ratio": spread(recovered[mask]) / spread(real[mask])}
        rows.append({
            "representation": f"pca{dimension}", "dimension": int(dimension),
            "cumulative_explained_variance": .90 if dimension == pca90 else None,
            "paired_reconstruction_W1": w1(real, recovered),
            "independent_reference_reconstruction_W1": w1(independent, recovered),
            "mse": float(np.mean((real - recovered) ** 2)),
            "spread_ratio": spread(recovered) / spread(real),
            "per_official_cluster": per_cluster,
            "per_experimental_condition": per_condition,
        })
    result = {
        "scope": "Validation-only PCA reconstruction control; no generator and no test evaluation.",
        "n_reference_cells": n, "reference_seed": 20261030, "pca90_dimension": int(pca90), "rows": rows,
        "interpretation": [
            "Paired reconstruction W1 measures PCA information loss for the same cells and is not a generated-sample score.",
            "Spread is mean pairwise distance in the 2,000-gene normalized log-expression space, not a biological diversity score by itself.",
            "Per-cluster statistics use the official portal annotations and are omitted below 10 reference cells.",
        ],
    }
    output = ROOT / "results" / "reconstruction_control.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({key: value for key, value in result.items() if key != "rows"} | {"rows": [{key: value for key, value in row.items() if not key.startswith("per_")} for row in rows]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
