"""Apply the predeclared non-negative log-expression output constraint.

PBMC log1p expression cannot be negative.  The rule is a feasibility
requirement, not a selection method: every generated decoded value below zero
is set to zero before expression-space evaluation.  The unmodified values and
their metrics remain saved for diagnostic transparency.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pilot_generators"


def w1(a: np.ndarray, b: np.ndarray) -> float:
    cost = cdist(a, b)
    row, col = linear_sum_assignment(cost)
    return float(cost[row, col].mean())


def spread(a: np.ndarray) -> float:
    return float(pdist(a).mean())


def main() -> None:
    data = np.load(ROOT / "data" / "prepared_pbmc3k.npz")
    summary_path = OUT / "summary.json"
    summary = json.loads(summary_path.read_text())
    n = summary["reference"]["n"]
    rng = np.random.default_rng(summary["reference"]["selection_seed"])
    validation = data["validation"]
    reference_ids = rng.choice(validation, n, replace=False)
    other_ids = rng.choice(np.setdiff1d(validation, reference_ids), n, replace=False)
    real, independent = data["x"][reference_ids], data["x"][other_ids]
    adjusted = []
    for row in summary["rows"]:
        path = OUT / f"{row['model']}_{row['representation']}_samples.npz"
        raw = np.load(path)["samples"]
        clipped = np.maximum(raw, 0)
        np.savez_compressed(OUT / f"{row['model']}_{row['representation']}_clip0_samples.npz", samples=clipped)
        adjusted.append({
            "model": row["model"],
            "representation": row["representation"],
            "policy": "clip decoded normalized log-expression to [0, +infinity)",
            "n_samples": int(len(raw)),
            "raw_negative_fraction": float((raw < 0).mean()),
            "clip_changed_fraction": float((raw < 0).mean()),
            "postprocess_seconds": 0.0,
            "validation_W1_after_clip": w1(real, clipped),
            "independent_real_W1": w1(real, independent),
            "feature_spread_ratio_after_clip": spread(clipped) / spread(real),
            "zero_fraction_after_clip": float((clipped == 0).mean()),
        })
    result = {
        "scope": "Validation-only postprocessing check on frozen pilot samples.",
        "decision": "Use clip-to-zero for all subsequent expression-space evaluation and count its elapsed time. This is fixed by the non-negative support of log1p expression, not chosen for the smallest W1.",
        "rows": adjusted,
        "limitations": [
            "Clipping can create an artificial zero mass and cannot replace a distribution with appropriate support.",
            "Future generator comparisons must report both invalid raw fraction and postprocessed evaluation metrics.",
        ],
    }
    (OUT / "output_constraint.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
