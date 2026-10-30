"""Prepare raw 10x PBMC3k data without Scanpy-dependent preprocessing.

The output is deliberately small and explicit: all fitted statistics use only
the training cells.  This creates the same kind of AnnData input that
``scanpy.datasets.pbmc3k()`` supplies, while keeping every transformation in
the experiment manifest.
"""
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmread
from sklearn.decomposition import PCA


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "pbmc3k_filtered_gene_bc_matrices.tar.gz"
PREPARED = ROOT / "data" / "prepared_pbmc3k.npz"
MANIFEST = ROOT / "manifests" / "preparation.json"
SOURCE = (
    "https://cf.10xgenomics.com/samples/cell-exp/1.1.0/pbmc3k/"
    "pbmc3k_filtered_gene_bc_matrices.tar.gz"
)
SPLIT_SEED = 20261030


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_member(archive: tarfile.TarFile, suffix: str) -> bytes:
    matches = [member for member in archive.getmembers() if member.name.endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {suffix}, found {[m.name for m in matches]}")
    handle = archive.extractfile(matches[0])
    if handle is None:
        raise RuntimeError(f"Could not read {matches[0].name}")
    return handle.read()


def unique_symbols(symbols: np.ndarray) -> np.ndarray:
    """Keep a stable unique name for duplicate gene symbols."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for symbol in symbols.astype(str):
        count = seen.get(symbol, 0)
        result.append(symbol if count == 0 else f"{symbol}-{count}")
        seen[symbol] = count + 1
    return np.asarray(result, dtype=str)


def main() -> None:
    if not ARCHIVE.exists():
        raise FileNotFoundError(f"Missing {ARCHIVE}; download the official 10x archive first.")
    started = time.perf_counter()
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        # The 10x Matrix Market file is genes × cells.  After transpose,
        # explicitly restore CSR so ``indptr`` indexes cells for QC below.
        counts = mmread(io.BytesIO(read_member(archive, "/matrix.mtx"))).tocsr().T.tocsr()
        gene_rows = np.loadtxt(io.BytesIO(read_member(archive, "/genes.tsv")), dtype=str, delimiter="\t")
        barcodes = np.loadtxt(io.BytesIO(read_member(archive, "/barcodes.tsv")), dtype=str)
    if gene_rows.ndim != 2 or gene_rows.shape[1] < 2:
        raise RuntimeError("genes.tsv did not contain gene ID and symbol columns")
    gene_ids, gene_symbols = gene_rows[:, 0], unique_symbols(gene_rows[:, 1])
    if counts.shape != (len(barcodes), len(gene_symbols)):
        raise RuntimeError(f"Matrix shape {counts.shape} disagrees with metadata")

    # The commonly used PBMC3k tutorial thresholds.  No train/test labels or
    # PCA information participate in QC.
    totals = np.asarray(counts.sum(axis=1)).ravel()
    detected = np.diff(counts.indptr)
    mt = np.char.startswith(gene_symbols.astype(str), "MT-")
    mt_totals = np.asarray(counts[:, mt].sum(axis=1)).ravel()
    pct_mt = 100 * mt_totals / np.maximum(totals, 1)
    cell_keep = (detected >= 200) & (detected < 2500) & (pct_mt < 5)
    counts = counts[cell_keep]
    barcodes = barcodes[cell_keep]
    totals, detected, pct_mt = totals[cell_keep], detected[cell_keep], pct_mt[cell_keep]
    gene_keep = np.asarray((counts > 0).sum(axis=0)).ravel() >= 3
    counts = counts[:, gene_keep].tocsr()
    gene_ids, gene_symbols = gene_ids[gene_keep], gene_symbols[gene_keep]

    # Normalized log-expression is the common space in which output quality is
    # measured.  It is never fitted with validation/test information.
    retained_totals = np.asarray(counts.sum(axis=1)).ravel()
    normalized = counts.multiply((10_000 / retained_totals)[:, None])
    log_expression = np.log1p(normalized.toarray()).astype("float32")

    rng = np.random.default_rng(SPLIT_SEED)
    permutation = rng.permutation(len(barcodes))
    n_train = int(round(.70 * len(permutation)))
    n_validation = int(round(.15 * len(permutation)))
    train = np.sort(permutation[:n_train])
    validation = np.sort(permutation[n_train:n_train + n_validation])
    test = np.sort(permutation[n_train + n_validation:])
    if len(set(train) & set(validation) | set(train) & set(test) | set(validation) & set(test)):
        raise AssertionError("Splits overlap")

    # This is a transparent train-only variance selection, not Scanpy's flavor
    # specific HVG implementation.  It avoids selecting genes with holdout data.
    n_hvg = min(2_000, log_expression.shape[1])
    train_variance = log_expression[train].var(axis=0)
    hvg = np.sort(np.argpartition(train_variance, -n_hvg)[-n_hvg:])
    x = log_expression[:, hvg]
    feature_mean = x[train].mean(axis=0).astype("float32")
    feature_scale = np.maximum(x[train].std(axis=0), 1e-6).astype("float32")

    # PCA's 90% rule is applied before per-gene z-scoring, as in the usual
    # log-expression PCA convention.  Its coordinates are z-scored later only
    # for stable neural-network optimization.
    pca_started = time.perf_counter()
    pca = PCA(n_components=.90, svd_solver="full", random_state=SPLIT_SEED).fit(x[train])
    pcs = pca.transform(x).astype("float32")
    pca_scale = np.maximum(pcs[train].std(axis=0), 1e-6).astype("float32")
    pca_seconds = time.perf_counter() - pca_started

    PREPARED.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PREPARED,
        x=x,
        pcs=pcs,
        train=train,
        validation=validation,
        test=test,
        barcodes=barcodes,
        gene_ids=gene_ids[hvg],
        gene_symbols=gene_symbols[hvg],
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        pca_mean=pca.mean_.astype("float32"),
        pca_components=pca.components_.astype("float32"),
        pca_scale=pca_scale,
    )
    report = {
        "dataset": "10x Genomics PBMC3k filtered gene-count matrix (hg19)",
        "source": SOURCE,
        "archive_sha256": sha256(ARCHIVE),
        "raw_shape_cells_by_genes": [2700, 32738],
        "qc": {
            "cell_rules": "detected genes >= 200, detected genes < 2500, mitochondrial count percent < 5",
            "gene_rule": "detected in at least 3 retained cells",
            "cells_after_qc": int(len(barcodes)),
            "genes_after_qc": int(len(gene_symbols)),
            "median_counts_after_qc": float(np.median(retained_totals)),
            "median_detected_genes_after_qc": float(np.median(detected)),
            "median_pct_mito_after_qc": float(np.median(pct_mt)),
        },
        "preprocessing": {
            "normalization": "library size 10000 then log1p",
            "base_representation": "top 2000 training-cell variances in normalized log-expression",
            "hvg_method": "plain training log-expression variance; not scanpy flavor-specific HVG",
            "model_input_standardization": "training per-gene mean and standard deviation",
        },
        "split": {
            "seed": SPLIT_SEED,
            "method": "random cell split; PBMC3k archive lacks trusted cell-type labels",
            "counts": {"train": int(len(train)), "validation": int(len(validation)), "test": int(len(test))},
        },
        "pca90": {
            "fit_split": "training only",
            "input": "centered, non-z-scored normalized log-expression of selected genes",
            "n_components": int(pcs.shape[1]),
            "cumulative_explained_variance": float(pca.explained_variance_ratio_.sum()),
            "fit_transform_seconds": pca_seconds,
        },
        "total_preparation_seconds": time.perf_counter() - started,
        "limitations": [
            "The public PBMC3k archive does not include authoritative cell-type labels.",
            "KMeans/UMAP clusters are visual descriptions and are not used as biological ground truth.",
            "This is a random cell split, not a donor-level generalization test.",
        ],
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
