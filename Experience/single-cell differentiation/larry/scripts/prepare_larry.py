"""Prepare clone-disjoint early-to-late cell pairs from LARRY in-vitro data."""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "prepared"
MANIFEST = ROOT / "manifests" / "preparation.json"
SEED = 20261101
HVG_COUNT = 2_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_matrix(path: Path) -> sparse.csr_matrix:
    with gzip.open(path, "rb") as handle:
        return mmread(handle).tocsr().astype(np.float32)


def stratified_clone_split(clones: np.ndarray, labels: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split clone IDs.  Fall back to random if a rare fate cannot stratify."""
    try:
        train, holdout = train_test_split(clones, test_size=.30, random_state=SEED, stratify=labels)
        holdout_labels = [labels[np.flatnonzero(clones == clone)[0]] for clone in holdout]
        validation, test = train_test_split(holdout, test_size=.50, random_state=SEED, stratify=holdout_labels)
    except ValueError:
        train, holdout = train_test_split(clones, test_size=.30, random_state=SEED)
        validation, test = train_test_split(holdout, test_size=.50, random_state=SEED)
    return np.sort(train), np.sort(validation), np.sort(test)


def build_pairs(metadata: pd.DataFrame, clone_matrix: sparse.csr_matrix) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], dict[int, str]]:
    """Return one day-2 source for every mature day-6 target in each clone."""
    if clone_matrix.shape[0] != len(metadata):
        raise ValueError("Clone matrix and metadata have unequal cell counts")
    clone_rows = clone_matrix.tocsr()
    rng = np.random.default_rng(SEED)
    by_clone: dict[int, list[int]] = defaultdict(list)
    for cell, clone_ids in enumerate(np.split(clone_rows.indices, clone_rows.indptr[1:-1])):
        # Most cells have zero/one barcode; multiple barcodes are retained as
        # potential clone membership rather than silently choosing one.
        for clone in clone_ids:
            by_clone[int(clone)].append(cell)

    time = pd.to_numeric(metadata["Time point"], errors="raise").to_numpy()
    labels = metadata["Cell type annotation"].fillna("").astype(str).to_numpy()
    pairs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    dominant_target_label: dict[int, str] = {}
    for clone, cells in by_clone.items():
        cells = np.asarray(cells, dtype=np.int32)
        early = cells[(time[cells] == 2.0) & (labels[cells] == "Undifferentiated")]
        late = cells[(time[cells] == 6.0) & (labels[cells] != "Undifferentiated") & (labels[cells] != "")]
        if not len(early) or not len(late):
            continue
        # One source is sampled per target; targets therefore retain their
        # observed frequency and no Cartesian-product over-weighting occurs.
        source = rng.choice(early, size=len(late), replace=True).astype(np.int32)
        pairs[clone] = (source, late)
        dominant_target_label[clone] = Counter(labels[late]).most_common(1)[0][0]
    return pairs, dominant_target_label


def sparse_log1p(x: sparse.csr_matrix) -> sparse.csr_matrix:
    result = x.copy()
    result.data = np.log1p(result.data * 10_000).astype(np.float32)
    return result


def main() -> None:
    files = {
        "counts": DATA / "stateFate_inVitro_normed_counts.mtx.gz",
        "genes": DATA / "stateFate_inVitro_gene_names.txt.gz",
        "clones": DATA / "stateFate_inVitro_clone_matrix.mtx.gz",
        "metadata": DATA / "stateFate_inVitro_metadata.txt.gz",
    }
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing data files: {missing}")

    metadata = pd.read_csv(files["metadata"], sep="\t")
    genes = pd.read_csv(files["genes"], header=None).iloc[:, 0].astype(str).to_numpy()
    clone_matrix = read_matrix(files["clones"])
    pairs_by_clone, clone_label = build_pairs(metadata, clone_matrix)
    clones = np.asarray(sorted(pairs_by_clone), dtype=np.int32)
    clone_labels = [clone_label[int(clone)] for clone in clones]
    train_clone, validation_clone, test_clone = stratified_clone_split(clones, clone_labels)

    def concatenate_pair_arrays(selected_clones: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return tuple(np.concatenate([pairs_by_clone[int(clone)][position] for clone in selected_clones]).astype(np.int32) for position in (0, 1))

    source_train, target_train = concatenate_pair_arrays(train_clone)
    source_validation, target_validation = concatenate_pair_arrays(validation_clone)
    source_test, target_test = concatenate_pair_arrays(test_clone)
    train_cells = np.unique(np.concatenate((source_train, target_train)))

    # The official matrix is per-cell L1-normalized.  Select HVGs only from
    # training cells after conventional scale-to-10k + log1p transformation.
    x_sparse = read_matrix(files["counts"])
    if x_sparse.shape != (len(metadata), len(genes)):
        raise ValueError(f"Expression shape {x_sparse.shape} does not match metadata/genes")
    train_log = sparse_log1p(x_sparse[train_cells])
    mean = np.asarray(train_log.mean(axis=0)).ravel()
    second = np.asarray(train_log.multiply(train_log).mean(axis=0)).ravel()
    variance = second - np.square(mean)
    selected = np.sort(np.argpartition(variance, -HVG_COUNT)[-HVG_COUNT:])

    x = sparse_log1p(x_sparse[:, selected]).toarray().astype(np.float32)
    feature_mean = x[train_cells].mean(axis=0).astype(np.float32)
    feature_scale = np.maximum(x[train_cells].std(axis=0), 1e-6).astype(np.float32)
    pca = PCA(n_components=.90, svd_solver="full", random_state=SEED).fit(x[train_cells])
    pcs = pca.transform(x).astype(np.float32)
    pca_scale = np.maximum(pcs[train_cells].std(axis=0), 1e-6).astype(np.float32)

    target_labels = metadata["Cell type annotation"].fillna("").astype(str).to_numpy()
    label_names, label_code = np.unique(target_labels, return_inverse=True)
    if any(label == "" for label in label_names):
        raise ValueError("Pairs contain a missing target label")
    label_map = {name: index for index, name in enumerate(label_names)}
    for targets in (target_train, target_validation, target_test):
        if not np.all(target_labels[targets] != "Undifferentiated"):
            raise ValueError("A target pair is not mature")

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "prepared_larry.npz",
        x=x, pcs=pcs, genes=genes[selected].astype("U"),
        feature_mean=feature_mean, feature_scale=feature_scale,
        pca_mean=pca.mean_.astype(np.float32), pca_components=pca.components_.astype(np.float32), pca_scale=pca_scale,
        source_train=source_train, target_train=target_train,
        source_validation=source_validation, target_validation=target_validation,
        source_test=source_test, target_test=target_test,
        target_label_code=label_code, target_label_names=label_names.astype("U"),
        time_point=metadata["Time point"].astype(str).to_numpy(dtype="U"),
        clone_train=train_clone, clone_validation=validation_clone, clone_test=test_clone,
    )
    pair_counts = {name: int(len(value)) for name, value in {
        "train": target_train, "validation": target_validation, "test": target_test
    }.items()}
    manifest = {
        "dataset": "Weinreb et al. 2020 LARRY mouse hematopoiesis in-vitro",
        "sources": {
            "data_readme": "https://github.com/AllonKleinLab/paper-data/tree/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation",
            "paper": "https://pmc.ncbi.nlm.nih.gov/articles/PMC7608074/",
        },
        "sha256": {name: sha256(path) for name, path in files.items()},
        "matrix_shape": [int(x_sparse.shape[0]), int(x_sparse.shape[1])],
        "pair_definition": "day-2 Undifferentiated source and day-6 mature target that share an observed LARRY clone; one randomly chosen day-2 source per target",
        "clone_disjoint_split": {"seed": SEED, "train": int(len(train_clone)), "validation": int(len(validation_clone)), "test": int(len(test_clone))},
        "pair_counts": pair_counts,
        "target_cell_types": {name: int((target_labels[target_train] == name).sum()) for name in label_names if name not in ("", "Undifferentiated")},
        "preprocessing": {"official_input": "per-cell L1-normalized UMI matrix", "log_transform": "scale by 10000 then log1p", "HVG": HVG_COUNT, "fit_cells": "train source and target cells only"},
        "pca90": {"components": int(pcs.shape[1]), "cumulative_explained_variance": float(pca.explained_variance_ratio_.sum())},
        "notes": ["Clone linkage relates a measured day-2 cell to later clonal relatives, not the same physical cell measured twice.", "Cell-level pairs remain within clone-disjoint partitions to avoid lineage leakage."],
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
