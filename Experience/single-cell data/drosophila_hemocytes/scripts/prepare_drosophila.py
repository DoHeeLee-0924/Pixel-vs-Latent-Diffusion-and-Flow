"""Prepare the exact cell set displayed by FlyRNAi project 26.

GEO supplies raw count values and basic metadata.  The public portal API
supplies the authors' integrated PM/CC/LM annotation, experimental condition,
and t-SNE coordinate for the very same cell IDs.  Counts and labels are joined
only by cell ID; every mismatch is an error.
"""
import csv
import gzip
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
COUNTS = DATA / "GSE146596_counts.csv.gz"
METADATA = DATA / "GSE146596_metadata.csv.gz"
PORTAL = DATA / "project26_summary.json"
PREPARED = DATA / "prepared_drosophila_hemocytes.npz"
MANIFEST = ROOT / "manifests" / "preparation.json"
SPLIT_SEED = 20261030


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_header() -> tuple[list[str], np.ndarray]:
    with gzip.open(COUNTS, "rt", newline="") as handle:
        header = next(csv.reader(handle))
    cells = np.asarray(header[1:], dtype=str)
    if len(cells) != len(set(cells)):
        raise ValueError("Duplicate cell IDs in GEO count header")
    return header, cells


def stream_variances(cells: np.ndarray, train_mask: np.ndarray, library_size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute training log-expression variance one gene row at a time."""
    n_train = int(train_mask.sum())
    sums: list[float] = []
    squares: list[float] = []
    genes: list[str] = []
    scale = 10_000 / library_size
    with gzip.open(COUNTS, "rt") as handle:
        next(handle)
        for line_number, line in enumerate(handle, start=2):
            raw_gene, raw_values = line.rstrip("\n").split(",", 1)
            values = np.fromstring(raw_values, sep=",", dtype=np.float32)
            if len(values) != len(cells):
                raise ValueError(f"Count row {line_number} has {len(values)} values, expected {len(cells)}")
            logged = np.log1p(values * scale)
            train_values = logged[train_mask]
            genes.append(raw_gene.strip('"'))
            sums.append(float(train_values.sum(dtype=np.float64)))
            squares.append(float(np.square(train_values, dtype=np.float64).sum(dtype=np.float64)))
    total, square_total = np.asarray(sums), np.asarray(squares)
    variance = square_total / n_train - np.square(total / n_train)
    return np.asarray(genes, dtype=str), variance


def load_selected_expression(cells: np.ndarray, selected_indices: np.ndarray, library_size: np.ndarray) -> np.ndarray:
    selected_position = {int(gene_index): position for position, gene_index in enumerate(selected_indices)}
    x = np.empty((len(cells), len(selected_indices)), dtype=np.float32)
    scale = 10_000 / library_size
    with gzip.open(COUNTS, "rt") as handle:
        next(handle)
        for gene_index, line in enumerate(handle):
            position = selected_position.get(gene_index)
            if position is None:
                continue
            _, raw_values = line.rstrip("\n").split(",", 1)
            values = np.fromstring(raw_values, sep=",", dtype=np.float32)
            if len(values) != len(cells):
                raise ValueError(f"Selected row {gene_index} has wrong cell count")
            x[:, position] = np.log1p(values * scale)
    return x


def main() -> None:
    missing = [path for path in (COUNTS, METADATA, PORTAL) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required source files: {missing}")
    started = time.perf_counter()
    _, cells = read_header()
    metadata = pd.read_csv(METADATA).set_index("cell")
    if set(cells) != set(metadata.index):
        raise ValueError("GEO count and metadata cell IDs differ")
    metadata = metadata.loc[cells]
    portal_rows = json.loads(PORTAL.read_text())["chart_data"]
    portal = pd.DataFrame(portal_rows).drop_duplicates("sequence_name").set_index("sequence_name")
    if len(portal) != len(portal_rows) or set(cells) != set(portal.index):
        raise ValueError("Portal sequence names do not exactly match GEO cells")
    portal = portal.loc[cells]
    geo_to_portal_condition = {"UNinjured": "Unwounded", "injured": "Wounded", "WASP96hr": "Wasp infested 24 hr"}
    mapped_condition = metadata["Condition"].map(geo_to_portal_condition)
    if mapped_condition.isna().any() or not np.array_equal(portal["sample_id"].to_numpy(str), mapped_condition.to_numpy(str)):
        raise ValueError("GEO condition and portal condition disagree")

    cluster = portal["group_public_name"].to_numpy(str)
    condition = portal["sample_id"].to_numpy(str)
    # Stratification maintains every official cluster × condition population.
    # A stratum needs at least 7 cells to leave one cell in each 15% split after
    # integer rounding. Rarer observed states remain train-only and are named
    # in the manifest rather than being silently discarded.
    strata = np.char.add(np.char.add(cluster, "|"), condition)
    stratum_names, stratum_counts = np.unique(strata, return_counts=True)
    rare_strata = stratum_names[stratum_counts < 7]
    rare_indices = np.flatnonzero(np.isin(strata, rare_strata))
    eligible = np.flatnonzero(~np.isin(strata, rare_strata))
    train, holdout = train_test_split(eligible, test_size=.30, random_state=SPLIT_SEED, stratify=strata[eligible])
    validation, test = train_test_split(holdout, test_size=.50, random_state=SPLIT_SEED, stratify=strata[holdout])
    train = np.concatenate((train, rare_indices))
    train, validation, test = np.sort(train), np.sort(validation), np.sort(test)
    if set(train) & set(validation) or set(train) & set(test) or set(validation) & set(test):
        raise AssertionError("split overlap")
    train_mask = np.zeros(len(cells), dtype=bool)
    train_mask[train] = True
    library_size = metadata["nCount_RNA"].to_numpy(dtype=np.float32)

    variance_started = time.perf_counter()
    genes, variance = stream_variances(cells, train_mask, library_size)
    n_hvg = min(2_000, len(genes))
    selected = np.sort(np.argpartition(variance, -n_hvg)[-n_hvg:])
    x = load_selected_expression(cells, selected, library_size)
    feature_mean = x[train].mean(axis=0).astype(np.float32)
    feature_scale = np.maximum(x[train].std(axis=0), 1e-6).astype(np.float32)

    pca_started = time.perf_counter()
    pca = PCA(n_components=.90, svd_solver="full", random_state=SPLIT_SEED).fit(x[train])
    pcs = pca.transform(x).astype(np.float32)
    pca_scale = np.maximum(pcs[train].std(axis=0), 1e-6).astype(np.float32)
    class_condition = np.char.add(np.char.add(cluster, "|"), condition)
    class_condition_names, class_condition_code = np.unique(class_condition, return_inverse=True)
    cluster_names, cluster_code = np.unique(cluster, return_inverse=True)
    condition_names, condition_code = np.unique(condition, return_inverse=True)

    PREPARED.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PREPARED,
        x=x, pcs=pcs, train=train, validation=validation, test=test,
        cells=cells, genes=genes[selected],
        cluster=cluster, cluster_code=cluster_code, cluster_names=cluster_names,
        condition=condition, condition_code=condition_code, condition_names=condition_names,
        class_condition=class_condition, class_condition_code=class_condition_code, class_condition_names=class_condition_names,
        technology=metadata["Technology"].to_numpy(str), library=metadata["LibraryID"].to_numpy(str),
        portal_tsne=portal[["coord_1", "coord_2"]].to_numpy(dtype=np.float32), portal_color=portal["color"].to_numpy(str),
        feature_mean=feature_mean, feature_scale=feature_scale,
        pca_mean=pca.mean_.astype(np.float32), pca_components=pca.components_.astype(np.float32), pca_scale=pca_scale,
    )
    cell_condition_counts = {
        condition_name: {cluster_name: int(((condition == condition_name) & (cluster == cluster_name)).sum()) for cluster_name in cluster_names}
        for condition_name in condition_names
    }
    report = {
        "dataset": "Drosophila hemocytes, FlyRNAi project 26 / GEO GSE146596",
        "sources": {
            "counts": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146596/suppl/GSE146596_counts.csv.gz",
            "metadata": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146596/suppl/GSE146596_metadata.csv.gz",
            "portal_annotation_api": "https://www.flyrnai.org/tools/rna_seq_base/web/showProject/26/ajax_get_summary_data_vega/0/all",
            "paper": "https://elifesciences.org/articles/54818",
        },
        "sha256": {path.name: sha256(path) for path in (COUNTS, METADATA, PORTAL)},
        "cells": int(len(cells)), "genes_in_GEO_count_matrix": int(len(genes)),
        "official_portal_clusters": {name: int((cluster == name).sum()) for name in cluster_names},
        "conditions": {name: int((condition == name).sum()) for name in condition_names},
        "cluster_by_condition": cell_condition_counts,
        "split": {"seed": SPLIT_SEED, "method": "stratified by official portal cluster × condition; strata with fewer than 7 cells are train-only", "counts": {"train": int(len(train)), "validation": int(len(validation)), "test": int(len(test))}, "rare_cluster_condition_train_only": {name: int(count) for name, count in zip(stratum_names, stratum_counts) if name in rare_strata}},
        "preprocessing": {"input": "GEO raw UMI counts; library-size 10000 then log1p", "base_representation": "top 2000 train-only log-expression variances", "feature_selection": "plain training log-expression variance, not a reuse of the paper's integrated embedding"},
        "pca90": {"fit_split": "training only", "input": "centered, non-z-scored normalized log expression", "n_components": int(pcs.shape[1]), "cumulative_explained_variance": float(pca.explained_variance_ratio_.sum()), "fit_seconds": time.perf_counter() - pca_started},
        "timing": {"variance_selection_and_matrix_load_seconds": time.perf_counter() - variance_started, "total_seconds": time.perf_counter() - started},
        "limitations": ["The portal t-SNE uses authors' Harmony integration; it is retained as a reference visualization, not a generator input or primary metric.", "The split is cell-level and stratified, therefore it does not establish donor/replicate generalization.", "Official PM/CC/LM labels are used as fixed observed annotations; they are not recomputed from test cells."],
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
