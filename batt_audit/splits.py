from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedShuffleSplit


def stratified_shuffle_indices(
    labels: Sequence[int],
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    labels_arr = np.asarray(labels)
    idx = np.arange(len(labels_arr))
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(splitter.split(idx, labels_arr))


def group_shuffle_indices(
    labels: Sequence[int] | Sequence[float],
    groups: Sequence[object],
    test_size: float = 0.25,
    seed: int = 42,
    n_splits: int = 5,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    labels_arr = np.asarray(labels)
    groups_arr = np.asarray(groups)
    idx = np.arange(len(labels_arr))
    splitter = GroupShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    yield from splitter.split(idx, labels_arr, groups_arr)


def group_kfold_indices(
    labels: Sequence[int] | Sequence[float],
    groups: Sequence[object],
    n_splits: int = 5,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    labels_arr = np.asarray(labels)
    groups_arr = np.asarray(groups)
    idx = np.arange(len(labels_arr))
    splitter = GroupKFold(n_splits=n_splits)
    yield from splitter.split(idx, labels_arr, groups_arr)


def group_balanced_split_table(
    frame: pd.DataFrame,
    label_col: str,
    group_col: str,
    *,
    test_size: float = 0.25,
    seed: int = 42,
    max_candidates: int = 2000,
) -> pd.DataFrame:
    """Assign whole groups to train/test while balancing label distributions.

    This is a lightweight split-construction diagnostic for weak-label asset
    benchmarks. It searches random group assignments and keeps the candidate
    whose test fraction and label distribution best match the requested split.
    """
    if label_col not in frame.columns:
        raise ValueError(f"Missing label column: {label_col}")
    if group_col not in frame.columns:
        raise ValueError(f"Missing group column: {group_col}")
    clean = frame.dropna(subset=[label_col, group_col]).copy()
    if clean.empty:
        raise ValueError("No rows remain after dropping missing label/group values.")

    group_label = clean.groupby(group_col)[label_col].agg(lambda x: x.value_counts().idxmax())
    groups = group_label.index.to_numpy()
    labels = group_label.to_numpy()
    if len(groups) < 2:
        raise ValueError("At least two groups are required.")

    rng = np.random.default_rng(seed)
    unique_labels = sorted(pd.unique(labels).tolist())
    overall = _label_distribution(labels, unique_labels)
    n_test = max(1, min(len(groups) - 1, int(round(len(groups) * test_size))))
    best_score = float("inf")
    best_test: set[object] | None = None
    for _ in range(max_candidates):
        test_idx = set(rng.choice(len(groups), size=n_test, replace=False).tolist())
        test_labels = labels[list(test_idx)]
        train_labels = labels[[i for i in range(len(groups)) if i not in test_idx]]
        test_dist = _label_distribution(test_labels, unique_labels)
        train_dist = _label_distribution(train_labels, unique_labels)
        score = (
            abs(len(test_idx) / len(groups) - test_size)
            + float(np.abs(test_dist - overall).sum())
            + 0.5 * float(np.abs(train_dist - overall).sum())
        )
        if score < best_score:
            best_score = score
            best_test = {groups[i] for i in test_idx}

    assert best_test is not None
    out = frame[[group_col]].copy()
    out["split"] = np.where(out[group_col].isin(best_test), "test", "train")
    out["splitter"] = "group_balanced_search"
    return out


def _label_distribution(labels: np.ndarray, unique_labels: list[object]) -> np.ndarray:
    if len(labels) == 0:
        return np.zeros(len(unique_labels), dtype=float)
    counts = pd.Series(labels).value_counts()
    values = np.array([counts.get(label, 0) for label in unique_labels], dtype=float)
    return values / max(values.sum(), 1.0)
