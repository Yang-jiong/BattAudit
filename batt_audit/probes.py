from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def infer_embedding_columns(
    frame: pd.DataFrame,
    prefix: str = "emb_",
    exclude: Sequence[str] | None = None,
) -> list[str]:
    excluded = {"label", "group", "split"}
    if exclude:
        excluded.update(str(x) for x in exclude)
    cols = [c for c in frame.columns if str(c).startswith(prefix)]
    cols = [c for c in cols if c not in excluded]
    if not cols:
        numeric = [
            c
            for c in frame.columns
            if pd.api.types.is_numeric_dtype(frame[c]) and c not in excluded
        ]
        cols = numeric
    return cols


def run_metadata_probe(
    frame: pd.DataFrame,
    target_col: str,
    embedding_cols: Sequence[str],
    *,
    task: str = "classification",
    group_col: str | None = None,
    test_size: float = 0.25,
    seed: int = 42,
) -> dict[str, float | str]:
    """Probe whether embeddings encode metadata, group, or shortcut variables."""
    clean = frame.dropna(subset=[target_col]).reset_index(drop=True)
    embedding_cols = [c for c in embedding_cols if c != target_col and c in clean.columns]
    if not embedding_cols:
        raise ValueError("At least one embedding column is required.")
    if clean.empty:
        raise ValueError("No rows remain after dropping missing target values.")

    x = clean[list(embedding_cols)]
    y = clean[target_col]
    train_idx, test_idx = _split_probe(clean, y, group_col, test_size, seed, task)

    if task == "classification":
        model = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)
    elif task == "regression":
        model = Ridge(alpha=1.0)
    else:
        raise ValueError("task must be classification or regression")
    pipe = Pipeline(
        [
            ("prep", _embedding_preprocessor(clean, embedding_cols)),
            ("model", model),
        ]
    )
    pipe.fit(x.iloc[train_idx], y.iloc[train_idx])
    pred = pipe.predict(x.iloc[test_idx])
    out: dict[str, float | str] = {
        "target_col": target_col,
        "task": task,
        "split": "group" if group_col else "stratified_or_random",
        "group_col": group_col or "",
        "seed": float(seed),
        "n_features": float(len(embedding_cols)),
        "n_train": float(len(train_idx)),
        "n_test": float(len(test_idx)),
    }
    if task == "classification":
        y_test = y.iloc[test_idx]
        out["accuracy"] = float(accuracy_score(y_test, pred))
        unique = pd.unique(y_test)
        if len(unique) == 2 and hasattr(pipe[-1], "predict_proba"):
            score = pipe.predict_proba(x.iloc[test_idx])[:, 1]
            out["auroc"] = float(roc_auc_score(y_test, score))
        else:
            out["auroc"] = float("nan")
        out["majority_accuracy"] = float(y_test.value_counts(normalize=True).max())
    else:
        out["r2"] = float(r2_score(y.iloc[test_idx].astype(float), pred))
    return out


def _embedding_preprocessor(frame: pd.DataFrame, cols: Sequence[str]) -> ColumnTransformer:
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(frame[c])]
    categorical = [c for c in cols if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers)


def _split_probe(
    frame: pd.DataFrame,
    y: pd.Series,
    group_col: str | None,
    test_size: float,
    seed: int,
    task: str,
) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(frame))
    if group_col:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(splitter.split(idx, y, frame[group_col].to_numpy()))
    if task == "classification" and y.nunique(dropna=True) > 1 and y.value_counts().min() >= 2:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(splitter.split(idx, y))
    return train_test_split(idx, test_size=test_size, random_state=seed)
