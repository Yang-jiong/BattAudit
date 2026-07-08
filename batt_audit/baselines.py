from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from .metrics import classification_metrics, regression_metrics


@dataclass(frozen=True)
class BaselineSpec:
    task: str
    model: str = "rf"
    split: str = "random"
    test_size: float = 0.25
    seed: int = 42


def infer_feature_columns(
    frame: pd.DataFrame,
    label_col: str,
    exclude_cols: Sequence[str] | None = None,
) -> list[str]:
    exclude = {label_col}
    if exclude_cols:
        exclude.update(exclude_cols)
    return [c for c in frame.columns if c not in exclude]


def make_preprocessor(frame: pd.DataFrame, feature_cols: Sequence[str]) -> ColumnTransformer:
    numeric_cols = [
        c for c in feature_cols if pd.api.types.is_numeric_dtype(frame[c]) or pd.api.types.is_bool_dtype(frame[c])
    ]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers, sparse_threshold=0.0)


def make_model(task: str, model: str, seed: int):
    model_key = model.lower()
    if task == "classification":
        if model_key == "rf":
            return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        if model_key in {"extratrees", "et"}:
            return ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        if model_key in {"hgbt", "gbdt"}:
            return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=0.01, random_state=seed)
        if model_key == "logreg":
            return LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)
    if task == "regression":
        if model_key == "rf":
            return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        if model_key in {"extratrees", "et"}:
            return ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        if model_key in {"hgbt", "gbdt"}:
            return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, l2_regularization=0.01, random_state=seed)
        if model_key == "ridge":
            return Ridge(alpha=1.0)
    raise ValueError(f"Unsupported task/model combination: task={task!r}, model={model!r}")


def split_indices(
    labels: Sequence[object],
    spec: BaselineSpec,
    groups: Sequence[object] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    idx = np.arange(len(y))
    if spec.split == "group":
        if groups is None:
            raise ValueError("group split requires group values")
        splitter = GroupShuffleSplit(n_splits=1, test_size=spec.test_size, random_state=spec.seed)
        return next(splitter.split(idx, y, np.asarray(groups)))
    if spec.split == "stratified":
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=spec.test_size, random_state=spec.seed)
        return next(splitter.split(idx, y))
    if spec.split == "random":
        return train_test_split(idx, test_size=spec.test_size, random_state=spec.seed)
    raise ValueError(f"Unknown split: {spec.split}")


def run_tabular_baseline(
    frame: pd.DataFrame,
    label_col: str,
    feature_cols: Sequence[str],
    spec: BaselineSpec,
    group_col: str | None = None,
) -> dict[str, float | str]:
    clean = frame.dropna(subset=[label_col]).reset_index(drop=True)
    if clean.empty:
        raise ValueError("No labeled rows after dropping missing labels")
    if not feature_cols:
        raise ValueError(
            "No feature columns were selected. Pass --features or adjust --exclude so at least one feature remains."
        )
    groups = clean[group_col] if group_col else None
    train_idx, test_idx = split_indices(clean[label_col], spec, groups)
    model = Pipeline(
        [
            ("preprocess", make_preprocessor(clean, feature_cols)),
            ("model", make_model(spec.task, spec.model, spec.seed)),
        ]
    )
    x_train = clean.iloc[train_idx][list(feature_cols)]
    y_train = clean.iloc[train_idx][label_col]
    x_test = clean.iloc[test_idx][list(feature_cols)]
    y_test = clean.iloc[test_idx][label_col]
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    if spec.task == "classification":
        metrics = classification_metrics(y_test, pred)
    elif spec.task == "regression":
        metrics = regression_metrics(y_test, pred)
    else:
        raise ValueError(f"Unsupported task: {spec.task}")
    metrics.update(
        {
            "task": spec.task,
            "model": spec.model,
            "split": spec.split,
            "seed": float(spec.seed),
            "test_size": float(spec.test_size),
            "n_features": float(len(feature_cols)),
            "n_train": float(len(train_idx)),
            "n_test": float(len(test_idx)),
            "group_col": group_col or "",
        }
    )
    return metrics


def run_residualized_regression(
    frame: pd.DataFrame,
    label_col: str,
    target_feature_cols: Sequence[str],
    control_feature_cols: Sequence[str],
    spec: BaselineSpec,
    *,
    control_model: str = "ridge",
    group_col: str | None = None,
) -> dict[str, float | str]:
    """Evaluate target features after subtracting a shortcut/control predictor.

    The control model is fit on the training split using metadata/control
    features. The target model is then trained to predict the residual target
    left by that control. This is a diagnostic mitigation: it asks whether the
    candidate signal explains variation beyond the selected shortcut controls.
    """
    if spec.task != "regression":
        raise ValueError("Residualized evaluation currently supports regression only.")
    clean = frame.dropna(subset=[label_col]).reset_index(drop=True)
    if clean.empty:
        raise ValueError("No labeled rows after dropping missing labels")
    if not target_feature_cols:
        raise ValueError("No target feature columns were selected.")
    if not control_feature_cols:
        raise ValueError("No control feature columns were selected.")

    groups = clean[group_col] if group_col else None
    train_idx, test_idx = split_indices(clean[label_col], spec, groups)
    train = clean.iloc[train_idx]
    test = clean.iloc[test_idx]

    control_pipe = Pipeline(
        [
            ("preprocess", make_preprocessor(clean, control_feature_cols)),
            ("model", make_model("regression", control_model, spec.seed)),
        ]
    )
    target_pipe = Pipeline(
        [
            ("preprocess", make_preprocessor(clean, target_feature_cols)),
            ("model", make_model("regression", spec.model, spec.seed)),
        ]
    )
    target_only_pipe = Pipeline(
        [
            ("preprocess", make_preprocessor(clean, target_feature_cols)),
            ("model", make_model("regression", spec.model, spec.seed)),
        ]
    )

    y_train = train[label_col].astype(float)
    y_test = test[label_col].astype(float)
    control_pipe.fit(train[list(control_feature_cols)], y_train)
    control_train = control_pipe.predict(train[list(control_feature_cols)])
    control_test = control_pipe.predict(test[list(control_feature_cols)])

    residual_train = y_train.to_numpy(dtype=float) - np.asarray(control_train, dtype=float)
    residual_test = y_test.to_numpy(dtype=float) - np.asarray(control_test, dtype=float)
    target_pipe.fit(train[list(target_feature_cols)], residual_train)
    residual_pred = target_pipe.predict(test[list(target_feature_cols)])
    combined_pred = np.asarray(control_test, dtype=float) + np.asarray(residual_pred, dtype=float)

    target_only_pipe.fit(train[list(target_feature_cols)], y_train)
    target_only_pred = target_only_pipe.predict(test[list(target_feature_cols)])

    control_metrics = regression_metrics(y_test, control_test)
    target_only_metrics = regression_metrics(y_test, target_only_pred)
    residual_metrics = regression_metrics(residual_test, residual_pred)
    combined_metrics = regression_metrics(y_test, combined_pred)
    return {
        "task": "residualized_regression",
        "model": spec.model,
        "control_model": control_model,
        "split": spec.split,
        "seed": float(spec.seed),
        "test_size": float(spec.test_size),
        "n_target_features": float(len(target_feature_cols)),
        "n_control_features": float(len(control_feature_cols)),
        "n_train": float(len(train_idx)),
        "n_test": float(len(test_idx)),
        "group_col": group_col or "",
        "control_r2": control_metrics["r2"],
        "control_mae": control_metrics["mae"],
        "control_rmse": control_metrics["rmse"],
        "target_only_r2": target_only_metrics["r2"],
        "target_only_mae": target_only_metrics["mae"],
        "target_only_rmse": target_only_metrics["rmse"],
        "residual_r2": residual_metrics["r2"],
        "residual_mae": residual_metrics["mae"],
        "residual_rmse": residual_metrics["rmse"],
        "combined_r2": combined_metrics["r2"],
        "combined_mae": combined_metrics["mae"],
        "combined_rmse": combined_metrics["rmse"],
        "gain_combined_vs_control_r2": float(combined_metrics["r2"] - control_metrics["r2"]),
        "gain_target_only_vs_control_r2": float(target_only_metrics["r2"] - control_metrics["r2"]),
    }
