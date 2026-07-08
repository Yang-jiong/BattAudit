from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def metric_gain(
    target_metric: float,
    control_metric: float,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Return absolute and relative gain over a shortcut/control baseline."""
    target = float(target_metric)
    control = float(control_metric)
    if higher_is_better:
        absolute = target - control
    else:
        absolute = control - target
    denom = abs(control) if abs(control) > 1e-12 else 1.0
    if higher_is_better:
        residual_opportunity = 1.0 - control if control < 1.0 else np.nan
    else:
        residual_opportunity = control if control > 1e-12 else np.nan
    normalized_residual_gain = absolute / residual_opportunity if residual_opportunity and np.isfinite(residual_opportunity) else np.nan
    return {
        "target_metric": target,
        "control_metric": control,
        "absolute_gain": float(absolute),
        "relative_gain": float(absolute / denom),
        "normalized_residual_gain": float(normalized_residual_gain),
    }


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap a confidence interval for the mean of repeated metrics."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("bootstrap_mean_ci requires at least one finite value.")
    if not 0 < ci < 1:
        raise ValueError("ci must be in (0, 1).")
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(draws, [alpha, 1.0 - alpha])
    return {
        "mean": float(np.mean(arr)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": float(arr.size),
    }


def bootstrap_gain_ci(
    target_values: Sequence[float],
    control_values: Sequence[float],
    *,
    paired: bool = False,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
    higher_is_better: bool = True,
) -> dict[str, float | str]:
    """Bootstrap a confidence interval for target-minus-control gain.

    When `paired=True`, target and control values must have the same length and
    are resampled as paired repeated runs/folds. Otherwise, each set is sampled
    independently. For lower-is-better metrics, the sign is flipped so positive
    gain still means the target improves over the control.
    """
    target = np.asarray(target_values, dtype=float)
    control = np.asarray(control_values, dtype=float)
    target = target[np.isfinite(target)]
    control = control[np.isfinite(control)]
    if target.size == 0 or control.size == 0:
        raise ValueError("bootstrap_gain_ci requires finite target and control values.")
    if not 0 < ci < 1:
        raise ValueError("ci must be in (0, 1).")
    rng = np.random.default_rng(seed)
    if paired:
        if target.size != control.size:
            raise ValueError("paired bootstrap requires target and control arrays with the same length.")
        idx = rng.choice(np.arange(target.size), size=(n_boot, target.size), replace=True)
        target_draws = target[idx].mean(axis=1)
        control_draws = control[idx].mean(axis=1)
        n_units = target.size
    else:
        target_idx = rng.choice(np.arange(target.size), size=(n_boot, target.size), replace=True)
        control_idx = rng.choice(np.arange(control.size), size=(n_boot, control.size), replace=True)
        target_draws = target[target_idx].mean(axis=1)
        control_draws = control[control_idx].mean(axis=1)
        n_units = min(target.size, control.size)
    gain_draws = target_draws - control_draws if higher_is_better else control_draws - target_draws
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(gain_draws, [alpha, 1.0 - alpha])
    mean_gain = float(
        np.mean(target) - np.mean(control) if higher_is_better else np.mean(control) - np.mean(target)
    )
    if lo > 0:
        sign = "positive_ci"
    elif hi < 0:
        sign = "negative_ci"
    else:
        sign = "overlaps_zero"
    return {
        "target_mean": float(np.mean(target)),
        "control_mean": float(np.mean(control)),
        "gain_mean": mean_gain,
        "gain_ci_low": float(lo),
        "gain_ci_high": float(hi),
        "prob_gain_positive": float(np.mean(gain_draws > 0)),
        "n_units": float(n_units),
        "sign": sign,
    }


def _group_index_buckets(groups: Sequence[object]) -> list[np.ndarray]:
    buckets: dict[object, list[int]] = {}
    for idx, group in enumerate(groups):
        key = "__nan_group__" if isinstance(group, float) and np.isnan(group) else group
        try:
            hash(key)
        except TypeError:
            key = repr(key)
        buckets.setdefault(key, []).append(idx)
    return [np.asarray(indices, dtype=int) for indices in buckets.values()]


def bootstrap_grouped_gain_ci(
    target_values: Sequence[float],
    control_values: Sequence[float],
    groups: Sequence[object],
    *,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
    higher_is_better: bool = True,
) -> dict[str, float | str]:
    """Cluster bootstrap gain by resampling whole groups.

    This is the preferred uncertainty primitive when rows are nested inside a
    higher-level unit such as vehicle, cell, patient, subject, or engine. The
    inputs should be scalar per-row/per-unit metric contributions, or repeated
    metric values indexed by the independent grouping unit. For non-additive
    metrics, use `bootstrap_grouped_metric_gain_ci` with a metric callback.
    """
    target = np.asarray(target_values, dtype=float)
    control = np.asarray(control_values, dtype=float)
    group_arr = np.asarray(groups, dtype=object)
    if target.size != control.size or target.size != group_arr.size:
        raise ValueError("target_values, control_values, and groups must have the same length.")
    if not 0 < ci < 1:
        raise ValueError("ci must be in (0, 1).")
    mask = np.isfinite(target) & np.isfinite(control)
    target = target[mask]
    control = control[mask]
    group_arr = group_arr[mask]
    if target.size == 0:
        raise ValueError("bootstrap_grouped_gain_ci requires at least one finite aligned row.")

    group_indices = _group_index_buckets(group_arr.tolist())
    if not group_indices:
        raise ValueError("bootstrap_grouped_gain_ci requires at least one group.")

    rng = np.random.default_rng(seed)
    n_groups = len(group_indices)
    gain_draws = np.empty(n_boot, dtype=float)
    for boot_idx in range(n_boot):
        sampled_groups = rng.integers(0, n_groups, size=n_groups)
        sampled_indices = np.concatenate([group_indices[group_idx] for group_idx in sampled_groups])
        target_mean = float(np.mean(target[sampled_indices]))
        control_mean = float(np.mean(control[sampled_indices]))
        gain_draws[boot_idx] = target_mean - control_mean if higher_is_better else control_mean - target_mean

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(gain_draws, [alpha, 1.0 - alpha])
    mean_gain = float(
        np.mean(target) - np.mean(control) if higher_is_better else np.mean(control) - np.mean(target)
    )
    if lo > 0:
        sign = "positive_ci"
    elif hi < 0:
        sign = "negative_ci"
    else:
        sign = "overlaps_zero"
    return {
        "target_mean": float(np.mean(target)),
        "control_mean": float(np.mean(control)),
        "gain_mean": mean_gain,
        "gain_ci_low": float(lo),
        "gain_ci_high": float(hi),
        "prob_gain_positive": float(np.mean(gain_draws > 0)),
        "n_rows": float(target.size),
        "n_groups": float(n_groups),
        "resampling_unit": "group",
        "sign": sign,
    }


def bootstrap_grouped_metric_gain_ci(
    y_true: Sequence[object],
    target_pred: Sequence[object],
    control_pred: Sequence[object],
    groups: Sequence[object],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
    higher_is_better: bool = True,
    skip_invalid_draws: bool = True,
) -> dict[str, float | str]:
    """Cluster bootstrap gain for arbitrary metrics by recomputing the metric.

    The metric function receives `(y_true_sample, prediction_sample)` and should
    return a scalar where larger is better unless `higher_is_better=False`.
    Invalid bootstrap draws, for example AUROC samples containing only one
    class, are skipped by default.
    """
    y_arr = np.asarray(y_true)
    target_arr = np.asarray(target_pred)
    control_arr = np.asarray(control_pred)
    group_arr = np.asarray(groups, dtype=object)
    if not (y_arr.size == target_arr.size == control_arr.size == group_arr.size):
        raise ValueError("y_true, target_pred, control_pred, and groups must have the same length.")
    if y_arr.size == 0:
        raise ValueError("bootstrap_grouped_metric_gain_ci requires at least one row.")
    if not 0 < ci < 1:
        raise ValueError("ci must be in (0, 1).")

    group_indices = _group_index_buckets(group_arr.tolist())
    if not group_indices:
        raise ValueError("bootstrap_grouped_metric_gain_ci requires at least one group.")

    target_metric = float(metric_fn(y_arr, target_arr))
    control_metric = float(metric_fn(y_arr, control_arr))
    if not np.isfinite(target_metric) or not np.isfinite(control_metric):
        raise ValueError("metric_fn must return finite values on the full input.")

    rng = np.random.default_rng(seed)
    n_groups = len(group_indices)
    gain_draws: list[float] = []
    for _ in range(n_boot):
        sampled_groups = rng.integers(0, n_groups, size=n_groups)
        sampled_indices = np.concatenate([group_indices[group_idx] for group_idx in sampled_groups])
        try:
            target_draw = float(metric_fn(y_arr[sampled_indices], target_arr[sampled_indices]))
            control_draw = float(metric_fn(y_arr[sampled_indices], control_arr[sampled_indices]))
        except ValueError:
            if skip_invalid_draws:
                continue
            raise
        if not np.isfinite(target_draw) or not np.isfinite(control_draw):
            if skip_invalid_draws:
                continue
            raise ValueError("metric_fn returned a non-finite value for a bootstrap draw.")
        gain_draws.append(target_draw - control_draw if higher_is_better else control_draw - target_draw)

    if not gain_draws:
        raise ValueError("no valid bootstrap draws were available for the grouped metric CI.")

    gain_arr = np.asarray(gain_draws, dtype=float)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(gain_arr, [alpha, 1.0 - alpha])
    mean_gain = target_metric - control_metric if higher_is_better else control_metric - target_metric
    if lo > 0:
        sign = "positive_ci"
    elif hi < 0:
        sign = "negative_ci"
    else:
        sign = "overlaps_zero"
    return {
        "target_metric": target_metric,
        "control_metric": control_metric,
        "gain_mean": float(mean_gain),
        "gain_ci_low": float(lo),
        "gain_ci_high": float(hi),
        "prob_gain_positive": float(np.mean(gain_arr > 0)),
        "n_rows": float(y_arr.size),
        "n_groups": float(n_groups),
        "n_valid_draws": float(gain_arr.size),
        "resampling_unit": "group",
        "sign": sign,
    }


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> dict[str, float | str]:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    if labels is None:
        labels = sorted(set(y_true_arr.tolist()) | set(y_pred_arr.tolist()))
    present = sorted(set(y_true_arr.tolist()))
    return {
        "n": float(len(y_true_arr)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision_macro": float(
            precision_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)),
        "present_macro_f1": float(
            f1_score(y_true_arr, y_pred_arr, labels=present, average="macro", zero_division=0)
        ),
        "present_labels": ",".join(str(x) for x in present),
    }


def binary_score_metrics(
    y_true: Sequence[int],
    score: Sequence[float],
    threshold: float | None = None,
) -> dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype=int)
    score_arr = np.asarray(score, dtype=float)
    if threshold is None:
        threshold = best_f1_threshold(y_true_arr, score_arr)
    pred = (score_arr >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_arr, pred, average="binary", zero_division=0
    )
    row = {
        "n": float(len(y_true_arr)),
        "n_positive": float(y_true_arr.sum()),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
    if len(np.unique(y_true_arr)) == 2:
        row["auroc"] = float(roc_auc_score(y_true_arr, score_arr))
        row["auprc"] = float(average_precision_score(y_true_arr, score_arr))
    else:
        row["auroc"] = float("nan")
        row["auprc"] = float("nan")
    return row


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    best_threshold = float(np.nanmedian(score))
    best_f1 = -1.0
    for threshold in np.unique(score):
        pred = (score >= threshold).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
        if float(f1) > best_f1:
            best_f1 = float(f1)
            best_threshold = float(threshold)
    return best_threshold


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return {
        "n": float(len(y_true_arr)),
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
    }
