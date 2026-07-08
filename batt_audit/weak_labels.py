from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .metrics import binary_score_metrics


def aggregate_top_p(
    frame: pd.DataFrame,
    group_col: str,
    label_col: str,
    score_col: str,
    top_p: float,
) -> pd.DataFrame:
    """Aggregate weak segment scores into one group score by averaging top-p scores."""
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1].")
    rows = []
    for group, sub in frame.groupby(group_col, sort=True):
        scores = np.sort(sub[score_col].to_numpy(dtype=float))[::-1]
        n_top = max(1, int(math.ceil(len(scores) * top_p)))
        labels = sub[label_col].dropna().unique()
        if len(labels) != 1:
            raise ValueError(f"Group {group!r} has non-unique labels: {labels!r}")
        rows.append(
            {
                group_col: group,
                "label": int(labels[0]),
                "n_segments": int(len(scores)),
                "top_p": float(top_p),
                "score": float(np.mean(scores[:n_top])),
            }
        )
    return pd.DataFrame(rows)


def evaluate_vehicle_scores(
    frame: pd.DataFrame,
    label_col: str = "label",
    score_col: str = "score",
    threshold: float | None = None,
) -> dict[str, float]:
    return binary_score_metrics(frame[label_col].to_numpy(dtype=int), frame[score_col].to_numpy(float), threshold)


def evaluate_top_p_grid(
    scored_segments: pd.DataFrame,
    group_col: str,
    label_col: str,
    score_col: str,
    top_ps: Sequence[float],
    threshold: float | None = None,
) -> pd.DataFrame:
    rows = []
    for top_p in top_ps:
        grouped = aggregate_top_p(scored_segments, group_col, label_col, score_col, float(top_p))
        row = {"top_p": float(top_p)}
        row.update(evaluate_vehicle_scores(grouped, threshold=threshold))
        rows.append(row)
    return pd.DataFrame(rows)
