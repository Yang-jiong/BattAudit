from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score


def group_overlap_report(train_groups: Sequence[object], test_groups: Sequence[object]) -> dict[str, float]:
    train = set(train_groups)
    test = set(test_groups)
    overlap = train & test
    return {
        "n_train_groups": float(len(train)),
        "n_test_groups": float(len(test)),
        "n_overlap_groups": float(len(overlap)),
        "overlap_fraction_test": float(len(overlap) / max(len(test), 1)),
    }


def label_group_association(labels: Sequence[object], groups: Sequence[object]) -> dict[str, float]:
    labels_arr = np.asarray(labels)
    groups_arr = np.asarray(groups)
    tab = pd.crosstab(groups_arr, labels_arr)
    purity = tab.max(axis=1) / tab.sum(axis=1)
    return {
        "n_groups": float(tab.shape[0]),
        "n_labels": float(tab.shape[1]),
        "mean_group_label_purity": float(purity.mean()),
        "max_group_label_purity": float(purity.max()),
        "normalized_mutual_info": float(normalized_mutual_info_score(groups_arr, labels_arr)),
    }


def fixed_column_report(frame: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.DataFrame:
    if columns is None:
        columns = list(frame.columns)
    rows = []
    for col in columns:
        s = frame[col]
        rows.append(
            {
                "column": col,
                "n": int(s.shape[0]),
                "n_missing": int(s.isna().sum()),
                "n_unique": int(s.nunique(dropna=True)),
                "is_constant": bool(s.nunique(dropna=True) <= 1),
            }
        )
    return pd.DataFrame(rows)
