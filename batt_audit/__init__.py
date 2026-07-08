"""Utilities for auditing shortcut and confounding risks in battery benchmarks."""

from .baselines import BaselineSpec, infer_feature_columns, run_residualized_regression, run_tabular_baseline
from .metrics import (
    binary_score_metrics,
    bootstrap_gain_ci,
    bootstrap_grouped_gain_ci,
    bootstrap_grouped_metric_gain_ci,
    bootstrap_mean_ci,
    classification_metrics,
    metric_gain,
    regression_metrics,
)
from .interpretation import audit_interpretation_row, classify_control_role, interpret_gain
from .probes import infer_embedding_columns, run_metadata_probe
from .sanity import fixed_column_report, group_overlap_report, label_group_association
from .splits import group_balanced_split_table, group_kfold_indices, group_shuffle_indices, stratified_shuffle_indices
from .validation import read_csv_checked, require_columns, require_nonempty, require_positive_int, require_probability
from .weak_labels import aggregate_top_p, evaluate_vehicle_scores

__version__ = "0.1.0"

__all__ = [
    "aggregate_top_p",
    "BaselineSpec",
    "binary_score_metrics",
    "bootstrap_gain_ci",
    "bootstrap_grouped_gain_ci",
    "bootstrap_grouped_metric_gain_ci",
    "bootstrap_mean_ci",
    "classification_metrics",
    "evaluate_vehicle_scores",
    "fixed_column_report",
    "group_kfold_indices",
    "group_balanced_split_table",
    "group_overlap_report",
    "group_shuffle_indices",
    "infer_embedding_columns",
    "audit_interpretation_row",
    "classify_control_role",
    "label_group_association",
    "interpret_gain",
    "metric_gain",
    "regression_metrics",
    "read_csv_checked",
    "require_columns",
    "require_nonempty",
    "require_positive_int",
    "require_probability",
    "infer_feature_columns",
    "run_tabular_baseline",
    "run_residualized_regression",
    "run_metadata_probe",
    "stratified_shuffle_indices",
]
