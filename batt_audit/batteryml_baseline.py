from __future__ import annotations

from pathlib import Path

import pandas as pd

from .baselines import BaselineSpec, infer_feature_columns, run_tabular_baseline


DEFAULT_EXCLUDE = {
    "path",
    "file_name",
    "cell_id",
    "description",
    "reference",
    "rul_eol80_cycle",
    "rul_eol80_crossing_cycle_number",
    "rul_eol80_found_eol",
    "split",
    "splitter",
}

STATIC_METADATA_FEATURES = {
    "source_dataset",
    "form_factor",
    "anode_material",
    "cathode_material",
    "electrolyte_material",
    "nominal_capacity_in_Ah",
    "depth_of_charge",
    "depth_of_discharge",
    "already_spent_cycles",
    "max_voltage_limit_in_V",
    "min_voltage_limit_in_V",
    "max_current_limit_in_A",
    "min_current_limit_in_A",
}


def run_batteryml_rul_metadata_baseline(
    metadata_csv: str | Path,
    split_csv: str | Path,
    output_csv: str | Path,
    *,
    label_col: str = "rul_eol80_cycle",
    model: str = "rf",
    seeds: list[int] | None = None,
    exclude: list[str] | None = None,
    feature_mode: str = "fair_early",
) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_csv)
    split_map = pd.read_csv(split_csv)
    frame = metadata.merge(split_map, on="cell_id", how="inner")
    frame = frame[frame["split"].isin(["train", "test"])].copy()
    frame = frame.dropna(subset=[label_col]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No rows remain after merging split map and dropping missing RUL labels.")
    train_rows = int((frame["split"] == "train").sum())
    test_rows = int((frame["split"] == "test").sum())
    if train_rows == 0 or test_rows == 0:
        out = pd.DataFrame(
            [
                {
                    "task": "batteryml_rul_metadata_regression",
                    "model": model,
                    "split": "batteryml_fixed",
                    "seed": float(seed),
                    "feature_mode": mode,
                    "n_features": float("nan"),
                    "n_train": float(train_rows),
                    "n_test": float(test_rows),
                    "label_col": label_col,
                    "status": "skipped_empty_split",
                }
                for mode in (["fair_early", "oracle_full"] if feature_mode == "both" else [feature_mode])
                for seed in (seeds or [42])
            ]
        )
        out.to_csv(output_csv, index=False)
        return out

    exclude_cols = set(DEFAULT_EXCLUDE)
    if exclude:
        exclude_cols.update(exclude)
    seeds = seeds or [42]
    rows = []
    modes = ["fair_early", "oracle_full"] if feature_mode == "both" else [feature_mode]
    for mode in modes:
        feature_cols = select_batteryml_feature_columns(frame, label_col, mode, list(exclude_cols))
        for seed in seeds:
            spec = BaselineSpec(task="regression", model=model, split="random", seed=seed)
            # Use the BatteryML split exactly by running the baseline on a
            # train/test mask instead of resampling. This keeps the same model
            # and preprocessing code path while preserving the official split.
            rows.append(_run_fixed_split_regression(frame, label_col, feature_cols, spec, mode))
    out = pd.DataFrame(rows)
    out.to_csv(output_csv, index=False)
    return out


def select_batteryml_feature_columns(
    frame: pd.DataFrame,
    label_col: str,
    feature_mode: str,
    exclude_cols: list[str] | None = None,
) -> list[str]:
    if feature_mode not in {"fair_early", "oracle_full"}:
        raise ValueError("feature_mode must be one of: fair_early, oracle_full, both")

    candidates = infer_feature_columns(frame, label_col, exclude_cols or [])
    if feature_mode == "fair_early":
        candidates = [col for col in candidates if _is_fair_early_feature(col)]
    feature_cols = [col for col in candidates if not frame[col].isna().all()]
    if not feature_cols:
        raise ValueError(
            f"No BatteryML feature columns selected for feature_mode={feature_mode!r}. "
            "Check metadata extraction or pass a less restrictive mode."
        )
    return feature_cols


def _is_fair_early_feature(col: str) -> bool:
    if col in STATIC_METADATA_FEATURES:
        return True
    if col.startswith("early100_"):
        return True
    if col.startswith("charge_") and not col.startswith("charge_capacity_last"):
        return True
    if col.startswith("discharge_") and not col.startswith("discharge_capacity_last"):
        return True
    return False


def _run_fixed_split_regression(
    frame: pd.DataFrame,
    label_col: str,
    feature_cols: list[str],
    spec: BaselineSpec,
    feature_mode: str,
) -> dict[str, float | str]:
    train = frame[frame["split"] == "train"].copy()
    test = frame[frame["split"] == "test"].copy()
    if train.empty or test.empty:
        raise ValueError("Fixed split requires non-empty train and test rows.")
    # Reuse the public baseline helper by constructing an index split through
    # deterministic group labels. The helper's split code is intentionally not
    # used here because BatteryML already defines the split.
    from sklearn.pipeline import Pipeline

    from .baselines import make_model, make_preprocessor
    from .metrics import regression_metrics

    pipe = Pipeline(
        [
            ("preprocess", make_preprocessor(frame, feature_cols)),
            ("model", make_model(spec.task, spec.model, spec.seed)),
        ]
    )
    pipe.fit(train[feature_cols], train[label_col])
    pred = pipe.predict(test[feature_cols])
    metrics = regression_metrics(test[label_col], pred)
    metrics.update(
        {
            "task": "batteryml_rul_metadata_regression",
            "model": spec.model,
            "split": "batteryml_fixed",
            "seed": float(spec.seed),
            "feature_mode": feature_mode,
            "n_features": float(len(feature_cols)),
            "n_train": float(len(train)),
            "n_test": float(len(test)),
            "label_col": label_col,
        }
    )
    return metrics
