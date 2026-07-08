# BattAudit API Reference

This is a compact reference for the reusable public API. Dataset-specific paper
scripts live in `code/` and are not treated as stable package API.

## Metrics

- `metric_gain(target_metric, control_metric, higher_is_better=True)`
- `bootstrap_mean_ci(values, n_boot=10000, ci=0.95, seed=42)`
- `bootstrap_gain_ci(target_values, control_values, paired=False, ...)`
- `bootstrap_grouped_gain_ci(target_values, control_values, groups, ...)`
- `bootstrap_grouped_metric_gain_ci(y_true, target_pred, control_pred, groups, metric_fn, ...)`
- `classification_metrics(y_true, y_pred, labels=None)`
- `binary_score_metrics(y_true, score, threshold=None)`
- `regression_metrics(y_true, y_pred)`

Use grouped bootstrap functions when rows are nested inside vehicles, cells,
patients, subjects, engines, or other dependent units. They resample whole
groups rather than treating repeated rows as independent. The scalar
`bootstrap_grouped_gain_ci` is appropriate when each row already contains a
metric contribution or repeated score. `bootstrap_grouped_metric_gain_ci`
recomputes an arbitrary metric such as accuracy, macro-F1, or R2 inside each
group-resampled draw.

## Control Semantics And Gain Interpretation

- `classify_control_role(control, declared_role=None)`
- `interpret_gain(target_metric, control_metric, gain_ci_low=None, gain_ci_high=None, ...)`
- `audit_interpretation_row(target_metric, control_metric, control=None, declared_role=None, ...)`

BattAudit classifies controls into explicit semantic roles:
`oracle_or_future`, `identity_or_group`, `protocol_context`,
`operational_metadata`, `structure_only`, `coarse_signal_summary`,
`target_signal`, or `unspecified`. This is not an automatic ethical or causal
judgement. It standardizes the report so readers can distinguish future/oracle
leakage diagnostics, deployability-dependent context variables, and fair
coarse-statistical lower bounds.

`interpret_gain` separates point gain, uncertainty status, and practical
magnitude. For example, a positive CI with a very small absolute gain is
reported as `positive_but_small`, while an interval crossing zero is reported
as `inconclusive_gain`.

## Weak Labels

- `aggregate_top_p(frame, group_col, label_col, score_col, top_p)`
- `evaluate_vehicle_scores(frame, label_col="label", score_col="score")`
- `evaluate_top_p_grid(scored_segments, group_col, label_col, score_col, top_ps)`

Weak-label metrics should be computed after group/asset aggregation when labels
are assigned at vehicle, cell, patient, or asset level.

## Splits And Sanity Checks

- `group_balanced_split_table(frame, label_col, group_col, test_size=0.25, seed=42)`
- `group_shuffle_indices(labels, groups, test_size=0.25, seed=42, n_splits=5)`
- `group_kfold_indices(labels, groups, n_splits=5)`
- `stratified_shuffle_indices(labels, test_size=0.2, seed=42)`
- `fixed_column_report(frame, columns=None)`
- `label_group_association(labels, groups)`
- `group_overlap_report(train_groups, test_groups)`

## Baselines

- `BaselineSpec(task, model="rf", split="random", test_size=0.25, seed=42)`
- `infer_feature_columns(frame, label_col, exclude_cols=None)`
- `run_tabular_baseline(frame, label_col, feature_cols, spec, group_col=None)`
- `run_residualized_regression(frame, label_col, target_feature_cols, control_feature_cols, spec, ...)`

Tabular baselines are controls, not replacement domain models.
Supported reference models are `rf`, `extratrees`, `hgbt`, `logreg`, and
`ridge` where appropriate for the task. Use `extratrees`/`hgbt` as stronger
adversarial tabular controls when testing whether the declared control suite
has been made artificially weak.

## Representation Probes

- `infer_embedding_columns(frame, prefix="emb_", exclude=None)`
- `run_metadata_probe(frame, target_col, embedding_cols, task="classification", group_col=None, ...)`

Use probes to test whether learned features encode metadata, group, or
shortcut-relevant variables. Decodability is diagnostic evidence, not causal
proof of prediction reliance.

## Validation Helpers

- `read_csv_checked(path, required_columns=(), context="input")`
- `require_columns(frame, columns, context="input")`
- `require_nonempty(frame, context="input")`
- `require_probability(value, name="--test-size")`
- `require_positive_int(value, name="...")`

These helpers provide clearer user-facing CLI and notebook errors.

## BatteryML Adapters

BatteryML support is intentionally adapter-like:

- `batteryml-metadata`
- `batteryml-split-audit`
- `batteryml-split-map`
- `batteryml-rul-baseline`

These commands help reproduce the paper controls, but they are not a full
replacement for the BatteryML project.
