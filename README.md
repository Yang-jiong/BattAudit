# BattAudit

BattAudit is a lightweight audit toolkit for **group-structured time-series
benchmarks**. It helps benchmark authors and reviewers report not only a target
model score, but also the strongest fair non-target-signal control score and
the model gain over that control.

The package is not battery-only. Battery health is an important motivating
case, and the repository includes BatteryML adapters, but the core utilities
are general: they apply to datasets with repeated measurements nested inside
vehicles, cells, engines, patients, subjects, batches, or other groups.

## What BattAudit Checks

BattAudit supports the main primitives used in benchmark score decomposition:

- fixed-column and label/group sanity checks;
- group-aware and group-balanced split construction;
- metadata, structure-only, and coarse-statistical tabular controls;
- stronger adversarial tabular controls such as ExtraTrees and histogram
  gradient boosting;
- weak-label segment-to-asset aggregation;
- model gain over the strongest fair control;
- ordinary and grouped bootstrap uncertainty;
- control-semantics labels for interpreting what a control is using;
- representation probes for testing whether embeddings encode metadata or
  group identity;
- residualized regression diagnostics;
- optional BatteryML metadata, split-map, and RUL-control adapters.

The intended report is:

```text
target score = strongest prespecified fair control score + gain over control
```

This is a predictive score-decomposition protocol, not a causal attribution
method. A high control score does not mean the target model is useless; it means
the benchmark claim should clearly separate what was already available to
metadata/coarse controls from what the target model adds.

## Installation

From a local checkout:

```bash
python -m pip install -e ".[test]"
```

Then check the command-line interface:

```bash
batt-audit --help
```

or, without installation:

```bash
python -m batt_audit.cli --help
```

## Minimal Demo

The repository includes a tiny synthetic demo under `examples/`. It checks the
package wiring only; it is not scientific evidence.

Windows:

```powershell
.\examples\run_battaudit_demo.ps1
```

Linux/macOS:

```bash
bash examples/run_battaudit_demo.sh
```

The demo runs fixed-column checks, label-group association, group-balanced
split construction, a tabular control, gain-over-control calculation,
control-semantics interpretation, and a short Markdown audit report.

## Typical Workflow

1. Run fixed-column and label/group sanity checks.
2. Choose a group-aware split when rows are nested inside assets, subjects,
   patients, engines, or batches.
3. Train a suite of fair controls: dummy/linear controls plus stronger tabular
   controls such as `rf`, `extratrees`, or `hgbt`.
4. Aggregate weak segment-level predictions to the asset level when labels are
   asset-level.
5. Report the target score, the strongest fair control score, gain, uncertainty,
   and control semantics.
6. Use grouped bootstrap whenever the independent unit is a group rather than a
   row.

## Command Examples

```bash
batt-audit fixed-columns \
  --input data.csv \
  --output fixed_columns.csv

batt-audit label-group \
  --input data.csv \
  --output label_group.csv \
  --label label \
  --group vehicle_id

batt-audit group-balanced-split \
  --input data.csv \
  --output split.csv \
  --label label \
  --group vehicle_id

batt-audit tabular-baseline \
  --input data.csv \
  --output control.csv \
  --label label \
  --task classification \
  --model hgbt \
  --split group \
  --group vehicle_id

batt-audit gain \
  --input comparison.csv \
  --output gain.csv \
  --target model_auroc \
  --control control_auroc

batt-audit interpret-gain \
  --input comparison.csv \
  --output interpreted_gain.csv \
  --target model_auroc \
  --control control_auroc \
  --control-features vehicle_id,protocol

batt-audit grouped-gain-ci \
  --input per_asset_scores.csv \
  --output grouped_gain_ci.csv \
  --target model_score \
  --control control_score \
  --group vehicle_id
```

## Python API

```python
from batt_audit import metric_gain, bootstrap_grouped_gain_ci

gain = metric_gain(target_metric=0.86, control_metric=0.78)

ci = bootstrap_grouped_gain_ci(
    target_values=[0.8, 0.82, 0.7, 0.72],
    control_values=[0.6, 0.62, 0.55, 0.57],
    groups=["asset_a", "asset_a", "asset_b", "asset_b"],
)
```

See `docs/quickstart.md` and `docs/api_reference.md` for the compact public API
reference.

## BatteryML Support

BatteryML support is adapter-like and optional. The main commands are:

- `batteryml-metadata`
- `batteryml-split-audit`
- `batteryml-split-map`
- `batteryml-rul-baseline`

`fair_early` features use static metadata/protocol fields plus early-cycle
summaries. `oracle_full` features use full-life summaries and should be treated
as leakage diagnostics rather than deployable early-prediction controls.

## Tests

Run the smoke tests with:

```bash
python code/run_battaudit_smoke_tests.py
```

The test suite covers metrics, grouped bootstrap, weak-label aggregation,
group-balanced splits, sanity checks, tabular controls, representation probes,
BatteryML feature-mode selection, and CLI outputs.

## Repository Scope

This repository contains the reusable audit package, documentation, synthetic
examples, and lightweight tests. It intentionally does not include large raw
datasets, private experiment logs, manuscript drafts, or generated slide/report
artifacts.

## License

MIT License.
