# BattAudit Quickstart

BattAudit decomposes benchmark performance into the score available to simpler
controls and the predictive gain of the target model beyond those controls.
Controls include metadata, structure, group identity, and coarse statistics.

## Install

```bash
python -m pip install -e ".[test]"
```

## Run The Demo

```bash
bash examples/run_battaudit_demo.sh
```

Windows:

```powershell
.\examples\run_battaudit_demo.ps1
```

## Typical Workflow

1. Run sanity checks for fixed columns and label-group association.
2. Build a group-aware split if samples are nested inside vehicles, cells,
   engines, patients, batches, or subjects.
3. Run metadata or coarse-statistical controls.
   Include both low-capacity controls and stronger tabular controls such as
   `rf`, `extratrees`, or `hgbt` when judging `S_control^P`.
4. Aggregate weak segment scores to asset-level labels when labels are weak.
5. Report target model score, strongest fair control, gain over control,
   uncertainty, and control semantics.
6. When assets are nested inside vehicles, cells, patients, subjects, or
   engines, use grouped bootstrap so uncertainty respects the independent
   unit.

## Command Examples

```bash
batt-audit fixed-columns --input data.csv --output fixed.csv
batt-audit label-group --input data.csv --output association.csv --label label --group vehicle_id
batt-audit group-balanced-split --input data.csv --output split.csv --label label --group vehicle_id
batt-audit tabular-baseline --input data.csv --output control.csv --label label --task classification --model hgbt --split group --group vehicle_id
batt-audit gain --input comparison.csv --output gain.csv --target model_auroc --control control_auroc
batt-audit interpret-gain --input comparison.csv --output interpreted_gain.csv --target model_auroc --control control_auroc --control-features vehicle_id,protocol
batt-audit grouped-gain-ci --input per_asset_scores.csv --output grouped_gain_ci.csv --target model_score --control control_score --group vehicle_id
```

## Interpretation

A high control score is not proof that the target model is useless. It means
the benchmark report should attribute performance: what was available to the
control, what survives group-aware evaluation, and what the target model adds
beyond the strongest fair control. `interpret-gain` adds the missing semantics:
identity/group controls diagnose within-group interpolation, oracle/future
controls are leakage diagnostics only, and operational metadata may be
deployable but still needs explicit attribution.
