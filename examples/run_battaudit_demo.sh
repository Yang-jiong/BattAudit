#!/usr/bin/env bash
set -euo pipefail

python -m batt_audit.cli fixed-columns \
  --input examples/vehicle_features_demo.csv \
  --output examples/demo_fixed_columns.csv

python -m batt_audit.cli label-group \
  --input examples/vehicle_features_demo.csv \
  --output examples/demo_label_group.csv \
  --label label \
  --group vehicle_id

python -m batt_audit.cli group-balanced-split \
  --input examples/vehicle_features_demo.csv \
  --output examples/demo_group_balanced_split.csv \
  --label label \
  --group vehicle_id \
  --test-size 0.25 \
  --seed 42

python -m batt_audit.cli tabular-baseline \
  --input examples/vehicle_features_demo.csv \
  --output examples/demo_tabular_baseline.csv \
  --label label \
  --task classification \
  --model rf \
  --split group \
  --group vehicle_id \
  --exclude raw_voltage_path,timestamp_step_s \
  --seeds 1 2

python -m batt_audit.cli gain \
  --input examples/demo_gain_input.csv \
  --output examples/demo_gain.csv \
  --target model_auroc \
  --control shortcut_auroc \
  --keep dataset split method

python -m batt_audit.cli interpret-gain \
  --input examples/demo_gain_input.csv \
  --output examples/demo_interpreted_gain.csv \
  --target model_auroc \
  --control shortcut_auroc \
  --control-features vehicle_id,protocol \
  --keep dataset split method

python -m batt_audit.cli report \
  --input examples/demo_interpreted_gain.csv \
  --output examples/demo_report.md \
  --title "BattAudit Demo Report" \
  --note "Toy data only; use this to verify the CLI wiring."
