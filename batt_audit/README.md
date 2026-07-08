# BattAudit Package

`batt_audit` contains the reusable implementation behind the BattAudit command
line tools. The package is designed for group-structured time-series benchmark
audits, including but not limited to battery-health data.

Core modules:

- `metrics.py`: metric gain, ordinary bootstrap, and grouped bootstrap.
- `splits.py`: group-aware and group-balanced split helpers.
- `sanity.py`: fixed-column checks and label/group association diagnostics.
- `baselines.py`: metadata/coarse-statistical tabular controls.
- `weak_labels.py`: segment-to-asset aggregation for weak labels.
- `interpretation.py`: control-semantics and gain interpretation.
- `probes.py`: representation/metadata probe utilities.
- `batteryml_*.py`: optional BatteryML adapters and RUL controls.
- `cli.py`: command-line interface.

The public documentation lives in the repository-level `README.md`,
`docs/quickstart.md`, and `docs/api_reference.md`.
