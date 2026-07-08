# Contributing To BattAudit

BattAudit is currently a research reproducibility toolkit. Contributions should
keep the reusable package in `batt_audit/` separate from paper-specific scripts
in `code/`.

## Development Setup

```bash
python -m pip install -e ".[test]"
python code/run_battaudit_smoke_tests.py
bash examples/run_battaudit_demo.sh
```

On Windows, use:

```powershell
python -m pip install -e ".[test]"
python code\run_battaudit_smoke_tests.py
.\examples\run_battaudit_demo.ps1
```

## Scope Rules

- Put reusable audit primitives, CLI commands, and stable Python APIs under
  `batt_audit/`.
- Put dataset-specific paper reproduction scripts under `code/`.
- Keep controls explicit: metadata, structure, coarse statistics, target model,
  split protocol, aggregation rule, and gain-over-control should be reported
  separately.
- Avoid adding hidden dataset assumptions to reusable APIs.

## Before Opening A PR

Run:

```bash
python -m py_compile batt_audit/*.py code/run_battaudit_smoke_tests.py
python code/run_battaudit_smoke_tests.py
bash examples/run_battaudit_demo.sh
```

If you change paper-facing tables, also run the relevant builder scripts listed
in `REPRODUCTION_RUNBOOK.md`.
