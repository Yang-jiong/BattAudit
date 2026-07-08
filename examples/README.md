# BattAudit Demo

This directory contains a tiny toy vehicle-feature table for checking that the
BattAudit command line works end to end. The data are synthetic and should not
be used as scientific evidence.

Run from the repository root:

```powershell
.\examples\run_battaudit_demo.ps1
```

On Linux/macOS:

```bash
bash examples/run_battaudit_demo.sh
```

The demo runs fixed-column checks, label-group association, group-balanced
split construction, a tabular metadata/coarse-stat baseline, gain-over-control
calculation, control-semantics interpretation, and a short Markdown report.
