from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .batteryml_adapter import batteryml_metadata_table
from .batteryml_baseline import run_batteryml_rul_metadata_baseline
from .batteryml_split_audit import (
    batteryml_metadata_with_source,
    metadata_distribution_audit,
    split_map_for_metadata,
    split_config_audit,
)
from .baselines import (
    BaselineSpec,
    infer_feature_columns,
    run_residualized_regression,
    run_tabular_baseline,
)
from .interpretation import audit_interpretation_row
from .metrics import bootstrap_grouped_gain_ci, metric_gain
from .probes import infer_embedding_columns, run_metadata_probe
from .report import write_audit_report
from .sanity import fixed_column_report, label_group_association
from .splits import group_balanced_split_table
from .validation import read_csv_checked, require_columns, require_probability


def cmd_fixed_columns(args: argparse.Namespace) -> None:
    df = read_csv_checked(args.input)
    columns = args.columns.split(",") if args.columns else None
    if columns:
        require_columns(df, columns, context=str(args.input))
    out = fixed_column_report(df, columns)
    out.to_csv(args.output, index=False)


def cmd_label_group(args: argparse.Namespace) -> None:
    df = read_csv_checked(args.input, required_columns=[args.label, args.group])
    row = label_group_association(df[args.label], df[args.group])
    out = pd.DataFrame([row])
    out.to_csv(args.output, index=False)


def cmd_report(args: argparse.Namespace) -> None:
    df = read_csv_checked(args.input)
    notes = []
    if args.note:
        notes = [x.strip() for x in args.note.split("|") if x.strip()]
    write_audit_report(args.output, args.title, df, notes)


def cmd_tabular_baseline(args: argparse.Namespace) -> None:
    required = [args.label] + ([args.group] if args.group else [])
    df = read_csv_checked(args.input, required_columns=required)
    require_probability(args.test_size, name="--test-size")
    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    feature_cols = [x.strip() for x in args.features.split(",") if x.strip()]
    if feature_cols:
        require_columns(df, feature_cols, context=str(args.input))
    if not feature_cols:
        feature_cols = infer_feature_columns(df, args.label, exclude + ([args.group] if args.group else []))
    rows = []
    for seed in args.seeds:
        spec = BaselineSpec(
            task=args.task,
            model=args.model,
            split=args.split,
            test_size=args.test_size,
            seed=seed,
        )
        rows.append(run_tabular_baseline(df, args.label, feature_cols, spec, args.group or None))
    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)


def _csv_list(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def cmd_residualized_regression(args: argparse.Namespace) -> None:
    required = [args.label] + ([args.group] if args.group else [])
    df = read_csv_checked(args.input, required_columns=required)
    require_probability(args.test_size, name="--test-size")
    target_features = _csv_list(args.target_features)
    control_features = _csv_list(args.control_features)
    require_columns(df, target_features + control_features, context=str(args.input))
    rows = []
    for seed in args.seeds:
        spec = BaselineSpec(
            task="regression",
            model=args.model,
            split=args.split,
            test_size=args.test_size,
            seed=seed,
        )
        rows.append(
            run_residualized_regression(
                df,
                args.label,
                target_features,
                control_features,
                spec,
                control_model=args.control_model,
                group_col=args.group or None,
            )
        )
    pd.DataFrame(rows).to_csv(args.output, index=False)


def cmd_group_balanced_split(args: argparse.Namespace) -> None:
    df = read_csv_checked(args.input, required_columns=[args.label, args.group])
    require_probability(args.test_size, name="--test-size")
    out = group_balanced_split_table(
        df,
        args.label,
        args.group,
        test_size=args.test_size,
        seed=args.seed,
        max_candidates=args.max_candidates,
    )
    out.to_csv(args.output, index=False)


def cmd_gain(args: argparse.Namespace) -> None:
    df = read_csv_checked(args.input, required_columns=[args.target, args.control])
    rows = []
    for _, row in df.iterrows():
        out = metric_gain(row[args.target], row[args.control], not args.lower_is_better)
        keep = {col: row[col] for col in args.keep if col in df.columns}
        keep.update(out)
        rows.append(keep)
    pd.DataFrame(rows).to_csv(args.output, index=False)


def cmd_grouped_gain_ci(args: argparse.Namespace) -> None:
    df = read_csv_checked(args.input, required_columns=[args.target, args.control, args.group])
    row = bootstrap_grouped_gain_ci(
        df[args.target],
        df[args.control],
        df[args.group],
        n_boot=args.n_boot,
        ci=args.ci,
        seed=args.seed,
        higher_is_better=not args.lower_is_better,
    )
    keep = {col: df[col].iloc[0] for col in args.keep if col in df.columns and len(df) > 0}
    keep.update(row)
    pd.DataFrame([keep]).to_csv(args.output, index=False)


def cmd_interpret_gain(args: argparse.Namespace) -> None:
    df = read_csv_checked(args.input, required_columns=[args.target, args.control])
    rows = []
    for _, row in df.iterrows():
        control_value: str | list[str] | None = None
        if args.control_name_col and args.control_name_col in df.columns:
            control_value = str(row[args.control_name_col])
        elif args.control_features:
            control_value = _csv_list(args.control_features)

        declared_role = None
        if args.role_col and args.role_col in df.columns:
            declared_role = str(row[args.role_col])
        elif args.role:
            declared_role = args.role

        ci_low = float(row[args.ci_low]) if args.ci_low and args.ci_low in df.columns else None
        ci_high = float(row[args.ci_high]) if args.ci_high and args.ci_high in df.columns else None
        keep = {col: row[col] for col in args.keep if col in df.columns}
        keep.update(
            audit_interpretation_row(
                row[args.target],
                row[args.control],
                control=control_value,
                declared_role=declared_role,
                gain_ci_low=ci_low,
                gain_ci_high=ci_high,
                higher_is_better=not args.lower_is_better,
                minimal_effect_size=args.minimal_effect_size,
            )
        )
        rows.append(keep)
    pd.DataFrame(rows).to_csv(args.output, index=False)


def cmd_probe(args: argparse.Namespace) -> None:
    required = [args.target] + ([args.group] if args.group else [])
    df = read_csv_checked(args.input, required_columns=required)
    require_probability(args.test_size, name="--test-size")
    exclude = _csv_list(args.exclude)
    if args.features:
        feature_cols = _csv_list(args.features)
        require_columns(df, feature_cols, context=str(args.input))
    else:
        feature_cols = infer_embedding_columns(
            df,
            prefix=args.embedding_prefix,
            exclude=exclude + [args.target, args.group],
        )
    rows = []
    for seed in args.seeds:
        rows.append(
            run_metadata_probe(
                df,
                args.target,
                feature_cols,
                task=args.task,
                group_col=args.group or None,
                test_size=args.test_size,
                seed=seed,
            )
        )
    out = pd.DataFrame(rows)
    out.insert(0, "features", ",".join(feature_cols))
    out.to_csv(args.output, index=False)


def cmd_batteryml_metadata(args: argparse.Namespace) -> None:
    out = batteryml_metadata_table(args.input)
    out.to_csv(args.output, index=False)


def cmd_batteryml_split_audit(args: argparse.Namespace) -> None:
    config_paths = []
    for item in args.config:
        if item.is_dir():
            config_paths.extend(sorted(item.rglob("*.yaml")))
        else:
            config_paths.append(item)
    split_rows = split_config_audit(config_paths)
    split_rows.to_csv(args.output, index=False)
    if args.metadata_input and args.distribution_output:
        metadata = batteryml_metadata_with_source(args.metadata_input)
        if args.split_csv:
            split_map = pd.read_csv(args.split_csv)
            metadata = metadata.merge(split_map, on=args.merge_key, how="left")
        if args.split_col not in metadata.columns:
            raise ValueError(
                f"Distribution audit requires column {args.split_col!r}. "
                "Pass --split-csv or include the column in metadata."
            )
        dist = metadata_distribution_audit(metadata, args.split_col)
        dist.to_csv(args.distribution_output, index=False)


def cmd_batteryml_split_map(args: argparse.Namespace) -> None:
    metadata = read_csv_checked(args.metadata, required_columns=["cell_id"])
    out = split_map_for_metadata(metadata, args.splitter)
    out.to_csv(args.output, index=False)


def cmd_batteryml_rul_baseline(args: argparse.Namespace) -> None:
    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    run_batteryml_rul_metadata_baseline(
        args.metadata,
        args.split_csv,
        args.output,
        label_col=args.label,
        model=args.model,
        seeds=args.seeds,
        exclude=exclude,
        feature_mode=args.feature_mode,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="batt-audit")
    sub = parser.add_subparsers(dest="command", required=True)

    fixed = sub.add_parser("fixed-columns", help="Report constant/fixed columns in a CSV file.")
    fixed.add_argument("--input", type=Path, required=True)
    fixed.add_argument("--output", type=Path, required=True)
    fixed.add_argument("--columns", default="", help="Optional comma-separated subset of columns.")
    fixed.set_defaults(func=cmd_fixed_columns)

    assoc = sub.add_parser("label-group", help="Report label-group association in a CSV file.")
    assoc.add_argument("--input", type=Path, required=True)
    assoc.add_argument("--output", type=Path, required=True)
    assoc.add_argument("--label", required=True)
    assoc.add_argument("--group", required=True)
    assoc.set_defaults(func=cmd_label_group)

    report = sub.add_parser("report", help="Write a simple Markdown audit report from a CSV evidence table.")
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--title", default="BattAudit Report")
    report.add_argument("--note", default="", help="Optional notes separated by '|'.")
    report.set_defaults(func=cmd_report)

    baseline = sub.add_parser("tabular-baseline", help="Run a metadata/coarse-stat tabular control baseline.")
    baseline.add_argument("--input", type=Path, required=True)
    baseline.add_argument("--output", type=Path, required=True)
    baseline.add_argument("--label", required=True)
    baseline.add_argument("--task", choices=["classification", "regression"], default="classification")
    baseline.add_argument(
        "--model",
        choices=["rf", "extratrees", "hgbt", "logreg", "ridge"],
        default="rf",
    )
    baseline.add_argument("--split", choices=["random", "stratified", "group"], default="stratified")
    baseline.add_argument("--group", default="", help="Group column required for group split.")
    baseline.add_argument("--features", default="", help="Optional comma-separated feature columns.")
    baseline.add_argument("--exclude", default="", help="Comma-separated columns to exclude when features are inferred.")
    baseline.add_argument("--test-size", type=float, default=0.25)
    baseline.add_argument("--seeds", type=int, nargs="+", default=[42])
    baseline.set_defaults(func=cmd_tabular_baseline)

    residual = sub.add_parser(
        "residualized-regression",
        help="Evaluate target features after residualizing labels against shortcut/control features.",
    )
    residual.add_argument("--input", type=Path, required=True)
    residual.add_argument("--output", type=Path, required=True)
    residual.add_argument("--label", required=True)
    residual.add_argument("--target-features", required=True, help="Comma-separated target feature columns.")
    residual.add_argument("--control-features", required=True, help="Comma-separated control feature columns.")
    residual.add_argument("--model", choices=["rf", "extratrees", "hgbt", "ridge"], default="ridge")
    residual.add_argument("--control-model", choices=["rf", "extratrees", "hgbt", "ridge"], default="ridge")
    residual.add_argument("--split", choices=["random", "group"], default="random")
    residual.add_argument("--group", default="", help="Group column required for group split.")
    residual.add_argument("--test-size", type=float, default=0.25)
    residual.add_argument("--seeds", type=int, nargs="+", default=[42])
    residual.set_defaults(func=cmd_residualized_regression)

    balanced = sub.add_parser(
        "group-balanced-split",
        help="Generate a whole-group train/test split with approximately balanced labels.",
    )
    balanced.add_argument("--input", type=Path, required=True)
    balanced.add_argument("--output", type=Path, required=True)
    balanced.add_argument("--label", required=True)
    balanced.add_argument("--group", required=True)
    balanced.add_argument("--test-size", type=float, default=0.25)
    balanced.add_argument("--seed", type=int, default=42)
    balanced.add_argument("--max-candidates", type=int, default=2000)
    balanced.set_defaults(func=cmd_group_balanced_split)

    gain = sub.add_parser("gain", help="Compute target-model gain over a shortcut/control metric.")
    gain.add_argument("--input", type=Path, required=True)
    gain.add_argument("--output", type=Path, required=True)
    gain.add_argument("--target", required=True, help="Column containing target model metric.")
    gain.add_argument("--control", required=True, help="Column containing shortcut/control metric.")
    gain.add_argument("--keep", nargs="*", default=[], help="Optional metadata columns to preserve.")
    gain.add_argument("--lower-is-better", action="store_true")
    gain.set_defaults(func=cmd_gain)

    grouped_gain = sub.add_parser(
        "grouped-gain-ci",
        help="Cluster-bootstrap target-control gain by resampling whole groups.",
    )
    grouped_gain.add_argument("--input", type=Path, required=True)
    grouped_gain.add_argument("--output", type=Path, required=True)
    grouped_gain.add_argument("--target", required=True, help="Column containing target model value.")
    grouped_gain.add_argument("--control", required=True, help="Column containing shortcut/control value.")
    grouped_gain.add_argument("--group", required=True, help="Independent resampling unit column.")
    grouped_gain.add_argument("--keep", nargs="*", default=[], help="Optional metadata columns to preserve.")
    grouped_gain.add_argument("--n-boot", type=int, default=10000)
    grouped_gain.add_argument("--ci", type=float, default=0.95)
    grouped_gain.add_argument("--seed", type=int, default=42)
    grouped_gain.add_argument("--lower-is-better", action="store_true")
    grouped_gain.set_defaults(func=cmd_grouped_gain_ci)

    interpret = sub.add_parser(
        "interpret-gain",
        help="Add control semantics and gain interpretation fields to an audit comparison CSV.",
    )
    interpret.add_argument("--input", type=Path, required=True)
    interpret.add_argument("--output", type=Path, required=True)
    interpret.add_argument("--target", required=True, help="Column containing target model metric.")
    interpret.add_argument("--control", required=True, help="Column containing shortcut/control metric.")
    interpret.add_argument("--ci-low", default="", help="Optional column containing gain CI lower bound.")
    interpret.add_argument("--ci-high", default="", help="Optional column containing gain CI upper bound.")
    interpret.add_argument("--control-name-col", default="", help="Optional column describing control variables.")
    interpret.add_argument(
        "--control-features",
        default="",
        help="Fallback comma-separated control feature names used for semantic classification.",
    )
    interpret.add_argument("--role-col", default="", help="Optional column with a declared BattAudit role.")
    interpret.add_argument("--role", default="", help="Fallback declared BattAudit role for all rows.")
    interpret.add_argument("--minimal-effect-size", type=float, default=0.02)
    interpret.add_argument("--keep", nargs="*", default=[], help="Optional metadata columns to preserve.")
    interpret.add_argument("--lower-is-better", action="store_true")
    interpret.set_defaults(func=cmd_interpret_gain)

    probe = sub.add_parser(
        "probe",
        help="Probe whether embeddings or learned features encode a metadata/shortcut target.",
    )
    probe.add_argument("--input", type=Path, required=True)
    probe.add_argument("--output", type=Path, required=True)
    probe.add_argument("--target", required=True, help="Metadata, group, or shortcut column to predict.")
    probe.add_argument("--task", choices=["classification", "regression"], default="classification")
    probe.add_argument("--group", default="", help="Optional group column for held-group probe splits.")
    probe.add_argument(
        "--features",
        default="",
        help="Optional comma-separated embedding/feature columns. If omitted, --embedding-prefix is used.",
    )
    probe.add_argument("--embedding-prefix", default="emb_")
    probe.add_argument("--exclude", default="", help="Comma-separated columns to exclude from inferred features.")
    probe.add_argument("--test-size", type=float, default=0.25)
    probe.add_argument("--seeds", type=int, nargs="+", default=[42])
    probe.set_defaults(func=cmd_probe)

    bml = sub.add_parser(
        "batteryml-metadata",
        help="Extract metadata/coarse summaries from BatteryML processed pickle files.",
    )
    bml.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="BatteryML processed .pkl file, directory of .pkl files, or text file listing paths.",
    )
    bml.add_argument("--output", type=Path, required=True)
    bml.set_defaults(func=cmd_batteryml_metadata)

    bml_split = sub.add_parser(
        "batteryml-split-audit",
        help="Audit BatteryML YAML split configs and optional metadata distributions.",
    )
    bml_split.add_argument(
        "--config",
        type=Path,
        nargs="+",
        required=True,
        help="BatteryML YAML file(s) or directory containing YAML configs.",
    )
    bml_split.add_argument("--output", type=Path, required=True)
    bml_split.add_argument(
        "--metadata-input",
        type=Path,
        nargs="*",
        default=[],
        help="Optional BatteryML processed .pkl files/directories for distribution audit.",
    )
    bml_split.add_argument("--distribution-output", type=Path, default=None)
    bml_split.add_argument(
        "--split-csv",
        type=Path,
        default=None,
        help="Optional CSV with merge key and split column for train/test distribution audit.",
    )
    bml_split.add_argument("--merge-key", default="cell_id")
    bml_split.add_argument("--split-col", default="split")
    bml_split.set_defaults(func=cmd_batteryml_split_audit)

    bml_map = sub.add_parser(
        "batteryml-split-map",
        help="Generate train/test split map for supported BatteryML splitters.",
    )
    bml_map.add_argument("--metadata", type=Path, required=True)
    bml_map.add_argument("--splitter", required=True)
    bml_map.add_argument("--output", type=Path, required=True)
    bml_map.set_defaults(func=cmd_batteryml_split_map)

    bml_rul = sub.add_parser(
        "batteryml-rul-baseline",
        help="Run a metadata-only RUL baseline under a BatteryML fixed split.",
    )
    bml_rul.add_argument("--metadata", type=Path, required=True)
    bml_rul.add_argument("--split-csv", type=Path, required=True)
    bml_rul.add_argument("--output", type=Path, required=True)
    bml_rul.add_argument("--label", default="rul_eol80_cycle")
    bml_rul.add_argument("--model", choices=["rf", "ridge"], default="rf")
    bml_rul.add_argument("--seeds", type=int, nargs="+", default=[42])
    bml_rul.add_argument("--exclude", default="")
    bml_rul.add_argument(
        "--feature-mode",
        choices=["fair_early", "oracle_full", "both"],
        default="fair_early",
        help="fair_early uses static metadata/protocol and early-cycle summaries; "
        "oracle_full also allows full-life trajectory summaries as a leakage diagnostic.",
    )
    bml_rul.set_defaults(func=cmd_batteryml_rul_baseline)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
