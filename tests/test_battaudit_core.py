from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import batt_audit
from batt_audit.cli import main as cli_main
from batt_audit.batteryml_baseline import select_batteryml_feature_columns
from batt_audit.baselines import BaselineSpec, run_tabular_baseline
from batt_audit.interpretation import audit_interpretation_row, classify_control_role, interpret_gain
from batt_audit.metrics import (
    bootstrap_gain_ci,
    bootstrap_grouped_gain_ci,
    bootstrap_grouped_metric_gain_ci,
    bootstrap_mean_ci,
    classification_metrics,
    metric_gain,
)
from batt_audit.probes import infer_embedding_columns, run_metadata_probe
from batt_audit.sanity import fixed_column_report, label_group_association
from batt_audit.splits import group_balanced_split_table
from batt_audit.validation import read_csv_checked, require_probability
from batt_audit.weak_labels import aggregate_top_p


class MetricTests(unittest.TestCase):
    def test_metric_gain_higher_and_lower_better(self) -> None:
        higher = metric_gain(0.9, 0.75, higher_is_better=True)
        self.assertAlmostEqual(higher["absolute_gain"], 0.15)
        self.assertAlmostEqual(higher["relative_gain"], 0.2)
        self.assertAlmostEqual(higher["normalized_residual_gain"], 0.6)

        lower = metric_gain(0.2, 0.5, higher_is_better=False)
        self.assertAlmostEqual(lower["absolute_gain"], 0.3)

    def test_classification_metrics_present_labels(self) -> None:
        row = classification_metrics([0, 1, 1, 2], [0, 1, 0, 2], labels=[0, 1, 2])
        self.assertEqual(row["n"], 4.0)
        self.assertAlmostEqual(row["accuracy"], 0.75)
        self.assertEqual(row["present_labels"], "0,1,2")
        self.assertGreater(row["macro_f1"], 0.0)

    def test_bootstrap_mean_and_gain_ci(self) -> None:
        mean_ci = bootstrap_mean_ci([0.7, 0.8, 0.9], n_boot=1000, seed=3)
        self.assertAlmostEqual(mean_ci["mean"], 0.8)
        self.assertLessEqual(mean_ci["ci_low"], mean_ci["mean"])
        self.assertGreaterEqual(mean_ci["ci_high"], mean_ci["mean"])

        gain_ci = bootstrap_gain_ci([0.8, 0.85, 0.9], [0.6, 0.65, 0.7], paired=True, n_boot=1000, seed=4)
        self.assertAlmostEqual(gain_ci["gain_mean"], 0.2)
        self.assertEqual(gain_ci["sign"], "positive_ci")

        lower_better = bootstrap_gain_ci([0.4, 0.5], [0.7, 0.8], n_boot=1000, seed=5, higher_is_better=False)
        self.assertGreater(lower_better["gain_mean"], 0)

    def test_grouped_bootstrap_gain_resamples_whole_groups(self) -> None:
        grouped = bootstrap_grouped_gain_ci(
            target_values=[0.8, 0.82, 0.7, 0.72, 0.9, 0.88],
            control_values=[0.6, 0.62, 0.55, 0.57, 0.7, 0.72],
            groups=["a", "a", "b", "b", "c", "c"],
            n_boot=500,
            seed=9,
        )
        self.assertAlmostEqual(grouped["gain_mean"], 0.17666666666666667)
        self.assertEqual(grouped["n_groups"], 3.0)
        self.assertEqual(grouped["resampling_unit"], "group")
        self.assertEqual(grouped["sign"], "positive_ci")

    def test_grouped_metric_bootstrap_recomputes_metric(self) -> None:
        def accuracy(y_true, y_pred) -> float:
            return float((y_true == y_pred).mean())

        grouped = bootstrap_grouped_metric_gain_ci(
            y_true=[0, 1, 0, 1, 0, 1],
            target_pred=[0, 1, 0, 1, 0, 0],
            control_pred=[0, 0, 0, 0, 1, 1],
            groups=["a", "a", "b", "b", "c", "c"],
            metric_fn=accuracy,
            n_boot=500,
            seed=10,
        )
        self.assertAlmostEqual(grouped["target_metric"], 5 / 6)
        self.assertAlmostEqual(grouped["control_metric"], 0.5)
        self.assertEqual(grouped["n_groups"], 3.0)
        self.assertEqual(grouped["resampling_unit"], "group")


class WeakLabelTests(unittest.TestCase):
    def test_aggregate_top_p_uses_asset_label_and_top_scores(self) -> None:
        frame = pd.DataFrame(
            {
                "vehicle_id": ["a", "a", "a", "b", "b"],
                "label": [1, 1, 1, 0, 0],
                "score": [0.1, 0.9, 0.8, 0.4, 0.2],
            }
        )
        out = aggregate_top_p(frame, "vehicle_id", "label", "score", top_p=0.5)
        a_score = out.loc[out["vehicle_id"] == "a", "score"].iloc[0]
        b_score = out.loc[out["vehicle_id"] == "b", "score"].iloc[0]
        self.assertAlmostEqual(a_score, 0.85)
        self.assertAlmostEqual(b_score, 0.4)

    def test_aggregate_top_p_rejects_non_unique_group_label(self) -> None:
        frame = pd.DataFrame(
            {
                "vehicle_id": ["a", "a"],
                "label": [0, 1],
                "score": [0.1, 0.9],
            }
        )
        with self.assertRaises(ValueError):
            aggregate_top_p(frame, "vehicle_id", "label", "score", top_p=1.0)


class SplitAndSanityTests(unittest.TestCase):
    def test_group_balanced_split_keeps_groups_intact(self) -> None:
        rows = []
        for group_idx in range(8):
            for repeat in range(2):
                rows.append(
                    {
                        "group": f"g{group_idx}",
                        "label": group_idx % 2,
                        "row_id": f"{group_idx}-{repeat}",
                    }
                )
        frame = pd.DataFrame(rows)
        split = group_balanced_split_table(
            frame, "label", "group", test_size=0.25, seed=7, max_candidates=200
        )
        by_group = split.groupby("group")["split"].nunique()
        self.assertEqual(int(by_group.max()), 1)
        unique_test_groups = split.loc[split["split"] == "test", "group"].nunique()
        self.assertEqual(unique_test_groups, 2)

    def test_fixed_column_report_and_label_group_association(self) -> None:
        frame = pd.DataFrame(
            {
                "constant": [1, 1, 1],
                "varying": [1, 2, 3],
                "label": [0, 0, 1],
                "group": ["a", "a", "b"],
            }
        )
        fixed = fixed_column_report(frame, ["constant", "varying"])
        self.assertTrue(bool(fixed.loc[fixed["column"] == "constant", "is_constant"].iloc[0]))
        self.assertFalse(bool(fixed.loc[fixed["column"] == "varying", "is_constant"].iloc[0]))

        assoc = label_group_association(frame["label"], frame["group"])
        self.assertEqual(assoc["n_groups"], 2.0)
        self.assertAlmostEqual(assoc["max_group_label_purity"], 1.0)


class ProbeTests(unittest.TestCase):
    def test_metadata_probe_excludes_target_and_reports_majority(self) -> None:
        rows = []
        for i in range(40):
            label = int(i >= 20)
            rows.append(
                {
                    "sample_id": i,
                    "group": f"g{i // 2}",
                    "target": label,
                    "emb_0": float(label) + (i % 2) * 0.01,
                    "emb_1": float(i % 3),
                }
            )
        frame = pd.DataFrame(rows)
        cols = infer_embedding_columns(frame, exclude=["target", "sample_id"])
        self.assertEqual(cols, ["emb_0", "emb_1"])

        row = run_metadata_probe(
            frame,
            "target",
            cols,
            task="classification",
            group_col="group",
            test_size=0.25,
            seed=11,
        )
        self.assertGreaterEqual(row["accuracy"], row["majority_accuracy"])
        self.assertEqual(row["split"], "group")


class BatteryMLFeatureTests(unittest.TestCase):
    def test_batteryml_feature_modes_separate_fair_early_and_oracle(self) -> None:
        frame = pd.DataFrame(
            {
                "cell_id": ["c1", "c2"],
                "split": ["train", "test"],
                "rul_eol80_cycle": [120.0, 180.0],
                "source_dataset": ["HUST", "HUST"],
                "nominal_capacity_in_Ah": [1.1, 1.2],
                "early100_temperature_mean": [25.0, 26.0],
                "charge_rate_in_C_mean": [1.0, 1.1],
                "n_cycles": [130.0, 190.0],
                "cycle_number_last": [130.0, 190.0],
                "all_missing": [None, None],
            }
        )
        exclude = ["cell_id", "split"]
        fair = select_batteryml_feature_columns(
            frame, "rul_eol80_cycle", "fair_early", exclude
        )
        oracle = select_batteryml_feature_columns(
            frame, "rul_eol80_cycle", "oracle_full", exclude
        )
        self.assertIn("source_dataset", fair)
        self.assertIn("early100_temperature_mean", fair)
        self.assertIn("charge_rate_in_C_mean", fair)
        self.assertNotIn("n_cycles", fair)
        self.assertIn("n_cycles", oracle)
        self.assertNotIn("all_missing", oracle)


class TabularBaselineTests(unittest.TestCase):
    def test_adversarial_tabular_control_families_run(self) -> None:
        frame = pd.DataFrame(
            {
                "feature": [0.0, 0.1, 0.2, 0.3, 1.0, 1.1, 1.2, 1.3],
                "group": ["a", "a", "b", "b", "c", "c", "d", "d"],
                "label": [0, 0, 0, 0, 1, 1, 1, 1],
            }
        )
        for model in ["extratrees", "hgbt"]:
            row = run_tabular_baseline(
                frame,
                "label",
                ["feature"],
                BaselineSpec(task="classification", model=model, split="stratified", seed=3, test_size=0.25),
            )
            self.assertEqual(row["model"], model)
            self.assertGreaterEqual(row["accuracy"], 0.0)


class InterpretationTests(unittest.TestCase):
    def test_classify_control_role_common_columns(self) -> None:
        self.assertEqual(
            classify_control_role(["patient_id", "visit_month"])["control_role"],
            "identity_or_group",
        )
        self.assertEqual(
            classify_control_role(["cycle_index", "protocol"])["control_role"],
            "protocol_context",
        )
        self.assertEqual(
            classify_control_role(["full_life_capacity_mean", "n_cycles"])["control_role"],
            "oracle_or_future",
        )
        self.assertEqual(
            classify_control_role(["row_count", "cell_count"])["control_role"],
            "structure_only",
        )
        self.assertEqual(
            classify_control_role(["voltage_mean", "current_slope"])["control_role"],
            "coarse_signal_summary",
        )

    def test_interpret_gain_status_and_magnitude(self) -> None:
        positive = interpret_gain(0.86, 0.78, gain_ci_low=0.03, gain_ci_high=0.12)
        self.assertEqual(positive["uncertainty_status"], "positive_ci")
        self.assertEqual(positive["gain_claim"], "positive_gain")

        small = interpret_gain(0.821, 0.80, gain_ci_low=0.005, gain_ci_high=0.04)
        self.assertEqual(small["gain_claim"], "positive_but_small")

        uncertain = interpret_gain(0.81, 0.80, gain_ci_low=-0.02, gain_ci_high=0.04)
        self.assertEqual(uncertain["gain_claim"], "inconclusive_gain")

        negative = interpret_gain(0.65, 0.80, gain_ci_low=-0.20, gain_ci_high=-0.10)
        self.assertEqual(negative["gain_claim"], "control_stronger")

    def test_audit_interpretation_oracle_control_is_diagnostic(self) -> None:
        row = audit_interpretation_row(
            0.7,
            0.9,
            control=["full_life_capacity", "n_cycles"],
            gain_ci_low=-0.3,
            gain_ci_high=-0.1,
        )
        self.assertEqual(row["fairness_status"], "diagnostic_only")
        self.assertIn("leakage diagnostic", row["audit_interpretation"])


class ValidationAndCliTests(unittest.TestCase):
    def test_version_is_exposed(self) -> None:
        self.assertRegex(batt_audit.__version__, r"^\d+\.\d+\.\d+")

    def test_read_csv_checked_reports_missing_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.csv"
            pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "missing required column"):
                read_csv_checked(path, required_columns=["label"])

    def test_require_probability_rejects_invalid_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be in"):
            require_probability(1.5, name="--test-size")

    def test_cli_gain_writes_expected_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "gain_input.csv"
            out = root / "gain.csv"
            pd.DataFrame(
                {
                    "dataset": ["toy"],
                    "model_auroc": [0.9],
                    "control_auroc": [0.7],
                }
            ).to_csv(inp, index=False)
            cli_main(
                [
                    "gain",
                    "--input",
                    str(inp),
                    "--output",
                    str(out),
                    "--target",
                    "model_auroc",
                    "--control",
                    "control_auroc",
                    "--keep",
                    "dataset",
                ]
            )
            result = pd.read_csv(out)
            self.assertAlmostEqual(float(result["absolute_gain"].iloc[0]), 0.2)

    def test_cli_interpret_gain_writes_semantic_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "gain_input.csv"
            out = root / "interpreted_gain.csv"
            pd.DataFrame(
                {
                    "dataset": ["toy"],
                    "model_auroc": [0.88],
                    "control_auroc": [0.80],
                    "gain_ci_low": [0.02],
                    "gain_ci_high": [0.11],
                    "control_features": ["vehicle_id,protocol"],
                }
            ).to_csv(inp, index=False)
            cli_main(
                [
                    "interpret-gain",
                    "--input",
                    str(inp),
                    "--output",
                    str(out),
                    "--target",
                    "model_auroc",
                    "--control",
                    "control_auroc",
                    "--ci-low",
                    "gain_ci_low",
                    "--ci-high",
                    "gain_ci_high",
                    "--control-name-col",
                    "control_features",
                    "--keep",
                    "dataset",
                ]
            )
            result = pd.read_csv(out)
            self.assertEqual(result["control_role"].iloc[0], "identity_or_group")
            self.assertEqual(result["gain_claim"].iloc[0], "positive_gain")

    def test_cli_grouped_gain_ci_writes_group_resampling_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "grouped_gain_input.csv"
            out = root / "grouped_gain.csv"
            pd.DataFrame(
                {
                    "dataset": ["toy"] * 6,
                    "vehicle_id": ["a", "a", "b", "b", "c", "c"],
                    "model_score": [0.8, 0.82, 0.7, 0.72, 0.9, 0.88],
                    "control_score": [0.6, 0.62, 0.55, 0.57, 0.7, 0.72],
                }
            ).to_csv(inp, index=False)
            cli_main(
                [
                    "grouped-gain-ci",
                    "--input",
                    str(inp),
                    "--output",
                    str(out),
                    "--target",
                    "model_score",
                    "--control",
                    "control_score",
                    "--group",
                    "vehicle_id",
                    "--n-boot",
                    "500",
                    "--seed",
                    "9",
                    "--keep",
                    "dataset",
                ]
            )
            result = pd.read_csv(out)
            self.assertEqual(result["dataset"].iloc[0], "toy")
            self.assertEqual(float(result["n_groups"].iloc[0]), 3.0)
            self.assertEqual(result["resampling_unit"].iloc[0], "group")


if __name__ == "__main__":
    unittest.main()
