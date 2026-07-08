from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .batteryml_adapter import batteryml_metadata_table, infer_source_from_cell_id


SPLIT_KIND_HINTS = {
    "RandomTrainTestSplitter": "random_cell_split",
    "MATRPrimaryTestTrainTestSplitter": "fixed_cell_id_split",
    "MATRSecondaryTestTrainTestSplitter": "fixed_batch_holdout_like_split",
    "MATRCLOTestTrainTestSplitter": "fixed_cell_id_split",
    "HUSTTrainTestSplitter": "fixed_cell_id_split",
    "SNLTrainTestSplitter": "fixed_protocol_cell_id_split",
    "CRUHTrainTestSplitter": "mixed_source_fixed_id_split",
    "CRUSHTrainTestSplitter": "mixed_source_fixed_id_split",
    "MIX100TrainTestSplitter": "mixed_source_fixed_id_split",
}


def load_batteryml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return data


def classify_splitter(splitter_name: str) -> str:
    return SPLIT_KIND_HINTS.get(splitter_name, "unknown_splitter")


def config_split_row(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path)
    config = load_batteryml_config(config_path)
    split = config.get("train_test_split") or {}
    model = config.get("model") or {}
    feature = config.get("feature") or {}
    label = config.get("label") or {}
    splitter = split.get("name", "")
    return {
        "config_path": str(config_path),
        "config_name": config_path.stem,
        "model": model.get("name", ""),
        "feature": feature.get("name", ""),
        "label": label.get("name", ""),
        "splitter": splitter,
        "split_kind": classify_splitter(splitter),
        "cell_data_path": split.get("cell_data_path", ""),
        "train_test_split_ratio": split.get("train_test_split_ratio", ""),
        "seed": split.get("seed", ""),
        "static_warning": static_split_warning(splitter),
    }


def static_split_warning(splitter_name: str) -> str:
    kind = classify_splitter(splitter_name)
    if kind == "random_cell_split":
        return "Random cell split; report group/source/protocol controls."
    if kind == "mixed_source_fixed_id_split":
        return "Mixed-source fixed-ID split; audit train/test source and protocol distributions."
    if kind == "fixed_batch_holdout_like_split":
        return "Fixed cell IDs with likely batch/protocol holdout; report batch/source metadata balance."
    if kind == "fixed_protocol_cell_id_split":
        return "Fixed protocol/cell split; audit chemistry, temperature, and protocol overlap."
    if kind == "fixed_cell_id_split":
        return "Fixed cell-ID split; audit metadata/control baselines under the same split."
    return "Unknown splitter; inspect implementation before interpreting benchmark metrics."


def split_config_audit(config_paths: list[str | Path]) -> pd.DataFrame:
    return pd.DataFrame([config_split_row(path) for path in config_paths])


def metadata_distribution_audit(
    metadata: pd.DataFrame,
    split_col: str,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    if split_col not in metadata.columns:
        raise ValueError(f"Missing split column: {split_col}")
    if columns is None:
        columns = [
            c
            for c in [
                "source_dataset",
                "cathode_material",
                "anode_material",
                "nominal_capacity_in_Ah",
                "n_cycles",
                "charge_protocol_count",
                "discharge_protocol_count",
            ]
            if c in metadata.columns
        ]
    rows = []
    for col in columns:
        if col not in metadata.columns:
            continue
        if pd.api.types.is_numeric_dtype(metadata[col]):
            grouped = metadata.groupby(split_col)[col].agg(["count", "mean", "std", "min", "max"])
            for split_name, vals in grouped.iterrows():
                rows.append(
                    {
                        "column": col,
                        "split": split_name,
                        "type": "numeric",
                        "count": vals["count"],
                        "mean": vals["mean"],
                        "std": vals["std"],
                        "min": vals["min"],
                        "max": vals["max"],
                        "level": "",
                        "fraction": "",
                    }
                )
        else:
            counts = metadata.groupby([split_col, col]).size().rename("count").reset_index()
            totals = metadata.groupby(split_col).size().rename("total").reset_index()
            counts = counts.merge(totals, on=split_col, how="left")
            counts["fraction"] = counts["count"] / counts["total"]
            for _, row in counts.iterrows():
                rows.append(
                    {
                        "column": col,
                        "split": row[split_col],
                        "type": "categorical",
                        "count": row["count"],
                        "mean": "",
                        "std": "",
                        "min": "",
                        "max": "",
                        "level": row[col],
                        "fraction": row["fraction"],
                    }
                )
    return pd.DataFrame(rows)


def batteryml_metadata_with_source(inputs: list[str | Path]) -> pd.DataFrame:
    metadata = batteryml_metadata_table(inputs)
    if "source_dataset" not in metadata.columns:
        metadata["source_dataset"] = metadata["cell_id"].map(infer_source_from_cell_id)
    return metadata


def split_rule_from_name(splitter_name: str):
    train_ids: set[str] = set()
    test_ids: set[str] = set()
    mode = "unknown"
    if splitter_name == "HUSTTrainTestSplitter":
        train_ids = {
            "1-3", "1-4", "1-5", "1-6", "1-7", "1-8", "2-2", "2-3",
            "2-4", "2-6", "2-7", "2-8", "3-2", "3-3", "3-4", "3-5",
            "3-6", "3-7", "3-8", "4-1", "4-2", "4-3", "4-4", "4-6",
            "4-7", "4-8", "5-1", "5-2", "5-4", "5-5", "5-6", "5-7",
            "6-3", "6-4", "6-5", "7-1", "7-2", "7-3", "7-4", "7-7",
            "7-8", "8-2", "8-3", "8-4", "8-7", "9-1", "9-2", "9-3",
            "9-5", "9-7", "9-8", "10-2", "10-3", "10-5", "10-8",
        }
        mode = "hust_train_ids_else_test"
    elif splitter_name == "MATRPrimaryTestTrainTestSplitter":
        train_ids = {
            "b1c1", "b1c3", "b1c5", "b1c7", "b1c11", "b1c15", "b1c17",
            "b1c19", "b1c21", "b1c24", "b1c26", "b1c28", "b1c30", "b1c32",
            "b1c34", "b1c36", "b1c38", "b1c40", "b1c42", "b1c44", "b2c0",
            "b2c2", "b2c4", "b2c6", "b2c11", "b2c13", "b2c17", "b2c19",
            "b2c21", "b2c23", "b2c25", "b2c27", "b2c29", "b2c31", "b2c33",
            "b2c35", "b2c37", "b2c39", "b2c41", "b2c43", "b2c45",
        }
        test_ids = {
            "b1c0", "b1c2", "b1c4", "b1c6", "b1c9", "b1c14", "b1c16",
            "b1c18", "b1c20", "b1c23", "b1c25", "b1c27", "b1c29", "b1c31",
            "b1c33", "b1c35", "b1c37", "b1c39", "b1c41", "b1c43", "b1c45",
            "b2c3", "b2c5", "b2c10", "b2c12", "b2c14", "b2c18", "b2c20",
            "b2c22", "b2c24", "b2c26", "b2c28", "b2c30", "b2c32", "b2c34",
            "b2c36", "b2c38", "b2c40", "b2c42", "b2c44", "b2c46", "b2c47",
        }
        mode = "explicit_train_test_ids"
    elif splitter_name == "MATRSecondaryTestTrainTestSplitter":
        train_ids = {
            "b1c1", "b1c3", "b1c5", "b1c7", "b1c11", "b1c15", "b1c17",
            "b1c19", "b1c21", "b1c24", "b1c26", "b1c28", "b1c30", "b1c32",
            "b1c34", "b1c36", "b1c38", "b1c40", "b1c42", "b1c44", "b2c0",
            "b2c2", "b2c4", "b2c6", "b2c11", "b2c13", "b2c17", "b2c19",
            "b2c21", "b2c23", "b2c25", "b2c27", "b2c29", "b2c31", "b2c33",
            "b2c35", "b2c37", "b2c39", "b2c41", "b2c43", "b2c45",
        }
        test_ids = {
            "b3c0", "b3c1", "b3c3", "b3c4", "b3c5", "b3c6", "b3c7", "b3c8",
            "b3c9", "b3c10", "b3c11", "b3c12", "b3c13", "b3c14", "b3c15",
            "b3c16", "b3c17", "b3c18", "b3c19", "b3c20", "b3c21", "b3c22",
            "b3c24", "b3c25", "b3c26", "b3c27", "b3c28", "b3c29", "b3c30",
            "b3c31", "b3c33", "b3c34", "b3c35", "b3c36", "b3c38", "b3c39",
            "b3c40", "b3c41", "b3c44", "b3c45",
        }
        mode = "explicit_train_test_ids"
    elif splitter_name in {
        "MATRCLOTestTrainTestSplitter",
        "SNLTrainTestSplitter",
        "CRUHTrainTestSplitter",
        "CRUSHTrainTestSplitter",
        "MIX100TrainTestSplitter",
    }:
        train_ids, test_ids = official_split_ids_from_source(splitter_name)
        mode = "explicit_train_test_ids" if train_ids else "test_ids_else_train"
    return mode, train_ids, test_ids


def official_split_ids_from_source(splitter_name: str) -> tuple[set[str], set[str]]:
    source = _official_split_source_path(splitter_name)
    if source is None:
        raise ValueError(
            f"Split-map generation for {splitter_name!r} requires the official BatteryML source tree. "
            "Set BATTERYML_REPO to the BatteryML repository root or run from this project layout."
        )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    class_node = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == splitter_name),
        None,
    )
    if class_node is None:
        raise ValueError(f"Could not find class {splitter_name!r} in {source}.")
    train_ids: set[str] = set()
    test_ids: set[str] = set()
    for node in ast.walk(class_node):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in {"train_ids", "test_ids"}:
                values = _literal_string_list(node.value)
                if target.id == "train_ids":
                    train_ids = values
                else:
                    test_ids = values
    if splitter_name == "MATRPrimaryTestTrainTestSplitter":
        test_ids.discard("b2c1")
    if not train_ids and not test_ids:
        raise ValueError(f"No static train_ids/test_ids found for {splitter_name!r} in {source}.")
    return train_ids, test_ids


def _literal_string_list(node: ast.AST) -> set[str]:
    if not isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return set()
    out = set()
    for item in node.elts:
        if isinstance(item, ast.Constant) and isinstance(item.value, str):
            out.add(item.value)
    return out


def _official_split_source_path(splitter_name: str) -> Path | None:
    file_map = {
        "MATRCLOTestTrainTestSplitter": "MATR_split.py",
        "SNLTrainTestSplitter": "SNL_split.py",
        "CRUHTrainTestSplitter": "CRUH_split.py",
        "CRUSHTrainTestSplitter": "CRUSH_split.py",
        "MIX100TrainTestSplitter": "MIX100_split.py",
    }
    filename = file_map.get(splitter_name)
    if filename is None:
        return None
    candidates: list[Path] = []
    env_root = os.environ.get("BATTERYML_REPO", "")
    if env_root:
        candidates.append(Path(env_root) / "batteryml" / "train_test_split" / filename)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "external_repos" / "BatteryML-main" / "batteryml" / "train_test_split" / filename)
        candidates.append(parent.parent / "BatteryML-main" / "batteryml" / "train_test_split" / filename)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def normalize_cell_id_for_split(cell_id: Any, splitter_name: str) -> str:
    text = str(cell_id)
    if splitter_name == "HUSTTrainTestSplitter" and text.startswith("HUST_"):
        return text.split("_", 1)[1]
    if splitter_name in {
        "MATRPrimaryTestTrainTestSplitter",
        "MATRSecondaryTestTrainTestSplitter",
        "MATRCLOTestTrainTestSplitter",
    } and text.startswith("MATR_"):
        return text.split("_", 1)[1]
    return text


def split_map_for_metadata(metadata: pd.DataFrame, splitter_name: str) -> pd.DataFrame:
    mode, train_ids, test_ids = split_rule_from_name(splitter_name)
    out = metadata[["cell_id"]].copy()
    normalized = out["cell_id"].map(lambda x: normalize_cell_id_for_split(x, splitter_name))
    if mode == "hust_train_ids_else_test":
        out["split"] = normalized.map(lambda x: "train" if x in train_ids else "test")
    elif mode == "explicit_train_test_ids":
        out["split"] = normalized.map(
            lambda x: "train" if x in train_ids else ("test" if x in test_ids else "unused")
        )
    elif mode == "test_ids_else_train":
        out["split"] = normalized.map(lambda x: "test" if x in test_ids else "train")
    else:
        raise ValueError(f"Split-map generation not implemented for {splitter_name!r}")
    out["splitter"] = splitter_name
    return out
