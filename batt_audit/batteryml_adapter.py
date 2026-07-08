from __future__ import annotations

import pickle
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _to_float(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _sequence_summary(values: list[Any]) -> dict[str, float]:
    clean = np.asarray([_to_float(x) for x in values], dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return {"first": np.nan, "last": np.nan, "min": np.nan, "max": np.nan}
    return {
        "first": float(clean[0]),
        "last": float(clean[-1]),
        "min": float(np.min(clean)),
        "max": float(np.max(clean)),
    }


def _protocol_summary(protocols: Any, prefix: str) -> dict[str, float]:
    if protocols is None:
        protocols = []
    if isinstance(protocols, dict):
        protocols = [protocols]
    rows = protocols if isinstance(protocols, list) else []
    out: dict[str, float] = {f"{prefix}_protocol_count": float(len(rows))}
    for key in [
        "rate_in_C",
        "current_in_A",
        "voltage_in_V",
        "power_in_W",
        "start_soc",
        "end_soc",
        "end_voltage_in_V",
    ]:
        values = [_to_float(row.get(key)) for row in rows if isinstance(row, dict)]
        finite = [x for x in values if np.isfinite(x)]
        out[f"{prefix}_{key}_mean"] = float(np.mean(finite)) if finite else np.nan
    return out


def _cycle_observation_summaries(cycles: list[Any]) -> dict[str, dict[str, float]]:
    cycle_numbers = []
    discharge_last = []
    charge_last = []
    temperatures = []
    voltage_lengths = []
    for cycle in cycles:
        if not isinstance(cycle, dict):
            continue
        cycle_numbers.append(cycle.get("cycle_number"))
        discharge = cycle.get("discharge_capacity_in_Ah")
        if isinstance(discharge, list) and discharge:
            discharge_last.append(discharge[-1])
        charge = cycle.get("charge_capacity_in_Ah")
        if isinstance(charge, list) and charge:
            charge_last.append(charge[-1])
        temp = cycle.get("temperature_in_C")
        if isinstance(temp, list):
            temperatures.extend(temp)
        voltage = cycle.get("voltage_in_V")
        if isinstance(voltage, list):
            voltage_lengths.append(len(voltage))
    return {
        "cycle_number": _sequence_summary(cycle_numbers),
        "discharge_capacity_last": _sequence_summary(discharge_last),
        "charge_capacity_last": _sequence_summary(charge_last),
        "temperature": _sequence_summary(temperatures),
        "voltage_length": _sequence_summary(voltage_lengths),
    }


def _batteryml_eol80_label(
    cycles: list[Any],
    nominal_capacity: float,
    *,
    eol_soh: float = 0.8,
    pad_eol: bool = True,
    min_rul_limit: float = 100.0,
) -> tuple[float, float, bool]:
    """Match BatteryML's default RULLabelAnnotator semantics."""
    label = 1.0
    found_eol = False
    crossing_cycle = float("nan")
    if not np.isfinite(nominal_capacity) or nominal_capacity <= 0:
        return float("nan"), crossing_cycle, found_eol

    threshold = nominal_capacity * eol_soh
    for cycle in cycles:
        if not isinstance(cycle, dict):
            continue
        label += 1.0
        discharge = cycle.get("discharge_capacity_in_Ah")
        if not isinstance(discharge, list) or not discharge:
            continue
        vals = [_to_float(x) for x in discharge]
        finite = [x for x in vals if np.isfinite(x)]
        if finite and max(finite) <= threshold:
            found_eol = True
            crossing_cycle = _to_float(cycle.get("cycle_number"))
            break

    if not found_eol:
        label = label + 1.0 if pad_eol else float("nan")
    if np.isfinite(label) and label <= min_rul_limit:
        label = float("nan")
    return float(label), crossing_cycle, found_eol


def iter_batteryml_pickles(path: str | Path) -> list[Path]:
    root = Path(path)
    if root.is_dir():
        return sorted(root.glob("*.pkl"))
    if root.suffix.lower() == ".pkl":
        return [root]
    with root.open("r", encoding="utf-8") as f:
        return [Path(line.strip()) for line in f if line.strip()]


def load_batteryml_dict(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as f:
        obj = pickle.load(f)
    if hasattr(obj, "to_dict"):
        obj = obj.to_dict()
    if not isinstance(obj, dict):
        raise ValueError(f"Expected BatteryML pickle dict/object, got {type(obj)!r}: {path}")
    return obj


def summarize_batteryml_cell(path: str | Path, *, early_cycle_limit: int = 100) -> dict[str, Any]:
    p = Path(path)
    obj = load_batteryml_dict(p)
    cycles = obj.get("cycle_data") or []
    if not isinstance(cycles, list):
        cycles = []

    full_summaries = _cycle_observation_summaries(cycles)
    early_cycles = cycles[:early_cycle_limit]
    early_summaries = _cycle_observation_summaries(early_cycles)
    nominal_capacity = _to_float(obj.get("nominal_capacity_in_Ah"))
    eol_label, eol_crossing_cycle, found_eol = _batteryml_eol80_label(cycles, nominal_capacity)

    row: dict[str, Any] = {
        "path": str(p),
        "file_name": p.name,
        "cell_id": obj.get("cell_id", p.stem),
        "source_dataset": infer_source_from_cell_id(str(obj.get("cell_id", p.stem))),
        "n_cycles": float(len(cycles)),
        "early100_n_cycles": float(len(early_cycles)),
        "form_factor": obj.get("form_factor", ""),
        "anode_material": obj.get("anode_material", ""),
        "cathode_material": obj.get("cathode_material", ""),
        "electrolyte_material": obj.get("electrolyte_material", ""),
        "nominal_capacity_in_Ah": nominal_capacity,
        "rul_eol80_cycle": eol_label,
        "rul_eol80_crossing_cycle_number": eol_crossing_cycle,
        "rul_eol80_found_eol": bool(found_eol),
        "depth_of_charge": _to_float(obj.get("depth_of_charge")),
        "depth_of_discharge": _to_float(obj.get("depth_of_discharge")),
        "already_spent_cycles": _to_float(obj.get("already_spent_cycles")),
        "max_voltage_limit_in_V": _to_float(obj.get("max_voltage_limit_in_V")),
        "min_voltage_limit_in_V": _to_float(obj.get("min_voltage_limit_in_V")),
        "max_current_limit_in_A": _to_float(obj.get("max_current_limit_in_A")),
        "min_current_limit_in_A": _to_float(obj.get("min_current_limit_in_A")),
        "reference": obj.get("reference", ""),
        "description": obj.get("description", ""),
    }
    for prefix, summary in full_summaries.items():
        for key, value in summary.items():
            row[f"{prefix}_{key}"] = value
    for prefix, summary in early_summaries.items():
        for key, value in summary.items():
            row[f"early100_{prefix}_{key}"] = value
    row.update(_protocol_summary(obj.get("charge_protocol"), "charge"))
    row.update(_protocol_summary(obj.get("discharge_protocol"), "discharge"))
    return row


def infer_source_from_cell_id(cell_id: str) -> str:
    text = str(cell_id)
    if text.startswith("UL-PUR"):
        return "UL-PUR"
    if "_" in text:
        return text.split("_", 1)[0]
    if text.startswith("b") and "c" in text:
        return "MATR"
    if "-" in text and text.split("-", 1)[0].isdigit():
        return "HUST"
    return "unknown"


def batteryml_metadata_table(paths: Iterable[str | Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        for pkl in iter_batteryml_pickles(path):
            rows.append(summarize_batteryml_cell(pkl))
    return pd.DataFrame(rows)
