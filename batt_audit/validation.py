from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd


def require_columns(frame: pd.DataFrame, columns: Iterable[str], *, context: str = "input") -> None:
    """Raise a clear error if required columns are missing."""
    missing = [col for col in columns if col and col not in frame.columns]
    if missing:
        joined = ", ".join(missing)
        available = ", ".join(str(c) for c in frame.columns[:20])
        suffix = "" if len(frame.columns) <= 20 else ", ..."
        raise ValueError(f"{context} is missing required column(s): {joined}. Available columns: {available}{suffix}")


def require_nonempty(frame: pd.DataFrame, *, context: str = "input") -> None:
    if frame.empty:
        raise ValueError(f"{context} has no rows.")


def require_probability(value: float, *, name: str) -> None:
    if not 0 < float(value) < 1:
        raise ValueError(f"{name} must be in (0, 1), got {value!r}.")


def require_positive_int(value: int, *, name: str) -> None:
    if int(value) <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}.")


def read_csv_checked(path: str | Path, *, required_columns: Sequence[str] = (), context: str = "input") -> pd.DataFrame:
    """Read a CSV and validate common user-facing failure modes."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"{context} CSV does not exist: {csv_path}")
    frame = pd.read_csv(csv_path)
    require_nonempty(frame, context=str(csv_path))
    require_columns(frame, required_columns, context=str(csv_path))
    return frame
