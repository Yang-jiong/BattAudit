from __future__ import annotations

from pathlib import Path

import pandas as pd


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    rows = df.fillna("").astype(str).values.tolist()
    headers = list(df.columns)
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]

    def line(values: list[str]) -> str:
        return "|" + "|".join(f" {values[i]:<{widths[i]}} " for i in range(len(values))) + "|"

    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(headers), sep, *(line(row) for row in rows)])


def write_audit_report(
    path: str | Path,
    title: str,
    evidence: pd.DataFrame,
    notes: list[str] | None = None,
) -> None:
    out = [f"# {title}", "", markdown_table(evidence)]
    if notes:
        out.extend(["", "## Notes", ""])
        out.extend(f"- {note}" for note in notes)
    Path(path).write_text("\n".join(out), encoding="utf-8")
