from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .metrics import metric_gain


@dataclass(frozen=True)
class ControlRole:
    role: str
    label: str
    fairness_status: str
    interpretation: str
    action: str


CONTROL_ROLES: dict[str, ControlRole] = {
    "oracle_or_future": ControlRole(
        role="oracle_or_future",
        label="oracle/future information",
        fairness_status="diagnostic_only",
        interpretation=(
            "Uses information that would not be available at the claimed prediction time; "
            "use it as a leakage or upper-bound diagnostic, not as the fair control."
        ),
        action="Report separately from the strongest fair control.",
    ),
    "identity_or_group": ControlRole(
        role="identity_or_group",
        label="identity or group variable",
        fairness_status="split_diagnostic",
        interpretation=(
            "Measures whether identity, repeated records, or group membership can explain the score."
        ),
        action="Use group-held-out splits or disclose within-group interpolation.",
    ),
    "protocol_context": ControlRole(
        role="protocol_context",
        label="protocol or sampling context",
        fairness_status="context_control",
        interpretation=(
            "May be legitimate deployment context, but it changes the claim from pure sequence "
            "learning to context-assisted prediction."
        ),
        action="Disclose as a control and state whether the context is available at deployment.",
    ),
    "operational_metadata": ControlRole(
        role="operational_metadata",
        label="operational metadata",
        fairness_status="deployability_dependent",
        interpretation=(
            "May be a valid covariate in some deployments; a strong score still requires attribution."
        ),
        action="Report model gain over this control and clarify intended deployment inputs.",
    ),
    "structure_only": ControlRole(
        role="structure_only",
        label="structure-only feature",
        fairness_status="fair_control_if_prespecified",
        interpretation=(
            "Uses shape, length, missingness, or other non-waveform structure; strong performance "
            "indicates structural shortcut risk."
        ),
        action="Keep as a fair control when available to both train and test examples.",
    ),
    "coarse_signal_summary": ControlRole(
        role="coarse_signal_summary",
        label="coarse signal summary",
        fairness_status="fair_control_if_prespecified",
        interpretation=(
            "Uses reduced statistics of the target signal rather than the full sequence; strong "
            "performance means architecture gains should be reported relative to this simpler proxy."
        ),
        action="Use as a fair lower bound for sequence-model claims.",
    ),
    "target_signal": ControlRole(
        role="target_signal",
        label="target signal",
        fairness_status="target_model_input",
        interpretation="Represents the intended waveform, sequence, image, or embedding input.",
        action="Do not treat as a shortcut control.",
    ),
    "unspecified": ControlRole(
        role="unspecified",
        label="unspecified control",
        fairness_status="needs_manual_review",
        interpretation="The control semantics are unclear from the provided name or columns.",
        action="Manually classify the control before making benchmark-attribution claims.",
    ),
}


ROLE_PRIORITY = [
    "oracle_or_future",
    "target_signal",
    "identity_or_group",
    "coarse_signal_summary",
    "structure_only",
    "protocol_context",
    "operational_metadata",
]


ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "oracle_or_future": (
        "future",
        "full_life",
        "fulllife",
        "oracle",
        "eol",
        "end_of_life",
        "last_capacity",
        "cycle_number_last",
        "n_cycles",
        "total_cycles",
        "remaining_useful_life_observed",
    ),
    "identity_or_group": (
        "group_id",
        "vehicle_id",
        "vin_id",
        "patient_id",
        "subject_id",
        "engine_id",
        "cell_id",
        "battery_id",
        "vehicle",
        "vin",
        "patient",
        "subject",
        "engine",
        "group",
        "batch",
        "source_dataset",
        "brand",
    ),
    "protocol_context": (
        "protocol",
        "condition",
        "route",
        "temperature_setting",
        "charge_rate",
        "discharge_rate",
        "cycle_index",
        "cycle_number",
        "segment_index",
        "window_index",
        "time_index",
        "timestamp",
        "fold",
    ),
    "operational_metadata": (
        "mileage",
        "age",
        "sex",
        "gender",
        "ambient",
        "usage",
        "odometer",
        "soc",
        "soh",
        "calendar",
        "operating",
    ),
    "structure_only": (
        "length",
        "row_count",
        "n_rows",
        "n_samples",
        "missing",
        "nan_count",
        "shape",
        "cell_count",
        "n_cells",
        "num_cells",
        "fixed_column",
    ),
    "coarse_signal_summary": (
        "mean",
        "std",
        "min",
        "max",
        "range",
        "slope",
        "variance",
        "quantile",
        "median",
        "summary",
        "early100",
        "capacity",
        "voltage",
        "current",
        "resistance",
    ),
    "target_signal": (
        "raw",
        "waveform",
        "sequence",
        "embedding",
        "hidden",
        "trace",
        "image",
        "spectrogram",
        "voltage_trace",
        "current_trace",
    ),
}


def _as_text(value: str | Sequence[str] | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.lower()
    return " ".join(str(item).lower() for item in value)


def classify_control_role(
    control: str | Sequence[str] | None = None,
    *,
    declared_role: str | None = None,
) -> dict[str, str]:
    """Classify the semantics of a control variable or control feature set.

    The classifier is intentionally simple and transparent. It is meant to
    standardize paper reports and CLI outputs, not to replace human judgement.
    If `declared_role` is provided it must match one of `CONTROL_ROLES`.
    """
    if declared_role:
        role_key = declared_role.strip().lower()
        if role_key not in CONTROL_ROLES:
            allowed = ", ".join(sorted(CONTROL_ROLES))
            raise ValueError(f"Unknown control role {declared_role!r}. Expected one of: {allowed}.")
    else:
        text = _as_text(control)
        hits: dict[str, int] = {}
        for role, keywords in ROLE_KEYWORDS.items():
            count = sum(1 for keyword in keywords if keyword in text)
            if count:
                hits[role] = count
        if hits:
            role_key = max(ROLE_PRIORITY, key=lambda role: (hits.get(role, 0), -ROLE_PRIORITY.index(role)))
            if hits.get(role_key, 0) == 0:
                role_key = "unspecified"
        else:
            role_key = "unspecified"

    role = CONTROL_ROLES[role_key]
    return {
        "control_role": role.role,
        "control_label": role.label,
        "fairness_status": role.fairness_status,
        "control_interpretation": role.interpretation,
        "recommended_action": role.action,
    }


def interpret_gain(
    target_metric: float,
    control_metric: float,
    *,
    gain_ci_low: float | None = None,
    gain_ci_high: float | None = None,
    higher_is_better: bool = True,
    minimal_effect_size: float = 0.02,
) -> dict[str, float | str]:
    """Interpret target-model gain over a control baseline.

    Positive gain always means the target improves over the control. For
    lower-is-better metrics, the sign is flipped before interpretation.
    `minimal_effect_size` is an absolute metric-scale threshold used to separate
    statistically positive but practically small gains from clearer gains.
    """
    if minimal_effect_size < 0:
        raise ValueError("minimal_effect_size must be non-negative.")

    gain_row = metric_gain(target_metric, control_metric, higher_is_better=higher_is_better)
    gain = float(gain_row["absolute_gain"])

    if gain_ci_low is not None and gain_ci_high is not None:
        lo = float(gain_ci_low)
        hi = float(gain_ci_high)
        if lo > 0:
            uncertainty_status = "positive_ci"
        elif hi < 0:
            uncertainty_status = "negative_ci"
        else:
            uncertainty_status = "overlaps_zero"
    else:
        lo = float("nan")
        hi = float("nan")
        if gain > 0:
            uncertainty_status = "positive_point"
        elif gain < 0:
            uncertainty_status = "negative_point"
        else:
            uncertainty_status = "zero_point"

    abs_gain = abs(gain)
    if abs_gain < minimal_effect_size:
        magnitude = "negligible"
    elif abs_gain < 3 * minimal_effect_size:
        magnitude = "small"
    else:
        magnitude = "meaningful"

    if uncertainty_status == "overlaps_zero":
        gain_claim = "inconclusive_gain"
        practical_interpretation = (
            "The gain interval overlaps zero; do not claim robust improvement over the control."
        )
    elif gain > 0 and magnitude in {"negligible", "small"}:
        gain_claim = "positive_but_small"
        practical_interpretation = (
            "The target exceeds the control, but the effect is small on this metric scale."
        )
    elif gain > 0:
        gain_claim = "positive_gain"
        practical_interpretation = (
            "The target shows additional signal beyond the reported control under this protocol."
        )
    elif gain < 0:
        gain_claim = "control_stronger"
        practical_interpretation = (
            "The control is stronger than the target under this protocol; raw target score should not "
            "be interpreted as architecture-specific evidence."
        )
    else:
        gain_claim = "no_point_gain"
        practical_interpretation = "The target and control are tied at the reported precision."

    return {
        **gain_row,
        "gain_ci_low": lo,
        "gain_ci_high": hi,
        "uncertainty_status": uncertainty_status,
        "effect_magnitude": magnitude,
        "gain_claim": gain_claim,
        "practical_interpretation": practical_interpretation,
        "minimal_effect_size": float(minimal_effect_size),
    }


def audit_interpretation_row(
    target_metric: float,
    control_metric: float,
    *,
    control: str | Sequence[str] | None = None,
    declared_role: str | None = None,
    gain_ci_low: float | None = None,
    gain_ci_high: float | None = None,
    higher_is_better: bool = True,
    minimal_effect_size: float = 0.02,
) -> dict[str, float | str]:
    """Return one combined control-semantics and gain-interpretation row."""
    role = classify_control_role(control, declared_role=declared_role)
    gain = interpret_gain(
        target_metric,
        control_metric,
        gain_ci_low=gain_ci_low,
        gain_ci_high=gain_ci_high,
        higher_is_better=higher_is_better,
        minimal_effect_size=minimal_effect_size,
    )
    if role["fairness_status"] == "diagnostic_only":
        combined = (
            "This row uses an oracle/future control. Treat it as a leakage diagnostic; "
            "do not use it as the strongest fair-control denominator."
        )
    elif role["fairness_status"] == "target_model_input":
        combined = "This row describes target-signal input and should not be counted as a shortcut control."
    else:
        combined = str(gain["practical_interpretation"])
    return {**role, **gain, "audit_interpretation": combined}
