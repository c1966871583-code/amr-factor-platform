"""Explicit look-ahead leakage detection for price-volume factor values.

The detector compares two already-computed factor-value batches.  The caller
is responsible for producing the second batch by perturbing only inputs after
``cutoff_date`` and recomputing the same registered factor.  This module never
executes factor formulas or user code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from .evaluation_input_contract import PriceVolumeBatch


class LeakageStatus(str, Enum):
    """Outcome of a future-input perturbation comparison."""

    PASS = "PASS"
    LEAKAGE_DETECTED = "LEAKAGE_DETECTED"
    NOT_RUN = "NOT_RUN"


@dataclass(frozen=True)
class LeakageAffectedKey:
    """One historical key whose value changed beyond the configured tolerance."""

    date: str
    code: str
    baseline_value: float | None
    perturbed_value: float | None
    absolute_difference: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "date": self.date,
            "code": self.code,
            "baseline_value": self.baseline_value,
            "perturbed_value": self.perturbed_value,
            "absolute_difference": self.absolute_difference,
        }


@dataclass(frozen=True)
class FutureLeakageResult:
    """Fail-closed result for an explicit future-data leakage experiment."""

    factor_id: str
    cutoff_date: str
    status: LeakageStatus
    compared_count: int = 0
    pre_cutoff_changed_count: int = 0
    post_cutoff_changed_count: int = 0
    max_abs_difference: float | None = None
    affected_keys: list[LeakageAffectedKey] = field(default_factory=list)
    issue_codes: list[str] = field(default_factory=list)
    atol: float = 1e-12
    rtol: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "affected_keys", list(self.affected_keys))
        object.__setattr__(self, "issue_codes", list(self.issue_codes))

    @property
    def evaluated(self) -> bool:
        return self.status is not LeakageStatus.NOT_RUN

    def to_dict(self) -> dict[str, object]:
        return {
            "factor_id": self.factor_id,
            "cutoff_date": self.cutoff_date,
            "status": self.status.value,
            "evaluated": self.evaluated,
            "compared_count": self.compared_count,
            "pre_cutoff_changed_count": self.pre_cutoff_changed_count,
            "post_cutoff_changed_count": self.post_cutoff_changed_count,
            "max_abs_difference": self.max_abs_difference,
            "affected_keys": [item.to_dict() for item in self.affected_keys],
            "issue_codes": list(self.issue_codes),
            "atol": self.atol,
            "rtol": self.rtol,
        }


_IDENTITY_FIELDS = (
    "factor_id",
    "factor_type",
    "value_scope",
    "version",
    "frequency",
    "universe",
    "schema_version",
)


def _validate_cutoff_date(value: str) -> tuple[str, pd.Timestamp]:
    if not isinstance(value, str):
        raise ValueError("cutoff_date must be a YYYY-MM-DD string")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("cutoff_date must be a valid YYYY-MM-DD date") from exc
    canonical = parsed.isoformat()
    if value != canonical:
        raise ValueError("cutoff_date must use canonical YYYY-MM-DD format")
    return canonical, pd.Timestamp(parsed)


def _validate_tolerance(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative number")
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return resolved


def _validate_max_affected_keys(value: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < 0
    ):
        raise ValueError("max_affected_keys must be a non-negative integer")
    return int(value)


def _batch_identity_matches(
    baseline: PriceVolumeBatch,
    perturbed: PriceVolumeBatch,
) -> bool:
    return all(
        getattr(baseline, field_name) == getattr(perturbed, field_name)
        for field_name in _IDENTITY_FIELDS
    )


def _keyed_values(
    batch: PriceVolumeBatch,
) -> dict[tuple[pd.Timestamp, Any], float] | None:
    frame = batch.get_frame()
    parsed_dates = pd.to_datetime(
        frame["date"],
        format="%Y-%m-%d",
        errors="raise",
    ).dt.normalize()

    keyed: dict[tuple[pd.Timestamp, Any], float] = {}
    for parsed_date, code, value in zip(
        parsed_dates,
        frame["code"],
        frame["factor_value"],
    ):
        key = (parsed_date, code)
        if key in keyed:
            # Normalisation must not silently collapse distinct source keys.
            return None
        keyed[key] = float(value)
    return keyed


def _key_sort_value(key: tuple[pd.Timestamp, Any]) -> tuple[object, ...]:
    parsed_date, code = key
    return parsed_date, type(code).__name__, repr(code)


def _finite_number_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _absolute_difference(
    baseline_value: float,
    perturbed_value: float,
) -> float | None:
    if not (math.isfinite(baseline_value) and math.isfinite(perturbed_value)):
        return None
    return abs(perturbed_value - baseline_value)


def _not_run_result(
    *,
    factor_id: str,
    cutoff_date: str,
    issue_code: str,
    atol: float,
    rtol: float,
) -> FutureLeakageResult:
    return FutureLeakageResult(
        factor_id=factor_id,
        cutoff_date=cutoff_date,
        status=LeakageStatus.NOT_RUN,
        issue_codes=[issue_code],
        atol=atol,
        rtol=rtol,
    )


def detect_future_data_leakage(
    baseline: PriceVolumeBatch,
    perturbed: PriceVolumeBatch,
    *,
    cutoff_date: str,
    atol: Real = 1e-12,
    rtol: Real = 0.0,
    max_affected_keys: int = 20,
) -> FutureLeakageResult:
    """Compare baseline and future-perturbed factor values.

    ``compared_count`` counts keys on or before ``cutoff_date``.  A historical
    value change beyond ``atol + rtol * abs(perturbed_value)`` produces
    ``LEAKAGE_DETECTED``.  Changes strictly after the cutoff are expected and
    recorded without failing the check.

    Batch-identity mismatch, key mismatch, normalised-key collision, or a lack
    of historical observations returns ``NOT_RUN`` so incomplete evidence
    cannot be mistaken for a pass.
    """
    if not isinstance(baseline, PriceVolumeBatch):
        raise TypeError("baseline must be a PriceVolumeBatch")
    if not isinstance(perturbed, PriceVolumeBatch):
        raise TypeError("perturbed must be a PriceVolumeBatch")

    canonical_cutoff, cutoff_timestamp = _validate_cutoff_date(cutoff_date)
    resolved_atol = _validate_tolerance(atol, "atol")
    resolved_rtol = _validate_tolerance(rtol, "rtol")
    affected_limit = _validate_max_affected_keys(max_affected_keys)

    if not _batch_identity_matches(baseline, perturbed):
        return _not_run_result(
            factor_id=baseline.factor_id,
            cutoff_date=canonical_cutoff,
            issue_code="LEAKAGE_BATCH_IDENTITY_MISMATCH",
            atol=resolved_atol,
            rtol=resolved_rtol,
        )

    baseline_values = _keyed_values(baseline)
    perturbed_values = _keyed_values(perturbed)
    if (
        baseline_values is None
        or perturbed_values is None
        or baseline_values.keys() != perturbed_values.keys()
    ):
        return _not_run_result(
            factor_id=baseline.factor_id,
            cutoff_date=canonical_cutoff,
            issue_code="LEAKAGE_KEY_MISMATCH",
            atol=resolved_atol,
            rtol=resolved_rtol,
        )

    ordered_keys = sorted(baseline_values, key=_key_sort_value)
    pre_cutoff_keys = [
        key for key in ordered_keys if key[0] <= cutoff_timestamp
    ]
    if not pre_cutoff_keys:
        return _not_run_result(
            factor_id=baseline.factor_id,
            cutoff_date=canonical_cutoff,
            issue_code="NO_PRE_CUTOFF_OBSERVATIONS",
            atol=resolved_atol,
            rtol=resolved_rtol,
        )

    changed_pre_cutoff: list[
        tuple[tuple[pd.Timestamp, Any], float, float, float | None]
    ] = []
    post_cutoff_changed_count = 0
    for key in ordered_keys:
        baseline_value = baseline_values[key]
        perturbed_value = perturbed_values[key]
        unchanged = bool(
            np.isclose(
                baseline_value,
                perturbed_value,
                atol=resolved_atol,
                rtol=resolved_rtol,
                equal_nan=True,
            )
        )
        if unchanged:
            continue

        difference = _absolute_difference(baseline_value, perturbed_value)
        if key[0] <= cutoff_timestamp:
            changed_pre_cutoff.append(
                (key, baseline_value, perturbed_value, difference)
            )
        else:
            post_cutoff_changed_count += 1

    affected_keys = [
        LeakageAffectedKey(
            date=key[0].date().isoformat(),
            code=str(key[1]),
            baseline_value=_finite_number_or_none(baseline_value),
            perturbed_value=_finite_number_or_none(perturbed_value),
            absolute_difference=difference,
        )
        for key, baseline_value, perturbed_value, difference
        in changed_pre_cutoff[:affected_limit]
    ]
    finite_differences = [
        item[3] for item in changed_pre_cutoff if item[3] is not None
    ]
    leakage_detected = bool(changed_pre_cutoff)
    return FutureLeakageResult(
        factor_id=baseline.factor_id,
        cutoff_date=canonical_cutoff,
        status=(
            LeakageStatus.LEAKAGE_DETECTED
            if leakage_detected
            else LeakageStatus.PASS
        ),
        compared_count=len(pre_cutoff_keys),
        pre_cutoff_changed_count=len(changed_pre_cutoff),
        post_cutoff_changed_count=post_cutoff_changed_count,
        max_abs_difference=(
            max(finite_differences) if finite_differences else None
        ),
        affected_keys=affected_keys,
        issue_codes=(
            ["LOOKAHEAD_LEAKAGE_DETECTED"] if leakage_detected else []
        ),
        atol=resolved_atol,
        rtol=resolved_rtol,
    )
