"""P0-5A: numeric factor-value deduplication engine.

This module adapts the collaborator-owned
``research_core.factor_lab.similarity`` implementation to AMR's immutable
factor-value contract.  It deliberately does not persist results, expose an
API, change factor status, or make admission decisions.

The comparison is price/volume security-level only:

* align factor panels on ``date`` and ``code``;
* compute the mean daily cross-sectional Spearman (default) or Pearson
  correlation through the existing Factor Lab implementation;
* treat both positive and negative high correlation as similarity evidence;
* preserve factor, dataset, alignment, threshold, and issue-code evidence.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable

import pandas as pd

from research_core.factor_lab.similarity import find_similar_factors

from .evaluation_input_contract import (
    FactorRecord,
    FactorType,
    PriceVolumeBatch,
    ValueScope,
)


METHOD_VERSION = "value_check_v1"
COLLABORATOR_MIN_CROSS_SECTION_SIZE = 10
SUPPORTED_METHODS = frozenset({"spearman", "pearson"})


class NumericDedupStatus(str, Enum):
    """Whether enough comparisons ran to produce a usable result."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    NOT_RUN = "not_run"


class NumericDedupOutcome(str, Enum):
    """Duplicate conclusion, separate from execution status."""

    HIGH_SIMILARITY = "high_similarity"
    NOT_DUPLICATE = "not_duplicate"
    NOT_RUN = "not_run"


class NumericDedupContractError(ValueError):
    """Stable error raised when the numeric-dedup input contract is invalid."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class NumericDedupThresholds:
    """Configurable gates around the collaborator similarity calculation.

    ``threshold=0.7`` and the daily cross-section minimum of 10 preserve the
    existing Factor Lab behaviour.  The default date and coverage gates are
    compatibility defaults, not calibrated production admission thresholds.
    """

    threshold: float = 0.7
    method: str = "spearman"
    top_k: int = 5
    min_dates: int = 1
    min_key_coverage: float = 0.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not 0.0 <= self.threshold <= 1.0
        ):
            raise NumericDedupContractError(
                "INVALID_THRESHOLD", "threshold must be between 0 and 1"
            )
        if self.method not in SUPPORTED_METHODS:
            raise NumericDedupContractError(
                "UNSUPPORTED_METHOD",
                f"method must be one of {sorted(SUPPORTED_METHODS)}",
            )
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k < 1
        ):
            raise NumericDedupContractError("INVALID_TOP_K", "top_k must be >= 1")
        if (
            isinstance(self.min_dates, bool)
            or not isinstance(self.min_dates, int)
            or self.min_dates < 1
        ):
            raise NumericDedupContractError(
                "INVALID_MIN_DATES", "min_dates must be >= 1"
            )
        if (
            isinstance(self.min_key_coverage, bool)
            or not isinstance(self.min_key_coverage, (int, float))
            or not 0.0 <= self.min_key_coverage <= 1.0
        ):
            raise NumericDedupContractError(
                "INVALID_MIN_KEY_COVERAGE",
                "min_key_coverage must be between 0 and 1",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "method": self.method,
            "top_k": self.top_k,
            "min_dates": self.min_dates,
            "min_key_coverage": self.min_key_coverage,
            "min_cross_section_size": COLLABORATOR_MIN_CROSS_SECTION_SIZE,
        }


@dataclass(frozen=True)
class NumericDedupSubject:
    """One versioned factor panel bound to an explicit dataset snapshot."""

    factor_record: FactorRecord
    factor_values: PriceVolumeBatch
    dataset_id: str
    dataset_version: str | int

    def __post_init__(self) -> None:
        record = self.factor_record
        values = self.factor_values

        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise NumericDedupContractError(
                "MISSING_DATASET_ID", "dataset_id must be a non-empty string"
            )
        if isinstance(self.dataset_version, bool) or (
            isinstance(self.dataset_version, str)
            and not self.dataset_version.strip()
        ):
            raise NumericDedupContractError(
                "MISSING_DATASET_VERSION",
                "dataset_version must be a non-empty string or integer",
            )
        if not isinstance(self.dataset_version, (str, int)):
            raise NumericDedupContractError(
                "INVALID_DATASET_VERSION",
                "dataset_version must be a string or integer",
            )
        if isinstance(self.dataset_version, int) and self.dataset_version < 1:
            raise NumericDedupContractError(
                "INVALID_DATASET_VERSION",
                "integer dataset_version must be >= 1",
            )
        if record.factor_id != values.factor_id:
            raise NumericDedupContractError(
                "FACTOR_ID_MISMATCH",
                f"factor_id mismatch: {record.factor_id} vs {values.factor_id}",
            )
        if record.version != values.version:
            raise NumericDedupContractError(
                "FACTOR_VERSION_MISMATCH",
                f"factor version mismatch: {record.version} vs {values.version}",
            )
        if record.factor_type is not FactorType.PRICE_VOLUME:
            raise NumericDedupContractError(
                "NOT_APPLICABLE_FACTOR_TYPE",
                "numeric deduplication currently supports PRICE_VOLUME only",
            )
        if record.value_scope is not ValueScope.SECURITY_LEVEL:
            raise NumericDedupContractError(
                "NOT_APPLICABLE_VALUE_SCOPE",
                "numeric deduplication currently supports SECURITY_LEVEL only",
            )
        if record.factor_type is not values.factor_type:
            raise NumericDedupContractError(
                "FACTOR_TYPE_MISMATCH", "factor_record and factor_values differ"
            )
        if record.value_scope is not values.value_scope:
            raise NumericDedupContractError(
                "SCOPE_MISMATCH", "factor_record and factor_values differ"
            )
        if _normalize_frequency(record.frequency) != _normalize_frequency(
            values.frequency
        ):
            raise NumericDedupContractError(
                "FREQUENCY_MISMATCH",
                f"frequency mismatch: {record.frequency} vs {values.frequency}",
            )
        if (
            record.universe is not None
            and values.universe is not None
            and record.universe != values.universe
        ):
            raise NumericDedupContractError(
                "UNIVERSE_MISMATCH",
                f"universe mismatch: {record.universe} vs {values.universe}",
            )


@dataclass(frozen=True)
class NumericDedupResult:
    """Serializable, evidence-preserving result for one candidate factor."""

    status: NumericDedupStatus
    outcome: NumericDedupOutcome
    candidate_factor_id: str
    candidate_factor_version: str
    candidate_name: str
    candidate_dataset_id: str
    candidate_dataset_version: str | int
    candidate_source: str
    candidate_universe: str | None
    candidate_frequency: str
    threshold: float
    method: str
    has_duplicate: bool
    duplicate_count: int
    top_match: str | None
    top_match_factor_id: str | None
    top_correlation: float | None
    above_threshold: list[dict[str, Any]] = field(default_factory=list)
    top_matches: list[dict[str, Any]] = field(default_factory=list)
    total_compared: int = 0
    total_candidates: int = 0
    thresholds_used: dict[str, Any] = field(default_factory=dict)
    issue_codes: list[str] = field(default_factory=list)
    comparison_issues: list[dict[str, Any]] = field(default_factory=list)
    method_version: str = METHOD_VERSION
    completed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        for name in (
            "above_threshold",
            "top_matches",
            "thresholds_used",
            "issue_codes",
            "comparison_issues",
        ):
            object.__setattr__(self, name, copy.deepcopy(getattr(self, name)))

    def to_dict(self) -> dict[str, Any]:
        """Return the stable external ``value_check_result`` contract."""

        return {
            "status": self.status.value,
            "outcome": self.outcome.value,
            "method_version": self.method_version,
            "candidate_factor_id": self.candidate_factor_id,
            "candidate_factor_version": self.candidate_factor_version,
            "candidate_name": self.candidate_name,
            "candidate_dataset_id": self.candidate_dataset_id,
            "candidate_dataset_version": self.candidate_dataset_version,
            "candidate_source": self.candidate_source,
            "candidate_universe": self.candidate_universe,
            "candidate_frequency": self.candidate_frequency,
            "threshold": self.threshold,
            "method": self.method,
            "has_duplicate": self.has_duplicate,
            "duplicate_count": self.duplicate_count,
            "top_match": self.top_match,
            "top_match_factor_id": self.top_match_factor_id,
            "top_correlation": self.top_correlation,
            "above_threshold": copy.deepcopy(self.above_threshold),
            "top_matches": copy.deepcopy(self.top_matches),
            "total_compared": self.total_compared,
            "total_candidates": self.total_candidates,
            "thresholds_used": copy.deepcopy(self.thresholds_used),
            "issue_codes": list(self.issue_codes),
            "comparison_issues": copy.deepcopy(self.comparison_issues),
            "completed_at": self.completed_at,
        }


def run_value_check(
    candidate: NumericDedupSubject,
    existing: Iterable[NumericDedupSubject],
    thresholds: NumericDedupThresholds | None = None,
) -> NumericDedupResult:
    """Compare a candidate factor panel with existing factor panels.

    The function is pure with respect to its inputs and has no persistence or
    status-transition side effects.  ``horizon`` is intentionally absent:
    forward-return horizons belong to effectiveness evaluation, not factor
    value similarity.
    """

    config = thresholds or NumericDedupThresholds()
    candidates = sorted(
        list(existing),
        key=lambda item: (
            item.factor_record.factor_id,
            item.factor_record.version,
            item.dataset_id,
            item.factor_record.factor_name,
        ),
    )

    if not candidates:
        return _result(
            candidate,
            config,
            status=NumericDedupStatus.NOT_RUN,
            outcome=NumericDedupOutcome.NOT_RUN,
            total_candidates=0,
            issue_codes=["NO_COMPARISON_CANDIDATES"],
        )

    candidate_frame = _normalised_frame(candidate.factor_values)
    internal_candidate_name = "__amr_candidate_factor__"
    candidate_for_similarity = candidate_frame.rename(
        columns={"factor_value": internal_candidate_name}
    )

    existing_frames: dict[str, pd.DataFrame] = {}
    metadata: dict[str, tuple[NumericDedupSubject, dict[str, Any], list[str]]] = {}
    comparison_issues: list[dict[str, Any]] = []
    global_issues: list[str] = []

    for index, other in enumerate(candidates):
        alias = f"__amr_existing_{index:06d}__"
        issues: list[str] = []

        if (
            other.factor_record.factor_id == candidate.factor_record.factor_id
            and other.factor_record.version == candidate.factor_record.version
        ):
            issues.append("SELF_COMPARISON_SKIPPED")
            evidence = _empty_alignment_evidence(
                len(candidate_frame), len(other.factor_values.get_frame())
            )
        elif _normalize_frequency(
            other.factor_record.frequency
        ) != _normalize_frequency(candidate.factor_record.frequency):
            issues.append("FREQUENCY_MISMATCH")
            evidence = _empty_alignment_evidence(
                len(candidate_frame), len(other.factor_values.get_frame())
            )
        elif (
            candidate.factor_record.universe is not None
            and other.factor_record.universe is not None
            and candidate.factor_record.universe
            != other.factor_record.universe
        ):
            issues.append("UNIVERSE_MISMATCH")
            evidence = _empty_alignment_evidence(
                len(candidate_frame), len(other.factor_values.get_frame())
            )
        else:
            other_frame = _normalised_frame(other.factor_values)
            evidence, evidence_issues = _alignment_evidence(
                candidate_frame, other_frame
            )
            issues.extend(evidence_issues)
            if evidence["correlation_dates"]:
                correlation_dates = pd.to_datetime(evidence["correlation_dates"])
                comparable_frame = other_frame[
                    other_frame["date"].isin(correlation_dates)
                ]
                existing_frames[alias] = comparable_frame.rename(
                    columns={"factor_value": alias}
                )

        metadata[alias] = (other, evidence, issues)

    similarity_report: dict[str, Any]
    if existing_frames:
        similarity_report = find_similar_factors(
            candidate_for_similarity,
            internal_candidate_name,
            existing_frames,
            threshold=config.threshold,
            method=config.method,
            top_k=max(1, len(existing_frames)),
        )
    else:
        similarity_report = {"top_matches": []}

    computed_by_alias = {
        item["factor_name"]: item for item in similarity_report["top_matches"]
    }
    eligible_matches: list[dict[str, Any]] = []

    for alias, (other, evidence, issues) in metadata.items():
        raw_match = computed_by_alias.get(alias)
        if raw_match is None and not issues:
            issues.append("NONFINITE_CORRELATION")
        if raw_match is not None:
            if raw_match["n_dates"] < config.min_dates:
                issues.append("INSUFFICIENT_DATES")
            if (
                evidence["candidate_key_coverage"] < config.min_key_coverage
                or evidence["existing_key_coverage"] < config.min_key_coverage
            ):
                issues.append("LOW_KEY_COVERAGE")

        blocking = {
            "SELF_COMPARISON_SKIPPED",
            "FREQUENCY_MISMATCH",
            "UNIVERSE_MISMATCH",
            "NO_OVERLAPPING_KEYS",
            "NO_VALID_PAIRS",
            "INSUFFICIENT_CROSS_SECTION",
            "NONFINITE_CORRELATION",
            "INSUFFICIENT_DATES",
            "LOW_KEY_COVERAGE",
        }
        is_eligible = raw_match is not None and not blocking.intersection(issues)

        if is_eligible:
            eligible_matches.append(
                _enrich_match(raw_match, other, evidence, issues)
            )

        if issues:
            comparison_issues.append(
                {
                    "factor_id": other.factor_record.factor_id,
                    "factor_version": other.factor_record.version,
                    "factor_name": other.factor_record.factor_name,
                    "dataset_id": other.dataset_id,
                    "dataset_version": other.dataset_version,
                    "issue_codes": list(dict.fromkeys(issues)),
                    "alignment_evidence": copy.deepcopy(evidence),
                }
            )
            global_issues.extend(issues)

    eligible_matches.sort(
        key=lambda item: (
            -item["abs_correlation"],
            item["factor_id"],
            str(item["factor_version"]),
            item["dataset_id"],
        )
    )
    above_threshold = [
        item
        for item in eligible_matches
        if item["abs_correlation"] >= config.threshold
    ]
    top_matches = eligible_matches[: config.top_k]
    top_above = above_threshold[: config.top_k]

    if eligible_matches:
        status = (
            NumericDedupStatus.COMPLETED
            if len(eligible_matches) == len(candidates)
            else NumericDedupStatus.PARTIAL
        )
        outcome = (
            NumericDedupOutcome.HIGH_SIMILARITY
            if above_threshold
            else NumericDedupOutcome.NOT_DUPLICATE
        )
    else:
        status = NumericDedupStatus.NOT_RUN
        outcome = NumericDedupOutcome.NOT_RUN
        global_issues.append("NO_VALID_COMPARISONS")

    top = top_matches[0] if top_matches else None
    return _result(
        candidate,
        config,
        status=status,
        outcome=outcome,
        has_duplicate=bool(above_threshold),
        duplicate_count=len(above_threshold),
        top_match=top["factor_name"] if top else None,
        top_match_factor_id=top["factor_id"] if top else None,
        top_correlation=top["abs_correlation"] if top else None,
        above_threshold=top_above,
        top_matches=top_matches,
        total_compared=len(eligible_matches),
        total_candidates=len(candidates),
        issue_codes=list(dict.fromkeys(global_issues)),
        comparison_issues=comparison_issues,
    )


def _result(
    candidate: NumericDedupSubject,
    config: NumericDedupThresholds,
    *,
    status: NumericDedupStatus,
    outcome: NumericDedupOutcome,
    has_duplicate: bool = False,
    duplicate_count: int = 0,
    top_match: str | None = None,
    top_match_factor_id: str | None = None,
    top_correlation: float | None = None,
    above_threshold: list[dict[str, Any]] | None = None,
    top_matches: list[dict[str, Any]] | None = None,
    total_compared: int = 0,
    total_candidates: int = 0,
    issue_codes: list[str] | None = None,
    comparison_issues: list[dict[str, Any]] | None = None,
) -> NumericDedupResult:
    record = candidate.factor_record
    return NumericDedupResult(
        status=status,
        outcome=outcome,
        candidate_factor_id=record.factor_id,
        candidate_factor_version=record.version,
        candidate_name=record.factor_name,
        candidate_dataset_id=candidate.dataset_id,
        candidate_dataset_version=candidate.dataset_version,
        candidate_source=record.source,
        candidate_universe=record.universe,
        candidate_frequency=record.frequency,
        threshold=config.threshold,
        method=config.method,
        has_duplicate=has_duplicate,
        duplicate_count=duplicate_count,
        top_match=top_match,
        top_match_factor_id=top_match_factor_id,
        top_correlation=top_correlation,
        above_threshold=above_threshold or [],
        top_matches=top_matches or [],
        total_compared=total_compared,
        total_candidates=total_candidates,
        thresholds_used=config.to_dict(),
        issue_codes=issue_codes or [],
        comparison_issues=comparison_issues or [],
    )


def _normalised_frame(batch: PriceVolumeBatch) -> pd.DataFrame:
    frame = batch.get_frame()[["date", "code", "factor_value"]].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["factor_value"] = pd.to_numeric(frame["factor_value"], errors="coerce")
    return frame


def _alignment_evidence(
    candidate: pd.DataFrame,
    existing: pd.DataFrame,
) -> tuple[dict[str, Any], list[str]]:
    left = candidate.rename(columns={"factor_value": "candidate_value"})
    right = existing.rename(columns={"factor_value": "existing_value"})
    merged = left.merge(right, on=["date", "code"], how="inner")

    candidate_rows = len(left)
    existing_rows = len(right)
    key_matched_rows = len(merged)
    valid = merged.dropna(subset=["candidate_value", "existing_value"])
    valid_pair_rows = len(valid)

    valid_sizes = (
        valid.groupby("date").size() if valid_pair_rows else pd.Series(dtype=int)
    )
    eligible_dates = valid_sizes[
        valid_sizes >= COLLABORATOR_MIN_CROSS_SECTION_SIZE
    ].index
    eligible = valid[valid["date"].isin(eligible_dates)]

    candidate_constant_dates = 0
    existing_constant_dates = 0
    correlation_dates: list[str] = []
    if len(eligible):
        candidate_nunique = eligible.groupby("date")["candidate_value"].nunique()
        existing_nunique = eligible.groupby("date")["existing_value"].nunique()
        candidate_constant_dates = int((candidate_nunique <= 1).sum())
        existing_constant_dates = int((existing_nunique <= 1).sum())
        correlation_dates = [
            date.date().isoformat()
            for date in candidate_nunique.index[
                (candidate_nunique > 1) & (existing_nunique > 1)
            ]
        ]

    evidence = {
        "candidate_rows": candidate_rows,
        "existing_rows": existing_rows,
        "key_matched_rows": key_matched_rows,
        "valid_pair_rows": valid_pair_rows,
        "candidate_key_coverage": _ratio(key_matched_rows, candidate_rows),
        "existing_key_coverage": _ratio(key_matched_rows, existing_rows),
        "candidate_valid_pair_coverage": _ratio(valid_pair_rows, candidate_rows),
        "existing_valid_pair_coverage": _ratio(valid_pair_rows, existing_rows),
        "valid_dates": int(valid["date"].nunique()) if valid_pair_rows else 0,
        "eligible_cross_section_dates": len(eligible_dates),
        "correlation_dates": correlation_dates,
        "excluded_small_cross_section_dates": int(
            (valid_sizes < COLLABORATOR_MIN_CROSS_SECTION_SIZE).sum()
        ),
        "candidate_constant_dates": candidate_constant_dates,
        "existing_constant_dates": existing_constant_dates,
        "date_start": (
            correlation_dates[0] if correlation_dates else None
        ),
        "date_end": (
            correlation_dates[-1] if correlation_dates else None
        ),
    }

    issues: list[str] = []
    if key_matched_rows == 0:
        issues.append("NO_OVERLAPPING_KEYS")
    elif valid_pair_rows == 0:
        issues.append("NO_VALID_PAIRS")
    else:
        if valid_pair_rows < key_matched_rows:
            issues.append("MISSING_VALUES_DROPPED")
        if not len(eligible_dates):
            issues.append("INSUFFICIENT_CROSS_SECTION")
        if candidate_constant_dates:
            issues.append("CONSTANT_CANDIDATE_VALUES")
        if existing_constant_dates:
            issues.append("CONSTANT_EXISTING_VALUES")
    return evidence, issues


def _empty_alignment_evidence(
    candidate_rows: int, existing_rows: int
) -> dict[str, Any]:
    return {
        "candidate_rows": candidate_rows,
        "existing_rows": existing_rows,
        "key_matched_rows": 0,
        "valid_pair_rows": 0,
        "candidate_key_coverage": 0.0,
        "existing_key_coverage": 0.0,
        "candidate_valid_pair_coverage": 0.0,
        "existing_valid_pair_coverage": 0.0,
        "valid_dates": 0,
        "eligible_cross_section_dates": 0,
        "correlation_dates": [],
        "excluded_small_cross_section_dates": 0,
        "candidate_constant_dates": 0,
        "existing_constant_dates": 0,
        "date_start": None,
        "date_end": None,
    }


def _enrich_match(
    raw_match: dict[str, Any],
    subject: NumericDedupSubject,
    evidence: dict[str, Any],
    issues: list[str],
) -> dict[str, Any]:
    record = subject.factor_record
    return {
        "factor_id": record.factor_id,
        "factor_version": record.version,
        "factor_name": record.factor_name,
        "dataset_id": subject.dataset_id,
        "dataset_version": subject.dataset_version,
        "source": record.source,
        "universe": record.universe,
        "frequency": record.frequency,
        "mean_correlation": raw_match["mean_correlation"],
        "std_correlation": raw_match["std_correlation"],
        "abs_correlation": raw_match["abs_correlation"],
        "n_dates": raw_match["n_dates"],
        "alignment_evidence": copy.deepcopy(evidence),
        "issue_codes": list(dict.fromkeys(issues)),
    }


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _normalize_frequency(value: str) -> str:
    aliases = {
        "d": "daily",
        "day": "daily",
        "daily": "daily",
        "w": "weekly",
        "week": "weekly",
        "weekly": "weekly",
        "m": "monthly",
        "month": "monthly",
        "monthly": "monthly",
        "q": "quarterly",
        "quarter": "quarterly",
        "quarterly": "quarterly",
        "y": "yearly",
        "year": "yearly",
        "yearly": "yearly",
    }
    normalized = value.strip().lower()
    return aliases.get(normalized, normalized)
