"""Financial factor point-in-time alignment and effectiveness evaluation.

This module consumes the frozen ``FinancialBatch`` contract.  It never
executes submitted formulas and never mutates bundle inputs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from .evaluation_alignment import (
    AlignedEvaluationData,
    AlignmentReport,
    GateResult,
    GateStatus,
    GateThresholds,
)
from .evaluation_core import (
    SecurityLevelEvaluationResult,
    evaluate_price_volume_security_level,
)
from .evaluation_input_contract import (
    EvaluationInputBundle,
    FactorType,
    ValidationIssue,
    ValidationSeverity,
    ValueScope,
)


@dataclass(frozen=True)
class FinancialEvaluationConfig:
    """First-version policy for low-frequency financial evaluation."""

    evaluation_schedule: str = "month_end"
    max_data_age_days: int | None = 550
    mad_threshold: float | None = 3.0
    thresholds: GateThresholds = field(
        default_factory=lambda: GateThresholds(
            min_valid_pair_ratio=0.5,
            min_observations=100,
            min_dates=12,
            min_cross_section_size=20,
            max_factor_missing_ratio=0.5,
            max_return_missing_ratio=0.5,
        )
    )
    min_cross_section_size: int = 5
    quantiles: int = 5
    stability_window: int = 24
    stability_step: int = 6

    def __post_init__(self) -> None:
        if self.evaluation_schedule != "month_end":
            raise ValueError("evaluation_schedule must be 'month_end'")
        if self.max_data_age_days is not None and self.max_data_age_days < 0:
            raise ValueError("max_data_age_days must be non-negative or None")
        if self.mad_threshold is not None and self.mad_threshold <= 0:
            raise ValueError("mad_threshold must be positive or None")
        if self.min_cross_section_size < 2:
            raise ValueError("min_cross_section_size must be >= 2")
        if self.quantiles < 2:
            raise ValueError("quantiles must be >= 2")
        if self.stability_window < 1 or self.stability_step < 1:
            raise ValueError("stability_window and stability_step must be positive")


@dataclass(frozen=True)
class FinancialFormationContext:
    """Versioned evaluation calendar and point-in-time universe for track M.

    The calendar and universe are intentionally supplied independently from
    ``ForwardReturnBatch`` so missing labels cannot change factor formation.
    """

    evaluation_dates: tuple[str, ...]
    universe_membership: pd.DataFrame
    calendar_source: str
    calendar_version: str
    universe_source: str
    universe_version: str
    cutoff: str | None = None

    def __post_init__(self) -> None:
        if not self.evaluation_dates:
            raise ValueError("evaluation_dates must be non-empty")
        for name in (
            "calendar_source",
            "calendar_version",
            "universe_source",
            "universe_version",
        ):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be non-empty")

        parsed = pd.to_datetime(
            pd.Series(list(self.evaluation_dates)),
            format="%Y-%m-%d",
            errors="raise",
        )
        normalized_dates = tuple(item.strftime("%Y-%m-%d") for item in parsed)
        if len(set(normalized_dates)) != len(normalized_dates):
            raise ValueError("evaluation_dates must be unique")
        if tuple(sorted(normalized_dates)) != normalized_dates:
            raise ValueError("evaluation_dates must be sorted")

        universe = self.universe_membership.copy()
        missing = [
            column for column in ("date", "code") if column not in universe.columns
        ]
        if missing:
            raise ValueError(f"universe_membership missing columns: {missing}")
        if universe[["date", "code"]].isna().any().any():
            raise ValueError("universe_membership date/code must be non-null")
        universe["date"] = pd.to_datetime(
            universe["date"], format="%Y-%m-%d", errors="raise"
        ).dt.strftime("%Y-%m-%d")
        universe["code"] = universe["code"].astype(str)
        if (universe["code"].str.strip() == "").any():
            raise ValueError("universe_membership code must be non-empty")
        if universe.duplicated(["date", "code"]).any():
            raise ValueError("universe_membership contains duplicate date/code")
        unexpected_dates = sorted(set(universe["date"]) - set(normalized_dates))
        if unexpected_dates:
            raise ValueError(
                "universe_membership contains dates outside evaluation_dates: "
                f"{unexpected_dates}"
            )
        missing_dates = sorted(set(normalized_dates) - set(universe["date"]))
        if missing_dates:
            raise ValueError(
                "universe_membership has no members for evaluation dates: "
                f"{missing_dates}"
            )

        universe = universe[["date", "code"]].sort_values(
            ["date", "code"], kind="stable"
        ).reset_index(drop=True)
        object.__setattr__(self, "evaluation_dates", normalized_dates)
        object.__setattr__(self, "universe_membership", universe)

    def get_universe_membership(self) -> pd.DataFrame:
        return self.universe_membership.copy()

    def fingerprint(self) -> str:
        payload = {
            "evaluation_dates": list(self.evaluation_dates),
            "universe_membership": self.universe_membership.to_dict("records"),
            "calendar_source": self.calendar_source,
            "calendar_version": self.calendar_version,
            "universe_source": self.universe_source,
            "universe_version": self.universe_version,
            "cutoff": self.cutoff,
        }
        return _sha256_json(payload)


@dataclass(frozen=True)
class FinancialTimingAudit:
    source_rows: int = 0
    scheduled_dates: list[str] = field(default_factory=list)
    selected_snapshot_rows: int = 0
    future_rows_excluded: int = 0
    stale_rows_excluded: int = 0
    revision_rows_collapsed: int = 0
    superseded_report_period_rows: int = 0
    missing_factor_rows: int = 0
    formation_context_fingerprint: str | None = None
    source_snapshot_fingerprint: str | None = None
    lineage_row_count: int = 0
    lineage_fingerprint: str | None = None
    issue_codes: list[str] = field(default_factory=list)
    _lineage_frame: pd.DataFrame = field(
        default_factory=pd.DataFrame,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "scheduled_dates", list(self.scheduled_dates))
        object.__setattr__(self, "issue_codes", list(self.issue_codes))
        object.__setattr__(self, "_lineage_frame", self._lineage_frame.copy())

    def get_lineage_frame(self) -> pd.DataFrame:
        return self._lineage_frame.copy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_rows": self.source_rows,
            "scheduled_dates": list(self.scheduled_dates),
            "selected_snapshot_rows": self.selected_snapshot_rows,
            "future_rows_excluded": self.future_rows_excluded,
            "stale_rows_excluded": self.stale_rows_excluded,
            "revision_rows_collapsed": self.revision_rows_collapsed,
            "superseded_report_period_rows": self.superseded_report_period_rows,
            "missing_factor_rows": self.missing_factor_rows,
            "formation_context_fingerprint": self.formation_context_fingerprint,
            "source_snapshot_fingerprint": self.source_snapshot_fingerprint,
            "lineage_row_count": self.lineage_row_count,
            "lineage_fingerprint": self.lineage_fingerprint,
            "issue_codes": list(self.issue_codes),
        }


@dataclass(frozen=True)
class FinancialEvaluationRun:
    alignment_report: AlignmentReport
    gate_result: GateResult
    evaluation_result: SecurityLevelEvaluationResult
    timing_audit: FinancialTimingAudit

    def to_dict(self) -> dict[str, Any]:
        return {
            "alignment_report": _alignment_report_to_dict(self.alignment_report),
            "gate_result": _gate_result_to_dict(self.gate_result),
            "evaluation_result": self.evaluation_result.to_dict(),
            "financial_timing_audit": self.timing_audit.to_dict(),
        }


def align_financial_bundle(
    bundle: EvaluationInputBundle,
    *,
    horizon: str,
    config: FinancialEvaluationConfig | None = None,
    formation_context: FinancialFormationContext | None = None,
) -> tuple[
    AlignedEvaluationData | None,
    AlignmentReport,
    GateResult,
    FinancialTimingAudit,
]:
    """Create monthly PIT financial cross-sections and align future returns."""

    policy = config or FinancialEvaluationConfig()
    rec = bundle.factor_record
    fv = bundle.factor_values
    fr = bundle.forward_returns

    if rec.factor_type is not FactorType.FINANCIAL:
        report = _empty_report(rec.factor_id, rec.factor_type.value, None, horizon)
        gate = GateResult(
            factor_id=rec.factor_id,
            overall_status=GateStatus.NOT_APPLICABLE,
            errors=[
                _issue(
                    "NOT_APPLICABLE_FACTOR_TYPE",
                    f"Financial evaluator requires FINANCIAL, got {rec.factor_type.value}",
                    ValidationSeverity.ERROR,
                )
            ],
            not_run_reasons={
                "financial_evaluation": f"factor_type={rec.factor_type.value}"
            },
            thresholds_used=policy.thresholds.to_dict(),
            alignment_report=report,
        )
        return None, report, gate, FinancialTimingAudit()

    if rec.value_scope is not ValueScope.SECURITY_LEVEL:
        report = _empty_report(rec.factor_id, rec.factor_type.value, None, horizon)
        gate = GateResult(
            factor_id=rec.factor_id,
            overall_status=GateStatus.NOT_APPLICABLE,
            errors=[
                _issue(
                    "NOT_APPLICABLE_VALUE_SCOPE",
                    "Financial evaluator requires SECURITY_LEVEL",
                    ValidationSeverity.ERROR,
                )
            ],
            not_run_reasons={
                "financial_evaluation": f"value_scope={rec.value_scope.value}"
            },
            thresholds_used=policy.thresholds.to_dict(),
            alignment_report=report,
        )
        return None, report, gate, FinancialTimingAudit()

    if fr is None:
        report = _empty_report(rec.factor_id, rec.factor_type.value, None, horizon)
        gate = GateResult(
            factor_id=rec.factor_id,
            overall_status=GateStatus.NOT_RUN,
            not_run_reasons={"financial_evaluation": "no_forward_returns"},
            thresholds_used=policy.thresholds.to_dict(),
            alignment_report=report,
        )
        return None, report, gate, FinancialTimingAudit()

    horizon_int = _parse_horizon(horizon)
    return_frame = fr.get_frame()
    if horizon_int is None:
        return _horizon_not_run(bundle, horizon, policy, "invalid horizon")
    selected_returns = return_frame[
        return_frame["horizon"].astype(str) == str(horizon_int)
    ].copy()
    if selected_returns.empty:
        return _horizon_not_run(bundle, horizon, policy, "horizon not found")

    selected_returns["date"] = pd.to_datetime(
        selected_returns["date"], errors="raise"
    )
    scheduled_dates = (
        [
            pd.Timestamp(item)
            for item in formation_context.evaluation_dates
        ]
        if formation_context is not None
        else _month_end_dates(selected_returns["date"])
    )
    selected_returns = selected_returns[
        selected_returns["date"].isin(scheduled_dates)
    ].copy()

    source = fv.get_frame()
    source["report_period"] = pd.to_datetime(
        source["report_period"], errors="raise"
    )
    source["publish_date"] = pd.to_datetime(
        source["publish_date"], errors="raise"
    )
    source["effective_date"] = pd.to_datetime(
        source["effective_date"], errors="raise"
    )

    snapshots: list[pd.DataFrame] = []
    future_excluded = 0
    stale_excluded = 0
    revisions_collapsed = 0
    superseded_periods = 0
    missing_factor_rows = 0
    for evaluation_date in scheduled_dates:
        eligible_mask = source["effective_date"] <= evaluation_date
        future_excluded += int((~eligible_mask).sum())
        eligible = source.loc[eligible_mask].copy()
        if eligible.empty:
            continue

        before_revision = len(eligible)
        eligible = (
            eligible.sort_values(
                ["code", "report_period", "effective_date", "publish_date"],
                kind="stable",
            )
            .drop_duplicates(["code", "report_period"], keep="last")
        )
        revisions_collapsed += before_revision - len(eligible)

        before_latest_period = len(eligible)
        eligible = (
            eligible.sort_values(
                ["code", "report_period", "effective_date"],
                kind="stable",
            )
            .drop_duplicates(["code"], keep="last")
        )
        superseded_periods += before_latest_period - len(eligible)

        eligible["data_age_days"] = (
            evaluation_date - eligible["report_period"]
        ).dt.days
        if policy.max_data_age_days is not None:
            stale_mask = eligible["data_age_days"] > policy.max_data_age_days
            stale_excluded += int(stale_mask.sum())
            eligible = eligible.loc[~stale_mask].copy()
        if eligible.empty:
            continue

        missing_factor_rows += int(eligible["factor_value"].isna().sum())
        eligible["raw_factor_value"] = eligible["factor_value"]
        if policy.mad_threshold is not None:
            eligible["factor_value"] = _mad_winsorize(
                eligible["factor_value"], policy.mad_threshold
            )
        eligible["date"] = evaluation_date
        snapshots.append(eligible)

    selected_snapshot = (
        pd.concat(snapshots, ignore_index=True)
        if snapshots
        else pd.DataFrame(
            columns=[
                "date",
                "code",
                "factor_value",
                "raw_factor_value",
                "report_period",
                "publish_date",
                "effective_date",
                "data_age_days",
            ]
        )
    )
    if formation_context is not None:
        formation_grid = formation_context.get_universe_membership()
        formation_grid["date"] = pd.to_datetime(
            formation_grid["date"], errors="raise"
        )
        snapshot = formation_grid.merge(
            selected_snapshot,
            on=["date", "code"],
            how="left",
            validate="one_to_one",
        )
        missing_factor_rows = int(snapshot["factor_value"].isna().sum())
    else:
        snapshot = selected_snapshot

    audit_issues: list[str] = []
    if stale_excluded:
        audit_issues.append("STALE_FINANCIAL_DATA_EXCLUDED")
    if future_excluded:
        audit_issues.append("FUTURE_FINANCIAL_DATA_EXCLUDED")
    if revisions_collapsed:
        audit_issues.append("FINANCIAL_REVISIONS_RESOLVED")
    if superseded_periods:
        audit_issues.append("SUPERSEDED_REPORT_PERIODS_EXCLUDED")
    if formation_context is None:
        audit_issues.append("EVALUATION_CALENDAR_DERIVED_FROM_LABELS")
    else:
        audit_issues.append("INDEPENDENT_FORMATION_CONTEXT_APPLIED")
    if selected_snapshot.empty:
        audit_issues.append("NO_PIT_FINANCIAL_SNAPSHOTS")
    source_snapshot_fingerprint = _financial_source_fingerprint(bundle, source)
    audit = FinancialTimingAudit(
        source_rows=len(source),
        scheduled_dates=[item.strftime("%Y-%m-%d") for item in scheduled_dates],
        selected_snapshot_rows=len(selected_snapshot),
        future_rows_excluded=future_excluded,
        stale_rows_excluded=stale_excluded,
        revision_rows_collapsed=revisions_collapsed,
        superseded_report_period_rows=superseded_periods,
        missing_factor_rows=missing_factor_rows,
        formation_context_fingerprint=(
            formation_context.fingerprint()
            if formation_context is not None
            else None
        ),
        source_snapshot_fingerprint=source_snapshot_fingerprint,
        issue_codes=audit_issues,
    )

    return _align_snapshot_to_returns(
        bundle,
        snapshot,
        selected_returns,
        horizon,
        policy,
        audit,
        formation_context=formation_context,
    )


def evaluate_financial_bundle(
    bundle: EvaluationInputBundle,
    *,
    horizon: str,
    config: FinancialEvaluationConfig | None = None,
    formation_context: FinancialFormationContext | None = None,
) -> FinancialEvaluationRun:
    """Run financial PIT alignment and reuse the common evaluation result."""

    policy = config or FinancialEvaluationConfig()
    aligned, report, gate, audit = align_financial_bundle(
        bundle,
        horizon=horizon,
        config=policy,
        formation_context=formation_context,
    )
    result = evaluate_price_volume_security_level(
        aligned,
        report,
        gate,
        min_cross_section_size=policy.min_cross_section_size,
        quantiles=policy.quantiles,
        stability_window=policy.stability_window,
        stability_step=policy.stability_step,
        allowed_factor_types=("financial",),
    )
    return FinancialEvaluationRun(
        alignment_report=report,
        gate_result=gate,
        evaluation_result=result,
        timing_audit=audit,
    )


def _align_snapshot_to_returns(
    bundle: EvaluationInputBundle,
    snapshot: pd.DataFrame,
    selected_returns: pd.DataFrame,
    horizon: str,
    policy: FinancialEvaluationConfig,
    audit: FinancialTimingAudit,
    *,
    formation_context: FinancialFormationContext | None,
) -> tuple[
    AlignedEvaluationData | None,
    AlignmentReport,
    GateResult,
    FinancialTimingAudit,
]:
    rec = bundle.factor_record
    fr = bundle.forward_returns
    assert fr is not None

    merged = snapshot.merge(
        selected_returns,
        on=["date", "code"],
        how="outer",
        indicator=True,
        suffixes=("", "_ret"),
    )
    both = merged.loc[merged["_merge"] == "both"].copy()
    valid_mask = (
        both["factor_value"].notna()
        & both["forward_return"].notna()
        & np.isfinite(pd.to_numeric(both["factor_value"], errors="coerce"))
        & np.isfinite(pd.to_numeric(both["forward_return"], errors="coerce"))
    )
    valid_pairs = both.loc[valid_mask].copy()

    original_rows = len(snapshot)
    selected_return_rows = len(selected_returns)
    key_matched_rows = len(both)
    valid_pair_rows = len(valid_pairs)
    unmatched_factor_rows = int((merged["_merge"] == "left_only").sum())
    unmatched_return_rows = int((merged["_merge"] == "right_only").sum())
    valid_pair_ratio = valid_pair_rows / original_rows if original_rows else 0.0
    financial_coverage_ratio = (
        valid_pair_rows / original_rows
        if formation_context is not None and original_rows
        else (
            valid_pair_rows / selected_return_rows
            if selected_return_rows
            else 0.0
        )
    )
    factor_missing_ratio = (
        float(snapshot["factor_value"].isna().mean())
        if formation_context is not None and original_rows
        else (
            1.0 - both["factor_value"].notna().sum() / key_matched_rows
            if key_matched_rows
            else 0.0
        )
    )
    return_missing_ratio = (
        float(
            merged.loc[
                merged["_merge"] != "right_only",
                "forward_return",
            ].isna().mean()
        )
        if formation_context is not None and original_rows
        else 0.0
        if key_matched_rows == 0
        else 1.0 - both["forward_return"].notna().sum() / key_matched_rows
    )
    audit = _attach_lineage(
        bundle,
        merged,
        audit,
        formation_context=formation_context,
    )
    per_date = {
        str(key): int(value)
        for key, value in valid_pairs.groupby("date").size().to_dict().items()
    }
    issue_codes = list(audit.issue_codes)
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    infos: list[ValidationIssue] = []

    if snapshot.empty or snapshot["factor_value"].notna().sum() == 0:
        errors.append(
            _issue(
                "NO_PIT_FINANCIAL_SNAPSHOTS",
                "No usable point-in-time financial snapshots",
                ValidationSeverity.ERROR,
            )
        )
    if key_matched_rows == 0:
        errors.append(
            _issue(
                "ALIGNMENT_NO_MATCH",
                "No financial snapshot keys match forward returns",
                ValidationSeverity.ERROR,
            )
        )
        issue_codes.append("ALIGNMENT_NO_MATCH")
    if key_matched_rows > 0 and valid_pair_rows == 0:
        errors.append(
            _issue(
                "NO_VALID_PAIRS",
                "All matched financial factor/return pairs are missing or non-finite",
                ValidationSeverity.ERROR,
            )
        )
        issue_codes.append("NO_VALID_PAIRS")
    if valid_pair_rows:
        if valid_pairs["factor_value"].nunique() <= 1:
            errors.append(
                _issue(
                    "FACTOR_CONSTANT",
                    "All valid financial factor values are identical",
                    ValidationSeverity.ERROR,
                )
            )
            issue_codes.append("FACTOR_CONSTANT")
        if valid_pair_rows < policy.thresholds.min_observations:
            errors.append(
                _issue(
                    "INSUFFICIENT_OBSERVATIONS",
                    (
                        f"valid_pairs={valid_pair_rows} < "
                        f"min={policy.thresholds.min_observations}"
                    ),
                    ValidationSeverity.ERROR,
                    row_count=valid_pair_rows,
                )
            )
            issue_codes.append("INSUFFICIENT_OBSERVATIONS")
        if financial_coverage_ratio < policy.thresholds.min_valid_pair_ratio:
            warnings.append(
                _issue(
                    "FINANCIAL_COVERAGE_LOW",
                    (
                        f"financial_coverage_ratio={financial_coverage_ratio:.4f} < "
                        f"min={policy.thresholds.min_valid_pair_ratio}"
                    ),
                    ValidationSeverity.WARNING,
                )
            )
            issue_codes.append("FINANCIAL_COVERAGE_LOW")
        valid_dates = int(valid_pairs["date"].nunique())
        if valid_dates < policy.thresholds.min_dates:
            warnings.append(
                _issue(
                    "INSUFFICIENT_DATES",
                    f"valid_dates={valid_dates} < min={policy.thresholds.min_dates}",
                    ValidationSeverity.WARNING,
                )
            )
            issue_codes.append("INSUFFICIENT_DATES")
        minimum_cross_section = int(valid_pairs.groupby("date").size().min())
        if minimum_cross_section < policy.thresholds.min_cross_section_size:
            warnings.append(
                _issue(
                    "LOW_CROSS_SECTION",
                    (
                        f"min cross-section={minimum_cross_section} < "
                        f"min={policy.thresholds.min_cross_section_size}"
                    ),
                    ValidationSeverity.WARNING,
                )
            )
            issue_codes.append("LOW_CROSS_SECTION")
    if factor_missing_ratio > policy.thresholds.max_factor_missing_ratio:
        warnings.append(
            _issue(
                "FACTOR_MISSING_RATIO_HIGH",
                (
                    f"factor_missing_ratio={factor_missing_ratio:.4f} > "
                    f"max={policy.thresholds.max_factor_missing_ratio}"
                ),
                ValidationSeverity.WARNING,
            )
        )
        issue_codes.append("FACTOR_MISSING_RATIO_HIGH")
    if return_missing_ratio > policy.thresholds.max_return_missing_ratio:
        warnings.append(
            _issue(
                "RETURN_MISSING_RATIO_HIGH",
                (
                    f"return_missing_ratio={return_missing_ratio:.4f} > "
                    f"max={policy.thresholds.max_return_missing_ratio}"
                ),
                ValidationSeverity.WARNING,
            )
        )
        issue_codes.append("RETURN_MISSING_RATIO_HIGH")
    if audit.stale_rows_excluded:
        warnings.append(
            _issue(
                "STALE_FINANCIAL_DATA_EXCLUDED",
                f"Excluded {audit.stale_rows_excluded} stale financial rows",
                ValidationSeverity.WARNING,
                row_count=audit.stale_rows_excluded,
            )
        )
    if audit.revision_rows_collapsed:
        infos.append(
            _issue(
                "FINANCIAL_REVISIONS_RESOLVED",
                f"Resolved {audit.revision_rows_collapsed} superseded rows",
                ValidationSeverity.INFO,
                row_count=audit.revision_rows_collapsed,
            )
        )
    if audit.superseded_report_period_rows:
        infos.append(
            _issue(
                "SUPERSEDED_REPORT_PERIODS_EXCLUDED",
                (
                    "Excluded "
                    f"{audit.superseded_report_period_rows} older report-period rows"
                ),
                ValidationSeverity.INFO,
                row_count=audit.superseded_report_period_rows,
            )
        )

    report = AlignmentReport(
        factor_id=rec.factor_id,
        factor_type=rec.factor_type.value,
        value_scope=rec.value_scope.value,
        return_set_id=fr.return_set_id,
        horizon=horizon,
        original_factor_rows=original_rows,
        selected_return_rows=selected_return_rows,
        key_matched_rows=key_matched_rows,
        valid_pair_rows=valid_pair_rows,
        unmatched_factor_rows=unmatched_factor_rows,
        unmatched_return_rows=unmatched_return_rows,
        factor_key_match_ratio=(
            key_matched_rows / original_rows if original_rows else 0.0
        ),
        return_key_match_ratio=(
            key_matched_rows / selected_return_rows
            if selected_return_rows
            else 0.0
        ),
        valid_pair_ratio=valid_pair_ratio,
        factor_missing_ratio=factor_missing_ratio,
        return_missing_ratio=return_missing_ratio,
        valid_dates=int(valid_pairs["date"].nunique()) if valid_pair_rows else 0,
        date_start=(
            str(valid_pairs["date"].min().date()) if valid_pair_rows else None
        ),
        date_end=(
            str(valid_pairs["date"].max().date()) if valid_pair_rows else None
        ),
        per_date_valid_sample_summary=per_date,
        issue_codes=list(dict.fromkeys(issue_codes)),
    )

    blocking_codes = {
        "NO_PIT_FINANCIAL_SNAPSHOTS",
        "ALIGNMENT_NO_MATCH",
        "NO_VALID_PAIRS",
        "FACTOR_CONSTANT",
        "INSUFFICIENT_OBSERVATIONS",
    }
    if any(item.code in blocking_codes for item in errors):
        overall = GateStatus.BLOCKED
    elif warnings:
        overall = GateStatus.WARNING
    else:
        overall = GateStatus.READY

    gate = GateResult(
        factor_id=rec.factor_id,
        overall_status=overall,
        evaluation_readiness=(
            {"cross_sectional_evaluation": GateStatus.READY}
            if overall in {GateStatus.READY, GateStatus.WARNING}
            and valid_pair_rows
            else {}
        ),
        errors=errors,
        warnings=warnings,
        infos=infos,
        thresholds_used={
            **policy.thresholds.to_dict(),
            "evaluation_schedule": policy.evaluation_schedule,
            "max_data_age_days": policy.max_data_age_days,
            "mad_threshold": policy.mad_threshold,
        },
        evidence={
            "valid_pair_rows": valid_pair_rows,
            "valid_dates": report.valid_dates,
            "key_matched_rows": key_matched_rows,
            "financial_coverage_ratio": financial_coverage_ratio,
            "financial_timing_audit": audit.to_dict(),
            "lineage_fingerprint": audit.lineage_fingerprint,
        },
        not_run_reasons=(
            {"financial_evaluation": "financial alignment gate blocked"}
            if overall is GateStatus.BLOCKED
            else {}
        ),
        alignment_report=report,
    )

    aligned = None
    if valid_pair_rows and overall is not GateStatus.BLOCKED:
        audit_columns = [
            column
            for column in (
                "raw_factor_value",
                "report_period",
                "publish_date",
                "effective_date",
                "data_age_days",
            )
            if column in valid_pairs.columns
        ]
        output_columns = [
            "date",
            "code",
            "factor_value",
            "forward_return",
            *audit_columns,
        ]
        valid_output = valid_pairs[output_columns].copy()
        valid_output["date"] = valid_output["date"].dt.strftime("%Y-%m-%d")
        valid_output["horizon"] = horizon

        all_output = both[output_columns].copy()
        all_output["date"] = all_output["date"].dt.strftime("%Y-%m-%d")
        aligned = AlignedEvaluationData(
            factor_id=rec.factor_id,
            return_set_id=fr.return_set_id,
            horizon=horizon,
            _valid_frame=valid_output,
            _all_matched_frame=all_output,
        )
    return aligned, report, gate, audit


def _mad_winsorize(series: pd.Series, threshold: float) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return numeric
    center = float(valid.median())
    mad = float((valid - center).abs().median())
    if not np.isfinite(mad) or mad <= 0.0:
        return numeric
    scale = 1.4826 * mad
    return numeric.clip(center - threshold * scale, center + threshold * scale)


def _attach_lineage(
    bundle: EvaluationInputBundle,
    merged: pd.DataFrame,
    audit: FinancialTimingAudit,
    *,
    formation_context: FinancialFormationContext | None,
) -> FinancialTimingAudit:
    """Build the immutable row-level sidecar without widening public metrics."""

    lineage = merged.copy()
    if lineage.empty:
        return replace(
            audit,
            lineage_row_count=0,
            lineage_fingerprint=_sha256_json([]),
            _lineage_frame=pd.DataFrame(),
        )

    lineage["date"] = pd.to_datetime(lineage["date"], errors="raise").dt.strftime(
        "%Y-%m-%d"
    )
    in_formation_universe = lineage["_merge"] != "right_only"
    factor_numeric = pd.to_numeric(lineage["factor_value"], errors="coerce")
    return_numeric = pd.to_numeric(lineage["forward_return"], errors="coerce")
    factor_sample_mask = (
        in_formation_universe
        & factor_numeric.notna()
        & np.isfinite(factor_numeric)
    )
    valid_pair_mask = (
        factor_sample_mask
        & (lineage["_merge"] == "both")
        & return_numeric.notna()
        & np.isfinite(return_numeric)
    )

    lineage["in_formation_universe"] = in_formation_universe.astype(bool)
    lineage["factor_sample_mask"] = factor_sample_mask.astype(bool)
    lineage["valid_pair_mask"] = valid_pair_mask.astype(bool)
    lineage["source_snapshot_fingerprint"] = audit.source_snapshot_fingerprint
    lineage["formation_context_fingerprint"] = (
        formation_context.fingerprint()
        if formation_context is not None
        else None
    )

    def reason_codes(row: pd.Series) -> str:
        reasons: list[str] = []
        if row["_merge"] == "right_only":
            reasons.append(
                "NOT_IN_FORMATION_UNIVERSE"
                if formation_context is not None
                else "NOT_IN_FACTOR_SAMPLE"
            )
        if not bool(row["factor_sample_mask"]):
            reasons.append("FACTOR_NOT_AVAILABLE_AFTER_PIT_FILTERS")
        if row["_merge"] == "left_only" or not _is_finite(row["forward_return"]):
            reasons.append("FORWARD_RETURN_NOT_AVAILABLE")
        return "|".join(dict.fromkeys(reasons))

    lineage["exclusion_reason_codes"] = lineage.apply(reason_codes, axis=1)
    source_fingerprint = audit.source_snapshot_fingerprint
    context_fingerprint = audit.formation_context_fingerprint
    lineage["observation_lineage_reference"] = lineage.apply(
        lambda row: _sha256_json(
            {
                "factor_id": bundle.factor_record.factor_id,
                "date": row["date"],
                "code": row["code"],
                "report_period": row.get("report_period"),
                "publish_date": row.get("publish_date"),
                "effective_date": row.get("effective_date"),
                "raw_factor_value": row.get("raw_factor_value"),
                "source_snapshot_fingerprint": source_fingerprint,
                "formation_context_fingerprint": context_fingerprint,
            }
        ),
        axis=1,
    )
    lineage["factor_id"] = bundle.factor_record.factor_id
    lineage["factor_version"] = bundle.factor_record.version
    lineage["factor_source"] = bundle.factor_record.source

    output_columns = [
        "observation_lineage_reference",
        "factor_id",
        "factor_version",
        "factor_source",
        "date",
        "code",
        "report_period",
        "publish_date",
        "effective_date",
        "raw_factor_value",
        "factor_value",
        "forward_return",
        "in_formation_universe",
        "factor_sample_mask",
        "valid_pair_mask",
        "exclusion_reason_codes",
        "source_snapshot_fingerprint",
        "formation_context_fingerprint",
    ]
    for column in output_columns:
        if column not in lineage.columns:
            lineage[column] = None
    lineage = lineage[output_columns].sort_values(
        ["date", "code"], kind="stable"
    ).reset_index(drop=True)
    lineage_fingerprint = _frame_fingerprint(lineage)
    return replace(
        audit,
        lineage_row_count=len(lineage),
        lineage_fingerprint=lineage_fingerprint,
        _lineage_frame=lineage,
    )


def _financial_source_fingerprint(
    bundle: EvaluationInputBundle,
    source: pd.DataFrame,
) -> str:
    factor_values = bundle.factor_values
    payload = {
        "factor_record": {
            "factor_id": bundle.factor_record.factor_id,
            "factor_type": bundle.factor_record.factor_type.value,
            "value_scope": bundle.factor_record.value_scope.value,
            "version": bundle.factor_record.version,
            "source": bundle.factor_record.source,
            "metadata": bundle.factor_record.metadata,
        },
        "batch": {
            "version": factor_values.version,
            "source": factor_values.source,
            "schema_version": factor_values.schema_version,
            "provenance": factor_values.provenance,
        },
        "frame_fingerprint": _frame_fingerprint(source),
    }
    return _sha256_json(payload)


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    normalized = frame.copy()
    normalized = normalized.reindex(sorted(normalized.columns), axis=1)
    if not normalized.empty:
        sort_columns = [
            column
            for column in (
                "date",
                "code",
                "report_period",
                "effective_date",
                "publish_date",
                "observation_lineage_reference",
            )
            if column in normalized.columns
        ]
        if sort_columns:
            normalized = normalized.sort_values(sort_columns, kind="stable")
    return _sha256_json(normalized.to_dict("records"))


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _is_finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _month_end_dates(series: pd.Series) -> list[pd.Timestamp]:
    unique = pd.Series(pd.to_datetime(series).dropna().unique()).sort_values()
    if unique.empty:
        return []
    frame = pd.DataFrame({"date": unique})
    frame["month"] = frame["date"].dt.to_period("M")
    return [
        pd.Timestamp(value)
        for value in frame.groupby("month", sort=True)["date"].max().tolist()
    ]


def _parse_horizon(horizon: str) -> int | None:
    try:
        value = int(horizon)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _issue(
    code: str,
    message: str,
    severity: ValidationSeverity,
    *,
    row_count: int | None = None,
) -> ValidationIssue:
    return ValidationIssue(
        code=code,
        severity=severity,
        message=message,
        row_count=row_count,
    )


def _empty_report(
    factor_id: str,
    factor_type: str,
    return_set_id: str | None,
    horizon: str | None,
) -> AlignmentReport:
    return AlignmentReport(
        factor_id=factor_id,
        factor_type=factor_type,
        value_scope=ValueScope.SECURITY_LEVEL.value,
        return_set_id=return_set_id,
        horizon=horizon,
    )


def _horizon_not_run(
    bundle: EvaluationInputBundle,
    horizon: str,
    policy: FinancialEvaluationConfig,
    reason: str,
) -> tuple[
    AlignedEvaluationData | None,
    AlignmentReport,
    GateResult,
    FinancialTimingAudit,
]:
    rec = bundle.factor_record
    fr = bundle.forward_returns
    report = _empty_report(
        rec.factor_id,
        rec.factor_type.value,
        fr.return_set_id if fr is not None else None,
        horizon,
    )
    gate = GateResult(
        factor_id=rec.factor_id,
        overall_status=GateStatus.NOT_RUN,
        errors=[
            _issue(
                "HORIZON_NOT_FOUND",
                reason,
                ValidationSeverity.ERROR,
            )
        ],
        not_run_reasons={"financial_evaluation": reason},
        thresholds_used=policy.thresholds.to_dict(),
        alignment_report=report,
    )
    return None, report, gate, FinancialTimingAudit()


def _alignment_report_to_dict(report: AlignmentReport) -> dict[str, Any]:
    return {
        name: getattr(report, name)
        for name in report.__dataclass_fields__
    }


def _gate_result_to_dict(gate: GateResult) -> dict[str, Any]:
    return {
        "factor_id": gate.factor_id,
        "overall_status": gate.overall_status.value,
        "evaluation_readiness": {
            key: value.value for key, value in gate.evaluation_readiness.items()
        },
        "errors": [_validation_issue_to_dict(item) for item in gate.errors],
        "warnings": [_validation_issue_to_dict(item) for item in gate.warnings],
        "infos": [_validation_issue_to_dict(item) for item in gate.infos],
        "thresholds_used": dict(gate.thresholds_used),
        "evidence": dict(gate.evidence),
        "not_run_reasons": dict(gate.not_run_reasons),
    }


def _validation_issue_to_dict(issue: ValidationIssue) -> dict[str, Any]:
    return {
        "code": issue.code,
        "severity": issue.severity.value,
        "message": issue.message,
        "field_name": issue.field_name,
        "row_count": issue.row_count,
        "details": dict(issue.details),
    }
