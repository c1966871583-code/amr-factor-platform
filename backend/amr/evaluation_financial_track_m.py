"""Frozen track-M experiment family for financial factors.

Track M asks whether registered financial features explain cross-sectional
future stock returns.  It is an exploratory evidence workflow, not a factor
admission or trading-decision engine.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from scipy.stats import norm

from .evaluation_financial import (
    FinancialEvaluationConfig,
    FinancialEvaluationRun,
    FinancialFormationContext,
    evaluate_financial_bundle,
)
from .evaluation_input_contract import EvaluationInputBundle, FactorType

TRACK_M_FAMILY_ID = "M_RETURN_20D_EXPLORATORY_V1"
TRACK_M_HORIZON = "20"
TRACK_M_MULTIPLE_TESTING_METHOD = "Benjamini-Hochberg FDR"


@dataclass(frozen=True)
class TrackMHypothesisSpec:
    hypothesis_id: str
    factor_id: str
    variable_role: str
    hypothesis_class: str = "exploratory"
    target_id: str = "FORWARD_RETURN_20D"
    prior_direction: str = "unset"
    evaluation_frequency: str = "month_end"
    primary_metric: str = "rank_ic_mean"
    min_cross_section: int = 30
    min_effective_periods: int = 12

    def to_dict(self) -> dict[str, Any]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }


TRACK_M_HYPOTHESES: tuple[TrackMHypothesisSpec, ...] = (
    TrackMHypothesisSpec("M-E01", "GPM_DELTA", "FEATURE"),
    TrackMHypothesisSpec("M-E02", "OCF_MARGIN", "FEATURE"),
    TrackMHypothesisSpec("M-E03", "AR_REV_RATIO", "FEATURE"),
    TrackMHypothesisSpec("M-E04", "AR_REV_GAP", "FEATURE"),
    TrackMHypothesisSpec("M-E05", "ACCRUAL_GAP_ASSET", "RISK_FEATURE"),
    TrackMHypothesisSpec("M-E06", "PROFIT_OCF_DIVERGENCE", "RISK_FEATURE"),
    TrackMHypothesisSpec("M-E07", "AR_ANOMALY", "RISK_FEATURE"),
)
_TRACK_M_BY_FACTOR = {item.factor_id: item for item in TRACK_M_HYPOTHESES}


@dataclass(frozen=True)
class TrackMHypothesisResult:
    hypothesis_id: str
    factor_id: str
    variable_role: str
    status: str
    raw_p_value: float | None = None
    adjusted_q_value: float | None = None
    null_rejected_after_adjustment: bool | None = None
    rank_ic_mean: float | None = None
    rank_ic_t_stat: float | None = None
    rank_ic_ir: float | None = None
    long_short_mean: float | None = None
    monotonicity_spearman: float | None = None
    issue_codes: tuple[str, ...] = ()
    evaluation_run: FinancialEvaluationRun | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "factor_id": self.factor_id,
            "variable_role": self.variable_role,
            "hypothesis_class": "exploratory",
            "test_family_id": TRACK_M_FAMILY_ID,
            "target_id": "FORWARD_RETURN_20D",
            "horizon": TRACK_M_HORIZON,
            "prior_direction": "unset",
            "status": self.status,
            "raw_p_value": self.raw_p_value,
            "adjusted_q_value": self.adjusted_q_value,
            "null_rejected_after_adjustment": (
                self.null_rejected_after_adjustment
            ),
            "rank_ic_mean": self.rank_ic_mean,
            "rank_ic_t_stat": self.rank_ic_t_stat,
            "rank_ic_ir": self.rank_ic_ir,
            "long_short_mean": self.long_short_mean,
            "monotonicity_spearman": self.monotonicity_spearman,
            "issue_codes": list(self.issue_codes),
            "evaluation_run": (
                self.evaluation_run.to_dict()
                if self.evaluation_run is not None
                else None
            ),
        }


@dataclass(frozen=True)
class TrackMFamilyRun:
    results: tuple[TrackMHypothesisResult, ...]
    formation_context_fingerprint: str
    return_set_id: str | None
    cutoff: str | None = None
    alpha: float = 0.05
    test_family_id: str = TRACK_M_FAMILY_ID
    multiple_testing_method: str = TRACK_M_MULTIPLE_TESTING_METHOD
    production_gates: dict[str, str] = field(
        default_factory=lambda: {
            "independent_evidence_review": "not_met",
            "real_time_data_contract_and_authorization": "not_met",
            "pit_versions_and_historical_universe": "engineering_evidence_only",
            "net_cost_oos_significance_and_reproducibility": "not_met",
        }
    )
    final_status: str = "not production ready"
    issue_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "production_gates", dict(self.production_gates))

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": "A-share registered financial candidates / track M",
            "cutoff": self.cutoff,
            "test_family_id": self.test_family_id,
            "horizon": TRACK_M_HORIZON,
            "alpha": self.alpha,
            "multiple_testing_method": self.multiple_testing_method,
            "formation_context_fingerprint": self.formation_context_fingerprint,
            "return_set_id": self.return_set_id,
            "hypotheses": [item.to_dict() for item in self.results],
            "production_gates": dict(self.production_gates),
            "final_status": self.final_status,
            "issue_codes": list(self.issue_codes),
        }


def run_track_m_family(
    bundles: Mapping[str, EvaluationInputBundle],
    *,
    formation_context: FinancialFormationContext,
    config: FinancialEvaluationConfig | None = None,
    alpha: float = 0.05,
) -> TrackMFamilyRun:
    """Run the frozen M-E01..M-E07 family on an independent PIT formation set."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    unexpected = sorted(set(bundles) - set(_TRACK_M_BY_FACTOR))
    if unexpected:
        raise ValueError(f"unregistered track-M factors: {unexpected}")
    return_identity = _common_return_identity(bundles)
    policy = config or FinancialEvaluationConfig()

    preliminary: list[TrackMHypothesisResult] = []
    for spec in TRACK_M_HYPOTHESES:
        bundle = bundles.get(spec.factor_id)
        if bundle is None:
            preliminary.append(
                _not_run_result(spec, "MISSING_PREREGISTERED_FACTOR")
            )
            continue
        registration_issues = _registration_issues(spec, bundle)
        if registration_issues:
            preliminary.append(
                _not_run_result(spec, *registration_issues)
            )
            continue

        run = evaluate_financial_bundle(
            bundle,
            horizon=TRACK_M_HORIZON,
            config=policy,
            formation_context=formation_context,
        )
        evaluation = run.evaluation_result
        raw_p_value = _two_sided_normal_p_value(evaluation.rank_ic_t_stat)
        issue_codes = tuple(
            dict.fromkeys(
                [
                    *run.alignment_report.issue_codes,
                    *evaluation.issue_codes,
                    *evaluation.gate_issue_codes,
                    *(
                        ["RANK_IC_HAC_P_VALUE_UNAVAILABLE"]
                        if raw_p_value is None
                        else []
                    ),
                ]
            )
        )
        preliminary.append(
            TrackMHypothesisResult(
                hypothesis_id=spec.hypothesis_id,
                factor_id=spec.factor_id,
                variable_role=spec.variable_role,
                status=evaluation.overall_status.value,
                raw_p_value=raw_p_value,
                rank_ic_mean=evaluation.rank_ic_mean,
                rank_ic_t_stat=evaluation.rank_ic_t_stat,
                rank_ic_ir=evaluation.rank_ic_ir,
                long_short_mean=evaluation.long_short_mean,
                monotonicity_spearman=evaluation.monotonicity_spearman,
                issue_codes=issue_codes,
                evaluation_run=run,
            )
        )

    q_values = benjamini_hochberg_adjust(
        {
            item.hypothesis_id: item.raw_p_value
            for item in preliminary
        },
        family_order=[item.hypothesis_id for item in TRACK_M_HYPOTHESES],
    )
    results = tuple(
        replace(
            item,
            adjusted_q_value=q_values[item.hypothesis_id],
            null_rejected_after_adjustment=(
                q_values[item.hypothesis_id] < alpha
                if q_values[item.hypothesis_id] is not None
                else None
            ),
        )
        for item in preliminary
    )
    family_issues: list[str] = []
    if any(item.status == "not_run" for item in results):
        family_issues.append("INCOMPLETE_PREREGISTERED_FAMILY")
    if any(item.raw_p_value is None for item in results):
        family_issues.append("PARTIAL_MULTIPLE_TESTING_RESULTS")
    family_issues.extend(
        [
            "NO_TRANSACTION_COST_MODEL",
            "NO_TRADING_STATE_MODEL",
            "NO_REAL_DATA_CONCLUSION",
        ]
    )
    return TrackMFamilyRun(
        results=results,
        formation_context_fingerprint=formation_context.fingerprint(),
        return_set_id=return_identity[0] if return_identity is not None else None,
        cutoff=formation_context.cutoff,
        alpha=alpha,
        issue_codes=tuple(family_issues),
    )


def benjamini_hochberg_adjust(
    p_values: Mapping[str, float | None],
    *,
    family_order: Sequence[str],
) -> dict[str, float | None]:
    """Adjust a frozen family; missing tests remain in the family denominator."""

    ordered_ids = list(family_order)
    if len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("family_order must contain unique hypothesis IDs")
    if set(p_values) != set(ordered_ids):
        raise ValueError("p_values keys must exactly match family_order")
    observed: list[tuple[str, float]] = []
    for hypothesis_id in ordered_ids:
        value = p_values[hypothesis_id]
        if value is None:
            continue
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"invalid p-value for {hypothesis_id}: {value}")
        observed.append((hypothesis_id, number))

    adjusted: dict[str, float | None] = {
        hypothesis_id: None for hypothesis_id in ordered_ids
    }
    family_size = len(ordered_ids)
    running_min = 1.0
    ranked = sorted(observed, key=lambda item: (item[1], item[0]))
    for rank in range(len(ranked), 0, -1):
        hypothesis_id, p_value = ranked[rank - 1]
        running_min = min(running_min, p_value * family_size / rank)
        adjusted[hypothesis_id] = min(1.0, running_min)
    return adjusted


def _registration_issues(
    spec: TrackMHypothesisSpec,
    bundle: EvaluationInputBundle,
) -> tuple[str, ...]:
    record = bundle.factor_record
    metadata = record.metadata
    issues: list[str] = []
    if record.factor_id != spec.factor_id:
        issues.append("FACTOR_ID_REGISTRATION_MISMATCH")
    if record.factor_type is not FactorType.FINANCIAL:
        issues.append("TRACK_M_REQUIRES_FINANCIAL_FACTOR")
    if metadata.get("variable_role") != spec.variable_role:
        issues.append("VARIABLE_ROLE_NOT_REGISTERED_FOR_TRACK_M")
    tracks = metadata.get("validation_tracks", metadata.get("validation_track"))
    if isinstance(tracks, str):
        registered_tracks = {tracks}
    elif isinstance(tracks, (list, tuple, set)):
        registered_tracks = {str(item) for item in tracks}
    else:
        registered_tracks = set()
    if "M" not in registered_tracks:
        issues.append("TRACK_M_REGISTRATION_MISSING")
    if metadata.get("hypothesis_id") != spec.hypothesis_id:
        issues.append("HYPOTHESIS_ID_REGISTRATION_MISMATCH")
    if metadata.get("amr_candidate") is not True:
        issues.append("AMR_CANDIDATE_REGISTRATION_MISSING")
    return tuple(issues)


def _not_run_result(
    spec: TrackMHypothesisSpec,
    *issue_codes: str,
) -> TrackMHypothesisResult:
    return TrackMHypothesisResult(
        hypothesis_id=spec.hypothesis_id,
        factor_id=spec.factor_id,
        variable_role=spec.variable_role,
        status="not_run",
        issue_codes=tuple(issue_codes),
    )


def _two_sided_normal_p_value(t_stat: float | None) -> float | None:
    if t_stat is None:
        return None
    statistic = float(t_stat)
    if not math.isfinite(statistic):
        return None
    return float(2.0 * norm.sf(abs(statistic)))


def _common_return_identity(
    bundles: Mapping[str, EvaluationInputBundle],
) -> tuple[str, str, str, str] | None:
    identities: set[tuple[str, str, str, str]] = set()
    for bundle in bundles.values():
        returns = bundle.forward_returns
        if returns is None:
            continue
        identities.add(
            (
                returns.return_set_id,
                returns.version,
                returns.source,
                returns.return_definition,
            )
        )
    if len(identities) > 1:
        raise ValueError("all track-M factors must use the same return contract")
    return next(iter(identities), None)
