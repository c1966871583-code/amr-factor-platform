"""AMR-owned orchestration for price-volume factor effectiveness evaluation.

The service composes the existing forward-return, alignment, IC, stability,
decay, and optional leakage building blocks.  It accepts already-computed
factor values and never executes factor formulas or user-submitted code.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any

import pandas as pd

from .evaluation_alignment import (
    AlignmentReport,
    GateResult,
    GateStatus,
    GateThresholds,
    align_price_volume_bundle,
)
from .evaluation_core import (
    EvaluationStatus,
    SecurityLevelEvaluationResult,
    evaluate_price_volume_security_level,
)
from .evaluation_financial import (
    FinancialEvaluationConfig,
    FinancialFormationContext,
    FinancialTimingAudit,
    align_financial_bundle,
)
from .evaluation_input_contract import (
    EvaluationInputBundle,
    FactorRecord,
    FactorType,
    ForwardReturnBatch,
    PriceVolumeBatch,
)
from .evaluation_leakage import FutureLeakageResult, detect_future_data_leakage
from .evaluation_stability import ICDecayResult, evaluate_ic_decay
from .forward_returns import build_security_forward_return_batch


@dataclass(frozen=True)
class PriceVolumeEvaluationPipelineResult:
    """Complete AMR result for one factor across one or more horizons."""

    factor_id: str
    return_set_id: str
    horizons: tuple[str, ...]
    forward_returns: ForwardReturnBatch
    alignment_reports: dict[str, AlignmentReport]
    gate_results: dict[str, GateResult]
    evaluations: dict[str, SecurityLevelEvaluationResult]
    ic_decay: ICDecayResult
    leakage: FutureLeakageResult | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "horizons", tuple(self.horizons))
        object.__setattr__(
            self,
            "alignment_reports",
            dict(self.alignment_reports),
        )
        object.__setattr__(self, "gate_results", dict(self.gate_results))
        object.__setattr__(self, "evaluations", dict(self.evaluations))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible summary without embedding large data frames."""

        frame = self.forward_returns.get_frame()
        return {
            "factor_id": self.factor_id,
            "return_set_id": self.return_set_id,
            "horizons": list(self.horizons),
            "forward_returns": {
                "row_count": len(frame),
                "version": self.forward_returns.version,
                "source": self.forward_returns.source,
                "return_definition": self.forward_returns.return_definition,
                "frequency": self.forward_returns.frequency,
                "universe": self.forward_returns.universe,
                "schema_version": self.forward_returns.schema_version,
                "provenance": _to_plain(self.forward_returns.provenance),
            },
            "alignment_reports": {
                horizon: _to_plain(report)
                for horizon, report in self.alignment_reports.items()
            },
            "gate_results": {
                horizon: _to_plain(gate)
                for horizon, gate in self.gate_results.items()
            },
            "evaluations": {
                horizon: evaluation.to_dict()
                for horizon, evaluation in self.evaluations.items()
            },
            "ic_decay": self.ic_decay.to_dict(),
            "leakage": (
                self.leakage.to_dict() if self.leakage is not None else None
            ),
        }


@dataclass(frozen=True)
class UnifiedEvaluationRun:
    """Result envelope for dispatching a frozen AMR input bundle."""

    alignment_report: AlignmentReport
    gate_result: GateResult
    evaluation_result: SecurityLevelEvaluationResult
    financial_timing_audit: FinancialTimingAudit | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "alignment_report": {
                name: getattr(self.alignment_report, name)
                for name in self.alignment_report.__dataclass_fields__
            },
            "gate_status": self.gate_result.overall_status.value,
            "evaluation_result": self.evaluation_result.to_dict(),
            "financial_timing_audit": (
                self.financial_timing_audit.to_dict()
                if self.financial_timing_audit is not None
                else None
            ),
        }


def evaluate_bundle(
    bundle: EvaluationInputBundle,
    *,
    horizon: str,
    financial_config: FinancialEvaluationConfig | None = None,
    financial_formation_context: FinancialFormationContext | None = None,
    min_cross_section_size: int = 5,
    quantiles: int = 5,
    stability_window: int = 60,
    stability_step: int = 20,
) -> UnifiedEvaluationRun:
    """Dispatch one frozen input bundle without changing existing semantics."""

    factor_type = bundle.factor_record.factor_type
    if factor_type is FactorType.PRICE_VOLUME:
        aligned, report, gate = align_price_volume_bundle(
            bundle,
            horizon=horizon,
        )
        result = evaluate_price_volume_security_level(
            aligned,
            report,
            gate,
            min_cross_section_size=min_cross_section_size,
            quantiles=quantiles,
            stability_window=stability_window,
            stability_step=stability_step,
        )
        return UnifiedEvaluationRun(report, gate, result)

    if factor_type is FactorType.FINANCIAL:
        policy = financial_config or FinancialEvaluationConfig()
        aligned, report, gate, audit = align_financial_bundle(
            bundle,
            horizon=horizon,
            config=policy,
            formation_context=financial_formation_context,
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
        return UnifiedEvaluationRun(report, gate, result, audit)

    report = AlignmentReport(
        factor_id=bundle.factor_record.factor_id,
        factor_type=factor_type.value,
        value_scope=bundle.factor_record.value_scope.value,
        return_set_id=(
            bundle.forward_returns.return_set_id
            if bundle.forward_returns is not None
            else None
        ),
        horizon=horizon,
    )
    gate = GateResult(
        factor_id=bundle.factor_record.factor_id,
        overall_status=GateStatus.NOT_APPLICABLE,
        not_run_reasons={
            "cross_sectional_evaluation": f"factor_type={factor_type.value}"
        },
        alignment_report=report,
    )
    result = SecurityLevelEvaluationResult(
        factor_id=bundle.factor_record.factor_id,
        return_set_id=report.return_set_id,
        horizon=horizon,
        factor_type=factor_type.value,
        value_scope=bundle.factor_record.value_scope.value,
        overall_status=EvaluationStatus.NOT_APPLICABLE,
        issue_codes=[f"factor_type={factor_type.value}"],
        gate_status=gate.overall_status.value,
    )
    return UnifiedEvaluationRun(report, gate, result)


def run_price_volume_evaluation(
    factor_record: FactorRecord,
    factor_values: PriceVolumeBatch,
    price_panel: pd.DataFrame,
    *,
    horizons: Iterable[int],
    return_set_id: str,
    return_version: str,
    return_source: str,
    price_col: str = "close",
    thresholds: GateThresholds | None = None,
    min_cross_section_size: int = 5,
    quantiles: int = 5,
    stability_window: int = 60,
    stability_step: int = 20,
    perturbed_factor_values: PriceVolumeBatch | None = None,
    leakage_cutoff_date: str | None = None,
    leakage_atol: float = 1e-12,
    leakage_rtol: float = 0.0,
    leakage_max_affected_keys: int = 20,
) -> PriceVolumeEvaluationPipelineResult:
    """Run the AMR price-volume evaluation chain for precomputed factor values.

    Forward returns are built from ``price_panel``.  Each requested horizon is
    aligned and evaluated independently, then aggregated into an IC decay
    curve.  Leakage comparison is optional, but its perturbed batch and cutoff
    must be supplied together.
    """

    leakage = _run_optional_leakage_check(
        factor_values,
        perturbed_factor_values=perturbed_factor_values,
        cutoff_date=leakage_cutoff_date,
        atol=leakage_atol,
        rtol=leakage_rtol,
        max_affected_keys=leakage_max_affected_keys,
    )
    requested_horizons = list(horizons)
    forward_returns = build_security_forward_return_batch(
        price_panel,
        horizons=requested_horizons,
        return_set_id=return_set_id,
        version=return_version,
        source=return_source,
        price_col=price_col,
        frequency=factor_record.frequency,
        universe=factor_record.universe,
    )
    bundle = EvaluationInputBundle(
        factor_record=factor_record,
        factor_values=factor_values,
        forward_returns=forward_returns,
        provenance={
            "service": "backend.amr.evaluation_pipeline",
            "return_set_id": return_set_id,
        },
    )

    alignment_reports: dict[str, AlignmentReport] = {}
    gate_results: dict[str, GateResult] = {}
    evaluations: dict[str, SecurityLevelEvaluationResult] = {}
    horizon_labels: list[str] = []
    for horizon in requested_horizons:
        horizon_label = str(horizon)
        aligned, alignment_report, gate_result = align_price_volume_bundle(
            bundle,
            horizon=horizon_label,
            thresholds=thresholds,
        )
        evaluation = evaluate_price_volume_security_level(
            aligned,
            alignment_report,
            gate_result,
            min_cross_section_size=min_cross_section_size,
            quantiles=quantiles,
            stability_window=stability_window,
            stability_step=stability_step,
        )
        horizon_labels.append(horizon_label)
        alignment_reports[horizon_label] = alignment_report
        gate_results[horizon_label] = gate_result
        evaluations[horizon_label] = evaluation

    return PriceVolumeEvaluationPipelineResult(
        factor_id=factor_record.factor_id,
        return_set_id=return_set_id,
        horizons=tuple(horizon_labels),
        forward_returns=forward_returns,
        alignment_reports=alignment_reports,
        gate_results=gate_results,
        evaluations=evaluations,
        ic_decay=evaluate_ic_decay(
            evaluations.values(),
            horizons=requested_horizons,
        ),
        leakage=leakage,
    )


def _run_optional_leakage_check(
    baseline: PriceVolumeBatch,
    *,
    perturbed_factor_values: PriceVolumeBatch | None,
    cutoff_date: str | None,
    atol: float,
    rtol: float,
    max_affected_keys: int,
) -> FutureLeakageResult | None:
    if (perturbed_factor_values is None) != (cutoff_date is None):
        raise ValueError(
            "perturbed_factor_values and leakage_cutoff_date "
            "must be supplied together"
        )
    if perturbed_factor_values is None:
        return None
    return detect_future_data_leakage(
        baseline,
        perturbed_factor_values,
        cutoff_date=cutoff_date,
        atol=atol,
        rtol=rtol,
        max_affected_keys=max_affected_keys,
    )


def _to_plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {
            field.name: _to_plain(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, dict):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value
