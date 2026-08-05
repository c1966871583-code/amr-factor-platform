"""Synthetic-only tests for AMR financial factor effectiveness evaluation."""

from __future__ import annotations

import pandas as pd
import pytest

from backend.amr.evaluation_alignment import GateStatus, GateThresholds
from backend.amr.evaluation_core import EvaluationStatus
from backend.amr.evaluation_financial import (
    FinancialEvaluationConfig,
    FinancialFormationContext,
    align_financial_bundle,
    evaluate_financial_bundle,
)
from backend.amr.evaluation_input_contract import (
    EvaluationInputBundle,
    FactorRecord,
    FactorType,
    FinancialBatch,
    ForwardReturnBatch,
    PriceVolumeBatch,
    ValueScope,
)
from backend.amr.evaluation_pipeline import evaluate_bundle


def _config(**overrides) -> FinancialEvaluationConfig:
    values = {
        "thresholds": GateThresholds(
            min_valid_pair_ratio=0.0,
            min_observations=1,
            min_dates=1,
            min_cross_section_size=1,
            max_factor_missing_ratio=1.0,
            max_return_missing_ratio=1.0,
        ),
        "min_cross_section_size": 2,
        "quantiles": 2,
        "stability_window": 2,
        "stability_step": 1,
    }
    values.update(overrides)
    return FinancialEvaluationConfig(**values)


def _financial_bundle(
    factor_rows: list[dict],
    return_rows: list[dict],
    *,
    factor_id: str = "FIN:SYNTHETIC",
) -> EvaluationInputBundle:
    record = FactorRecord(
        factor_id=factor_id,
        factor_name="synthetic financial factor",
        factor_type=FactorType.FINANCIAL,
        value_scope=ValueScope.SECURITY_LEVEL,
        frequency="quarterly",
        version="v1",
        source="synthetic_test_only",
    )
    factors = FinancialBatch(
        factor_id=factor_id,
        factor_type=FactorType.FINANCIAL,
        value_scope=ValueScope.SECURITY_LEVEL,
        version="v1",
        source="synthetic_test_only",
        _frame=pd.DataFrame(factor_rows),
    )
    returns = ForwardReturnBatch(
        return_set_id="SYNTHETIC_RETURNS",
        value_scope=ValueScope.SECURITY_LEVEL,
        version="v1",
        source="synthetic_test_only",
        return_definition="synthetic next-period return",
        _frame=pd.DataFrame(return_rows),
    )
    return EvaluationInputBundle(
        factor_record=record,
        factor_values=factors,
        forward_returns=returns,
    )


def _factor(
    code: str,
    value: float | None,
    *,
    report_period: str = "2023-12-31",
    publish_date: str = "2024-01-30",
    effective_date: str = "2024-02-01",
) -> dict:
    return {
        "code": code,
        "report_period": report_period,
        "publish_date": publish_date,
        "effective_date": effective_date,
        "factor_value": value,
    }


def _return(code: str, date: str, value: float, horizon: int = 1) -> dict:
    return {
        "date": date,
        "code": code,
        "horizon": horizon,
        "forward_return": value,
    }


def test_path_a_and_path_b_source_audit_fields_are_explicit() -> None:
    bundle = _financial_bundle(
        [_factor("A", 1.0), _factor("B", 2.0)],
        [
            _return("A", "2024-02-29", 0.01),
            _return("B", "2024-02-29", 0.02),
        ],
    )

    _, _, _, path_a_audit = align_financial_bundle(
        bundle,
        horizon="1",
        config=_config(),
    )
    assert path_a_audit.formation_context_fingerprint is None
    assert "EVALUATION_CALENDAR_DERIVED_FROM_LABELS" in path_a_audit.issue_codes
    assert len(path_a_audit.source_snapshot_fingerprint or "") == 64

    context = FinancialFormationContext(
        evaluation_dates=("2024-02-29",),
        universe_membership=pd.DataFrame(
            [
                {"date": "2024-02-29", "code": "A"},
                {"date": "2024-02-29", "code": "B"},
            ]
        ),
        calendar_source="path_b_calendar_test",
        calendar_version="v1",
        universe_source="path_b_universe_test",
        universe_version="v1",
        cutoff="2024-02-29",
    )
    _, _, _, path_b_audit = align_financial_bundle(
        bundle,
        horizon="1",
        config=_config(),
        formation_context=context,
    )
    assert path_b_audit.formation_context_fingerprint == context.fingerprint()
    assert "INDEPENDENT_FORMATION_CONTEXT_APPLIED" in path_b_audit.issue_codes
    assert "EVALUATION_CALENDAR_DERIVED_FROM_LABELS" not in path_b_audit.issue_codes
    assert path_b_audit.source_snapshot_fingerprint == path_a_audit.source_snapshot_fingerprint


def test_effective_date_is_strictly_respected() -> None:
    bundle = _financial_bundle(
        [_factor("A", 1.0), _factor("B", 2.0)],
        [
            _return("A", "2024-01-31", 0.01),
            _return("B", "2024-01-31", 0.02),
            _return("A", "2024-02-29", 0.02),
            _return("B", "2024-02-29", 0.03),
        ],
    )
    aligned, report, gate, audit = align_financial_bundle(
        bundle, horizon="1", config=_config()
    )
    assert aligned is not None
    frame = aligned.get_valid_frame()
    assert frame["date"].tolist() == ["2024-02-29", "2024-02-29"]
    assert report.valid_dates == 1
    assert audit.future_rows_excluded == 2
    assert gate.overall_status in {GateStatus.READY, GateStatus.WARNING}


def test_future_only_value_does_not_backfill_history() -> None:
    bundle = _financial_bundle(
        [_factor("A", 1.0, publish_date="2024-03-14", effective_date="2024-03-15")],
        [_return("A", "2024-02-29", 0.01)],
    )
    aligned, _, gate, audit = align_financial_bundle(
        bundle, horizon="1", config=_config()
    )
    assert aligned is None
    assert gate.overall_status is GateStatus.BLOCKED
    assert "NO_PIT_FINANCIAL_SNAPSHOTS" in audit.issue_codes


def test_revision_changes_value_only_after_new_effective_date() -> None:
    bundle = _financial_bundle(
        [
            _factor("A", 1.0),
            _factor(
                "A",
                2.0,
                publish_date="2024-03-14",
                effective_date="2024-03-15",
            ),
        ],
        [
            _return("A", "2024-02-29", 0.01),
            _return("A", "2024-03-29", 0.02),
        ],
    )
    aligned, _, _, audit = align_financial_bundle(
        bundle, horizon="1", config=_config(mad_threshold=None)
    )
    assert aligned is not None
    frame = aligned.get_valid_frame()
    assert frame["raw_factor_value"].tolist() == [1.0, 2.0]
    assert audit.revision_rows_collapsed >= 1


def test_latest_available_report_period_is_selected() -> None:
    bundle = _financial_bundle(
        [
            _factor("A", 1.0, report_period="2023-09-30"),
            _factor(
                "A",
                3.0,
                report_period="2023-12-31",
                publish_date="2024-03-20",
                effective_date="2024-03-21",
            ),
        ],
        [
            _return("A", "2024-02-29", 0.01),
            _return("A", "2024-03-29", 0.02),
        ],
    )
    aligned, _, _, _ = align_financial_bundle(
        bundle, horizon="1", config=_config(mad_threshold=None)
    )
    assert aligned is not None
    frame = aligned.get_valid_frame()
    assert frame["raw_factor_value"].tolist() == [1.0, 3.0]


def test_security_values_do_not_cross_fill() -> None:
    bundle = _financial_bundle(
        [_factor("A", 1.0), _factor("C", 3.0)],
        [
            _return("A", "2024-02-29", 0.01),
            _return("B", "2024-02-29", 0.02),
            _return("C", "2024-02-29", 0.03),
        ],
    )
    aligned, _, _, _ = align_financial_bundle(
        bundle, horizon="1", config=_config()
    )
    assert aligned is not None
    assert aligned.get_valid_frame()["code"].tolist() == ["A", "C"]


def test_stale_financial_value_is_excluded_and_audited() -> None:
    bundle = _financial_bundle(
        [
            _factor(
                "A",
                1.0,
                report_period="2020-12-31",
                publish_date="2021-03-30",
                effective_date="2021-03-31",
            )
        ],
        [_return("A", "2024-02-29", 0.01)],
    )
    aligned, _, gate, audit = align_financial_bundle(
        bundle,
        horizon="1",
        config=_config(max_data_age_days=550),
    )
    assert aligned is None
    assert gate.overall_status is GateStatus.BLOCKED
    assert audit.stale_rows_excluded == 1
    assert "STALE_FINANCIAL_DATA_EXCLUDED" in audit.issue_codes


def test_month_end_schedule_avoids_daily_repetition() -> None:
    return_rows = [
        _return(code, date, value)
        for date in (
            "2024-02-01",
            "2024-02-15",
            "2024-02-29",
            "2024-03-01",
            "2024-03-29",
        )
        for code, value in (("A", 0.01), ("B", 0.02))
    ]
    bundle = _financial_bundle(
        [_factor("A", 1.0), _factor("B", 2.0)],
        return_rows,
    )
    aligned, _, _, audit = align_financial_bundle(
        bundle, horizon="1", config=_config()
    )
    assert aligned is not None
    assert audit.scheduled_dates == ["2024-02-29", "2024-03-29"]
    assert aligned.get_valid_frame()["date"].tolist() == [
        "2024-02-29",
        "2024-02-29",
        "2024-03-29",
        "2024-03-29",
    ]


def test_mad_winsorization_preserves_raw_audit_value() -> None:
    codes = ["A", "B", "C", "D", "E"]
    values = [1.0, 2.0, 3.0, 4.0, 100.0]
    bundle = _financial_bundle(
        [_factor(code, value) for code, value in zip(codes, values)],
        [_return(code, "2024-02-29", value / 100) for code, value in zip(codes, values)],
    )
    aligned, _, _, _ = align_financial_bundle(
        bundle,
        horizon="1",
        config=_config(mad_threshold=3.0),
    )
    assert aligned is not None
    frame = aligned.get_valid_frame().set_index("code")
    assert frame.loc["E", "raw_factor_value"] == 100.0
    assert frame.loc["E", "factor_value"] < 10.0


def test_constant_factor_returns_explicit_not_run() -> None:
    codes = ["A", "B", "C"]
    bundle = _financial_bundle(
        [_factor(code, 1.0) for code in codes],
        [_return(code, "2024-02-29", index / 100) for index, code in enumerate(codes)],
    )
    run = evaluate_financial_bundle(
        bundle, horizon="1", config=_config()
    )
    assert run.gate_result.overall_status is GateStatus.BLOCKED
    assert run.evaluation_result.overall_status is EvaluationStatus.NOT_RUN
    assert "FACTOR_CONSTANT" in run.alignment_report.issue_codes


def test_low_financial_coverage_is_a_warning_with_reason() -> None:
    bundle = _financial_bundle(
        [_factor("A", 1.0), _factor("B", 2.0)],
        [
            _return("A", "2024-02-29", 0.01),
            _return("B", "2024-02-29", 0.02),
            _return("C", "2024-02-29", 0.03),
            _return("D", "2024-02-29", 0.04),
        ],
    )
    run = evaluate_financial_bundle(
        bundle,
        horizon="1",
        config=_config(
            thresholds=GateThresholds(
                min_valid_pair_ratio=0.75,
                min_observations=1,
                min_dates=1,
                min_cross_section_size=1,
                max_factor_missing_ratio=1.0,
                max_return_missing_ratio=1.0,
            )
        ),
    )
    assert run.gate_result.overall_status is GateStatus.WARNING
    assert "FINANCIAL_COVERAGE_LOW" in run.alignment_report.issue_codes
    assert run.gate_result.evidence["financial_coverage_ratio"] == 0.5


def test_insufficient_observations_blocks_evaluation() -> None:
    bundle = _financial_bundle(
        [_factor("A", 1.0), _factor("B", 2.0)],
        [
            _return("A", "2024-02-29", 0.01),
            _return("B", "2024-02-29", 0.02),
        ],
    )
    run = evaluate_financial_bundle(
        bundle,
        horizon="1",
        config=_config(
            thresholds=GateThresholds(
                min_valid_pair_ratio=0.0,
                min_observations=3,
                min_dates=1,
                min_cross_section_size=1,
                max_factor_missing_ratio=1.0,
                max_return_missing_ratio=1.0,
            )
        ),
    )
    assert run.gate_result.overall_status is GateStatus.BLOCKED
    assert "INSUFFICIENT_OBSERVATIONS" in run.alignment_report.issue_codes
    assert run.evaluation_result.overall_status is EvaluationStatus.NOT_RUN


def test_null_factor_value_is_excluded_without_mutating_input() -> None:
    bundle = _financial_bundle(
        [_factor("A", 1.0), _factor("B", None), _factor("C", 3.0)],
        [
            _return("A", "2024-02-29", 0.01),
            _return("B", "2024-02-29", 0.02),
            _return("C", "2024-02-29", 0.03),
        ],
    )
    original = bundle.factor_values.get_frame()
    aligned, report, _, audit = align_financial_bundle(
        bundle,
        horizon="1",
        config=_config(),
    )
    assert aligned is not None
    assert aligned.get_valid_frame()["code"].tolist() == ["A", "C"]
    assert report.valid_pair_rows == 2
    assert audit.missing_factor_rows == 1
    pd.testing.assert_frame_equal(bundle.factor_values.get_frame(), original)


def test_missing_forward_returns_returns_not_run() -> None:
    complete = _financial_bundle(
        [_factor("A", 1.0), _factor("B", 2.0)],
        [
            _return("A", "2024-02-29", 0.01),
            _return("B", "2024-02-29", 0.02),
        ],
    )
    bundle = EvaluationInputBundle(
        factor_record=complete.factor_record,
        factor_values=complete.factor_values,
        forward_returns=None,
    )
    run = evaluate_bundle(
        bundle,
        horizon="1",
        financial_config=_config(),
    )
    assert run.gate_result.overall_status is GateStatus.NOT_RUN
    assert run.evaluation_result.overall_status is EvaluationStatus.NOT_RUN
    assert (
        run.gate_result.not_run_reasons["financial_evaluation"]
        == "no_forward_returns"
    )


def test_financial_metrics_reuse_common_result_structure() -> None:
    codes = ["A", "B", "C", "D", "E"]
    factor_rows = [
        _factor(code, float(index))
        for index, code in enumerate(codes, start=1)
    ]
    return_rows = []
    for month in ("02-29", "03-29", "04-30"):
        for index, code in enumerate(codes, start=1):
            return_rows.append(
                _return(code, f"2024-{month}", float(index) / 100)
            )
    bundle = _financial_bundle(factor_rows, return_rows)
    run = evaluate_financial_bundle(
        bundle,
        horizon="1",
        config=_config(quantiles=5),
    )
    result = run.evaluation_result
    assert result.factor_type == "financial"
    assert result.overall_status is EvaluationStatus.COMPLETED
    assert result.rank_ic_mean == pytest.approx(1.0)
    assert result.pearson_ic_mean == pytest.approx(1.0)
    assert result.monotonicity_spearman == pytest.approx(1.0)
    assert result.long_short_mean == pytest.approx(0.04)


def test_unified_pipeline_dispatches_financial_bundle() -> None:
    codes = ["A", "B", "C"]
    bundle = _financial_bundle(
        [_factor(code, float(index)) for index, code in enumerate(codes, start=1)],
        [
            _return(code, "2024-02-29", float(index) / 100)
            for index, code in enumerate(codes, start=1)
        ],
    )
    run = evaluate_bundle(
        bundle,
        horizon="1",
        financial_config=_config(),
    )
    assert run.evaluation_result.factor_type == "financial"
    assert run.financial_timing_audit is not None
    assert run.evaluation_result.rank_ic_mean == pytest.approx(1.0)


def test_input_frames_are_not_modified() -> None:
    bundle = _financial_bundle(
        [_factor("A", 1.0), _factor("B", 2.0)],
        [
            _return("A", "2024-02-29", 0.01),
            _return("B", "2024-02-29", 0.02),
        ],
    )
    factor_before = bundle.factor_values.get_frame()
    returns_before = bundle.forward_returns.get_frame()
    evaluate_financial_bundle(bundle, horizon="1", config=_config())
    pd.testing.assert_frame_equal(bundle.factor_values.get_frame(), factor_before)
    pd.testing.assert_frame_equal(bundle.forward_returns.get_frame(), returns_before)


def test_financial_run_is_deterministic() -> None:
    bundle = _financial_bundle(
        [_factor("A", 1.0), _factor("B", 2.0), _factor("C", 3.0)],
        [
            _return("A", "2024-02-29", 0.01),
            _return("B", "2024-02-29", 0.02),
            _return("C", "2024-02-29", 0.03),
        ],
    )
    first = evaluate_financial_bundle(bundle, horizon="1", config=_config())
    second = evaluate_financial_bundle(bundle, horizon="1", config=_config())
    assert first.to_dict() == second.to_dict()


def test_price_volume_unified_dispatch_preserves_existing_behavior() -> None:
    factor_id = "PV:SYNTHETIC"
    record = FactorRecord(
        factor_id=factor_id,
        factor_name="synthetic price factor",
        factor_type=FactorType.PRICE_VOLUME,
        value_scope=ValueScope.SECURITY_LEVEL,
        frequency="day",
        version="v1",
        source="synthetic_test_only",
    )
    factors = PriceVolumeBatch(
        factor_id=factor_id,
        factor_type=FactorType.PRICE_VOLUME,
        value_scope=ValueScope.SECURITY_LEVEL,
        version="v1",
        source="synthetic_test_only",
        _frame=pd.DataFrame(
            {
                "date": ["2024-02-29"] * 3,
                "code": ["A", "B", "C"],
                "factor_value": [1.0, 2.0, 3.0],
            }
        ),
    )
    returns = ForwardReturnBatch(
        return_set_id="PV_SYNTH_RET",
        value_scope=ValueScope.SECURITY_LEVEL,
        version="v1",
        source="synthetic_test_only",
        return_definition="synthetic",
        _frame=pd.DataFrame(
            {
                "date": ["2024-02-29"] * 3,
                "code": ["A", "B", "C"],
                "horizon": [1, 1, 1],
                "forward_return": [0.01, 0.02, 0.03],
            }
        ),
    )
    bundle = EvaluationInputBundle(record, factors, returns)
    run = evaluate_bundle(
        bundle,
        horizon="1",
        min_cross_section_size=2,
        quantiles=2,
        stability_window=1,
        stability_step=1,
    )
    assert run.evaluation_result.factor_type == "price_volume"
    assert run.evaluation_result.rank_ic_mean == pytest.approx(1.0)
    assert run.financial_timing_audit is None
