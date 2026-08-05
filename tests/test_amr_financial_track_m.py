"""Synthetic engineering tests for the frozen financial track-M family."""

from __future__ import annotations

import pandas as pd
import pytest

from backend.amr.evaluation_alignment import GateThresholds
from backend.amr.evaluation_financial import (
    FinancialEvaluationConfig,
    FinancialFormationContext,
    evaluate_financial_bundle,
)
from backend.amr.evaluation_financial_track_m import (
    TRACK_M_HYPOTHESES,
    benjamini_hochberg_adjust,
    run_track_m_family,
)
from backend.amr.evaluation_input_contract import (
    EvaluationInputBundle,
    FactorRecord,
    FactorType,
    FinancialBatch,
    ForwardReturnBatch,
    ValueScope,
)

DATES = ("2024-01-31", "2024-02-29", "2024-03-29")
CODES = ("A", "B", "C")


def _context(dates: tuple[str, ...] = DATES) -> FinancialFormationContext:
    return FinancialFormationContext(
        evaluation_dates=dates,
        universe_membership=pd.DataFrame(
            [
                {"date": date, "code": code}
                for date in dates
                for code in CODES
            ]
        ),
        calendar_source="synthetic_test_only",
        calendar_version="v1",
        universe_source="synthetic_test_only",
        universe_version="v1",
        cutoff="2024-03-29",
    )


def _config() -> FinancialEvaluationConfig:
    return FinancialEvaluationConfig(
        thresholds=GateThresholds(
            min_valid_pair_ratio=0.0,
            min_observations=3,
            min_dates=1,
            min_cross_section_size=3,
            max_factor_missing_ratio=1.0,
            max_return_missing_ratio=0.2,
        ),
        min_cross_section_size=3,
        quantiles=3,
        stability_window=2,
        stability_step=1,
    )


def _bundle(
    *,
    factor_id: str = "GPM_DELTA",
    role: str = "FEATURE",
    hypothesis_id: str = "M-E01",
    return_dates: tuple[str, ...] = DATES,
) -> EvaluationInputBundle:
    metadata = {
        "variable_role": role,
        "validation_track": "M",
        "hypothesis_id": hypothesis_id,
        "amr_candidate": True,
    }
    record = FactorRecord(
        factor_id=factor_id,
        factor_name=factor_id,
        factor_type=FactorType.FINANCIAL,
        value_scope=ValueScope.SECURITY_LEVEL,
        frequency="quarterly",
        version="v1",
        source="synthetic_test_only",
        metadata=metadata,
    )
    factor_rows = []
    revisions = (
        ("2024-01-15", (1.0, 2.0, 3.0)),
        ("2024-02-15", (3.0, 1.0, 2.0)),
        ("2024-03-15", (1.0, 3.0, 2.0)),
    )
    for effective_date, values in revisions:
        for code, value in zip(CODES, values):
            factor_rows.append(
                {
                    "code": code,
                    "report_period": "2023-09-30",
                    "publish_date": effective_date,
                    "effective_date": effective_date,
                    "factor_value": value,
                }
            )
    factors = FinancialBatch(
        factor_id=factor_id,
        factor_type=FactorType.FINANCIAL,
        value_scope=ValueScope.SECURITY_LEVEL,
        version="v1",
        source="synthetic_test_only",
        _frame=pd.DataFrame(factor_rows),
        provenance={"data_mode": "synthetic_test_only"},
    )
    returns = ForwardReturnBatch(
        return_set_id="SYNTHETIC_20D",
        value_scope=ValueScope.SECURITY_LEVEL,
        version="v1",
        source="synthetic_test_only",
        return_definition="close_to_close_20d_synthetic",
        _frame=pd.DataFrame(
            [
                {
                    "date": date,
                    "code": code,
                    "horizon": 20,
                    "forward_return": value,
                }
                for date in return_dates
                for code, value in zip(CODES, (0.01, 0.02, 0.03))
            ]
        ),
        provenance={"data_mode": "synthetic_test_only"},
    )
    return EvaluationInputBundle(record, factors, returns)


def test_explicit_calendar_is_not_changed_by_missing_return_labels() -> None:
    context = _context()
    bundle = _bundle(return_dates=("2024-01-31", "2024-03-29"))
    run = evaluate_financial_bundle(
        bundle,
        horizon="20",
        config=_config(),
        formation_context=context,
    )

    assert run.timing_audit.scheduled_dates == list(DATES)
    lineage = run.timing_audit.get_lineage_frame()
    february = lineage[lineage["date"] == "2024-02-29"]
    assert len(february) == 3
    assert february["factor_sample_mask"].all()
    assert not february["valid_pair_mask"].any()
    assert february["exclusion_reason_codes"].str.contains(
        "FORWARD_RETURN_NOT_AVAILABLE"
    ).all()
    assert "RETURN_MISSING_RATIO_HIGH" in run.alignment_report.issue_codes


def test_lineage_sidecar_is_copy_safe_and_fingerprinted() -> None:
    run = evaluate_financial_bundle(
        _bundle(),
        horizon="20",
        config=_config(),
        formation_context=_context(),
    )
    first = run.timing_audit.get_lineage_frame()
    original_reference = first.loc[0, "observation_lineage_reference"]
    first.loc[0, "observation_lineage_reference"] = "mutated"
    second = run.timing_audit.get_lineage_frame()

    assert second.loc[0, "observation_lineage_reference"] == original_reference
    assert run.timing_audit.lineage_row_count == 9
    assert len(run.timing_audit.lineage_fingerprint) == 64
    assert len(run.timing_audit.source_snapshot_fingerprint) == 64
    assert (
        run.timing_audit.formation_context_fingerprint
        == _context().fingerprint()
    )


def test_track_m_registry_blocks_target_role() -> None:
    family = run_track_m_family(
        {"GPM_DELTA": _bundle(role="TARGET")},
        formation_context=_context(),
        config=_config(),
    )
    first = family.results[0]

    assert first.status == "not_run"
    assert "VARIABLE_ROLE_NOT_REGISTERED_FOR_TRACK_M" in first.issue_codes
    assert len(family.results) == 7
    assert family.final_status == "not production ready"


def test_track_m_keeps_raw_direction_and_applies_frozen_family_size() -> None:
    family = run_track_m_family(
        {"GPM_DELTA": _bundle()},
        formation_context=_context(),
        config=_config(),
    )
    first = family.results[0]

    assert first.status == "completed"
    assert first.rank_ic_mean == pytest.approx(1.0 / 3.0)
    assert first.raw_p_value is not None
    assert first.adjusted_q_value is not None
    assert first.adjusted_q_value >= first.raw_p_value
    assert family.results[1].raw_p_value is None
    assert "INCOMPLETE_PREREGISTERED_FAMILY" in family.issue_codes


def test_bh_adjustment_keeps_missing_hypotheses_in_denominator() -> None:
    adjusted = benjamini_hochberg_adjust(
        {"H1": 0.01, "H2": 0.02, "H3": None},
        family_order=("H1", "H2", "H3"),
    )

    assert adjusted == {"H1": pytest.approx(0.03), "H2": pytest.approx(0.03), "H3": None}


def test_frozen_registry_matches_fin_exp_00() -> None:
    assert [
        (item.hypothesis_id, item.factor_id, item.variable_role)
        for item in TRACK_M_HYPOTHESES
    ] == [
        ("M-E01", "GPM_DELTA", "FEATURE"),
        ("M-E02", "OCF_MARGIN", "FEATURE"),
        ("M-E03", "AR_REV_RATIO", "FEATURE"),
        ("M-E04", "AR_REV_GAP", "FEATURE"),
        ("M-E05", "ACCRUAL_GAP_ASSET", "RISK_FEATURE"),
        ("M-E06", "PROFIT_OCF_DIVERGENCE", "RISK_FEATURE"),
        ("M-E07", "AR_ANOMALY", "RISK_FEATURE"),
    ]
