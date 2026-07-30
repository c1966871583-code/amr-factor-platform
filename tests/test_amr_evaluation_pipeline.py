"""Tests for the AMR-owned price-volume evaluation service."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from backend.amr.evaluation_core import EvaluationStatus
from backend.amr.evaluation_input_contract import (
    EvaluationInputContractError,
    FactorRecord,
    FactorType,
    PriceVolumeBatch,
    ValueScope,
)
from backend.amr.evaluation_leakage import LeakageStatus
from backend.amr.evaluation_pipeline import run_price_volume_evaluation


FACTOR_ID = "pipeline-factor"
CODES = [f"{index:06d}.XSHE" for index in range(5)]
DATES = pd.date_range("2026-01-05", periods=5, freq="B")


def _factor_record() -> FactorRecord:
    return FactorRecord(
        factor_id=FACTOR_ID,
        factor_name="pipeline factor",
        factor_type=FactorType.PRICE_VOLUME,
        value_scope=ValueScope.SECURITY_LEVEL,
        frequency="day",
        version="v1",
        source="test",
        universe="test-universe",
    )


def _factor_batch(*, changed_after: str | None = None) -> PriceVolumeBatch:
    rows = []
    for date_index, date in enumerate(DATES):
        for code_index, code in enumerate(CODES):
            value = float(code_index)
            if changed_after is not None and date.strftime("%Y-%m-%d") > changed_after:
                value += 100.0 + date_index
            rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "code": code,
                    "factor_value": value,
                }
            )
    return PriceVolumeBatch(
        factor_id=FACTOR_ID,
        factor_type=FactorType.PRICE_VOLUME,
        value_scope=ValueScope.SECURITY_LEVEL,
        version="v1",
        source="test",
        universe="test-universe",
        _frame=pd.DataFrame(rows),
    )


def _price_panel() -> pd.DataFrame:
    rows = []
    prices = {code: 100.0 for code in CODES}
    for date in DATES:
        for code_index, code in enumerate(CODES):
            rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "code": code,
                    "close": prices[code],
                }
            )
            prices[code] *= 1.0 + (code_index + 1) / 100.0
    return pd.DataFrame(rows)


def _run(**kwargs):
    return run_price_volume_evaluation(
        _factor_record(),
        _factor_batch(),
        _price_panel(),
        horizons=kwargs.pop("horizons", [1]),
        return_set_id="close-returns",
        return_version="v1",
        return_source="test",
        min_cross_section_size=3,
        **kwargs,
    )


def test_single_horizon_runs_complete_chain():
    result = _run()

    assert result.horizons == ("1",)
    assert result.forward_returns.provenance["horizons"] == [1]
    assert result.alignment_reports["1"].valid_pair_rows == 20
    assert result.gate_results["1"].overall_status.value == "ready"
    assert result.evaluations["1"].overall_status is EvaluationStatus.COMPLETED
    assert result.evaluations["1"].rank_ic_mean == pytest.approx(1.0)


def test_multiple_horizons_are_aggregated_into_ic_decay():
    result = _run(horizons=[1, 2])

    assert result.horizons == ("1", "2")
    assert list(result.ic_decay.ic_decay) == ["1d", "2d"]
    assert result.ic_decay.ic_decay["1d"] == pytest.approx(1.0)
    assert result.ic_decay.ic_decay["2d"] == pytest.approx(1.0)
    assert result.ic_decay.issue_codes == []


def test_optional_leakage_check_is_wired():
    result = _run(
        perturbed_factor_values=_factor_batch(changed_after="2026-01-07"),
        leakage_cutoff_date="2026-01-07",
    )

    assert result.leakage is not None
    assert result.leakage.status is LeakageStatus.PASS
    assert result.leakage.post_cutoff_changed_count == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"perturbed_factor_values": _factor_batch()},
        {"leakage_cutoff_date": "2026-01-07"},
    ],
)
def test_partial_leakage_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError, match="must be supplied together"):
        _run(**kwargs)


def test_contract_mismatch_is_rejected():
    mismatched = PriceVolumeBatch(
        factor_id="other-factor",
        factor_type=FactorType.PRICE_VOLUME,
        value_scope=ValueScope.SECURITY_LEVEL,
        version="v1",
        source="test",
        _frame=_factor_batch().get_frame(),
    )

    with pytest.raises(EvaluationInputContractError) as caught:
        run_price_volume_evaluation(
            _factor_record(),
            mismatched,
            _price_panel(),
            horizons=[1],
            return_set_id="close-returns",
            return_version="v1",
            return_source="test",
        )

    assert caught.value.code == "FACTOR_ID_MISMATCH"


def test_inputs_are_not_mutated_and_result_is_json_serializable():
    panel = _price_panel()
    factor_values = _factor_batch()
    panel_before = panel.copy(deep=True)
    values_before = factor_values.get_frame()

    result = run_price_volume_evaluation(
        _factor_record(),
        factor_values,
        panel,
        horizons=(horizon for horizon in [1, 2]),
        return_set_id="close-returns",
        return_version="v1",
        return_source="test",
        min_cross_section_size=3,
    )

    pd.testing.assert_frame_equal(panel, panel_before)
    pd.testing.assert_frame_equal(factor_values.get_frame(), values_before)
    payload = result.to_dict()
    assert payload["forward_returns"]["row_count"] == 50
    json.dumps(payload, allow_nan=False)
