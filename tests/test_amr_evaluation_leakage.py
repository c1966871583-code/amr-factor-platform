"""Tests for PV-GAP-4 explicit future-data leakage detection."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import backend.amr.evaluation_leakage as evaluation_leakage
from backend.amr.evaluation_input_contract import (
    FactorType,
    PriceVolumeBatch,
    ValueScope,
)
from backend.amr.evaluation_leakage import (
    LeakageStatus,
    detect_future_data_leakage,
)


def _batch(
    values: list[float],
    *,
    dates: list[str] | None = None,
    codes: list[str] | None = None,
    version: str = "v1",
    frequency: str = "day",
    universe: str | None = "csi300",
) -> PriceVolumeBatch:
    row_count = len(values)
    if dates is None:
        dates = [
            (pd.Timestamp("2024-01-01") + pd.Timedelta(days=index)).date().isoformat()
            for index in range(row_count)
        ]
    if codes is None:
        codes = ["A"] * row_count
    return PriceVolumeBatch(
        factor_id="WQ101:alpha13",
        factor_type=FactorType.PRICE_VOLUME,
        value_scope=ValueScope.SECURITY_LEVEL,
        version=version,
        source="test",
        frequency=frequency,
        universe=universe,
        _frame=pd.DataFrame(
            {
                "date": dates,
                "code": codes,
                "factor_value": values,
            }
        ),
    )


def test_only_post_cutoff_changes_pass():
    baseline = _batch([1.0, 2.0, 3.0, 4.0])
    perturbed = _batch([1.0, 2.0, 30.0, 40.0])

    result = detect_future_data_leakage(
        baseline,
        perturbed,
        cutoff_date="2024-01-02",
    )

    assert result.status is LeakageStatus.PASS
    assert result.compared_count == 2
    assert result.pre_cutoff_changed_count == 0
    assert result.post_cutoff_changed_count == 2
    assert result.evaluated


def test_pre_cutoff_change_detects_leakage():
    baseline = _batch([1.0, 2.0, 3.0])
    perturbed = _batch([1.0, 2.5, 30.0])

    result = detect_future_data_leakage(
        baseline,
        perturbed,
        cutoff_date="2024-01-02",
    )

    assert result.status is LeakageStatus.LEAKAGE_DETECTED
    assert result.pre_cutoff_changed_count == 1
    assert result.issue_codes == ["LOOKAHEAD_LEAKAGE_DETECTED"]
    assert result.max_abs_difference == pytest.approx(0.5)
    assert result.affected_keys[0].date == "2024-01-02"


def test_change_on_cutoff_date_is_historical_and_detected():
    result = detect_future_data_leakage(
        _batch([1.0, 2.0, 3.0]),
        _batch([1.0, 9.0, 3.0]),
        cutoff_date="2024-01-02",
    )

    assert result.status is LeakageStatus.LEAKAGE_DETECTED
    assert result.affected_keys[0].date == "2024-01-02"


def test_row_order_does_not_affect_comparison():
    dates = ["2024-01-02", "2024-01-01", "2024-01-03"]
    baseline = _batch([2.0, 1.0, 3.0], dates=dates, codes=["B", "A", "C"])
    perturbed = _batch(
        [30.0, 1.0, 2.0],
        dates=["2024-01-03", "2024-01-01", "2024-01-02"],
        codes=["C", "A", "B"],
    )

    result = detect_future_data_leakage(
        baseline,
        perturbed,
        cutoff_date="2024-01-02",
    )

    assert result.status is LeakageStatus.PASS
    assert result.post_cutoff_changed_count == 1


def test_tolerance_avoids_noise_but_detects_material_change():
    baseline = _batch([1.0])

    within = detect_future_data_leakage(
        baseline,
        _batch([1.0 + 5e-13]),
        cutoff_date="2024-01-01",
        atol=1e-12,
    )
    beyond = detect_future_data_leakage(
        baseline,
        _batch([1.0 + 2e-12]),
        cutoff_date="2024-01-01",
        atol=1e-12,
    )

    assert within.status is LeakageStatus.PASS
    assert beyond.status is LeakageStatus.LEAKAGE_DETECTED


def test_key_mismatch_is_not_run_fail_closed():
    result = detect_future_data_leakage(
        _batch([1.0], codes=["A"]),
        _batch([1.0], codes=["B"]),
        cutoff_date="2024-01-01",
    )

    assert result.status is LeakageStatus.NOT_RUN
    assert not result.evaluated
    assert result.issue_codes == ["LEAKAGE_KEY_MISMATCH"]


@pytest.mark.parametrize(
    "changed_batch",
    [
        _batch([1.0], version="v2"),
        _batch([1.0], frequency="week"),
        _batch([1.0], universe="csi500"),
    ],
)
def test_batch_identity_mismatch_is_not_run(changed_batch):
    result = detect_future_data_leakage(
        _batch([1.0]),
        changed_batch,
        cutoff_date="2024-01-01",
    )

    assert result.status is LeakageStatus.NOT_RUN
    assert result.issue_codes == ["LEAKAGE_BATCH_IDENTITY_MISMATCH"]


def test_no_pre_cutoff_observation_is_not_run():
    result = detect_future_data_leakage(
        _batch([1.0]),
        _batch([2.0]),
        cutoff_date="2023-12-31",
    )

    assert result.status is LeakageStatus.NOT_RUN
    assert result.issue_codes == ["NO_PRE_CUTOFF_OBSERVATIONS"]


def test_nan_comparison_is_explicit_and_json_safe():
    both_nan = detect_future_data_leakage(
        _batch([float("nan")]),
        _batch([float("nan")]),
        cutoff_date="2024-01-01",
    )
    one_nan = detect_future_data_leakage(
        _batch([float("nan")]),
        _batch([1.0]),
        cutoff_date="2024-01-01",
    )

    assert both_nan.status is LeakageStatus.PASS
    assert one_nan.status is LeakageStatus.LEAKAGE_DETECTED
    assert one_nan.affected_keys[0].baseline_value is None
    assert one_nan.affected_keys[0].absolute_difference is None
    json.dumps(one_nan.to_dict(), allow_nan=False)


def test_inputs_are_not_mutated():
    baseline = _batch([1.0, 2.0])
    perturbed = _batch([1.0, 3.0])
    baseline_before = baseline.get_frame()
    perturbed_before = perturbed.get_frame()

    detect_future_data_leakage(
        baseline,
        perturbed,
        cutoff_date="2024-01-02",
    )

    assert_frame_equal(baseline.get_frame(), baseline_before)
    assert_frame_equal(perturbed.get_frame(), perturbed_before)


def test_affected_keys_are_bounded_and_deterministic():
    dates = ["2024-01-01"] * 3
    baseline = _batch([0.0, 0.0, 0.0], dates=dates, codes=["B", "A", "C"])
    perturbed = _batch([1.0, 1.0, 1.0], dates=dates, codes=["B", "A", "C"])

    result = detect_future_data_leakage(
        baseline,
        perturbed,
        cutoff_date="2024-01-01",
        max_affected_keys=2,
    )

    assert result.pre_cutoff_changed_count == 3
    assert [item.code for item in result.affected_keys] == ["A", "B"]


@pytest.mark.parametrize("value", ["2024-1-01", "not-a-date", 20240101])
def test_invalid_cutoff_date_is_rejected(value):
    with pytest.raises(ValueError, match="cutoff_date"):
        detect_future_data_leakage(
            _batch([1.0]),
            _batch([1.0]),
            cutoff_date=value,
        )


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("atol", -1.0),
        ("atol", float("inf")),
        ("rtol", -1.0),
        ("max_affected_keys", -1),
        ("max_affected_keys", True),
    ],
)
def test_invalid_configuration_is_rejected(argument, value):
    kwargs = {argument: value}
    with pytest.raises(ValueError):
        detect_future_data_leakage(
            _batch([1.0]),
            _batch([1.0]),
            cutoff_date="2024-01-01",
            **kwargs,
        )


def _compute_test_factor(raw: pd.DataFrame, *, lookahead: bool) -> PriceVolumeBatch:
    ordered = raw.sort_values(["code", "date"]).copy()
    grouped_close = ordered.groupby("code", sort=False)["close"]
    if lookahead:
        ordered["factor_value"] = grouped_close.shift(-1) / ordered["close"] - 1.0
    else:
        ordered["factor_value"] = grouped_close.pct_change(fill_method=None)
    return _batch(
        ordered["factor_value"].tolist(),
        dates=ordered["date"].tolist(),
        codes=ordered["code"].tolist(),
    )


def test_realistic_future_perturbation_separates_causal_and_leaking_factor():
    raw = pd.DataFrame(
        {
            "date": [
                "2024-01-01",
                "2024-01-02",
                "2024-01-03",
                "2024-01-04",
                "2024-01-05",
            ]
            * 2,
            "code": ["A"] * 5 + ["B"] * 5,
            "close": [10.0, 10.5, 11.0, 11.5, 12.0, 20.0, 20.5, 21.0, 21.5, 22.0],
        }
    )
    perturbed_raw = raw.copy()
    perturbed_raw.loc[perturbed_raw["date"] > "2024-01-03", "close"] *= 10.0

    causal_result = detect_future_data_leakage(
        _compute_test_factor(raw, lookahead=False),
        _compute_test_factor(perturbed_raw, lookahead=False),
        cutoff_date="2024-01-03",
    )
    leaking_result = detect_future_data_leakage(
        _compute_test_factor(raw, lookahead=True),
        _compute_test_factor(perturbed_raw, lookahead=True),
        cutoff_date="2024-01-03",
    )

    assert causal_result.status is LeakageStatus.PASS
    assert leaking_result.status is LeakageStatus.LEAKAGE_DETECTED
    assert leaking_result.pre_cutoff_changed_count == 2


def test_module_has_no_network_database_or_dynamic_execution_dependency():
    module_path = Path(evaluation_leakage.__file__)
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported_modules = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported_modules.update(
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    )
    forbidden_modules = ("requests", "httpx", "urllib", "socket", "supabase")
    assert not any(
        name == forbidden or name.startswith(f"{forbidden}.")
        for name in imported_modules
        for forbidden in forbidden_modules
    )

    forbidden_calls = {"eval", "exec", "compile"}
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert called_names.isdisjoint(forbidden_calls)
