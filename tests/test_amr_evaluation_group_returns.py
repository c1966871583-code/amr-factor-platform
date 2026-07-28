"""P0-4B-STEP4: Quantile and long-short return tests."""

import numpy as np
import pandas as pd
import pytest

from backend.amr.evaluation_group_returns import evaluate_group_returns


def _linear_frame(
    *,
    date: str = "2016-01-04",
    count: int = 10,
    reverse_returns: bool = False,
) -> pd.DataFrame:
    factor_values = np.arange(count, dtype=float)
    forward_returns = (
        factor_values[::-1].copy() if reverse_returns else factor_values.copy()
    )
    return pd.DataFrame(
        {
            "date": [date] * count,
            "code": [f"{index:06d}" for index in range(count)],
            "factor_value": factor_values,
            "forward_return": forward_returns,
            "horizon": ["1"] * count,
        }
    )


def test_default_five_quantiles_use_equal_weight_returns():
    result = evaluate_group_returns(_linear_frame())

    assert result.quantiles == 5
    assert result.quantile_returns == pytest.approx(
        {"1": 0.5, "2": 2.5, "3": 4.5, "4": 6.5, "5": 8.5}
    )


def test_custom_quantile_count_is_supported():
    result = evaluate_group_returns(_linear_frame(), quantiles=2)

    assert result.quantiles == 2
    assert result.quantile_returns == pytest.approx({"1": 2.0, "2": 7.0})


def test_positive_factor_long_short_is_positive():
    result = evaluate_group_returns(_linear_frame())

    assert result.long_short_mean == pytest.approx(8.0)


def test_negative_factor_long_short_is_not_flipped():
    result = evaluate_group_returns(_linear_frame(reverse_returns=True))

    assert result.long_short_mean == pytest.approx(-8.0)


def test_dates_are_aggregated_with_equal_weight():
    first = _linear_frame(date="2016-01-04", count=5)
    second = _linear_frame(date="2016-01-05", count=10)
    second["forward_return"] += 10.0

    result = evaluate_group_returns(pd.concat([first, second], ignore_index=True))

    assert result.quantile_returns["1"] == pytest.approx(5.25)
    assert result.quantile_returns["5"] == pytest.approx(11.25)


def test_monotonicity_preserves_negative_direction():
    result = evaluate_group_returns(_linear_frame(reverse_returns=True))

    assert result.monotonicity_spearman == pytest.approx(-1.0)


def test_constant_group_returns_have_no_monotonicity():
    frame = _linear_frame()
    frame["forward_return"] = 1.0

    result = evaluate_group_returns(frame)

    assert result.monotonicity_spearman is None


def test_ties_are_not_split_to_force_quantiles():
    frame = _linear_frame()
    frame["factor_value"] = [0.0] * 5 + [1.0] * 5

    result = evaluate_group_returns(frame)

    daily = result.daily_group_returns[0]
    assert daily.evaluated is False
    assert daily.issue_codes == [
        "INSUFFICIENT_UNIQUE_FACTOR_VALUES_FOR_GROUPS"
    ]


def test_insufficient_sample_excludes_date():
    result = evaluate_group_returns(_linear_frame(count=4))

    daily = result.daily_group_returns[0]
    assert daily.evaluated is False
    assert daily.issue_codes == ["INSUFFICIENT_GROUP_SAMPLE"]


def test_partial_dates_use_remaining_valid_dates():
    valid = _linear_frame(date="2016-01-04")
    invalid = _linear_frame(date="2016-01-05")
    invalid["factor_value"] = 1.0

    result = evaluate_group_returns(pd.concat([valid, invalid], ignore_index=True))

    assert result.long_short_mean == pytest.approx(8.0)
    assert result.issue_codes == ["PARTIAL_GROUP_RETURN_DATES"]
    assert [daily.evaluated for daily in result.daily_group_returns] == [True, False]


def test_all_invalid_dates_return_empty_summary():
    frame = _linear_frame()
    frame["factor_value"] = 1.0

    result = evaluate_group_returns(frame)

    assert result.quantile_returns == {}
    assert result.long_short_mean is None
    assert result.monotonicity_spearman is None
    assert result.issue_codes == ["NO_VALID_GROUP_RETURN_DATES"]


def test_nonfinite_rows_are_filtered():
    frame = _linear_frame(count=7)
    frame.loc[5, "factor_value"] = np.inf
    frame.loc[6, "forward_return"] = np.nan

    result = evaluate_group_returns(frame)

    daily = result.daily_group_returns[0]
    assert daily.evaluated is True
    assert daily.sample_size == 5


def test_invalid_quantile_values_raise():
    for value in (True, 1, 0, -1, 2.5, "5", None):
        with pytest.raises(ValueError):
            evaluate_group_returns(_linear_frame(), quantiles=value)


def test_input_frame_is_not_mutated():
    frame = _linear_frame()
    original = frame.copy(deep=True)

    evaluate_group_returns(frame)

    pd.testing.assert_frame_equal(frame, original)


def test_to_dict_uses_string_keys_and_daily_contract():
    payload = evaluate_group_returns(_linear_frame()).to_dict()

    assert list(payload["quantile_returns"]) == ["1", "2", "3", "4", "5"]
    daily = payload["daily_group_returns"][0]
    assert set(daily) == {
        "date",
        "sample_size",
        "quantile_returns",
        "long_short_return",
        "evaluated",
        "issue_codes",
    }
    assert list(daily["quantile_returns"]) == ["1", "2", "3", "4", "5"]
