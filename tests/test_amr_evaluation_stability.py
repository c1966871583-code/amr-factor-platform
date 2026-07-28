"""P0-4B-STEP5: IC decay and rolling-stability tests."""

from dataclasses import dataclass

import numpy as np
import pytest

from backend.amr.evaluation_stability import (
    ICDecayResult,
    ICStabilityResult,
    evaluate_ic_decay,
    evaluate_ic_stability,
)


@dataclass
class _Evaluation:
    horizon: str | None
    rank_ic_mean: float | None
    pearson_ic_mean: float | None


class TestICStability:
    def test_insufficient_observations_uses_approved_defaults(self):
        result = evaluate_ic_stability(["2026-01-01"], [0.1])

        assert result.rolling_means == []
        assert result.n_total == 1
        assert result.window == 60
        assert result.step == 20
        assert result.trend_slope is None
        assert result.issue_codes == ["INSUFFICIENT_IC_OBSERVATIONS"]

    def test_rolling_window_metrics(self):
        result = evaluate_ic_stability(
            [f"2026-01-{day:02d}" for day in range(1, 6)],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            window=3,
            step=2,
        )

        assert len(result.rolling_means) == 2
        first = result.rolling_means[0]
        assert first.start_date == "2026-01-01"
        assert first.end_date == "2026-01-03"
        assert first.mean_ic == pytest.approx(2.0)
        assert first.ic_std == pytest.approx(1.0)
        assert first.ic_ir == pytest.approx(2.0)
        assert first.positive_ratio == pytest.approx(1.0)
        assert first.n_obs == 3

    def test_nonfinite_values_are_filtered(self):
        result = evaluate_ic_stability(
            ["a", "b", "c", "d", "e"],
            [0.1, None, np.nan, np.inf, 0.3],
            window=2,
            step=1,
        )

        assert result.n_total == 2
        assert len(result.rolling_means) == 1
        assert result.rolling_means[0].start_date == "a"
        assert result.rolling_means[0].end_date == "e"
        assert result.rolling_means[0].mean_ic == pytest.approx(0.2)

    def test_calendar_gaps_are_not_filled(self):
        result = evaluate_ic_stability(
            ["2026-01-01", "2026-01-10", "2026-02-01"],
            [0.1, 0.2, 0.3],
            window=2,
            step=1,
        )

        assert len(result.rolling_means) == 2
        assert result.rolling_means[0].end_date == "2026-01-10"
        assert result.rolling_means[1].start_date == "2026-01-10"
        assert result.n_total == 3

    def test_constant_series_has_none_ir_and_trend_pvalue(self):
        result = evaluate_ic_stability(
            ["a", "b", "c", "d"],
            [0.2, 0.2, 0.2, 0.2],
            window=2,
            step=2,
        )

        assert all(window.ic_std == 0.0 for window in result.rolling_means)
        assert all(window.ic_ir is None for window in result.rolling_means)
        assert result.trend_slope == 0.0
        assert result.trend_pvalue is None
        assert result.issue_codes == ["ZERO_IC_VARIANCE"]

    def test_negative_direction_is_preserved(self):
        result = evaluate_ic_stability(
            ["a", "b", "c"],
            [-0.1, -0.2, -0.3],
            window=3,
            step=1,
        )

        assert result.rolling_means[0].mean_ic == pytest.approx(-0.2)
        assert result.rolling_means[0].positive_ratio == 0.0
        assert result.trend_slope < 0

    def test_trend_statistics_use_signed_daily_values(self):
        values = np.linspace(0.2, -0.2, 20)
        result = evaluate_ic_stability(
            [str(index) for index in range(20)],
            list(values),
            window=5,
            step=5,
        )

        assert result.trend_slope < 0
        assert result.trend_r_squared == pytest.approx(1.0)
        assert result.trend_pvalue is not None
        assert result.trend_pvalue < 0.05

    def test_split_sample_metrics(self):
        result = evaluate_ic_stability(
            ["a", "b", "c", "d"],
            [1.0, 2.0, 3.0, 4.0],
            window=2,
            step=1,
        )

        assert result.first_half_mean == pytest.approx(1.5)
        assert result.second_half_mean == pytest.approx(3.5)
        assert result.split_difference == pytest.approx(2.0)

    def test_single_observation_custom_window_has_no_split_metrics(self):
        result = evaluate_ic_stability(["a"], [0.1], window=1)

        assert len(result.rolling_means) == 1
        assert result.first_half_mean is None
        assert result.second_half_mean is None
        assert result.split_difference is None

    def test_length_mismatch_rejected(self):
        with pytest.raises(ValueError, match="equal length"):
            evaluate_ic_stability(["a"], [0.1, 0.2])

    def test_invalid_window_and_step_rejected(self):
        for kwargs in ({"window": 0}, {"window": True}, {"step": 0}, {"step": False}):
            with pytest.raises(ValueError, match="positive integer"):
                evaluate_ic_stability(["a"], [0.1], **kwargs)

    def test_to_dict_uses_compatible_field_names(self):
        payload = evaluate_ic_stability(
            ["a", "b"], [0.1, 0.3], window=2, step=1
        ).to_dict()

        assert set(payload) == {
            "rolling_means",
            "trend_slope",
            "trend_intercept",
            "trend_r_squared",
            "trend_pvalue",
            "first_half_mean",
            "second_half_mean",
            "split_difference",
            "n_total",
            "window",
            "step",
            "issue_codes",
        }
        assert set(payload["rolling_means"][0]) == {
            "start_date",
            "end_date",
            "mean_ic",
            "ic_std",
            "ic_ir",
            "positive_ratio",
            "n_obs",
        }
        assert "decay_warning" not in payload
        assert "half_life_days" not in payload


class TestICDecay:
    def test_default_horizon_curve(self):
        evaluations = [
            _Evaluation("1", 0.08, 0.07),
            _Evaluation("5d", 0.06, 0.05),
            _Evaluation("10", 0.04, 0.03),
            _Evaluation("20d", 0.02, 0.01),
        ]

        result = evaluate_ic_decay(evaluations)

        assert result.ic_decay == {
            "1d": 0.08,
            "5d": 0.06,
            "10d": 0.04,
            "20d": 0.02,
        }
        assert result.pearson_ic_decay == {
            "1d": 0.07,
            "5d": 0.05,
            "10d": 0.03,
            "20d": 0.01,
        }
        assert result.issue_codes == []

    def test_rank_and_pearson_are_independent(self):
        result = evaluate_ic_decay(
            [
                _Evaluation("1d", 0.1, -0.1),
                _Evaluation("5d", 0.2, -0.2),
            ],
            horizons=("1d", "5d"),
        )

        assert result.ic_decay == {"1d": 0.1, "5d": 0.2}
        assert result.pearson_ic_decay == {"1d": -0.1, "5d": -0.2}

    def test_negative_decay_values_are_not_flipped(self):
        result = evaluate_ic_decay(
            [_Evaluation("1d", -0.08, -0.07)],
            horizons=("1d",),
        )

        assert result.ic_decay["1d"] == -0.08
        assert result.pearson_ic_decay["1d"] == -0.07

    def test_missing_horizons_are_retained_as_none(self):
        result = evaluate_ic_decay([_Evaluation("1d", 0.1, 0.2)])

        assert result.ic_decay["5d"] is None
        assert result.pearson_ic_decay["20d"] is None
        assert result.issue_codes == ["PARTIAL_IC_DECAY_HORIZONS"]

    def test_no_valid_horizon_values(self):
        result = evaluate_ic_decay([_Evaluation("1d", None, np.nan)])

        assert all(value is None for value in result.ic_decay.values())
        assert all(value is None for value in result.pearson_ic_decay.values())
        assert result.issue_codes == ["NO_VALID_IC_DECAY_HORIZONS"]

    def test_custom_horizons_are_normalised_and_ordered(self):
        result = evaluate_ic_decay(
            [_Evaluation("5", 0.5, 0.4), _Evaluation("1d", 0.1, 0.2)],
            horizons=(1, "5D"),
        )

        assert list(result.ic_decay) == ["1d", "5d"]
        assert result.ic_decay == {"1d": 0.1, "5d": 0.5}

    def test_duplicate_and_invalid_horizons_are_rejected(self):
        with pytest.raises(ValueError, match="duplicate"):
            evaluate_ic_decay(
                [_Evaluation("1", 0.1, 0.1), _Evaluation("1d", 0.2, 0.2)]
            )
        with pytest.raises(ValueError, match="horizon"):
            evaluate_ic_decay([], horizons=("weekly",))

    def test_decay_result_serialization_has_no_reserved_metrics(self):
        result = evaluate_ic_decay(
            [_Evaluation("1d", 0.1, 0.2)],
            horizons=("1d",),
        )
        payload = result.to_dict()

        assert isinstance(result, ICDecayResult)
        assert set(payload) == {"ic_decay", "pearson_ic_decay", "issue_codes"}
        assert "decay_ratio" not in payload
        assert "half_life_days" not in payload
        assert isinstance(
            evaluate_ic_stability(["a"], [0.1]), ICStabilityResult
        )
