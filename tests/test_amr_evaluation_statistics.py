"""Tests for P0-4B-STEP2 Newey-West/HAC statistics."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

import backend.amr.evaluation_statistics as evaluation_statistics
from backend.amr.evaluation_statistics import hac_t_stat, newey_west_se


def _ar1(phi: float, *, sample_size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    innovations = rng.normal(size=sample_size + 500)
    values = np.empty_like(innovations)
    values[0] = innovations[0]
    for index in range(1, values.size):
        values[index] = phi * values[index - 1] + innovations[index]
    return values[-sample_size:]


def _iid_standard_error(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1) / math.sqrt(values.size))


def test_positive_autocorrelation_increases_hac_standard_error():
    values = _ar1(0.7, sample_size=5_000, seed=101)

    result = newey_west_se(values)

    assert result is not None
    assert result > _iid_standard_error(values)


def test_negative_autocorrelation_decreases_hac_standard_error():
    values = _ar1(-0.5, sample_size=5_000, seed=202)

    result = newey_west_se(values)

    assert result is not None
    assert result < _iid_standard_error(values)


def test_iid_hac_standard_error_is_within_ten_percent_of_iid():
    values = np.random.default_rng(303).normal(size=10_000)

    result = newey_west_se(values)
    iid_result = _iid_standard_error(values)

    assert result is not None
    assert abs(result - iid_result) / iid_result < 0.10


def test_default_bandwidth_matches_newey_west_1994_rule():
    values = np.random.default_rng(404).normal(size=250)
    expected_lag = math.floor(4.0 * (values.size / 100.0) ** (2.0 / 9.0))

    assert newey_west_se(values) == pytest.approx(
        newey_west_se(values, max_lag=expected_lag)
    )


def test_zero_lag_matches_iid_population_variance_convention():
    values = np.array([0.5, -1.0, 2.5, 4.0, -0.5])
    centered = values - values.mean()
    expected = math.sqrt(float(np.dot(centered, centered)) / values.size**2)

    assert newey_west_se(values, max_lag=0) == pytest.approx(expected)


def test_max_lag_at_or_above_sample_size_is_clamped():
    values = np.array([0.5, -1.0, 2.5, 4.0, -0.5])

    assert newey_west_se(values, max_lag=100) == pytest.approx(
        newey_west_se(values, max_lag=values.size - 1)
    )


def test_hac_t_stat_is_mean_divided_by_hac_standard_error():
    values = _ar1(0.4, sample_size=1_000, seed=505) + 0.2
    standard_error = newey_west_se(values, max_lag=5)

    assert standard_error is not None
    assert hac_t_stat(values, max_lag=5) == pytest.approx(
        float(np.mean(values)) / standard_error
    )


@pytest.mark.parametrize("values", [[], [1.0], [1.0, 2.0]])
def test_fewer_than_three_observations_return_none(values):
    assert newey_west_se(values) is None
    assert hac_t_stat(values) is None


def test_constant_input_returns_none():
    values = np.full(100, 3.5)

    assert newey_west_se(values) is None
    assert hac_t_stat(values) is None


@pytest.mark.parametrize(
    "values",
    [
        [1.0, float("nan"), 2.0],
        [1.0, float("inf"), 2.0],
        [1.0, float("-inf"), 2.0],
    ],
)
def test_nonfinite_input_returns_none(values):
    assert newey_west_se(values) is None
    assert hac_t_stat(values) is None


@pytest.mark.parametrize("max_lag", [-1, 1.5, True])
def test_invalid_max_lag_is_rejected(max_lag):
    with pytest.raises(ValueError, match="max_lag"):
        newey_west_se([1.0, 2.0, 4.0], max_lag=max_lag)


def test_module_does_not_import_statsmodels():
    module_path = Path(evaluation_statistics.__file__)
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

    assert not any(name == "statsmodels" or name.startswith("statsmodels.") for name in imported_modules)
