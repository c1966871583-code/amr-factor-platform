"""PV-TEST-1: Stress tests — legal dates, strict dedup assertions, input immutability."""

import json
import time
import numpy as np
import pandas as pd
import pytest

from backend.amr.evaluation_alignment import AlignedEvaluationData, AlignmentReport, GateResult, GateStatus
from backend.amr.evaluation_core import evaluate_price_volume_security_level

SEED = 20260727


def _make_aligned(n_days, n_codes, horizon="1"):
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2015-01-05", periods=n_days, freq="B")
    codes = [f"{i:06d}.XSHE" for i in range(n_codes)]
    rows = []
    for d in range(n_days):
        dt = dates[d].strftime("%Y-%m-%d")
        signal = np.arange(n_codes)
        forward = signal * 0.05 + rng.normal(scale=0.02, size=n_codes)
        for c_idx in range(n_codes):
            rows.append({"date": dt, "code": codes[c_idx], "factor_value": float(signal[c_idx]), "forward_return": float(forward[c_idx]), "horizon": horizon})
    df = pd.DataFrame(rows)
    pd.to_datetime(df["date"], errors="raise")
    return AlignedEvaluationData(factor_id="stress", return_set_id="r1", horizon=horizon, _valid_frame=df, _all_matched_frame=df.copy())


@pytest.mark.parametrize(
    "scale_name,n_days,n_codes,benchmark_s",
    [
        ("S", 250, 300, 30),
        ("M", 750, 300, 60),
        ("L", 1000, 500, 120),
        ("XL", 1250, 800, 180),
    ],
    ids=["S", "M", "L", "XL"],
)
def test_stress_scale(scale_name, n_days, n_codes, benchmark_s):
    aligned = _make_aligned(n_days, n_codes)
    rep = AlignmentReport(factor_id="stress", factor_type="price_volume", value_scope="security_level", return_set_id="r1", horizon="1")
    gate = GateResult(factor_id="stress", overall_status=GateStatus.READY)
    times = []
    for _ in range(3):
        t0 = time.perf_counter(); r = evaluate_price_volume_security_level(aligned, rep, gate, min_cross_section_size=3); times.append(time.perf_counter() - t0)
    median_t = sorted(times)[1]
    print(f"\n[{scale_name}] rows={n_days*n_codes} median={median_t:.3f}s max={max(times):.3f}s status={r.overall_status.value}")
    assert median_t < benchmark_s


# ===================================================================
# Numeric Dedup Stress — strict assertions + input immutability
# ===================================================================

def _make_dedup_subject(fid, seed_off, n_days=100, n_codes=100):
    from backend.amr.evaluation_input_contract import FactorRecord, FactorType, ValueScope, PriceVolumeBatch
    from backend.amr.numeric_deduplication import NumericDedupSubject
    rng = np.random.default_rng(SEED + seed_off)
    dates = pd.date_range("2015-01-05", periods=n_days, freq="B")
    codes = [f"{i:06d}.XSHE" for i in range(n_codes)]
    rows = []
    for d in range(n_days):
        dt = dates[d].strftime("%Y-%m-%d")
        for c_idx in range(n_codes):
            rows.append({"date": dt, "code": codes[c_idx], "factor_value": float(rng.normal())})
    df = pd.DataFrame(rows)
    rec = FactorRecord(factor_id=fid, factor_name=fid, factor_type=FactorType.PRICE_VOLUME, value_scope=ValueScope.SECURITY_LEVEL, frequency="day", version="v1", source="test")
    pvb = PriceVolumeBatch(factor_id=fid, factor_type=FactorType.PRICE_VOLUME, value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="test", _frame=df)
    return NumericDedupSubject(factor_record=rec, factor_values=pvb, dataset_id="ds1", dataset_version=1)


def _dedup_stress(n_comparisons, label):
    from backend.amr.numeric_deduplication import NumericDedupThresholds, NumericDedupStatus, run_value_check

    t0 = time.perf_counter()
    candidate = _make_dedup_subject("candidate", 0)
    existing = [_make_dedup_subject(f"comp_{i}", i + 1) for i in range(n_comparisons)]

    # Deep-copy input frames before call
    cand_before = candidate.factor_values.get_frame().copy()
    exist_before = [s.factor_values.get_frame().copy() for s in existing]
    gen_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    result = run_value_check(candidate, existing, NumericDedupThresholds(threshold=0.85, method="spearman", min_dates=1))
    engine_t = time.perf_counter() - t0

    # Immutability checks
    pd.testing.assert_frame_equal(candidate.factor_values.get_frame(), cand_before)
    for i, s in enumerate(existing):
        pd.testing.assert_frame_equal(s.factor_values.get_frame(), exist_before[i])

    json.dumps(result.to_dict())
    assert result.status is NumericDedupStatus.COMPLETED
    assert result.total_candidates == n_comparisons
    assert result.total_compared == n_comparisons

    print(f"\n[{label}] gen={gen_t:.3f}s engine={engine_t:.3f}s candidates={result.total_candidates} compared={result.total_compared} status={result.status.value}")


def test_dedup_10():
    _dedup_stress(10, "Dedup10")


def test_dedup_100():
    _dedup_stress(100, "Dedup100")


# ===================================================================
# GAP probes
# ===================================================================

class TestGapProbes:
    def test_official_forward_return_generator_is_available(self):
        import importlib

        assert importlib.util.find_spec("backend.amr.forward_returns") is not None

    def test_data_leakage_detector_is_available(self):
        import importlib

        assert (
            importlib.util.find_spec("backend.amr.evaluation_leakage")
            is not None
        )

    def test_json_serializable_at_stress_scale(self):
        from backend.amr.evaluation_core import SecurityLevelEvaluationResult, EvaluationStatus, DailyICResult
        r = SecurityLevelEvaluationResult(factor_id="test", return_set_id="r1", horizon="1", factor_type="price_volume", value_scope="security_level", overall_status=EvaluationStatus.COMPLETED, rank_ic_mean=0.05, daily_results=[DailyICResult(date="2016-01-04", sample_size=10, rank_ic=0.1, pearson_ic=0.1, evaluated=True)])
        json.dumps(r.to_dict())
