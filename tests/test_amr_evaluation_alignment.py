"""P0-4A-STEP1: Tests for evaluation alignment and gating."""

import warnings

import pandas as pd
import pytest

from backend.amr.evaluation_alignment import (
    GateStatus,
    GateThresholds,
    align_price_volume_bundle,
)
from backend.amr.evaluation_input_contract import (
    EvaluationInputBundle,
    FactorRecord,
    FactorType,
    FinancialBatch,
    ForwardReturnBatch,
    MacroBatch,
    PriceVolumeBatch,
    ValueScope,
)


# ===================================================================
# GateThresholds
# ===================================================================


class TestThresholds:
    def test_defaults(self):
        t = GateThresholds()
        assert t.min_valid_pair_ratio == 0.0

    def test_rejects_out_of_range_ratio(self):
        with pytest.raises(ValueError):
            GateThresholds(min_valid_pair_ratio=1.5)

    def test_rejects_negative_observations(self):
        with pytest.raises(ValueError):
            GateThresholds(min_observations=0)

    def test_to_dict(self):
        d = GateThresholds(min_dates=5).to_dict()
        assert d["min_dates"] == 5


# ===================================================================
# Helpers
# ===================================================================


def _rec(fid="WQ101:alpha13"):
    return FactorRecord(factor_id=fid, factor_name="x", factor_type=FactorType.PRICE_VOLUME, value_scope=ValueScope.SECURITY_LEVEL, frequency="day", version="v1", source="t")


def _pv(fid="WQ101:alpha13", **kw):
    d = {"date": ["2016-01-04", "2016-01-05"], "code": ["A", "A"], "factor_value": [-0.5, 0.3]}
    d.update(kw)
    return PriceVolumeBatch(factor_id=fid, factor_type=FactorType.PRICE_VOLUME, value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", _frame=pd.DataFrame(d))


def _ret(fid="WQ101:alpha13", **kw):
    d = {"date": ["2016-01-04", "2016-01-05"], "code": ["A", "A"], "horizon": [1, 1], "forward_return": [0.01, -0.02]}
    d.update(kw)
    return ForwardReturnBatch(return_set_id="r1", value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", return_definition="d", _frame=pd.DataFrame(d))


def _bun(fid="WQ101:alpha13", fv=None, fr=None):
    return EvaluationInputBundle(factor_record=_rec(fid), factor_values=fv or _pv(fid), forward_returns=fr)


# ===================================================================
# Happy path
# ===================================================================


class TestHappyPath:
    def test_single_horizon_aligns(self):
        a, r, g = align_price_volume_bundle(_bun(fr=_ret()), horizon="1")
        assert a is not None
        assert r.key_matched_rows == 2
        assert r.valid_pair_rows == 2
        assert g.overall_status == GateStatus.READY

    def test_only_selected_horizon(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 2, "code": ["A", "A"], "horizon": [1, 5], "forward_return": [0.01, 0.02]})
        fr = ForwardReturnBatch(return_set_id="r1", value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", return_definition="d", _frame=df)
        a, r, g = align_price_volume_bundle(_bun(fr=fr), horizon="1")
        assert r.selected_return_rows == 1
        assert r.key_matched_rows == 1

    def test_multi_horizon_no_duplication(self):
        df = pd.DataFrame({"date": ["2016-01-04", "2016-01-04"], "code": ["A", "A"], "horizon": [1, 5], "forward_return": [0.01, 0.02]})
        fr = ForwardReturnBatch(return_set_id="r1", value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", return_definition="d", _frame=df)
        a, r, g = align_price_volume_bundle(_bun(fr=fr), horizon="1")
        assert r.key_matched_rows == 1

    def test_partial_match_stats(self):
        fv = _pv(code=["A", "B"])
        df = pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "horizon": [1], "forward_return": [0.01]})
        fr = ForwardReturnBatch(return_set_id="r1", value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", return_definition="d", _frame=df)
        a, r, g = align_price_volume_bundle(_bun(fv=fv, fr=fr), horizon="1")
        assert r.original_factor_rows == 2
        assert r.key_matched_rows == 1
        assert r.unmatched_factor_rows == 1

    def test_ratios(self):
        a, r, g = align_price_volume_bundle(_bun(fr=_ret()), horizon="1")
        assert r.factor_key_match_ratio == 1.0
        assert r.return_key_match_ratio == 1.0
        assert r.valid_pair_ratio == 1.0

    def test_aligned_data_columns(self):
        a, r, g = align_price_volume_bundle(_bun(fr=_ret()), horizon="1")
        assert list(a.get_valid_frame().columns) == ["date", "code", "factor_value", "forward_return", "horizon"]

    def test_aligned_data_defensive(self):
        a, r, g = align_price_volume_bundle(_bun(fr=_ret()), horizon="1")
        df = a.get_valid_frame()
        df.iloc[0, 3] = 999
        assert a.get_valid_frame().iloc[0, 3] != 999

    def test_matched_frames_preserve_semantics_without_reindex_warning(self):
        fv = _pv(
            date=["2016-01-04"] * 4,
            code=["A", "C", "D", "X"],
            factor_value=[1.0, 2.0, 3.0, 4.0],
        )
        fr = _ret(
            date=["2016-01-04"] * 4,
            code=["A", "B", "C", "D"],
            horizon=[1] * 4,
            forward_return=[0.1, 0.2, float("nan"), 0.4],
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            aligned, report, gate = align_price_volume_bundle(_bun(fv=fv, fr=fr), horizon="1")

        assert aligned is not None
        assert gate.overall_status == GateStatus.READY
        assert report.key_matched_rows == 3
        assert report.valid_pair_rows == 2
        assert report.unmatched_factor_rows == 1
        assert report.unmatched_return_rows == 1

        expected_all = pd.DataFrame(
            {
                "date": ["2016-01-04"] * 3,
                "code": ["A", "C", "D"],
                "factor_value": [1.0, 2.0, 3.0],
                "forward_return": [0.1, float("nan"), 0.4],
            }
        )
        pd.testing.assert_frame_equal(
            aligned.get_all_matched_frame().reset_index(drop=True),
            expected_all,
        )

        expected_valid = expected_all.loc[[0, 2]].reset_index(drop=True)
        expected_valid["horizon"] = "1"
        pd.testing.assert_frame_equal(
            aligned.get_valid_frame().reset_index(drop=True),
            expected_valid,
        )


# ===================================================================
# Horizon gates
# ===================================================================


class TestHorizon:
    def test_no_forward_returns(self):
        a, r, g = align_price_volume_bundle(_bun(fr=None), horizon="1")
        assert g.overall_status == GateStatus.NOT_RUN

    def test_horizon_not_found(self):
        a, r, g = align_price_volume_bundle(_bun(fr=_ret()), horizon="99")
        assert g.overall_status == GateStatus.NOT_RUN
        assert any(e.code == "HORIZON_NOT_FOUND" for e in g.errors)


# ===================================================================
# Scope gates
# ===================================================================


class TestScope:
    def test_financial_not_applicable(self):
        r = FactorRecord(factor_id="f", factor_name="x", factor_type=FactorType.FINANCIAL, value_scope=ValueScope.SECURITY_LEVEL, frequency="q", version="v1", source="t")
        fv = FinancialBatch(factor_id="f", factor_type=FactorType.FINANCIAL, value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", _frame=pd.DataFrame({"code": ["A"], "report_period": ["2023-03-31"], "publish_date": ["2023-04-28"], "effective_date": ["2023-04-29"], "factor_value": [0.5]}))
        b = EvaluationInputBundle(factor_record=r, factor_values=fv)
        a, rp, g = align_price_volume_bundle(b, horizon="1")
        assert g.overall_status == GateStatus.NOT_APPLICABLE

    def test_macro_not_applicable(self):
        r = FactorRecord(factor_id="m", factor_name="x", factor_type=FactorType.MACRO, value_scope=ValueScope.SECURITY_LEVEL, frequency="m", version="v1", source="t")
        fv = MacroBatch(factor_id="m", factor_type=FactorType.MACRO, value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", _frame=pd.DataFrame({"code": ["A"], "region_or_market": ["CN"], "observation_period": ["2023-01-01"], "release_date": ["2023-01-31"], "effective_date": ["2023-02-01"], "factor_value": [50.0]}))
        b = EvaluationInputBundle(factor_record=r, factor_values=fv)
        a, rp, g = align_price_volume_bundle(b, horizon="1")
        assert g.overall_status == GateStatus.NOT_APPLICABLE

    def test_market_level_not_applicable(self):
        r = FactorRecord(factor_id="mkt", factor_name="x", factor_type=FactorType.MACRO, value_scope=ValueScope.MARKET_LEVEL, frequency="m", version="v1", source="t")
        fv = MacroBatch(factor_id="mkt", factor_type=FactorType.MACRO, value_scope=ValueScope.MARKET_LEVEL, version="v1", source="t", _frame=pd.DataFrame({"region_or_market": ["CN"], "observation_period": ["2023-01-01"], "release_date": ["2023-01-31"], "effective_date": ["2023-02-01"], "factor_value": [50.0]}))
        b = EvaluationInputBundle(factor_record=r, factor_values=fv)
        a, rp, g = align_price_volume_bundle(b, horizon="1")
        assert g.overall_status == GateStatus.NOT_APPLICABLE


# ===================================================================
# Zero match
# ===================================================================


class TestZeroMatch:
    def test_zero_key_match_blocked(self):
        fv = _pv(date=["2016-01-04"], code=["X"], factor_value=[0.5])
        fr = ForwardReturnBatch(return_set_id="r1", value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", return_definition="d", _frame=pd.DataFrame({"date": ["2016-01-05"], "code": ["Y"], "horizon": [1], "forward_return": [0.01]}))
        a, r, g = align_price_volume_bundle(_bun(fv=fv, fr=fr), horizon="1")
        assert g.overall_status == GateStatus.BLOCKED
        assert any(e.code == "ALIGNMENT_NO_MATCH" for e in g.errors)


# ===================================================================
# NaN
# ===================================================================


class TestNaN:
    def test_nan_not_counted_as_valid(self):
        fv = _pv(factor_value=[float("nan")], date=["2016-01-04"], code=["A"])
        df = pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "horizon": [1], "forward_return": [0.01]})
        fr = ForwardReturnBatch(return_set_id="r1", value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", return_definition="d", _frame=df)
        a, r, g = align_price_volume_bundle(_bun(fv=fv, fr=fr), horizon="1")
        assert r.key_matched_rows == 1
        assert r.valid_pair_rows == 0


# ===================================================================
# Constant
# ===================================================================


class TestConstant:
    def test_all_constant_blocked(self):
        fv = _pv(factor_value=[0.5, 0.5])
        a, r, g = align_price_volume_bundle(_bun(fv=fv, fr=_ret()), horizon="1")
        assert g.overall_status == GateStatus.BLOCKED

    def test_daily_cross_section_constant_warns(self):
        fv = _pv(fid="a", date=["2016-01-04", "2016-01-04", "2016-01-05", "2016-01-05"], code=["A", "B", "A", "B"], factor_value=[0.5, 0.5, 0.3, 0.5])
        fr = ForwardReturnBatch(return_set_id="r1", value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", return_definition="d", _frame=pd.DataFrame({"date": ["2016-01-04", "2016-01-04", "2016-01-05", "2016-01-05"], "code": ["A", "B", "A", "B"], "horizon": [1] * 4, "forward_return": [0.01, -0.02, 0.03, -0.01]}))
        a, r, g = align_price_volume_bundle(_bun(fid="a", fv=fv, fr=fr), horizon="1")
        assert any(w.code == "DAILY_CROSS_SECTION_CONSTANT" for w in g.warnings)


# ===================================================================
# Insufficient
# ===================================================================


class TestInsufficient:
    def test_insufficient_obs_blocked(self):
        t = GateThresholds(min_observations=100)
        a, r, g = align_price_volume_bundle(_bun(fr=_ret()), horizon="1", thresholds=t)
        assert g.overall_status == GateStatus.BLOCKED

    def test_insufficient_dates_warns(self):
        t = GateThresholds(min_dates=10)
        a, r, g = align_price_volume_bundle(_bun(fr=_ret()), horizon="1", thresholds=t)
        assert any(w.code == "INSUFFICIENT_DATES" for w in g.warnings)

    def test_low_cross_section_warns(self):
        t = GateThresholds(min_cross_section_size=5)
        a, r, g = align_price_volume_bundle(_bun(fr=_ret()), horizon="1", thresholds=t)
        assert any(w.code == "LOW_CROSS_SECTION" for w in g.warnings)


# ===================================================================
# Missing
# ===================================================================


class TestMissing:
    def test_high_factor_missing_warns(self):
        fv = _pv(factor_value=[0.5, float("nan"), 0.3], date=["2016-01-04"] * 3, code=["A", "B", "C"])
        fr = ForwardReturnBatch(return_set_id="r1", value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", return_definition="d", _frame=pd.DataFrame({"date": ["2016-01-04"] * 3, "code": ["A", "B", "C"], "horizon": [1] * 3, "forward_return": [0.01, -0.02, 0.03]}))
        t = GateThresholds(max_factor_missing_ratio=0.1)
        a, r, g = align_price_volume_bundle(_bun(fv=fv, fr=fr), horizon="1", thresholds=t)
        assert any(w.code == "HIGH_FACTOR_MISSING" for w in g.warnings)


# ===================================================================
# Edge
# ===================================================================


class TestEdge:
    def test_original_frame_not_mutated(self):
        fv = _pv(fid="a")
        fr = _ret(fid="a")
        orig = fv.get_frame().copy()
        align_price_volume_bundle(_bun(fid="a", fv=fv, fr=fr), horizon="1")
        assert fv.get_frame().equals(orig)

    def test_stable_issue_codes(self):
        _, _, g = align_price_volume_bundle(_bun(fr=None), horizon="1")
        assert g.overall_status == GateStatus.NOT_RUN

    def test_priority_blocked_over_warning(self):
        t = GateThresholds(min_observations=100)
        fv = _pv(factor_value=[0.5], date=["2016-01-04"], code=["A"])
        fr = ForwardReturnBatch(return_set_id="r1", value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", return_definition="d", _frame=pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "horizon": [1], "forward_return": [0.01]}))
        a, r, g = align_price_volume_bundle(_bun(fv=fv, fr=fr), horizon="1", thresholds=t)
        assert g.overall_status == GateStatus.BLOCKED
