"""P0-4B-STEP4: Core IC evaluation test suite — 43 tests."""

import numpy as np
import pandas as pd
import pytest

from backend.amr.evaluation_alignment import (
    AlignedEvaluationData, AlignmentReport, GateResult, GateStatus,
)
from backend.amr.evaluation_core import (
    EvaluationStatus, evaluate_price_volume_security_level,
)
from backend.amr.evaluation_statistics import hac_t_stat

FID = "WQ101:alpha13"


def _rpt(fid=FID):
    return AlignmentReport(factor_id=fid, factor_type="price_volume",
                           value_scope="security_level", return_set_id="r1", horizon="1")


def _gt(fid=FID, st=GateStatus.READY):
    return GateResult(factor_id=fid, overall_status=st)


def _al(fid, df):
    return AlignedEvaluationData(factor_id=fid, return_set_id="r1", horizon="1",
                                 _valid_frame=df, _all_matched_frame=df.copy())


# ---- Happy (8) ----
class TestHappy:
    def test_perfect_positive_rank_ic(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.rank_ic_mean == pytest.approx(1.0)

    def test_perfect_negative_rank_ic(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(9, -1, -1)), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.rank_ic_mean == pytest.approx(-1.0)

    def test_pearson_positive(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": [v * 2.0 for v in range(10)], "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.pearson_ic_mean == pytest.approx(1.0)

    def test_pearson_negative(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": [v * -2.0 for v in range(10)], "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.pearson_ic_mean == pytest.approx(-1.0)

    def test_multi_date(self):
        rng = np.random.default_rng(42)
        rows = []
        for d in range(3):
            for c in range(10):
                f = rng.normal()
                rows.append({"date": f"2016-01-{d+4:02d}", "code": f"{c:06d}",
                             "factor_value": f, "forward_return": f * 0.5 + rng.normal(), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        assert r.total_dates == 3
        assert r.evaluated_dates == 3
        rank_ics = [daily.rank_ic for daily in r.daily_results]
        pearson_ics = [daily.pearson_ic for daily in r.daily_results]
        assert r.rank_ic_t_stat == pytest.approx(hac_t_stat(rank_ics))
        assert r.pearson_ic_t_stat == pytest.approx(hac_t_stat(pearson_ics))

    def test_ddof1_std_single_date(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.rank_ic_mean == pytest.approx(1.0)
        assert r.rank_ic_std is None

    def test_icir_multi_date(self):
        rng = np.random.default_rng(42)
        rows = []
        for d in range(3):
            for c in range(10):
                f = rng.normal()
                rows.append({"date": f"2016-01-{d+4:02d}", "code": f"{c:06d}",
                             "factor_value": f, "forward_return": f * 0.5 + rng.normal(), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        assert r.rank_ic_mean is not None
        assert r.rank_ic_ir is not None

    def test_positive_ratio(self):
        rng = np.random.default_rng(99)
        rows = []
        for d in range(5):
            for c in range(10):
                f = rng.normal()
                rows.append({"date": f"2016-01-{d+4:02d}", "code": f"{c:06d}",
                             "factor_value": f, "forward_return": f * 0.5 + rng.normal(), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        assert 0.0 <= r.rank_ic_positive_ratio <= 1.0


# ---- SingleDate (2) ----
class TestSingleDate:
    def test_single_date_completed(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.overall_status == EvaluationStatus.COMPLETED
        assert "INSUFFICIENT_DATES_FOR_DISPERSION" in r.issue_codes

    def test_single_date_no_ir(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.rank_ic_ir is None
        assert r.pearson_ic_ir is None
        assert r.rank_ic_t_stat is None
        assert r.pearson_ic_t_stat is None


# ---- StatusPrecedence (2) ----
class TestStatusPrecedence:
    def test_one_good_one_bad_is_partial(self):
        rows = [{"date": "2016-01-04", "code": f"{c:06d}", "factor_value": float(c),
                 "forward_return": float(c), "horizon": "1"} for c in range(10)]
        rows += [{"date": "2016-01-05", "code": ["A", "B"][c], "factor_value": [0.5, 0.3][c],
                  "forward_return": [0.01, -0.01][c], "horizon": "1"} for c in range(2)]
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt(),
                                                 min_cross_section_size=5)
        assert r.overall_status == EvaluationStatus.PARTIAL

    def test_one_good_two_bad_is_partial(self):
        rows = [{"date": "2016-01-04", "code": f"{c:06d}", "factor_value": float(c),
                 "forward_return": float(c), "horizon": "1"} for c in range(10)]
        for dt in ["2016-01-05", "2016-01-06"]:
            rows += [{"date": dt, "code": ["A", "B"][c], "factor_value": [0.5, 0.3][c],
                      "forward_return": [0.01, -0.01][c], "horizon": "1"} for c in range(2)]
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt(),
                                                 min_cross_section_size=5)
        assert r.overall_status == EvaluationStatus.PARTIAL


# ---- ZeroVariance (2) ----
class TestZeroVariance:
    def test_zero_rank_ic_variance(self):
        rows = []
        for d, dt in enumerate(["2016-01-04", "2016-01-05"]):
            for c in range(5):
                rows.append({"date": dt, "code": f"{c:06d}", "factor_value": float(c),
                             "forward_return": float(c), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        assert "ZERO_RANK_IC_VARIANCE" in r.issue_codes
        assert r.rank_ic_ir is None

    def test_zero_variance_still_completed(self):
        rows = []
        for d, dt in enumerate(["2016-01-04", "2016-01-05"]):
            for c in range(5):
                rows.append({"date": dt, "code": f"{c:06d}", "factor_value": float(c),
                             "forward_return": float(c), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        assert r.overall_status == EvaluationStatus.COMPLETED

    def test_constant_ic_series_has_no_t_stat(self):
        rows = []
        for dt in ["2016-01-04", "2016-01-05", "2016-01-06"]:
            for c in range(5):
                rows.append({"date": dt, "code": f"{c:06d}", "factor_value": float(c),
                             "forward_return": float(c), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        assert r.rank_ic_t_stat is None
        assert r.pearson_ic_t_stat is None
        assert r.overall_status == EvaluationStatus.COMPLETED


# ---- ICFailure monkeypatch (4) ----
class FakeStat:
    def __init__(self, correlation):
        self._c = correlation

    @property
    def correlation(self):
        return self._c

    @property
    def statistic(self):
        return self._c


class TestICFailure:
    def test_rank_good_pearson_nan(self, monkeypatch):
        monkeypatch.setattr("backend.amr.evaluation_core.spearmanr", lambda a, b: FakeStat(0.5))
        monkeypatch.setattr("backend.amr.evaluation_core.pearsonr", lambda a, b: FakeStat(float("nan")))
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.rank_ic_mean is not None
        assert r.pearson_ic_mean is None
        assert r.evaluated_dates == 1
        daily = r.daily_results[0]
        assert daily.rank_ic is not None
        assert daily.pearson_ic is None
        assert "NONFINITE_PEARSON_IC" in daily.issue_codes

    def test_pearson_good_rank_nan(self, monkeypatch):
        monkeypatch.setattr("backend.amr.evaluation_core.spearmanr", lambda a, b: FakeStat(float("nan")))
        monkeypatch.setattr("backend.amr.evaluation_core.pearsonr", lambda a, b: FakeStat(0.5))
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.rank_ic_mean is None
        assert r.pearson_ic_mean is not None
        assert r.evaluated_dates == 1
        daily = r.daily_results[0]
        assert daily.rank_ic is None
        assert "NONFINITE_RANK_IC" in daily.issue_codes

    def test_both_nan_excluded(self, monkeypatch):
        monkeypatch.setattr("backend.amr.evaluation_core.spearmanr", lambda a, b: FakeStat(float("nan")))
        monkeypatch.setattr("backend.amr.evaluation_core.pearsonr", lambda a, b: FakeStat(float("nan")))
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.evaluated_dates == 0
        assert r.excluded_dates == 1
        daily = r.daily_results[0]
        assert "NONFINITE_RANK_IC" in daily.issue_codes
        assert "NONFINITE_PEARSON_IC" in daily.issue_codes
        assert "NO_VALID_IC_FOR_DATE" in daily.issue_codes

    def test_both_exception(self, monkeypatch):
        def fail(a, b):
            raise RuntimeError("fail")
        monkeypatch.setattr("backend.amr.evaluation_core.spearmanr", fail)
        monkeypatch.setattr("backend.amr.evaluation_core.pearsonr", fail)
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.excluded_dates == 1
        daily = r.daily_results[0]
        assert "SPEARMAN_ERROR" in daily.issue_codes
        assert "PEARSON_ERROR" in daily.issue_codes
        assert "NO_VALID_IC_FOR_DATE" in daily.issue_codes

    def test_t_stats_use_independent_valid_ic_series(self, monkeypatch):
        rank_values = iter([0.1, 0.2, 0.4])
        pearson_values = iter([0.3, float("nan"), 0.7])
        monkeypatch.setattr(
            "backend.amr.evaluation_core.spearmanr",
            lambda a, b: FakeStat(next(rank_values)),
        )
        monkeypatch.setattr(
            "backend.amr.evaluation_core.pearsonr",
            lambda a, b: FakeStat(next(pearson_values)),
        )
        captured = []

        def capture_hac(values):
            captured.append(list(values))
            return hac_t_stat(values)

        monkeypatch.setattr("backend.amr.evaluation_core.hac_t_stat", capture_hac)
        rows = []
        for dt in ["2016-01-04", "2016-01-05", "2016-01-06"]:
            for c in range(5):
                rows.append({"date": dt, "code": f"{c:06d}", "factor_value": float(c),
                             "forward_return": float(c), "horizon": "1"})
        rows += [
            {"date": "2016-01-07", "code": f"small-{c}", "factor_value": float(c),
             "forward_return": float(c), "horizon": "1"}
            for c in range(2)
        ]

        r = evaluate_price_volume_security_level(
            _al(FID, pd.DataFrame(rows)), _rpt(), _gt(), min_cross_section_size=5,
        )

        assert captured == [[0.1, 0.2, 0.4], [0.3, 0.7]]
        assert r.rank_ic_t_stat == pytest.approx(hac_t_stat([0.1, 0.2, 0.4]))
        assert r.pearson_ic_t_stat is None
        assert r.overall_status == EvaluationStatus.PARTIAL


# ---- ZeroVariancePerType (2) ----
class TestZeroVariancePerType:
    def test_only_rank_zero_no_pearson_issue(self, monkeypatch):
        monkeypatch.setattr("backend.amr.evaluation_core.spearmanr", lambda a, b: FakeStat(0.3))
        rng = np.random.default_rng(1)
        rows = []
        for d in range(3):
            for c in range(5):
                f = rng.normal()
                rows.append({"date": f"2016-01-{d+4:02d}", "code": f"{c:06d}",
                             "factor_value": f, "forward_return": f * 0.5 + rng.normal(), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        assert r.rank_ic_ir is None
        assert "ZERO_RANK_IC_VARIANCE" in r.issue_codes
        assert "ZERO_PEARSON_IC_VARIANCE" not in r.issue_codes
        assert r.overall_status == EvaluationStatus.COMPLETED

    def test_only_pearson_zero_no_rank_issue(self, monkeypatch):
        monkeypatch.setattr("backend.amr.evaluation_core.pearsonr", lambda a, b: FakeStat(0.2))
        rng = np.random.default_rng(2)
        rows = []
        for d in range(3):
            for c in range(5):
                f = rng.normal()
                rows.append({"date": f"2016-01-{d+4:02d}", "code": f"{c:06d}",
                             "factor_value": f, "forward_return": f * 0.5 + rng.normal(), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        assert r.pearson_ic_ir is None
        assert "ZERO_PEARSON_IC_VARIANCE" in r.issue_codes
        assert "ZERO_RANK_IC_VARIANCE" not in r.issue_codes
        assert r.overall_status == EvaluationStatus.COMPLETED
        assert r.evaluated_dates == 3
        assert r.excluded_dates == 0

    def test_small_nonzero_variance_still_computes(self, monkeypatch):
        monkeypatch.setattr("backend.amr.evaluation_core.pearsonr", lambda a, b: FakeStat(0.2))
        monkeypatch.setattr("backend.amr.evaluation_core.spearmanr", lambda a, b: FakeStat(0.3))
        rng = np.random.default_rng(3)
        rows = []
        for d in range(3):
            for c in range(5):
                f = rng.normal()
                rows.append({"date": f"2016-01-{d+4:02d}", "code": f"{c:06d}",
                             "factor_value": f, "forward_return": f * 0.5 + rng.normal(), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        assert "ZERO_RANK_IC_VARIANCE" in r.issue_codes
        assert "ZERO_PEARSON_IC_VARIANCE" in r.issue_codes
        assert r.overall_status == EvaluationStatus.COMPLETED
# ---- Boundary (4) ----
class TestBoundary:
    def test_constant_factor(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": [0.5] * 10, "forward_return": list(range(10)), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.excluded_dates == 1

    def test_constant_return(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": [0.0] * 10, "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert r.excluded_dates == 1

    def test_insufficient_cross_section(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 2, "code": ["A", "A"],
                           "factor_value": [0.5, 0.3], "forward_return": [0.01, -0.01], "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt(), min_cross_section_size=5)
        assert r.excluded_dates == 1

    def test_all_excluded(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 2, "code": ["A", "A"],
                           "factor_value": [0.5, 0.3], "forward_return": [0.01, -0.01], "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt(), min_cross_section_size=5)
        assert r.overall_status == EvaluationStatus.NOT_RUN


# ---- Gate (3) ----
class TestGate:
    def test_blocked(self):
        g = _gt(st=GateStatus.BLOCKED)
        r = evaluate_price_volume_security_level(None, _rpt(), g)
        assert r.overall_status == EvaluationStatus.NOT_RUN

    def test_not_run(self):
        g = _gt(st=GateStatus.NOT_RUN)
        r = evaluate_price_volume_security_level(None, _rpt(), g)
        assert r.overall_status == EvaluationStatus.NOT_RUN

    def test_warning_still_computes(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        g = _gt(st=GateStatus.WARNING)
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), g)
        assert r.rank_ic_mean is not None


# ---- NotApplicable (2) ----
class TestNotApplicable:
    def test_unsupported_factor_type(self):
        rep = AlignmentReport(factor_id=FID, factor_type="financial", value_scope="security_level",
                              return_set_id="r1", horizon="1")
        r = evaluate_price_volume_security_level(None, rep, _gt())
        assert r.overall_status == EvaluationStatus.NOT_APPLICABLE

    def test_unsupported_value_scope(self):
        rep = AlignmentReport(factor_id=FID, factor_type="price_volume", value_scope="market_level",
                              return_set_id="r1", horizon="1")
        r = evaluate_price_volume_security_level(None, rep, _gt())
        assert r.overall_status == EvaluationStatus.NOT_APPLICABLE


# ---- Consistency (3) ----
class TestConsistency:
    def test_factor_id_mismatch_gate(self):
        g = _gt(fid="OTHER")
        df = pd.DataFrame({"date": ["x"], "code": ["A"], "factor_value": [0.5],
                           "forward_return": [0.01], "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), g)
        assert r.overall_status == EvaluationStatus.NOT_RUN

    def test_return_set_id_mismatch(self):
        df = pd.DataFrame({"date": ["x"], "code": ["A"], "factor_value": [0.5],
                           "forward_return": [0.01], "horizon": "1"})
        a = AlignedEvaluationData(factor_id=FID, return_set_id="r2", horizon="1",
                                  _valid_frame=df, _all_matched_frame=df.copy())
        r = evaluate_price_volume_security_level(a, _rpt(), _gt())
        assert r.overall_status == EvaluationStatus.NOT_RUN

    def test_horizon_mismatch(self):
        df = pd.DataFrame({"date": ["x"], "code": ["A"], "factor_value": [0.5],
                           "forward_return": [0.01], "horizon": "1"})
        a = AlignedEvaluationData(factor_id=FID, return_set_id="r1", horizon="1",
                                  _valid_frame=df, _all_matched_frame=df.copy())
        rep = AlignmentReport(factor_id=FID, factor_type="price_volume", value_scope="security_level",
                              return_set_id="r1", horizon="5")
        r = evaluate_price_volume_security_level(a, rep, _gt())
        assert r.overall_status == EvaluationStatus.NOT_RUN


# ---- Defensive (4) ----
class TestDefensive:
    def test_input_df_not_mutated(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)],
                           "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        orig = df.copy()
        evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())
        assert df.equals(orig)

    def test_to_dict_serializable(self):
        rng = np.random.default_rng(1)
        rows = []
        for d in range(2):
            for c in range(10):
                f = rng.normal()
                rows.append({"date": f"2016-01-{d+4:02d}", "code": f"{c:06d}",
                             "factor_value": f, "forward_return": f * 0.5 + rng.normal(), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        d = r.to_dict()
        assert d["factor_id"] == FID
        assert isinstance(d["daily_results"], list)
        assert "rank_ic_t_stat" in d
        assert "pearson_ic_t_stat" in d
        assert "rank_ic_hac_t_stat" not in d
        assert "pearson_ic_hac_t_stat" not in d

    def test_date_order_stable(self):
        rng = np.random.default_rng(42)
        rows = []
        for d in range(5):
            for c in range(5):
                f = rng.normal()
                rows.append({"date": f"2016-01-{d+4:02d}", "code": f"{c:06d}",
                             "factor_value": f, "forward_return": f * 0.5 + rng.normal(), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt())
        dates = [d.date for d in r.daily_results]
        assert dates == sorted(dates)

    def test_no_hardcoded_threshold(self):
        rng = np.random.default_rng(1)
        rows = []
        for d in range(2):
            for c in range(10):
                f = rng.normal()
                rows.append({"date": f"2016-01-{d+4:02d}", "code": f"{c:06d}",
                             "factor_value": f, "forward_return": f * 0.5 + rng.normal(), "horizon": "1"})
        r = evaluate_price_volume_security_level(_al(FID, pd.DataFrame(rows)), _rpt(), _gt(),
                                                 min_cross_section_size=3)
        assert r.overall_status != EvaluationStatus.NOT_RUN


class TestGroupReturnIntegration:
    def test_group_returns_are_integrated(self):
        df = pd.DataFrame({
            "date": ["2016-01-04"] * 10,
            "code": [f"{i:06d}" for i in range(10)],
            "factor_value": list(range(10)),
            "forward_return": list(range(10)),
            "horizon": "1",
        })

        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())

        assert r.quantiles == 5
        assert r.quantile_returns == pytest.approx(
            {"1": 0.5, "2": 2.5, "3": 4.5, "4": 6.5, "5": 8.5}
        )
        assert r.long_short_mean == pytest.approx(8.0)
        assert r.monotonicity_spearman == pytest.approx(1.0)

    def test_group_fields_are_serialized_with_compatible_names(self):
        df = pd.DataFrame({
            "date": ["2016-01-04"] * 10,
            "code": [f"{i:06d}" for i in range(10)],
            "factor_value": list(range(10)),
            "forward_return": list(range(10)),
            "horizon": "1",
        })

        payload = evaluate_price_volume_security_level(
            _al(FID, df), _rpt(), _gt()
        ).to_dict()

        for field_name in (
            "quantiles",
            "quantile_returns",
            "long_short_mean",
            "monotonicity_spearman",
            "daily_group_returns",
            "group_return_issue_codes",
        ):
            assert field_name in payload
        for forbidden_name in (
            "group_spread_mean",
            "top_bottom_return",
            "high_low_mean",
        ):
            assert forbidden_name not in payload

    def test_group_failure_does_not_change_evaluation_status(self):
        df = pd.DataFrame({
            "date": ["2016-01-04"] * 10,
            "code": [f"{i:06d}" for i in range(10)],
            "factor_value": [0.0] * 5 + [1.0] * 5,
            "forward_return": list(range(10)),
            "horizon": "1",
        })

        r = evaluate_price_volume_security_level(_al(FID, df), _rpt(), _gt())

        assert r.overall_status == EvaluationStatus.COMPLETED
        assert r.quantile_returns == {}
        assert r.long_short_mean is None
        assert r.group_return_issue_codes == ["NO_VALID_GROUP_RETURN_DATES"]

    def test_custom_quantiles_reach_core_result(self):
        df = pd.DataFrame({
            "date": ["2016-01-04"] * 10,
            "code": [f"{i:06d}" for i in range(10)],
            "factor_value": list(range(10)),
            "forward_return": list(range(10)),
            "horizon": "1",
        })

        r = evaluate_price_volume_security_level(
            _al(FID, df), _rpt(), _gt(), quantiles=2,
        )

        assert r.quantiles == 2
        assert r.quantile_returns == pytest.approx({"1": 2.0, "2": 7.0})
        assert r.daily_group_returns[0].long_short_return == pytest.approx(5.0)


class TestStabilityIntegration:
    @staticmethod
    def _multi_date_frame(date_count=4):
        rows = []
        for day in range(date_count):
            for code in range(10):
                rows.append({
                    "date": f"2016-01-{day + 4:02d}",
                    "code": f"{code:06d}",
                    "factor_value": float(code),
                    "forward_return": float(code),
                    "horizon": "1",
                })
        return pd.DataFrame(rows)

    def test_stability_is_integrated_for_each_ic_type(self):
        result = evaluate_price_volume_security_level(
            _al(FID, self._multi_date_frame()),
            _rpt(),
            _gt(),
            stability_window=2,
            stability_step=2,
        )

        assert result.rank_ic_stability is not None
        assert result.pearson_ic_stability is not None
        assert result.rank_ic_stability.n_total == 4
        assert len(result.rank_ic_stability.rolling_means) == 2
        assert result.rank_ic_stability.rolling_means[0].mean_ic == pytest.approx(1.0)
        assert result.rank_ic_stability.trend_pvalue is None

    def test_rank_and_pearson_filter_invalid_dates_independently(self, monkeypatch):
        rank_values = iter([0.1, float("nan"), 0.3])
        pearson_values = iter([0.2, 0.4, float("nan")])
        monkeypatch.setattr(
            "backend.amr.evaluation_core.spearmanr",
            lambda a, b: FakeStat(next(rank_values)),
        )
        monkeypatch.setattr(
            "backend.amr.evaluation_core.pearsonr",
            lambda a, b: FakeStat(next(pearson_values)),
        )

        result = evaluate_price_volume_security_level(
            _al(FID, self._multi_date_frame(date_count=3)),
            _rpt(),
            _gt(),
            stability_window=2,
            stability_step=1,
        )

        assert result.rank_ic_stability.n_total == 2
        assert result.pearson_ic_stability.n_total == 2
        assert result.rank_ic_stability.rolling_means[0].start_date == "2016-01-04"
        assert result.rank_ic_stability.rolling_means[0].end_date == "2016-01-06"
        assert result.pearson_ic_stability.rolling_means[0].start_date == "2016-01-04"
        assert result.pearson_ic_stability.rolling_means[0].end_date == "2016-01-05"

    def test_stability_fields_are_serialized(self):
        payload = evaluate_price_volume_security_level(
            _al(FID, self._multi_date_frame(date_count=2)),
            _rpt(),
            _gt(),
            stability_window=2,
            stability_step=1,
        ).to_dict()

        assert payload["rank_ic_stability"]["window"] == 2
        assert payload["pearson_ic_stability"]["step"] == 1
        assert "rolling_means" in payload["rank_ic_stability"]
        assert "decay_warning" not in payload["rank_ic_stability"]
        assert "half_life_days" not in payload["rank_ic_stability"]

    def test_insufficient_stability_does_not_change_existing_status(self):
        result = evaluate_price_volume_security_level(
            _al(FID, self._multi_date_frame(date_count=1)),
            _rpt(),
            _gt(),
        )

        assert result.overall_status == EvaluationStatus.COMPLETED
        assert "INSUFFICIENT_DATES_FOR_DISPERSION" in result.issue_codes
        assert result.rank_ic_stability.rolling_means == []
        assert result.rank_ic_stability.issue_codes == [
            "INSUFFICIENT_IC_OBSERVATIONS"
        ]
        assert result.rank_ic_t_stat is None
