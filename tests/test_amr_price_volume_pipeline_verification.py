"""PV-TEST-1: Verification — correct price series, forward returns, end-to-end pipeline."""

import json
import numpy as np
import pandas as pd
import pytest

SEED = 20260727


def _generate_continuous_prices(n_codes=300, n_days=750, seed=SEED):
    """Generate per-code continuous OHLCVA panel with realistic constraints."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-05", periods=n_days, freq="B")
    codes = [f"{i:06d}.XSHE" for i in range(n_codes)]

    # Per-code random parameters
    base_prices = rng.lognormal(mean=1.5, sigma=1.0, size=n_codes) + 1.0
    betas = rng.normal(loc=1.0, scale=0.3, size=n_codes)
    active_mask = rng.random(size=(n_days, n_codes)) > 0.02  # 2% random missing

    rows = []
    prices = {}  # code → last close
    for c_idx, code in enumerate(codes):
        prices[code] = base_prices[c_idx]

    for d_idx, date in enumerate(dates):
        market_ret = rng.normal(scale=0.012)
        for c_idx, code in enumerate(codes):
            if not active_mask[d_idx, c_idx]:
                continue
            # Continuous price with market + idiosyncratic
            idio_ret = rng.normal(scale=0.015)
            close = prices[code] * (1.0 + betas[c_idx] * market_ret + idio_ret)
            close = max(close, 0.01)
            open_p = close * (1.0 + rng.normal(scale=0.005))
            high = max(close, open_p) * (1.0 + abs(rng.normal(scale=0.003)))
            low = min(close, open_p) * (1.0 - abs(rng.normal(scale=0.003)))
            volume = max(0, rng.lognormal(mean=10, sigma=1.5))
            amount = volume * close
            if rng.random() < 0.005:  # suspension
                volume = 0.0; amount = 0.0
            prices[code] = close
            rows.append({"date": date.strftime("%Y-%m-%d"), "code": code,
                         "open": open_p, "high": high, "low": low, "close": close,
                         "volume": volume, "amount": amount})
    return pd.DataFrame(rows)


def _compute_forward_returns(df, horizon=5):
    """Compute forward_return from close: close(t+horizon)/close(t) - 1."""
    df = df.sort_values(["code", "date"]).copy()
    df["forward_return"] = df.groupby("code")["close"].transform(
        lambda s: s.shift(-horizon) / s.replace(0, np.nan) - 1.0
    )
    return df.dropna(subset=["forward_return"])


class TestIndependentCorrectness:
    @staticmethod
    def _aligned(fv, ret, n_codes=5):
        from backend.amr.evaluation_alignment import AlignedEvaluationData
        codes = [f"{i:06d}.XSHE" for i in range(n_codes)]
        rows = []
        for d_idx, (fvs, rvs) in enumerate(zip(fv, ret)):
            dt = f"2016-01-{d_idx+4:02d}"
            for c_idx in range(n_codes):
                rows.append({"date": dt, "code": codes[c_idx], "factor_value": fvs[c_idx], "forward_return": rvs[c_idx], "horizon": "1"})
        return AlignedEvaluationData(factor_id="test", return_set_id="r1", horizon="1", _valid_frame=pd.DataFrame(rows), _all_matched_frame=pd.DataFrame(rows))

    @staticmethod
    def _eval(aligned):
        from backend.amr.evaluation_alignment import AlignmentReport, GateResult, GateStatus
        from backend.amr.evaluation_core import evaluate_price_volume_security_level
        rep = AlignmentReport(factor_id="test", factor_type="price_volume", value_scope="security_level", return_set_id="r1", horizon="1")
        return evaluate_price_volume_security_level(aligned, rep, GateResult(factor_id="test", overall_status=GateStatus.READY), min_cross_section_size=3)

    def test_rank_ic_1(self): r = self._eval(self._aligned([[1,2,3,4,5]], [[1,2,3,4,5]])); assert r.rank_ic_mean == pytest.approx(1.0)
    def test_rank_ic_m1(self): r = self._eval(self._aligned([[1,2,3,4,5]], [[5,4,3,2,1]])); assert r.rank_ic_mean == pytest.approx(-1.0)
    def test_pearson_1(self): r = self._eval(self._aligned([[10,20,30,40,50]], [[20,40,60,80,100]])); assert r.pearson_ic_mean == pytest.approx(1.0)
    def test_pearson_m1(self): r = self._eval(self._aligned([[10,20,30,40,50]], [[100,80,60,40,20]])); assert r.pearson_ic_mean == pytest.approx(-1.0)

    def test_quantile_groups(self):
        df = pd.DataFrame({"date": ["2016-01-04"] * 10, "code": [f"{i:06d}" for i in range(10)], "factor_value": list(range(10)), "forward_return": list(range(10)), "horizon": "1"})
        from backend.amr.evaluation_group_returns import evaluate_group_returns
        r = evaluate_group_returns(df, quantiles=5)
        assert r.long_short_mean > 0
        assert len(r.quantile_returns) == 5

    def test_row_order_invariant(self):
        r1 = self._eval(self._aligned([[1,2,3,4,5]], [[1,2,3,4,5]])); r2 = self._eval(self._aligned([[5,2,1,4,3]], [[5,2,1,4,3]]))
        assert r1.rank_ic_mean == pytest.approx(r2.rank_ic_mean)
    def test_scale_invariant(self):
        r1 = self._eval(self._aligned([[1,2,3,4,5]], [[1,2,3,4,5]])); r2 = self._eval(self._aligned([[10,20,30,40,50]], [[1,2,3,4,5]]))
        assert r1.rank_ic_mean == pytest.approx(r2.rank_ic_mean)
    def test_json_serializable(self):
        r = self._eval(self._aligned([[1,2,3,4,5]], [[1,2,3,4,5]])); json.dumps(r.to_dict())
    def test_input_not_mutated(self):
        aligned = self._aligned([[1,2,3,4,5]], [[1,2,3,4,5]]); orig = aligned.get_valid_frame().copy(); self._eval(aligned); assert aligned.get_valid_frame().equals(orig)

    def test_negation_reverses_ic(self):
        fv = [[1,2,3,4,5,6,7,8,9,10]]; ret = [[2,4,6,8,10,12,14,16,18,20]]
        r1 = self._eval(self._aligned(fv, ret, n_codes=10)); r2 = self._eval(self._aligned([[-v for v in fv[0]]], ret, n_codes=10))
        assert r1.rank_ic_mean == pytest.approx(-r2.rank_ic_mean)


class TestRealisticPipeline:
    """Full pipeline: OHLCVA → Factor Lab → forward_return → AMR eval."""

    def test_continuous_prices_have_constraints(self):
        df = _generate_continuous_prices(n_codes=100, n_days=100)
        assert (df["high"] >= df[["open","close","low"]].max(axis=1)).all()
        assert (df["low"] <= df[["open","close","high"]].min(axis=1)).all()
        assert (df["volume"] >= 0).all()

    def test_forward_return_from_close(self):
        df = _generate_continuous_prices(n_codes=50, n_days=60)
        df_ret = _compute_forward_returns(df, horizon=5)
        assert "forward_return" in df_ret.columns
    def test_full_pipeline_ohlcva_to_amr(self):
        df = _generate_continuous_prices(n_codes=50, n_days=80)
        df = _compute_forward_returns(df, horizon=5)
        from research_core.factor_lab.libraries.alpha101.factors import compute_alpha101_factors
        result = compute_alpha101_factors(df, factor_names=["alpha13"])
        result["date"] = pd.to_datetime(result["date"]).dt.strftime("%Y-%m-%d")
        merged = df[["date","code"]].merge(result[["date","code","alpha13"]], on=["date","code"], how="inner")
        merged = merged.merge(df[["date","code","forward_return"]], on=["date","code"], how="inner")
        merged["horizon"] = "5"
        fac_rows = merged[["date","code","alpha13","horizon"]].rename(columns={"alpha13":"factor_value"})
        ret_rows = merged[["date","code","horizon","forward_return"]]
        from backend.amr.evaluation_alignment import align_price_volume_bundle
        from backend.amr.evaluation_input_contract import FactorRecord, FactorType, ValueScope, PriceVolumeBatch, ForwardReturnBatch, EvaluationInputBundle
        rec = FactorRecord(factor_id="WQ101:alpha13", factor_name="alpha13", factor_type=FactorType.PRICE_VOLUME, value_scope=ValueScope.SECURITY_LEVEL, frequency="day", version="v1", source="test")
        fv = PriceVolumeBatch(factor_id="WQ101:alpha13", factor_type=FactorType.PRICE_VOLUME, value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="test", _frame=fac_rows)
        fr = ForwardReturnBatch(return_set_id="r1", value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="test", return_definition="close_to_close_5d", _frame=ret_rows)
        bundle = EvaluationInputBundle(factor_record=rec, factor_values=fv, forward_returns=fr)
        aligned, align_rep, gate = align_price_volume_bundle(bundle, horizon="5")
        assert gate.overall_status.name != "BLOCKED"
        from backend.amr.evaluation_core import evaluate_price_volume_security_level
        r = evaluate_price_volume_security_level(aligned, align_rep, gate, min_cross_section_size=3)
        assert r.rank_ic_mean is not None
        json.dumps(r.to_dict())
    def test_reproducible_seed(self):
        df1 = _generate_continuous_prices(n_codes=30, n_days=30); df2 = _generate_continuous_prices(n_codes=30, n_days=30); assert df1.equals(df2)
