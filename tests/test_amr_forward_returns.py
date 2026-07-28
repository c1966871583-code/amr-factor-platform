"""PV-GAP-2: Tests for forward return batch builder (final)."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.amr.forward_returns import build_security_forward_return_batch
from backend.amr.evaluation_input_contract import EvaluationInputContractError, ForwardReturnBatch


class TestHappyPath:
    def test_single_horizon_1(self):
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-05", "2016-01-06"], "code": ["A", "A", "A"], "close": [10.0, 11.0, 12.0]})
        b = build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        df = b.get_frame()
        assert df["forward_return"].iloc[0] == pytest.approx(0.1)
        assert df["forward_return"].iloc[1] == pytest.approx(12 / 11 - 1)
        assert np.isnan(df["forward_return"].iloc[2])

    def test_horizon_5(self):
        panel = pd.DataFrame({"date": [f"2016-01-{d+4:02d}" for d in range(10)], "code": ["A"] * 10, "close": list(range(10, 20))})
        b = build_security_forward_return_batch(panel, horizons=[5], return_set_id="r1", version="v1", source="t")
        df = b.get_frame()
        assert df["forward_return"].iloc[0] == pytest.approx(15 / 10 - 1)
        assert df["forward_return"].iloc[4] == pytest.approx(19 / 14 - 1)
        assert np.isnan(df["forward_return"].iloc[5])

    def test_multi_horizon(self):
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-05", "2016-01-06"], "code": ["A", "A", "A"], "close": [10.0, 11.0, 12.0]})
        b = build_security_forward_return_batch(panel, horizons=[1, 2], return_set_id="r1", version="v1", source="t")
        assert len(b.get_frame()) == 6

    def test_multi_code_isolation(self):
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-04", "2016-01-05", "2016-01-05"], "code": ["A", "B", "A", "B"], "close": [10, 100, 11, 200]})
        b = build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        df = b.get_frame()
        df_a = df[df["code"] == "A"]; df_b = df[df["code"] == "B"]
        assert df_a["forward_return"].iloc[0] == pytest.approx(0.1)
        assert df_b["forward_return"].iloc[0] == pytest.approx(1.0)

    def test_shuffled_input(self):
        panel = pd.DataFrame({"date": ["2016-01-05", "2016-01-04", "2016-01-06"], "code": ["A", "A", "A"], "close": [11, 10, 12]})
        b = build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        assert b.get_frame()["forward_return"].iloc[0] == pytest.approx(0.1)

    def test_tail_nan(self):
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-05", "2016-01-06"], "code": ["A", "A", "A"], "close": [10.0, 11.0, 12.0]})
        b = build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        assert np.isnan(b.get_frame()[b.get_frame()["date"] == "2016-01-06"]["forward_return"].iloc[0])

    def test_missing_price_propagates(self):
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-05", "2016-01-06"], "code": ["A", "A", "A"], "close": [10.0, np.nan, 12.0]})
        b = build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        assert np.isnan(b.get_frame()["forward_return"].iloc[0])

    def test_intermediate_price_irrelevant(self):
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-05", "2016-01-06"], "code": ["A", "A", "A"], "close": [10.0, 999.0, 12.0]})
        b = build_security_forward_return_batch(panel, horizons=[2], return_set_id="r1", version="v1", source="t")
        assert b.get_frame()["forward_return"].iloc[0] == pytest.approx(0.2)

    def test_output_columns_and_sort(self):
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-05", "2016-01-06"], "code": ["A", "A", "A"], "close": [10.0, 11.0, 12.0]})
        b = build_security_forward_return_batch(panel, horizons=[1, 2], return_set_id="r1", version="v1", source="t")
        df = b.get_frame()
        assert list(df.columns) == ["date", "code", "horizon", "forward_return"]
        # strict sort: date asc, code asc, horizon asc
        expected = [
            ("2016-01-04", "A", 1), ("2016-01-04", "A", 2),
            ("2016-01-05", "A", 1), ("2016-01-05", "A", 2),
            ("2016-01-06", "A", 1), ("2016-01-06", "A", 2),
        ]
        actual = list(zip(df["date"], df["code"], df["horizon"]))
        assert actual == expected

    def test_input_not_mutated(self):
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-05", "2016-01-06"], "code": ["A", "A", "A"], "close": [10.0, 11.0, 12.0]})
        orig = panel.copy()
        build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        assert panel.equals(orig)

    def test_metadata_and_provenance(self):
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-05", "2016-01-06"], "code": ["A", "A", "A"], "close": [10.0, 11.0, 12.0]})
        b = build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        assert isinstance(b, ForwardReturnBatch)
        assert b.return_definition == "close_to_close_observation_horizon"
        p = b.provenance
        assert p["method_version"] == "1.0"
        assert p["price_col"] == "close"
        assert p["horizons"] == [1]
        assert "close[t+h]/close[t]" in p["horizon_semantics"]
        assert p["input_row_count"] == 3
        assert p["output_row_count"] == 3

    def test_alignment_integration(self):
        from backend.amr.evaluation_alignment import align_price_volume_bundle
        from backend.amr.evaluation_input_contract import FactorRecord, FactorType, ValueScope, PriceVolumeBatch, EvaluationInputBundle
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-05"] * 2, "code": ["A", "A", "B", "B"], "close": [10, 11, 100, 200]})
        b = build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        rec = FactorRecord(factor_id="test", factor_name="x", factor_type=FactorType.PRICE_VOLUME, value_scope=ValueScope.SECURITY_LEVEL, frequency="day", version="v1", source="t")
        fv = PriceVolumeBatch(factor_id="test", factor_type=FactorType.PRICE_VOLUME, value_scope=ValueScope.SECURITY_LEVEL, version="v1", source="t", _frame=pd.DataFrame({"date": ["2016-01-04", "2016-01-04"], "code": ["A", "B"], "factor_value": [0.5, -0.3], "horizon": "1"}))
        bundle = EvaluationInputBundle(factor_record=rec, factor_values=fv, forward_returns=b)
        aligned, _, gate = align_price_volume_bundle(bundle, horizon="1")
        assert gate.overall_status.value != "blocked"

    def test_empty_panel(self):
        panel = pd.DataFrame(columns=["date", "code", "close"])
        b = build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        df = b.get_frame()
        assert len(df) == 0
        assert list(df.columns) == ["date", "code", "horizon", "forward_return"]

    def test_mixed_date_formats_dedup(self):
        panel = pd.DataFrame({"date": ["2016-01-04", pd.Timestamp("2016-01-04")], "code": ["A", "A"], "close": [10.0, 11.0]})
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "DUPLICATE_KEY"

    def test_future_price_isolation(self):
        # 4 dates, horizon=1: modifying t+2 price must not affect t's horizon-1 return
        panel = pd.DataFrame({"date": ["2016-01-04", "2016-01-05", "2016-01-06", "2016-01-07"], "code": ["A", "A", "A", "A"], "close": [10.0, 11.0, 12.0, 13.0]})
        b = build_security_forward_return_batch(panel, horizons=[1], return_set_id="r1", version="v1", source="t")
        df = b.get_frame()
        orig_0 = df["forward_return"].iloc[0]  # 11/10-1
        orig_2 = df["forward_return"].iloc[2]  # 13/12-1
        # Now modify t+2 price in a copy — not the original
        panel2 = panel.copy()
        panel2.loc[panel2["date"] == "2016-01-06", "close"] = 999.0
        b2 = build_security_forward_return_batch(panel2, horizons=[1], return_set_id="r2", version="v1", source="t")
        df2 = b2.get_frame()
        assert df2["forward_return"].iloc[0] == pytest.approx(orig_0)  # t=0 still uses t+1 which is unchanged
        assert df2["forward_return"].iloc[2] != pytest.approx(orig_2)  # t=2 now uses modified t+3

    def test_no_network_no_supabase_no_statsmodels(self):
        source_path = Path(__file__).resolve().parents[1] / "backend" / "amr" / "forward_returns.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        imported_roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_roots.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".", 1)[0])

        forbidden = {"requests", "httpx", "urllib", "socket", "supabase", "statsmodels"}
        assert imported_roots.isdisjoint(forbidden), (
            f"forbidden imports: {sorted(imported_roots & forbidden)}"
        )


class TestErrors:
    def test_missing_date(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"code": ["A"], "close": [10]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "MISSING_REQUIRED_COLUMN"

    def test_missing_code(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["x"], "close": [10]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "MISSING_REQUIRED_COLUMN"

    def test_missing_price_col(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["x"], "code": ["A"]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "MISSING_REQUIRED_COLUMN"

    def test_invalid_date(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["bad"], "code": ["A"], "close": [10.0]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "INVALID_DATE"

    def test_null_date(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": [None], "code": ["A"], "close": [10.0]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert "NULL" in e.value.code

    def test_null_code(self):
        with pytest.raises(EvaluationInputContractError):
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": [None], "close": [10.0]}), horizons=[1], return_set_id="r1", version="v1", source="t")

    def test_empty_code(self):
        with pytest.raises(EvaluationInputContractError):
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": [""], "close": [10.0]}), horizons=[1], return_set_id="r1", version="v1", source="t")

    def test_non_string_code(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": [123], "close": [10.0]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "INVALID_FIELD_TYPE"

    def test_duplicate_key(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04", "2016-01-04"], "code": ["A", "A"], "close": [10.0, 11.0]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "DUPLICATE_KEY"

    def test_non_numeric_price(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": ["abc"]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "NON_NUMERIC_VALUE"

    def test_infinite_price(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": [float("inf")]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "INFINITE_VALUE"

    def test_neg_infinite_price(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": [float("-inf")]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "INFINITE_VALUE"

    def test_zero_price(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": [0.0]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "INVALID_PRICE"

    def test_negative_price(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": [-1.0]}), horizons=[1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "INVALID_PRICE"

    def test_empty_horizons(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": [10.0]}), horizons=[], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "EMPTY_HORIZONS"

    def test_horizon_zero(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": [10.0]}), horizons=[0], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "INVALID_HORIZON"

    def test_horizon_negative(self):
        with pytest.raises(EvaluationInputContractError):
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": [10.0]}), horizons=[-1], return_set_id="r1", version="v1", source="t")

    def test_horizon_bool(self):
        with pytest.raises(EvaluationInputContractError):
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": [10.0]}), horizons=[True], return_set_id="r1", version="v1", source="t")

    def test_horizon_float(self):
        with pytest.raises(EvaluationInputContractError):
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": [10.0]}), horizons=[1.5], return_set_id="r1", version="v1", source="t")

    def test_horizon_string(self):
        with pytest.raises(EvaluationInputContractError):
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04"], "code": ["A"], "close": [10.0]}), horizons=["1"], return_set_id="r1", version="v1", source="t")

    def test_duplicate_horizon(self):
        with pytest.raises(EvaluationInputContractError) as e:
            build_security_forward_return_batch(pd.DataFrame({"date": ["2016-01-04", "2016-01-05"], "code": ["A", "A"], "close": [10.0, 11.0]}), horizons=[1, 1], return_set_id="r1", version="v1", source="t")
        assert e.value.code == "DUPLICATE_HORIZON"
