"""P0-2C: Manual CSV Provider 测试."""

import os
import tempfile

import pytest

from backend.amr.providers.manual_csv_provider import ManualCsvProvider, _file_sha256


@pytest.fixture
def valid_csv() -> str:
    rows = [
        "factor_family,factor_name,symbol,trade_date,truth_value,source_version",
        "alpha101,WorldQuant_alpha013,000026.XSHE,2016-01-04,-0.764659582841401,v1",
        "alpha101,WorldQuant_alpha013,000503.XSHE,2016-01-04,-0.280598189689099,v1",
        "alpha101,WorldQuant_alpha013,000026.XSHE,2016-01-05,-0.7524557956778,v1",
    ]
    content = "\n".join(rows) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as f:
        f.write(content)
        path = f.name
    yield path
    os.unlink(path)


@pytest.fixture
def real_sample_csv() -> str:
    path = os.environ.get("AMR_REFERENCE_SAMPLE_CSV")
    if not path:
        pytest.skip("Set AMR_REFERENCE_SAMPLE_CSV to run the reference-sample test")
    if not os.path.isfile(path):
        pytest.skip(f"Reference sample CSV not available: {path}")
    return path


class TestSchemaValidation:
    def test_rejects_missing_column(self, valid_csv):
        with open(valid_csv, "r") as f:
            lines = f.readlines()
        lines[0] = "factor_family,factor_name,symbol,trade_date,truth_value\n"
        with open(valid_csv, "w") as f:
            f.writelines(lines)
        p = ManualCsvProvider(valid_csv)
        r = p.load_data()
        assert not p.load_result.valid

    def test_extra_columns_warned(self, valid_csv):
        with open(valid_csv, "r") as f:
            lines = f.readlines()
        lines[0] = "factor_family,factor_name,symbol,trade_date,truth_value,source_version,extra\n"
        for i in range(1, len(lines)):
            lines[i] = lines[i].rstrip("\n") + ",x\n"
        with open(valid_csv, "w") as f:
            f.writelines(lines)
        p = ManualCsvProvider(valid_csv)
        r = p.load_data()
        assert p.load_result.valid
        assert any("Extra columns" in w for w in r["warnings"])


class TestNullDetection:
    def test_rejects_empty_value(self, valid_csv):
        content = "factor_family,factor_name,symbol,trade_date,truth_value,source_version\n"
        content += "alpha101,WorldQuant_alpha013,000026.XSHE,2016-01-04,,v1\n"
        with open(valid_csv, "w") as f:
            f.write(content)
        p = ManualCsvProvider(valid_csv)
        r = p.load_data()
        assert not p.load_result.valid
        assert "Null or empty" in str(r["errors"])


class TestDateValidation:
    def test_rejects_invalid_date(self, valid_csv):
        content = "factor_family,factor_name,symbol,trade_date,truth_value,source_version\n"
        content += "alpha101,WorldQuant_alpha013,000026.XSHE,not-a-date,-0.5,v1\n"
        with open(valid_csv, "w") as f:
            f.write(content)
        p = ManualCsvProvider(valid_csv)
        r = p.load_data()
        assert not p.load_result.valid


class TestNumericValidation:
    def test_rejects_non_numeric(self, valid_csv):
        content = "factor_family,factor_name,symbol,trade_date,truth_value,source_version\n"
        content += "alpha101,WorldQuant_alpha013,000026.XSHE,2016-01-04,abc,v1\n"
        with open(valid_csv, "w") as f:
            f.write(content)
        p = ManualCsvProvider(valid_csv)
        r = p.load_data()
        assert not p.load_result.valid


class TestDuplicateKeys:
    def test_rejects_duplicate_keys(self, valid_csv):
        content = "factor_family,factor_name,symbol,trade_date,truth_value,source_version\n"
        content += "alpha101,WorldQuant_alpha013,000026.XSHE,2016-01-04,-0.5,v1\n"
        content += "alpha101,WorldQuant_alpha013,000026.XSHE,2016-01-04,-0.5,v1\n"
        with open(valid_csv, "w") as f:
            f.write(content)
        p = ManualCsvProvider(valid_csv)
        r = p.load_data()
        assert not p.load_result.valid
        assert "Duplicate" in str(r["errors"])


class TestFieldMapping:
    def test_output_columns(self, valid_csv):
        p = ManualCsvProvider(valid_csv)
        p.load_data()
        assert list(p.loaded_frame().columns) == ["date", "code", "factor_value", "factor_family", "factor_name", "source_version"]

    def test_symbol_to_code(self, valid_csv):
        p = ManualCsvProvider(valid_csv)
        p.load_data()
        assert p.loaded_frame()["code"].iloc[0] == "000026.XSHE"

    def test_date_mapping(self, valid_csv):
        from datetime import date
        p = ManualCsvProvider(valid_csv)
        p.load_data()
        assert p.loaded_frame()["date"].iloc[0] == date(2016, 1, 4)

    def test_factor_value(self, valid_csv):
        p = ManualCsvProvider(valid_csv)
        p.load_data()
        assert abs(p.loaded_frame()["factor_value"].iloc[0] - (-0.764659582841401)) < 1e-12


class TestMetadata:
    def test_sha256(self, valid_csv):
        p = ManualCsvProvider(valid_csv)
        assert len(p.load_data()["sha256"]) == 64

    def test_row_and_symbol_count(self, valid_csv):
        p = ManualCsvProvider(valid_csv)
        r = p.load_data()
        assert r["row_count"] == 3
        assert r["symbol_count"] == 2

    def test_date_range(self, valid_csv):
        p = ManualCsvProvider(valid_csv)
        r = p.load_data()
        assert r["date_min"] == "2016-01-04"
        assert r["date_max"] == "2016-01-05"


class TestIdempotence:
    def test_twice_same(self, valid_csv):
        p = ManualCsvProvider(valid_csv)
        r1 = p.load_data()
        r2 = p.load_data()
        assert r1["sha256"] == r2["sha256"]

    def test_sha256_different(self, valid_csv):
        sha1 = _file_sha256(valid_csv)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("factor_family,factor_name,symbol,trade_date,truth_value,source_version\n")
            f.write("alpha101,WQ,000001.XSHE,2016-01-04,0.5,v1\n")
            p2 = f.name
        sha2 = _file_sha256(p2)
        os.unlink(p2)
        assert sha1 != sha2


class TestRealSample:
    def test_500_rows(self, real_sample_csv):
        p = ManualCsvProvider(real_sample_csv)
        assert p.load_data()["row_count"] == 500

    def test_46_symbols(self, real_sample_csv):
        p = ManualCsvProvider(real_sample_csv)
        assert p.load_data()["symbol_count"] == 46

    def test_date_range(self, real_sample_csv):
        p = ManualCsvProvider(real_sample_csv)
        r = p.load_data()
        assert r["date_min"] == "2016-01-04"
        assert r["date_max"] == "2016-01-19"

    def test_factor_meta(self, real_sample_csv):
        p = ManualCsvProvider(real_sample_csv)
        r = p.load_data()
        assert r["factor_family"] == "alpha101"
        assert r["factor_name"] == "WorldQuant_alpha013"
        assert r["source_version"] == "v1"


class TestCapabilities:
    def test_data_verified_false(self, valid_csv):
        assert ManualCsvProvider(valid_csv).data_verified is False

    def test_connection_verified_false(self, valid_csv):
        assert ManualCsvProvider(valid_csv).connection_verified is False

    def test_supports_load_after_valid(self, valid_csv):
        p = ManualCsvProvider(valid_csv)
        assert p.supports_load is False
        p.load_data()
        assert p.supports_load is True


class TestSafety:
    def test_no_eval_exec(self):
        import inspect
        src = inspect.getsource(ManualCsvProvider)
        assert "eval(" not in src
        assert "exec(" not in src

    def test_no_processing_ready(self):
        assert not hasattr(ManualCsvProvider("dummy.csv"), "processing_ready")
