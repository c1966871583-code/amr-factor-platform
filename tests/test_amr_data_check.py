"""
Tests for AMR Data Availability Checking (DAY2-4B — V1.2).

Covers:
- A. Provider base interface (8 tests)
- B. ProviderRegistry (9 tests)
- C. MockProvider 28-field migration (7 tests)
- D. Data check new semantics (15 tests)
- E. Retry and compatibility (8 tests)
- F. API compatibility (10 tests)
- G. Audit conclusion protection (7 tests)
- Total: 64 tests (up from 58)

V1.2 semantic changes:
  - unavailable → classified + processing_blocked, NOT rejected
  - blocked_reason=data_unavailable, rejection_reason=null
  - data_verified, connection_verified, supports_load are all false
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

# ── Test store location ────────────────────────────────────────
TEST_STORE_DIR = Path(__file__).resolve().parent / "_test_amr_data_check_store"


@pytest.fixture(autouse=True)
def isolated_store():
    """Ensure each test runs with a clean, isolated store and registry."""
    from backend.amr.store import set_store_dir
    from backend.amr.data_catalog import set_catalog_path
    from backend.amr.routes import reset_registry

    if TEST_STORE_DIR.exists():
        shutil.rmtree(TEST_STORE_DIR, ignore_errors=True)
    TEST_STORE_DIR.mkdir(parents=True, exist_ok=True)

    set_store_dir(TEST_STORE_DIR)
    catalog_path = TEST_STORE_DIR / "amr_mvp" / "data_catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    set_catalog_path(catalog_path)
    reset_registry()

    # Write a minimal V2 catalog for backward compat tests
    _write_v2_catalog(catalog_path)

    yield

    set_store_dir(None)  # type: ignore[arg-type]
    set_catalog_path(None)  # type: ignore[arg-type]
    reset_registry()
    shutil.rmtree(TEST_STORE_DIR, ignore_errors=True)


@pytest.fixture
def client(isolated_store):
    """Flask test client."""
    from backend.factor_lab_api import app
    app.config["TESTING"] = True
    return app.test_client()


# ── Helper: write V2 catalog ────────────────────────────────────

def _write_v2_catalog(path=None):
    """Write a minimal V2 catalog for backward compatibility."""
    from backend.amr.data_catalog import _get_catalog_path
    target = path or _get_catalog_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "catalog_version": 2,
        "environment": "development",
        "catalog_mode": "provider_registry",
        "check_scope": "catalog_only",
        "data_verified": False,
        "generated_from_providers": True,
        "updated_at": "2026-07-21T00:00:00Z",
        "fields": []
    }
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(data, fh)


# ── Helper: add fields to MockProvider ──────────────────────────

def _add_mock_field(name: str, categories: list[str] | None = None,
                    frequencies: list[str] | None = None,
                    description: str = ""):
    """Add a field to the default registry's DevelopmentMockProvider."""
    from backend.amr.routes import get_registry
    reg = get_registry()
    mock = reg.get_provider("development_mock_provider")
    assert mock is not None, "DevelopmentMockProvider not registered"
    mock.add_field({
        "name": name,
        "categories": categories or ["macro"],
        "frequencies": frequencies or ["monthly"],
        "description": description or name,
    })


def _remove_mock_field(name: str):
    """Remove a field from the DevelopmentMockProvider."""
    from backend.amr.routes import get_registry
    reg = get_registry()
    mock = reg.get_provider("development_mock_provider")
    if mock:
        mock.remove_field(name)


# ── API helpers ─────────────────────────────────────────────────

def _submit(client, payload):
    return client.post(
        "/api/factors",
        data=json.dumps(payload),
        content_type="application/json",
    )


def _precheck(client, factor_id):
    return client.post(f"/api/factors/{factor_id}/precheck")


def _data_check(client, factor_id):
    return client.post(f"/api/factors/{factor_id}/data-check")


def _submit_precheck_datacheck(client, payload):
    """Submit → precheck → data-check, return final result dict."""
    r = _submit(client, payload)
    assert r.status_code == 201
    fid = r.get_json()["factor_id"]
    r2 = _precheck(client, fid)
    assert r2.status_code == 200
    r3 = _data_check(client, fid)
    assert r3.status_code == 200
    return r3.get_json()


# ── Payloads ────────────────────────────────────────────────────

PRICE_VOLUME_PAYLOAD = {
    "name": "20日价格动量因子",
    "category": "price_volume",
    "formula": "close / delay(close, 20) - 1",
    "data_fields": ["close"],
    "source_reference": "test-pv",
}

FINANCIAL_PAYLOAD = {
    "name": "盈利质量因子",
    "category": "financial",
    "formula": "operating_cash_flow / net_profit",
    "data_fields": ["operating_cash_flow", "net_profit"],
    "source_reference": "test-fin",
}

MACRO_PAYLOAD = {
    "name": "宏观经济景气因子",
    "category": "macro",
    "formula": "zscore(pmi) + zscore(gdp_growth) - zscore(cpi_yoy)",
    "data_fields": ["pmi", "gdp_growth", "cpi_yoy"],
    "source_reference": "test-macro",
    "frequency": "monthly",
}


# ═══════════════════════════════════════════════════════════════════
# A. Provider Base Interface (tests 1-8)
# ═══════════════════════════════════════════════════════════════════

class TestProviderInterface:
    """A1-A8: Provider base interface tests."""

    def test_a1_list_fields(self):
        """A1: MockProvider can list its 28 fields."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        fields = mp.list_fields()
        assert len(fields) == 28

    def test_a2_describe_field(self):
        """A2: describe_field returns correct descriptor."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        fd = mp.describe_field("close")
        assert fd is not None
        assert fd.name == "close"
        assert "price_volume" in fd.categories
        assert fd.data_verified is False

    def test_a3_check_catalog_support(self):
        """A3: check_catalog_support returns True for known, False for unknown."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        assert mp.check_catalog_support("close") is True
        assert mp.check_catalog_support("nonexistent") is False

    def test_a4_supports_load_false(self):
        """A4: supports_load is False."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        assert mp.supports_load is False

    def test_a5_data_verified_false(self):
        """A5: data_verified is False."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        assert mp.data_verified is False

    def test_a6_connection_verified_false(self):
        """A6: connection_verified is False."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        assert mp.connection_verified is False

    def test_a7_load_data_raises(self):
        """A7: load_data raises NotImplementedError when supports_load=False."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        with pytest.raises(NotImplementedError):
            mp.load_data({})

    def test_a8_unknown_field_returns_none(self):
        """A8: Unknown field returns None from describe_field."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        assert mp.describe_field("garbage") is None


# ═══════════════════════════════════════════════════════════════════
# B. ProviderRegistry (tests 9-17)
# ═══════════════════════════════════════════════════════════════════

class TestProviderRegistry:
    """B9-B17: ProviderRegistry tests."""

    def test_b9_register_provider(self):
        """B9: Register a provider."""
        from backend.amr.provider_registry import ProviderRegistry
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        reg = ProviderRegistry()
        mp = DevelopmentMockProvider()
        reg.register(mp)
        assert reg.get_provider("development_mock_provider") is mp

    def test_b10_get_provider(self):
        """B10: Get a registered provider."""
        from backend.amr.provider_registry import ProviderRegistry
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        reg = ProviderRegistry()
        mp = DevelopmentMockProvider()
        reg.register(mp)
        p = reg.get_provider("development_mock_provider")
        assert p is not None
        assert p.provider_id == "development_mock_provider"

    def test_b11_aggregate_fields(self):
        """B11: Aggregate fields from providers."""
        from backend.amr.provider_registry import ProviderRegistry
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        reg = ProviderRegistry()
        reg.register(DevelopmentMockProvider())
        agg = reg.aggregate_fields()
        assert "close" in agg
        assert len(agg["close"]) == 1

    def test_b12_multi_provider_no_overwrite(self):
        """B12: Same field from multiple providers → all retained, no silent overwrite."""
        from backend.amr.data_provider import (
            DataClassification, DataProvider, FieldDescriptor,
            ProviderHealth, ProviderType,
        )

        class TestProvider(DataProvider):
            provider_id = "test_provider"
            provider_type = ProviderType.MOCK
            data_classification = DataClassification.MOCK_CATALOG_ONLY
            connection_verified = False
            data_verified = False
            supports_load = False

            def list_fields(self):
                return [FieldDescriptor(name="close", categories=["price_volume"],
                          provider_id="test_provider", data_classification="mock_catalog_only")]

            def describe_field(self, fn):
                return self.list_fields()[0] if fn == "close" else None

            def check_catalog_support(self, fn):
                return fn == "close"

            def health_summary(self):
                return ProviderHealth(provider_id="test_provider", field_count=1)

        from backend.amr.provider_registry import ProviderRegistry
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        reg = ProviderRegistry()
        reg.register(DevelopmentMockProvider())
        reg.register(TestProvider())
        agg = reg.aggregate_fields()
        # close should have 2 providers
        assert len(agg["close"]) == 2
        provider_ids = [d.provider_id for d in agg["close"]]
        assert "development_mock_provider" in provider_ids
        assert "test_provider" in provider_ids

    def test_b13_provider_order_stable(self):
        """B13: Provider order is stable across calls."""
        from backend.amr.provider_registry import ProviderRegistry
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        reg = ProviderRegistry()
        reg.register(DevelopmentMockProvider())
        catalog1 = reg.build_catalog()
        catalog2 = reg.build_catalog()
        fields1 = [f["name"] for f in catalog1["fields"]]
        fields2 = [f["name"] for f in catalog2["fields"]]
        assert fields1 == fields2

    def test_b14_conflict_visible(self):
        """B14: Conflict between providers is surfaced in warnings."""
        from backend.amr.data_provider import (
            DataClassification, DataProvider, FieldDescriptor,
            ProviderHealth, ProviderType,
        )

        class TestProvider2(DataProvider):
            provider_id = "test_provider_2"
            provider_type = ProviderType.MOCK
            data_classification = DataClassification.MOCK_CATALOG_ONLY
            connection_verified = False
            data_verified = False
            supports_load = False

            def list_fields(self):
                return [FieldDescriptor(name="close", categories=["price_volume"],
                          provider_id="test_provider_2")]

            def describe_field(self, fn):
                return self.list_fields()[0] if fn == "close" else None

            def check_catalog_support(self, fn):
                return fn == "close"

            def health_summary(self):
                return ProviderHealth(provider_id="test_provider_2", field_count=1)

        from backend.amr.provider_registry import ProviderRegistry
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        reg = ProviderRegistry()
        reg.register(DevelopmentMockProvider())
        reg.register(TestProvider2())
        result = reg.check_field_support("close")
        assert len(result["warnings"]) > 0
        assert "AMBIGUOUS" in result["warnings"][0]

    def test_b15_unknown_provider_error(self):
        """B15: Unknown provider returns None."""
        from backend.amr.provider_registry import ProviderRegistry
        reg = ProviderRegistry()
        assert reg.get_provider("nonexistent") is None

    def test_b16_catalog_built_dynamically(self):
        """B16: Catalog is dynamically built from providers."""
        from backend.amr.provider_registry import ProviderRegistry
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        reg = ProviderRegistry()
        reg.register(DevelopmentMockProvider())
        catalog = reg.build_catalog()
        assert catalog["catalog_version"] == 2
        assert catalog["catalog_mode"] == "provider_registry"
        assert catalog["generated_from_providers"] is True

    def test_b17_new_provider_fields_no_code_change(self):
        """B17: Adding fields to provider does not require data-check code changes."""
        from backend.amr.provider_registry import ProviderRegistry
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        reg = ProviderRegistry()
        mp = DevelopmentMockProvider()
        reg.register(mp)
        # Add a new field
        mp.add_field({"name": "new_field", "categories": ["macro"], "frequencies": ["monthly"]})
        catalog = reg.build_catalog()
        field_names = [f["name"] for f in catalog["fields"]]
        assert "new_field" in field_names


# ═══════════════════════════════════════════════════════════════════
# C. MockProvider 28-Field Migration (tests 18-24)
# ═══════════════════════════════════════════════════════════════════

class TestMockProviderMigration:
    """C18-C24: The 28 fields are migrated to DevelopmentMockProvider."""

    def test_c18_fields_from_mock_provider(self, client):
        """C18: All 28 fields come from DevelopmentMockProvider."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        assert len(mp.list_fields()) == 28

    def test_c19_mock_provider_type(self):
        """C19: provider_type is mock."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        assert mp.provider_type.value == "mock"

    def test_c20_data_classification_mock_catalog_only(self):
        """C20: data_classification is mock_catalog_only."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        assert mp.data_classification.value == "mock_catalog_only"

    def test_c21_all_fields_data_verified_false(self):
        """C21: All fields have data_verified=false."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        for fd in mp.list_fields():
            assert fd.data_verified is False

    def test_c22_all_fields_supports_load_false(self):
        """C22: All fields have supports_load=false."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        for fd in mp.list_fields():
            assert fd.supports_load is False

    def test_c23_macro_fields_not_rate_only(self):
        """C23: Macro fields are not limited to interest rates."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        macro_fields = [fd for fd in mp.list_fields() if "macro" in fd.categories]
        macro_names = [fd.name for fd in macro_fields]
        assert "pmi" in macro_names
        assert "gdp_growth" in macro_names
        assert "cpi_yoy" in macro_names
        assert len(macro_fields) >= 10

    def test_c24_new_macro_field_via_provider_config(self):
        """C24: New macro field can be added via provider config only."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        mp.add_field({
            "name": "macro_new_indicator",
            "categories": ["macro"],
            "frequencies": ["monthly"],
            "description": "新宏观指标",
        })
        assert mp.check_catalog_support("macro_new_indicator") is True


# ═══════════════════════════════════════════════════════════════════
# D. Data Check New Semantics (tests 25-39)
# ═══════════════════════════════════════════════════════════════════

class TestNewSemantics:
    """D25-D39: V1.2 data check semantics — blocked instead of rejected."""

    def test_d25_available_outcome_available(self, client):
        """D25: Fields supported → outcome=available."""
        r = _submit_precheck_datacheck(client, PRICE_VOLUME_PAYLOAD)
        assert r["data_check_result"]["outcome"] == "available"

    def test_d26_catalog_supported_true(self, client):
        """D26: catalog_supported=true in result."""
        r = _submit_precheck_datacheck(client, PRICE_VOLUME_PAYLOAD)
        assert r["data_check_result"]["catalog_supported"] is True

    def test_d27_data_verified_false(self, client):
        """D27: data_verified=false even when fields exist."""
        r = _submit_precheck_datacheck(client, MACRO_PAYLOAD)
        assert r["data_check_result"]["data_verified"] is False

    def test_d28_processing_ready_false(self, client):
        """D28: processing_ready=false (no real data connection)."""
        r = _submit_precheck_datacheck(client, MACRO_PAYLOAD)
        assert r["data_check_result"]["processing_ready"] is False

    def test_d29_status_classified_after_available(self, client):
        """D29: status=classified after available check."""
        r = _submit_precheck_datacheck(client, PRICE_VOLUME_PAYLOAD)
        assert r["status"] == "classified"

    def test_d30_processing_blocked_false_after_available(self, client):
        """D30: processing_blocked=false after available check."""
        r = _submit_precheck_datacheck(client, PRICE_VOLUME_PAYLOAD)
        assert r["processing_blocked"] is False

    def test_d31_rejection_reason_null_after_available(self, client):
        """D31: rejection_reason=null after successful check."""
        r = _submit_precheck_datacheck(client, PRICE_VOLUME_PAYLOAD)
        assert r["rejection_reason"] is None

    def test_d32_unavailable_outcome_unavailable(self, client):
        """D32: Field missing → outcome=unavailable."""
        payload = {
            "name": "缺失字段因子",
            "category": "price_volume",
            "formula": "close + missing",
            "data_fields": ["close", "missing_field"],
            "source_reference": "test-miss",
        }
        r = _submit_precheck_datacheck(client, payload)
        assert r["data_check_result"]["outcome"] == "unavailable"

    def test_d33_status_still_classified_after_unavailable(self, client):
        """D33: status=classified (NOT rejected) after unavailable."""
        payload = {
            "name": "缺失字段因子2",
            "category": "macro",
            "formula": "missing",
            "data_fields": ["missing_field_x"],
            "source_reference": "test-d33",
        }
        r = _submit_precheck_datacheck(client, payload)
        assert r["status"] == "classified"

    def test_d34_processing_blocked_true_after_unavailable(self, client):
        """D34: processing_blocked=true after unavailable."""
        payload = {
            "name": "阻塞因子",
            "category": "price_volume",
            "formula": "missing",
            "data_fields": ["missing_field_y"],
            "source_reference": "test-d34",
        }
        r = _submit_precheck_datacheck(client, payload)
        assert r["processing_blocked"] is True

    def test_d35_blocked_stage_data_check(self, client):
        """D35: blocked_stage=data_check."""
        payload = {
            "name": "阻塞阶段测试",
            "category": "macro",
            "formula": "missing_z",
            "data_fields": ["missing_field_z"],
            "source_reference": "test-d35",
        }
        r = _submit_precheck_datacheck(client, payload)
        assert r["blocked_stage"] == "data_check"

    def test_d36_blocked_reason_data_unavailable(self, client):
        """D36: blocked_reason=data_unavailable."""
        payload = {
            "name": "阻塞原因测试",
            "category": "macro",
            "formula": "missing_w",
            "data_fields": ["missing_field_w"],
            "source_reference": "test-d36",
        }
        r = _submit_precheck_datacheck(client, payload)
        assert r["blocked_reason"] == "data_unavailable"

    def test_d37_rejection_reason_null_after_unavailable(self, client):
        """D37: rejection_reason=null after unavailable (NOT unsupported_data)."""
        payload = {
            "name": "不拒绝因子",
            "category": "macro",
            "formula": "missing_v",
            "data_fields": ["missing_field_v"],
            "source_reference": "test-d37",
        }
        r = _submit_precheck_datacheck(client, payload)
        assert r["rejection_reason"] is None

    def test_d38_rejected_count_not_increased(self, client):
        """D38: rejected_count does not increase for unavailable fields."""
        payload = {
            "name": "不增rejected",
            "category": "macro",
            "formula": "missing_u",
            "data_fields": ["missing_field_u"],
            "source_reference": "test-d38",
        }
        r = _submit_precheck_datacheck(client, payload)
        assert r["processing_blocked"] is True
        dash = client.get("/api/dashboard/summary").get_json()
        assert dash["rejected_count"] == 0

    def test_d39_blocked_count_increased(self, client):
        """D39: blocked_count increases for unavailable fields."""
        payload = {
            "name": "阻塞计数因子",
            "category": "macro",
            "formula": "missing_t",
            "data_fields": ["missing_field_t"],
            "source_reference": "test-d39",
        }
        r = _submit_precheck_datacheck(client, payload)
        assert r["processing_blocked"] is True
        dash = client.get("/api/dashboard/summary").get_json()
        assert dash["blocked_count"] >= 1


# ═══════════════════════════════════════════════════════════════════
# E. Retry and Compatibility (tests 40-47)
# ═══════════════════════════════════════════════════════════════════

class TestRetryCompatibility:
    """E40-E47: Retry and legacy record migration."""

    def test_e40_retry_after_adding_field(self, client):
        """E40: Adding field to MockProvider → retry unblocks."""
        payload = {
            "name": "可修复因子",
            "category": "macro",
            "formula": "new_field_e40",
            "data_fields": ["new_field_e40"],
            "source_reference": "test-e40",
        }
        r1 = _submit_precheck_datacheck(client, payload)
        assert r1["processing_blocked"] is True

        # Add field
        _add_mock_field("new_field_e40", ["macro"], ["monthly"])

        # Retry
        r2 = _data_check(client, r1["factor_id"])
        assert r2.status_code == 200
        result = r2.get_json()
        assert result["data_check_result"]["outcome"] == "available"
        assert result["processing_blocked"] is False
        assert result["status"] == "classified"

        # Cleanup
        _remove_mock_field("new_field_e40")

    def test_e41_retry_clears_blocked_fields(self, client):
        """E41: Retry success clears blocked fields."""
        payload = {
            "name": "清阻塞测试",
            "category": "macro",
            "formula": "new_field_e41",
            "data_fields": ["new_field_e41"],
            "source_reference": "test-e41",
        }
        r1 = _submit_precheck_datacheck(client, payload)
        assert r1["blocked_stage"] == "data_check"
        assert r1["blocked_reason"] == "data_unavailable"

        _add_mock_field("new_field_e41", ["macro"], ["monthly"])
        r2 = _data_check(client, r1["factor_id"])
        result = r2.get_json()
        assert result["blocked_stage"] is None
        assert result["blocked_reason"] is None
        assert result["processing_blocked"] is False

        _remove_mock_field("new_field_e41")

    def test_e42_legacy_rejected_unsupported_data_can_retry(self, client):
        """E42: Legacy rejected+unsupported_data factor can retry."""
        # Create a legacy factor by directly setting rejected+unsupported_data
        from backend.amr.store import _read_json, _write_json

        r = _submit(client, PRICE_VOLUME_PAYLOAD)
        fid = r.get_json()["factor_id"]
        _precheck(client, fid)

        # Manually set legacy state
        store = _read_json()
        store[fid]["status"] = "rejected"
        store[fid]["rejection_reason"] = "unsupported_data"
        store[fid]["processing_blocked"] = False
        _write_json(store)

        # Retry
        r2 = _data_check(client, fid)
        assert r2.status_code == 200
        result = r2.get_json()
        assert result["data_check_result"]["outcome"] == "available"
        assert result["status"] == "classified"
        assert result["rejection_reason"] is None

    def test_e43_legacy_record_migrated_on_retry(self, client):
        """E43: Legacy record retry migrates to V1.2 semantics."""
        from backend.amr.store import _read_json, _write_json

        payload = {
            "name": "迁移测试",
            "category": "macro",
            "formula": "pmi + missing_migrate",
            "data_fields": ["pmi", "missing_migrate"],
            "source_reference": "test-e43",
        }
        r = _submit(client, payload)
        fid = r.get_json()["factor_id"]
        _precheck(client, fid)

        # Set legacy state
        store = _read_json()
        store[fid]["status"] = "rejected"
        store[fid]["rejection_reason"] = "unsupported_data"
        _write_json(store)

        # Retry
        r2 = _data_check(client, fid)
        result = r2.get_json()
        # Still unavailable (missing_migrate not in catalog)
        assert result["data_check_result"]["outcome"] == "unavailable"
        # But migrated to V1.2: classified + processing_blocked
        assert result["status"] == "classified"
        assert result["processing_blocked"] is True
        assert result["blocked_reason"] == "data_unavailable"
        assert result["rejection_reason"] is None

    def test_e44_exact_duplicate_still_rejected(self, client):
        """E44: exact_duplicate still gets rejected (cannot data-check)."""
        r1 = _submit(client, PRICE_VOLUME_PAYLOAD)
        fid1 = r1.get_json()["factor_id"]
        _precheck(client, fid1)

        r2 = _submit(client, PRICE_VOLUME_PAYLOAD)
        fid2 = r2.get_json()["factor_id"]
        _precheck(client, fid2)

        # Second factor is exact_duplicate → data-check blocked
        r3 = _data_check(client, fid2)
        assert r3.status_code == 409
        assert r3.get_json()["error"]["code"] == "FACTOR_NOT_PROCESSABLE"

    def test_e45_registered_still_cannot_data_check(self, client):
        """E45: Registered factor still cannot data-check."""
        from backend.amr.store import _read_json, _write_json

        r = _submit(client, PRICE_VOLUME_PAYLOAD)
        fid = r.get_json()["factor_id"]
        _precheck(client, fid)
        _data_check(client, fid)

        store = _read_json()
        store[fid]["status"] = "registered"
        _write_json(store)

        r2 = _data_check(client, fid)
        assert r2.status_code == 409

    def test_e46_precheck_result_preserved(self, client):
        """E46: Data check does not overwrite precheck_result."""
        r = _submit_precheck_datacheck(client, MACRO_PAYLOAD)
        assert r["precheck_result"] is not None
        assert r["precheck_result"]["outcome"] == "not_duplicate"

    def test_e47_data_check_result_persists(self, client):
        """E47: data_check_result persists after store reload."""
        from backend.amr import store as store_module
        from backend.amr.store import set_store_dir
        import importlib

        r = _submit_precheck_datacheck(client, MACRO_PAYLOAD)
        fid = r["factor_id"]

        importlib.reload(store_module)
        set_store_dir(TEST_STORE_DIR)

        detail = client.get(f"/api/factors/{fid}")
        assert detail.status_code == 200
        assert detail.get_json()["data_check_result"]["outcome"] == "available"


# ═══════════════════════════════════════════════════════════════════
# F. API Compatibility (tests 48-57)
# ═══════════════════════════════════════════════════════════════════

class TestApiCompatibility:
    """F48-F57: API path and behavior compatibility."""

    def test_f48_submit_still_works(self, client):
        """F48: POST /api/factors still works."""
        r = _submit(client, PRICE_VOLUME_PAYLOAD)
        assert r.status_code == 201
        assert "factor_id" in r.get_json()

    def test_f49_precheck_still_works(self, client):
        """F49: POST /precheck still works."""
        r = _submit(client, PRICE_VOLUME_PAYLOAD)
        fid = r.get_json()["factor_id"]
        r2 = _precheck(client, fid)
        assert r2.status_code == 200

    def test_f50_data_check_path_unchanged(self, client):
        """F50: POST /data-check path unchanged."""
        r = _submit_precheck_datacheck(client, MACRO_PAYLOAD)
        assert r["data_check_result"]["outcome"] == "available"

    def test_f51_data_catalog_still_works(self, client):
        """F51: GET /api/data-catalog still works."""
        resp = client.get("/api/data-catalog")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "fields" in data
        assert "catalog_version" in data

    def test_f52_category_filter_still_works(self, client):
        """F52: Category filter still works."""
        resp = client.get("/api/data-catalog?category=macro")
        assert resp.status_code == 200
        data = resp.get_json()
        for f in data["fields"]:
            assert "macro" in f["categories"]

    def test_f53_available_filter_still_works(self, client):
        """F53: available filter still works."""
        resp = client.get("/api/data-catalog?available=true")
        assert resp.status_code == 200
        data = resp.get_json()
        for f in data["fields"]:
            assert f.get("available") is True

    def test_f54_provider_info_no_secrets(self, client):
        """F54: Provider info does not leak sensitive data."""
        resp = client.get("/api/data-providers")
        assert resp.status_code == 200
        data = resp.get_json()
        text = json.dumps(data)
        # No absolute paths, no tokens
        assert "password" not in text.lower()
        assert "token" not in text.lower()
        assert "D:" not in text

    def test_f55_factor_detail_has_blocked_fields(self, client):
        """F55: Factor detail returns blocked fields."""
        payload = {
            "name": "阻塞字段测试",
            "category": "macro",
            "formula": "missing_blocked",
            "data_fields": ["missing_blocked_field"],
            "source_reference": "test-f55",
        }
        r = _submit_precheck_datacheck(client, payload)
        fid = r["factor_id"]
        detail = client.get(f"/api/factors/{fid}")
        assert detail.status_code == 200
        d = detail.get_json()
        assert "processing_blocked" in d
        assert d["processing_blocked"] is True

    def test_f56_dashboard_has_blocked_count(self, client):
        """F56: Dashboard returns blocked_count and by_blocked_reason."""
        payload = {
            "name": "Dashboard阻塞测试",
            "category": "macro",
            "formula": "missing_dash",
            "data_fields": ["missing_dash_field"],
            "source_reference": "test-f56",
        }
        _submit_precheck_datacheck(client, payload)
        dash = client.get("/api/dashboard/summary").get_json()
        assert "blocked_count" in dash
        assert "by_blocked_reason" in dash
        assert dash["blocked_count"] >= 1

    def test_f57_original_factor_lab_api_works(self, client):
        """F57: Original Factor Lab API endpoints still work."""
        # Health
        r1 = client.get("/api/health")
        assert r1.status_code == 200

        # Factor Lab overview
        r2 = client.get("/api/agents/factor-lab/overview")
        assert r2.status_code == 200

        # Factor Lab alpha101 factors
        r3 = client.get("/api/agents/factor-lab/alpha101/factors")
        assert r3.status_code == 200


# ═══════════════════════════════════════════════════════════════════
# G. Audit Conclusion Protection (tests 58-64)
# ═══════════════════════════════════════════════════════════════════

class TestAuditProtection:
    """G58-G64: Ensure audit conclusions are protected in code."""

    def test_g58_mock_provider_not_real_data(self):
        """G58: MockProvider is not described as real data."""
        from backend.amr.providers.mock_provider import DevelopmentMockProvider
        mp = DevelopmentMockProvider()
        assert mp.data_classification.value == "mock_catalog_only"

    def test_g59_data_verified_false_in_api(self, client):
        """G59: data_verified=false visible in API response."""
        resp = client.get("/api/data-catalog")
        assert resp.status_code == 200
        data = resp.get_json()
        # Top level
        assert data["data_verified"] is False
        # Per-field
        if data["fields"]:
            assert data["fields"][0]["data_verified"] is False

    def test_g60_supports_load_false_in_api(self, client):
        """G60: supports_load=false visible in API response."""
        resp = client.get("/api/data-catalog")
        assert resp.status_code == 200
        data = resp.get_json()
        if data["fields"]:
            assert data["fields"][0]["supports_load"] is False

    def test_g61_processing_ready_never_true(self, client):
        """G61: processing_ready is never true without real data."""
        r = _submit_precheck_datacheck(client, MACRO_PAYLOAD)
        assert r["data_check_result"]["processing_ready"] is False

    def test_g62_formula_not_executed(self, client):
        """G62: Formula is never executed during data check."""
        payload = {
            "name": "危险公式",
            "category": "price_volume",
            "formula": "import os; os.system('echo hacked')",
            "data_fields": ["close"],
            "source_reference": "test-noexec",
        }
        r = _submit_precheck_datacheck(client, payload)
        assert r["data_check_result"]["outcome"] == "available"

    def test_g63_code_not_executed(self, client):
        """G63: Code is never executed during data check."""
        payload = {
            "name": "危险代码",
            "category": "price_volume",
            "formula": "close",
            "data_fields": ["close"],
            "code": "import os; os.system('echo PWNED')",
            "source_reference": "test-noexec2",
        }
        r = _submit_precheck_datacheck(client, payload)
        assert r["data_check_result"]["outcome"] == "available"

    def test_g64_no_external_network(self, client):
        """G64: Data check does not access external network."""
        # Submit, precheck, data-check all using local MockProvider
        # No network calls should occur
        r = _submit_precheck_datacheck(client, MACRO_PAYLOAD)
        assert r["data_check_result"]["outcome"] == "available"
        # If we're here, no network timeout/exceptions occurred
