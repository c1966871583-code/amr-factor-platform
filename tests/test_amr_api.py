"""
Tests for AMR Factor Reception API (DAY2-2).

Covers all required happy-path and error-path scenarios.
Tests use the Flask test client and isolated in-memory storage.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

# ── Test store location ────────────────────────────────────────
TEST_STORE_DIR = Path(__file__).resolve().parent / "_test_amr_store"


@pytest.fixture(autouse=True)
def isolated_store():
    """Ensure each test runs with a clean, isolated store."""
    from backend.amr.store import set_store_dir

    # Clean up test dir
    if TEST_STORE_DIR.exists():
        shutil.rmtree(TEST_STORE_DIR, ignore_errors=True)
    TEST_STORE_DIR.mkdir(parents=True, exist_ok=True)

    # Override store base directory
    set_store_dir(TEST_STORE_DIR)

    yield

    # Clean up
    set_store_dir(None)  # type: ignore[arg-type]
    shutil.rmtree(TEST_STORE_DIR, ignore_errors=True)


@pytest.fixture
def client(isolated_store):
    """Flask test client."""
    from backend.factor_lab_api import app
    app.config["TESTING"] = True
    return app.test_client()


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

PRICE_VOLUME_PAYLOAD = {
    "name": "20日价格动量因子",
    "category": "price_volume",
    "formula": "close / delay(close, 20) - 1",
    "description": "20日价格动量示例",
    "data_fields": ["close"],
    "source_reference": "test-price-volume",
}

FINANCIAL_PAYLOAD = {
    "name": "盈利质量因子",
    "category": "financial",
    "formula": "operating_cash_flow / net_profit",
    "description": "经营现金流与净利润比值",
    "data_fields": ["operating_cash_flow", "net_profit"],
    "source_reference": "test-financial",
    "parameters": {"reporting_period": "quarterly"},
}

MACRO_PAYLOAD = {
    "name": "宏观经济景气因子",
    "category": "macro",
    "formula": "zscore(pmi) + zscore(gdp_growth) - zscore(cpi_yoy)",
    "description": "综合反映经济景气、增长与通胀变化的宏观测试因子",
    "data_fields": ["pmi", "gdp_growth", "cpi_yoy"],
    "source_reference": "test-macro",
    "frequency": "monthly",
}


def submit(client, payload):
    return client.post(
        "/api/factors",
        data=json.dumps(payload),
        content_type="application/json",
    )


# ═══════════════════════════════════════════════════════════════════
# Health check
# ═══════════════════════════════════════════════════════════════════

class TestHealth:
    def test_health_ok(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "ok"
        assert data["service"] == "amr-factor-platform"


# ═══════════════════════════════════════════════════════════════════
# Successful submissions
# ═══════════════════════════════════════════════════════════════════

class TestSubmitSuccess:
    def test_submit_price_volume(self, client):
        resp = submit(client, PRICE_VOLUME_PAYLOAD)
        assert resp.status_code == 201
        data = resp.get_json()
        assert "factor_id" in data
        assert data["category"] == "price_volume"
        assert data["status"] == "classified"
        assert data["version"] == 1

    def test_submit_financial(self, client):
        resp = submit(client, FINANCIAL_PAYLOAD)
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["category"] == "financial"
        assert data["status"] == "classified"

    def test_submit_macro(self, client):
        resp = submit(client, MACRO_PAYLOAD)
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["category"] == "macro"
        assert data["status"] == "classified"

    def test_macro_uses_non_interest_fields(self, client):
        """Macro factor must accept non-interest-rate data_fields."""
        resp = submit(client, MACRO_PAYLOAD)
        assert resp.status_code == 201
        data = resp.get_json()
        assert "pmi" in data["data_fields"]
        assert "gdp_growth" in data["data_fields"]
        assert "cpi_yoy" in data["data_fields"]

    def test_all_three_categories_return_correct_category(self, client):
        for payload, expected_cat in [
            (PRICE_VOLUME_PAYLOAD, "price_volume"),
            (FINANCIAL_PAYLOAD, "financial"),
            (MACRO_PAYLOAD, "macro"),
        ]:
            resp = submit(client, payload)
            assert resp.status_code == 201
            assert resp.get_json()["category"] == expected_cat

    def test_system_fields_present(self, client):
        resp = submit(client, PRICE_VOLUME_PAYLOAD)
        data = resp.get_json()
        # System fields
        assert "factor_id" in data
        assert "status" in data
        assert "version" in data
        assert data["version"] == 1
        assert "created_at" in data
        assert "updated_at" in data
        assert "submitted_at" in data
        # Must be ISO 8601 with Z
        for key in ("created_at", "updated_at", "submitted_at"):
            assert data[key].endswith("Z") or "+00:00" in data[key]

        # Pre-allocated fields
        assert data.get("failed_stage") is None
        assert data.get("deduplication_phase") is None
        assert data.get("rejection_reason") is None
        assert data.get("error") is None
        assert data.get("precheck_result") is None
        assert data.get("value_check_result") is None
        assert data.get("validation_result") is None
        assert data.get("registration_result") is None
        assert data["review_result"] is not None
        assert data["review_result"]["outcome"] == "pending"


# ═══════════════════════════════════════════════════════════════════
# List / detail / dashboard
# ═══════════════════════════════════════════════════════════════════

class TestListAndDetail:
    def test_list_empty(self, client):
        resp = client.get("/api/factors")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["items"] == []
        assert data["pagination"]["total"] == 0

    def test_list_with_factors(self, client):
        submit(client, PRICE_VOLUME_PAYLOAD)
        submit(client, FINANCIAL_PAYLOAD)
        submit(client, MACRO_PAYLOAD)

        resp = client.get("/api/factors")
        assert resp.status_code == 200
        data = resp.get_json()
        assert len(data["items"]) == 3
        assert data["pagination"]["total"] == 3

    def test_get_detail(self, client):
        resp = submit(client, PRICE_VOLUME_PAYLOAD)
        fid = resp.get_json()["factor_id"]

        resp2 = client.get(f"/api/factors/{fid}")
        assert resp2.status_code == 200
        assert resp2.get_json()["factor_id"] == fid
        assert resp2.get_json()["name"] == PRICE_VOLUME_PAYLOAD["name"]

    def test_filter_by_category(self, client):
        submit(client, PRICE_VOLUME_PAYLOAD)
        submit(client, FINANCIAL_PAYLOAD)
        submit(client, MACRO_PAYLOAD)

        resp = client.get("/api/factors?category=macro")
        data = resp.get_json()
        assert len(data["items"]) == 1
        assert data["items"][0]["category"] == "macro"
        assert data["pagination"]["total"] == 1

    def test_filter_by_status(self, client):
        submit(client, PRICE_VOLUME_PAYLOAD)
        submit(client, MACRO_PAYLOAD)

        resp = client.get("/api/factors?status=classified")
        data = resp.get_json()
        assert len(data["items"]) == 2
        assert all(f["status"] == "classified" for f in data["items"])

    def test_pagination(self, client):
        for i in range(5):
            p = dict(PRICE_VOLUME_PAYLOAD)
            p["name"] = f"因子_{i}"
            submit(client, p)

        resp = client.get("/api/factors?page=1&page_size=2")
        data = resp.get_json()
        assert len(data["items"]) == 2
        assert data["pagination"]["page"] == 1
        assert data["pagination"]["total"] == 5
        assert data["pagination"]["total_pages"] == 3

        resp2 = client.get("/api/factors?page=3&page_size=2")
        data2 = resp2.get_json()
        assert len(data2["items"]) == 1

    def test_dashboard_summary(self, client):
        submit(client, PRICE_VOLUME_PAYLOAD)
        submit(client, FINANCIAL_PAYLOAD)
        submit(client, MACRO_PAYLOAD)

        resp = client.get("/api/dashboard/summary")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["total_factors"] == 3
        assert data["by_category"]["price_volume"] == 1
        assert data["by_category"]["financial"] == 1
        assert data["by_category"]["macro"] == 1
        assert data["registered_count"] >= 0
        assert data["rejected_count"] >= 0
        assert data["duplicate_count"] >= 0
        assert data["validation_failed_count"] >= 0
        assert "generated_at" in data


# ═══════════════════════════════════════════════════════════════════
# Error cases — submission
# ═══════════════════════════════════════════════════════════════════

class TestSubmitErrors:
    def test_not_json(self, client):
        resp = client.post("/api/factors", data="not json", content_type="text/plain")
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "INVALID_JSON"

    def test_missing_name(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        del p["name"]
        resp = submit(client, p)
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "MISSING_FIELD"

    def test_missing_category(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        del p["category"]
        resp = submit(client, p)
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "MISSING_FIELD"

    def test_missing_formula(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        del p["formula"]
        resp = submit(client, p)
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "MISSING_FIELD"

    def test_missing_data_fields(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        del p["data_fields"]
        resp = submit(client, p)
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "MISSING_FIELD"

    def test_name_empty(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        p["name"] = "   "
        resp = submit(client, p)
        assert resp.status_code == 400
        err = resp.get_json()["error"]
        assert err["code"] in ("MISSING_FIELD", "INVALID_FIELD_TYPE")

    def test_formula_empty(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        p["formula"] = ""
        resp = submit(client, p)
        assert resp.status_code == 400
        err = resp.get_json()["error"]
        assert err["code"] in ("MISSING_FIELD", "INVALID_FIELD_TYPE")

    def test_invalid_category(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        p["category"] = "sentiment"
        resp = submit(client, p)
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "INVALID_CATEGORY"

    def test_category_chinese(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        p["category"] = "量价因子"
        resp = submit(client, p)
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "INVALID_CATEGORY"

    def test_data_fields_not_array(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        p["data_fields"] = "close"
        resp = submit(client, p)
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "INVALID_FIELD_TYPE"

    def test_data_fields_empty_array(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        p["data_fields"] = []
        resp = submit(client, p)
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "INVALID_FIELD_TYPE"

    def test_data_fields_contains_non_string(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        p["data_fields"] = ["close", 123]
        resp = submit(client, p)
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "INVALID_FIELD_TYPE"

    def test_data_fields_contains_empty_string(self, client):
        p = dict(PRICE_VOLUME_PAYLOAD)
        p["data_fields"] = ["close", "   "]
        resp = submit(client, p)
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "INVALID_FIELD_TYPE"


# ═══════════════════════════════════════════════════════════════════
# Error cases — list / detail / pagination
# ═══════════════════════════════════════════════════════════════════

class TestListErrors:
    def test_invalid_status(self, client):
        resp = client.get("/api/factors?status=nonexistent")
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "INVALID_STATUS"

    def test_invalid_page(self, client):
        resp = client.get("/api/factors?page=0")
        assert resp.status_code == 400
        assert resp.get_json()["error"]["code"] == "INVALID_PAGINATION"

        resp2 = client.get("/api/factors?page=abc")
        assert resp2.status_code == 400
        assert resp2.get_json()["error"]["code"] == "INVALID_PAGINATION"

    def test_invalid_page_size(self, client):
        resp = client.get("/api/factors?page_size=0")
        assert resp.status_code == 400

        resp2 = client.get("/api/factors?page_size=1000")
        assert resp2.status_code == 400

    def test_factor_not_found(self, client):
        fake_id = str(uuid.uuid4())
        resp = client.get(f"/api/factors/{fake_id}")
        assert resp.status_code == 404
        assert resp.get_json()["error"]["code"] == "FACTOR_NOT_FOUND"

    def test_factor_id_invalid_format(self, client):
        resp = client.get("/api/factors/not-a-uuid")
        assert resp.status_code == 400
        err = resp.get_json()["error"]
        assert err["code"] == "INVALID_FIELD_TYPE"


# ═══════════════════════════════════════════════════════════════════
# Persistence — data survives reload
# ═══════════════════════════════════════════════════════════════════

class TestPersistence:
    def test_data_persists_across_reload(self, client):
        """Data must survive a store reload (simulating app restart)."""
        from backend.amr import store as store_module
        from backend.amr.store import set_store_dir
        import importlib

        # Submit
        resp = submit(client, PRICE_VOLUME_PAYLOAD)
        fid = resp.get_json()["factor_id"]

        # Reload store (simulate restart)
        importlib.reload(store_module)
        # Must re-apply store dir after reload
        set_store_dir(TEST_STORE_DIR)

        # Verify data still there
        resp2 = client.get(f"/api/factors/{fid}")
        assert resp2.status_code == 200
        assert resp2.get_json()["factor_id"] == fid
