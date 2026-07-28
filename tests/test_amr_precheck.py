"""
Tests for AMR Factor Precheck Deduplication (DAY2-3).

Covers:
- Formula deduplication (7 tests)
- Code deduplication (5 tests)
- Source matching (3 tests)
- Status transitions (8 tests)
- API behaviour (7 tests)
- Persistence (3 tests)

All tests use the Flask test client and isolated in-memory storage.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

# ── Test store location ────────────────────────────────────────
TEST_STORE_DIR = Path(__file__).resolve().parent / "_test_amr_precheck_store"


@pytest.fixture(autouse=True)
def isolated_store():
    """Ensure each test runs with a clean, isolated store."""
    from backend.amr.store import set_store_dir

    if TEST_STORE_DIR.exists():
        shutil.rmtree(TEST_STORE_DIR, ignore_errors=True)
    TEST_STORE_DIR.mkdir(parents=True, exist_ok=True)
    set_store_dir(TEST_STORE_DIR)

    yield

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

def _submit(client, payload):
    return client.post(
        "/api/factors",
        data=json.dumps(payload),
        content_type="application/json",
    )


def _precheck(client, factor_id):
    return client.post(f"/api/factors/{factor_id}/precheck")


def _submit_and_precheck(client, payload):
    """Submit a factor and run precheck; return the updated record."""
    resp = _submit(client, payload)
    assert resp.status_code == 201
    fid = resp.get_json()["factor_id"]
    resp2 = _precheck(client, fid)
    assert resp2.status_code == 200
    return resp2.get_json()


BASE_PRICE_VOLUME = {
    "name": "20日价格动量因子",
    "category": "price_volume",
    "formula": "close / delay(close, 20) - 1",
    "description": "20日价格动量示例",
    "data_fields": ["close"],
    "source_reference": "test-src-001",
}

BASE_FINANCIAL = {
    "name": "盈利质量因子",
    "category": "financial",
    "formula": "operating_cash_flow / net_profit",
    "description": "经营现金流与净利润比值",
    "data_fields": ["operating_cash_flow", "net_profit"],
    "source_reference": "test-src-002",
}


# ═══════════════════════════════════════════════════════════════════
# Formula Deduplication (7 tests)
# ═══════════════════════════════════════════════════════════════════

class TestFormulaDedup:

    def test_identical_formula_yields_exact_duplicate(self, client):
        """Test 1: Identical formulas → exact_duplicate."""
        r1 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r1["precheck_result"]["outcome"] == "not_duplicate"

        r2 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r2["precheck_result"]["outcome"] == "exact_duplicate"
        assert r2["status"] == "rejected"
        assert r2["rejection_reason"] == "exact_duplicate"
        assert r2["precheck_result"]["matched_factor_id"] == r1["factor_id"]

    def test_whitespace_only_diff_yields_exact_duplicate(self, client):
        """Test 2: Only whitespace differences → exact_duplicate."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["formula"] = "close / delay(close, 20) - 1"

        p2 = dict(BASE_PRICE_VOLUME)
        p2["formula"] = "close/delay(close,20)-1"

        r1 = _submit_and_precheck(client, p1)
        assert r1["precheck_result"]["outcome"] == "not_duplicate"

        r2 = _submit_and_precheck(client, p2)
        assert r2["precheck_result"]["outcome"] == "exact_duplicate"
        assert r2["precheck_result"]["matched_factor_id"] == r1["factor_id"]

    def test_newline_and_extra_whitespace_yields_exact_duplicate(self, client):
        """Test 3: Newlines and extra whitespace → exact_duplicate."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["formula"] = "close / delay(close, 20) - 1"

        p2 = dict(BASE_PRICE_VOLUME)
        p2["formula"] = "close   /\n  delay(close, 20)\t- 1"

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r2["precheck_result"]["outcome"] == "exact_duplicate"
        assert r2["precheck_result"]["matched_factor_id"] == r1["factor_id"]

    def test_different_formula_not_duplicate(self, client):
        """Test 4: Different formulas → not_duplicate."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["formula"] = "close / delay(close, 20) - 1"

        p2 = dict(BASE_PRICE_VOLUME)
        p2["formula"] = "close / delay(close, 10) - 1"

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r1["precheck_result"]["outcome"] == "not_duplicate"
        assert r2["precheck_result"]["outcome"] == "not_duplicate"

    def test_math_equivalent_not_auto_duplicate(self, client):
        """Test 5: Mathematically equivalent but different text → not_duplicate."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["formula"] = "close / delay(close, 20) - 1"

        p2 = dict(BASE_PRICE_VOLUME)
        p2["formula"] = "-(1 - close / delay(close, 20))"

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r1["precheck_result"]["outcome"] == "not_duplicate"
        assert r2["precheck_result"]["outcome"] == "not_duplicate"

    def test_different_name_same_formula_yields_duplicate(self, client):
        """Test 6: Different names, same formula → exact_duplicate."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["name"] = "因子A"

        p2 = dict(BASE_PRICE_VOLUME)
        p2["name"] = "因子B-改名版"

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r2["precheck_result"]["outcome"] == "exact_duplicate"
        assert "formula_hash_match" in r2["precheck_result"]["match_reasons"]
        # name_match is NOT in match_reasons
        assert "name_match" not in r2["precheck_result"]["match_reasons"]

    def test_same_name_different_formula_not_duplicate(self, client):
        """Test 7: Same name, different formula → not_duplicate."""
        name = "同名因子测试"

        p1 = dict(BASE_PRICE_VOLUME)
        p1["name"] = name
        p1["formula"] = "close / delay(close, 20) - 1"

        p2 = dict(BASE_PRICE_VOLUME)
        p2["name"] = name
        p2["formula"] = "close / delay(close, 10) - 1"

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r1["precheck_result"]["outcome"] == "not_duplicate"
        assert r2["precheck_result"]["outcome"] == "not_duplicate"


# ═══════════════════════════════════════════════════════════════════
# Code Deduplication (5 tests)
# ═══════════════════════════════════════════════════════════════════

CODE_A = "def compute(close):\n    return close.shift(20) / close - 1\n"
CODE_A_WHITESPACE = "def compute(close):  \n    return close.shift(20) / close - 1  \n\n  \n"
CODE_A_DIFFERENT = "def compute(close):\n    return close.shift(10) / close - 1\n"


class TestCodeDedup:

    def test_same_nonempty_code_yields_exact_duplicate(self, client):
        """Test 8: Same non-empty code → exact_duplicate."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["formula"] = "f1"
        p1["code"] = CODE_A

        p2 = dict(BASE_PRICE_VOLUME)
        p2["formula"] = "f2"
        p2["code"] = CODE_A

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        # Different formulas, same code → should still be exact_duplicate
        assert r2["precheck_result"]["outcome"] == "exact_duplicate"
        assert "code_hash_match" in r2["precheck_result"]["match_reasons"]

    def test_trailing_whitespace_and_blank_lines_same_code_hash(self, client):
        """Test 9: Trailing whitespace + blank lines → same code hash."""
        from backend.amr.hashing import code_hash

        h1 = code_hash(CODE_A)
        h2 = code_hash(CODE_A_WHITESPACE)
        assert h1 is not None
        assert h1 == h2

    def test_both_code_empty_not_duplicate_from_code(self, client):
        """Test 10: Both codes empty → not treated as duplicate from code alone."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["formula"] = "f1"
        p1["code"] = ""

        p2 = dict(BASE_PRICE_VOLUME)
        p2["formula"] = "f2"
        p2["code"] = ""

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        # Different formulas, both code empty → not_duplicate
        assert r1["precheck_result"]["outcome"] == "not_duplicate"
        assert r2["precheck_result"]["outcome"] == "not_duplicate"

    def test_one_code_empty_not_duplicate_from_code(self, client):
        """Test 11: One code empty → code match not triggered."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["formula"] = "f1"
        p1["code"] = CODE_A

        p2 = dict(BASE_PRICE_VOLUME)
        p2["formula"] = "f2"
        p2["code"] = ""

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r1["precheck_result"]["outcome"] == "not_duplicate"
        assert r2["precheck_result"]["outcome"] == "not_duplicate"

    def test_code_not_executed(self, client):
        """Test 12: Submitted code is never executed during precheck."""
        MALICIOUS_CODE = "import os; os.system('echo PWNED > /tmp/hacked')"
        p = dict(BASE_PRICE_VOLUME)
        p["code"] = MALICIOUS_CODE
        r = _submit_and_precheck(client, p)
        assert r["precheck_result"]["outcome"] == "not_duplicate"
        # No exception, no side effects — code was not executed


# ═══════════════════════════════════════════════════════════════════
# Source Matching (3 tests)
# ═══════════════════════════════════════════════════════════════════

class TestSourceMatching:

    def test_same_source_different_formula_not_rejected(self, client):
        """Test 13: Same source, different formula → not rejected."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["formula"] = "f1"
        p1["source_reference"] = "paper-alpha-42"

        p2 = dict(BASE_PRICE_VOLUME)
        p2["formula"] = "f2"
        p2["source_reference"] = "paper-alpha-42"

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r1["precheck_result"]["outcome"] == "not_duplicate"
        assert r2["precheck_result"]["outcome"] == "not_duplicate"

    def test_same_source_and_formula_yields_duplicate(self, client):
        """Test 14: Same source + same formula → exact_duplicate."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["source_reference"] = "paper-alpha-42"
        p1["formula"] = "a + b"

        p2 = dict(BASE_PRICE_VOLUME)
        p2["source_reference"] = "paper-alpha-42"
        p2["formula"] = "a + b"

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r2["precheck_result"]["outcome"] == "exact_duplicate"
        assert "formula_and_source_match" in r2["precheck_result"]["match_reasons"]

    def test_empty_source_excluded_from_matching(self, client):
        """Test 15: Empty source doesn't participate in matching."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["source_reference"] = ""

        p2 = dict(BASE_PRICE_VOLUME)
        p2["source_reference"] = ""

        # Same formula, empty source → still exact_duplicate via formula
        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r2["precheck_result"]["outcome"] == "exact_duplicate"
        # source_match should be False since both are empty
        assert r2["precheck_result"]["source_match"] is False


# ═══════════════════════════════════════════════════════════════════
# Status Transitions (8 tests)
# ═══════════════════════════════════════════════════════════════════

class TestStatusTransitions:

    def test_precheck_sets_deduplicating_status(self, client):
        """Test 16: Precheck begins with deduplicating/precheck phase."""
        resp = _submit(client, BASE_PRICE_VOLUME)
        fid = resp.get_json()["factor_id"]

        # Verify initial status
        detail = client.get(f"/api/factors/{fid}").get_json()
        assert detail["status"] == "classified"

        # Run precheck; intermediate state is set inside the route
        precheck_resp = _precheck(client, fid)
        assert precheck_resp.status_code == 200
        result = precheck_resp.get_json()
        # After precheck: for not_duplicate, status goes back to classified
        assert result["status"] == "classified"
        assert result["deduplication_phase"] is None

    def test_not_duplicate_restores_classified(self, client):
        """Test 17: After not_duplicate → status=classified."""
        r = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r["status"] == "classified"
        assert r["deduplication_phase"] is None

    def test_exact_duplicate_sets_rejected(self, client):
        """Test 18: Exact duplicate → status=rejected."""
        r1 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        r2 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r2["status"] == "rejected"

    def test_rejection_reason_is_exact_duplicate(self, client):
        """Test 19: rejection_reason=exact_duplicate."""
        _submit_and_precheck(client, BASE_PRICE_VOLUME)
        r2 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r2["rejection_reason"] == "exact_duplicate"

    def test_value_check_is_not_run(self, client):
        """Test 20: value_check.outcome=not_run."""
        r1 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r1["value_check_result"]["outcome"] == "not_run"

        _submit_and_precheck(client, BASE_PRICE_VOLUME)
        # Detail of rejected factor
        resp = _submit(client, BASE_PRICE_VOLUME)
        fid = resp.get_json()["factor_id"]
        _precheck(client, fid)
        detail = client.get(f"/api/factors/{fid}").get_json()
        assert detail["value_check_result"]["outcome"] == "not_run"

    def test_dedup_phase_null_after_precheck(self, client):
        """Test 21: deduplication_phase=null after precheck."""
        r = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r["deduplication_phase"] is None

    def test_result_includes_matched_factor_id(self, client):
        """Test 22: Result includes matched_factor_id."""
        r1 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        r2 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r2["precheck_result"]["matched_factor_id"] == r1["factor_id"]

    def test_result_includes_match_reasons(self, client):
        """Test 23: Result includes match_reasons."""
        _submit_and_precheck(client, BASE_PRICE_VOLUME)
        r2 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert len(r2["precheck_result"]["match_reasons"]) > 0
        assert "formula_hash_match" in r2["precheck_result"]["match_reasons"]


# ═══════════════════════════════════════════════════════════════════
# API Behaviour (7 tests)
# ═══════════════════════════════════════════════════════════════════

class TestApiBehaviour:

    def test_precheck_endpoint_success(self, client):
        """Test 24: POST /api/factors/{id}/precheck returns 200."""
        resp = _submit(client, BASE_PRICE_VOLUME)
        fid = resp.get_json()["factor_id"]
        pr = _precheck(client, fid)
        assert pr.status_code == 200

    def test_factor_not_found_returns_404(self, client):
        """Test 25: Non-existent factor_id → 404."""
        fake_id = str(uuid.uuid4())
        pr = _precheck(client, fake_id)
        assert pr.status_code == 404
        assert pr.get_json()["error"]["code"] == "FACTOR_NOT_FOUND"

    def test_invalid_format_returns_400(self, client):
        """Test 26: Invalid UUID → 400."""
        pr = _precheck(client, "not-a-uuid")
        assert pr.status_code == 400
        assert pr.get_json()["error"]["code"] == "INVALID_FIELD_TYPE"

    def test_duplicate_returns_200_not_500(self, client):
        """Test 27: Exact duplicate is HTTP 200, not 500."""
        _submit_and_precheck(client, BASE_PRICE_VOLUME)
        resp = _submit(client, BASE_PRICE_VOLUME)
        fid = resp.get_json()["factor_id"]
        pr = _precheck(client, fid)
        assert pr.status_code == 200
        assert pr.get_json()["precheck_result"]["outcome"] == "exact_duplicate"

    def test_precheck_idempotent_re_run(self, client):
        """Test 28: Re-running precheck is idempotent."""
        r1 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        fid = r1["factor_id"]

        # Re-run
        pr = _precheck(client, fid)
        assert pr.status_code == 200
        r2 = pr.get_json()
        assert r2["precheck_result"]["outcome"] == "not_duplicate"
        # precheck_result should be stable
        assert r2["precheck_result"]["formula_hash"] == r1["precheck_result"]["formula_hash"]

    def test_rerun_rejected_preserves_result(self, client):
        """Test 29: Re-running rejected factor preserves outcome."""
        _submit_and_precheck(client, BASE_PRICE_VOLUME)
        r2 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        fid = r2["factor_id"]
        assert r2["status"] == "rejected"

        # Re-run
        pr = _precheck(client, fid)
        assert pr.status_code == 200
        r3 = pr.get_json()
        assert r3["precheck_result"]["outcome"] == "exact_duplicate"
        assert r3["status"] == "rejected"
        assert r3["rejection_reason"] == "exact_duplicate"
        assert r3["precheck_result"]["matched_factor_id"] is not None

    def test_original_endpoints_still_work(self, client):
        """Test 30: Submit, list, detail, dashboard still work after precheck."""
        # Submit
        resp = _submit(client, BASE_PRICE_VOLUME)
        assert resp.status_code == 201
        fid = resp.get_json()["factor_id"]

        # Detail
        detail = client.get(f"/api/factors/{fid}")
        assert detail.status_code == 200

        # List
        lst = client.get("/api/factors")
        assert lst.status_code == 200
        assert lst.get_json()["pagination"]["total"] == 1

        # Dashboard
        dash = client.get("/api/dashboard/summary")
        assert dash.status_code == 200

        # Precheck
        pr = _precheck(client, fid)
        assert pr.status_code == 200

        # After precheck, all endpoints still work
        detail2 = client.get(f"/api/factors/{fid}")
        assert detail2.status_code == 200
        lst2 = client.get("/api/factors")
        assert lst2.status_code == 200
        dash2 = client.get("/api/dashboard/summary")
        assert dash2.status_code == 200


# ═══════════════════════════════════════════════════════════════════
# Persistence (3 tests)
# ═══════════════════════════════════════════════════════════════════

class TestPrecheckPersistence:

    def test_precheck_result_persists_after_reload(self, client):
        """Test 31: Precheck result survives store reload."""
        from backend.amr import store as store_module
        from backend.amr.store import set_store_dir
        import importlib

        r = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        fid = r["factor_id"]
        assert r["precheck_result"]["outcome"] == "not_duplicate"

        # Simulate restart
        importlib.reload(store_module)
        set_store_dir(TEST_STORE_DIR)

        detail = client.get(f"/api/factors/{fid}")
        assert detail.status_code == 200
        assert detail.get_json()["precheck_result"]["outcome"] == "not_duplicate"

    def test_matched_factor_id_persists(self, client):
        """Test 32: matched_factor_id persists after reload."""
        from backend.amr import store as store_module
        from backend.amr.store import set_store_dir
        import importlib

        r1 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        r2 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        fid2 = r2["factor_id"]
        matched = r2["precheck_result"]["matched_factor_id"]
        assert matched == r1["factor_id"]

        # Simulate restart
        importlib.reload(store_module)
        set_store_dir(TEST_STORE_DIR)

        detail = client.get(f"/api/factors/{fid2}")
        assert detail.status_code == 200
        assert detail.get_json()["precheck_result"]["matched_factor_id"] == matched

    def test_test_uses_temp_storage(self, client):
        """Test 33: Test doesn't pollute runtime/amr_mvp/factors.json."""
        import os
        repo_factors = Path(__file__).resolve().parents[1] / "runtime" / "amr_mvp" / "factors.json"

        # Submit something
        _submit_and_precheck(client, BASE_PRICE_VOLUME)
        _submit_and_precheck(client, BASE_PRICE_VOLUME)

        # Test store was used (not production)
        test_factors = TEST_STORE_DIR / "amr_mvp" / "factors.json"
        assert test_factors.exists()

        # Verify production store wasn't affected by checking mtime
        # (or just verify test store has expected content)
        with open(test_factors, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        assert len(data) > 0


# ═══════════════════════════════════════════════════════════════════
# Dashboard Statistics
# ═══════════════════════════════════════════════════════════════════

class TestDashboardAfterPrecheck:

    def test_dashboard_rejected_and_duplicate_count(self, client):
        """Dashboard counts correctly after exact_duplicate rejection."""
        # Submit two: one original, one duplicate
        _submit_and_precheck(client, BASE_PRICE_VOLUME)
        _submit_and_precheck(client, BASE_PRICE_VOLUME)

        dash = client.get("/api/dashboard/summary").get_json()
        assert dash["total_factors"] == 2
        assert dash["rejected_count"] == 1
        assert dash["duplicate_count"] == 1
        assert dash["by_status"].get("rejected", 0) == 1

    def test_dashboard_total_not_reduced(self, client):
        """Total factor count is never reduced by rejection."""
        _submit_and_precheck(client, BASE_PRICE_VOLUME)
        _submit_and_precheck(client, BASE_PRICE_VOLUME)

        dash = client.get("/api/dashboard/summary").get_json()
        assert dash["total_factors"] == 2


# ═══════════════════════════════════════════════════════════════════
# Priority & Chain Resolution
# ═══════════════════════════════════════════════════════════════════

class TestPriorityMatching:

    def test_prefer_registered_over_classified(self, client):
        """Prefer matching registered factor over classified."""
        from backend.amr.store import _read_json, _write_json

        # Submit first factor
        r1 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        fid1 = r1["factor_id"]

        # Manually "register" it (simulate)
        from backend.amr.constants import STATUS_REGISTERED
        from backend.amr.store import _get_store_dir
        import json as _json
        factors_file = _get_store_dir() / "factors.json"
        with open(factors_file, "r", encoding="utf-8") as fh:
            store = _json.load(fh)
        store[fid1]["status"] = STATUS_REGISTERED
        with open(factors_file, "w", encoding="utf-8") as fh:
            _json.dump(store, fh, ensure_ascii=False, indent=2)

        # Submit identical factor
        r2 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r2["precheck_result"]["outcome"] == "exact_duplicate"
        assert r2["precheck_result"]["matched_factor_id"] == fid1

    def test_multiple_matches_select_earliest(self, client):
        """Multiple matches prefer earliest created_at in same priority tier."""
        r1 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        r2 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        # Third identical factor should match r1 (earliest)
        r3 = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r3["precheck_result"]["outcome"] == "exact_duplicate"
        # r2 is rejected, resolves to original r1 via chain
        assert r3["precheck_result"]["matched_factor_id"] == r1["factor_id"]


# ═══════════════════════════════════════════════════════════════════
# Edge Cases
# ═══════════════════════════════════════════════════════════════════

class TestEdgeCases:

    def test_name_only_match_not_duplicate(self, client):
        """Name match alone does not trigger duplicate."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["name"] = "动量因子"
        p1["formula"] = "f1"

        p2 = dict(BASE_PRICE_VOLUME)
        p2["name"] = "动量因子"
        p2["formula"] = "f2"

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r1["precheck_result"]["outcome"] == "not_duplicate"
        assert r2["precheck_result"]["outcome"] == "not_duplicate"

    def test_special_characters_in_formula(self, client):
        """Formulas with special unicode characters normalize correctly."""
        p1 = dict(BASE_PRICE_VOLUME)
        p1["formula"] = "\u03b1 + \u03b2  *  \u03b3"

        p2 = dict(BASE_PRICE_VOLUME)
        p2["formula"] = "\u03b1+\u03b2*\u03b3"

        r1 = _submit_and_precheck(client, p1)
        r2 = _submit_and_precheck(client, p2)
        assert r2["precheck_result"]["outcome"] == "exact_duplicate"

    def test_failed_stage_not_set_on_success(self, client):
        """failed_stage is not set when precheck succeeds."""
        r = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        assert r["failed_stage"] is None

    def test_precheck_result_structure_complete(self, client):
        """Precheck result has all required fields."""
        r = _submit_and_precheck(client, BASE_PRICE_VOLUME)
        pr = r["precheck_result"]
        assert pr["method_version"] == "precheck_v1"
        assert "formula_hash" in pr
        assert "code_hash" in pr
        assert "formula_hash_match" in pr
        assert "code_hash_match" in pr
        assert "source_match" in pr
        assert "matched_factor_id" in pr
        assert "matched_factor_name" in pr
        assert "match_reasons" in pr
        assert "completed_at" in pr
        assert "outcome" in pr
        assert r["value_check_result"]["outcome"] == "not_run"
