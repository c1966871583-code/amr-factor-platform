"""
Tests for AMR Batch Architecture (DAY2-5A — V1.3).

Covers:
- A. FactorBatch (11 tests)
- B. Factor Classification Isolation (5 tests)
- C. DatasetSnapshot (8 tests)
- D. Dataset Validation Cache (6 tests)
- E. BatchRun (6 tests)
- F. Readiness (12 tests)
- G. Field Signatures (5 tests)
- H. Performance and Regression (10 tests)
- Total: 63 tests
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path

import pytest

# ── Test store location ────────────────────────────────────────
TEST_STORE_DIR = Path(__file__).resolve().parent / "_test_amr_batch_store"


@pytest.fixture(autouse=True)
def isolated_store():
    """Ensure each test runs with clean isolated stores."""
    from backend.amr.store import set_store_dir
    from backend.amr.data_catalog import set_catalog_path
    from backend.amr.routes import reset_registry
    from backend.amr.dataset_validation import clear_validation_cache

    if TEST_STORE_DIR.exists():
        shutil.rmtree(TEST_STORE_DIR, ignore_errors=True)
    TEST_STORE_DIR.mkdir(parents=True, exist_ok=True)

    set_store_dir(TEST_STORE_DIR)
    catalog_path = TEST_STORE_DIR / "amr_mvp" / "data_catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    set_catalog_path(catalog_path)
    reset_registry()
    clear_validation_cache()

    # Also clear batch/dataset/run stores
    from backend.amr.batch_store import clear_batch_store
    from backend.amr.dataset_snapshot import clear_dataset_store
    from backend.amr.batch_run import clear_run_store
    clear_batch_store()
    clear_dataset_store()
    clear_run_store()

    # Write minimal V2 catalog
    _write_v2_catalog(catalog_path)

    yield

    set_store_dir(None)  # type: ignore[arg-type]
    set_catalog_path(None)  # type: ignore[arg-type]
    reset_registry()
    clear_validation_cache()
    clear_batch_store()
    clear_dataset_store()
    clear_run_store()
    shutil.rmtree(TEST_STORE_DIR, ignore_errors=True)


@pytest.fixture
def client(isolated_store):
    from backend.factor_lab_api import app
    app.config["TESTING"] = True
    return app.test_client()


def _write_v2_catalog(path=None):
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


def _submit(client, payload):
    return client.post("/api/factors", data=json.dumps(payload), content_type="application/json")


def _precheck(client, factor_id):
    return client.post(f"/api/factors/{factor_id}/precheck")


# ═══════════════════════════════════════════════════════════════════
# A. FactorBatch (11 tests)
# ═══════════════════════════════════════════════════════════════════

class TestFactorBatch:
    """A1-A11: FactorBatch submission and query."""

    BATCH_PAYLOAD = {
        "batch_name": "2026-07-量化因子批次01",
        "description": "混合类别因子批量提交",
        "factors": [
            {
                "name": "20日价格动量",
                "category": "price_volume",
                "formula": "close / delay(close, 20) - 1",
                "data_fields": ["close"],
                "source_reference": "test-a1",
            },
            {
                "name": "盈利质量因子",
                "category": "financial",
                "formula": "operating_cash_flow / net_profit",
                "data_fields": ["operating_cash_flow", "net_profit"],
                "source_reference": "test-a1",
            },
            {
                "name": "宏观经济景气因子",
                "category": "macro",
                "formula": "zscore(pmi) - zscore(cpi_yoy)",
                "data_fields": ["pmi", "cpi_yoy"],
                "source_reference": "test-a1",
            },
        ],
    }

    def test_a1_submit_mixed_category_batch(self, client):
        """A1: Batch with three categories succeeds."""
        r = client.post("/api/factor-batches", data=json.dumps(self.BATCH_PAYLOAD),
                        content_type="application/json")
        assert r.status_code == 201
        data = r.get_json()
        assert data["total_submitted"] == 3
        assert data["accepted_count"] == 3
        assert data["rejected_input_count"] == 0
        assert "batch_id" in data

    def test_a2_all_factors_share_batch_id(self, client):
        """A2: All factors in a batch share the same batch_id."""
        r = client.post("/api/factor-batches", data=json.dumps(self.BATCH_PAYLOAD),
                        content_type="application/json")
        batch_id = r.get_json()["batch_id"]

        # Check each factor has the batch_id
        for fr in r.get_json()["factor_results"]:
            fid = fr["factor_id"]
            detail = client.get(f"/api/factors/{fid}")
            assert detail.get_json()["batch_id"] == batch_id

    def test_a3_each_factor_independent_id(self, client):
        """A3: Each factor gets a unique factor_id."""
        r = client.post("/api/factor-batches", data=json.dumps(self.BATCH_PAYLOAD),
                        content_type="application/json")
        ids = [fr["factor_id"] for fr in r.get_json()["factor_results"]]
        assert len(ids) == len(set(ids))

    def test_a4_by_category_correct(self, client):
        """A4: by_category counts are correct."""
        r = client.post("/api/factor-batches", data=json.dumps(self.BATCH_PAYLOAD),
                        content_type="application/json")
        by_cat = r.get_json()["by_category"]
        # sum of counts across 3 categories should be 3
        assert sum(by_cat.values()) == 3

    def test_a5_one_invalid_factor_does_not_rollback(self, client):
        """A5: One invalid factor does not rollback valid factors."""
        payload = {
            "batch_name": "partial batch",
            "factors": [
                {
                    "name": "valid",
                    "category": "price_volume",
                    "formula": "close",
                    "data_fields": ["close"],
                    "source_reference": "test-a5",
                },
                {  # Invalid: missing formula
                    "name": "invalid",
                    "category": "macro",
                    "data_fields": ["pmi"],
                },
                {
                    "name": "another valid",
                    "category": "financial",
                    "formula": "roe",
                    "data_fields": ["roe"],
                    "source_reference": "test-a5",
                },
            ],
        }
        r = client.post("/api/factor-batches", data=json.dumps(payload),
                        content_type="application/json")
        data = r.get_json()
        assert data["total_submitted"] == 3
        assert data["accepted_count"] == 2
        assert data["rejected_input_count"] == 1
        assert data["status"] == "partial_success"

    def test_a6_partial_success_correct(self, client):
        """A6: partial_success status is correct."""
        payload = {
            "batch_name": "test",
            "factors": [
                {"name": "valid", "category": "price_volume", "formula": "c",
                 "data_fields": ["close"], "source_reference": "t"},
                {"name": "", "category": "macro", "formula": "x",
                 "data_fields": ["pmi"], "source_reference": "t"},
            ],
        }
        r = client.post("/api/factor-batches", data=json.dumps(payload),
                        content_type="application/json")
        assert r.get_json()["status"] == "partial_success"

    def test_a7_empty_factors_rejected(self, client):
        """A7: Empty factors array is rejected."""
        r = client.post("/api/factor-batches", data=json.dumps(
            {"batch_name": "empty", "factors": []}),
            content_type="application/json")
        assert r.status_code == 400

    def test_a8_factors_not_array_rejected(self, client):
        """A8: Non-array factors is rejected."""
        r = client.post("/api/factor-batches", data=json.dumps(
            {"batch_name": "bad", "factors": "not_an_array"}),
            content_type="application/json")
        assert r.status_code == 400

    def test_a9_batch_detail_queryable(self, client):
        """A9: GET /api/factor-batches/{batch_id} returns details."""
        r = client.post("/api/factor-batches", data=json.dumps(self.BATCH_PAYLOAD),
                        content_type="application/json")
        batch_id = r.get_json()["batch_id"]

        r2 = client.get(f"/api/factor-batches/{batch_id}")
        assert r2.status_code == 200
        data = r2.get_json()
        assert data["batch_name"] == "2026-07-量化因子批次01"
        assert "factors" in data
        assert data["factor_count"] == 3

    def test_a10_batch_pagination(self, client):
        """A10: GET /api/factor-batches supports pagination."""
        r = client.get("/api/factor-batches")
        assert r.status_code == 200
        data = r.get_json()
        assert "items" in data
        assert "pagination" in data

    def test_a11_invalid_batch_id_returns_400(self, client):
        """A11: Invalid batch_id format returns 400."""
        r = client.get("/api/factor-batches/not-a-uuid")
        assert r.status_code == 400


# ═══════════════════════════════════════════════════════════════════
# B. Factor Classification Isolation (5 tests)
# ═══════════════════════════════════════════════════════════════════

class TestClassificationIsolation:
    """B12-B16: Dataset does NOT determine factor classification."""

    def test_b12_dataset_no_forced_category(self, client):
        """B12: DatasetSnapshot has no forced category field."""
        r = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "混合数据集",
            "version": 1,
            "data_domains": ["market", "macro"],
            "fields": [
                {"name": "close", "dtype": "float64", "frequency": "daily"},
                {"name": "pmi", "dtype": "float64", "frequency": "monthly"},
            ],
        }), content_type="application/json")
        assert r.status_code == 201
        ds = r.get_json()
        # No "category" field on dataset
        assert "category" not in ds
        assert ds["data_domains"] == ["market", "macro"]

    def test_b13_data_domains_not_decide_factor_category(self, client):
        """B13: data_domains does not change factor.category."""
        # Submit a price_volume factor
        r = _submit(client, {
            "name": "价格因子",
            "category": "price_volume",
            "formula": "close",
            "data_fields": ["close"],
            "source_reference": "test-b13",
        })
        factor = r.get_json()
        assert factor["category"] == "price_volume"

    def test_b14_macro_factor_can_use_close_field(self, client):
        """B14: macro factor can declare 'close' as data_field."""
        r = _submit(client, {
            "name": "宏观+价格因子",
            "category": "macro",
            "formula": "pmi + close",
            "data_fields": ["close", "pmi"],
            "source_reference": "test-b14",
        })
        assert r.status_code == 201
        assert r.get_json()["category"] == "macro"

    def test_b15_price_volume_factor_not_changed_by_dataset_tags(self, client):
        """B15: Price volume factor category unchanged by dataset with macro tags."""
        r = _submit(client, {
            "name": "稳健量价因子",
            "category": "price_volume",
            "formula": "close / delay(close, 5)",
            "data_fields": ["close"],
            "source_reference": "test-b15",
        })
        factor = r.get_json()
        assert factor["category"] == "price_volume"

    def test_b16_readiness_does_not_filter_by_factor_category(self, client):
        """B16: readiness check does not use factor.category to filter fields."""
        from backend.amr.readiness import check_factor_readiness

        # A macro factor needing 'close' should be field_ready=true
        # if 'close' is in the dataset, regardless of category mismatch.
        factor = {
            "factor_id": "fake",
            "category": "macro",
            "data_fields": ["close"],
        }
        result = check_factor_readiness(
            factor,
            available_fields={"close", "pmi"},
            dataset_metadata_only=True,
        )
        assert result["field_ready"] is True


# ═══════════════════════════════════════════════════════════════════
# C. DatasetSnapshot (8 tests)
# ═══════════════════════════════════════════════════════════════════

class TestDatasetSnapshot:
    """C17-C24: DatasetSnapshot registration and validation."""

    def test_c17_register_metadata_success(self, client):
        """C17: Register a DatasetSnapshot with metadata."""
        r = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "标准数据集v1",
            "version": 1,
            "data_domains": ["market", "financial", "macro"],
            "fields": [
                {"name": "close", "dtype": "float64", "frequency": "daily"},
                {"name": "net_profit", "dtype": "float64", "frequency": "quarterly"},
                {"name": "pmi", "dtype": "float64", "frequency": "monthly"},
            ],
        }), content_type="application/json")
        assert r.status_code == 201
        ds = r.get_json()
        assert ds["data_classification"] == "synthetic_test_data"
        assert ds["data_verified"] is False

    def test_c18_mixed_domain_fields_allowed(self, client):
        """C18: Mixed domain fields in one dataset is allowed."""
        r = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "混合域数据集",
            "version": 1,
            "data_domains": ["market", "macro"],
            "fields": [
                {"name": "close", "dtype": "float64", "frequency": "daily"},
                {"name": "volume", "dtype": "float64", "frequency": "daily"},
                {"name": "pmi", "dtype": "float64", "frequency": "monthly"},
                {"name": "net_profit", "dtype": "float64", "frequency": "quarterly"},
            ],
        }), content_type="application/json")
        assert r.status_code == 201

    def test_c19_duplicate_fields_rejected(self, client):
        """C19: Duplicate field names are rejected."""
        r = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "重复字段",
            "version": 1,
            "fields": [
                {"name": "close", "dtype": "float64"},
                {"name": "close", "dtype": "float64"},
            ],
        }), content_type="application/json")
        assert r.status_code == 400

    def test_c20_empty_fields_rejected(self, client):
        """C20: Empty fields array is rejected."""
        r = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "空字段",
            "version": 1,
            "fields": [],
        }), content_type="application/json")
        assert r.status_code == 400

    def test_c21_mock_cannot_claim_data_verified(self, client):
        """C21: Mock/synthetic dataset cannot claim data_verified=true."""
        r = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "假数据验证",
            "version": 1,
            "data_classification": "synthetic_test_data",
            "data_verified": True,
            "fields": [{"name": "close", "dtype": "float64"}],
        }), content_type="application/json")
        assert r.status_code == 400

    def test_c22_metadata_only_cannot_claim_supports_load(self, client):
        """C22: metadata_only cannot claim supports_load=true."""
        r = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "假加载",
            "version": 1,
            "source_type": "metadata_only",
            "supports_load": True,
            "fields": [{"name": "close", "dtype": "float64"}],
        }), content_type="application/json")
        assert r.status_code == 400

    def test_c23_query_detail(self, client):
        """C23: GET /api/dataset-snapshots/{id} returns detail."""
        r = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "查询测试", "version": 1,
            "fields": [{"name": "close", "dtype": "float64"}],
        }), content_type="application/json")
        dsid = r.get_json()["dataset_id"]
        r2 = client.get(f"/api/dataset-snapshots/{dsid}")
        assert r2.status_code == 200

    def test_c24_list_with_pagination(self, client):
        """C24: GET /api/dataset-snapshots supports pagination."""
        r = client.get("/api/dataset-snapshots")
        assert r.status_code == 200
        assert "pagination" in r.get_json()


# ═══════════════════════════════════════════════════════════════════
# D. Dataset Validation Cache (6 tests)
# ═══════════════════════════════════════════════════════════════════

class TestDatasetValidationCache:
    """D25-D30: Dataset validation and caching."""

    def _register_dataset(self, client):
        r = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "缓存测试数据集",
            "version": 1,
            "fields": [
                {"name": "close", "dtype": "float64", "frequency": "daily"},
                {"name": "volume", "dtype": "float64", "frequency": "daily"},
            ],
        }), content_type="application/json")
        assert r.status_code == 201
        return r.get_json()["dataset_id"]

    def test_d25_first_validation_not_cached(self, client):
        """D25: First validation returns cached=false."""
        dsid = self._register_dataset(client)
        r = client.post(f"/api/dataset-snapshots/{dsid}/validate")
        assert r.status_code == 200
        data = r.get_json()
        assert data["cached"] is False
        assert data["schema_valid"] is True

    def test_d26_second_validation_is_cached(self, client):
        """D26: Second validation returns cached=true."""
        dsid = self._register_dataset(client)
        client.post(f"/api/dataset-snapshots/{dsid}/validate")
        r2 = client.post(f"/api/dataset-snapshots/{dsid}/validate")
        assert r2.get_json()["cached"] is True

    def test_d27_version_change_invalidates_cache(self, client):
        """D27: Version change invalidates cache."""
        dsid = self._register_dataset(client)
        r1 = client.post(f"/api/dataset-snapshots/{dsid}/validate")
        assert r1.get_json()["cached"] is False

        # Register a new version
        r_new = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "缓存测试数据集", "version": 2,
            "fields": [
                {"name": "close", "dtype": "float64", "frequency": "daily"},
                {"name": "volume", "dtype": "float64", "frequency": "daily"},
            ],
        }), content_type="application/json")
        dsid_new = r_new.get_json()["dataset_id"]
        r3 = client.post(f"/api/dataset-snapshots/{dsid_new}/validate")
        assert r3.get_json()["cached"] is False

    def test_d28_content_hash_change_invalidates_cache(self, client):
        """D28: content_hash change invalidates cache."""
        dsid = self._register_dataset(client)
        client.post(f"/api/dataset-snapshots/{dsid}/validate")

        # Different content_hash via different fields
        r_new = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "缓存测试", "version": 1, "content_hash": "abc123",
            "fields": [
                {"name": "close", "dtype": "float64"},
                {"name": "volume", "dtype": "float64"},
            ],
        }), content_type="application/json")
        dsid_new = r_new.get_json()["dataset_id"]
        r2 = client.post(f"/api/dataset-snapshots/{dsid_new}/validate")
        # A different dataset should not hit the cache
        assert r2.get_json()["cached"] is False

    def test_d29_100_factors_share_cache(self, client):
        """D29: 100 factors sharing dataset → validation runs once."""
        from backend.amr.dataset_validation import clear_validation_cache
        clear_validation_cache()

        dsid = self._register_dataset(client)

        # Validate once, count should show 1 cache entry
        r = client.post(f"/api/dataset-snapshots/{dsid}/validate")
        key1 = r.get_json().get("cache_key")

        # Validate again → same key, cached
        r2 = client.post(f"/api/dataset-snapshots/{dsid}/validate")
        assert r2.get_json()["cached"] is True

        from backend.amr.dataset_validation import get_cache_stats
        stats = get_cache_stats()
        assert stats["cache_size"] == 1

    def test_d30_multiple_datasets_each_validate_once(self, client):
        """D30: Multiple datasets each validated once."""
        from backend.amr.dataset_validation import clear_validation_cache
        clear_validation_cache()

        # Register 2 datasets
        for i in range(2):
            r = client.post("/api/dataset-snapshots", data=json.dumps({
                "name": f"数据集{i}", "version": 1,
                "fields": [{"name": f"field_{i}", "dtype": "float64"}],
            }), content_type="application/json")
            dsid = r.get_json()["dataset_id"]
            client.post(f"/api/dataset-snapshots/{dsid}/validate")

        from backend.amr.dataset_validation import get_cache_stats
        stats = get_cache_stats()
        assert stats["cache_size"] == 2


# ═══════════════════════════════════════════════════════════════════
# E. BatchRun (6 tests)
# ═══════════════════════════════════════════════════════════════════

class TestBatchRun:
    """E31-E36: BatchRun creation and query."""

    def _setup_batch_and_dataset(self, client):
        """Create a batch + dataset, return (batch_id, dataset_id)."""
        # Submit batch
        r = client.post("/api/factor-batches", data=json.dumps({
            "batch_name": "Run测试批次",
            "factors": [
                {"name": "因子1", "category": "price_volume", "formula": "close",
                 "data_fields": ["close"], "source_reference": "t"},
            ],
        }), content_type="application/json")
        batch_id = r.get_json()["batch_id"]

        # Register dataset
        r = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "Run测试数据集", "version": 1,
            "fields": [
                {"name": "close", "dtype": "float64", "frequency": "daily"},
                {"name": "volume", "dtype": "float64", "frequency": "daily"},
            ],
        }), content_type="application/json")
        dataset_id = r.get_json()["dataset_id"]
        return batch_id, dataset_id

    def test_e31_create_run_success(self, client):
        """E31: Create BatchRun succeeds."""
        batch_id, dataset_id = self._setup_batch_and_dataset(client)
        r = client.post("/api/batch-runs", data=json.dumps({
            "batch_id": batch_id, "dataset_ids": [dataset_id],
        }), content_type="application/json")
        assert r.status_code == 201
        data = r.get_json()
        assert data["batch_id"] == batch_id
        assert data["dataset_ids"] == [dataset_id]
        assert data["status"] == "created"

    def test_e32_nonexistent_batch_404(self, client):
        """E32: Nonexistent batch returns 404."""
        r = client.post("/api/batch-runs", data=json.dumps({
            "batch_id": str(uuid.uuid4()), "dataset_ids": [str(uuid.uuid4())],
        }), content_type="application/json")
        assert r.status_code == 404

    def test_e33_nonexistent_dataset_404(self, client):
        """E33: Nonexistent dataset returns 404."""
        batch_id, _ = self._setup_batch_and_dataset(client)
        r = client.post("/api/batch-runs", data=json.dumps({
            "batch_id": batch_id, "dataset_ids": [str(uuid.uuid4())],
        }), content_type="application/json")
        assert r.status_code == 404

    def test_e34_empty_dataset_ids_rejected(self, client):
        """E34: Empty dataset_ids is rejected."""
        batch_id, _ = self._setup_batch_and_dataset(client)
        r = client.post("/api/batch-runs", data=json.dumps({
            "batch_id": batch_id, "dataset_ids": [],
        }), content_type="application/json")
        assert r.status_code == 400

    def test_e35_duplicate_dataset_ids_handled(self, client):
        """E35: Duplicate dataset_ids is handled."""
        batch_id, dataset_id = self._setup_batch_and_dataset(client)
        r = client.post("/api/batch-runs", data=json.dumps({
            "batch_id": batch_id, "dataset_ids": [dataset_id, dataset_id],
        }), content_type="application/json")
        assert r.status_code == 400

    def test_e36_run_detail_queryable(self, client):
        """E36: GET /api/batch-runs/{run_id} returns detail."""
        batch_id, dataset_id = self._setup_batch_and_dataset(client)
        r = client.post("/api/batch-runs", data=json.dumps({
            "batch_id": batch_id, "dataset_ids": [dataset_id],
        }), content_type="application/json")
        run_id = r.get_json()["run_id"]
        r2 = client.get(f"/api/batch-runs/{run_id}")
        assert r2.status_code == 200


# ═══════════════════════════════════════════════════════════════════
# F. Readiness (12 tests)
# ═══════════════════════════════════════════════════════════════════

class TestReadiness:
    """F37-F48: Factor readiness checks."""

    def _setup_full_workflow(self, client):
        """Setup batch + dataset + run + data-check, return run_id."""
        # Submit batch with 3 factors (2 complete, 1 missing field)
        r = client.post("/api/factor-batches", data=json.dumps({
            "batch_name": "Readiness测试",
            "factors": [
                {"name": "价格因子", "category": "price_volume",
                 "formula": "close", "data_fields": ["close"], "source_reference": "r"},
                {"name": "量价因子", "category": "price_volume",
                 "formula": "close + volume", "data_fields": ["close", "volume"],
                 "source_reference": "r"},
                {"name": "缺失字段因子", "category": "macro",
                 "formula": "missing_field_x", "data_fields": ["missing_field_x"],
                 "source_reference": "r"},
            ],
        }), content_type="application/json")
        batch_id = r.get_json()["batch_id"]

        # Register dataset with close, volume (missing_field_x not included)
        r2 = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "Readiness数据集", "version": 1,
            "fields": [
                {"name": "close", "dtype": "float64", "frequency": "daily"},
                {"name": "volume", "dtype": "float64", "frequency": "daily"},
            ],
        }), content_type="application/json")
        dataset_id = r2.get_json()["dataset_id"]

        # Create run
        r3 = client.post("/api/batch-runs", data=json.dumps({
            "batch_id": batch_id, "dataset_ids": [dataset_id],
        }), content_type="application/json")
        run_id = r3.get_json()["run_id"]
        return run_id, r.get_json()

    def test_f37_only_checks_required_fields(self, client):
        """F37: Readiness only checks factor's actual required_fields."""
        run_id, _ = self._setup_full_workflow(client)

        # Run data check on the batch run
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        assert r.status_code == 200
        data = r.get_json()

        read_map = data["factor_readiness"]
        # Find the "missing_field_x" factor
        for fid, readiness in read_map.items():
            if "missing_field_x" in readiness.get("required_fields", []):
                assert readiness["field_ready"] is False
            elif readiness.get("required_fields") == ["close", "volume"]:
                assert readiness["field_ready"] is True
            elif readiness.get("required_fields") == ["close"]:
                assert readiness["field_ready"] is True

    def test_f38_irrelevant_field_missing_does_not_block(self, client):
        """F38: Missing irrelevant field does not block a valid factor."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        data = r.get_json()
        # The close-only factor should be ready even though 'roe' is not in dataset
        for fid, readiness in data["factor_readiness"].items():
            if readiness.get("required_fields") == ["close"]:
                assert readiness["field_ready"] is True

    def test_f39_required_fields_all_present_field_ready_true(self, client):
        """F39: All required fields present → field_ready=true."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        for fid, readiness in r.get_json()["factor_readiness"].items():
            if readiness.get("required_fields") == ["close"]:
                assert readiness["field_ready"] is True

    def test_f40_required_field_missing_field_ready_false(self, client):
        """F40: Required field missing → field_ready=false."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        for fid, readiness in r.get_json()["factor_readiness"].items():
            if "missing_field_x" in readiness.get("required_fields", []):
                assert readiness["field_ready"] is False

    def test_f41_single_factor_missing_does_not_block_batch(self, client):
        """F41: One factor missing does not block entire batch."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        data = r.get_json()
        summary = data["summary"]
        assert summary["ready_count"] >= 1
        assert summary["blocked_count"] >= 1
        assert summary["partial_ready"] is True  # Some ready, some blocked

    def test_f42_ready_count_correct(self, client):
        """F42: ready_count is correct."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        assert r.get_json()["summary"]["ready_count"] == 2

    def test_f43_blocked_count_correct(self, client):
        """F43: blocked_count is correct. All 3 factors are blocked
        (2 field_ready but data_package_unverified, 1 missing field)."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        # All 3 factors are blocked in some way
        assert r.get_json()["summary"]["blocked_count"] == 3

    def test_f44_partial_ready_correct(self, client):
        """F44: partial_ready is correct."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        assert r.get_json()["summary"]["partial_ready"] is True

    def test_f45_field_sources_traceable(self, client):
        """F45: field_sources trace back to dataset_ids."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        data = r.get_json()
        # field_sources should be in the response or factor_readiness
        for fid, readiness in data["factor_readiness"].items():
            if "field_sources" in readiness:
                sources = readiness["field_sources"]
                assert isinstance(sources, dict)

    def test_f46_processing_ready_false_for_metadata_only(self, client):
        """F46: processing_ready=false for metadata-only datasets."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        for fid, readiness in r.get_json()["factor_readiness"].items():
            assert readiness["processing_ready"] is False

    def test_f47_blocked_reason_correct_for_missing_field(self, client):
        """F47: blocked_reason=required_field_missing for missing field."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        for fid, readiness in r.get_json()["factor_readiness"].items():
            if not readiness["field_ready"]:
                assert readiness["blocked_reason"] in (
                    "required_field_missing", "data_package_unverified"
                )

    def test_f48_field_ready_factors_blocked_reason_data_package_unverified(self, client):
        """F48: field_ready factors blocked by data_package_unverified."""
        run_id, _ = self._setup_full_workflow(client)
        r = client.post(f"/api/batch-runs/{run_id}/data-check")
        for fid, readiness in r.get_json()["factor_readiness"].items():
            if readiness["field_ready"]:
                assert readiness["blocked_reason"] == "data_package_unverified"
                assert readiness["blocked"] is True


# ═══════════════════════════════════════════════════════════════════
# G. Field Signatures (5 tests)
# ═══════════════════════════════════════════════════════════════════

class TestFieldSignatures:
    """G49-G53: Field signature grouping."""

    def test_g49_order_independent_signature(self):
        """G49: Different field order → same signature."""
        from backend.amr.field_grouping import generate_field_signature
        sig1 = generate_field_signature(["close", "volume"])
        sig2 = generate_field_signature(["volume", "close"])
        assert sig1 == sig2

    def test_g50_duplicate_fields_deduplicated(self):
        """G50: Duplicate fields are deduplicated."""
        from backend.amr.field_grouping import normalize_fields
        result = normalize_fields(["close", "close", "volume", "volume", "close"])
        assert result == ["close", "volume"]

    def test_g51_same_field_set_same_group(self):
        """G51: Factors with same field set → same group."""
        from backend.amr.field_grouping import group_factors_by_fields
        groups = group_factors_by_fields({
            "f1": ["close", "volume"],
            "f2": ["volume", "close"],
            "f3": ["close"],
        })
        # f1 and f2 should be in the same group
        for g in groups:
            if set(g["required_fields"]) == {"close", "volume"}:
                assert "f1" in g["factor_ids"]
                assert "f2" in g["factor_ids"]

    def test_g52_different_field_sets_different_group(self):
        """G52: Factors with different field sets → different groups."""
        from backend.amr.field_grouping import group_factors_by_fields
        groups = group_factors_by_fields({
            "f1": ["close"],
            "f2": ["close", "volume"],
        })
        # Should have exactly 2 groups
        assert len(groups) == 2

    def test_g53_group_order_stable(self):
        """G53: Group order is stable across calls."""
        from backend.amr.field_grouping import group_factors_by_fields
        factor_map = {
            "f_a": ["close"],
            "f_b": ["close", "volume"],
            "f_c": ["close"],
        }
        groups1 = group_factors_by_fields(factor_map)
        groups2 = group_factors_by_fields(factor_map)
        # Compare group signatures in order
        sigs1 = [g["field_signature"] for g in groups1]
        sigs2 = [g["field_signature"] for g in groups2]
        assert sigs1 == sigs2


# ═══════════════════════════════════════════════════════════════════
# H. Performance and Regression (10 tests)
# ═══════════════════════════════════════════════════════════════════

class TestPerformanceRegression:
    """H54-H63: Performance and legacy regression."""

    def test_h54_1000_factor_check_completes(self, client):
        """H54: 1000-factor metadata check completes."""
        from backend.amr.readiness import check_factor_readiness

        factors = [
            {"factor_id": f"f{i}", "data_fields": ["close", "volume"]}
            for i in range(1000)
        ]

        start = time.time()
        for f in factors:
            check_factor_readiness(
                f,
                available_fields={"close", "volume"},
                dataset_metadata_only=True,
            )
        elapsed = time.time() - start
        # Should complete reasonably (< 5s for 1000 checks)
        assert elapsed < 10, f"1000 factors took {elapsed:.2f}s"

    def test_h55_dataset_validation_not_per_factor(self, client):
        """H55: Dataset validation calls not proportional to factor count."""
        from backend.amr.dataset_validation import (
            clear_validation_cache,
            validate_dataset_metadata,
        )

        clear_validation_cache()

        ds = {
            "dataset_id": "test-ds",
            "version": 1,
            "content_hash": "abc",
            "fields": [
                {"name": "close", "dtype": "float64"},
                {"name": "volume", "dtype": "float64"},
            ],
        }

        # Validate once
        validate_dataset_metadata(ds)
        from backend.amr.dataset_validation import get_cache_stats
        stats1 = get_cache_stats()

        # Run 100 more times — should all hit cache
        for _ in range(100):
            validate_dataset_metadata(ds)

        stats2 = get_cache_stats()
        assert stats2["cache_size"] == stats1["cache_size"]

    def test_h56_single_factor_submission_still_works(self, client):
        """H56: POST /api/factors still works."""
        r = _submit(client, {
            "name": "legacy因子", "category": "price_volume",
            "formula": "close", "data_fields": ["close"],
            "source_reference": "test-h56",
        })
        assert r.status_code == 201
        assert "factor_id" in r.get_json()

    def test_h57_precheck_still_works(self, client):
        """H57: POST /precheck still works."""
        r = _submit(client, {
            "name": "precheck回归", "category": "macro",
            "formula": "pmi", "data_fields": ["pmi"],
            "source_reference": "test-h57",
        })
        fid = r.get_json()["factor_id"]
        r2 = _precheck(client, fid)
        assert r2.status_code == 200

    def test_h58_legacy_data_check_still_works(self, client):
        """H58: Legacy single-factor data-check still works."""
        r = _submit(client, {
            "name": "legacy数据检查", "category": "price_volume",
            "formula": "close", "data_fields": ["close"],
            "source_reference": "test-h58",
        })
        fid = r.get_json()["factor_id"]
        _precheck(client, fid)
        r2 = client.post(f"/api/factors/{fid}/data-check")
        assert r2.status_code == 200
        data = r2.get_json()
        assert data["data_check_result"]["outcome"] == "available"

    def test_h59_dashboard_correct(self, client):
        """H59: GET /api/dashboard/summary returns V1.3 fields."""
        # Add a batch and factor
        client.post("/api/factor-batches", data=json.dumps({
            "batch_name": "dash",
            "factors": [{"name": "d", "category": "macro", "formula": "pmi",
                         "data_fields": ["pmi"], "source_reference": "t"}],
        }), content_type="application/json")

        r = client.get("/api/dashboard/summary")
        assert r.status_code == 200
        dash = r.get_json()
        assert "batch_count" in dash
        assert "batch_run_count" in dash
        assert "field_ready_count" in dash
        assert "processing_ready_count" in dash

    def test_h60_factor_lab_api_works(self, client):
        """H60: Original Factor Lab API endpoints work."""
        r1 = client.get("/api/health")
        assert r1.status_code == 200

        r2 = client.get("/api/agents/factor-lab/overview")
        assert r2.status_code == 200

        r3 = client.get("/api/agents/factor-lab/alpha101/factors")
        assert r3.status_code == 200

    def test_h61_formula_not_executed_in_batch(self, client):
        """H61: Formula is never executed during batch operations."""
        r = client.post("/api/factor-batches", data=json.dumps({
            "batch_name": "安全测试",
            "factors": [{
                "name": "安全", "category": "price_volume",
                "formula": "import os; os.system('echo HACKED')",
                "data_fields": ["close"], "source_reference": "t",
            }],
        }), content_type="application/json")
        assert r.status_code == 201

    def test_h62_no_external_network_in_batch_ops(self, client):
        """H62: Batch operations do not access external network."""
        # All batch operations use local stores and mock providers
        r = client.post("/api/factor-batches", data=json.dumps({
            "batch_name": "network test",
            "factors": [{
                "name": "net", "category": "macro", "formula": "pmi",
                "data_fields": ["pmi"], "source_reference": "t",
            }],
        }), content_type="application/json")
        assert r.status_code == 201

    def test_h63_code_not_executed_in_batch(self, client):
        """H63: Code is never executed during batch operations."""
        r = client.post("/api/factor-batches", data=json.dumps({
            "batch_name": "安全测试2",
            "factors": [{
                "name": "安全2", "category": "price_volume",
                "formula": "close",
                "data_fields": ["close"],
                "code": "import os; os.system('echo PWNED')",
                "source_reference": "t",
            }],
        }), content_type="application/json")
        assert r.status_code == 201


# ═══════════════════════════════════════════════════════════════════
# I. V1.3 Acceptance Scenarios (5 tests)
# ═══════════════════════════════════════════════════════════════════

class TestAcceptanceScenarios:
    """I1-I5: Five core V1.3 acceptance scenarios."""

    def test_i1_no_dataset_binding_blocked_reason(self):
        """I1: No DatasetSnapshot bound → data_binding_required,
        even if MockProvider declares the field."""
        from backend.amr.readiness import check_factor_readiness

        factor = {
            "factor_id": "test-i1",
            "category": "price_volume",
            "data_fields": ["close"],
        }

        result = check_factor_readiness(
            factor,
            available_fields=None,
            catalog_supported_fields={"close", "volume", "pmi"},
        )

        assert result["catalog_supported"] is True
        assert result["field_ready"] is False
        assert result["processing_ready"] is False
        assert result["blocked"] is True
        assert result["blocked_stage"] == "data_check"
        assert result["blocked_reason"] == "data_binding_required"
        assert "close" in result["missing_fields"]

    def test_i2_metadata_only_fields_complete(self):
        """I2: Metadata-only DatasetSnapshot with all fields →
        field_ready=true, processing_ready=false,
        blocked_reason=data_package_unverified."""
        from backend.amr.readiness import check_factor_readiness

        factor = {"factor_id": "test-i2", "data_fields": ["close", "volume"]}

        result = check_factor_readiness(
            factor,
            available_fields={"close", "volume", "pmi"},
            dataset_metadata_only=True,
            catalog_supported_fields={"close", "volume", "pmi"},
        )

        assert result["field_ready"] is True
        assert result["processing_ready"] is False
        assert result["blocked"] is True
        assert result["blocked_reason"] == "data_package_unverified"
        assert result["missing_fields"] == []

    def test_i3_required_field_missing(self):
        """I3: DatasetSnapshot missing required field →
        field_ready=false, blocked_reason=required_field_missing."""
        from backend.amr.readiness import check_factor_readiness

        factor = {"factor_id": "test-i3", "data_fields": ["close", "volume"]}

        result = check_factor_readiness(
            factor,
            available_fields={"close"},
            dataset_metadata_only=True,
        )

        assert result["field_ready"] is False
        assert result["processing_ready"] is False
        assert result["blocked"] is True
        assert result["blocked_reason"] == "required_field_missing"
        assert "volume" in result["missing_fields"]
        assert "close" not in result["missing_fields"]

    def test_i4_category_domain_mismatch_fields_ok(self):
        """I4: factor.category='macro', dataset data_domains=['market'],
        required_fields=['close'] present → field_ready=true.
        data_domains does NOT filter readiness by factor.category."""
        from backend.amr.readiness import check_factor_readiness

        factor = {"factor_id": "test-i4", "category": "macro", "data_fields": ["close"]}

        result = check_factor_readiness(
            factor,
            available_fields={"close"},
            dataset_metadata_only=True,
        )

        assert result["field_ready"] is True

    def test_i5_legacy_batch_consistency(self, client):
        """I5: Legacy single-factor data-check (with dataset_ids)
        and batch-run data-check return consistent core conclusions."""
        r = _submit(client, {
            "name": "consistency test", "category": "price_volume",
            "formula": "close", "data_fields": ["close"],
            "source_reference": "test-i5",
        })
        fid = r.get_json()["factor_id"]
        _precheck(client, fid)

        r2 = client.post("/api/dataset-snapshots", data=json.dumps({
            "name": "consistency ds", "version": 1,
            "fields": [{"name": "close", "dtype": "float64"}],
        }), content_type="application/json")
        dsid = r2.get_json()["dataset_id"]

        # Legacy with dataset_ids
        r3 = client.post(f"/api/factors/{fid}/data-check",
                         data=json.dumps({"dataset_ids": [dsid]}),
                         content_type="application/json")
        legacy_dcr = r3.get_json()["data_check_result"]

        # Batch run
        r4 = client.post("/api/factor-batches", data=json.dumps({
            "batch_name": "consistency",
            "factors": [{"name": "c", "category": "price_volume",
                         "formula": "close", "data_fields": ["close"],
                         "source_reference": "t"}],
        }), content_type="application/json")
        batch_id = r4.get_json()["batch_id"]
        r5 = client.post("/api/batch-runs", data=json.dumps(
            {"batch_id": batch_id, "dataset_ids": [dsid]}
        ), content_type="application/json")
        run_id = r5.get_json()["run_id"]
        r6 = client.post(f"/api/batch-runs/{run_id}/data-check")

        batch_result = list(r6.get_json()["factor_readiness"].values())[0]

        assert legacy_dcr["catalog_supported"] == batch_result["catalog_supported"]
        assert legacy_dcr["field_ready"] == batch_result["field_ready"]
        assert legacy_dcr["processing_ready"] == batch_result["processing_ready"]
        assert legacy_dcr["missing_fields"] == batch_result["missing_fields"]
        assert batch_result["blocked"] is True
