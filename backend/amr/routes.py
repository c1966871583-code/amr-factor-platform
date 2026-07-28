"""
AMR factor platform REST API — Flask Blueprint (V1.3).

Registered into the existing Flask app in ``backend/factor_lab_api.py``.
All routes use the ``/api/`` prefix.

V1.3 Changes:
  - FactorBatch bulk submission: POST /api/factor-batches
  - DatasetSnapshot registration: POST /api/dataset-snapshots
  - BatchRun creation and data-check: POST /api/batch-runs
  - Legacy data-check revised to use unified readiness service
  - Dashboard updated with batch/field_ready/processing_ready stats
  - Factor classification ONLY applies to factors, NOT datasets
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from flask import Blueprint, jsonify, request

from .constants import (
    DEFAULT_PAGE,
    DEFAULT_PAGE_SIZE,
    ERROR_BATCH_NOT_FOUND,
    ERROR_DATA_CATALOG_READ_FAILED,
    ERROR_DATA_CHECK_FAILED,
    ERROR_DATASET_NOT_FOUND,
    ERROR_FACTOR_NOT_FOUND,
    ERROR_FACTOR_NOT_PROCESSABLE,
    ERROR_INTERNAL_ERROR,
    ERROR_INVALID_BATCH_DATA,
    ERROR_INVALID_CATEGORY,
    ERROR_INVALID_FIELD_TYPE,
    ERROR_INVALID_JSON,
    ERROR_INVALID_PAGINATION,
    ERROR_INVALID_QUERY_PARAMETER,
    ERROR_INVALID_STATUS,
    ERROR_MISSING_FIELD,
    ERROR_PRECHECK_FAILED,
    ERROR_PRECHECK_REQUIRED,
    ERROR_RUN_NOT_FOUND,
    ERROR_STORE_READ_FAILED,
    ERROR_STORE_WRITE_FAILED,
    ERROR_VALUE_CHECK_ALREADY_FINALIZED,
    ERROR_VALUE_CHECK_FAILED,
    MAX_PAGE_SIZE,
    VALID_CATEGORIES,
    VALID_STATUSES,
)
from .data_catalog import CatalogError, query_catalog
from .data_check import can_run_data_check, run_data_check
from .deduplication import run_precheck
from .numeric_deduplication_service import (
    ValueCheckServiceError,
    execute_prepared_value_check,
    is_final_value_check,
    persisted_request_fingerprint,
    prepare_value_check,
)
from .provider_registry import ProviderRegistry
from .store import (
    apply_data_check_result,
    apply_precheck_result,
    apply_value_check_failure,
    apply_value_check_result,
    clear_store,
    create_factor,
    get_factor,
    get_summary,
    list_factors,
    read_raw_store,
    set_data_checking_status,
    set_deduplicating_status,
    set_value_checking_status,
)
from .validation import ValidationError, validate_submission
from .batch_service import (  # V1.3
    create_run,
    register_dataset,
    run_data_check_for_run,
    run_legacy_data_check,
    submit_batch,
    validate_dataset,
)
from .batch_store import get_batch, list_batches  # V1.3
from .batch_run import get_batch_run, list_batch_runs  # V1.3
from .dataset_snapshot import get_dataset_snapshot, list_dataset_snapshots  # V1.3

amr_bp = Blueprint("amr", __name__)

# ── Global registry (lazy-init) ─────────────────────────────
_registry: ProviderRegistry | None = None


def get_registry() -> ProviderRegistry:
    """Get or create the global provider registry."""
    global _registry
    if _registry is None:
        _registry = _build_default_registry()
    return _registry


def _build_default_registry() -> ProviderRegistry:
    """Build the default registry with DevelopmentMockProvider."""
    from .providers.mock_provider import DevelopmentMockProvider

    reg = ProviderRegistry()
    reg.register(DevelopmentMockProvider())
    return reg


def reset_registry() -> None:
    """Reset the global registry (for testing)."""
    global _registry
    _registry = None


def set_registry(registry: ProviderRegistry) -> None:
    """Override the global registry (for testing)."""
    global _registry
    _registry = registry


def _error_response(code: str, message: str, details: dict | None = None, http_status: int = 400):
    """Build a unified error response."""
    resp = jsonify({
        "error": {
            "code": code,
            "message": message,
            "details": details or {},
        }
    })
    resp.status_code = http_status
    return resp


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ═══════════════════════════════════════════════════════════════════
# 1. Health check
# ═══════════════════════════════════════════════════════════════════

@amr_bp.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "ok",
        "service": "amr-factor-platform",
        "version": "1.3.0",
        "timestamp": _now_iso(),
    }), 200


# ═══════════════════════════════════════════════════════════════════
# 2. Submit factor
# ═══════════════════════════════════════════════════════════════════

@amr_bp.route("/api/factors", methods=["POST"])
def submit_factor():
    # Parse JSON
    payload = request.get_json(silent=True)
    if payload is None:
        return _error_response(
            ERROR_INVALID_JSON,
            "请求体不是合法的 JSON",
            http_status=400,
        )

    try:
        data = validate_submission(payload)
    except ValidationError as exc:
        return _error_response(exc.code, exc.message, exc.details, http_status=400)

    try:
        factor = create_factor(data)
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "保存因子时发生内部错误",
            http_status=500,
        )

    return jsonify(factor), 201


# ═══════════════════════════════════════════════════════════════════
# 3. List factors
# ═══════════════════════════════════════════════════════════════════

@amr_bp.route("/api/factors", methods=["GET"])
def list_factors_route():
    # ── category filter ──────────────────────────────────────
    category = request.args.get("category")
    if category and category not in VALID_CATEGORIES:
        return _error_response(
            ERROR_INVALID_CATEGORY,
            "category 仅支持 price_volume、financial、macro",
            {
                "received": category,
                "allowed_values": sorted(VALID_CATEGORIES),
            },
            http_status=400,
        )

    # ── status filter ────────────────────────────────────────
    status = request.args.get("status")
    if status and status not in VALID_STATUSES:
        return _error_response(
            ERROR_INVALID_STATUS,
            f"status 值不合法: {status}",
            {
                "received": status,
                "allowed_values": sorted(VALID_STATUSES),
            },
            http_status=400,
        )

    # ── pagination ───────────────────────────────────────────
    try:
        page = int(request.args.get("page", DEFAULT_PAGE))
        page_size = int(request.args.get("page_size", DEFAULT_PAGE_SIZE))
    except (TypeError, ValueError):
        return _error_response(
            ERROR_INVALID_PAGINATION,
            "page 和 page_size 必须为整数",
            http_status=400,
        )

    if page < 1:
        return _error_response(
            ERROR_INVALID_PAGINATION,
            "page 必须 >= 1",
            {"received": page},
            http_status=400,
        )
    if page_size < 1 or page_size > MAX_PAGE_SIZE:
        return _error_response(
            ERROR_INVALID_PAGINATION,
            f"page_size 必须在 1 到 {MAX_PAGE_SIZE} 之间",
            {"received": page_size, "max": MAX_PAGE_SIZE},
            http_status=400,
        )

    try:
        result = list_factors(category=category or None, status=status or None,
                              page=page, page_size=page_size)
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "查询因子列表时发生内部错误",
            http_status=500,
        )

    return jsonify(result), 200


# ═══════════════════════════════════════════════════════════════════
# 4. Factor detail
# ═══════════════════════════════════════════════════════════════════

@amr_bp.route("/api/factors/<factor_id>", methods=["GET"])
def factor_detail(factor_id: str):
    # Validate UUID format
    try:
        uuid.UUID(factor_id)
    except (ValueError, AttributeError):
        return _error_response(
            ERROR_INVALID_FIELD_TYPE,
            "factor_id 格式非法，必须为 UUID v4",
            {"received": factor_id},
            http_status=400,
        )

    try:
        factor = get_factor(factor_id)
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "查询因子时发生内部错误",
            http_status=500,
        )

    if factor is None:
        return _error_response(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            {},
            http_status=404,
        )

    return jsonify(factor), 200


# ═══════════════════════════════════════════════════════════════════
# 5. Precheck deduplication
# ═══════════════════════════════════════════════════════════════════


@amr_bp.route("/api/factors/<factor_id>/precheck", methods=["POST"])
def trigger_precheck(factor_id: str):
    """Run precheck deduplication for a factor."""
    # Validate UUID format
    try:
        uuid.UUID(factor_id)
    except (ValueError, AttributeError):
        return _error_response(
            ERROR_INVALID_FIELD_TYPE,
            "factor_id 格式非法，必须为 UUID v4",
            {"received": factor_id},
            http_status=400,
        )

    try:
        factor = get_factor(factor_id)
    except Exception as exc:
        return _error_response(
            ERROR_STORE_READ_FAILED,
            "读取因子存储时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    if factor is None:
        return _error_response(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            {},
            http_status=404,
        )

    if is_final_value_check(factor.get("value_check_result")):
        return _error_response(
            ERROR_VALUE_CHECK_ALREADY_FINALIZED,
            "数值去重已完成，不得重新执行定义级预检",
            http_status=409,
        )

    try:
        factor = set_deduplicating_status(factor_id)
    except Exception as exc:
        return _error_response(
            ERROR_STORE_WRITE_FAILED,
            "更新因子状态时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    if factor is None:
        return _error_response(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            {},
            http_status=404,
        )

    try:
        store = read_raw_store()
        dedup_result = run_precheck(factor, store)
    except Exception as exc:
        try:
            apply_precheck_result(factor_id, {
                "precheck": {
                    "outcome": "failed",
                    "method_version": "precheck_v1",
                    "formula_hash": "",
                    "code_hash": None,
                    "formula_hash_match": False,
                    "code_hash_match": False,
                    "source_match": False,
                    "matched_factor_id": None,
                    "matched_factor_name": None,
                    "match_reasons": [],
                    "completed_at": _now_iso(),
                    "error": str(exc),
                },
                "value_check": {"outcome": "not_run"},
            })
        except Exception:
            pass
        return _error_response(
            ERROR_PRECHECK_FAILED,
            "执行预去重时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    try:
        updated = apply_precheck_result(factor_id, dedup_result)
    except Exception as exc:
        return _error_response(
            ERROR_STORE_WRITE_FAILED,
            "保存预去重结果时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    if updated is None:
        return _error_response(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            {},
            http_status=404,
        )

    return jsonify(updated), 200


# ═══════════════════════════════════════════════════════════════════
# 6. Numeric value deduplication
# ═══════════════════════════════════════════════════════════════════


@amr_bp.route("/api/factors/<factor_id>/value-check", methods=["POST"])
def trigger_value_check(factor_id: str):
    """Run P0-5 numeric factor-value deduplication for a factor."""
    try:
        uuid.UUID(factor_id)
    except (ValueError, AttributeError):
        return _error_response(
            ERROR_INVALID_FIELD_TYPE,
            "factor_id 格式非法，必须为 UUID v4",
            {"received": factor_id},
            http_status=400,
        )

    payload = request.get_json(silent=True)
    if payload is None:
        return _error_response(
            ERROR_INVALID_JSON,
            "请求体不是合法的 JSON",
            http_status=400,
        )

    try:
        store = read_raw_store()
    except Exception as exc:
        return _error_response(
            ERROR_STORE_READ_FAILED,
            "读取因子存储时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    factor = store.get(factor_id)
    if factor is None:
        return _error_response(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            http_status=404,
        )

    try:
        prepared = prepare_value_check(factor_id, payload, store)
    except ValueCheckServiceError as exc:
        return _error_response(
            exc.code,
            exc.message,
            exc.details,
            http_status=exc.http_status,
        )
    except Exception as exc:
        return _error_response(
            ERROR_VALUE_CHECK_FAILED,
            "准备数值去重输入时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    existing_result = factor.get("value_check_result")
    existing_fingerprint = persisted_request_fingerprint(existing_result)
    if existing_fingerprint == prepared.request_fingerprint:
        return jsonify(factor), 200
    if is_final_value_check(existing_result):
        return _error_response(
            ERROR_VALUE_CHECK_ALREADY_FINALIZED,
            "数值去重已完成；不同输入不得覆盖既有结果",
            {
                "existing_request_fingerprint": existing_fingerprint,
                "received_request_fingerprint": prepared.request_fingerprint,
            },
            http_status=409,
        )

    try:
        checking = set_value_checking_status(factor_id)
    except Exception as exc:
        return _error_response(
            ERROR_STORE_WRITE_FAILED,
            "更新数值去重状态时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )
    if checking is None:
        return _error_response(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            http_status=404,
        )

    try:
        value_check_result = execute_prepared_value_check(prepared)
    except Exception as exc:
        try:
            apply_value_check_failure(
                factor_id, ERROR_VALUE_CHECK_FAILED, str(exc)
            )
        except Exception:
            pass
        return _error_response(
            ERROR_VALUE_CHECK_FAILED,
            "执行数值去重时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    try:
        updated = apply_value_check_result(factor_id, value_check_result)
    except Exception as exc:
        try:
            apply_value_check_failure(
                factor_id, ERROR_STORE_WRITE_FAILED, str(exc)
            )
        except Exception:
            pass
        return _error_response(
            ERROR_STORE_WRITE_FAILED,
            "保存数值去重结果时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )
    if updated is None:
        return _error_response(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            http_status=404,
        )
    return jsonify(updated), 200


# ═══════════════════════════════════════════════════════════════════
# 7. Dashboard summary
# ═══════════════════════════════════════════════════════════════════

@amr_bp.route("/api/dashboard/summary", methods=["GET"])
def dashboard_summary():
    try:
        summary = get_summary()
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "获取总览统计时发生内部错误",
            http_status=500,
        )
    return jsonify(summary), 200


# ═══════════════════════════════════════════════════════════════════
# 7. Data check — provider-based field availability check (V1.2)
# ═══════════════════════════════════════════════════════════════════


@amr_bp.route("/api/factors/<factor_id>/data-check", methods=["POST"])
def trigger_data_check(factor_id: str):
    """Run provider-based data availability check for a factor (V1.2)."""
    # Validate UUID format
    try:
        uuid.UUID(factor_id)
    except (ValueError, AttributeError):
        return _error_response(
            ERROR_INVALID_FIELD_TYPE,
            "factor_id 格式非法，必须为 UUID v4",
            {"received": factor_id},
            http_status=400,
        )

    # ── Load factor ──────────────────────────────────────────
    try:
        factor = get_factor(factor_id)
    except Exception as exc:
        return _error_response(
            ERROR_STORE_READ_FAILED,
            "读取因子存储时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    if factor is None:
        return _error_response(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            {},
            http_status=404,
        )

    # ── Precondition check ───────────────────────────────────
    allowed, err_code, err_msg = can_run_data_check(factor)
    if not allowed:
        http_status = 409 if err_code in (
            ERROR_PRECHECK_REQUIRED, ERROR_FACTOR_NOT_PROCESSABLE
        ) else 400
        return _error_response(err_code, err_msg, http_status=http_status)

    # ── Set status to data_checking ──────────────────────────
    try:
        factor = set_data_checking_status(factor_id)
    except Exception as exc:
        return _error_response(
            ERROR_STORE_WRITE_FAILED,
            "更新因子状态时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    if factor is None:
        return _error_response(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            {},
            http_status=404,
        )

    # ── Run data check (V1.3: unified readiness service) ────
    try:
        # Parse optional dataset_ids from request body
        request_payload = request.get_json(silent=True) or {}
        dataset_ids = request_payload.get("dataset_ids")
        if dataset_ids is not None and not isinstance(dataset_ids, list):
            dataset_ids = None

        if dataset_ids:
            # Use unified V1.3 service with DatasetSnapshot binding
            check_result = run_legacy_data_check(
                factor_id,
                dataset_ids=dataset_ids,
                registry=get_registry(),
            )
        else:
            # Use catalog-only check (backward compat)
            check_result = run_data_check(factor, registry=get_registry())
    except Exception as exc:
        return _error_response(
            ERROR_DATA_CHECK_FAILED,
            "执行数据检查时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    # ── Apply result ────────────────────────────────────────
    try:
        updated = apply_data_check_result(factor_id, check_result)
    except Exception as exc:
        return _error_response(
            ERROR_STORE_WRITE_FAILED,
            "保存数据检查结果时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    if updated is None:
        return _error_response(
            ERROR_FACTOR_NOT_FOUND,
            f"因子不存在: {factor_id}",
            {},
            http_status=404,
        )

    return jsonify(updated), 200


# ═══════════════════════════════════════════════════════════════════
# 8. Data catalog query (V1.2 — provider-registry based)
# ═══════════════════════════════════════════════════════════════════


@amr_bp.route("/api/data-catalog", methods=["GET"])
def data_catalog_query():
    """Query the AMR data field catalog (V1.2 — built from providers)."""
    category = request.args.get("category")
    available_str = request.args.get("available")
    provider_id = request.args.get("provider_id")

    # Validate category
    if category is not None and category not in VALID_CATEGORIES:
        return _error_response(
            ERROR_INVALID_CATEGORY,
            "category 仅支持 price_volume、financial、macro",
            {
                "received": category,
                "allowed_values": sorted(VALID_CATEGORIES),
            },
            http_status=400,
        )

    # Validate available
    available: bool | None = None
    if available_str is not None:
        if available_str.lower() == "true":
            available = True
        elif available_str.lower() == "false":
            available = False
        else:
            return _error_response(
                ERROR_INVALID_QUERY_PARAMETER,
                "available 参数仅支持 true 或 false",
                {"received": available_str},
                http_status=400,
            )

    try:
        registry = get_registry()

        # If provider_id specified, use that provider's catalog
        if provider_id is not None:
            provider = registry.get_provider(provider_id)
            if provider is None:
                return _error_response(
                    ERROR_INVALID_QUERY_PARAMETER,
                    f"Provider 不存在: {provider_id}",
                    http_status=400,
                )
            # Build single-provider catalog
            temp_reg = ProviderRegistry()
            temp_reg.register(provider)
            catalog = temp_reg.build_catalog()
        else:
            catalog = registry.build_catalog()

        # Apply filters
        if category is not None or available is not None or provider_id is not None:
            result = _apply_catalog_filters(catalog, category=category,
                                            available=available)
        else:
            result = catalog

    except CatalogError as exc:
        return _error_response(
            ERROR_DATA_CATALOG_READ_FAILED,
            str(exc),
            {"detail": str(exc)},
            http_status=500,
        )
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "查询数据目录时发生内部错误",
            http_status=500,
        )

    return jsonify(result), 200


def _apply_catalog_filters(
    catalog: dict,
    category: str | None = None,
    available: bool | None = None,
) -> dict:
    """Apply filters to a catalog dict (client-side filtering)."""
    fields = catalog.get("fields", [])

    if category is not None:
        fields = [f for f in fields if category in f.get("categories", [])]

    if available is not None:
        fields = [f for f in fields if f.get("available") == available]

    result = dict(catalog)
    result["fields"] = fields
    result["total"] = len(fields)
    return result


# ═══════════════════════════════════════════════════════════════════
# 9. Data providers listing (V1.2 new endpoint)
# ═══════════════════════════════════════════════════════════════════


@amr_bp.route("/api/data-providers", methods=["GET"])
def data_providers_list():
    """List all registered data providers with summary info."""
    try:
        registry = get_registry()
        providers = registry.list_providers()
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "获取数据提供器列表时发生内部错误",
            http_status=500,
        )
    return jsonify({
        "providers": providers,
        "total": len(providers),
    }), 200


# ═══════════════════════════════════════════════════════════════════
# 10. FactorBatch — bulk submission (V1.3)
# ═══════════════════════════════════════════════════════════════════


@amr_bp.route("/api/factor-batches", methods=["POST"])
def submit_factor_batch():
    """Submit a batch of factors (V1.3)."""
    payload = request.get_json(silent=True)
    if payload is None:
        return _error_response(
            ERROR_INVALID_JSON,
            "请求体不是合法的 JSON",
            http_status=400,
        )

    try:
        result = submit_batch(payload)
    except ValidationError as exc:
        return _error_response(exc.code, exc.message, exc.details, http_status=400)
    except Exception as exc:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "批量提交时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    http_status = 201 if result["status"] != "failed" else 200
    return jsonify(result), http_status


@amr_bp.route("/api/factor-batches", methods=["GET"])
def list_factor_batches():
    """List all factor batches with pagination (V1.3)."""
    try:
        page = int(request.args.get("page", DEFAULT_PAGE))
        page_size = int(request.args.get("page_size", DEFAULT_PAGE_SIZE))
    except (TypeError, ValueError):
        return _error_response(
            ERROR_INVALID_PAGINATION,
            "page 和 page_size 必须为整数",
            http_status=400,
        )
    if page < 1 or page_size < 1 or page_size > MAX_PAGE_SIZE:
        return _error_response(
            ERROR_INVALID_PAGINATION,
            f"分页参数非法 (page={page}, page_size={page_size})",
            http_status=400,
        )

    try:
        result = list_batches(page=page, page_size=page_size)
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "查询批次列表时发生内部错误",
            http_status=500,
        )
    return jsonify(result), 200


@amr_bp.route("/api/factor-batches/<batch_id>", methods=["GET"])
def factor_batch_detail(batch_id: str):
    """Get a factor batch detail (V1.3)."""
    try:
        uuid.UUID(batch_id)
    except (ValueError, AttributeError):
        return _error_response(
            ERROR_INVALID_FIELD_TYPE,
            "batch_id 格式非法",
            http_status=400,
        )

    try:
        batch = get_batch(batch_id)
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "查询批次时发生内部错误",
            http_status=500,
        )

    if batch is None:
        return _error_response(
            ERROR_BATCH_NOT_FOUND,
            f"批次不存在: {batch_id}",
            http_status=404,
        )

    # Enrich with factor list
    try:
        all_factors = read_raw_store()
        factor_ids = batch.get("factor_ids", [])
        factors = [all_factors[fid] for fid in factor_ids if fid in all_factors]
    except Exception:
        factors = []

    result = dict(batch)
    result["factors"] = factors
    result["processing_blocked_count"] = sum(
        1 for f in factors if f.get("processing_blocked") is True
    )
    return jsonify(result), 200


# ═══════════════════════════════════════════════════════════════════
# 11. DatasetSnapshot — metadata registration (V1.3)
# ═══════════════════════════════════════════════════════════════════


@amr_bp.route("/api/dataset-snapshots", methods=["POST"])
def register_dataset_snapshot():
    """Register a new DatasetSnapshot (metadata only) (V1.3)."""
    payload = request.get_json(silent=True)
    if payload is None:
        return _error_response(
            ERROR_INVALID_JSON,
            "请求体不是合法的 JSON",
            http_status=400,
        )

    try:
        ds = register_dataset(payload)
    except ValidationError as exc:
        return _error_response(exc.code, exc.message, exc.details, http_status=400)
    except Exception as exc:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "注册数据集时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    return jsonify(ds), 201


@amr_bp.route("/api/dataset-snapshots", methods=["GET"])
def list_dataset_snapshots_route():
    """List all dataset snapshots with pagination (V1.3)."""
    try:
        page = int(request.args.get("page", DEFAULT_PAGE))
        page_size = int(request.args.get("page_size", DEFAULT_PAGE_SIZE))
    except (TypeError, ValueError):
        return _error_response(
            ERROR_INVALID_PAGINATION,
            "page 和 page_size 必须为整数",
            http_status=400,
        )
    if page < 1 or page_size < 1 or page_size > MAX_PAGE_SIZE:
        return _error_response(
            ERROR_INVALID_PAGINATION,
            f"分页参数非法 (page={page}, page_size={page_size})",
            http_status=400,
        )

    try:
        result = list_dataset_snapshots(page=page, page_size=page_size)
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "查询数据集列表时发生内部错误",
            http_status=500,
        )
    return jsonify(result), 200


@amr_bp.route("/api/dataset-snapshots/<dataset_id>", methods=["GET"])
def dataset_snapshot_detail(dataset_id: str):
    """Get a dataset snapshot detail (V1.3)."""
    try:
        uuid.UUID(dataset_id)
    except (ValueError, AttributeError):
        return _error_response(
            ERROR_INVALID_FIELD_TYPE,
            "dataset_id 格式非法",
            http_status=400,
        )

    try:
        ds = get_dataset_snapshot(dataset_id)
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "查询数据集时发生内部错误",
            http_status=500,
        )

    if ds is None:
        return _error_response(
            ERROR_DATASET_NOT_FOUND,
            f"数据集不存在: {dataset_id}",
            http_status=404,
        )

    return jsonify(ds), 200


@amr_bp.route("/api/dataset-snapshots/<dataset_id>/validate", methods=["POST"])
def validate_dataset_snapshot(dataset_id: str):
    """Validate a DatasetSnapshot's metadata/schema (V1.3)."""
    try:
        uuid.UUID(dataset_id)
    except (ValueError, AttributeError):
        return _error_response(
            ERROR_INVALID_FIELD_TYPE,
            "dataset_id 格式非法",
            http_status=400,
        )

    try:
        result = validate_dataset(dataset_id)
    except ValidationError as exc:
        return _error_response(
            exc.code, exc.message, http_status=404 if exc.code == "DATASET_NOT_FOUND" else 400,
        )
    except Exception as exc:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "验证数据集时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    return jsonify(result), 200


# ═══════════════════════════════════════════════════════════════════
# 12. BatchRun — batch execution (V1.3)
# ═══════════════════════════════════════════════════════════════════


@amr_bp.route("/api/batch-runs", methods=["POST"])
def create_batch_run_route():
    """Create a new BatchRun (V1.3)."""
    payload = request.get_json(silent=True)
    if payload is None:
        return _error_response(
            ERROR_INVALID_JSON,
            "请求体不是合法的 JSON",
            http_status=400,
        )

    batch_id = payload.get("batch_id", "")
    dataset_ids = payload.get("dataset_ids", [])

    # Validate dataset_ids
    if not isinstance(dataset_ids, list) or len(dataset_ids) == 0:
        return _error_response(
            ERROR_INVALID_BATCH_DATA,
            "dataset_ids 必须为非空数组",
            http_status=400,
        )
    if len(dataset_ids) != len(set(dataset_ids)):
        return _error_response(
            ERROR_INVALID_BATCH_DATA,
            "dataset_ids 包含重复项",
            http_status=400,
        )

    try:
        run = create_run(batch_id, dataset_ids)
    except ValidationError as exc:
        http_status = 404 if exc.code in ("BATCH_NOT_FOUND", "DATASET_NOT_FOUND") else 400
        return _error_response(exc.code, exc.message, http_status=http_status)
    except Exception as exc:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "创建批量运行时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    return jsonify(run), 201


@amr_bp.route("/api/batch-runs", methods=["GET"])
def list_batch_runs_route():
    """List all batch runs with pagination (V1.3)."""
    try:
        page = int(request.args.get("page", DEFAULT_PAGE))
        page_size = int(request.args.get("page_size", DEFAULT_PAGE_SIZE))
    except (TypeError, ValueError):
        return _error_response(
            ERROR_INVALID_PAGINATION,
            "page 和 page_size 必须为整数",
            http_status=400,
        )
    if page < 1 or page_size < 1 or page_size > MAX_PAGE_SIZE:
        return _error_response(
            ERROR_INVALID_PAGINATION,
            f"分页参数非法 (page={page}, page_size={page_size})",
            http_status=400,
        )

    try:
        result = list_batch_runs(page=page, page_size=page_size)
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "查询批量运行列表时发生内部错误",
            http_status=500,
        )
    return jsonify(result), 200


@amr_bp.route("/api/batch-runs/<run_id>", methods=["GET"])
def batch_run_detail(run_id: str):
    """Get a BatchRun detail (V1.3)."""
    try:
        uuid.UUID(run_id)
    except (ValueError, AttributeError):
        return _error_response(
            ERROR_INVALID_FIELD_TYPE,
            "run_id 格式非法",
            http_status=400,
        )

    try:
        run = get_batch_run(run_id)
    except Exception:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "查询批量运行时发生内部错误",
            http_status=500,
        )

    if run is None:
        return _error_response(
            ERROR_RUN_NOT_FOUND,
            f"批量运行不存在: {run_id}",
            http_status=404,
        )

    return jsonify(run), 200


@amr_bp.route("/api/batch-runs/<run_id>/data-check", methods=["POST"])
def batch_run_data_check(run_id: str):
    """Execute batch data-check for a BatchRun (V1.3)."""
    try:
        uuid.UUID(run_id)
    except (ValueError, AttributeError):
        return _error_response(
            ERROR_INVALID_FIELD_TYPE,
            "run_id 格式非法",
            http_status=400,
        )

    try:
        result = run_data_check_for_run(run_id)
    except ValidationError as exc:
        http_status = 404 if exc.code in ("RUN_NOT_FOUND", "BATCH_NOT_FOUND", "DATASET_NOT_FOUND") else 400
        return _error_response(exc.code, exc.message, http_status=http_status)
    except Exception as exc:
        return _error_response(
            ERROR_INTERNAL_ERROR,
            "执行批量数据检查时发生内部错误",
            {"detail": str(exc)},
            http_status=500,
        )

    return jsonify(result), 200
