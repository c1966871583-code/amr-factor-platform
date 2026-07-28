"""
AMR data checking — provider-based + DatasetSnapshot readiness (V1.3).

This module now delegates core readiness logic to the unified
``readiness`` service and provides backward-compatible wrappers.

Check scope: **catalog_only** for provider-only checks; **unified_v1_3**
when DatasetSnapshots are involved.

IMPORTANT (V1.3 semantics):
  - catalog_supported ≠ field_ready ≠ processing_ready
  - No DatasetSnapshot bound → blocked_reason=data_binding_required
  - Field not in dataset → blocked_reason=required_field_missing
  - Metadata-only dataset → blocked_reason=data_package_unverified
  - ``rejected + unsupported_data`` is NO LONGER issued.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .constants import (
    BLOCKED_REASON_DATA_BINDING_REQUIRED,
    BLOCKED_REASON_DATA_PACKAGE_UNVERIFIED,
    BLOCKED_REASON_DATA_UNAVAILABLE,
    BLOCKED_REASON_REQUIRED_FIELD_MISSING,
    BLOCKED_REASON_SYSTEM_ERROR,
    BLOCKED_STAGE_DATA_CHECK,
    STATUS_CLASSIFIED,
    STATUS_DATA_CHECKING,
    STATUS_FAILED,
)
from .provider_registry import ProviderRegistry
from .readiness import check_factor_readiness


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_data_check(
    factor: dict[str, Any],
    registry: ProviderRegistry | None = None,
    dataset_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Execute data availability check for a factor (V1.3).

    Parameters
    ----------
    factor : dict
        Full factor record. Must have a non-empty ``data_fields`` list.
    registry : ProviderRegistry or None
        Provider registry for catalog-level check.
    dataset_ids : list[str] or None
        Optional DatasetSnapshot IDs for field-level readiness.

    Returns
    -------
    dict — data_check_result + status_transition info.

    V1.3 outcome rules:
      - If no dataset_ids: catalog_only check.
        - catalog_supported from providers, field_ready=false, processing_ready=false
        - blocked_reason=data_binding_required
      - If dataset_ids provided: delegates to DatasetSnapshot readiness.
        - field_ready based on actual dataset fields
        - processing_ready always false for metadata_only
    """
    required_fields = factor.get("data_fields", [])
    if not isinstance(required_fields, list) or not required_fields:
        raise ValueError("factor must have a non-empty data_fields list")

    if registry is None:
        registry = _get_default_registry()

    try:
        return _run_check_v1_3(factor, required_fields, registry, dataset_ids)
    except Exception as exc:
        return _build_failed_result(required_fields, str(exc))


def _get_default_registry() -> ProviderRegistry:
    """Lazy-init a default registry with DevelopmentMockProvider."""
    from .providers.mock_provider import DevelopmentMockProvider

    reg = ProviderRegistry()
    reg.register(DevelopmentMockProvider())
    return reg


def _run_check_v1_3(
    factor: dict[str, Any],
    required_fields: list[str],
    registry: ProviderRegistry,
    dataset_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Core V1.3 check logic — delegates to unified readiness."""
    catalog = registry.build_catalog()
    catalog_supported_fields = {
        f["name"] for f in catalog.get("fields", [])
    }

    if dataset_ids:
        # ── Dataset-bound path (V1.3) ──────────────────────
        from .dataset_snapshot import get_dataset_snapshot

        dataset_snapshots = []
        for dsid in dataset_ids:
            ds = get_dataset_snapshot(dsid)
            if ds is not None:
                dataset_snapshots.append(ds)

        # Merge available fields
        available_fields: set[str] = set()
        ds_metadata_only = True
        for ds in dataset_snapshots:
            for f in ds.get("fields", []):
                if f.get("name"):
                    available_fields.add(f.get("name"))
            if ds.get("supports_load"):
                ds_metadata_only = False

        readiness = check_factor_readiness(
            factor,
            available_fields=available_fields,
            dataset_metadata_only=ds_metadata_only,
            catalog_supported_fields=catalog_supported_fields,
        )
    else:
        # ── Catalog-only path (legacy V1.2 compat) ──────────
        # No DatasetSnapshot bound: use provider catalog for field availability.
        # This is the catalog_only mode: catalog_supported tells us if fields exist.
        missing_in_catalog = set(
            f.strip().lower() for f in required_fields
        ) - catalog_supported_fields

        readiness = {
            "catalog_supported": len(missing_in_catalog) == 0,
            "field_ready": False,  # No dataset bound
            "processing_ready": False,
            "missing_fields": sorted(missing_in_catalog),
            "blocked": len(missing_in_catalog) > 0,
            "blocked_stage": BLOCKED_STAGE_DATA_CHECK if missing_in_catalog else None,
            "blocked_reason": BLOCKED_REASON_DATA_UNAVAILABLE if missing_in_catalog else None,
        }

    # Build per-field details
    field_details: dict[str, dict[str, Any]] = {}
    supported_fields: list[str] = []
    missing_fields: list[str] = []
    warnings: list[str] = []

    for raw_field in required_fields:
        norm = raw_field.strip().lower()
        in_catalog = norm in catalog_supported_fields
        if in_catalog:
            supported_fields.append(raw_field)
        else:
            missing_fields.append(raw_field)
        field_details[raw_field] = {
            "found": in_catalog,
            "catalog_supported": in_catalog,
            "data_verified": False,
            "connection_verified": False,
            "supports_load": False,
            "provider_count": 1 if in_catalog else 0,
        }

    # Outcome: catalog-only mode uses catalog_supported; dataset mode uses field_ready
    if dataset_ids:
        outcome = "available" if readiness["field_ready"] else "unavailable"
    else:
        outcome = "available" if readiness["catalog_supported"] else "unavailable"

    status_transition = {
        "status": STATUS_CLASSIFIED,
        "failed_stage": None,
        "rejection_reason": None,
        "error": None,
        "processing_blocked": readiness["blocked"],
        "blocked_stage": readiness["blocked_stage"],
        "blocked_reason": readiness["blocked_reason"],
    }

    return {
        "data_check_result": {
            "outcome": outcome,
            "check_scope": "unified_v1_3" if dataset_ids else "catalog_only",
            "catalog_version": 2,
            "catalog_supported": readiness["catalog_supported"],
            "field_ready": readiness["field_ready"],
            "processing_ready": readiness["processing_ready"],
            "data_verified": False,
            "connection_verified": False,
            "coverage_verified": False,
            "quality_verified": False,
            "required_fields": required_fields,
            "supported_fields": supported_fields,
            "missing_fields": missing_fields,
            "unavailable_fields": [],
            "field_details": field_details,
            "provider_matches": {},
            "warnings": warnings,
            "completed_at": _now_iso(),
        },
        "status_transition": status_transition,
    }


# Module-level cache for factor category during check
factor_cache: dict[str, str] = {}


def _build_failed_result(
    required_fields: list[str],
    error: str,
) -> dict[str, Any]:
    """Build a failed result for system errors."""
    return {
        "data_check_result": {
            "outcome": "failed",
            "check_scope": "catalog_only",
            "catalog_version": -1,
            "catalog_supported": False,
            "field_ready": False,
            "processing_ready": False,
            "data_verified": False,
            "connection_verified": False,
            "coverage_verified": False,
            "quality_verified": False,
            "required_fields": required_fields,
            "supported_fields": [],
            "missing_fields": required_fields,
            "unavailable_fields": [],
            "field_details": {},
            "provider_matches": {},
            "warnings": [],
            "completed_at": _now_iso(),
            "error": error,
        },
        "status_transition": {
            "status": STATUS_FAILED,
            "failed_stage": "data_check",
            "rejection_reason": None,
            "error": {"code": "DATA_CHECK_FAILED", "message": error},
            "processing_blocked": True,
            "blocked_stage": BLOCKED_STAGE_DATA_CHECK,
            "blocked_reason": BLOCKED_REASON_SYSTEM_ERROR,
        },
    }


# ── Precondition checks (V1.2 — legacy compatible) ────────────────


def can_run_data_check(factor: dict[str, Any] | None) -> tuple[bool, str | None, str | None]:
    """Check whether a factor is eligible for data checking.

    Returns (allowed, error_code, error_message).

    Allowed conditions (V1.3):
      - factor exists
      - precheck result is not None and outcome is not_duplicate
      - status is classified
      - OR status is failed and failed_stage is data_check (retry)
      - OR status is rejected with reason unsupported_data (legacy retry)
      - OR processing_blocked is True (retry after unblock)

    Not allowed:
      - factor not found
      - precheck not run
      - precheck outcome is exact_duplicate
      - status is registered
    """
    if factor is None:
        return False, "FACTOR_NOT_FOUND", "因子不存在"

    precheck = factor.get("precheck_result")
    if precheck is None or precheck.get("outcome") == "pending":
        return (
            False,
            "PRECHECK_REQUIRED",
            "执行数据检查前必须完成初步去重（precheck）",
        )

    precheck_outcome = precheck.get("outcome", "")
    if precheck_outcome == "exact_duplicate":
        return (
            False,
            "FACTOR_NOT_PROCESSABLE",
            "重复因子不得执行数据检查",
        )

    status = factor.get("status", "")
    rejection_reason = factor.get("rejection_reason", "")
    failed_stage = factor.get("failed_stage", "")
    processing_blocked = factor.get("processing_blocked", False)

    # Allowed statuses for data-check (V1.3)
    allowed = (
        status == "classified"
        or (status == "failed" and failed_stage == "data_check")
        or (status == "rejected" and rejection_reason == "unsupported_data")  # legacy
        or (processing_blocked is True)  # blocked factor retry
    )

    if not allowed:
        if status == "registered":
            return (
                False,
                "FACTOR_NOT_PROCESSABLE",
                "已注册因子不得执行数据检查",
            )
        if status == "rejected" and rejection_reason != "unsupported_data":
            return (
                False,
                "FACTOR_NOT_PROCESSABLE",
                f"因子已被拒绝（原因: {rejection_reason}），不得执行数据检查",
            )
        return (
            False,
            "FACTOR_NOT_PROCESSABLE",
            f"因子当前状态 ({status}) 不允许执行数据检查",
        )

    return True, None, None
