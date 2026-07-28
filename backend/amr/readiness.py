"""
Unified readiness service (V1.3).

Provides a single readiness-check service used by both:
  - POST /api/batch-runs/{run_id}/data-check  (batch)
  - POST /api/factors/{factor_id}/data-check  (legacy)

Three distinct readiness layers:
  1. catalog_supported — field declared in a Provider's catalog
  2. field_ready       — field present in bound DatasetSnapshot
  3. processing_ready  — real data loaded, coverage + quality verified

Current platform: only catalog_supported and metadata-level field_ready
are possible.  processing_ready is ALWAYS false.
"""

from __future__ import annotations

from typing import Any

from .constants import (
    BLOCKED_REASON_DATA_BINDING_REQUIRED,
    BLOCKED_REASON_DATA_PACKAGE_UNVERIFIED,
    BLOCKED_REASON_DATA_UNAVAILABLE,
    BLOCKED_REASON_REQUIRED_FIELD_MISSING,
    BLOCKED_STAGE_DATA_CHECK,
    STATUS_CLASSIFIED,
)
from .store import _now_iso


def check_factor_readiness(
    factor: dict[str, Any],
    available_fields: set[str] | None = None,
    dataset_metadata_only: bool = True,
    catalog_supported_fields: set[str] | None = None,
) -> dict[str, Any]:
    """Check a single factor's readiness against available data.

    Parameters
    ----------
    factor : dict
        Full factor record. Must have ``data_fields``.
    available_fields : set or None
        Fields available in the bound DatasetSnapshot(s).
        If None, no dataset is bound → data_binding_required.
    dataset_metadata_only : bool
        True if the dataset is metadata_only (no real data loaded).
    catalog_supported_fields : set or None
        Fields supported by the Provider catalog (for catalog_supported check).

    Returns
    -------
    dict with keys: catalog_supported, field_ready, processing_ready,
    missing_fields, blocked, blocked_stage, blocked_reason, required_fields.
    """
    required_fields = set(
        f.strip().lower() for f in (factor.get("data_fields") or [])
    )

    # ── Catalog support check ──────────────────────────────────
    if catalog_supported_fields is not None:
        catalog_missing = required_fields - catalog_supported_fields
    else:
        catalog_missing = set()

    # ── Field readiness check ──────────────────────────────────
    if available_fields is None:
        # No dataset bound
        missing = list(required_fields)
        return {
            "catalog_supported": len(catalog_missing) == 0,
            "field_ready": False,
            "processing_ready": False,
            "missing_fields": missing,
            "blocked": True,
            "blocked_stage": BLOCKED_STAGE_DATA_CHECK,
            "blocked_reason": BLOCKED_REASON_DATA_BINDING_REQUIRED,
            "required_fields": sorted(required_fields),
        }

    field_missing = required_fields - available_fields
    field_ready = len(field_missing) == 0

    # ── Determine processing_ready ─────────────────────────────
    processing_ready = False  # Always false in current platform

    # Determine blocked state
    if not field_ready:
        blocked = True
        blocked_reason = BLOCKED_REASON_REQUIRED_FIELD_MISSING
    elif dataset_metadata_only:
        blocked = True
        blocked_reason = BLOCKED_REASON_DATA_PACKAGE_UNVERIFIED
    else:
        blocked = False
        blocked_reason = None

    return {
        "catalog_supported": len(catalog_missing) == 0,
        "field_ready": field_ready,
        "processing_ready": processing_ready,
        "missing_fields": sorted(field_missing),
        "blocked": blocked,
        "blocked_stage": BLOCKED_STAGE_DATA_CHECK if blocked else None,
        "blocked_reason": blocked_reason,
        "required_fields": sorted(required_fields),
    }


def run_batch_readiness_check(
    batch: dict[str, Any],
    factors: list[dict[str, Any]],
    dataset_snapshots: list[dict[str, Any]],
    catalog_supported_fields: set[str] | None = None,
) -> dict[str, Any]:
    """Run readiness check for all factors in a batch against bound datasets.

    Parameters
    ----------
    batch : dict
        FactorBatch record.
    factors : list[dict]
        Factor records in the batch.
    dataset_snapshots : list[dict]
        Bound DatasetSnapshot records.
    catalog_supported_fields : set or None
        Fields from ProviderRegistry catalog (for catalog_supported).

    Returns
    -------
    dict with factor_readiness, field_groups, summary.
    """
    # 1. Merge available fields from all datasets
    available_fields: set[str] = set()
    dataset_metadata_only = True
    field_sources: dict[str, list[str]] = {}

    for ds in dataset_snapshots:
        ds_fields = ds.get("fields", [])
        for f in ds_fields:
            fname = f.get("name", "")
            if fname:
                available_fields.add(fname)
                if fname not in field_sources:
                    field_sources[fname] = []
                field_sources[fname].append(ds["dataset_id"])
        if ds.get("supports_load") is True:
            dataset_metadata_only = False

    # 2. Check each factor
    factor_readiness: dict[str, Any] = {}
    factor_field_map: dict[str, dict[str, Any]] = {}

    for factor in factors:
        fid = factor["factor_id"]
        result = check_factor_readiness(
            factor,
            available_fields=available_fields if dataset_snapshots else None,
            dataset_metadata_only=dataset_metadata_only,
            catalog_supported_fields=catalog_supported_fields,
        )
        result["field_sources"] = {
            f: field_sources.get(f, []) for f in result["required_fields"]
        }
        factor_readiness[fid] = result
        factor_field_map[fid] = factor.get("data_fields", [])

    # 3. Compute field groups
    from .field_grouping import group_factors_by_fields
    field_groups = group_factors_by_fields(factor_field_map)

    # 4. Summary
    total = len(factors)
    ready_count = sum(1 for r in factor_readiness.values() if r["field_ready"])
    blocked_count = sum(1 for r in factor_readiness.values() if r["blocked"])
    by_blocked_reason: dict[str, int] = {}
    for r in factor_readiness.values():
        if r["blocked_reason"]:
            by_blocked_reason[r["blocked_reason"]] = (
                by_blocked_reason.get(r["blocked_reason"], 0) + 1
            )

    partial_ready = ready_count > 0 and blocked_count > 0

    return {
        "factor_readiness": factor_readiness,
        "field_groups": field_groups,
        "field_sources": field_sources,
        "available_fields": sorted(available_fields),
        "summary": {
            "total_factors": total,
            "ready_count": ready_count,
            "blocked_count": blocked_count,
            "by_blocked_reason": by_blocked_reason,
            "partial_ready": partial_ready,
        },
    }
