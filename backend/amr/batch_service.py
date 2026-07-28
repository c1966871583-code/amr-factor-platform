"""
Batch service — orchestrates FactorBatch, DatasetSnapshot, and BatchRun (V1.3).

This is the business logic layer.  Routes call into this service; this
service calls into stores, validation, readiness, and field grouping.
"""

from __future__ import annotations

from typing import Any

from .batch_store import (
    add_factor_to_batch,
    create_batch,
    get_batch,
    list_batches,
    update_batch_status,
)
from .batch_run import (
    create_batch_run,
    get_batch_run,
    list_batch_runs,
    update_batch_run,
)
from .constants import (
    BATCH_STATUS_ACCEPTED,
    BATCH_STATUS_FAILED,
    BATCH_STATUS_PARTIAL_SUCCESS,
    RUN_STATUS_CREATED,
    RUN_STATUS_PARTIAL_READY,
    RUN_STATUS_READY,
    VALID_CATEGORIES,
)
from .dataset_snapshot import (
    create_dataset_snapshot,
    get_dataset_snapshot,
    list_dataset_snapshots,
    validate_dataset_payload,
)
from .dataset_validation import (
    clear_validation_cache,
    validate_dataset_metadata,
)
from .readiness import run_batch_readiness_check
from .store import (
    create_factor,
    get_factor,
    list_factors,
    read_raw_store,
)
from .validation import ValidationError, validate_submission


# ═══════════════════════════════════════════════════════════════════
# Factor Batch operations
# ═══════════════════════════════════════════════════════════════════

def submit_batch(payload: dict[str, Any]) -> dict[str, Any]:
    """Submit a batch of factors.

    Each factor is independently validated and created.
    A single factor failure does NOT roll back the entire batch.
    """
    batch_name = payload.get("batch_name", "")
    description = payload.get("description", "")
    submitted_by = payload.get("submitted_by", "")
    factors_raw = payload.get("factors")

    # Validate factors array
    if not isinstance(factors_raw, list) or len(factors_raw) == 0:
        raise ValidationError(
            "INVALID_BATCH_DATA",
            "factors 必须为非空数组",
            {"received_type": type(factors_raw).__name__ if not isinstance(factors_raw, list)
             else "empty_array"},
        )

    # Create batch
    batch = create_batch({
        "batch_name": batch_name,
        "description": description,
        "submitted_by": submitted_by,
    })

    batch_id = batch["batch_id"]
    factor_results: list[dict[str, Any]] = []
    accepted_count = 0
    rejected_input_count = 0

    for idx, factor_payload in enumerate(factors_raw):
        try:
            # Validate each factor independently
            data = validate_submission(factor_payload)
            factor = create_factor(data, batch_id=batch_id)
            add_factor_to_batch(batch_id, factor["factor_id"], factor["category"])
            accepted_count += 1
            factor_results.append({
                "index": idx,
                "accepted": True,
                "factor_id": factor["factor_id"],
                "name": factor["name"],
                "category": factor["category"],
            })
        except ValidationError as exc:
            rejected_input_count += 1
            factor_results.append({
                "index": idx,
                "accepted": False,
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                },
            })
        except Exception as exc:
            rejected_input_count += 1
            factor_results.append({
                "index": idx,
                "accepted": False,
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": f"保存时发生内部错误: {exc}",
                },
            })

    # Determine batch status
    if rejected_input_count == 0 and accepted_count > 0:
        status = BATCH_STATUS_ACCEPTED
    elif accepted_count > 0:
        status = BATCH_STATUS_PARTIAL_SUCCESS
    else:
        status = BATCH_STATUS_FAILED

    update_batch_status(batch_id, status)

    # Re-read batch for correct summary
    updated_batch = get_batch(batch_id)

    return {
        "batch_id": batch_id,
        "batch_name": batch_name,
        "total_submitted": len(factors_raw),
        "accepted_count": accepted_count,
        "rejected_input_count": rejected_input_count,
        "factor_results": factor_results,
        "by_category": updated_batch.get("summary", {}).get("by_category", {}) if updated_batch else {},
        "status": status,
    }


# ═══════════════════════════════════════════════════════════════════
# Dataset Snapshot operations
# ═══════════════════════════════════════════════════════════════════

def register_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    """Register a new DatasetSnapshot (metadata only)."""
    errors = validate_dataset_payload(payload)
    if errors:
        raise ValidationError(
            "INVALID_DATASET_DATA",
            "; ".join(errors),
            {"errors": errors},
        )
    return create_dataset_snapshot(payload)


def validate_dataset(dataset_id: str, force: bool = False) -> dict[str, Any]:
    """Run metadata validation on a DatasetSnapshot."""
    ds = get_dataset_snapshot(dataset_id)
    if ds is None:
        raise ValidationError(
            "DATASET_NOT_FOUND",
            f"数据集不存在: {dataset_id}",
        )
    result = validate_dataset_metadata(ds, force=force)
    return result


# ═══════════════════════════════════════════════════════════════════
# Batch Run operations
# ═══════════════════════════════════════════════════════════════════

def create_run(batch_id: str, dataset_ids: list[str]) -> dict[str, Any]:
    """Create a new BatchRun.

    Validates that batch and datasets exist, factors are present.
    """
    # Check batch exists
    batch = get_batch(batch_id)
    if batch is None:
        raise ValidationError(
            "BATCH_NOT_FOUND",
            f"批次不存在: {batch_id}",
        )

    # Check datasets exist
    for dsid in dataset_ids:
        ds = get_dataset_snapshot(dsid)
        if ds is None:
            raise ValidationError(
                "DATASET_NOT_FOUND",
                f"数据集不存在: {dsid}",
            )

    # Check batch has factors
    if batch.get("factor_count", 0) == 0:
        raise ValidationError(
            "INVALID_BATCH_DATA",
            "批次中没有有效因子",
        )

    return create_batch_run(batch_id, dataset_ids)


def run_data_check_for_run(run_id: str) -> dict[str, Any]:
    """Execute batch data-check for a BatchRun.

    1. Load BatchRun, FactorBatch, factors
    2. Validate each DatasetSnapshot once (with cache)
    3. Aggregate available_fields
    4. Check each factor's field readiness
    5. Group factors by field signature
    6. Update BatchRun with results
    """
    run = get_batch_run(run_id)
    if run is None:
        raise ValidationError("RUN_NOT_FOUND", f"运行不存在: {run_id}")

    batch = get_batch(run["batch_id"])
    if batch is None:
        raise ValidationError("BATCH_NOT_FOUND", f"批次不存在: {run['batch_id']}")

    # Get all valid factors from the batch
    all_factors_raw = read_raw_store()
    factors = []
    for fid in batch.get("factor_ids", []):
        f = all_factors_raw.get(fid)
        if f and f.get("status") not in ("rejected", "failed"):
            factors.append(f)

    # Validate each dataset snapshot once (with cache)
    dataset_snapshots = []
    dataset_validation_refs = []
    for dsid in run["dataset_ids"]:
        ds = get_dataset_snapshot(dsid)
        if ds is None:
            raise ValidationError("DATASET_NOT_FOUND", f"数据集不存在: {dsid}")

        val_result = validate_dataset_metadata(ds, force=False)
        dataset_snapshots.append(ds)
        dataset_validation_refs.append({
            "dataset_id": dsid,
            "cached": val_result["cached"],
            "schema_valid": val_result["schema_valid"],
        })

    # Run readiness check
    result = run_batch_readiness_check(
        batch=batch,
        factors=factors,
        dataset_snapshots=dataset_snapshots,
    )

    # Determine overall run status
    summary = result["summary"]
    if summary["partial_ready"]:
        run_status = RUN_STATUS_PARTIAL_READY
    elif summary["ready_count"] == summary["total_factors"]:
        run_status = RUN_STATUS_READY
    else:
        run_status = "blocked"

    # Update the run
    updates = {
        "status": run_status,
        "dataset_validation_refs": dataset_validation_refs,
        "factor_readiness": result["factor_readiness"],
        "field_groups": result["field_groups"],
        "summary": {
            "total_factors": summary["total_factors"],
            "ready_count": summary["ready_count"],
            "blocked_count": summary["blocked_count"],
            "by_blocked_reason": summary["by_blocked_reason"],
            "partial_ready": summary["partial_ready"],
        },
    }
    updated_run = update_batch_run(run_id, updates)

    return {
        "run": updated_run,
        "available_fields": result["available_fields"],
        "field_groups": result["field_groups"],
        "factor_readiness": result["factor_readiness"],
        "summary": updates["summary"],
    }


# ═══════════════════════════════════════════════════════════════════
# Legacy single-factor data check (V1.3 compat adapter)
# ═══════════════════════════════════════════════════════════════════

def run_legacy_data_check(
    factor_id: str,
    dataset_ids: list[str] | None = None,
    registry: Any = None,
) -> dict[str, Any]:
    """Legacy single-factor data check.

    If dataset_ids are provided, delegates to DatasetSnapshot readiness.
    Otherwise, returns catalog_only result.
    """
    factor = get_factor(factor_id)
    if factor is None:
        raise ValidationError("FACTOR_NOT_FOUND", f"因子不存在: {factor_id}")

    from .readiness import check_factor_readiness

    # Build catalog_supported_fields from registry
    catalog_supported_fields: set[str] | None = None
    if registry is not None:
        catalog = registry.build_catalog()
        catalog_supported_fields = {
            f["name"] for f in catalog.get("fields", [])
        }

    if dataset_ids:
        # Load datasets and validate
        dataset_snapshots = []
        for dsid in dataset_ids:
            ds = get_dataset_snapshot(dsid)
            if ds is None:
                raise ValidationError("DATASET_NOT_FOUND", f"数据集不存在: {dsid}")
            validate_dataset_metadata(ds)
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

        result = check_factor_readiness(
            factor,
            available_fields=available_fields,
            dataset_metadata_only=ds_metadata_only,
            catalog_supported_fields=catalog_supported_fields,
        )
    else:
        # No dataset bound → catalog_only
        result = check_factor_readiness(
            factor,
            available_fields=None,
            catalog_supported_fields=catalog_supported_fields,
        )

    # Build the legacy-compatible data_check_result
    required_fields = factor.get("data_fields", [])
    missing_fields = result.get("missing_fields", [])
    outcome = "available" if result["field_ready"] else "unavailable"

    status_transition = {
        "status": "classified",
        "failed_stage": None,
        "rejection_reason": None,
        "error": None,
        "processing_blocked": result["blocked"],
        "blocked_stage": result["blocked_stage"],
        "blocked_reason": result["blocked_reason"],
    }

    return {
        "data_check_result": {
            "outcome": outcome,
            "check_scope": "unified_v1_3",
            "catalog_supported": result["catalog_supported"],
            "data_verified": False,
            "connection_verified": False,
            "coverage_verified": False,
            "quality_verified": False,
            "processing_ready": result["processing_ready"],
            "field_ready": result["field_ready"],
            "required_fields": required_fields,
            "supported_fields": [f for f in required_fields if f not in missing_fields],
            "missing_fields": missing_fields,
            "field_details": {},
            "blocked_reason": result["blocked_reason"],
        },
        "status_transition": status_transition,
    }
