"""
Dataset validation — metadata/schema-level validation + cache (V1.3).

This module validates DatasetSnapshot metadata only — no real file
reading, no NaN/Inf checks, no data loading.  Results are cached using
a deterministic cache key based on dataset_id + version + content_hash.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .store import _now_iso

# ── In-memory cache ──────────────────────────────────────────────
_validation_cache: dict[str, dict[str, Any]] = {}


def _build_cache_key(dataset: dict[str, Any]) -> str:
    """Build a deterministic cache key from dataset metadata."""
    raw = json.dumps({
        "dataset_id": dataset.get("dataset_id", ""),
        "version": dataset.get("version", 1),
        "content_hash": dataset.get("content_hash", ""),
        "fields": [
            {"name": f.get("name", ""), "dtype": f.get("dtype", "")}
            for f in (dataset.get("fields") or [])
        ],
    }, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_dataset_metadata(
    dataset: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Validate a DatasetSnapshot's metadata/schema.

    Parameters
    ----------
    dataset : dict
        Full DatasetSnapshot record.
    force : bool
        If True, bypass the cache and re-execute validation.

    Returns
    -------
    dict with keys: schema_valid, available_fields, warnings, cached,
    validated_at, cache_key, validation_scope.
    """
    cache_key = _build_cache_key(dataset)

    if not force and cache_key in _validation_cache:
        cached = dict(_validation_cache[cache_key])
        cached["cached"] = True
        return cached

    result = _run_metadata_validation(dataset)
    result["cache_key"] = cache_key
    result["cached"] = False
    _validation_cache[cache_key] = dict(result)
    return result


def _run_metadata_validation(dataset: dict[str, Any]) -> dict[str, Any]:
    """Core metadata validation logic."""
    warnings: list[str] = []
    available_fields: list[str] = []
    schema_valid = True

    fields = dataset.get("fields", [])

    # 1. Check fields list
    if not fields:
        schema_valid = False
        warnings.append("fields 为空")
    else:
        seen_names: set[str] = set()
        for f in fields:
            name = f.get("name", "")
            if not name:
                schema_valid = False
                warnings.append("存在字段名为空的记录")
            elif name in seen_names:
                schema_valid = False
                warnings.append(f"字段名重复: '{name}'")
            else:
                seen_names.add(name)
                available_fields.append(name)

    # 2. Check data_verified vs supports_load consistency
    data_verified = dataset.get("data_verified", False)
    supports_load = dataset.get("supports_load", False)
    data_classification = dataset.get("data_classification", "")

    if data_classification in ("synthetic_test_data", "mock_catalog_only") and data_verified:
        schema_valid = False
        warnings.append(f"{data_classification} 数据集不应声明 data_verified=true")

    if not supports_load and data_verified:
        warnings.append("data_verified=true 但 supports_load=false — 声明不一致")

    # 3. Version check
    version = dataset.get("version", 0)
    if not isinstance(version, int) or version < 1:
        schema_valid = False
        warnings.append(f"version 非法: {version}")

    return {
        "validation_scope": "metadata_only",
        "schema_valid": schema_valid,
        "available_fields": available_fields,
        "warnings": warnings,
        "validated_at": _now_iso(),
        "total_fields": len(fields),
    }


def get_cache_stats() -> dict[str, Any]:
    """Return cache statistics for testing/monitoring."""
    return {
        "cache_size": len(_validation_cache),
        "cache_keys": list(_validation_cache.keys()),
    }


def clear_validation_cache() -> None:
    """Clear the validation cache (for testing)."""
    _validation_cache.clear()
