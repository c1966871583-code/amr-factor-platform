"""
DatasetSnapshot model and store (V1.3).

DatasetSnapshot represents a standard dataset's metadata — it is NOT
a price_volume_dataset, financial_dataset, or macro_dataset.  One dataset
can contain fields from multiple domains.

data_domains are tags/labels only, NOT used to determine factor.category.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from .constants import (
    DATA_CLASSIFICATION_SYNTHETIC,
    DATASET_VALIDATION_NOT_RUN,
    VALID_DATA_CLASSIFICATIONS,
    VALID_DATA_DOMAINS,
    VALID_FIELD_DTYPES,
    VALID_FIELD_FREQUENCIES,
)
from .store import _get_store_dir, _now_iso

_lock = threading.Lock()


def _get_datasets_file() -> Path:
    return _get_store_dir() / "datasets.json"


def _ensure_dataset_store() -> None:
    store_dir = _get_store_dir()
    store_dir.mkdir(parents=True, exist_ok=True)
    dfile = _get_datasets_file()
    if not dfile.exists():
        tmp = dfile.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({}, fh)
        os.replace(tmp, dfile)


def _read_datasets() -> dict[str, Any]:
    _ensure_dataset_store()
    dfile = _get_datasets_file()
    try:
        with open(dfile, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return {}
        return data
    except (json.JSONDecodeError, ValueError):
        return {}


def _write_datasets(data: dict[str, Any]) -> None:
    _get_store_dir().mkdir(parents=True, exist_ok=True)
    dfile = _get_datasets_file()
    tmp = dfile.with_suffix(".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, dfile)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def validate_dataset_payload(payload: dict[str, Any]) -> list[str]:
    """Validate a DatasetSnapshot registration payload.

    Returns a list of error messages (empty = valid).
    """
    errors: list[str] = []

    # Required: name
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("name 必须为非空字符串")

    # version must be int >= 1
    version = payload.get("version", 1)
    if not isinstance(version, int) or version < 1:
        errors.append("version 必须为正整数")

    # fields must be a non-empty list
    fields = payload.get("fields")
    if not isinstance(fields, list) or len(fields) == 0:
        errors.append("fields 必须为非空数组")
    else:
        seen_names: set[str] = set()
        for i, f in enumerate(fields):
            if not isinstance(f, dict):
                errors.append(f"fields[{i}] 必须为对象")
                continue
            fname = f.get("name", "")
            if not isinstance(fname, str) or not fname.strip():
                errors.append(f"fields[{i}].name 必须为非空字符串")
            else:
                if fname in seen_names:
                    errors.append(f"字段名重复: '{fname}'")
                seen_names.add(fname)

            fdtype = f.get("dtype", "")
            if fdtype and fdtype not in VALID_FIELD_DTYPES:
                errors.append(f"fields[{i}].dtype 非法: '{fdtype}'")

            freq = f.get("frequency", "")
            if freq and freq not in VALID_FIELD_FREQUENCIES:
                errors.append(f"fields[{i}].frequency 非法: '{freq}'")

    # data_domains (optional, labels only)
    domains = payload.get("data_domains", [])
    if isinstance(domains, list):
        for d in domains:
            if d not in VALID_DATA_DOMAINS:
                errors.append(f"data_domains 非法值: '{d}'")
    elif domains is not None:
        errors.append("data_domains 必须为数组")

    # data_verified — mock datasets MUST NOT claim verified
    data_verified = payload.get("data_verified", False)
    data_classification = payload.get("data_classification", DATA_CLASSIFICATION_SYNTHETIC)
    if data_classification in ("synthetic_test_data", "mock_catalog_only", "mock_metadata"):
        if data_verified is True:
            errors.append(
                f"data_classification={data_classification} 时 data_verified 不得为 true"
            )

    # supports_load — metadata_only MUST NOT claim supports_load
    supports_load = payload.get("supports_load", False)
    source_type = payload.get("source_type", "metadata_only")
    if source_type == "metadata_only" and supports_load is True:
        errors.append("source_type=metadata_only 时 supports_load 不得为 true")

    # data_classification
    if data_classification not in VALID_DATA_CLASSIFICATIONS and data_classification:
        errors.append(f"data_classification 非法: '{data_classification}'")

    return errors


def create_dataset_snapshot(payload: dict[str, Any]) -> dict[str, Any]:
    """Create a new DatasetSnapshot record."""
    with _lock:
        store = _read_datasets()
        dataset_id = str(uuid.uuid4())
        now = _now_iso()

        # Build field records
        field_records: list[dict[str, Any]] = []
        for f in (payload.get("fields") or []):
            field_records.append({
                "name": f.get("name", ""),
                "dtype": f.get("dtype", "float64"),
                "frequency": f.get("frequency", ""),
                "unit": f.get("unit", ""),
                "metadata": f.get("metadata", {}),
            })

        snapshot = {
            "dataset_id": dataset_id,
            "name": payload.get("name", ""),
            "version": payload.get("version", 1),
            "content_hash": payload.get("content_hash"),
            "data_domains": payload.get("data_domains", []),
            "fields": field_records,
            "time_field": payload.get("time_field", "date"),
            "entity_field": payload.get("entity_field", "symbol"),
            "date_range": {
                "start": payload.get("date_range", {}).get("start"),
                "end": payload.get("date_range", {}).get("end"),
            },
            "row_count": payload.get("row_count"),
            "data_classification": payload.get("data_classification", DATA_CLASSIFICATION_SYNTHETIC),
            "source_type": payload.get("source_type", "metadata_only"),
            "data_verified": payload.get("data_verified", False),
            "supports_load": payload.get("supports_load", False),
            "validation_status": DATASET_VALIDATION_NOT_RUN,
            "validation_result": None,
            "validation_cache_key": None,
            "created_at": now,
            "updated_at": now,
        }
        store[dataset_id] = snapshot
        _write_datasets(store)
        return dict(snapshot)


def get_dataset_snapshot(dataset_id: str) -> dict[str, Any] | None:
    """Get a dataset snapshot by ID."""
    return _read_datasets().get(dataset_id)


def list_dataset_snapshots(
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    """List dataset snapshots with pagination."""
    store = _read_datasets()
    items = list(store.values())
    items.sort(key=lambda d: d.get("created_at", ""), reverse=True)

    total = len(items)
    start = (page - 1) * page_size
    end = start + page_size
    page_items = items[start:end]
    total_pages = max(1, (total + page_size - 1) // page_size) if total > 0 else 0

    return {
        "items": page_items,
        "pagination": {
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
        },
    }


def update_dataset_validation(
    dataset_id: str,
    validation_result: dict[str, Any],
    cache_key: str | None = None,
) -> dict[str, Any] | None:
    """Update the validation result for a dataset snapshot."""
    with _lock:
        store = _read_datasets()
        ds = store.get(dataset_id)
        if ds is None:
            return None
        ds["validation_result"] = validation_result
        ds["validation_status"] = (
            "passed" if validation_result.get("schema_valid", False) else "failed"
        )
        if cache_key is not None:
            ds["validation_cache_key"] = cache_key
        ds["updated_at"] = _now_iso()
        _write_datasets(store)
        return dict(ds)


def clear_dataset_store() -> None:
    """Clear all dataset data (for testing)."""
    with _lock:
        _write_datasets({})
