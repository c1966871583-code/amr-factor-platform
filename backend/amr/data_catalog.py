"""
AMR data catalog — local data field directory.

Reads ``runtime/amr_mvp/data_catalog.json``.  Provides field lookup,
normalisation, validation, and query helpers.

Check scope: **catalog_only** — this module only answers "is this field
registered in the catalog?"  It does NOT connect to live data sources.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .store import _get_store_dir

# ── Field normalisation ───────────────────────────────────────────

_NORMALIZE_RE = re.compile(r"[^a-z0-9_]+")
_COLLAPSE_UNDERSCORES = re.compile(r"_+")

VALID_FIELD_CATEGORIES = frozenset({"price_volume", "financial", "macro"})


def normalize_field_name(name: str) -> str:
    """Normalize a field name for matching.

    1. Strip leading/trailing whitespace.
    2. Lowercase.
    3. Replace spaces with underscores.
    4. Collapse consecutive underscores.
    5. Keep only letters, digits, and underscores.

    >>> normalize_field_name(" Close ")
    'close'
    >>> normalize_field_name("operating  Cash_Flow")
    'operating_cash_flow'
    """
    s = name.strip().lower()
    s = s.replace(" ", "_")
    s = _NORMALIZE_RE.sub("_", s)
    s = _COLLAPSE_UNDERSCORES.sub("_", s)
    return s.strip("_")


# ── Path helpers (overridable for tests) ──────────────────────────

_catalog_path_override: Path | None = None


def _get_catalog_path() -> Path:
    """Return the data catalog file path. Tests can override."""
    if _catalog_path_override is not None:
        return _catalog_path_override
    return _get_store_dir() / "data_catalog.json"


def set_catalog_path(path: Path) -> None:
    """Override the catalog path (for testing)."""
    global _catalog_path_override
    _catalog_path_override = path


# ── Catalog read ──────────────────────────────────────────────────


class CatalogError(Exception):
    """Raised when the catalog is missing, corrupt, or structurally invalid."""

    def __init__(self, message: str, code: str = "DATA_CATALOG_READ_FAILED") -> None:
        self.code = code
        super().__init__(message)


def read_catalog() -> dict[str, Any]:
    """Read and validate the data catalog from disk.

    Returns the full catalog dict.  Raises ``CatalogError`` if the
    file is missing, unreadable, or structurally invalid.
    """
    path = _get_catalog_path()

    if not path.exists():
        raise CatalogError(
            f"数据目录文件不存在: {path}",
            "DATA_CATALOG_READ_FAILED",
        )

    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise CatalogError(
            f"数据目录 JSON 损坏: {path}. 详情: {exc}",
            "DATA_CATALOG_READ_FAILED",
        ) from exc
    except OSError as exc:
        raise CatalogError(
            f"无法读取数据目录文件: {path}. 详情: {exc}",
            "DATA_CATALOG_READ_FAILED",
        ) from exc

    if not isinstance(data, dict):
        raise CatalogError(
            f"数据目录根必须为 JSON 对象: {path}",
            "DATA_CATALOG_READ_FAILED",
        )

    # Validate structure
    _validate_catalog_structure(data, path)

    return data


def _validate_catalog_structure(data: dict[str, Any], path: Path) -> None:
    """Validate the catalog structure, raising CatalogError on failure."""
    fields = data.get("fields")
    if not isinstance(fields, list):
        raise CatalogError(
            f"数据目录 fields 必须为数组: {path}",
            "DATA_CATALOG_READ_FAILED",
        )

    seen_names: set[str] = set()
    for i, field in enumerate(fields):
        if not isinstance(field, dict):
            raise CatalogError(
                f"数据目录 fields[{i}] 必须为对象: {path}",
                "DATA_CATALOG_READ_FAILED",
            )

        name = field.get("name")
        if not isinstance(name, str) or not name.strip():
            raise CatalogError(
                f"数据目录 fields[{i}].name 必须为非空字符串: {path}",
                "DATA_CATALOG_READ_FAILED",
            )

        normalized = normalize_field_name(name)
        if normalized in seen_names:
            raise CatalogError(
                f"数据目录存在重复字段记录: '{name}' (规范化为 '{normalized}'): {path}",
                "DATA_CATALOG_READ_FAILED",
            )
        seen_names.add(normalized)

        categories = field.get("categories")
        if not isinstance(categories, list) or len(categories) == 0:
            raise CatalogError(
                f"数据目录 fields[{i}].categories 必须为非空数组: {path}",
                "DATA_CATALOG_READ_FAILED",
            )
        for cat in categories:
            if cat not in VALID_FIELD_CATEGORIES:
                raise CatalogError(
                    f"数据目录 fields[{i}].categories 包含非法值 '{cat}': {path}",
                    "DATA_CATALOG_READ_FAILED",
                )

        available = field.get("available")
        if not isinstance(available, bool):
            raise CatalogError(
                f"数据目录 fields[{i}].available 必须为布尔值: {path}",
                "DATA_CATALOG_READ_FAILED",
            )

        if "source_id" not in field:
            raise CatalogError(
                f"数据目录 fields[{i}] 缺少 source_id: {path}",
                "DATA_CATALOG_READ_FAILED",
            )


# ── Field lookup ──────────────────────────────────────────────────


def _build_field_index(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build a normalized-name → field-record index from the catalog."""
    index: dict[str, dict[str, Any]] = {}
    for field in catalog.get("fields", []):
        norm = normalize_field_name(field["name"])
        index[norm] = field
    return index


def lookup_fields(
    required_fields: list[str],
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Look up required fields in the catalog.

    Returns a dict with:
      - required_fields: normalized list
      - available_fields: fields found and available=True
      - missing_fields: fields not found in catalog
      - unavailable_fields: fields found but available=False
      - field_details: per-field lookup result
      - warnings: list of warning strings
    """
    if catalog is None:
        catalog = read_catalog()

    index = _build_field_index(catalog)
    catalog_version = catalog.get("catalog_version", 1)
    check_scope = catalog.get("check_scope", "catalog_only")

    normalized_required: list[str] = []
    available_fields: list[str] = []
    missing_fields: list[str] = []
    unavailable_fields: list[str] = []
    field_details: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    for raw_field in required_fields:
        norm = normalize_field_name(raw_field)
        normalized_required.append(norm)

        field_record = index.get(norm)

        if field_record is None:
            missing_fields.append(raw_field)
            field_details[raw_field] = {
                "found": False,
                "available": False,
                "categories": [],
                "frequencies": [],
                "source_id": "",
            }
            continue

        field_available = field_record.get("available", False)
        field_categories = field_record.get("categories", [])
        field_freqs = field_record.get("frequencies", [])
        field_source = field_record.get("source_id", "")

        detail = {
            "found": True,
            "available": field_available,
            "categories": field_categories,
            "frequencies": field_freqs,
            "source_id": field_source,
        }
        field_details[raw_field] = detail

        if not field_available:
            unavailable_fields.append(raw_field)
        else:
            available_fields.append(raw_field)

    return {
        "required_fields": normalized_required,
        "available_fields": available_fields,
        "missing_fields": missing_fields,
        "unavailable_fields": unavailable_fields,
        "field_details": field_details,
        "warnings": warnings,
        "catalog_version": catalog_version,
        "check_scope": check_scope,
    }


def query_catalog(
    catalog: dict[str, Any] | None = None,
    category: str | None = None,
    available: bool | None = None,
) -> dict[str, Any]:
    """Query the catalog with optional filters.

    Returns a dict with:
      - catalog_version
      - check_scope
      - fields: filtered list
      - total: filtered count
    """
    if catalog is None:
        catalog = read_catalog()

    fields = catalog.get("fields", [])

    if category is not None:
        if category not in VALID_FIELD_CATEGORIES:
            raise ValueError(f"INVALID_CATEGORY: {category}")
        fields = [f for f in fields if category in f.get("categories", [])]

    if available is not None:
        fields = [f for f in fields if f.get("available") == available]

    return {
        "catalog_version": catalog.get("catalog_version", 1),
        "check_scope": catalog.get("check_scope", "catalog_only"),
        "updated_at": catalog.get("updated_at", ""),
        "fields": fields,
        "total": len(fields),
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
