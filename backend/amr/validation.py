"""
AMR factor validation module — validates submission fields per V1.1 contract.
"""

from __future__ import annotations

from typing import Any

from .constants import (
    ERROR_INVALID_CATEGORY,
    ERROR_INVALID_FIELD_TYPE,
    ERROR_MISSING_FIELD,
    OPTIONAL_FIELD_DEFAULTS,
    REQUIRED_FIELDS,
    VALID_CATEGORIES,
)


class ValidationError(Exception):
    """Raised when factor submission validation fails."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(message)


def validate_submission(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate submission payload and return sanitised data.

    Raises ValidationError on invalid input.
    """
    if not isinstance(payload, dict):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "请求体必须为 JSON 对象",
            {"received_type": type(payload).__name__},
        )

    # ── 1. Check required fields ──────────────────────────────────
    _check_required_fields(payload)

    # ── 2. Build sanitised dict ───────────────────────────────────
    data: dict[str, Any] = {}

    # Required fields
    data["name"] = _validate_nonempty_string(payload["name"], "name")
    data["formula"] = _validate_nonempty_string(payload["formula"], "formula")

    # category — validate
    category = payload["category"]
    if not isinstance(category, str) or not category:
        raise ValidationError(
            ERROR_INVALID_CATEGORY,
            "category 仅支持 price_volume、financial、macro",
            {
                "received": repr(category),
                "allowed_values": sorted(VALID_CATEGORIES),
            },
        )
    if category not in VALID_CATEGORIES:
        raise ValidationError(
            ERROR_INVALID_CATEGORY,
            "category 仅支持 price_volume、financial、macro",
            {
                "received": category,
                "allowed_values": sorted(VALID_CATEGORIES),
            },
        )
    data["category"] = category

    # data_fields — validate
    data_fields = payload["data_fields"]
    if not isinstance(data_fields, list):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "data_fields 必须为非空字符串数组",
            {"field": "data_fields", "received_type": type(data_fields).__name__},
        )
    if len(data_fields) == 0:
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "data_fields 必须至少包含一个元素",
            {"field": "data_fields", "received": data_fields},
        )
    for i, item in enumerate(data_fields):
        if not isinstance(item, str):
            raise ValidationError(
                ERROR_INVALID_FIELD_TYPE,
                f"data_fields[{i}] 必须为字符串",
                {
                    "field": f"data_fields[{i}]",
                    "received_type": type(item).__name__,
                },
            )
        if not item.strip():
            raise ValidationError(
                ERROR_INVALID_FIELD_TYPE,
                f"data_fields[{i}] 不得为空字符串",
                {"field": f"data_fields[{i}]", "received": item},
            )
    data["data_fields"] = [s.strip() for s in data_fields]

    # ── 3. Optional fields ────────────────────────────────────────
    for field, default in OPTIONAL_FIELD_DEFAULTS.items():
        if field in payload:
            data[field] = payload[field]
        else:
            data[field] = default

    # Validate optional field types
    if "description" in payload and not isinstance(payload["description"], str):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "description 必须为字符串",
            {"field": "description", "received_type": type(payload["description"]).__name__},
        )
    if "code" in payload and not isinstance(payload["code"], str):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "code 必须为字符串",
            {"field": "code", "received_type": type(payload["code"]).__name__},
        )
    if "source_reference" in payload and not isinstance(payload["source_reference"], str):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "source_reference 必须为字符串",
            {"field": "source_reference", "received_type": type(payload["source_reference"]).__name__},
        )
    if "submitted_by" in payload and not isinstance(payload["submitted_by"], str):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "submitted_by 必须为字符串",
            {"field": "submitted_by", "received_type": type(payload["submitted_by"]).__name__},
        )
    if "frequency" in payload and not isinstance(payload["frequency"], str):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "frequency 必须为字符串",
            {"field": "frequency", "received_type": type(payload["frequency"]).__name__},
        )
    if "universe" in payload and not isinstance(payload["universe"], str):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "universe 必须为字符串",
            {"field": "universe", "received_type": type(payload["universe"]).__name__},
        )
    if "parameters" in payload and not isinstance(payload["parameters"], dict):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "parameters 必须为对象",
            {"field": "parameters", "received_type": type(payload["parameters"]).__name__},
        )
    if "tags" in payload and not isinstance(payload["tags"], list):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            "tags 必须为数组",
            {"field": "tags", "received_type": type(payload["tags"]).__name__},
        )

    return data


def _check_required_fields(payload: dict[str, Any]) -> None:
    """Check that all required fields are present and non-empty."""
    missing = []
    for field in sorted(REQUIRED_FIELDS):
        if field not in payload:
            missing.append(field)
        elif field in ("name", "formula"):
            v = payload[field]
            if isinstance(v, str) and not v.strip():
                missing.append(field)

    if missing:
        raise ValidationError(
            ERROR_MISSING_FIELD,
            f"缺少必填字段: {', '.join(missing)}",
            {"missing_fields": missing},
        )


def _validate_nonempty_string(value: Any, field_name: str) -> str:
    """Validate that value is a non-empty string."""
    if not isinstance(value, str):
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            f"{field_name} 必须为非空字符串",
            {"field": field_name, "received_type": type(value).__name__},
        )
    stripped = value.strip()
    if not stripped:
        raise ValidationError(
            ERROR_INVALID_FIELD_TYPE,
            f"{field_name} 不得为空字符串",
            {"field": field_name, "received": value},
        )
    return stripped
