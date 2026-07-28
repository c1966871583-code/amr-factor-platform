"""
Field signature grouping (V1.3).

Generates SHA256-based field signatures for grouping factors by their
required fields.  Factors with the same sorted, deduplicated field set
share the same signature, enabling batch data loading strategies.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def normalize_fields(fields: list[str]) -> list[str]:
    """Normalize and deduplicate field names.

    1. Strip whitespace, lowercase.
    2. Deduplicate.
    3. Sort.
    """
    normalized = sorted(set(f.strip().lower() for f in fields if f.strip()))
    return normalized


def generate_field_signature(fields: list[str]) -> str:
    """Generate a SHA256 field signature from a list of field names.

    Signature is deterministic regardless of field order or duplicates.
    """
    normalized = normalize_fields(fields)
    raw = json.dumps(normalized, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def group_factors_by_fields(
    factor_field_map: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Group factors by their required field signatures.

    Parameters
    ----------
    factor_field_map : dict
        Mapping of factor_id → [field_names].

    Returns
    -------
    List of field groups, each with field_signature, required_fields, factor_ids.
    Sorted by field_signature for stability.
    """
    sig_groups: dict[str, dict[str, Any]] = {}

    for factor_id, fields in factor_field_map.items():
        normalized = normalize_fields(fields)
        sig = generate_field_signature(fields)

        if sig not in sig_groups:
            sig_groups[sig] = {
                "field_signature": sig,
                "required_fields": normalized,
                "factor_ids": [],
            }
        sig_groups[sig]["factor_ids"].append(factor_id)

    # Return sorted by signature for deterministic order
    return sorted(sig_groups.values(), key=lambda g: g["field_signature"])
