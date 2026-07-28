"""
AMR precheck deduplication — phase 1 of two-phase dedup.

Compares formula hash, code hash, and source reference against
existing factor records to detect exact duplicates.

Matching strategy (stable & testable):
1.  Compute hashes for the target factor.
2.  Scan all other factors for formula_hash or code_hash matches.
3.  If matched_factor_id refers to a rejected exact_duplicate record,
    follow its chain to the original (non-chained) factor.
4.  Priority tie-break (when multiple matches exist):
    registered > pending_review > classified > (other statuses).
    Within the same priority tier, prefer the earliest created_at.
5.  Source match is only considered together with formula_hash match.
    Source alone never triggers a duplicate conclusion.

Outcomes (precheck_v1):
- ``not_duplicate``  — no match found
- ``exact_duplicate`` — formula or code hash match confirmed
- ``failed``          — system error during precheck (caller sets this)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .constants import (
    REJECTION_REASON_EXACT_DUPLICATE,
    STATUS_CLASSIFIED,
    STATUS_DEDUPLICATING,
    STATUS_REJECTED,
)
from .hashing import code_hash, formula_hash, normalize_source

# Priority order for deduplication match selection.
# Lower index = higher priority.
_MATCH_STATUS_PRIORITY = {
    "registered": 0,
    "pending_review": 1,
    "classified": 2,
}
_MATCH_STATUS_DEFAULT_PRIORITY = 99


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _match_priority(status: str) -> int:
    return _MATCH_STATUS_PRIORITY.get(status, _MATCH_STATUS_DEFAULT_PRIORITY)


def _resolve_original(factor_id: str, store: dict[str, dict]) -> str:
    """Follow the matched_factor_id chain to the original non-chained record.

    If *factor_id* points to a rejected exact_duplicate record, walk its
    ``precheck_result.matched_factor_id`` until we reach a record that is
    NOT an exact_duplicate rejection, or the chain ends.
    """
    seen: set[str] = {factor_id}
    current_id = factor_id
    while True:
        record = store.get(current_id)
        if record is None:
            break
        precheck = record.get("precheck_result") or {}
        if precheck.get("outcome") != "exact_duplicate":
            break
        next_id = precheck.get("matched_factor_id")
        if not next_id or next_id == current_id or next_id in seen:
            break
        seen.add(next_id)
        # If the next record is the original (not a rejected duplicate), stop
        next_record = store.get(next_id)
        if next_record and next_record.get("rejection_reason") != REJECTION_REASON_EXACT_DUPLICATE:
            return next_id
        current_id = next_id
    return factor_id


# ══════════════════════════════════════════════════════════════════


def run_precheck(
    target_factor: dict[str, Any],
    store: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Execute precheck deduplication for *target_factor* against *store*.

    Parameters
    ----------
    target_factor : dict
        The full factor record to check.
    store : dict
        The full factor store (factor_id → record mapping).

    Returns
    -------
    dict — the precheck_result to merge into the factor record.
    """
    factor_id = target_factor["factor_id"]

    # ── Compute hashes ─────────────────────────────────────────
    fh = formula_hash(target_factor.get("formula", ""))
    ch = code_hash(target_factor.get("code", ""))
    src = normalize_source(target_factor.get("source_reference", ""))

    # ── Scan candidates ────────────────────────────────────────
    candidates: list[dict[str, Any]] = []
    for other_id, other in store.items():
        if other_id == factor_id:
            continue
        # Resolve chains: prefer the original factor
        original_id = _resolve_original(other_id, store)
        other = store.get(original_id, other)

        other_fh = formula_hash(other.get("formula", ""))
        other_ch = code_hash(other.get("code", ""))
        other_src = normalize_source(other.get("source_reference", ""))

        reasons: list[str] = []
        matched = False

        # Formula match: always sufficient for exact_duplicate
        if fh == other_fh:
            reasons.append("formula_hash_match")
            matched = True

        # Code match: sufficient if both exist
        if ch is not None and other_ch is not None and ch == other_ch:
            if "code_hash_match" not in reasons:
                reasons.append("code_hash_match")
            matched = True

        # Source match: only with formula
        if matched and src is not None and other_src is not None and src == other_src:
            reasons.append("formula_and_source_match")

        if matched:
            candidates.append({
                "factor_id": original_id,
                "name": other.get("name", ""),
                "status": other.get("status", ""),
                "created_at": other.get("created_at", ""),
                "reasons": reasons,
            })

    # ── No matches ─────────────────────────────────────────────
    if not candidates:
        return {
            "precheck": {
                "outcome": "not_duplicate",
                "method_version": "precheck_v1",
                "formula_hash": fh,
                "code_hash": ch,
                "formula_hash_match": False,
                "code_hash_match": False,
                "source_match": False,
                "matched_factor_id": None,
                "matched_factor_name": None,
                "match_reasons": [],
                "completed_at": _now_iso(),
            },
            "value_check": {"outcome": "not_run"},
        }

    # ── Select best match ──────────────────────────────────────
    # Sort by: (priority ASC, created_at ASC for deterministic tie-break)
    candidates.sort(key=lambda c: (
        _match_priority(c["status"]),
        c["created_at"],
    ))
    best = candidates[0]

    has_formula_match = "formula_hash_match" in best["reasons"]
    has_code_match = "code_hash_match" in best["reasons"]
    has_source_match = "formula_and_source_match" in best["reasons"]

    return {
        "precheck": {
            "outcome": "exact_duplicate",
            "method_version": "precheck_v1",
            "formula_hash": fh,
            "code_hash": ch,
            "formula_hash_match": has_formula_match,
            "code_hash_match": has_code_match,
            "source_match": has_source_match,
            "matched_factor_id": best["factor_id"],
            "matched_factor_name": best["name"],
            "match_reasons": best["reasons"],
            "completed_at": _now_iso(),
        },
        "value_check": {"outcome": "not_run"},
    }