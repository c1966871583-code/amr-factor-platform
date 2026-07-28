"""
AMR deduplication hashing — formula & code normalization + SHA256 hashing.

Rules (precheck_v1):
- Formula: strip → remove ALL whitespace → SHA256.  Whitespace between
  tokens is semantically irrelevant for the expression tree.
- Code: normalize line endings → strip trailing whitespace per line →
  drop blank lines → strip overall → SHA256.  Empty code → None.
- Source: strip → if non-empty, return stripped value; else None.

No complex algebraic simplification is performed.
"""

from __future__ import annotations

import hashlib
import re


# ══════════════════════════════════════════════════════════════════
# Formula normalization
# ══════════════════════════════════════════════════════════════════

_WS_RE = re.compile(r"\s+")


def normalize_formula(formula: str) -> str:
    """Normalize a formula string for hashing.

    1. Strip leading / trailing whitespace.
    2. Replace all whitespace (spaces, tabs, newlines) with nothing.
       Expression meaning is preserved by the operator/variable/paren
       token boundaries; whitespace carries no semantic information.
    """
    stripped = formula.strip()
    # Remove all whitespace characters
    return _WS_RE.sub("", stripped)


def formula_hash(formula: str) -> str:
    """Return SHA256 hex digest of the normalized formula."""
    norm = normalize_formula(formula)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


# ══════════════════════════════════════════════════════════════════
# Code normalization
# ══════════════════════════════════════════════════════════════════


def normalize_code(code: str) -> str | None:
    """Normalize code text for hashing.  Returns None for empty code.

    1. Normalize line endings to ``\\n``.
    2. Strip trailing whitespace from each line.
    3. Drop lines that are blank after stripping (preserves non-empty-line
       relative order but ignores pure-whitespace blank-line count).
    4. Strip leading/trailing newlines from the joined result.
       Return None if the result is empty (code was effectively blank).
    """
    text = code.strip()
    if not text:
        return None

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines = text.split("\n")
    # Strip trailing whitespace per line; collect non-empty lines
    cleaned = [line.rstrip() for line in lines]
    non_empty = [line for line in cleaned if line]

    result = "\n".join(non_empty).strip()
    if not result:
        return None
    return result


def code_hash(code: str) -> str | None:
    """Return SHA256 hex digest of the normalized code, or None if code is empty."""
    norm = normalize_code(code)
    if norm is None:
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


# ══════════════════════════════════════════════════════════════════
# Source normalization
# ══════════════════════════════════════════════════════════════════


def normalize_source(source_reference: str) -> str | None:
    """Normalize source reference. Returns None for empty/blank input."""
    stripped = source_reference.strip()
    if not stripped:
        return None
    return stripped
