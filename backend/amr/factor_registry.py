"""P0-3: AMR 固定因子注册表 — 受控映射 Supabase 因子标识 → Factor Lab 静态函数.

安全约束:
- 仅允许映射到已实现的静态因子函数 (FACTOR_FUNCTIONS)
- 不执行 Supabase 中的 formula/code 或任意用户文本
- 禁止 eval/exec/compile
- 未注册因子 fail closed (ValueError)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import pandas as pd

from research_core.factor_lab.libraries.alpha101.factors import (
    FACTOR_FUNCTIONS,
    IMPLEMENTED_ALPHA101_FACTORS,
)

# ---------------------------------------------------------------------------
# Per-factor required_fields sourced from alpha101 specs.py
# Extracted from ALPHA101_IMPLEMENTED_DETAILS — spec-audited, verifiable.
# Factors without explicit specs use a conservative union of common OHLCVA fields.
# ---------------------------------------------------------------------------
_SPEC_DERIVED_REQUIRED_FIELDS: dict[str, list[str]] = {
    "alpha1": ["close"],
    "alpha2": ["open", "close", "volume"],
    "alpha3": ["open", "volume"],
    "alpha4": ["low"],
    "alpha5": ["open", "close", "high", "low", "volume", "amount"],
    "alpha6": ["open", "volume"],
    "alpha7": ["close", "volume", "amount"],
    "alpha8": ["open", "close"],
    "alpha9": ["close"],
    "alpha10": ["close"],
    "alpha12": ["close", "volume"],
    "alpha13": ["close", "volume"],
    "alpha15": ["high", "volume"],
    "alpha16": ["high", "volume"],
    "alpha17": ["close", "volume"],
    "alpha18": ["open", "close"],
    "alpha19": ["close"],
    "alpha20": ["open", "high", "low", "close"],
    "alpha21": ["close", "volume"],
    "alpha22": ["high", "volume"],
    "alpha26": ["high", "volume"],
    "alpha28": ["close", "volume"],
    "alpha33": ["open", "close"],
    "alpha34": ["close"],
    "alpha37": ["open", "close"],
    "alpha41": ["high", "low", "volume", "amount"],
    "alpha42": ["high", "low", "volume", "amount"],
    "alpha44": ["high", "volume"],
    "alpha49": ["close"],
    "alpha50": ["high", "low", "volume", "amount"],
    "alpha53": ["close", "low"],
    "alpha55": ["high", "volume"],
}

# Conservative fallback for implemented factors without explicit specs.
# compute_alpha101_factors requires: date, code, open, high, low, close, volume, amount
_SAFE_DEFAULT_FIELDS: list[str] = ["open", "high", "low", "close", "volume", "amount"]


def _required_fields(canonical_name: str) -> list[str]:
    """Return required_fields for a canonical factor name, with spec audit trail."""
    return _SPEC_DERIVED_REQUIRED_FIELDS.get(canonical_name, list(_SAFE_DEFAULT_FIELDS))


# ---------------------------------------------------------------------------
# Registry entry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactorRegistryEntry:
    """Immutable entry for one registered factor."""

    canonical_name: str
    """Standard name matching FACTOR_FUNCTIONS key, e.g. 'alpha13'."""

    factor_family: str
    """e.g. 'alpha101'."""

    library: str
    """Source library label, e.g. 'WQ101'."""

    aliases: tuple[str, ...] = ()
    """Additional identifiers resolved to this entry (e.g. 'WorldQuant_alpha013')."""

    category: str = "price_volume"
    """AMR classification: price_volume | financial | macro."""

    callable: Callable[[pd.DataFrame], pd.Series] | None = None
    """The Factor Lab function. None when registered as metadata-only (e.g. future factors)."""

    required_fields: tuple[str, ...] = ()
    """Fields this factor requires in the input DataFrame."""

    schema_profile: str = "factorlab_long_panel_v1"
    """Input schema profile."""

    implementation_status: str = "implemented"
    """implemented | spec_only | planned."""


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class FactorRegistry:
    """AMR 受控因子注册表 — fail-closed, alias-aware, no formula execution."""

    def __init__(self) -> None:
        self._by_canonical: dict[str, FactorRegistryEntry] = {}
        self._by_alias: dict[str, str] = {}  # alias → canonical_name

    # -- registration -------------------------------------------------------

    def register(self, entry: FactorRegistryEntry) -> None:
        """Register an entry.  If the entry has a callable it MUST already be
        present in FACTOR_FUNCTIONS."""
        if entry.canonical_name in self._by_canonical:
            raise ValueError(
                f"Duplicate canonical_name: {entry.canonical_name}"
            )
        if entry.callable is not None and entry.canonical_name not in FACTOR_FUNCTIONS:
            raise ValueError(
                f"{entry.canonical_name} has callable but is not in FACTOR_FUNCTIONS"
            )
        self._by_canonical[entry.canonical_name] = entry
        for alias in entry.aliases:
            normalized = _normalize_identifier(alias)
            if normalized in self._by_alias and self._by_alias[normalized] != entry.canonical_name:
                raise ValueError(
                    f"Alias collision: {alias!r} → {self._by_alias[normalized]} "
                    f"(tried to map to {entry.canonical_name})"
                )
            self._by_alias[normalized] = entry.canonical_name

    # -- lookup -------------------------------------------------------------

    def resolve(self, identifier: str) -> FactorRegistryEntry:
        """Resolve any identifier (canonical name or alias) → entry.

        Raises ValueError for unknown identifiers (fail closed).
        """
        normalized = _normalize_identifier(identifier)
        # Try canonical first.
        if normalized in self._by_canonical:
            return self._by_canonical[normalized]
        # Try aliases.
        canonical = self._by_alias.get(normalized)
        if canonical is not None:
            return self._by_canonical[canonical]
        raise ValueError(
            f"Unknown factor identifier: {identifier!r}. "
            f"Registered canonical names: {sorted(self._by_canonical)}"
        )

    def get(self, identifier: str) -> FactorRegistryEntry | None:
        """Return entry or None (non-raising variant)."""
        try:
            return self.resolve(identifier)
        except ValueError:
            return None

    def __contains__(self, identifier: str) -> bool:
        return self.get(identifier) is not None

    def __len__(self) -> int:
        return len(self._by_canonical)

    def __iter__(self) -> Iterable[FactorRegistryEntry]:
        return iter(self._by_canonical.values())

    def list_canonical_names(self) -> list[str]:
        return sorted(self._by_canonical)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_identifier(raw: str) -> str:
    """Normalize a factor identifier for consistent lookup.

    Rules:
    - strip whitespace
    - lowercase
    - collapse internal whitespace to single underscore
    """
    normalized = raw.strip().lower()
    # Collapse consecutive whitespace/underscores.
    import re

    normalized = re.sub(r"[_\s]+", "_", normalized)
    return normalized


# ---------------------------------------------------------------------------
# Pre-built: build the registry with all 101 Alpha101 factors + WQ101 aliases
# ---------------------------------------------------------------------------


def _build_alpha101_registry() -> FactorRegistry:
    """Build and return a FactorRegistry seeded with all 101 implemented Alpha101 factors."""
    registry = FactorRegistry()

    for canonical in IMPLEMENTED_ALPHA101_FACTORS:
        fn = FACTOR_FUNCTIONS[canonical]
        # Extract numeric suffix for aliases
        num = canonical[len("alpha"):]
        fields = tuple(_required_fields(canonical))

        # Build aliases: standard WQ101 identifier patterns
        aliases: list[str] = []
        # WorldQuant alpha naming: WorldQuant_alpha013, WorldQuant_alpha_013
        wq_base = f"worldquant_alpha{num}"
        aliases.append(wq_base)
        if num.isdigit():
            aliases.append(f"worldquant_alpha{int(num):03d}")
            aliases.append(f"worldquant_alpha_{int(num):03d}")
            aliases.append(f"wq101:alpha{num}")
            aliases.append(f"wq101_alpha{num}")

        entry = FactorRegistryEntry(
            canonical_name=canonical,
            factor_family="alpha101",
            library="WQ101",
            aliases=tuple(aliases),
            category="price_volume",
            callable=fn,
            required_fields=fields,
            schema_profile="factorlab_long_panel_v1",
            implementation_status="implemented",
        )
        registry.register(entry)

    return registry


# Module-level singleton — built once at import time.
amr_factor_registry: FactorRegistry = _build_alpha101_registry()
