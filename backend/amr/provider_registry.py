"""
ProviderRegistry — unified registry for AMR data providers.

The registry is the single source of truth for which providers are active.
The data catalog is built dynamically from registered providers rather
than from a static JSON file.

Design invariants:
  - Provider order is stable (insertion order for same provider_id;
    deterministic tie-breaking).
  - A field claimed by multiple providers retains **all** provider entries
    (no silent overwrite).
  - Conflicts are surfaced via warnings in aggregation results.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from .data_provider import DataProvider, FieldDescriptor, ProviderHealth, ProviderType


class ProviderRegistry:
    """Thread-unsafe in-memory registry of :class:`DataProvider` instances."""

    def __init__(self) -> None:
        self._providers: OrderedDict[str, DataProvider] = OrderedDict()

    # ── Registration ──────────────────────────────────────────

    def register(self, provider: DataProvider) -> None:
        """Register a provider.  Re-registering the same provider_id overwrites."""
        self._providers[provider.provider_id] = provider

    def unregister(self, provider_id: str) -> None:
        """Remove a provider by id (primarily for testing)."""
        self._providers.pop(provider_id, None)

    def get_provider(self, provider_id: str) -> DataProvider | None:
        """Get a registered provider by id."""
        return self._providers.get(provider_id)

    def list_providers(self) -> list[dict[str, Any]]:
        """Return a summary list of all registered providers."""
        result: list[dict[str, Any]] = []
        for p in self._providers.values():
            health = p.health_summary()
            result.append({
                "provider_id": p.provider_id,
                "provider_type": p.provider_type.value,
                "data_classification": p.data_classification.value,
                "field_count": health.field_count,
                "supports_load": p.supports_load,
                "data_verified": p.data_verified,
                "connection_verified": p.connection_verified,
                "health": {
                    "is_healthy": health.is_healthy,
                    "last_checked": health.last_checked,
                    "error": health.error,
                },
            })
        return result

    # ── Field aggregation ─────────────────────────────────────

    def aggregate_fields(self) -> dict[str, list[FieldDescriptor]]:
        """Aggregate fields from all registered providers.

        Returns a mapping of ``normalized_field_name → [descriptors]``.
        If multiple providers claim the same field, all descriptors are kept.
        """
        aggregated: dict[str, list[FieldDescriptor]] = {}
        for p in self._providers.values():
            for fd in p.list_fields():
                name = fd.name
                if name not in aggregated:
                    aggregated[name] = []
                aggregated[name].append(fd)
        return aggregated

    def find_field(self, field_name: str) -> list[FieldDescriptor]:
        """Find all provider descriptors for *field_name*."""
        aggregated = self.aggregate_fields()
        return aggregated.get(field_name, [])

    def check_field_support(self, field_name: str) -> dict[str, Any]:
        """Check catalog support for *field_name* across all providers.

        Returns:
            dict with keys: field_name, catalog_supported, data_verified,
            connection_verified, supports_load, provider_count, providers,
            warnings.
        """
        descriptors = self.find_field(field_name)
        if not descriptors:
            return {
                "field_name": field_name,
                "catalog_supported": False,
                "data_verified": False,
                "connection_verified": False,
                "supports_load": False,
                "provider_count": 0,
                "providers": [],
                "warnings": [],
            }

        warnings: list[str] = []
        if len(descriptors) > 1:
            provider_ids = [d.provider_id for d in descriptors]
            warnings.append(
                f"FIELD_AMBIGUOUS: field '{field_name}' is claimed by "
                f"{len(descriptors)} providers: {provider_ids}. "
                f"Using first match (order is stable)."
            )

        primary = descriptors[0]
        return {
            "field_name": field_name,
            "catalog_supported": primary.catalog_supported,
            "data_verified": primary.data_verified,
            "connection_verified": primary.connection_verified,
            "supports_load": primary.supports_load,
            "provider_count": len(descriptors),
            "providers": [
                {
                    "provider_id": d.provider_id,
                    "provider_type": d.provider_type,
                    "data_classification": d.data_classification,
                }
                for d in descriptors
            ],
            "warnings": warnings,
        }

    # ── Catalog building ──────────────────────────────────────

    def build_catalog(self) -> dict[str, Any]:
        """Build the full data catalog from registered providers.

        Returns a dict compatible with the data-catalog API response.
        """
        from datetime import datetime, timezone

        aggregated = self.aggregate_fields()
        provider_summaries = self.list_providers()

        fields: list[dict[str, Any]] = []
        for field_name, descriptors in aggregated.items():
            primary = descriptors[0]

            # Determine composite flags: True if ANY provider has it
            any_data_verified = any(d.data_verified for d in descriptors)
            any_connection_verified = any(d.connection_verified for d in descriptors)
            any_supports_load = any(d.supports_load for d in descriptors)

            fields.append({
                "name": field_name,
                "display_name": primary.display_name or field_name,
                "categories": primary.categories,
                "frequencies": primary.frequencies,
                "description": primary.description,
                "catalog_supported": True,
                "available": True,  # compat alias
                "availability_scope": (
                    "data_verified" if any_data_verified
                    else "connection_verified" if any_connection_verified
                    else "catalog_only"
                ),
                "data_verified": any_data_verified,
                "connection_verified": any_connection_verified,
                "supports_load": any_supports_load,
                "provider_matches": [
                    {
                        "provider_id": d.provider_id,
                        "provider_type": d.provider_type,
                        "data_classification": d.data_classification,
                    }
                    for d in descriptors
                ],
                "provider_count": len(descriptors),
                "primary_provider_id": primary.provider_id,
            })

        return {
            "catalog_version": 2,
            "environment": "development",
            "catalog_mode": "provider_registry",
            "check_scope": "catalog_only",
            "data_verified": False,
            "generated_from_providers": True,
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "provider_count": len(provider_summaries),
            "providers": provider_summaries,
            "fields": fields,
            "total": len(fields),
        }
