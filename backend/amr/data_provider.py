"""
AMR DataProvider abstract interface.

Defines the contract that all data providers must implement.
Providers register with the :class:`ProviderRegistry` to make their
fields discoverable via the data catalog and data-check pipeline.

Design principle: distinguish between **catalog support** (a provider
declares it knows about a field) and **verified data** (the provider has
actually loaded, validated, and confirmed real data is available).

All providers must explicitly declare their capabilities.  A provider
that only supplies mock/catalog entries must set ``supports_load=False``
and ``data_verified=False``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ProviderType(str, Enum):
    """Classification of a data provider's implementation kind."""
    MOCK = "mock"
    LOCAL_FILE = "local_file"
    EXTERNAL_API = "external_api"
    DATABASE = "database"


class DataClassification(str, Enum):
    """Provenance / capability classification of a provider's data."""
    REAL_LOCAL_DATA = "real_local_data"
    TEST_FIXTURE = "test_fixture"
    SYNTHETIC_DATA = "synthetic_data"
    MOCK_CATALOG_ONLY = "mock_catalog_only"
    EXTERNAL_PROVIDER_UNCONFIGURED = "external_provider_unconfigured"


class DataFrequency(str, Enum):
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"


@dataclass
class FieldDescriptor:
    """Full description of a data field from a provider."""

    name: str
    """Normalised field name (lowercase, underscore-separated)."""

    display_name: str = ""
    """Human-readable display name."""

    categories: list[str] = field(default_factory=list)
    """Data categories: price_volume, financial, macro."""

    frequencies: list[str] = field(default_factory=list)
    """Available frequencies: daily, weekly, monthly, quarterly, yearly."""

    description: str = ""
    """Human-readable description."""

    # ── Capability flags ──────────────────────────────────────
    catalog_supported: bool = True
    """The provider's catalog declares this field."""

    data_verified: bool = False
    """Has the provider actually verified real data exists?"""

    connection_verified: bool = False
    """Has the external/local connection been verified?"""

    supports_load: bool = False
    """Can the provider actually load data for this field?"""

    # ── Scoped availability (compat) ─────────────────────────
    available: bool = True
    """Compatibility alias for catalog_supported."""

    availability_scope: str = "catalog_only"
    """Scope of availability: catalog_only, connection_verified, data_verified."""

    provider_id: str = ""
    """Owning provider id."""

    provider_type: str = ""
    """Owning provider type."""

    data_classification: str = ""
    """Data classification from owning provider."""


@dataclass
class ProviderHealth:
    """Health/status summary for a provider."""

    provider_id: str
    is_healthy: bool = True
    last_checked: str = ""
    error: str | None = None
    field_count: int = 0


class DataProvider(ABC):
    """Abstract base for all AMR data providers.

    Subclasses must implement at minimum:
      - :meth:`list_fields`
      - :meth:`describe_field`
      - :meth:`health_summary`

    Providers that do NOT support actual data loading must:
      - Set ``supports_load = False`` (class default)
      - Set ``data_verified = False`` (class default)
      - Override ``load_data`` to raise ``NotImplementedError``
    """

    # ── Identity (subclasses MUST override) ────────────────────

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Unique provider identifier."""

    @property
    @abstractmethod
    def provider_type(self) -> ProviderType:
        """Provider implementation kind."""

    @property
    @abstractmethod
    def data_classification(self) -> DataClassification:
        """Data provenance classification."""

    # ── Capability flags (subclasses MAY override) ────────────

    connection_verified: bool = False
    """Has connectivity been verified for this provider?"""

    data_verified: bool = False
    """Has real data been verified for this provider?"""

    supports_load: bool = False
    """Can this provider actually load data?"""

    # ── Abstract interface ────────────────────────────────────

    @abstractmethod
    def list_fields(self) -> list[FieldDescriptor]:
        """Return all field descriptors this provider handles."""

    @abstractmethod
    def describe_field(self, field_name: str) -> FieldDescriptor | None:
        """Return the descriptor for *field_name*, or None if unknown."""

    @abstractmethod
    def check_catalog_support(self, field_name: str) -> bool:
        """Return True if *field_name* appears in this provider's catalog."""

    @abstractmethod
    def health_summary(self) -> ProviderHealth:
        """Return health/status information for this provider."""

    # ── Data loading (reserved, not implemented in Day2-4B) ───

    def load_data(self, request: dict[str, Any]) -> Any:
        """Load real data for the given request.

        **Not implemented in Day2-4B.**  Providers that cannot actually
        load data MUST raise ``NotImplementedError``.
        """
        if not self.supports_load:
            raise NotImplementedError(
                f"Provider '{self.provider_id}' (type={self.provider_type.value}) "
                f"does not support data loading (supports_load=False)."
            )
        raise NotImplementedError(
            f"Provider '{self.provider_id}' has not implemented load_data()."
        )
