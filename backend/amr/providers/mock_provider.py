"""
DevelopmentMockProvider — catalog-only mock data provider.

Provides 28 development fields across three categories (price_volume,
financial, macro).  All fields are **mock_catalog_only** — they declare
support in the catalog but have NO real data, NO verified connection,
and NO data loading capability.

This provider exists solely to allow the data-check pipeline to function
during development.  It MUST NOT be described as a real data source.
"""

from __future__ import annotations

from ..data_provider import (
    DataClassification,
    DataProvider,
    FieldDescriptor,
    ProviderHealth,
    ProviderType,
)


# ── 28 development fields ─────────────────────────────────────

_DEV_FIELDS: list[dict] = [
    # ── price_volume (8 fields) ──────────────────────────────
    {"name": "open", "categories": ["price_volume"], "frequencies": ["daily"],
     "description": "开盘价"},
    {"name": "high", "categories": ["price_volume"], "frequencies": ["daily"],
     "description": "最高价"},
    {"name": "low", "categories": ["price_volume"], "frequencies": ["daily"],
     "description": "最低价"},
    {"name": "close", "categories": ["price_volume"], "frequencies": ["daily"],
     "description": "收盘价"},
    {"name": "volume", "categories": ["price_volume"], "frequencies": ["daily"],
     "description": "成交量"},
    {"name": "amount", "categories": ["price_volume"], "frequencies": ["daily"],
     "description": "成交额"},
    {"name": "vwap", "categories": ["price_volume"], "frequencies": ["daily"],
     "description": "成交量加权均价"},
    {"name": "turnover_rate", "categories": ["price_volume"], "frequencies": ["daily"],
     "description": "换手率"},

    # ── financial (7 fields) ─────────────────────────────────
    {"name": "revenue", "categories": ["financial"], "frequencies": ["quarterly"],
     "description": "营业收入"},
    {"name": "operating_revenue", "categories": ["financial"], "frequencies": ["quarterly"],
     "description": "营业总收入"},
    {"name": "net_profit", "categories": ["financial"], "frequencies": ["quarterly"],
     "description": "净利润"},
    {"name": "operating_cash_flow", "categories": ["financial"], "frequencies": ["quarterly"],
     "description": "经营性现金流"},
    {"name": "total_assets", "categories": ["financial"], "frequencies": ["quarterly"],
     "description": "总资产"},
    {"name": "total_equity", "categories": ["financial"], "frequencies": ["quarterly"],
     "description": "总权益"},
    {"name": "roe", "categories": ["financial"], "frequencies": ["quarterly"],
     "description": "净资产收益率"},

    # ── macro (13 fields) ────────────────────────────────────
    {"name": "pmi", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "制造业PMI"},
    {"name": "gdp_growth", "categories": ["macro"], "frequencies": ["quarterly"],
     "description": "GDP增长率"},
    {"name": "cpi_yoy", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "CPI同比"},
    {"name": "ppi_yoy", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "PPI同比"},
    {"name": "m0", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "M0货币供应量"},
    {"name": "m1", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "M1货币供应量"},
    {"name": "m2", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "M2货币供应量"},
    {"name": "social_financing", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "社会融资规模"},
    {"name": "unemployment_rate", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "失业率"},
    {"name": "industrial_production", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "工业增加值"},
    {"name": "export_growth", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "出口增速"},
    {"name": "import_growth", "categories": ["macro"], "frequencies": ["monthly"],
     "description": "进口增速"},
    {"name": "usd_cny", "categories": ["macro"], "frequencies": ["daily"],
     "description": "美元人民币汇率"},
]


class DevelopmentMockProvider(DataProvider):
    """Catalog-only mock provider for development and testing.

    All 28 fields are registered for catalog support, but NONE of them
    have verified real data.  This provider exists so the data-check
    pipeline can validate field names without a real data backend.

    To add new mock fields, call :meth:`add_field` or subclass and
    override :meth:`list_fields`.
    """

    @property
    def provider_id(self) -> str:
        return "development_mock_provider"

    @property
    def provider_type(self) -> ProviderType:
        return ProviderType.MOCK

    @property
    def data_classification(self) -> DataClassification:
        return DataClassification.MOCK_CATALOG_ONLY

    # ── All flags MUST be False ─────────────────────────────

    connection_verified: bool = False
    data_verified: bool = False
    supports_load: bool = False

    def __init__(self) -> None:
        self._fields: dict[str, FieldDescriptor] = {}
        self._load_dev_fields()

    def _load_dev_fields(self) -> None:
        """Populate the 28 development fields."""
        for raw in _DEV_FIELDS:
            self._add_field_raw(raw)

    def _add_field_raw(self, raw: dict) -> None:
        fd = FieldDescriptor(
            name=raw["name"],
            display_name=raw.get("display_name", raw["name"]),
            categories=list(raw.get("categories", [])),
            frequencies=list(raw.get("frequencies", [])),
            description=raw.get("description", ""),
            catalog_supported=True,
            data_verified=False,
            connection_verified=False,
            supports_load=False,
            available=True,
            availability_scope="catalog_only",
            provider_id=self.provider_id,
            provider_type=self.provider_type.value,
            data_classification=self.data_classification.value,
        )
        self._fields[fd.name] = fd

    def add_field(self, raw: dict) -> None:
        """Add a new field to the mock catalog (for dynamic extension)."""
        self._add_field_raw(raw)

    def remove_field(self, name: str) -> None:
        """Remove a field from the mock catalog (for testing)."""
        self._fields.pop(name, None)

    # ── DataProvider interface ───────────────────────────────

    def list_fields(self) -> list[FieldDescriptor]:
        return list(self._fields.values())

    def describe_field(self, field_name: str) -> FieldDescriptor | None:
        return self._fields.get(field_name)

    def check_catalog_support(self, field_name: str) -> bool:
        return field_name in self._fields

    def health_summary(self) -> ProviderHealth:
        return ProviderHealth(
            provider_id=self.provider_id,
            is_healthy=True,
            last_checked="",
            error=None,
            field_count=len(self._fields),
        )

    def __repr__(self) -> str:
        return (
            f"DevelopmentMockProvider("
            f"fields={len(self._fields)}, "
            f"data_verified=False, "
            f"supports_load=False)"
        )
