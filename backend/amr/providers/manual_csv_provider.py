"""ManualCsvProvider — manually exported factor truth values CSV provider.

Loads a pre-exported CSV with fixed 6-field schema from factor_truth_values.
Classification: REAL_LOCAL_DATA (audit label: MANUAL_EXPORT_REAL_DATA_SAMPLE).
NOT a live Supabase connection.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from ..data_provider import (
    DataClassification,
    DataProvider,
    FieldDescriptor,
    ProviderHealth,
    ProviderType,
)

_FIXED_COLUMNS: tuple[str, ...] = (
    "factor_family", "factor_name", "symbol",
    "trade_date", "truth_value", "source_version",
)

_BUSINESS_KEY_COLUMNS: tuple[str, ...] = (
    "factor_family", "factor_name", "symbol",
    "trade_date", "source_version",
)

_FIELD_MAPPING: dict[str, str] = {
    "symbol": "code", "trade_date": "date", "truth_value": "factor_value",
}


@dataclass
class CsvLoadResult:
    file_path: str
    sha256: str
    row_count: int
    symbol_count: int
    date_min: date | None
    date_max: date | None
    factor_family: str | None
    factor_name: str | None
    source_version: str | None
    data_classification: str = "real_local_data"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return len(self.errors) == 0


class ManualCsvProvider(DataProvider):
    """Loads a manually exported factor_truth_values CSV."""

    PROVIDER_ID = "manual_csv_factor_truth"
    PROVIDER_TYPE = ProviderType.LOCAL_FILE
    DATA_CLASSIFICATION = DataClassification.REAL_LOCAL_DATA

    _REQUIRED = frozenset(_FIXED_COLUMNS)
    _KEY_COLS = list(_BUSINESS_KEY_COLUMNS)

    def __init__(self, csv_path: str) -> None:
        self._csv_path = csv_path
        self._load_result: CsvLoadResult | None = None
        self._df: pd.DataFrame | None = None

    # -- DataProvider interface --

    @property
    def provider_id(self) -> str:
        return self.PROVIDER_ID

    @property
    def provider_type(self) -> ProviderType:
        return self.PROVIDER_TYPE

    @property
    def data_classification(self) -> DataClassification:
        return self.DATA_CLASSIFICATION

    @property
    def supports_load(self) -> bool:
        return self._load_result is not None and self._load_result.valid

    @property
    def data_verified(self) -> bool:
        return False

    @property
    def connection_verified(self) -> bool:
        return False

    def list_fields(self) -> list[FieldDescriptor]:
        return [
            FieldDescriptor(
                name=_FIELD_MAPPING.get(c, c),
                description=f"Factor truth field (source: {c})",
                provider_id=self.provider_id,
                data_classification=self.data_classification,
                data_verified=self.data_verified,
                supports_load=self.supports_load,
            )
            for c in _FIXED_COLUMNS
        ]

    def describe_field(self, name: str) -> FieldDescriptor | None:
        for fd in self.list_fields():
            if fd.name == name:
                return fd
        return None

    def check_catalog_support(self, name: str) -> bool:
        return self.describe_field(name) is not None

    def health_summary(self) -> ProviderHealth:
        r = self._load_result
        return ProviderHealth(
            provider_id=self.provider_id,
            is_healthy=r is not None and r.valid,
            error=None if (r is None or r.valid) else "; ".join(r.errors),
            field_count=len(self.list_fields()),
        )

    def load_data(self, request: Any = None) -> dict[str, object]:
        if self._load_result is not None:
            return self._to_dict(self._load_result)
        result = self._validate()
        self._load_result = result
        return self._to_dict(result)

    # -- public --

    @property
    def load_result(self) -> CsvLoadResult | None:
        return self._load_result

    def loaded_frame(self) -> pd.DataFrame | None:
        return self._df

    @property
    def csv_path(self) -> str:
        return self._csv_path

    # -- internal --

    @staticmethod
    def _to_dict(r: CsvLoadResult) -> dict[str, object]:
        return {
            "sha256": r.sha256, "row_count": r.row_count,
            "symbol_count": r.symbol_count,
            "date_min": r.date_min.isoformat() if r.date_min else None,
            "date_max": r.date_max.isoformat() if r.date_max else None,
            "factor_family": r.factor_family, "factor_name": r.factor_name,
            "source_version": r.source_version,
            "errors": r.errors, "warnings": r.warnings,
        }

    def _fail(self, sha256: str, row_count: int, errors: list[str], warnings: list[str] | None = None) -> CsvLoadResult:
        return CsvLoadResult(
            file_path=self._csv_path, sha256=sha256, row_count=row_count,
            symbol_count=0, date_min=None, date_max=None,
            factor_family=None, factor_name=None, source_version=None,
            errors=errors, warnings=warnings or [],
        )

    def _validate(self) -> CsvLoadResult:
        p = self._csv_path
        errors: list[str] = []
        warnings: list[str] = []

        if not os.path.isfile(p):
            errors.append(f"File not found: {p}")
            return self._fail("", 0, errors)

        sha256 = _file_sha256(p)

        try:
            df = pd.read_csv(p, dtype=str, keep_default_na=False, na_values=[])
        except Exception as exc:
            errors.append(f"CSV read error: {exc}")
            return self._fail(sha256, 0, errors)

        # schema
        actual = set(df.columns)
        missing = sorted(self._REQUIRED - actual)
        if missing:
            errors.append(f"Missing columns: {missing}")
            return self._fail(sha256, len(df), errors)
        extra = sorted(actual - self._REQUIRED)
        if extra:
            warnings.append(f"Extra columns ignored: {extra}")
        df = df[list(_FIXED_COLUMNS)]

        # null / empty
        bad = df.isnull() | (df == "")
        if bad.any().any():
            bad_cols = [c for c in _FIXED_COLUMNS if bad[c].any()]
            errors.append(f"Null or empty values in columns: {bad_cols}")
            return self._fail(sha256, len(df), errors)

        # date
        try:
            trade_dates = pd.to_datetime(df["trade_date"], format="%Y-%m-%d", errors="raise")
        except Exception as exc:
            errors.append(f"Invalid date in trade_date: {exc}")
            return self._fail(sha256, len(df), errors)

        # numeric + finite
        try:
            truth_values = pd.to_numeric(df["truth_value"], errors="raise").astype(float)
        except Exception as exc:
            errors.append(f"Non-numeric truth_value: {exc}")
            return self._fail(sha256, len(df), errors)
        if not np.isfinite(truth_values).all():
            errors.append("Non-finite truth_value (inf / nan)")
            return self._fail(sha256, len(df), errors)

        # duplicate business key
        dup = df.duplicated(subset=self._KEY_COLS, keep=False)
        if dup.any():
            errors.append(f"Duplicate business keys: {int(dup.sum())} rows")
            return self._fail(sha256, len(df), errors)

        # symbol format (warn)
        ok_sym = df["symbol"].str.match(r"^\d{6}\.(XSHE|XSHG)$")
        if not ok_sym.all():
            warnings.append(f"{int((~ok_sym).sum())} symbols do not match ######.XSHE/XSHG")

        # build output
        df_out = pd.DataFrame({
            "date": trade_dates.dt.date.values,
            "code": df["symbol"].values,
            "factor_value": truth_values.values,
            "factor_family": df["factor_family"].values,
            "factor_name": df["factor_name"].values,
            "source_version": df["source_version"].values,
        })

        self._df = df_out
        return CsvLoadResult(
            file_path=p, sha256=sha256,
            row_count=len(df_out), symbol_count=df["symbol"].nunique(),
            date_min=trade_dates.min().date(), date_max=trade_dates.max().date(),
            factor_family=df["factor_family"].iloc[0],
            factor_name=df["factor_name"].iloc[0],
            source_version=df["source_version"].iloc[0],
            errors=errors, warnings=warnings,
        )


def _file_sha256(path: str) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()
