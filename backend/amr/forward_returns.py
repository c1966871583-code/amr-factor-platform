"""PV-GAP-2: Security-level forward return batch builder (corrected).

close[t+h]/close[t] - 1 per code.  Accepts Iterable[int] horizons.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .evaluation_input_contract import (
    EvaluationInputContractError,
    ForwardReturnBatch,
    ValueScope,
)


def build_security_forward_return_batch(
    panel: pd.DataFrame,
    *,
    horizons: Iterable[int],
    return_set_id: str,
    version: str,
    source: str,
    price_col: str = "close",
    frequency: str = "day",
    universe: str | None = None,
) -> ForwardReturnBatch:
    # -- materialise & validate horizons --
    hlist = list(horizons)
    if not hlist:
        raise EvaluationInputContractError("EMPTY_HORIZONS", "horizons must be non-empty")
    for h in hlist:
        if isinstance(h, bool) or not isinstance(h, int) or h < 1:
            raise EvaluationInputContractError("INVALID_HORIZON", f"horizon must be positive int, got {h!r}")
    if len(set(hlist)) != len(hlist):
        raise EvaluationInputContractError("DUPLICATE_HORIZON", "duplicate horizon values; supply unique horizons")

    if frequency != "day":
        raise EvaluationInputContractError("INVALID_FREQUENCY", "only frequency=day supported in v1")

    # -- schema --
    required = {"date", "code", price_col}
    missing = sorted(required - set(panel.columns))
    if missing:
        raise EvaluationInputContractError("MISSING_REQUIRED_COLUMN", f"Missing columns: {missing}")

    if len(panel) == 0:
        # empty panel → zero-row output
        out = pd.DataFrame(columns=["date", "code", "horizon", "forward_return"])
        return _build_result(return_set_id, version, source, out, frequency, universe, price_col, hlist, 0, 0)

    df = panel.copy()

    # -- dates: canonicalise early --
    try:
        dates = pd.to_datetime(df["date"], errors="raise")
    except Exception as e:
        raise EvaluationInputContractError("INVALID_DATE", str(e)) from e
    # write back canonical string form BEFORE dedup check
    df["date"] = dates.dt.strftime("%Y-%m-%d")

    # -- key null / type checks --
    if df["date"].isnull().any() or df["code"].isnull().any():
        raise EvaluationInputContractError("NULL_KEY", "date/code must not be null")
    code_col = df["code"]
    if not all(isinstance(v, str) for v in code_col):
        raise EvaluationInputContractError("INVALID_FIELD_TYPE", "code must be str", field_name="code")
    if (code_col.str.strip() == "").any():
        raise EvaluationInputContractError("NULL_KEY", "code must be non-empty string", field_name="code")

    # -- dedup (after date canonicalisation) --
    if df.duplicated(subset=["date", "code"]).any():
        raise EvaluationInputContractError("DUPLICATE_KEY", "duplicate (date, code)")

    # -- numeric price --
    try:
        prices = pd.to_numeric(df[price_col], errors="raise")
    except Exception as e:
        raise EvaluationInputContractError("NON_NUMERIC_VALUE", str(e), field_name=price_col) from e

    finite_mask = prices.notna()
    if finite_mask.any():
        pvals = prices[finite_mask]
        if (pvals == float("inf")).any() or (pvals == float("-inf")).any():
            raise EvaluationInputContractError("INFINITE_VALUE", "price contains Inf", field_name=price_col)
        if (pvals <= 0).any():
            raise EvaluationInputContractError("INVALID_PRICE", "price must be finite positive or missing", field_name=price_col)

    # -- build per-code per-horizon --
    input_rows = len(df)
    rows: list[dict] = []
    for code, grp in df.groupby("code", sort=True):
        grp = grp.sort_values("date")
        price_series = pd.to_numeric(grp[price_col], errors="coerce").values
        dates_arr = grp["date"].values
        code_arr = grp["code"].values
        n = len(grp)
        for h in sorted(set(hlist)):
            for i in range(n):
                p0 = price_series[i]
                if pd.isna(p0) or p0 <= 0:
                    fr = np.nan
                elif i + h < n:
                    p1 = price_series[i + h]
                    if pd.isna(p1) or p1 <= 0:
                        fr = np.nan
                    else:
                        fr = float(p1 / p0 - 1.0)
                else:
                    fr = np.nan
                rows.append({"date": str(dates_arr[i]), "code": str(code_arr[i]), "horizon": h, "forward_return": fr})

    out = pd.DataFrame(rows)
    out = out.sort_values(["date", "code", "horizon"]).reset_index(drop=True)
    return _build_result(return_set_id, version, source, out, frequency, universe, price_col, hlist, input_rows, len(out))


def _build_result(return_set_id, version, source, out, frequency, universe, price_col, hlist, in_rows, out_rows):
    return ForwardReturnBatch(
        return_set_id=return_set_id,
        value_scope=ValueScope.SECURITY_LEVEL,
        version=version,
        source=source,
        return_definition="close_to_close_observation_horizon",
        _frame=out,
        frequency=frequency,
        universe=universe,
        provenance={
            "method_version": "1.0",
            "price_col": price_col,
            "horizons": sorted(set(hlist)),
            "horizon_semantics": "close[t+h]/close[t]-1 per code, h=observation steps forward",
            "input_row_count": in_rows,
            "output_row_count": out_rows,
        },
    )
