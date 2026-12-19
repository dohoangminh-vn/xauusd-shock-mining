"""Stage 1.2 — Raw data quality audit & OHLC sanity. Owner: TV1 — Đỗ Hoàng Minh (24022399)."""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd


def audit_raw_quality(df: pd.DataFrame) -> Dict[str, object]:
    """Summarise raw quality BEFORE any fix (feeds the Day-1 audit table in the report).

    Must return at least these keys:
    ``n_rows, first_timestamp, last_timestamp, n_null, n_duplicate_timestamps,
    n_high_below_body, n_low_above_body, n_nonpositive_price, n_negative_volume,
    is_monotonic_increasing``.

    Acceptance: ``tests/test_tv1_data.py::test_audit_raw_quality_counts_violations``.
    """
    prices = df[["open", "high", "low", "close"]]
    return {
        "n_rows": int(len(df)),
        "first_timestamp": df["timestamp"].min() if "timestamp" in df else None,
        "last_timestamp": df["timestamp"].max() if "timestamp" in df else None,
        "n_null": int(df.isna().sum().sum()),
        "n_duplicate_timestamps": int(df["timestamp"].duplicated().sum()) if "timestamp" in df else 0,
        "n_high_below_body": int((df["high"] < prices[["open", "close"]].max(axis=1)).sum()),
        "n_low_above_body": int((df["low"] > prices[["open", "close"]].min(axis=1)).sum()),
        "n_nonpositive_price": int((prices <= 0).any(axis=1).sum()),
        "n_negative_volume": int((df["volume"] < 0).sum()),
        "is_monotonic_increasing": bool(df["timestamp"].is_monotonic_increasing) if "timestamp" in df else False,
    }


def enforce_ohlc_sanity(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Drop rows that violate OHLC logic; return ``(clean_df, {reason: n_dropped})``.

    Drop if any of: null OHLC, price <= 0, volume < 0, ``high < max(open, close)``,
    ``low > min(open, close)``. Never "repair" a price by interpolation.

    Acceptance: ``tests/test_tv1_data.py::test_enforce_ohlc_sanity_drops_bad_rows``.
    """
    checks = {
        "null_ohlc": df[["open", "high", "low", "close"]].isna().any(axis=1),
        "nonpositive_price": (df[["open", "high", "low", "close"]] <= 0).any(axis=1),
        "negative_volume": df["volume"] < 0,
        "high_below_body": df["high"] < df[["open", "close"]].max(axis=1),
        "low_above_body": df["low"] > df[["open", "close"]].min(axis=1),
    }
    invalid = pd.Series(False, index=df.index)
    for mask in checks.values():
        invalid |= mask.fillna(True)
    reasons = {name: int(mask.fillna(True).sum()) for name, mask in checks.items()}
    return df.loc[~invalid].copy().reset_index(drop=True), reasons
