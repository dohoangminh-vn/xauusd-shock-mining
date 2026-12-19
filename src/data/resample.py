"""Stage 1.3 — Timezone normalisation, study-window filter, M1 -> M15 resampling.

Owner: TV1 — Đỗ Hoàng Minh (24022399)
"""

from __future__ import annotations

import pandas as pd

from src.config import DATA_END_UTC, DATA_START_UTC, RAW_TIMEZONE, RESAMPLE_RULE, TARGET_TIMEZONE


def localize_to_utc(df: pd.DataFrame, raw_tz: str = RAW_TIMEZONE, target_tz: str = TARGET_TIMEZONE) -> pd.DataFrame:
    """Convert naive server ``timestamp`` to tz-aware UTC column ``timestamp_utc``.

    * ``tz_localize(raw_tz, ambiguous='raise', nonexistent='raise')`` — the Day-1 audit found
      0 ambiguous / non-existent stamps in 2021-2026; if this raises, investigate, don't silence.
    * Drop the naive ``timestamp`` column; keep row order.

    Examples: ``2024-07-01 03:00`` (EEST, UTC+3) -> ``2024-07-01 00:00Z``;
    ``2024-01-15 02:00`` (EET, UTC+2) -> ``2024-01-15 00:00Z``.

    Acceptance: ``tests/test_tv1_data.py::test_localize_to_utc_handles_dst``.
    """
    out = df.copy()
    localized = pd.DatetimeIndex(out.pop("timestamp")).tz_localize(raw_tz, ambiguous="raise", nonexistent="raise")
    out.insert(0, "timestamp_utc", localized.tz_convert(target_tz))
    return out


def filter_study_window(df: pd.DataFrame, start_utc: str = DATA_START_UTC, end_utc: str = DATA_END_UTC) -> pd.DataFrame:
    """Keep rows with ``start_utc <= timestamp_utc <= end_utc`` (inclusive), reset index.

    Acceptance: ``tests/test_tv1_data.py::test_filter_study_window_inclusive``.
    """
    start, end = pd.Timestamp(start_utc), pd.Timestamp(end_utc)
    mask = df["timestamp_utc"].between(start, end, inclusive="both")
    return df.loc[mask].reset_index(drop=True).copy()


def resample_m1_to_m15(df_m1: pd.DataFrame, rule: str = RESAMPLE_RULE) -> pd.DataFrame:
    """Deterministic M1 -> M15 aggregation on ``timestamp_utc``.

    * ``label='left', closed='left'``: bar 10:00 covers [10:00, 10:15).
    * ``open=first, high=max, low=min, close=last, volume=sum``.
    * Drop bins with no M1 rows (``dropna`` on ``close``). NEVER forward-fill: a filled bar
      would fake a zero-volatility candle across a weekend/outage.
    * Output columns: ``timestamp_utc, open, high, low, close, volume`` (+ optional
      ``n_m1_bars`` = number of M1 rows aggregated — useful for the audit).

    Acceptance: ``tests/test_tv1_data.py::test_resample_m1_to_m15_ohlcv_and_no_ffill``.
    """
    work = df_m1.set_index("timestamp_utc").sort_index()
    grouped = work.resample(rule, label="left", closed="left")
    out = grouped.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    out["n_m1_bars"] = grouped["close"].count()
    out = out.loc[out["close"].notna()].reset_index()
    return out
