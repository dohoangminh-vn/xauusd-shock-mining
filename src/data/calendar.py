"""Stage 1.4 — Gap boundaries, weekend opens and UTC session labels.

Owner: TV1 — Đỗ Hoàng Minh (24022399)
"""

from __future__ import annotations

import pandas as pd

from src.config import GAP_THRESHOLD_MINUTES, UTC_SESSIONS, WEEKEND_GAP_MINUTES


def add_gap_columns(
    df: pd.DataFrame,
    gap_threshold_min: int = GAP_THRESHOLD_MINUTES,
    weekend_gap_min: int = WEEKEND_GAP_MINUTES,
) -> pd.DataFrame:
    """Add ``prev_gap_min``, ``is_gap_boundary``, ``is_weekend_open``.

    * ``prev_gap_min[i] = (timestamp_utc[i] - timestamp_utc[i-1]) in minutes``; NaN on row 0.
    * ``is_gap_boundary = prev_gap_min.isna() | (prev_gap_min >= gap_threshold_min)``
      (row 0 counts as a boundary: there is no previous bar).
    * ``is_weekend_open = prev_gap_min >= weekend_gap_min`` (False on row 0).

    Acceptance: ``tests/test_tv1_data.py::test_add_gap_columns``.
    """
    out = df.copy()
    gap = out["timestamp_utc"].diff().dt.total_seconds().div(60)
    out["prev_gap_min"] = gap.astype(float)
    out["is_gap_boundary"] = (gap.isna() | gap.ge(gap_threshold_min)).astype(bool)
    out["is_weekend_open"] = gap.ge(weekend_gap_min).fillna(False).astype(bool)
    return out


def assign_session(timestamps: pd.Series) -> pd.Series:
    """Map each UTC timestamp to a session name using ``config.UTC_SESSIONS`` (half-open hours).

    Example: 06:45 -> 'Asian', 07:00 -> 'London', 12:00 -> 'London_NY_Overlap',
    16:00 -> 'New_York', 21:00 -> 'Rollover_OffHours'.

    Acceptance: ``tests/test_tv1_data.py::test_assign_session_boundaries``.
    """
    hour = pd.to_datetime(timestamps, utc=True).dt.hour
    result = pd.Series(index=timestamps.index, dtype="object")
    for name, (start, end) in UTC_SESSIONS.items():
        result.loc[hour.ge(start) & hour.lt(end)] = name
    return result.astype("category")


def summarise_gaps(df: pd.DataFrame, min_hours: float = 6.0) -> pd.DataFrame:
    """List every gap >= ``min_hours`` (start, end, hours, kind = weekend|holiday|outage).

    Used to document the 776.2h Sep-Oct 2025 outage and holidays in the report.
    """
    gaps = df[["timestamp_utc"]].copy()
    gaps["start"] = gaps["timestamp_utc"].shift()
    gaps["end"] = gaps["timestamp_utc"]
    gaps["hours"] = (gaps["end"] - gaps["start"]).dt.total_seconds() / 3600
    out = gaps.loc[gaps["hours"].ge(min_hours), ["start", "end", "hours"]].copy()
    out["kind"] = out["hours"].map(lambda h: "outage" if h >= 24 * 7 else ("weekend" if h >= 24 else "holiday"))
    return out.reset_index(drop=True)


__all__ = ["UTC_SESSIONS", "add_gap_columns", "assign_session", "summarise_gaps"]
