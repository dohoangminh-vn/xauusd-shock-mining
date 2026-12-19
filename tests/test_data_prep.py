"""Unit tests for Stage 1 preprocessing (src/data_prep.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_prep import (
    OUTPUT_COLUMNS,
    annotate_gaps_sessions_splits,
    assign_utc_session,
    detect_csv_delimiter,
    normalize_timezone_and_filter,
    resample_to_m15,
    validate_and_clean_ohlcv,
)


def test_detect_csv_delimiter(tmp_path: Path) -> None:
    comma_csv = tmp_path / "comma.csv"
    comma_csv.write_text("Date,Open,High,Low,Close,Volume\n", encoding="utf-8")
    semi_csv = tmp_path / "semi.csv"
    semi_csv.write_text("Date;Open;High;Low;Close;Volume\n", encoding="utf-8")

    assert detect_csv_delimiter(comma_csv) == ","
    assert detect_csv_delimiter(semi_csv) == ";"


def test_validate_and_clean_ohlcv_dedup_and_sanity() -> None:
    raw = pd.DataFrame(
        {
            "Date": [
                "2024-01-02 10:01:00",
                "2024-01-02 10:00:00",
                "2024-01-02 10:00:00",  # duplicate timestamp -> keep last
                "2024-01-02 10:02:00",  # invalid high < close
                "2024-01-02 10:03:00",  # negative volume
            ],
            "Open": [2000.0, 1999.0, 1999.5, 2001.0, 2002.0],
            "High": [2001.0, 2000.0, 2000.5, 2000.0, 2003.0],
            "Low": [1999.5, 1998.5, 1999.0, 1999.0, 2001.0],
            "Close": [2000.5, 1999.5, 2000.0, 2002.0, 2002.5],
            "Volume": [10.0, 5.0, 8.0, 12.0, -1.0],
        }
    )
    cleaned, stats = validate_and_clean_ohlcv(raw)
    assert len(cleaned) == 2
    assert stats["dropped_duplicate_timestamps"] == 1
    assert stats["dropped_invalid_ohlc_rows"] == 2
    assert cleaned["date"].is_monotonic_increasing
    # Kept last duplicate at 10:00:00 (open=1999.5, volume=8.0)
    assert cleaned.iloc[0]["open"] == pytest.approx(1999.5)
    assert cleaned.iloc[0]["volume"] == pytest.approx(8.0)


def test_normalize_timezone_europe_helsinki_to_utc() -> None:
    df = pd.DataFrame(
        {
            # Winter (EET = UTC+2): 01:00 -> 23:00 UTC prev day
            # Summer (EEST = UTC+3): 15:00 -> 12:00 UTC same day
            "date": ["2024-01-08 01:00:00", "2024-07-08 15:00:00"],
            "open": [2040.0, 2380.0],
            "high": [2041.0, 2382.0],
            "low": [2039.0, 2379.0],
            "close": [2040.5, 2381.0],
            "volume": [100.0, 150.0],
        }
    )
    out = normalize_timezone_and_filter(df)
    assert str(out["timestamp_utc"].iloc[0]) == "2024-01-07 23:00:00+00:00"
    assert str(out["timestamp_utc"].iloc[1]) == "2024-07-08 12:00:00+00:00"


def test_resample_to_m15_exact_ohlcv_no_ffill_and_drops_partial_tail() -> None:
    # Bucket 1: 08:00..08:14 complete; Bucket 2: 08:15..08:29 empty (gap);
    # Bucket 3: 08:30..08:44 complete; Bucket 4: 08:45..08:47 incomplete tail -> dropped
    rows = []
    for m in range(15):
        rows.append(
            {
                "timestamp_utc": pd.Timestamp(f"2024-01-02 08:{m:02d}:00+00:00"),
                "open": 2000.0 + m,
                "high": 2005.0 + m,
                "low": 1995.0 - m,
                "close": 2001.0 + m,
                "volume": 10.0,
            }
        )
    for m in range(30, 45):
        rows.append(
            {
                "timestamp_utc": pd.Timestamp(f"2024-01-02 08:{m:02d}:00+00:00"),
                "open": 2020.0,
                "high": 2022.0,
                "low": 2018.0,
                "close": 2021.0,
                "volume": 20.0,
            }
        )
    for m in range(45, 48):
        rows.append(
            {
                "timestamp_utc": pd.Timestamp(f"2024-01-02 08:{m:02d}:00+00:00"),
                "open": 2025.0,
                "high": 2026.0,
                "low": 2024.0,
                "close": 2025.5,
                "volume": 5.0,
            }
        )
    df_m1 = pd.DataFrame(rows)
    m15 = resample_to_m15(df_m1, drop_incomplete_tail=True)

    # Empty 08:15 bucket must NOT be forward-filled; partial 08:45 tail dropped
    assert len(m15) == 2
    assert m15["timestamp_utc"].iloc[0] == pd.Timestamp("2024-01-02 08:00:00+00:00")
    assert m15["timestamp_utc"].iloc[1] == pd.Timestamp("2024-01-02 08:30:00+00:00")
    assert m15["open"].iloc[0] == pytest.approx(2000.0)
    assert m15["high"].iloc[0] == pytest.approx(2019.0)
    assert m15["low"].iloc[0] == pytest.approx(1981.0)
    assert m15["close"].iloc[0] == pytest.approx(2015.0)
    assert m15["volume"].iloc[0] == pytest.approx(150.0)


def test_annotate_gaps_sessions_and_chronological_splits() -> None:
    df_m15 = pd.DataFrame(
        {
            "timestamp_utc": [
                pd.Timestamp("2023-12-29 21:45:00+00:00"),  # train, Rollover_OffHours
                pd.Timestamp("2023-12-29 22:00:00+00:00"),  # +15m normal
                pd.Timestamp("2024-01-02 07:00:00+00:00"),  # val, London, >24h holiday gap
                pd.Timestamp("2024-01-02 13:00:00+00:00"),  # val, London_NY_Overlap, +6h gap
                pd.Timestamp("2025-10-15 17:00:00+00:00"),  # test, New_York, huge outage gap
            ],
            "open": [2060.0, 2061.0, 2065.0, 2070.0, 4100.0],
            "high": [2062.0, 2063.0, 2068.0, 2075.0, 4110.0],
            "low": [2059.0, 2060.0, 2064.0, 2069.0, 4095.0],
            "close": [2061.0, 2062.0, 2067.0, 2074.0, 4105.0],
            "volume": [50.0, 40.0, 300.0, 500.0, 800.0],
        }
    )
    out = annotate_gaps_sessions_splits(df_m15)
    assert tuple(out.columns) == OUTPUT_COLUMNS
    assert out["split"].tolist() == ["train", "train", "val", "val", "test"]
    assert out["session"].tolist() == [
        "Rollover_OffHours",
        "Rollover_OffHours",
        "London",
        "London_NY_Overlap",
        "New_York",
    ]
    assert out["is_gap_boundary"].tolist() == [True, False, True, True, True]
    assert out["is_weekend_open"].tolist() == [False, False, True, False, True]


def test_assign_utc_session_covers_all_24_hours() -> None:
    hours = pd.Series(list(range(24)))
    sessions = assign_utc_session(hours)
    assert sessions.notna().all()
    assert set(sessions.unique()) == {
        "Asian",
        "London",
        "London_NY_Overlap",
        "New_York",
        "Rollover_OffHours",
    }
