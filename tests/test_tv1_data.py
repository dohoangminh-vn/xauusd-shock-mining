"""TV1 acceptance tests — Stage 1 data preparation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.calendar import add_gap_columns, assign_session
from src.data.loader import detect_csv_delimiter, load_raw_ohlcv
from src.data.pipeline import build_clean_m15
from src.data.quality import audit_raw_quality, enforce_ohlc_sanity
from src.data.resample import filter_study_window, localize_to_utc, resample_m1_to_m15
from src.utils.synthetic import make_synthetic_m1

pytestmark = pytest.mark.tv1


def _raw_csv(tmp_path, sep=","):
    raw = make_synthetic_m1(n_days=3)
    raw = pd.concat([raw, raw.iloc[[10]]]).sample(frac=1.0, random_state=0)   # duplicate + shuffle
    path = tmp_path / "XAU_1m_data.csv"
    raw.to_csv(path, index=False, sep=sep)
    return path, raw


@pytest.mark.parametrize("sep", [",", ";"])
def test_detect_csv_delimiter(tmp_path, sep):
    path, _ = _raw_csv(tmp_path, sep)
    assert detect_csv_delimiter(path) == sep


def test_load_raw_ohlcv(tmp_path):
    path, raw = _raw_csv(tmp_path)
    df = load_raw_ohlcv(path)
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"]) and df["timestamp"].dt.tz is None
    assert df["timestamp"].is_monotonic_increasing and df["timestamp"].is_unique
    assert len(df) == raw["Date"].nunique()


def _bad_frame():
    ts = pd.date_range("2024-01-02 01:00", periods=6, freq="1min")
    return pd.DataFrame({
        "timestamp": ts.insert(6, ts[2]),
        "open":  [10, 10, 10, 10, -1, 10, 10],
        "high":  [11, 11,  9, 11, 11, 11, 11],   # row 2: high < open
        "low":   [9,   9,  8, 12,  9,  9,  9],   # row 3: low > open
        "close": [10, 10, 10, 10, 10, np.nan, 10],
        "volume": [1, 1, 1, 1, 1, 1, -5],
    })


def test_audit_raw_quality_counts_violations():
    report = audit_raw_quality(_bad_frame())
    assert report["n_rows"] == 7
    assert report["n_duplicate_timestamps"] == 1
    assert report["n_high_below_body"] >= 1 and report["n_low_above_body"] >= 1
    assert report["n_nonpositive_price"] >= 1 and report["n_negative_volume"] == 1
    assert report["n_null"] >= 1


def test_enforce_ohlc_sanity_drops_bad_rows():
    clean, reasons = enforce_ohlc_sanity(_bad_frame())
    assert len(clean) == 2 and sum(reasons.values()) >= 5


def test_localize_to_utc_handles_dst():
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2024-07-01 03:00", "2024-01-15 02:00"]),
                       "close": [1.0, 1.0]})
    out = localize_to_utc(df)
    assert "timestamp" not in out.columns
    assert out["timestamp_utc"].tolist() == [pd.Timestamp("2024-07-01 00:00", tz="UTC"),
                                             pd.Timestamp("2024-01-15 00:00", tz="UTC")]


def test_filter_study_window_inclusive():
    ts = pd.to_datetime(["2020-12-31 23:59", "2021-01-01 00:00", "2026-02-27 23:59", "2026-02-28 00:00"], utc=True)
    out = filter_study_window(pd.DataFrame({"timestamp_utc": ts, "close": 1.0}))
    assert out["timestamp_utc"].tolist() == list(ts[1:3])


def test_resample_m1_to_m15_ohlcv_and_no_ffill():
    ts = pd.date_range("2024-01-02 10:00", periods=15, freq="1min", tz="UTC").append(
        pd.date_range("2024-01-02 10:30", periods=2, freq="1min", tz="UTC"))
    n = len(ts)
    df = pd.DataFrame({"timestamp_utc": ts, "open": np.arange(n) + 100.0, "high": np.arange(n) + 101.0,
                       "low": np.arange(n) + 99.0, "close": np.arange(n) + 100.5, "volume": np.ones(n)})
    out = resample_m1_to_m15(df)
    assert out["timestamp_utc"].tolist() == [pd.Timestamp("2024-01-02 10:00", tz="UTC"),
                                             pd.Timestamp("2024-01-02 10:30", tz="UTC")]   # no 10:15 bar
    first = out.iloc[0]
    assert (first["open"], first["high"], first["low"], first["close"], first["volume"]) == (100.0, 115.0, 99.0, 114.5, 15.0)


def test_add_gap_columns():
    ts = pd.to_datetime(["2024-01-05 20:30", "2024-01-05 20:45", "2024-01-05 22:00",
                         "2024-01-08 00:00", "2024-01-08 00:15"], utc=True)
    out = add_gap_columns(pd.DataFrame({"timestamp_utc": ts}))
    assert np.isnan(out["prev_gap_min"].iloc[0])
    assert out["prev_gap_min"].iloc[1:].tolist() == [15.0, 75.0, 3000.0, 15.0]
    assert out["is_gap_boundary"].tolist() == [True, False, True, True, False]
    assert out["is_weekend_open"].tolist() == [False, False, False, True, False]


def test_assign_session_boundaries():
    ts = pd.Series(pd.to_datetime(["2024-01-02 06:45", "2024-01-02 07:00", "2024-01-02 12:00",
                                   "2024-01-02 16:00", "2024-01-02 21:00", "2024-01-02 23:45"], utc=True))
    assert assign_session(ts).tolist() == ["Asian", "London", "London_NY_Overlap", "New_York",
                                           "Rollover_OffHours", "Rollover_OffHours"]


def test_build_clean_m15_end_to_end(tmp_path):
    path, _ = _raw_csv(tmp_path)
    clean = build_clean_m15(load_raw_ohlcv(path), "M1")      # validates the contract internally
    assert (clean["split"] == "val").all()                   # synthetic dates are in 2024
    assert clean["is_gap_boundary"].sum() >= 3              # daily maintenance breaks
