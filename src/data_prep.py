"""Stage 1: Data ingestion, OHLCV validation, M1->M15 resampling, and session tagging.

Owner: TV1 — Đỗ Hoàng Minh (24022399)

Input:
    data/raw/XAU_1m_data.csv (or optional data/raw/XAU_15m_data.csv)
    Columns: Date, Open, High, Low, Close, Volume (comma-delimited, Europe/Helsinki MT4 time)

Output contract -> data/processed/xauusd_clean.csv:
    - timestamp_utc (ISO-8601 UTC datetime, strictly increasing, unique)
    - open, high, low, close, volume (float64; volume = tick volume)
    - prev_gap_min (float64: minutes since previous M15 bar; NaN on row 0)
    - is_gap_boundary (bool: True on row 0 or if prev_gap_min >= GAP_THRESHOLD_MINUTES)
    - is_weekend_open (bool: True on first bar after weekend/holiday/outage break >= 24h)
    - session (str: Asian | London | London_NY_Overlap | New_York | Rollover_OffHours)
    - split (str: train | val | test)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    BAR_MINUTES,
    CLEAN_M15_PATH,
    DATA_END_UTC,
    DATA_RAW_DIR,
    DATA_START_UTC,
    GAP_THRESHOLD_MINUTES,
    RAW_M1_FILENAME,
    RAW_M15_FILENAME,
    RAW_TIMEZONE,
    RESAMPLE_RULE,
    RESULTS_METRICS_DIR,
    TARGET_TIMEZONE,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    UTC_SESSIONS,
    VAL_END,
    VAL_START,
)

REQUIRED_OHLCV_COLS = ("date", "open", "high", "low", "close", "volume")
OUTPUT_COLUMNS = (
    "timestamp_utc",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "prev_gap_min",
    "is_gap_boundary",
    "is_weekend_open",
    "session",
    "split",
)


def detect_csv_delimiter(csv_path: Path) -> str:
    """Inspect the header line of a CSV file and return ',' or ';'."""
    with csv_path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
    return ";" if header.count(";") > header.count(",") else ","


def validate_and_clean_ohlcv(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Enforce schema, monotonicity, deduplication, and OHLCV sanity constraints."""
    cleaned = df.copy()
    cleaned.columns = [str(c).strip().lower() for c in cleaned.columns]

    missing_cols = [c for c in REQUIRED_OHLCV_COLS if c not in cleaned.columns]
    if missing_cols:
        raise ValueError(f"Raw CSV missing required columns: {missing_cols}")

    cleaned = cleaned.loc[:, list(REQUIRED_OHLCV_COLS)]
    n_raw = len(cleaned)

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    for col in ("open", "high", "low", "close", "volume"):
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype("float64")

    null_mask = cleaned.isna().any(axis=1)
    n_null_rows = int(null_mask.sum())
    if n_null_rows:
        cleaned = cleaned.loc[~null_mask].copy()

    cleaned = cleaned.sort_values("date", kind="mergesort")
    dup_mask = cleaned["date"].duplicated(keep="last")
    n_duplicate_ts = int(dup_mask.sum())
    if n_duplicate_ts:
        cleaned = cleaned.loc[~dup_mask].copy()

    max_oc = np.maximum(cleaned["open"], cleaned["close"])
    min_oc = np.minimum(cleaned["open"], cleaned["close"])
    valid_ohlc = (
        (cleaned["open"] > 0.0)
        & (cleaned["high"] > 0.0)
        & (cleaned["low"] > 0.0)
        & (cleaned["close"] > 0.0)
        & (cleaned["volume"] >= 0.0)
        & (cleaned["high"] >= max_oc)
        & (cleaned["low"] <= min_oc)
    )
    n_invalid_ohlc = int((~valid_ohlc).sum())
    if n_invalid_ohlc:
        cleaned = cleaned.loc[valid_ohlc].copy()

    cleaned = cleaned.reset_index(drop=True)
    stats = {
        "raw_rows": n_raw,
        "dropped_null_rows": n_null_rows,
        "dropped_duplicate_timestamps": n_duplicate_ts,
        "dropped_invalid_ohlc_rows": n_invalid_ohlc,
        "valid_rows": len(cleaned),
    }
    return cleaned, stats


def load_raw_ohlcv(
    raw_dir: Path = DATA_RAW_DIR,
) -> Tuple[pd.DataFrame, str, Dict[str, Any]]:
    """Load raw Kaggle OHLCV CSV (prefers M15 if present, else M1) with lowercase columns.

    Returns:
        Tuple of (dataframe, source_timeframe, load_audit) where source_timeframe is
        'M15' or 'M1'.
    """
    m15_path = raw_dir / RAW_M15_FILENAME
    m1_path = raw_dir / RAW_M1_FILENAME

    if m15_path.exists():
        csv_path, source_tf = m15_path, "M15"
    elif m1_path.exists():
        csv_path, source_tf = m1_path, "M1"
    else:
        raise FileNotFoundError(
            f"Neither {m15_path.name} nor {m1_path.name} found in {raw_dir}. "
            "Run `python scripts/download_data.py` first."
        )

    delimiter = detect_csv_delimiter(csv_path)
    df_raw = pd.read_csv(csv_path, sep=delimiter)
    df_clean, stats = validate_and_clean_ohlcv(df_raw)

    audit: Dict[str, Any] = {
        "source_file": csv_path.name,
        "source_timeframe": source_tf,
        "detected_delimiter": delimiter,
        "raw_min_timestamp": str(df_clean["date"].iloc[0]),
        "raw_max_timestamp": str(df_clean["date"].iloc[-1]),
        **stats,
    }
    return df_clean, source_tf, audit


def normalize_timezone_and_filter(
    df: pd.DataFrame,
    raw_tz: str = RAW_TIMEZONE,
    target_tz: str = TARGET_TIMEZONE,
    start_utc: str = DATA_START_UTC,
    end_utc: str = DATA_END_UTC,
) -> pd.DataFrame:
    """Localize MT4 server timestamps (Europe/Helsinki), convert to UTC, and slice study window."""
    work = df.copy()
    start_ts = pd.Timestamp(start_utc)
    end_ts = pd.Timestamp(end_utc)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize(target_tz)
    else:
        start_ts = start_ts.tz_convert(target_tz)
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize(target_tz)
    else:
        end_ts = end_ts.tz_convert(target_tz)

    dt = pd.to_datetime(work["date"])
    if dt.dt.tz is None:
        # Fast, lossless +/- 2-day buffer before tz_localize on multi-million-row M1 files
        buf_start = start_ts.tz_localize(None) - pd.Timedelta(days=2)
        buf_end = end_ts.tz_localize(None) + pd.Timedelta(days=2)
        keep_buf = (dt >= buf_start) & (dt <= buf_end)
        work = work.loc[keep_buf].copy()
        dt = dt.loc[keep_buf]
        ts_utc = dt.dt.tz_localize(raw_tz, ambiguous="raise", nonexistent="raise").dt.tz_convert(
            target_tz
        )
    else:
        ts_utc = dt.dt.tz_convert(target_tz)

    work = work.drop(columns=["date"])
    work.insert(0, "timestamp_utc", ts_utc)

    in_window = (work["timestamp_utc"] >= start_ts) & (work["timestamp_utc"] <= end_ts)
    work = work.loc[in_window].sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    return work


def resample_to_m15(
    df_m1: pd.DataFrame,
    rule: str = RESAMPLE_RULE,
    drop_incomplete_tail: bool = True,
) -> pd.DataFrame:
    """Deterministically resample M1 OHLCV to M15 (left-labeled, left-closed) without forward-fill."""
    if df_m1.empty:
        raise ValueError("Cannot resample an empty M1 dataframe.")

    indexed = df_m1.set_index("timestamp_utc").sort_index()
    last_m1_ts = indexed.index[-1]

    m15 = indexed.resample(rule, label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    m15 = m15.dropna(subset=["open", "high", "low", "close"])

    if drop_incomplete_tail and not m15.empty:
        last_bucket_start = m15.index[-1]
        expected_final_minute = last_bucket_start + pd.Timedelta(minutes=BAR_MINUTES - 1)
        if last_m1_ts < expected_final_minute:
            m15 = m15.iloc[:-1]

    m15 = m15.reset_index()
    return m15


def assign_utc_session(hours: pd.Series) -> pd.Series:
    """Map UTC hour [0..23] to mutually exclusive trading session labels from UTC_SESSIONS."""
    sessions = pd.Series(index=hours.index, dtype="object")
    for session_name, (start_h, end_h) in UTC_SESSIONS.items():
        mask = (hours >= start_h) & (hours < end_h)
        sessions.loc[mask] = session_name
    if sessions.isna().any():
        bad_hours = sorted(hours.loc[sessions.isna()].unique().tolist())
        raise ValueError(f"Unmapped UTC hours found: {bad_hours}")
    return sessions


def annotate_gaps_sessions_splits(
    df_m15: pd.DataFrame,
    gap_threshold_min: int = GAP_THRESHOLD_MINUTES,
) -> pd.DataFrame:
    """Add prev_gap_min, is_gap_boundary, is_weekend_open, UTC session label, and split column."""
    work = df_m15.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    ts = pd.to_datetime(work["timestamp_utc"], utc=True)
    if ts.duplicated().any():
        raise ValueError("Duplicate timestamp_utc values detected in M15 dataframe.")

    prev_gap_min = ts.diff().dt.total_seconds() / 60.0
    is_gap_boundary = prev_gap_min.isna() | (prev_gap_min >= float(gap_threshold_min))
    is_weekend_open = prev_gap_min.ge(24.0 * 60.0).fillna(False)
    session = assign_utc_session(ts.dt.hour)

    train_start, train_end = pd.Timestamp(TRAIN_START), pd.Timestamp(TRAIN_END)
    val_start, val_end = pd.Timestamp(VAL_START), pd.Timestamp(VAL_END)
    test_start, test_end = pd.Timestamp(TEST_START), pd.Timestamp(TEST_END)

    split = pd.Series(index=work.index, dtype="object")
    split.loc[(ts >= train_start) & (ts <= train_end)] = "train"
    split.loc[(ts >= val_start) & (ts <= val_end)] = "val"
    split.loc[(ts >= test_start) & (ts <= test_end)] = "test"
    if split.isna().any():
        bad_ts = ts.loc[split.isna()]
        raise ValueError(
            f"{len(bad_ts)} bars fall outside configured train/val/test boundaries "
            f"(min={bad_ts.min()}, max={bad_ts.max()})."
        )

    work["timestamp_utc"] = ts
    work["prev_gap_min"] = prev_gap_min.astype("float64")
    work["is_gap_boundary"] = is_gap_boundary.astype(bool)
    work["is_weekend_open"] = is_weekend_open.astype(bool)
    work["session"] = session.astype(str)
    work["split"] = split.astype(str)

    return work.loc[:, list(OUTPUT_COLUMNS)]


def build_clean_audit(df_clean: pd.DataFrame, load_audit: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize cleaned M15 dataset statistics for reproducible logging."""
    ts = df_clean["timestamp_utc"]
    gaps = df_clean["prev_gap_min"].dropna()
    max_gap_idx = int(df_clean["prev_gap_min"].idxmax())
    max_gap_prev_ts = str(ts.iloc[max_gap_idx - 1])
    max_gap_curr_ts = str(ts.iloc[max_gap_idx])
    max_gap_hours = round(float(df_clean["prev_gap_min"].iloc[max_gap_idx]) / 60.0, 2)

    split_counts = {k: int(v) for k, v in df_clean["split"].value_counts().items()}
    total = len(df_clean)
    split_ratios = {k: round(v / total, 4) for k, v in split_counts.items()}

    return {
        "load_audit": load_audit,
        "clean_m15": {
            "total_bars": total,
            "min_timestamp_utc": str(ts.iloc[0]),
            "max_timestamp_utc": str(ts.iloc[-1]),
            "close_min_usd": round(float(df_clean["close"].min()), 3),
            "close_max_usd": round(float(df_clean["close"].max()), 3),
            "bars_by_year": {str(k): int(v) for k, v in ts.dt.year.value_counts().sort_index().items()},
            "bars_by_split": split_counts,
            "split_ratios": split_ratios,
            "bars_by_session": {str(k): int(v) for k, v in df_clean["session"].value_counts().items()},
            "gap_summary": {
                "normal_15m_bars": int((gaps == float(BAR_MINUTES)).sum()),
                "minor_missing_30_to_44m": int(((gaps > float(BAR_MINUTES)) & (gaps < float(GAP_THRESHOLD_MINUTES))).sum()),
                "gap_boundaries_ge_45m": int(df_clean["is_gap_boundary"].sum()),
                "weekend_holiday_outage_ge_24h": int(df_clean["is_weekend_open"].sum()),
                "largest_gap_hours": max_gap_hours,
                "largest_gap_prev_utc": max_gap_prev_ts,
                "largest_gap_curr_utc": max_gap_curr_ts,
            },
        },
    }


def run_data_prep(
    raw_dir: Path = DATA_RAW_DIR,
    output_path: Optional[Path] = CLEAN_M15_PATH,
    audit_path: Optional[Path] = RESULTS_METRICS_DIR / "data_prep_audit.json",
) -> pd.DataFrame:
    """Execute end-to-end Stage 1 preprocessing and persist xauusd_clean.csv + audit JSON."""
    df_raw, source_tf, load_audit = load_raw_ohlcv(raw_dir=raw_dir)
    df_utc = normalize_timezone_and_filter(df_raw)

    if source_tf == "M1":
        df_m15 = resample_to_m15(df_utc, rule=RESAMPLE_RULE, drop_incomplete_tail=True)
    else:
        df_m15 = df_utc

    df_clean = annotate_gaps_sessions_splits(df_m15, gap_threshold_min=GAP_THRESHOLD_MINUTES)
    audit = build_clean_audit(df_clean, load_audit)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(output_path, index=False)
        print(f"[OK] Saved cleaned M15 dataset: {output_path} ({len(df_clean):,} bars)")

    if audit_path is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"[OK] Saved Stage 1 audit report: {audit_path}")

    return df_clean


if __name__ == "__main__":
    run_data_prep()
