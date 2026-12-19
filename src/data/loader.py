"""Stage 1.1 — Read the raw Kaggle/MT4 CSV. Owner: TV1 — Đỗ Hoàng Minh (24022399)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config import DATA_RAW_DIR, RAW_COLUMNS, RAW_M1_FILENAME, RAW_M15_FILENAME


def detect_csv_delimiter(csv_path: Path) -> str:
    """Inspect the header line of a CSV file and return ``','`` or ``';'`` (implemented)."""
    with Path(csv_path).open("r", encoding="utf-8") as fh:
        header = fh.readline()
    return ";" if header.count(";") > header.count(",") else ","


def find_raw_file(raw_dir: Path = DATA_RAW_DIR) -> Tuple[Path, str]:
    """Return ``(path, timeframe)`` preferring the M15 file, else the M1 file (implemented)."""
    for name, tf in ((RAW_M15_FILENAME, "M15"), (RAW_M1_FILENAME, "M1")):
        path = Path(raw_dir) / name
        if path.exists():
            return path, tf
    raise FileNotFoundError(
        f"No {RAW_M15_FILENAME} or {RAW_M1_FILENAME} in {raw_dir}. Run: python scripts/download_data.py"
    )


def load_raw_ohlcv(csv_path: Path) -> pd.DataFrame:
    """Read the raw CSV into a tidy frame.

    Spec
    ----
    * Delimiter: ``detect_csv_delimiter``. Expected header: ``config.RAW_COLUMNS``.
    * Output columns (lowercase): ``timestamp, open, high, low, close, volume``.
    * ``timestamp`` is **naive** server time (Europe/Helsinki) — do NOT localize here.
      Parse with an explicit ``format=`` once you have confirmed the real format
      (``head -3 data/raw/XAU_1m_data.csv``); log the format in research_log.md.
    * ``open..close`` float64, ``volume`` float64.
    * Sorted by ``timestamp``; exact duplicate timestamps dropped (keep='first').

    Acceptance: ``tests/test_tv1_data.py::test_load_raw_ohlcv``.
    """
    path = Path(csv_path)
    df = pd.read_csv(path, sep=detect_csv_delimiter(path))
    expected = list(RAW_COLUMNS)
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"Missing raw columns in {path}: {sorted(missing)}")
    df = df[expected].rename(columns={"Date": "timestamp", "Open": "open", "High": "high",
                                     "Low": "low", "Close": "close", "Volume": "volume"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
    return (df.sort_values("timestamp", kind="stable")
              .drop_duplicates("timestamp", keep="first").reset_index(drop=True))


__all__ = ["RAW_COLUMNS", "detect_csv_delimiter", "find_raw_file", "load_raw_ohlcv"]
