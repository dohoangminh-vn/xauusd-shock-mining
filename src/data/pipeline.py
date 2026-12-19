"""Stage 1 orchestrator: raw CSV -> data/processed/xauusd_clean.csv (wiring implemented).

The orchestration (call order, contract validation, saving, run metadata) is done; TV1 fills
in the functions it calls. Run with ``python -m src.pipeline data``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import CLEAN_M15_PATH, DATA_RAW_DIR, RESULTS_METRICS_DIR
from src.data.calendar import add_gap_columns, assign_session
from src.data.loader import find_raw_file, load_raw_ohlcv
from src.data.quality import audit_raw_quality, enforce_ohlc_sanity
from src.data.resample import filter_study_window, localize_to_utc, resample_m1_to_m15
from src.utils.io import save_json, save_table, write_run_metadata
from src.utils.schemas import validate_clean
from src.utils.splits import assign_split

CLEAN_COLUMN_ORDER = [
    "timestamp_utc", "open", "high", "low", "close", "volume",
    "prev_gap_min", "is_gap_boundary", "is_weekend_open", "session", "split",
]


def build_clean_m15(raw: pd.DataFrame, source_timeframe: str) -> pd.DataFrame:
    """Transform only the selected M1 Kaggle source into clean M15 bars."""
    if source_timeframe != "M1":
        raise ValueError("Only XAU_1m_data.csv (M1) is supported; M15/raw alternatives are disabled.")
    df, _ = enforce_ohlc_sanity(raw)
    df = localize_to_utc(df)
    df = filter_study_window(df)
    df = resample_m1_to_m15(df)
    df = add_gap_columns(df)
    df["session"] = assign_session(df["timestamp_utc"]).to_numpy()
    df["split"] = assign_split(df["timestamp_utc"]).to_numpy()
    df = df[df["split"] != "out_of_range"].reset_index(drop=True)
    return validate_clean(df[CLEAN_COLUMN_ORDER])


def run_data_prep(raw_dir: Path = DATA_RAW_DIR, output_path: Optional[Path] = CLEAN_M15_PATH) -> pd.DataFrame:
    raw_path, timeframe = find_raw_file(raw_dir)
    raw = load_raw_ohlcv(raw_path)
    save_json(audit_raw_quality(raw), RESULTS_METRICS_DIR / "data_raw_audit.json")
    clean = build_clean_m15(raw, timeframe)
    if output_path is not None:
        save_table(clean, output_path)
        write_run_metadata("data", {"source": raw_path.name, "rows": len(clean),
                                    "split_counts": clean["split"].value_counts().to_dict()})
    return clean
