"""Stage 2A orchestrator: xauusd_clean.csv -> xauusd_labeled.csv (+ thresholds, events). Wiring implemented."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import CLEAN_M15_PATH, LABEL_HORIZON_BARS, LABEL_THRESHOLDS_PATH, LABELED_M15_PATH, SHOCK_EVENTS_PATH
from src.labeling.atr import causal_atr
from src.labeling.events import build_event_table, segment_events
from src.labeling.forward import forward_efficiency, forward_magnitude, forward_window_valid
from src.labeling.thresholds import apply_shock_labels, fit_shock_thresholds
from src.utils.io import load_clean, save_json, save_table, write_run_metadata
from src.utils.schemas import validate_clean, validate_labeled


def build_labeled(df_clean: pd.DataFrame, horizon: int = LABEL_HORIZON_BARS):
    """Pure transformation: returns ``(df_labeled, thresholds)``."""
    df = validate_clean(df_clean).copy()
    atr = causal_atr(df)
    metrics = pd.DataFrame(
        {
            "atr_causal": atr,
            "fwd_magnitude": forward_magnitude(df, atr, horizon),
            "fwd_efficiency": forward_efficiency(df, horizon),
            "label_valid": forward_window_valid(df, atr, horizon).astype(bool),
        },
        index=df.index,
    )
    thresholds = fit_shock_thresholds(metrics, df["split"].eq("train"), horizon=horizon)
    df = pd.concat([df, metrics], axis=1)
    df["y_shock"] = apply_shock_labels(metrics, thresholds).astype("float64")
    df["shock_event_id"] = segment_events(df["y_shock"], df["is_gap_boundary"]).astype("int64")
    return validate_labeled(df), thresholds


def run_labeling(input_path: Path = CLEAN_M15_PATH, output_path: Optional[Path] = LABELED_M15_PATH) -> pd.DataFrame:
    labeled, thresholds = build_labeled(load_clean(input_path))
    if output_path is not None:
        save_table(labeled, output_path)
        save_table(build_event_table(labeled), SHOCK_EVENTS_PATH)
        save_json(thresholds.to_dict(), LABEL_THRESHOLDS_PATH)
        pos = labeled[labeled["label_valid"]].groupby("split")["y_shock"].mean().round(4).to_dict()
        write_run_metadata("label", {"thresholds": thresholds.to_dict(), "positive_rate": pos})
    return labeled
