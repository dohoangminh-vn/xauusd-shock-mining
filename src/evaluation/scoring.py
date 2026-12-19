"""Glue: score one ScoredOutput on its evaluation rows with both metric levels (implemented)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.evaluation.candle import compute_candle_metrics
from src.evaluation.event import compute_event_metrics, events_from_frame


def evaluate_output(df_eval: pd.DataFrame, output) -> Dict[str, float]:
    """Candle metrics on ``label_valid`` rows + event metrics on the full evaluation window."""
    df_eval = df_eval.reset_index(drop=True)
    valid = df_eval["label_valid"].to_numpy()
    scores = np.asarray(output.scores, dtype=float)
    alerts = np.asarray(output.alerts, dtype=int)
    candle = compute_candle_metrics(
        df_eval.loc[valid, "y_shock"].to_numpy().astype(int), scores[valid], alerts[valid]
    )
    event = compute_event_metrics(alerts, events_from_frame(df_eval), df_eval["timestamp_utc"])
    return {**{f"candle_{k}": v for k, v in candle.items()}, **{f"event_{k}": v for k, v in event.items()},
            "threshold": float(output.threshold)}
