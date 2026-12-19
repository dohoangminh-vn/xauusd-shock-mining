"""Group consecutive shock bars into events. Owner: TV2 — Vũ Thế Anh (24022261)."""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.config import LABEL_HORIZON_BARS


def segment_events(y_shock: pd.Series, is_gap_boundary: pd.Series) -> pd.Series:
    """``shock_event_id``: -1 where ``y_shock != 1`` (incl. NaN); each maximal run of
    consecutive ``y_shock == 1`` rows gets a new id 0, 1, 2, ... in time order. A gap boundary
    inside a run starts a NEW event. Returns int64.

    Example: y = [0,1,1,0,1,NaN,1,1], gaps all False -> [-1,0,0,-1,1,-1,2,2].
    Acceptance: ``test_segment_events_worked_example``.
    """
    if len(y_shock) != len(is_gap_boundary): raise ValueError("label and gap arrays must have equal length")
    y = pd.Series(y_shock).reset_index(drop=True)
    gaps = pd.Series(is_gap_boundary).fillna(False).astype(bool).reset_index(drop=True)
    positive = y.eq(1.0)
    starts = positive & (~positive.shift(1, fill_value=False) | gaps)
    ids = starts.cumsum().sub(1).where(positive, -1).astype("int64")
    return pd.Series(ids.to_numpy(), index=y_shock.index, name="shock_event_id")


def build_event_table(df_labeled: pd.DataFrame, horizon: int = LABEL_HORIZON_BARS) -> pd.DataFrame:
    """One row per ``shock_event_id`` >= 0 (saved to ``config.SHOCK_EVENTS_PATH``).

    Columns (row positions refer to ``df_labeled`` row order, 0-based):
    ``shock_event_id, start_idx, end_idx, start_ts, end_ts, n_bars, split, session_at_start,
    direction (+1/-1), peak_idx, peak_move_atr``.

    ``peak_idx`` = row in ``[start_idx + 1, end_idx + horizon]`` where ``|C - C_start|`` is
    maximal (the realised extreme the alert should precede). Detection lead time (TV4) is
    measured as ``peak_idx - first_alert_idx``.
    """
    rows = []
    event_ids = df_labeled.loc[df_labeled["shock_event_id"] >= 0, "shock_event_id"].unique()
    for eid in event_ids:
        ix = np.flatnonzero(df_labeled["shock_event_id"].to_numpy() == eid)
        start, end = int(ix[0]), int(ix[-1])
        stop = min(len(df_labeled)-1, end+horizon)
        close0 = float(df_labeled.iloc[start]["close"])
        candidates = np.arange(start+1, stop+1)
        if not len(candidates): candidates = np.array([start])
        moves = df_labeled.iloc[candidates]["close"].to_numpy(dtype=float)-close0
        peak_idx = int(candidates[np.argmax(np.abs(moves))])
        move = float(df_labeled.iloc[peak_idx]["close"]-close0)
        atr = df_labeled.iloc[start].get("atr_causal", np.nan)
        rows.append({"shock_event_id": int(eid), "start_idx": start, "end_idx": end,
            "start_ts": df_labeled.iloc[start]["timestamp_utc"], "end_ts": df_labeled.iloc[end]["timestamp_utc"],
            "n_bars": int(len(ix)), "split": df_labeled.iloc[start]["split"],
            "session_at_start": df_labeled.iloc[start]["session"], "direction": int(np.sign(move)),
            "peak_idx": peak_idx, "peak_move_atr": abs(move)/atr if pd.notna(atr) and atr > 0 else np.nan})
    return pd.DataFrame(rows, columns=["shock_event_id", "start_idx", "end_idx", "start_ts", "end_ts", "n_bars", "split", "session_at_start", "direction", "peak_idx", "peak_move_atr"])
