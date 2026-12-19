"""Ex-post shape descriptors of each shock event. Owner: TV2 — Vũ Thế Anh (24022261).

These descriptors use bars AFTER the event (they describe what happened) — they are for
knowledge discovery / slicing only, NEVER model inputs.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.config import LABEL_HORIZON_BARS, MORPHOLOGY_POST_BARS

MORPHOLOGY_COLUMNS = (
    "cum_move_atr",          # |C_end+H - C_start| / ATR(start)
    "max_excursion_atr",     # max |C - C_start| over the event window / ATR(start)
    "path_efficiency",       # net move / sum |dC| over the window
    "upper_wick_share",      # mean upper wick / range over event bars
    "lower_wick_share",      # mean lower wick / range over event bars
    "duration_bars",         # n_bars of the event
    "reversion_ratio",       # share of the peak move given back within MORPHOLOGY_POST_BARS
)


def extract_event_morphology(
    df_labeled: pd.DataFrame,
    events: pd.DataFrame,
    horizon: int = LABEL_HORIZON_BARS,
    post_bars: int = MORPHOLOGY_POST_BARS,
) -> pd.DataFrame:
    """One row per event: ``shock_event_id, split, session_at_start`` + ``MORPHOLOGY_COLUMNS``.

    ``events`` is the table from ``src.labeling.events.build_event_table``.
    Windows must not cross a gap boundary (truncate at the boundary). All ratios are
    scale-invariant (ATR- or range-normalised).

    Acceptance: ``tests/test_tv2_unsupervised.py::test_extract_event_morphology_shape``.
    """
    rows=[]
    for e in events.itertuples(index=False):
        s,eidx=int(e.start_idx),int(e.end_idx); atr=float(df_labeled.iloc[s].atr_causal)
        if not np.isfinite(atr) or atr<=0: atr=1.0
        stop=min(len(df_labeled)-1,eidx+horizon)
        # Truncate descriptive windows at the first discontinuity after event start.
        gaps=df_labeled.is_gap_boundary.to_numpy(dtype=bool)
        crossed=np.flatnonzero(gaps[s+1:stop+1])
        if len(crossed): stop=s+int(crossed[0])
        close=df_labeled.close.to_numpy(dtype=float); start=float(close[s]); path=close[s:stop+1]
        moves=np.abs(path-start); peak=float(moves.max()) if len(moves) else 0.
        net=float(abs(path[-1]-start)) if len(path) else 0.
        distance=np.abs(np.diff(path)).sum()
        bars=df_labeled.iloc[s:min(eidx+1,stop+1)]
        candle_range=(bars.high-bars.low).replace(0,np.nan)
        upper=bars.high-pd.concat([bars.open,bars.close],axis=1).max(axis=1)
        lower=pd.concat([bars.open,bars.close],axis=1).min(axis=1)-bars.low
        post_end=min(len(df_labeled)-1,stop+post_bars)
        if post_end>stop:
            post_idx=np.arange(stop+1,post_end+1); cut=np.flatnonzero(gaps[post_idx])
            if len(cut): post_end=int(post_idx[cut[0]])-1
        later=abs(float(close[post_end]-close[s])) if post_end>stop else net
        rows.append({"shock_event_id":int(e.shock_event_id),"split":e.split,"session_at_start":e.session_at_start,
            "cum_move_atr":net/atr,"max_excursion_atr":peak/atr,"path_efficiency":net/distance if distance else 0.,
            "upper_wick_share":float((upper/candle_range).fillna(0).mean()) if len(bars) else 0.,
            "lower_wick_share":float((lower/candle_range).fillna(0).mean()) if len(bars) else 0.,
            "duration_bars":int(e.n_bars),"reversion_ratio":float(np.clip((peak-later)/peak,0,1)) if peak else 0.})
    return pd.DataFrame(rows,columns=["shock_event_id","split","session_at_start",*MORPHOLOGY_COLUMNS])
