"""Event-level metrics (time-series view). Owner: TV4 — Hoàng Tuấn Anh (24022249).

Positions are 0-based row positions INSIDE the evaluated frame.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.config import EVENT_MATCH_TOLERANCE_BARS, LABEL_HORIZON_BARS


def events_from_frame(df_eval: pd.DataFrame, horizon: int = LABEL_HORIZON_BARS) -> pd.DataFrame:
    """``start_idx, end_idx, peak_idx`` for each ``shock_event_id >= 0`` in ``df_eval``
    (same peak definition as ``src.labeling.events.build_event_table``, needs ``close``)."""
    rows=[]; ids=df_eval.shock_event_id.to_numpy()
    for eid in pd.unique(ids[ids>=0]):
        ix=np.flatnonzero(ids==eid); start,end=int(ix[0]),int(ix[-1]); stop=min(len(df_eval)-1,end+horizon)
        candidates=np.arange(start+1,stop+1)
        if not len(candidates): candidates=np.array([start])
        delta=df_eval.iloc[candidates].close.to_numpy(dtype=float)-float(df_eval.iloc[start].close)
        rows.append({"shock_event_id":int(eid),"start_idx":start,"end_idx":end,"peak_idx":int(candidates[np.argmax(np.abs(delta))])})
    return pd.DataFrame(rows,columns=["shock_event_id","start_idx","end_idx","peak_idx"])


def alert_episodes(alerts: np.ndarray) -> pd.DataFrame:
    """Maximal runs of consecutive 1s -> ``start_idx, end_idx``.

    Example: [0,1,1,0,1] -> [(1,2), (4,4)].
    """
    a=np.asarray(alerts,dtype=bool); starts=np.flatnonzero(a&~np.r_[False,a[:-1]]); ends=np.flatnonzero(a&~np.r_[a[1:],False])
    return pd.DataFrame({"start_idx":starts,"end_idx":ends})


def compute_event_metrics(
    alerts: np.ndarray,
    events: pd.DataFrame,
    timestamps: pd.Series,
    tolerance_bars: int = EVENT_MATCH_TOLERANCE_BARS,
) -> Dict[str, float]:
    """Event-level scoring.

    * Event k is DETECTED if any alert lies in ``[start_k - tolerance, end_k]``.
    * ``lead_bars_k = peak_k - first matching alert``.
    * An alert episode is FALSE if it overlaps no ``[start_k - tolerance, end_k]`` window.
    * ``weeks = (timestamps.max() - timestamps.min()) / 7 days``.

    Keys: ``n_events, n_detected, event_recall, n_alert_episodes, n_false_episodes,
    false_alarms_per_week, median_lead_bars, mean_lead_bars``.

    Worked example (tolerance=2, 20 bars over exactly 2 weeks):
    events (start,end,peak) = (3,5,7), (12,13,15); alerts at 2, 8, 9, 18
    -> event_recall 0.5, n_alert_episodes 3, n_false_episodes 2, false_alarms_per_week 1.0,
       median_lead_bars 5.   Acceptance: ``test_event_metrics_worked_example``.
    """
    a=np.asarray(alerts,dtype=bool); episodes=alert_episodes(a); windows=[]; leads=[]
    for e in events.itertuples(index=False):
        lo=max(0,int(e.start_idx)-tolerance_bars); hi=min(len(a)-1,int(e.end_idx))
        windows.append((lo,hi))
        hits=np.flatnonzero(a[lo:hi+1])+lo
        if len(hits): leads.append(int(e.peak_idx)-int(hits[0]))
    detected=len(leads); false=0
    for ep in episodes.itertuples(index=False):
        if not any(ep.start_idx<=hi and ep.end_idx>=lo for lo,hi in windows): false+=1
    ts=pd.to_datetime(timestamps,utc=True)
    weeks=(ts.max()-ts.min()).total_seconds()/604800 if len(ts)>1 else 0
    return {"n_events":len(events),"n_detected":detected,"event_recall":detected/len(events) if len(events) else float("nan"),
        "n_alert_episodes":len(episodes),"n_false_episodes":false,"false_alarms_per_week":false/weeks if weeks>0 else float("nan"),
        "median_lead_bars":float(np.median(leads)) if leads else float("nan"),"mean_lead_bars":float(np.mean(leads)) if leads else float("nan")}
