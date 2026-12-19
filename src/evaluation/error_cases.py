"""Error analysis case studies on Test (RQ3). Owner: TV4 — Hoàng Tuấn Anh (24022249)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import ERROR_CASE_CONTEXT_BARS, N_ERROR_CASES
import numpy as np


def select_error_cases(df_eval: pd.DataFrame, output, events: pd.DataFrame, n_cases: int = N_ERROR_CASES) -> pd.DataFrame:
    """Pick representative cases: >= 1 early TP (longest lead), >= 1 FN (largest missed
    ``peak_move_atr``), >= 1 FP (highest score with no event). Deterministic ordering.
    Columns: ``case_id, case_type, center_idx, timestamp_utc, score, session, note``.
    Output: ``METRIC_FILES['error_cases']``."""
    d=df_eval.reset_index(drop=True); scores=np.asarray(output.scores); alerts=np.asarray(output.alerts); events=events.reset_index(drop=True)
    picks=[]
    def add(kind,idx,note):
        if idx is None or idx<0 or idx>=len(d) or any(x["center_idx"]==idx for x in picks): return
        picks.append({"case_id":f"case_{len(picks)+1}","case_type":kind,"center_idx":int(idx),"timestamp_utc":d.iloc[idx].timestamp_utc,
            "score":float(scores[idx]),"session":d.iloc[idx].get("session",None),"note":note})
    # Early detected events: choose the matched alert with greatest lead time.
    tp=[]
    for e in events.itertuples(index=False):
        lo=max(0,int(e.start_idx)-2); hi=min(len(d)-1,int(e.end_idx)); hit=np.flatnonzero(alerts[lo:hi+1])+lo
        if len(hit): tp.append((int(e.peak_idx)-int(hit[0]),int(hit[0])))
    if tp: add("TP_early",max(tp)[1],f"lead={max(tp)[0]} bars")
    fn=[]
    for e in events.itertuples(index=False):
        lo=max(0,int(e.start_idx)-2); hi=min(len(d)-1,int(e.end_idx))
        if not alerts[lo:hi+1].any(): fn.append((float(getattr(e,"peak_move_atr",0) or 0),int(e.start_idx)))
    if fn: add("FN",max(fn)[1],f"missed event; peak_move_atr={max(fn)[0]:.3g}")
    episodes=[]
    for i in np.flatnonzero(alerts):
        if d.iloc[i].get("y_shock",0)!=1 and not any(max(0,int(e.start_idx)-2)<=i<=int(e.end_idx) for e in events.itertuples(index=False)):
            episodes.append((scores[i],i))
    if episodes: add("FP",max(episodes)[1],"highest scoring alert outside event windows")
    excluded={x["center_idx"] for x in picks}
    for i in np.argsort(np.nan_to_num(scores,nan=-np.inf))[::-1]:
        if len(picks)>=n_cases: break
        if int(i) not in excluded: add("other",int(i),"highest remaining score")
    return pd.DataFrame(picks)


def plot_error_case(df: pd.DataFrame, scores, case: pd.Series, context_bars: int = ERROR_CASE_CONTEXT_BARS) -> Any:
    """Candlestick (top) + risk score with theta* line (bottom) around ``case.center_idx``;
    shade labelled shock bars and mark alerts. Return the matplotlib Figure."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    center=int(case.center_idx); lo=max(0,center-context_bars); hi=min(len(df)-1,center+context_bars); d=df.iloc[lo:hi+1].reset_index(drop=True)
    fig,(ax,score_ax)=plt.subplots(2,1,figsize=(12,7),sharex=True,gridspec_kw={"height_ratios":[2,1]})
    for i,row in d.iterrows():
        color="#2ca02c" if row.close>=row.open else "#d62728"
        ax.vlines(i,row.low,row.high,color=color,linewidth=1)
        ax.add_patch(Rectangle((i-.3,min(row.open,row.close)),.6,max(abs(row.close-row.open),1e-8),color=color))
    yy=np.asarray(scores)[lo:hi+1]; score_ax.plot(np.arange(len(yy)),yy,color="navy")
    score_ax.axhline(float(case.get("threshold",np.nan)),color="orange",linestyle="--")
    if "y_shock" in d:
        for i in np.flatnonzero(d.y_shock.to_numpy()==1): ax.axvspan(i-.5,i+.5,color="gold",alpha=.2)
    if "alerts" in d: score_ax.scatter(np.flatnonzero(d.alerts),yy[d.alerts.to_numpy().astype(bool)],marker="^",color="red")
    ax.set_ylabel("Price"); score_ax.set_ylabel("Risk score"); score_ax.set_xlabel("Bars from window start"); fig.tight_layout()
    return fig
