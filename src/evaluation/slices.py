"""Slice analysis (session, onset, morphology cluster). Owner: TV4 — Hoàng Tuấn Anh (24022249)."""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score, fbeta_score

from src.config import ONSET_CALM_LOOKBACK_BARS, ONSET_RANGE_ATR_MIN


def onset_mask(df: pd.DataFrame, min_range_atr: float = ONSET_RANGE_ATR_MIN, calm_bars: int = ONSET_CALM_LOOKBACK_BARS) -> pd.Series:
    """True where ``range_atr >= min_range_atr`` at t AND all of the previous ``calm_bars`` bars
    had ``range_atr < min_range_atr`` (the first violent bar: real shock vs false spike)."""
    x=pd.to_numeric(df.range_atr,errors="coerce"); high=x.ge(min_range_atr)
    calm=pd.concat([x.shift(i).lt(min_range_atr) for i in range(1,calm_bars+1)],axis=1).all(axis=1)
    return (high&calm).fillna(False).rename("is_onset")


def slice_metrics(df_eval: pd.DataFrame, output, by: str) -> pd.DataFrame:
    """Candle metrics per value of column ``by`` (e.g. 'session', 'is_onset', 'cluster_name').
    Columns: ``slice_by, slice_value, n, positive_rate, pr_auc, recall, precision, f_beta``.
    Output: ``METRIC_FILES['slices']`` (concatenate all ``by`` values)."""
    data=df_eval.copy(); data["is_onset"]=onset_mask(data)
    scores=np.asarray(output.scores); alerts=np.asarray(output.alerts)
    rows=[]
    for value,idx in data.groupby(by,dropna=False,observed=True).groups.items():
        pos=data.index.get_indexer(idx); valid=data.loc[idx,"label_valid"].astype(bool)&data.loc[idx,"y_shock"].notna()
        ix=np.flatnonzero(valid.to_numpy()); y=data.loc[idx,"y_shock"].to_numpy()[ix].astype(int); s=scores[pos][ix]; a=alerts[pos][ix]
        rows.append({"slice_by":by,"slice_value":str(value),"n":len(y),"positive_rate":float(y.mean()) if len(y) else np.nan,
            "pr_auc":float(average_precision_score(y,s)) if len(np.unique(y))>1 else np.nan,
            "recall":float(recall_score(y,a,zero_division=0)) if len(y) else np.nan,"precision":float(precision_score(y,a,zero_division=0)) if len(y) else np.nan,
            "f_beta":float(fbeta_score(y,a,beta=2,zero_division=0)) if len(y) else np.nan})
    return pd.DataFrame(rows)
