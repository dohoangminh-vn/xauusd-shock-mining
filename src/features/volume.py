"""Group 3 — tick-volume dynamics. Owner: TV3 — Nguyễn Tiến Ngọc Khánh (24022363)."""

from __future__ import annotations

import pandas as pd
import numpy as np
from src.config import VOLUME_WINDOW, ATR_WINDOW
from src.features.registry import get_feature_group_map


def fit_volume_tod_profile(df: pd.DataFrame, fit_mask: pd.Series) -> pd.Series:
    """Median volume per UTC time-of-day slot (``hour*60 + minute``), computed on ``fit_mask``
    rows ONLY (Train, or each CV train fold). Index = minute-of-day, values > 0.

    Acceptance: ``test_volume_tod_profile_uses_fit_rows_only``.
    """
    ts=pd.to_datetime(df.timestamp_utc,utc=True)
    slot=ts.dt.hour*60+ts.dt.minute
    v=df.loc[pd.Series(fit_mask,index=df.index).astype(bool),"volume"].groupby(slot[pd.Series(fit_mask,index=df.index).astype(bool)]).median()
    return v[v>0].rename("volume_median")


def build_volume_features(df: pd.DataFrame, tod_profile: pd.Series) -> pd.DataFrame:
    """Return exactly the ``tick_volume_dynamics`` columns of ``FEATURE_REGISTRY``.

    ``volume_range_divergence`` needs ``range_atr``: recompute it locally or accept it as a
    column of ``df`` — but do not import labels. Unknown time-of-day slots -> NaN.
    """
    v=df.volume.astype(float)
    base=v.shift(1).rolling(VOLUME_WINDOW,min_periods=max(2,VOLUME_WINDOW//2)).mean()
    mean=v.rolling(VOLUME_WINDOW,min_periods=max(2,VOLUME_WINDOW//2)).mean(); sd=v.rolling(VOLUME_WINDOW,min_periods=max(2,VOLUME_WINDOW//2)).std().replace(0,np.nan)
    ts=pd.to_datetime(df.timestamp_utc,utc=True); slot=ts.dt.hour*60+ts.dt.minute
    tod=slot.map(tod_profile)
    tr=pd.concat([df.high-df.low,(df.high-df.close.shift()).abs(),(df.low-df.close.shift()).abs()],axis=1).max(axis=1)
    gap=df.is_gap_boundary.astype(bool); tr.loc[gap]=(df.high-df.low).loc[gap]
    atr=tr.rolling(ATR_WINDOW,min_periods=max(2,ATR_WINDOW//2)).mean()
    range_atr=(df.high-df.low)/atr.shift(1).replace(0,np.nan)
    ratio=v/base.replace(0,np.nan)
    feats={"volume_ratio":ratio,"volume_tod_ratio":v/tod.replace(0,np.nan),"volume_z":(v-mean)/sd,"volume_range_divergence":np.log(ratio.where(ratio>0))-np.log(range_atr.where(range_atr>0))}
    return pd.DataFrame(feats,index=df.index)[get_feature_group_map()["tick_volume_dynamics"]].replace([np.inf,-np.inf],np.nan)
