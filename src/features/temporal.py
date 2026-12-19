"""Group 4 — temporal & session context. Owner: TV3 — Nguyễn Tiến Ngọc Khánh (24022363)."""

from __future__ import annotations

import pandas as pd
import numpy as np
from src.features.registry import get_feature_group_map


def build_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return exactly the ``temporal_session_context`` columns of ``FEATURE_REGISTRY`` computed
    from ``timestamp_utc`` (UTC) and ``session``. Values are known at bar open, hence causal.
    """
    ts=pd.to_datetime(df.timestamp_utc,utc=True)
    hour=ts.dt.hour+ts.dt.minute/60
    feats={"hour_sin":np.sin(2*np.pi*hour/24),"hour_cos":np.cos(2*np.pi*hour/24),"day_of_week":ts.dt.dayofweek.astype(float),"is_overlap_session":df.session.eq("London_NY_Overlap").astype(float)}
    return pd.DataFrame(feats,index=df.index)[get_feature_group_map()["temporal_session_context"]]
