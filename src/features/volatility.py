"""Group 1 — multi-scale volatility. Owner: TV3 — Nguyễn Tiến Ngọc Khánh (24022363)."""

from __future__ import annotations

import pandas as pd
import numpy as np
from src.config import ATR_WINDOW, ATR_SHORT_WINDOW, ATR_LONG_WINDOW, RET_STD_WINDOWS, BOLLINGER_WINDOW, PARKINSON_WINDOW
from src.features.registry import get_feature_group_map


def build_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return exactly the ``volatility_multiscale`` columns of ``FEATURE_REGISTRY`` (same index).

    Input: clean/labeled frame (``open, high, low, close, is_gap_boundary``).
    * Log returns must be NaN on ``is_gap_boundary`` rows (no weekend jumps).
    * Rolling windows end at t (``rolling`` default). Real data has a daily rollover gap, so
      every day contains one NaN return: use ``min_periods ~ window // 2`` — with
      ``min_periods = window`` a 32-bar window is NaN on ~1/3 of rows and the features
      contract (<= 5% NaN on label_valid rows) fails.
    * Guard divisions: replace 0 denominators by NaN; never emit inf.

    Acceptance (``tests/test_tv3_features.py``): columns match registry, causal,
    scale-invariant (x10 prices -> same values), no inf.
    """
    close, high, low = df.close.astype(float), df.high.astype(float), df.low.astype(float)
    ret = np.log(close / close.shift()).mask(df.is_gap_boundary.astype(bool))
    tr = pd.concat([high-low, (high-df.close.shift()).abs(), (low-df.close.shift()).abs()], axis=1).max(axis=1)
    tr.loc[df.is_gap_boundary.astype(bool)] = (high-low).loc[df.is_gap_boundary.astype(bool)]
    atr = tr.rolling(ATR_WINDOW, min_periods=max(2, ATR_WINDOW//2)).mean()
    feats = {"range_atr": (high-low)/atr.shift(1).replace(0, np.nan),
             "atr_ratio_short_long": tr.rolling(ATR_SHORT_WINDOW, min_periods=max(2, ATR_SHORT_WINDOW//2)).mean()/tr.rolling(ATR_LONG_WINDOW, min_periods=max(2, ATR_LONG_WINDOW//2)).mean().replace(0, np.nan)}
    for w in RET_STD_WINDOWS: feats[f"ret_std_{w}"] = ret.rolling(w, min_periods=max(2, w//2)).std()
    feats["bb_width"] = 4*close.rolling(BOLLINGER_WINDOW, min_periods=BOLLINGER_WINDOW//2).std()/close.rolling(BOLLINGER_WINDOW, min_periods=BOLLINGER_WINDOW//2).mean().replace(0, np.nan)
    pk = np.log(high/low).pow(2)
    feats["parkinson_vol"] = np.sqrt(pk.rolling(PARKINSON_WINDOW, min_periods=PARKINSON_WINDOW//2).mean()/(4*np.log(2)))
    return pd.DataFrame(feats, index=df.index)[get_feature_group_map()["volatility_multiscale"]].replace([np.inf, -np.inf], np.nan)
