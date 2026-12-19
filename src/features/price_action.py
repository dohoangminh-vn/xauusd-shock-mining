"""Group 2 — candle structure & micro-momentum. Owner: TV3 — Nguyễn Tiến Ngọc Khánh (24022363)."""

from __future__ import annotations

import pandas as pd
import numpy as np
from src.config import ZSCORE_WINDOW, EFFICIENCY_RATIO_WINDOW
from src.features.registry import get_feature_group_map


def build_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return exactly the ``price_action_momentum`` columns of ``FEATURE_REGISTRY``.

    * ``abs_ret_z``: mean/std window must END AT t-1 (``.shift(1)`` on the rolling stats)
      so the current return is compared with its own past.
    * ``body_ratio`` / ``wick_asymmetry``: 0 when ``high == low`` (doji with no range).
    * ``same_sign_run``: +k after k consecutive up candles, -k after k down candles, 0 for flat.

    Acceptance: same 4 checks as Group 1.
    """
    o,h,l,c = (df[x].astype(float) for x in ("open","high","low","close"))
    ret = np.log(c/c.shift()).mask(df.is_gap_boundary.astype(bool))
    mu = ret.rolling(ZSCORE_WINDOW, min_periods=max(2, ZSCORE_WINDOW//2)).mean().shift(1)
    sd = ret.rolling(ZSCORE_WINDOW, min_periods=max(2, ZSCORE_WINDOW//2)).std().shift(1).replace(0,np.nan)
    rng=(h-l).replace(0,np.nan)
    body=(c-o).abs()
    upper=h-pd.concat([o,c],axis=1).max(axis=1); lower=pd.concat([o,c],axis=1).min(axis=1)-l
    sign=np.sign(c-o)
    seg=df.is_gap_boundary.astype(bool).cumsum()
    run=sign.groupby(seg).transform(lambda s: s.groupby((s.ne(s.shift()) | s.eq(0)).cumsum()).cumsum())
    net=(c-c.shift(EFFICIENCY_RATIO_WINDOW)).abs()
    path=sum((c-c.shift(k)).abs() for k in range(1,EFFICIENCY_RATIO_WINDOW+1))
    feats={"abs_ret_z":(ret-mu).abs()/sd,"body_ratio":(body/rng).fillna(0),"wick_asymmetry":((upper-lower)/rng).fillna(0),"same_sign_run":run,"past_efficiency":net/path.replace(0,np.nan)}
    return pd.DataFrame(feats,index=df.index)[get_feature_group_map()["price_action_momentum"]].replace([np.inf,-np.inf],np.nan)
