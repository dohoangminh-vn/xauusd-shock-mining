"""Forward-window target quantities M_{t,H}, E_{t,H}. Owner: TV2 — Vũ Thế Anh (24022261).

THIS IS THE ONLY MODULE ALLOWED TO LOOK INTO THE FUTURE (it builds the target y).
Nothing computed here may ever be used as a feature.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.config import LABEL_HORIZON_BARS, MAGNITUDE_MODE


def forward_magnitude(
    df: pd.DataFrame, atr: pd.Series, horizon: int = LABEL_HORIZON_BARS, mode: str = MAGNITUDE_MODE
) -> pd.Series:
    """Scale-invariant forward move size.

    * ``mode='close'``:    ``M_{t,H} = max_{1<=k<=H} |C_{t+k} - C_t| / ATR(t)``
    * ``mode='high_low'``: ``M_{t,H} = max(max_k H_{t+k} - C_t, C_t - min_k L_{t+k}) / ATR(t)``

    NaN for the last ``horizon`` rows (window incomplete) and where ATR is NaN/0.

    Worked example (mode='close', H=2, ATR=1): close = [100, 101, 103, 102, 100]
    -> [3, 2, 3, NaN, NaN].   Acceptance: ``test_forward_magnitude_worked_example``.
    """
    if horizon < 1: raise ValueError("horizon must be positive")
    base = df["close"]
    if mode == "close":
        moves = pd.concat([(df["close"].shift(-k)-base).abs() for k in range(1, horizon+1)], axis=1)
    elif mode == "high_low":
        hi = pd.concat([df["high"].shift(-k)-base for k in range(1, horizon+1)], axis=1).max(axis=1)
        lo = pd.concat([base-df["low"].shift(-k) for k in range(1, horizon+1)], axis=1).max(axis=1)
        moves = pd.concat([hi, lo], axis=1)
    else: raise ValueError("mode must be 'close' or 'high_low'")
    mag = moves.max(axis=1, skipna=False) / atr.replace(0, np.nan)
    return mag.rename("fwd_magnitude")


def forward_efficiency(df: pd.DataFrame, horizon: int = LABEL_HORIZON_BARS) -> pd.Series:
    """Directional persistence ``E_{t,H} = |C_{t+H} - C_t| / sum_{k=1..H} |C_{t+k} - C_{t+k-1}|``.

    In [0, 1]; define ``E = 0`` when the path length is 0; NaN for the last ``horizon`` rows.

    Worked example (H=2): close = [100, 101, 103, 102, 100] -> [1, 1/3, 1, NaN, NaN].
    Acceptance: ``test_forward_efficiency_worked_example``.
    """
    if horizon < 1: raise ValueError("horizon must be positive")
    close = df["close"]
    net = (close.shift(-horizon)-close).abs()
    path = sum((close.shift(-k)-close.shift(-(k-1))).abs() for k in range(1, horizon+1))
    eff = (net/path.replace(0, np.nan)).where(path.ne(0), 0.0)
    return eff.rename("fwd_efficiency")


def forward_window_valid(df: pd.DataFrame, atr: pd.Series, horizon: int = LABEL_HORIZON_BARS) -> pd.Series:
    """``label_valid[t]`` is True iff ATR(t) is finite > 0, rows ``t+1..t+H`` exist, and
    NONE of rows ``t+1..t+H`` has ``is_gap_boundary`` (window crosses rollover/weekend/outage).

    Acceptance: ``test_forward_window_valid_excludes_gap_crossing``.
    """
    n = len(df)
    valid = atr.notna() & np.isfinite(atr) & atr.gt(0)
    # Future positions only: boundary at t itself does not invalidate [t+1, t+H].
    boundary = df["is_gap_boundary"].astype(bool)
    crossing = pd.concat([boundary.shift(-k, fill_value=True) for k in range(1, horizon+1)], axis=1).any(axis=1)
    valid &= ~crossing
    if horizon: valid.iloc[max(0, n-horizon):] = False
    return valid.astype(bool).rename("label_valid")
