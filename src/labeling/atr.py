"""Causal True Range / ATR. Owner: TV2 — Vũ Thế Anh (24022261)."""

from __future__ import annotations

import pandas as pd

from src.config import ATR_WINDOW


def true_range(df: pd.DataFrame) -> pd.Series:
    """``TR_t = max(H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}|)``.

    Gap-aware: on rows where ``is_gap_boundary`` is True the previous close belongs to
    another segment, so use ``H_t - L_t`` only (otherwise a weekend jump inflates ATR).

    Acceptance: ``tests/test_tv2_labeling.py::test_true_range_ignores_gap_close``.
    """
    prev = df["close"].shift(1)
    gap = df["is_gap_boundary"].astype(bool)
    tr = pd.concat([df["high"]-df["low"], (df["high"]-prev).abs(), (df["low"]-prev).abs()], axis=1).max(axis=1)
    tr.loc[gap] = (df.loc[gap, "high"] - df.loc[gap, "low"])
    return tr.rename("true_range")


def causal_atr(df: pd.DataFrame, window: int = ATR_WINDOW) -> pd.Series:
    """Simple rolling mean of ``true_range`` over the last ``window`` bars **including t**.

    ``min_periods=window`` (NaN during warm-up). Decide (and log) whether the window
    restarts after each gap boundary; either way it must be causal.

    Acceptance: ``test_causal_atr_is_causal`` (uses ``src.utils.leakage.assert_causal``).
    """
    if window < 1: raise ValueError("window must be positive")
    # true_range already removes the cross-gap close term; retaining prior valid TR values
    # avoids throwing away an entire warm-up window after every daily rollover.
    return true_range(df).rolling(window, min_periods=window).mean().rename("atr_causal")
