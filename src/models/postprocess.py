"""Level 4 — causal event post-processing of alerts. Owner: TV4 — Hoàng Tuấn Anh (24022249).

Every filter here must be causal: the decision at bar t uses scores at bars <= t only.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.config import DEFAULT_EVENT_COOLDOWN_BARS


def cooldown_filter(
    alerts: np.ndarray, cooldown_bars: int = DEFAULT_EVENT_COOLDOWN_BARS, reset: Optional[np.ndarray] = None
) -> np.ndarray:
    """After an EMITTED alert at bar i, suppress raw alerts at bars i+1..i+cooldown_bars.
    ``reset[j] = True`` (e.g. ``is_gap_boundary``) ends any running cooldown at bar j.

    Example (cooldown=4): [1,1,1,0,0,0,1] -> [1,0,0,0,0,0,1].
    Acceptance: ``test_cooldown_filter_worked_example``.
    """
    raw=np.asarray(alerts,dtype=int); reset_mask=np.zeros(len(raw),dtype=bool) if reset is None else np.asarray(reset,dtype=bool)
    if len(reset_mask)!=len(raw): raise ValueError("reset and alerts must have equal length")
    out=np.zeros(len(raw),dtype=int); remaining=0
    for i,value in enumerate(raw):
        if reset_mask[i]: remaining=0
        if value and remaining==0:
            out[i]=1; remaining=cooldown_bars
        elif remaining>0: remaining-=1
    return out


def dual_threshold_alerts(scores: np.ndarray, theta_high: float, theta_confirm: float) -> np.ndarray:
    """Raw alert at t if ``score_t >= theta_high`` OR (``score_t >= theta_confirm`` AND
    ``score_{t-1} >= theta_confirm``). Requires ``theta_confirm <= theta_high``.

    Example (high=0.8, confirm=0.5): [0.9,0.6,0.6,0.4,0.6,0.2] -> [1,1,1,0,0,0].
    Acceptance: ``test_dual_threshold_alerts_worked_example``.
    """
    if theta_confirm>theta_high: raise ValueError("theta_confirm must be <= theta_high")
    s=np.asarray(scores,dtype=float); prev=np.r_[False,s[:-1]>=theta_confirm]
    return ((s>=theta_high)|((s>=theta_confirm)&prev)).astype(int)
