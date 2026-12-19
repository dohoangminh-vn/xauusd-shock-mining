"""Decision threshold theta* maximising F_beta on the TUNE slice. Owner: TV4 — Hoàng Tuấn Anh (24022249)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.metrics import precision_recall_curve

from src.config import F_BETA


def tune_threshold_fbeta(y_tune: np.ndarray, scores_tune: np.ndarray, beta: float = F_BETA) -> Tuple[float, float]:
    """Return ``(theta*, best_fbeta)``; alert rule is ``score >= theta*``.

    Search the unique score values (``precision_recall_curve`` thresholds). Ties -> the
    HIGHER threshold (fewer alerts). Acceptance: ``test_tune_threshold_fbeta_worked_example``.
    """
    y=np.asarray(y_tune,dtype=int); s=np.asarray(scores_tune,dtype=float)
    valid=np.isfinite(s); y,s=y[valid],s[valid]
    if len(y)==0 or len(np.unique(y))<2: return (float(np.max(s)) if len(s) else .5,0.0)
    p,r,thresholds=precision_recall_curve(y,s)
    if not len(thresholds): return .5,0.0
    p,r=p[:-1],r[:-1]
    den=beta**2*p+r
    f=(1+beta**2)*p*r/np.where(den==0,1,den)
    best=np.max(f); ix=np.flatnonzero(np.isclose(f,best))
    idx=ix[np.argmax(thresholds[ix])]
    return float(thresholds[idx]),float(f[idx])
