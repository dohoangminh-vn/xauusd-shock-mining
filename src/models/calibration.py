"""Probability calibration fitted on the TUNE slice. Owner: TV4 — Hoàng Tuấn Anh (24022249)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


def fit_calibrator(scores_tune: np.ndarray, y_tune: np.ndarray, method: str) -> Any:
    """``method`` in {'none', 'sigmoid' (Platt: 1-D LogisticRegression on the score),
    'isotonic' (IsotonicRegression(out_of_bounds='clip'))}. Fitted on tune rows only.
    """
    s=np.asarray(scores_tune,dtype=float).reshape(-1); y=np.asarray(y_tune,dtype=int)
    valid=np.isfinite(s); s,y=s[valid],y[valid]
    if method=="none": return ("none",None)
    if method=="sigmoid":
        model=LogisticRegression(random_state=42).fit(s.reshape(-1,1),y); return ("sigmoid",model)
    if method=="isotonic": return ("isotonic",IsotonicRegression(out_of_bounds="clip").fit(s,y))
    raise ValueError(f"Unknown calibration method: {method}")


def apply_calibrator(calibrator: Any, scores: np.ndarray) -> np.ndarray:
    """Map raw scores to calibrated probabilities in [0, 1] (identity for 'none')."""
    kind,model=calibrator; s=np.asarray(scores,dtype=float)
    if kind=="none":
        return np.clip(s,0,1)
    if kind=="sigmoid": return model.predict_proba(s.reshape(-1,1))[:,1]
    if kind=="isotonic": return np.asarray(model.predict(s),dtype=float)
    raise ValueError(f"Unknown calibrator: {kind}")


def reliability_table(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> "object":
    """Quantile-binned ``bin, mean_pred, frac_pos, n`` for the reliability diagram."""
    y=np.asarray(y_true,dtype=float); p=np.asarray(prob,dtype=float); valid=np.isfinite(y)&np.isfinite(p); y,p=y[valid],p[valid]
    if not len(y): return pd.DataFrame(columns=["bin","mean_pred","frac_pos","n"])
    edges=np.unique(np.quantile(p,np.linspace(0,1,n_bins+1)))
    bins=np.digitize(p,edges[1:-1],right=True)
    return pd.DataFrame([{"bin":int(i),"mean_pred":float(p[bins==i].mean()),"frac_pos":float(y[bins==i].mean()),"n":int((bins==i).sum())} for i in np.unique(bins)])
