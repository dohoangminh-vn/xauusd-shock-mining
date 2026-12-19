"""Candle-level metrics. Owner: TV4 — Hoàng Tuấn Anh (24022249)."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, fbeta_score, confusion_matrix

from src.config import F_BETA


def compute_candle_metrics(y_true: np.ndarray, scores: np.ndarray, alerts: np.ndarray, beta: float = F_BETA) -> Dict[str, float]:
    """Metrics on label_valid rows only (caller filters).

    Keys: ``pr_auc`` (average_precision_score, PRIMARY), ``roc_auc``, ``brier`` (NaN unless
    scores lie in [0, 1]), ``precision``, ``recall``, ``f_beta``, ``tp, fp, tn, fn``,
    ``positive_rate``, ``alert_rate``. Must not crash when ``y_true`` has one class
    (return NaN for the AUCs).

    Acceptance: ``tests/test_tv4_evaluation.py::test_candle_metrics_*``.
    """
    y=np.asarray(y_true,dtype=int); s=np.asarray(scores,dtype=float); a=np.asarray(alerts,dtype=int)
    if not (len(y)==len(s)==len(a)): raise ValueError("y_true, scores and alerts must have equal length")
    binary=np.unique(y)
    pr=float(average_precision_score(y,s)) if len(binary)==2 else float("nan")
    roc=float(roc_auc_score(y,s)) if len(binary)==2 else float("nan")
    precision=float(precision_score(y,a,zero_division=0)); recall=float(recall_score(y,a,zero_division=0))
    f=float(fbeta_score(y,a,beta=beta,zero_division=0))
    tn,fp,fn,tp=confusion_matrix(y,a,labels=[0,1]).ravel()
    brier=float(np.mean((s-y)**2)) if len(s) and np.isfinite(s).all() and ((s>=0)&(s<=1)).all() else float("nan")
    return {"pr_auc":pr,"roc_auc":roc,"brier":brier,"precision":precision,"recall":recall,"f_beta":f,
            "tp":int(tp),"fp":int(fp),"tn":int(tn),"fn":int(fn),"positive_rate":float(y.mean()) if len(y) else np.nan,"alert_rate":float(a.mean()) if len(a) else np.nan}
