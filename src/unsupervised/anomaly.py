"""Level 1 — label-free anomaly baselines. Owner: TV2 — Vũ Thế Anh (24022261)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.config import ANOMALY_FIT_MAX_ROWS, ISOLATION_FOREST_PARAMS, LOF_PARAMS, RANDOM_SEED
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def fit_score_anomaly_baselines(
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    seed: int = RANDOM_SEED,
    max_fit_rows: int = ANOMALY_FIT_MAX_ROWS,
) -> Dict[str, np.ndarray]:
    """Fit ``StandardScaler`` + ``IsolationForest`` and ``LocalOutlierFactor(novelty=True)`` on
    ``X_train`` ONLY (no labels; subsample to ``max_fit_rows`` with ``seed`` if larger) and score
    ``X_eval``.

    Returns ``{'isolation_forest': scores, 'lof': scores}`` where HIGHER = MORE anomalous
    (negate ``score_samples``). Rows with NaN features must be handled (drop at fit, NaN score).

    Acceptance: ``tests/test_tv2_unsupervised.py::test_anomaly_scores_rank_outlier_highest``.
    """
    train=X_train.replace([np.inf,-np.inf],np.nan); valid_train=train.notna().all(axis=1)
    train=train.loc[valid_train]
    if len(train)>max_fit_rows: train=train.sample(max_fit_rows,random_state=seed)
    evalx=X_eval.replace([np.inf,-np.inf],np.nan); valid_eval=evalx.notna().all(axis=1)
    scaler=StandardScaler().fit(train)
    a=IsolationForest(**ISOLATION_FOREST_PARAMS,random_state=seed).fit(scaler.transform(train))
    lof=LocalOutlierFactor(**LOF_PARAMS).fit(scaler.transform(train))
    scores={"isolation_forest":np.full(len(X_eval),np.nan),"lof":np.full(len(X_eval),np.nan)}
    if valid_eval.any():
        z=scaler.transform(evalx.loc[valid_eval])
        scores["isolation_forest"][valid_eval.to_numpy()]=-a.score_samples(z)
        scores["lof"][valid_eval.to_numpy()]=-lof.score_samples(z)
    return scores


__all__ = ["ISOLATION_FOREST_PARAMS", "LOF_PARAMS", "fit_score_anomaly_baselines"]
