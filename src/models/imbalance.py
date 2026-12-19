"""Controlled imbalance benchmark (Level 3). Owner: TV4 — Hoàng Tuấn Anh (24022249)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.config import IMBALANCE_STRATEGIES, RANDOM_SEED


def positive_weight(y_fit: np.ndarray) -> float:
    """``n_negative / n_positive`` on the FIT rows (for ``scale_pos_weight``)."""
    y=np.asarray(y_fit); pos=int((y==1).sum()); neg=int((y==0).sum())
    if pos==0: raise ValueError("positive_weight requires at least one positive row")
    return float(neg/pos)


def build_model(
    family: str,
    params: Dict[str, Any],
    strategy: str,
    y_fit: np.ndarray,
    seed: int = RANDOM_SEED,
) -> Any:
    """Return an unfitted estimator for ``family`` in {decision_tree, logistic_regression,
    random_forest, lightgbm} under ``strategy`` in ``IMBALANCE_STRATEGIES``:

    * ``none``           — plain model.
    * ``cost_sensitive`` — ``class_weight='balanced'`` / ``scale_pos_weight=positive_weight(y_fit)``.
    * ``undersample``    — ``imblearn.pipeline.Pipeline([imputer, RandomUnderSampler(seed), model])``.
    * ``smote``          — ``imblearn.pipeline.Pipeline([imputer, scaler?, SMOTE(seed), model])``.

    Resamplers live INSIDE the pipeline so they only ever touch the rows passed to ``fit``
    (never tune/evaluate rows). Acceptance: ``tests/test_tv4_models.py::test_build_model_strategies``.
    """
    if strategy not in IMBALANCE_STRATEGIES: raise ValueError(f"Unknown imbalance strategy: {strategy}")
    weights="balanced" if strategy=="cost_sensitive" else None
    p=dict(params)
    if family=="decision_tree": estimator=DecisionTreeClassifier(**p,class_weight=weights,random_state=seed)
    elif family=="logistic_regression": estimator=LogisticRegression(**p,class_weight=weights,max_iter=2000,random_state=seed)
    elif family=="random_forest": estimator=RandomForestClassifier(**p,class_weight=weights,random_state=seed,n_jobs=-1)
    elif family=="lightgbm":
        from src.models.nonlinear import build_lightgbm
        estimator=build_lightgbm(p,positive_weight(y_fit) if strategy=="cost_sensitive" else 1.0,seed)
    else: raise ValueError(f"Unknown model family: {family}")
    if strategy in ("none","cost_sensitive"): 
        from sklearn.pipeline import Pipeline
        steps=[("imputer",SimpleImputer(strategy="median"))]
        if family=="logistic_regression": steps.append(("scaler",StandardScaler()))
        steps.append(("model",estimator)); return Pipeline(steps)
    from imblearn.pipeline import Pipeline
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.over_sampling import SMOTE
    steps=[("imputer",SimpleImputer(strategy="median"))]
    if strategy=="smote": steps.append(("scaler",StandardScaler()))
    sampler=RandomUnderSampler(random_state=seed) if strategy=="undersample" else SMOTE(random_state=seed)
    steps.extend([("sampler",sampler),("model",estimator)])
    return Pipeline(steps)


__all__ = ["IMBALANCE_STRATEGIES", "build_model", "positive_weight"]
