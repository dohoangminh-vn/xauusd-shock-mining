"""Level 3 — nonlinear models. Owner: TV4 — Hoàng Tuấn Anh (24022249)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.config import RANDOM_SEED
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


def build_random_forest(params: Dict[str, Any], class_weight: Optional[str] = None, seed: int = RANDOM_SEED) -> Any:
    """``SimpleImputer(median) -> RandomForestClassifier(n_jobs=-1, random_state=seed, ...)``.

    ``class_weight`` in {None, 'balanced', 'balanced_subsample'}.
    """
    return Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestClassifier(**params,class_weight=class_weight,random_state=seed,n_jobs=-1))])


def build_lightgbm(params: Dict[str, Any], scale_pos_weight: float = 1.0, seed: int = RANDOM_SEED) -> Any:
    """``lightgbm.LGBMClassifier(**params, scale_pos_weight, random_state=seed, deterministic=True,
    n_jobs=1 for exact reproducibility, verbose=-1)``. LightGBM handles NaN natively.

    Import lightgbm INSIDE this function so the rest of the package works without it.
    """
    from lightgbm import LGBMClassifier
    return LGBMClassifier(**params,scale_pos_weight=scale_pos_weight,random_state=seed,deterministic=True,n_jobs=1,verbosity=-1)
