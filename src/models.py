"""Stage 4: Progressive Modeling Ladder (Levels 0-4), Imbalance Benchmark, Calibration & Post-Processing.

Owner: TV4 — Hoàng Tuấn Anh (24022249)
Co-owner for Level 0 Rule Baseline interface: TV3 — Nguyễn Tiến Ngọc Khánh (24022363)
Co-owner for Level 1 Unsupervised interface: TV2 — Vũ Thế Anh (24022261)

Modeling progression:
    Level 0: Statistical Rule Baseline (imported from src.features)
    Level 1: Unsupervised Anomaly Baselines — Isolation Forest & LOF (imported from src.unsupervised)
    Level 2: Interpretable Supervised Models — Decision Tree (bounded max_depth for IF-THEN rules)
             & Logistic Regression (standardized coefficients)
    Level 3: Nonlinear Models (Random Forest, LightGBM) + Controlled Imbalance Benchmark:
               (i) default unbalanced
               (ii) cost-sensitive (class_weight / scale_pos_weight)
               (iii) Train-only resampling (RandomUnderSampler / SMOTE via imblearn Pipeline)
             + Probability Calibration (Platt / Isotonic on Val) + F2-optimal threshold theta*
    Level 4: Time-Series Event Post-Processing (cooldown clustering & dual-threshold confirmation)
             to cut False Alarms / Week while preserving Event Recall.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_EVENT_COOLDOWN_BARS, F_BETA, RANDOM_SEED


@dataclass(frozen=True)
class ModelSpec:
    """Metadata descriptor for a model configuration in the progressive ladder."""

    level: int
    name: str
    imbalance_strategy: str = "none"


def build_interpretable_models(seed: int = RANDOM_SEED) -> Dict[str, Any]:
    """Level 2: Return DecisionTreeClassifier (shallow, interpretable) and LogisticRegression."""
    raise NotImplementedError("TV4 (Hoàng Tuấn Anh): Configure Level 2 interpretable models.")


def build_nonlinear_models(
    imbalance_strategy: str = "cost_sensitive",
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Level 3: Return RandomForest and LightGBM pipelines for a given imbalance strategy.

    Supported strategies (all fitted strictly inside training data):
        'none' | 'cost_sensitive' | 'undersample' | 'smote'
    """
    raise NotImplementedError("TV4 (Hoàng Tuấn Anh): Configure Level 3 RF & LightGBM pipelines.")


def calibrate_and_tune_threshold(
    val_scores: np.ndarray,
    val_y: np.ndarray,
    beta: float = F_BETA,
) -> Tuple[float, Dict[str, float]]:
    """Select decision threshold theta* maximizing F_beta strictly on Validation."""
    raise NotImplementedError("TV4 (Hoàng Tuấn Anh): Implement F2 threshold optimization on Val.")


def apply_event_postprocessing(
    probs: np.ndarray,
    timestamps: pd.Series,
    threshold_high: float,
    threshold_confirm: float | None = None,
    cooldown_bars: int = DEFAULT_EVENT_COOLDOWN_BARS,
) -> np.ndarray:
    """Level 4: Suppress redundant burst alerts via cooldown window / dual-threshold confirmation."""
    raise NotImplementedError("TV4 (Hoàng Tuấn Anh): Implement Level 4 event alert post-processing.")
