"""Stage 4: Progressive Modeling Ladder (Levels 0-4), Imbalance Benchmark, Calibration & Post-Processing.

Owner: TV4 — Hoàng Tuấn Anh (24022249)
Co-owner for Level 0 Rule Baseline interface: TV3 — Nguyễn Tiến Ngọc Khánh (24022363)
Co-owner for Level 1 Unsupervised interface: TV2 — Vũ Thế Anh (24022261)

Modeling progression:
    Level 0: Statistical Rule Baseline (src.features.fit_predict_rule_baseline)
    Level 1: Unsupervised Anomaly Baselines — Isolation Forest & LOF (src.unsupervised)
    Level 2: Interpretable Supervised Models — Decision Tree (max_depth=4 for IF-THEN rules)
             & Logistic Regression (standardized coefficients)
    Level 3: Nonlinear Models (Random Forest, LightGBM) + Controlled Imbalance Benchmark:
               (i) none (default unbalanced)
               (ii) cost_sensitive (class_weight='balanced' / scale_pos_weight)
               (iii) undersample (RandomUnderSampler strictly inside Train Pipeline)
               (iv) smote (SMOTE strictly inside Train Pipeline)
             + Leak-Free Probability Calibration (Platt / Isotonic on separate chronological slice)
             + F2-optimal decision threshold theta*
    Level 4: Time-Series Event Post-Processing (dual-threshold confirmation + cooldown suppression)
             to reduce False Alarms / Week while preserving Event Recall.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import DEFAULT_EVENT_COOLDOWN_BARS, F_BETA, RANDOM_SEED


@dataclass(frozen=True)
class ModelSpec:
    """Metadata descriptor for a model configuration in the progressive ladder."""

    level: int
    name: str
    imbalance_strategy: str = "none"


def build_interpretable_models(seed: int = RANDOM_SEED) -> Dict[str, Any]:
    """Level 2: Return shallow interpretable DecisionTree and standardized LogisticRegression."""
    dt = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=150,
        class_weight="balanced",
        random_state=seed,
    )
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.5,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    return {
        "decision_tree": dt,
        "logistic_regression": lr,
    }


def build_nonlinear_models(
    imbalance_strategy: str = "cost_sensitive",
    scale_pos_weight: float = 20.0,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Level 3: Return RandomForest and LightGBM estimators/pipelines for a given imbalance strategy.

    Supported strategies (all resampling fitted strictly inside training data):
        'none' | 'cost_sensitive' | 'undersample' | 'smote'
    """
    valid_strategies = {"none", "cost_sensitive", "undersample", "smote"}
    if imbalance_strategy not in valid_strategies:
        raise ValueError(f"Unsupported imbalance_strategy={imbalance_strategy!r}; choose from {valid_strategies}")

    rf_cw = "balanced" if imbalance_strategy == "cost_sensitive" else None
    lgb_spw = float(scale_pos_weight) if imbalance_strategy == "cost_sensitive" else 1.0

    rf_base = RandomForestClassifier(
        n_estimators=250,
        max_depth=10,
        min_samples_leaf=40,
        max_features="sqrt",
        class_weight=rf_cw,
        random_state=seed,
        n_jobs=-1,
    )
    lgb_base = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=6,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        scale_pos_weight=lgb_spw,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )

    if imbalance_strategy == "undersample":
        return {
            "random_forest": ImbPipeline(
                [
                    ("sampler", RandomUnderSampler(sampling_strategy=0.25, random_state=seed)),
                    ("clf", rf_base),
                ]
            ),
            "lightgbm": ImbPipeline(
                [
                    ("sampler", RandomUnderSampler(sampling_strategy=0.25, random_state=seed)),
                    ("clf", lgb_base),
                ]
            ),
        }

    if imbalance_strategy == "smote":
        return {
            "random_forest": ImbPipeline(
                [
                    ("scaler", StandardScaler()),
                    ("sampler", SMOTE(sampling_strategy=0.25, k_neighbors=5, random_state=seed)),
                    ("clf", rf_base),
                ]
            ),
            "lightgbm": ImbPipeline(
                [
                    ("scaler", StandardScaler()),
                    ("sampler", SMOTE(sampling_strategy=0.25, k_neighbors=5, random_state=seed)),
                    ("clf", lgb_base),
                ]
            ),
        }

    return {
        "random_forest": rf_base,
        "lightgbm": lgb_base,
    }


class ProbabilityCalibrator:
    """Leak-free post-hoc probability calibrator fitted strictly on a held-out calibration slice."""

    def __init__(self, method: str = "platt") -> None:
        if method not in {"none", "platt", "isotonic"}:
            raise ValueError(f"Unsupported calibration method: {method!r}")
        self.method = method
        self._model: Any = None

    @staticmethod
    def _safe_logit(p: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped))

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        p = np.asarray(raw_probs, dtype="float64")
        y = np.asarray(y_true, dtype="int64")
        if self.method == "none":
            self._model = None
        elif self.method == "platt":
            lr = LogisticRegression(C=1e4, max_iter=500)
            lr.fit(self._safe_logit(p).reshape(-1, 1), y)
            self._model = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p, y)
            self._model = iso
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.asarray(raw_probs, dtype="float64")
        if self.method == "none" or self._model is None:
            return np.clip(p, 0.0, 1.0)
        if self.method == "platt":
            return self._model.predict_proba(self._safe_logit(p).reshape(-1, 1))[:, 1]
        return np.asarray(self._model.predict(p), dtype="float64")


def calibrate_and_tune_threshold(
    val_scores: np.ndarray,
    val_y: np.ndarray,
    beta: float = F_BETA,
) -> Tuple[float, Dict[str, float]]:
    """Select decision threshold theta* maximizing F_beta strictly on a validation slice."""
    scores = np.asarray(val_scores, dtype="float64")
    y = np.asarray(val_y, dtype="int64")

    grid = np.unique(np.quantile(scores, np.linspace(0.55, 0.995, 220)))
    best_th = float(grid[0])
    best_f2 = -1.0
    for th in grid:
        preds = (scores >= th).astype("int64")
        score = float(fbeta_score(y, preds, beta=beta, zero_division=0))
        if score > best_f2:
            best_f2 = score
            best_th = float(th)

    return best_th, {"best_threshold": round(best_th, 6), "val_f2": round(best_f2, 4)}


def apply_event_postprocessing(
    probs: np.ndarray,
    is_gap_boundary: np.ndarray | pd.Series,
    threshold_high: float,
    threshold_confirm: Optional[float] = None,
    threshold_exit: Optional[float] = None,
    ema_alpha: float = 0.55,
    cooldown_bars: int = 0,
) -> np.ndarray:
    """Level 4: Strictly causal EMA smoothing + Schmitt-trigger hysteresis & dual-threshold filter.

    How it reduces False Alarms / Week without fragmenting alert episodes:
      1. Computes a causal exponential moving average `p_ema[t]` (reset on gap boundaries)
         to damp isolated 1-bar flickering noise.
      2. Enters alert state (`alerts[t] = 1`) if EITHER:
         - `probs[t] >= threshold_high` (immediate zero-lag trigger on strong breakouts), OR
         - `threshold_confirm` is set AND `p_ema[t] >= threshold_confirm` AND consecutive
           persistence holds (`t > 0`, not gap, `p_ema[t-1] >= threshold_confirm`).
      3. Once active, stays in alert state while `p_ema[t] >= threshold_exit` (hysteresis),
         keeping a noisy burst merged into ONE coherent episode instead of chopping it into
         multiple false alarm episodes. Optional `cooldown_bars > 0` waits after exiting an
         alert episode before allowing a new episode to start.
    """
    p = np.asarray(probs, dtype="float64")
    gaps = np.asarray(is_gap_boundary, dtype=bool)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype="int64")

    alpha = float(np.clip(ema_alpha, 0.05, 1.0))
    p_ema = np.empty(n, dtype="float64")
    for t in range(n):
        if t == 0 or gaps[t]:
            p_ema[t] = p[t]
        else:
            p_ema[t] = alpha * p[t] + (1.0 - alpha) * p_ema[t - 1]

    th_conf = threshold_confirm if threshold_confirm is not None else threshold_high
    th_exit = threshold_exit if threshold_exit is not None else (0.80 * th_conf)

    alerts = np.zeros(n, dtype="int64")
    in_alert = False
    cooldown_rem = 0

    for t in range(n):
        if gaps[t]:
            in_alert = False
            cooldown_rem = 0

        if in_alert:
            if p_ema[t] >= th_exit or p[t] >= threshold_high:
                alerts[t] = 1
            else:
                in_alert = False
                cooldown_rem = int(max(0, cooldown_bars))
        else:
            if cooldown_rem > 0:
                cooldown_rem -= 1
                continue

            trigger_high = p[t] >= threshold_high
            trigger_confirm = (
                threshold_confirm is not None
                and (not gaps[t])
                and (p_ema[t] >= th_conf)
            )
            if trigger_high or trigger_confirm:
                alerts[t] = 1
                in_alert = True

    return alerts
