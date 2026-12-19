"""Stage 3: Causal Multi-Scale Feature Engineering (4 groups), Feature Selection & Level 0 Rule Baseline.

Owner: TV3 — Nguyễn Tiến Ngọc Khánh (24022363)

Input:
    data/processed/xauusd_labeled.csv (from TV2)

Output contract -> data/processed/features.csv:
    Identifier/target columns (timestamp_utc, session, split, label_valid, y_shock, shock_event_id)
    PLUS 16-20 strictly causal, scale-invariant features grouped into 4 ablation groups:
      Group 1 (volatility_multiscale):   Range/ATR, ATR_short/ATR_long, rolling log-ret std,
                                         Bollinger Band width squeeze, Parkinson/Garman-Klass vol
      Group 2 (price_action_momentum):   Rolling log-return z-score, body-to-range ratio,
                                         wick asymmetry, consecutive same-sign candles,
                                         past directional efficiency ratio
      Group 3 (tick_volume_dynamics):    Volume ratio vs rolling mean, time-of-day normalized
                                         volume ratio (Train-only profile), volume z-score,
                                         volume-body interaction/divergence
      Group 4 (temporal_session_context): Cyclical sin/cos of UTC hour, day-of-week,
                                         session one-hot indicators

Zero-leakage rule:
    - Every feature at bar t MUST depend strictly on observations <= t.
    - All feature selection (Spearman correlation pruning, VIF, Mutual Information) and
      time-of-day volume baselines MUST be fitted strictly on split == 'train'.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import FEATURES_M15_PATH, LABELED_M15_PATH, RANDOM_SEED


def build_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 1: Multi-scale volatility & squeeze/expansion ratios (causal, scale-invariant)."""
    raise NotImplementedError("TV3 (Nguyễn Tiến Ngọc Khánh): Implement Group 1 features.")


def build_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 2: Candlestick geometry & micro-momentum indicators (causal, scale-invariant)."""
    raise NotImplementedError("TV3 (Nguyễn Tiến Ngọc Khánh): Implement Group 2 features.")


def build_volume_features(
    df: pd.DataFrame,
    train_mask: pd.Series,
) -> pd.DataFrame:
    """Group 3: Tick volume dynamics with Train-only time-of-day median normalization."""
    raise NotImplementedError("TV3 (Nguyễn Tiến Ngọc Khánh): Implement Group 3 features.")


def build_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 4: Cyclical hour encodings (sin/cos), weekday, and UTC session indicators."""
    raise NotImplementedError("TV3 (Nguyễn Tiến Ngọc Khánh): Implement Group 4 features.")


def get_feature_group_map() -> Dict[str, List[str]]:
    """Return mapping {group_name: [feature_col, ...]} used by TV4 for Ablation Study."""
    raise NotImplementedError("TV3 (Nguyễn Tiến Ngọc Khánh): Return exact 4-group feature map.")


def select_features_on_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    corr_threshold: float = 0.90,
    seed: int = RANDOM_SEED,
) -> Tuple[List[str], pd.DataFrame]:
    """Prune collinear features (Spearman/VIF) and rank via Mutual Information on Train only."""
    raise NotImplementedError("TV3 (Nguyễn Tiến Ngọc Khánh): Implement Train-only feature selection.")


def fit_predict_rule_baseline(
    df_features: pd.DataFrame,
    train_mask: pd.Series,
    val_mask: pd.Series,
    eval_mask: pd.Series,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Level 0 Statistical Rule Baseline (e.g., |z_return| or Range/ATR threshold tuned on Val).

    Returns:
        Tuple of (continuous_risk_score_on_eval, tuned_rule_params).
    """
    raise NotImplementedError("TV3 (Nguyễn Tiến Ngọc Khánh): Implement Level 0 Rule Baseline.")


def run_feature_pipeline(
    input_path: Path = LABELED_M15_PATH,
    output_path: Optional[Path] = FEATURES_M15_PATH,
) -> pd.DataFrame:
    """Execute Stage 3 feature engineering and save features.csv."""
    raise NotImplementedError("TV3 (Nguyễn Tiến Ngọc Khánh): Wire feature pipeline and save CSV.")


if __name__ == "__main__":
    run_feature_pipeline()
