"""Stage 2B: Unsupervised Shock Morphology Clustering & Anomaly Detection Baseline (Level 1).

Owner: TV2 — Vũ Thế Anh (24022261)

Responsibilities:
    1. Shock Morphology Clustering (ex-post event descriptors fitted strictly on Train):
       - Extract per-event morphology vectors (cumulative normalized range, efficiency,
         upper/lower wick ratio, event duration, post-H mean reversion ratio).
       - Cluster via K-Means (cross-checked with Hierarchical Clustering / GMM).
       - Select optimal K objectively with Silhouette Score & Davies-Bouldin Index.
       - Interpret clusters (e.g., Flash Spike vs. Sustained Trend Shock vs. Two-Sided Chop)
         and map cluster assignments back to events for TV4's Slice Analysis.
    2. Unsupervised Anomaly Detection Baseline (Level 1 — zero label usage):
       - Fit StandardScaler + IsolationForest / LocalOutlierFactor strictly on Train
         causal features (from TV3's features.csv).
       - Output anomaly scores on Val/Test for unified evaluation by TV4.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED


def extract_shock_morphology_vectors(df_labeled: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ex-post morphological descriptors for each distinct shock_event_id."""
    raise NotImplementedError(
        "TV2 (Vũ Thế Anh): Compute per-event morphology descriptors "
        "(magnitude, efficiency, wick ratios, duration, post-shock reversion)."
    )


def fit_shock_clustering(
    train_morphology: pd.DataFrame,
    k_range: range = range(2, 7),
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Evaluate K-Means & Hierarchical/GMM over k_range using Silhouette and Davies-Bouldin."""
    raise NotImplementedError(
        "TV2 (Vũ Thế Anh): Fit scaler + clustering models strictly on Train events, "
        "return model selection summary table and fitted artifacts."
    )


def run_unsupervised_anomaly_baselines(
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> Dict[str, np.ndarray]:
    """Fit IsolationForest and LOF (novelty=True) on Train only and score X_eval.

    Returns:
        Dict mapping model name ('isolation_forest', 'lof') to continuous anomaly scores
        (higher score = more anomalous).
    """
    raise NotImplementedError(
        "TV2 (Vũ Thế Anh): Implement Level 1 Isolation Forest and LOF anomaly baselines."
    )
