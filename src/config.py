"""Shared configuration, deterministic seeds, paths, and temporal split definitions.

All pipeline stages (data_prep, labeling, unsupervised, features, models, evaluate)
MUST import constants from this module to guarantee zero data leakage and full
reproducibility across all 4 team members.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python stdlib and NumPy."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
RESULTS_METRICS_DIR: Path = RESULTS_DIR / "metrics"
RESULTS_FIGURES_DIR: Path = RESULTS_DIR / "figures"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# Standard intermediate artifacts (shared data contracts across TV1 -> TV4)
CLEAN_M15_PATH: Path = DATA_PROCESSED_DIR / "xauusd_clean.csv"
LABELED_M15_PATH: Path = DATA_PROCESSED_DIR / "xauusd_labeled.csv"
FEATURES_M15_PATH: Path = DATA_PROCESSED_DIR / "features.csv"

# ---------------------------------------------------------------------------
# Dataset specification (verified from live Kaggle download on 2026-02-28 dump)
# ---------------------------------------------------------------------------
KAGGLE_DATASET: str = "novandraanugrah/xauusd-gold-price-historical-data-2004present"
KAGGLE_URL: str = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
RAW_M1_FILENAME: str = "XAU_1m_data.csv"
RAW_M15_FILENAME: str = "XAU_15m_data.csv"  # Optional fallback if pre-resampled M15 is supplied
RAW_TIMEZONE: str = "Europe/Helsinki"  # Verified MT4 server time (EET/EEST = UTC+2/+3)
TARGET_TIMEZONE: str = "UTC"
RESAMPLE_RULE: str = "15min"
BAR_MINUTES: int = 15

# Study window: latest ~5 years of market regimes (119,630 M15 bars verified)
DATA_START_UTC: str = "2021-01-01 00:00:00+00:00"
DATA_END_UTC: str = "2026-02-27 23:59:59+00:00"

# Gap threshold (minutes) marking daily rollover, weekend, holiday, or broker outage
# (includes verified 776.2h outage: 2025-09-12 23:47 -> 2025-10-15 07:59 server time)
GAP_THRESHOLD_MINUTES: int = 45

# ---------------------------------------------------------------------------
# Chronological Train / Validation / Test split (UTC, strictly non-overlapping)
#   Train: 2021-01-01 .. 2023-12-31 (~59.2%, 3 full years)
#   Val:   2024-01-01 .. 2024-12-31 (~19.8%, 1 full year — tuning & threshold selection)
#   Test:  2025-01-01 .. 2026-02-27 (~21.0%, ~13 active months after Sep-Oct 2025 outage)
# ---------------------------------------------------------------------------
TRAIN_START: str = "2021-01-01 00:00:00+00:00"
TRAIN_END: str = "2023-12-31 23:59:59+00:00"
VAL_START: str = "2024-01-01 00:00:00+00:00"
VAL_END: str = "2024-12-31 23:59:59+00:00"
TEST_START: str = "2025-01-01 00:00:00+00:00"
TEST_END: str = "2026-02-27 23:59:59+00:00"


@dataclass(frozen=True)
class TemporalFold:
    """Single expanding-window cross-validation fold (strictly inside Train + Val)."""

    name: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str


# 4 balanced 6-month validation windows strictly inside Train + Val (2021-2024)
EXPANDING_CV_FOLDS: Tuple[TemporalFold, ...] = (
    TemporalFold(
        name="fold_1_2023H1",
        train_start="2021-01-01 00:00:00+00:00",
        train_end="2022-12-31 23:59:59+00:00",
        val_start="2023-01-01 00:00:00+00:00",
        val_end="2023-06-30 23:59:59+00:00",
    ),
    TemporalFold(
        name="fold_2_2023H2",
        train_start="2021-01-01 00:00:00+00:00",
        train_end="2023-06-30 23:59:59+00:00",
        val_start="2023-07-01 00:00:00+00:00",
        val_end="2023-12-31 23:59:59+00:00",
    ),
    TemporalFold(
        name="fold_3_2024H1",
        train_start="2021-01-01 00:00:00+00:00",
        train_end="2023-12-31 23:59:59+00:00",
        val_start="2024-01-01 00:00:00+00:00",
        val_end="2024-06-30 23:59:59+00:00",
    ),
    TemporalFold(
        name="fold_4_2024H2",
        train_start="2021-01-01 00:00:00+00:00",
        train_end="2024-06-30 23:59:59+00:00",
        val_start="2024-07-01 00:00:00+00:00",
        val_end="2024-12-31 23:59:59+00:00",
    ),
)

# ---------------------------------------------------------------------------
# UTC trading sessions (mutually exclusive, half-open [start_hour, end_hour))
# ---------------------------------------------------------------------------
UTC_SESSIONS: Dict[str, Tuple[int, int]] = {
    "Asian": (0, 7),
    "London": (7, 12),
    "London_NY_Overlap": (12, 16),
    "New_York": (16, 21),
    "Rollover_OffHours": (21, 24),
}

# ---------------------------------------------------------------------------
# Forward-window shock labeling defaults (fit thresholds strictly on Train)
# ---------------------------------------------------------------------------
LABEL_HORIZON_BARS: int = 4          # H = 4 M15 bars = 60 minutes ahead
SENSITIVITY_HORIZONS: Tuple[int, ...] = (2, 4, 8)
ATR_WINDOW: int = 14                 # Causal ATR lookback
MAGNITUDE_QUANTILE: float = 0.95     # Candidate tau_M quantile (verify P95 vs P97 on Train/Val)
EFFICIENCY_THRESHOLD: float = 0.50   # Directional persistence cutoff tau_E in [0, 1]

# ---------------------------------------------------------------------------
# Feature groups for structured Ablation Study (TV3 -> TV4)
# ---------------------------------------------------------------------------
FEATURE_GROUP_NAMES: Tuple[str, ...] = (
    "volatility_multiscale",
    "price_action_momentum",
    "tick_volume_dynamics",
    "temporal_session_context",
)

# Evaluation defaults
F_BETA: float = 2.0                  # F2-score: recall weighted 2x over precision
DEFAULT_EVENT_COOLDOWN_BARS: int = 4
