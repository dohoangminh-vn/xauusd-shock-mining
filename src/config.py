"""Single source of truth: seeds, paths, temporal splits and every tunable parameter.

Rules
-----
* Every stage imports its constants from here. Do NOT hard-code a window, threshold,
  date or file name inside a module or notebook.
* Changing any value in this file is a research decision: log the date, the reason and
  the before/after value in ``docs/research_log.md``.
* Values marked ``# TODO(TVx)`` are placeholders that the owner must confirm with data.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# ===========================================================================
# 0. Reproducibility
# ===========================================================================
RANDOM_SEED: int = 42


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python stdlib and NumPy (pass ``seed`` to sklearn/LightGBM)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# ===========================================================================
# 1. Project paths
# ===========================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
DATA_INTERIM_DIR: Path = DATA_DIR / "interim"          # scores, fitted thresholds, cluster maps
RESULTS_DIR: Path = PROJECT_ROOT / "results"
RESULTS_METRICS_DIR: Path = RESULTS_DIR / "metrics"
RESULTS_FIGURES_DIR: Path = RESULTS_DIR / "figures"
RESULTS_RUNS_DIR: Path = RESULTS_DIR / "runs"          # run metadata (git hash, config snapshot)
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# Shared data contracts between stages (schemas live in src/utils/schemas.py)
CLEAN_M15_PATH: Path = DATA_PROCESSED_DIR / "xauusd_clean.csv"
LABELED_M15_PATH: Path = DATA_PROCESSED_DIR / "xauusd_labeled.csv"
FEATURES_M15_PATH: Path = DATA_PROCESSED_DIR / "features.csv"
SHOCK_EVENTS_PATH: Path = DATA_PROCESSED_DIR / "shock_events.csv"
LABEL_THRESHOLDS_PATH: Path = DATA_INTERIM_DIR / "label_thresholds.json"
SELECTED_FEATURES_PATH: Path = DATA_INTERIM_DIR / "selected_features.json"
EVENT_CLUSTERS_PATH: Path = DATA_INTERIM_DIR / "event_clusters.csv"
ANOMALY_SCORES_PATH: Path = DATA_INTERIM_DIR / "anomaly_scores.csv"
MODEL_SCORES_PATH: Path = DATA_INTERIM_DIR / "model_scores.csv"

# ===========================================================================
# 2. Dataset specification (verified on the 2026-02-28 Kaggle dump — Day-1 audit)
# ===========================================================================
KAGGLE_DATASET: str = "novandraanugrah/xauusd-gold-price-historical-data-2004present"
KAGGLE_URL: str = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
RAW_M1_FILENAME: str = "XAU_1m_data.csv"
RAW_M15_FILENAME: str = "XAU_15m_data.csv"   # optional fallback if a pre-resampled file is supplied
RAW_COLUMNS: Tuple[str, ...] = ("Date", "Open", "High", "Low", "Close", "Volume")
RAW_TIMEZONE: str = "Europe/Helsinki"        # MT4 server time (EET/EEST = UTC+2/+3)
TARGET_TIMEZONE: str = "UTC"
RESAMPLE_RULE: str = "15min"
BAR_MINUTES: int = 15

# Study window: latest ~5 years (119,630 M15 bars verified)
DATA_START_UTC: str = "2021-01-01 00:00:00+00:00"
DATA_END_UTC: str = "2026-02-27 23:59:59+00:00"

# A bar whose distance to the previous bar is >= this many minutes starts a new
# continuous segment (daily rollover, weekend, holiday, the 776h Sep-Oct 2025 outage).
GAP_THRESHOLD_MINUTES: int = 45
# A gap at least this long is a "weekend / holiday open" (is_weekend_open = True).
WEEKEND_GAP_MINUTES: int = 24 * 60

# ===========================================================================
# 3. Chronological Train / Validation / Test split (UTC, non-overlapping)
# ===========================================================================
TRAIN_START: str = "2021-01-01 00:00:00+00:00"
TRAIN_END: str = "2023-12-31 23:59:59+00:00"
VAL_START: str = "2024-01-01 00:00:00+00:00"
VAL_END: str = "2024-12-31 23:59:59+00:00"
TEST_START: str = "2025-01-01 00:00:00+00:00"
TEST_END: str = "2026-02-27 23:59:59+00:00"

SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test")
SPLIT_BOUNDS: Dict[str, Tuple[str, str]] = {
    "train": (TRAIN_START, TRAIN_END),
    "val": (VAL_START, VAL_END),
    "test": (TEST_START, TEST_END),
}

# The Test split stays locked until the Day-7 leakage audit is signed by all 4 members.
# Flip to True exactly once (and log it in research_log.md).
TEST_UNLOCKED: bool = False


@dataclass(frozen=True)
class TemporalFold:
    """Single expanding-window cross-validation fold (strictly inside Train + Val)."""

    name: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str


EXPANDING_CV_FOLDS: Tuple[TemporalFold, ...] = (
    TemporalFold("fold_1_2023H1", "2021-01-01 00:00:00+00:00", "2022-12-31 23:59:59+00:00",
                 "2023-01-01 00:00:00+00:00", "2023-06-30 23:59:59+00:00"),
    TemporalFold("fold_2_2023H2", "2021-01-01 00:00:00+00:00", "2023-06-30 23:59:59+00:00",
                 "2023-07-01 00:00:00+00:00", "2023-12-31 23:59:59+00:00"),
    TemporalFold("fold_3_2024H1", "2021-01-01 00:00:00+00:00", "2023-12-31 23:59:59+00:00",
                 "2024-01-01 00:00:00+00:00", "2024-06-30 23:59:59+00:00"),
    TemporalFold("fold_4_2024H2", "2021-01-01 00:00:00+00:00", "2024-06-30 23:59:59+00:00",
                 "2024-07-01 00:00:00+00:00", "2024-12-31 23:59:59+00:00"),
)

# Bars dropped between the end of a training window and the start of its evaluation
# window so that forward labels of the last training bars cannot see evaluation prices.
EMBARGO_BARS: int = 8  # >= max(SENSITIVITY_HORIZONS)

# Share (most recent part) of every training window reserved for calibration / threshold /
# cooldown tuning. The model itself never sees these rows.
TUNE_FRACTION: float = 0.20

# ===========================================================================
# 4. UTC trading sessions (mutually exclusive, half-open [start_hour, end_hour))
# ===========================================================================
UTC_SESSIONS: Dict[str, Tuple[int, int]] = {
    "Asian": (0, 7),
    "London": (7, 12),
    "London_NY_Overlap": (12, 16),
    "New_York": (16, 21),
    "Rollover_OffHours": (21, 24),
}
SESSION_NAMES: Tuple[str, ...] = tuple(UTC_SESSIONS)

# ===========================================================================
# 5. Forward-window shock labeling (TV2) — thresholds fitted on Train ONLY
# ===========================================================================
LABEL_HORIZON_BARS: int = 4                    # H = 4 M15 bars = 60 minutes ahead
SENSITIVITY_HORIZONS: Tuple[int, ...] = (2, 4, 8)
ATR_WINDOW: int = 14                           # causal ATR lookback N
MAGNITUDE_MODE: str = "close"                  # "close": max|C_{t+k}-C_t| | "high_low": extreme H/L  TODO(TV2)
MAGNITUDE_QUANTILE: float = 0.95               # tau_M = quantile of M_{t,H} on valid Train rows  TODO(TV2)
SENSITIVITY_MAGNITUDE_QUANTILES: Tuple[float, ...] = (0.95, 0.97)
EFFICIENCY_THRESHOLD: float = 0.50             # tau_E (fixed, not a quantile)  TODO(TV2)
SENSITIVITY_EFFICIENCY_THRESHOLDS: Tuple[float, ...] = (0.4, 0.5, 0.6)
TARGET_POSITIVE_RATE: Tuple[float, float] = (0.02, 0.05)   # sanity band for Train prevalence

# ===========================================================================
# 6. Unsupervised mining (TV2)
# ===========================================================================
MORPHOLOGY_POST_BARS: int = 8                  # bars after event end used for reversion ratio
CLUSTER_K_RANGE: Tuple[int, ...] = (2, 3, 4, 5, 6)
CLUSTER_METHODS: Tuple[str, ...] = ("kmeans", "hierarchical", "gmm")
ISOLATION_FOREST_PARAMS: Dict[str, object] = {"n_estimators": 300, "contamination": "auto"}
LOF_PARAMS: Dict[str, object] = {"n_neighbors": 35, "novelty": True}
ANOMALY_FIT_MAX_ROWS: int = 50_000             # LOF is O(n^2): subsample Train (seeded) if larger

# ===========================================================================
# 7. Causal feature engineering (TV3) — every window counts bars <= t
# ===========================================================================
FEATURE_GROUP_NAMES: Tuple[str, ...] = (
    "volatility_multiscale",
    "price_action_momentum",
    "tick_volume_dynamics",
    "temporal_session_context",
)
ATR_SHORT_WINDOW: int = 4
ATR_LONG_WINDOW: int = 32
RET_STD_WINDOWS: Tuple[int, ...] = (8, 32)
BOLLINGER_WINDOW: int = 20
PARKINSON_WINDOW: int = 16
ZSCORE_WINDOW: int = 32
EFFICIENCY_RATIO_WINDOW: int = 8
VOLUME_WINDOW: int = 32
FEATURE_WARMUP_BARS: int = 64                  # rows before this are NaN-allowed (dropped for modeling)

# Feature selection (fitted on Train only)
SPEARMAN_CORR_THRESHOLD: float = 0.90
VIF_THRESHOLD: float = 10.0
MI_N_NEIGHBORS: int = 3

# Level 0 rule baseline candidates (feature, direction) — tuned on Val
RULE_BASELINE_CANDIDATES: Tuple[str, ...] = ("range_atr", "abs_ret_z")

# ===========================================================================
# 8. Modeling ladder (TV4)
# ===========================================================================
IMBALANCE_STRATEGIES: Tuple[str, ...] = ("none", "cost_sensitive", "undersample", "smote")
CALIBRATION_METHODS: Tuple[str, ...] = ("none", "sigmoid", "isotonic")

HYPERPARAM_GRIDS: Dict[str, Dict[str, Tuple[object, ...]]] = {
    "decision_tree": {"max_depth": (3, 4, 5), "min_samples_leaf": (50, 200)},
    "logistic_regression": {"C": (0.01, 0.1, 1.0)},
    "random_forest": {"n_estimators": (300,), "max_depth": (6, 10, None), "min_samples_leaf": (20, 100)},
    "lightgbm": {
        "n_estimators": (300, 600),
        "learning_rate": (0.03, 0.1),
        "num_leaves": (15, 31),
        "min_child_samples": (50, 200),
    },
}

# ===========================================================================
# 9. Evaluation (TV4)
# ===========================================================================
F_BETA: float = 2.0                            # F2: recall weighted 2x over precision
DEFAULT_EVENT_COOLDOWN_BARS: int = 4
COOLDOWN_GRID: Tuple[int, ...] = (0, 2, 4, 8)
EVENT_MATCH_TOLERANCE_BARS: int = 2            # an alert up to k bars before event start still counts
ONSET_RANGE_ATR_MIN: float = 2.0               # Onset slice: range/ATR at t >= this ...
ONSET_CALM_LOOKBACK_BARS: int = 4              # ... while the previous k bars were all below it
N_ERROR_CASES: int = 5
ERROR_CASE_CONTEXT_BARS: int = 32

# ===========================================================================
# 10. Result file registry (results/metrics/) — see docs/data_contracts.md §5
# ===========================================================================
METRIC_FILES: Dict[str, str] = {
    # TV1
    "eda_distribution": "eda_distribution_summary.csv",
    "eda_acf": "eda_acf.csv",
    "eda_session_rates": "eda_session_shock_rates.csv",
    "eda_yearly_rates": "eda_yearly_shock_rates.csv",
    "eda_mann_whitney": "eda_mann_whitney_stats.csv",
    # TV2
    "label_sensitivity": "labeling_sensitivity.csv",
    "cluster_selection": "cluster_model_selection.csv",
    "cluster_profiles": "shock_morphology_clusters.csv",
    "anomaly_baselines": "anomaly_baselines.csv",
    # TV3
    "feature_selection": "feature_selection_mi_vif.csv",
    "rule_baseline": "rule_baseline.csv",
    # TV4
    "cv_results": "cv_expanding_window_results.csv",
    "imbalance_benchmark": "imbalance_benchmark.csv",
    "calibration": "calibration_comparison.csv",
    "postprocess": "event_postprocessing.csv",
    "test_ladder": "test_final_ladder.csv",
    "ablation": "ablation_feature_groups.csv",
    "slices": "slice_analysis.csv",
    "shap_global": "shap_global_importance.csv",
    "error_cases": "error_cases.csv",
}
