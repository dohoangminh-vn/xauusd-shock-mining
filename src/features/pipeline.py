"""Stage 3 orchestrator: xauusd_labeled.csv -> features.csv (+ selected_features.json). Wiring implemented."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import FEATURE_WARMUP_BARS, FEATURES_M15_PATH, LABELED_M15_PATH, METRIC_FILES, SELECTED_FEATURES_PATH
from src.features.price_action import build_price_action_features
from src.features.registry import all_feature_names, get_feature_group_map
from src.features.selection import select_features_on_train
from src.features.temporal import build_temporal_features
from src.features.volatility import build_volatility_features
from src.features.volume import build_volume_features, fit_volume_tod_profile
from src.utils.io import load_labeled, save_json, save_metrics, save_table, write_run_metadata
from src.utils.schemas import FEATURE_ID_COLUMNS, validate_features


def build_feature_frame(df_labeled: pd.DataFrame, fit_mask: Optional[pd.Series] = None) -> pd.DataFrame:
    """Id/target columns + every registered feature. ``fit_mask`` defaults to Train rows."""
    fit_mask = df_labeled["split"].eq("train") if fit_mask is None else fit_mask
    groups = get_feature_group_map()
    parts = {
        "volatility_multiscale": build_volatility_features(df_labeled),
        "price_action_momentum": build_price_action_features(df_labeled),
        "tick_volume_dynamics": build_volume_features(df_labeled, fit_volume_tod_profile(df_labeled, fit_mask)),
        "temporal_session_context": build_temporal_features(df_labeled),
    }
    for group, frame in parts.items():
        if list(frame.columns) != groups[group]:
            raise ValueError(f"{group}: columns {list(frame.columns)} != registry {groups[group]}")
    out = pd.concat([df_labeled[list(FEATURE_ID_COLUMNS)], *parts.values()], axis=1)
    # First rows of the study window cannot fill the longest rolling window -> excluded from fitting.
    out["is_warmup"] = pd.Series(range(len(out)), index=out.index) < FEATURE_WARMUP_BARS
    return validate_features(out, all_feature_names())


def run_feature_pipeline(input_path: Path = LABELED_M15_PATH, output_path: Optional[Path] = FEATURES_M15_PATH) -> pd.DataFrame:
    feats = build_feature_frame(load_labeled(input_path))
    fit = feats["split"].eq("train") & feats["label_valid"] & ~feats["is_warmup"]
    X = feats.loc[fit, all_feature_names()]
    selected, report = select_features_on_train(X, feats.loc[fit, "y_shock"])
    if output_path is not None:
        save_table(feats, output_path)
        save_json({"selected": selected, "fitted_on": "train"}, SELECTED_FEATURES_PATH)
        save_metrics(report, METRIC_FILES["feature_selection"])
        write_run_metadata("features", {"n_features": len(all_feature_names()), "n_selected": len(selected)})
    return feats
