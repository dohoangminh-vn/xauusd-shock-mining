"""Stage 4 orchestrator (wiring implemented): run every ladder model through expanding-window CV
and the Val hold-out, save ``cv_expanding_window_results.csv``. Run: ``python -m src.pipeline models``."""

from __future__ import annotations

from typing import List, Optional

import pandas as pd

from src.config import METRIC_FILES
from src.evaluation.cv import run_expanding_window_cv, summarize_cv
from src.evaluation.scoring import evaluate_output
from src.features.registry import selected_or_all_features
from src.models.ladder import LADDER, fit_predict
from src.utils.io import load_features, load_labeled, save_metrics, write_run_metadata


def run_model_selection(keys: Optional[List[str]] = None) -> pd.DataFrame:
    feats = load_features()
    labeled = load_labeled()
    feats["close"] = labeled["close"].to_numpy()       # for event peak / lead time only
    cols = selected_or_all_features()
    rows = []
    for spec in LADDER:
        if keys and spec.key not in keys:
            continue
        per_fold = run_expanding_window_cv(
            feats,
            fit_predict_fn=lambda df, masks, s=spec: fit_predict(s, df, masks, cols),
            evaluate_fn=evaluate_output,
        )
        per_fold.insert(0, "model", spec.key)
        rows.append(per_fold)
    table = pd.concat(rows, ignore_index=True)
    save_metrics(table, METRIC_FILES["cv_results"])
    write_run_metadata("models", {"models": table["model"].unique().tolist()})
    print(summarize_cv(table, group_col="model"))
    return table
