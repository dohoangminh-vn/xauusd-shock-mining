"""One-shot Test evaluation (wiring implemented). Run: ``python -m src.pipeline final-test``.

Refuses to run unless ``config.TEST_UNLOCKED`` is True (set only after the Day-7 audit).
"""

from __future__ import annotations

import pandas as pd

from src.config import METRIC_FILES, RESULTS_METRICS_DIR, TEST_UNLOCKED
from src.evaluation.scoring import evaluate_output
from src.features.registry import selected_or_all_features
from src.models.ladder import LADDER, fit_predict
from src.utils.io import load_features, load_labeled, save_metrics, write_run_metadata
from src.utils.splits import holdout_protocol


def run_final_test() -> pd.DataFrame:
    if not TEST_UNLOCKED:
        raise PermissionError("Test is locked (config.TEST_UNLOCKED = False). See docs/experiment_protocol.md §4.")
    out_path = RESULTS_METRICS_DIR / METRIC_FILES["test_ladder"]
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists — Test must be evaluated exactly once.")
    feats = load_features()
    feats["close"] = load_labeled()["close"].to_numpy()
    cols = selected_or_all_features()
    masks = holdout_protocol(feats, "test")
    rows = []
    for spec in LADDER:
        output = fit_predict(spec, feats, masks, cols)
        rows.append({"model": spec.key, "level": spec.level, **evaluate_output(feats.loc[masks.evaluate], output)})
    table = pd.DataFrame(rows)
    save_metrics(table, METRIC_FILES["test_ladder"])
    write_run_metadata("final_test", {"models": [s.key for s in LADDER]})
    return table
