"""Expanding-window temporal CV runner (implemented — it enforces the protocol).

TV4 supplies ``fit_predict_fn`` (src.models.ladder.fit_predict) and the metrics; this loop
guarantees that fit < tune < evaluate in time and that the masks never overlap.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np
import pandas as pd

from src.config import EXPANDING_CV_FOLDS, TemporalFold
from src.utils.splits import ProtocolMasks, fold_protocol


def check_protocol(df: pd.DataFrame, masks: ProtocolMasks) -> None:
    """Raise if masks overlap or are not chronologically ordered fit < tune < evaluate."""
    for a, b in (("fit", "tune"), ("fit", "evaluate"), ("tune", "evaluate")):
        if (getattr(masks, a) & getattr(masks, b)).any():
            raise AssertionError(f"[{masks.name}] {a} and {b} masks overlap")
    ts = df["timestamp_utc"]
    if masks.fit.any() and masks.tune.any() and ts[masks.fit].max() >= ts[masks.tune].min():
        raise AssertionError(f"[{masks.name}] fit rows must precede tune rows")
    last_before_eval = ts[masks.fit | masks.tune].max()
    if masks.evaluate.any() and last_before_eval >= ts[masks.evaluate].min():
        raise AssertionError(f"[{masks.name}] fit/tune rows must precede evaluate rows")


def run_expanding_window_cv(
    df: pd.DataFrame,
    fit_predict_fn: Callable[[pd.DataFrame, ProtocolMasks], object],
    evaluate_fn: Callable[[pd.DataFrame, object], Dict[str, float]],
    folds: Sequence[TemporalFold] = EXPANDING_CV_FOLDS,
) -> pd.DataFrame:
    """One row per fold: ``fold, n_fit, n_tune, n_eval, <metrics...>``."""
    rows = []
    for fold in folds:
        masks = fold_protocol(df, fold)
        check_protocol(df, masks)
        if not masks.evaluate.any():
            raise ValueError(f"{fold.name}: no evaluation rows (check data coverage)")
        output = fit_predict_fn(df, masks)
        n_eval = int(masks.evaluate.sum())
        if len(np.asarray(output.scores)) != n_eval:
            raise ValueError(f"{fold.name}: fit_predict returned {len(output.scores)} scores, expected {n_eval}")
        metrics = evaluate_fn(df.loc[masks.evaluate], output)
        rows.append({"fold": fold.name, "n_fit": int(masks.fit.sum()), "n_tune": int(masks.tune.sum()),
                     "n_eval": n_eval, **metrics})
    return pd.DataFrame(rows)


def summarize_cv(table: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    """Mean and std of every numeric metric (per ``group_col`` if given), plus a
    ``'<metric>_fmt' = 'mean ± std'`` column for the report."""
    numeric = [c for c in table.select_dtypes("number").columns if not c.startswith("n_")]
    grouped = table.groupby(group_col) if group_col else table.assign(_all="all").groupby("_all")
    mean, std = grouped[numeric].mean(), grouped[numeric].std(ddof=1)
    out = mean.add_suffix("_mean").join(std.add_suffix("_std"))
    for col in numeric:
        out[f"{col}_fmt"] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(mean[col], std[col])]
    return out.reset_index()
