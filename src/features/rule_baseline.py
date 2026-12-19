"""Level 0 — statistical rule baseline. Owner: TV3 — Nguyễn Tiến Ngọc Khánh (24022363)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from src.config import F_BETA, RULE_BASELINE_CANDIDATES


@dataclass(frozen=True)
class RuleBaseline:
    feature: str
    threshold: float
    tuned_fbeta: float


def tune_rule_baseline(
    df_features: pd.DataFrame,
    tune_mask: pd.Series,
    candidates: Sequence[str] = RULE_BASELINE_CANDIDATES,
    beta: float = F_BETA,
) -> RuleBaseline:
    """Pick the (feature, threshold) maximising F_beta on ``tune_mask`` rows (label_valid only).

    Threshold grid = quantiles 0.80..0.999 of the feature on the tune rows. Score for PR-AUC is
    the raw feature value; alert = ``feature >= threshold``. In CV, ``tune_mask`` = the fold's
    train rows; for the final table it is Val.

    Output row in ``METRIC_FILES['rule_baseline']``.
    Acceptance: ``test_rule_baseline_finds_planted_threshold``.
    """
    mask=pd.Series(tune_mask,index=df_features.index).astype(bool)&df_features.label_valid.astype(bool)&df_features.y_shock.notna()
    best=None
    for feature in candidates:
        x=pd.to_numeric(df_features.loc[mask,feature],errors="coerce").dropna()
        y=df_features.loc[x.index,"y_shock"].astype(int)
        if x.empty: continue
        for threshold in np.unique(np.quantile(x,np.linspace(.80,.999,100))):
            score=fbeta_score(y,(x>=threshold).astype(int),beta=beta,zero_division=0)
            candidate=RuleBaseline(feature,float(threshold),float(score))
            if best is None or candidate.tuned_fbeta>best.tuned_fbeta: best=candidate
    if best is None: raise ValueError("No valid tune rows for rule baseline")
    return best


def rule_scores(df_features: pd.DataFrame, rule: RuleBaseline) -> np.ndarray:
    """Continuous risk score (the rule feature) used for PR-AUC."""
    return pd.to_numeric(df_features[rule.feature],errors="coerce").to_numpy(dtype=float)
