"""The progressive modeling ladder (Levels 0-4) as data + one fit/predict entry point.

The LADDER list is implemented (it IS the experiment design); ``fit_predict`` is TV4's job.
Owner: TV4 — Hoàng Tuấn Anh (24022249); Level 0 from TV3, Level 1 from TV2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from itertools import product
from sklearn.metrics import average_precision_score
from src.config import HYPERPARAM_GRIDS, F_BETA, DEFAULT_EVENT_COOLDOWN_BARS

from src.utils.splits import ProtocolMasks


@dataclass(frozen=True)
class ModelSpec:
    key: str                         # unique id used in every results table
    level: int                       # 0..4
    family: str                      # rule | isolation_forest | lof | decision_tree | logistic_regression | random_forest | lightgbm
    imbalance: str = "none"
    calibration: str = "none"
    postprocess: str = "none"        # none | cooldown | dual_threshold
    params: Dict[str, Any] = field(default_factory=dict)


LADDER: Tuple[ModelSpec, ...] = (
    ModelSpec("L0_rule", 0, "rule"),
    ModelSpec("L1_iforest", 1, "isolation_forest"),
    ModelSpec("L1_lof", 1, "lof"),
    ModelSpec("L2_tree", 2, "decision_tree", imbalance="cost_sensitive"),
    ModelSpec("L2_logreg", 2, "logistic_regression", imbalance="cost_sensitive"),
    ModelSpec("L3_rf_best", 3, "random_forest", imbalance="TBD", calibration="TBD"),
    ModelSpec("L3_lgbm_best", 3, "lightgbm", imbalance="TBD", calibration="TBD"),
    ModelSpec("L4_best_postprocess", 4, "TBD", imbalance="TBD", calibration="TBD", postprocess="TBD"),
)
# "TBD" entries are filled after the imbalance / calibration / post-processing benchmarks
# (experiments E09-E11 in docs/experiment_protocol.md). Log the choice in research_log.md.


@dataclass
class ScoredOutput:
    """What every ladder model returns for the ``evaluate`` rows of one protocol."""

    scores: np.ndarray                    # continuous risk score (higher = riskier)
    threshold: float                      # theta* chosen on the tune rows
    alerts: np.ndarray                    # 0/1 after post-processing
    info: Dict[str, Any] = field(default_factory=dict)   # fitted params, chosen hyper-params ...


def fit_predict(spec: ModelSpec, df: pd.DataFrame, masks: ProtocolMasks, feature_cols: List[str]) -> ScoredOutput:
    """Fit ``spec`` on ``masks.fit`` (label_valid & ~is_warmup rows), pick hyper-params /
    calibration / theta* / cooldown on ``masks.tune``, score ``masks.evaluate``.

    * Level 0 -> ``src.features.rule_baseline``; Level 1 -> ``src.unsupervised.anomaly`` (refit per fold).
    * Level 2-3 -> ``src.models.imbalance.build_model`` + grid in ``config.HYPERPARAM_GRIDS``
      (select by PR-AUC on tune rows).
    * Level 4 -> ``src.models.postprocess``.
    Never touch ``masks.evaluate`` labels inside this function.
    """
    from src.models.calibration import fit_calibrator, apply_calibrator
    from src.models.threshold import tune_threshold_fbeta
    from src.models.postprocess import cooldown_filter, dual_threshold_alerts
    from src.features.rule_baseline import tune_rule_baseline, rule_scores
    from src.unsupervised.anomaly import fit_score_anomaly_baselines
    from src.models.imbalance import build_model

    valid=df["label_valid"].astype(bool)
    if "is_warmup" in df: valid &= ~df["is_warmup"].astype(bool)
    fit_mask=masks.fit & valid; tune_mask=masks.tune & valid
    if not fit_mask.any() or not tune_mask.any(): raise ValueError(f"{masks.name}: fit and tune need valid labeled rows")
    y_tune=df.loc[tune_mask,"y_shock"].astype(int).to_numpy()
    if spec.family=="rule":
        rule=tune_rule_baseline(df,tune_mask)
        tune_scores=rule_scores(df.loc[tune_mask],rule); eval_scores=rule_scores(df.loc[masks.evaluate],rule)
        threshold=rule.threshold; tuned=rule.tuned_fbeta; info={"rule":rule.__dict__}
    elif spec.family in ("isolation_forest","lof"):
        scores=fit_score_anomaly_baselines(df.loc[fit_mask,feature_cols],df.loc[pd.concat([tune_mask,masks.evaluate],axis=1).any(axis=1),feature_cols])
        ordered=pd.concat([tune_mask,masks.evaluate],axis=1).any(axis=1)
        # scorer returns rows in original order after dropna handling; split by masks explicitly.
        both=df.loc[ordered,feature_cols]
        anomaly=scores[spec.family]
        positions=np.flatnonzero(ordered.to_numpy()); lookup=pd.Series(anomaly,index=positions)
        tune_pos=np.flatnonzero(tune_mask.to_numpy()); eval_pos=np.flatnonzero(masks.evaluate.to_numpy())
        tune_scores=lookup.reindex(tune_pos).to_numpy(); eval_scores=lookup.reindex(eval_pos).to_numpy()
        threshold,tuned=tune_threshold_fbeta(y_tune,tune_scores)
        info={"family":spec.family}
    elif spec.family in ("decision_tree","logistic_regression","random_forest","lightgbm"):
        family=spec.family; grid=HYPERPARAM_GRIDS.get(family,{})
        keys=list(grid); combos=[dict(zip(keys,values)) for values in product(*(grid[k] for k in keys))] if keys else [{}]
        if spec.params: combos=[{**p,**spec.params} for p in combos]
        y_fit=df.loc[fit_mask,"y_shock"].astype(int).to_numpy()
        best=None
        for params in combos:
            estimator=build_model(family,params,spec.imbalance if spec.imbalance!="TBD" else "none",y_fit)
            estimator.fit(df.loc[fit_mask,feature_cols],y_fit)
            tune_raw=estimator.predict_proba(df.loc[tune_mask,feature_cols])[:,1]
            ap=average_precision_score(y_tune,tune_raw) if len(np.unique(y_tune))>1 else -np.inf
            if best is None or ap>best[0]: best=(ap,params,estimator,tune_raw)
        _,params,estimator,tune_raw=best
        eval_raw=estimator.predict_proba(df.loc[masks.evaluate,feature_cols])[:,1]
        method=spec.calibration if spec.calibration!="TBD" else "none"
        calibrator=fit_calibrator(tune_raw,y_tune,method)
        tune_scores=apply_calibrator(calibrator,tune_raw); eval_scores=apply_calibrator(calibrator,eval_raw)
        threshold,tuned=tune_threshold_fbeta(y_tune,tune_scores)
        info={"params":params,"tune_pr_auc":float(best[0]),"calibration":method,"imbalance":spec.imbalance}
    else:
        raise ValueError(f"Unsupported or unresolved model family: {spec.family!r}")

    alerts=(np.asarray(eval_scores)>=threshold).astype(int)
    post=spec.postprocess
    if post=="cooldown":
        reset=df.loc[masks.evaluate,"is_gap_boundary"].to_numpy(dtype=bool) if "is_gap_boundary" in df else None
        alerts=cooldown_filter(alerts,DEFAULT_EVENT_COOLDOWN_BARS,reset)
    elif post=="dual_threshold":
        alerts=dual_threshold_alerts(eval_scores,threshold,.8*threshold)
    elif post not in ("none","TBD"):
        raise ValueError(f"Unknown postprocess method: {post}")
    info["tune_fbeta"]=float(tuned)
    return ScoredOutput(scores=np.asarray(eval_scores,dtype=float),threshold=float(threshold),alerts=alerts,info=info)


def get_spec(key: str) -> ModelSpec:
    for spec in LADDER:
        if spec.key == key:
            return spec
    raise KeyError(key)


def ladder_keys(levels: Optional[List[int]] = None) -> List[str]:
    return [s.key for s in LADDER if levels is None or s.level in levels]
