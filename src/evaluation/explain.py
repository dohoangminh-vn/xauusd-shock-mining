"""Explainability: SHAP global/local (RQ3). Owner: TV4 — Hoàng Tuấn Anh (24022249)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import numpy as np


def shap_values_for(model: Any, X: pd.DataFrame, max_rows: int = 5000, seed: int = 42) -> Any:
    """``shap.TreeExplainer`` for RF/LightGBM on a seeded subsample of ``X`` (evaluation rows)."""
    import shap
    if len(X)>max_rows: X=X.sample(max_rows,random_state=seed)
    estimator=model.named_steps.get("model",model) if hasattr(model,"named_steps") else model
    return shap.TreeExplainer(estimator)(X)


def shap_global_importance(shap_values: Any, feature_names: list[str], group_map: dict) -> pd.DataFrame:
    """``feature, group, mean_abs_shap, rank`` (+ the sign of the median effect).
    Output: ``METRIC_FILES['shap_global']``."""
    values=np.asarray(getattr(shap_values,"values",shap_values))
    if values.ndim==3: values=values[:,:,1]
    mean=np.mean(np.abs(values),axis=0); signed=np.median(values,axis=0)
    group={f:g for g,cols in group_map.items() for f in cols}
    out=pd.DataFrame({"feature":feature_names,"group":[group.get(f,"unknown") for f in feature_names],"mean_abs_shap":mean,"median_shap":signed})
    out["rank"]=out.mean_abs_shap.rank(method="first",ascending=False).astype(int)
    return out.sort_values("rank").reset_index(drop=True)
