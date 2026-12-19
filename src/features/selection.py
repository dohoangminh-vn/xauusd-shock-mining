"""Train-only feature selection. Owner: TV3 — Nguyễn Tiến Ngọc Khánh (24022363)."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import fbeta_score
from src.features.registry import get_feature_group_map

from src.config import MI_N_NEIGHBORS, RANDOM_SEED, SPEARMAN_CORR_THRESHOLD, VIF_THRESHOLD


def spearman_prune(X: pd.DataFrame, ranking: pd.Series, threshold: float = SPEARMAN_CORR_THRESHOLD) -> Tuple[List[str], pd.DataFrame]:
    """Greedy pruning: walk features in ``ranking`` order (best first); drop a feature if its
    |Spearman rho| with an already-kept feature exceeds ``threshold``.

    Returns ``(kept, dropped_table[feature, correlated_with, rho])``.
    """
    kept=[]; dropped=[]
    corr=X.corr(method="spearman").abs()
    for feature in ranking.index:
        conflict=next((k for k in kept if pd.notna(corr.loc[feature,k]) and corr.loc[feature,k] > threshold),None)
        if conflict is None: kept.append(feature)
        else: dropped.append({"feature":feature,"correlated_with":conflict,"rho":float(corr.loc[feature,conflict])})
    return kept,pd.DataFrame(dropped,columns=["feature","correlated_with","rho"])


def compute_vif(X: pd.DataFrame) -> pd.Series:
    """Variance Inflation Factor per column (standardise first; ``1 / (1 - R^2)``)."""
    x=X.replace([np.inf,-np.inf],np.nan).dropna().astype(float)
    if len(x)<2: return pd.Series(1.0,index=X.columns,name="vif")
    z=(x-x.mean())/x.std(ddof=0).replace(0,1)
    result={}
    for col in z:
        y=z[col].to_numpy(); others=z.drop(columns=col).to_numpy()
        if others.shape[1]==0: r2=0.0
        else:
            design=np.column_stack([np.ones(len(y)),others]); pred=design@np.linalg.lstsq(design,y,rcond=None)[0]
            ss=((y-pred)**2).sum(); total=((y-y.mean())**2).sum(); r2=1-ss/total if total>0 else 1.0
        result[col]=float(1/max(1-r2,1e-12))
    return pd.Series(result,name="vif").reindex(X.columns)


def mutual_info_ranking(X: pd.DataFrame, y: pd.Series, seed: int = RANDOM_SEED, n_neighbors: int = MI_N_NEIGHBORS) -> pd.Series:
    """``mutual_info_classif`` scores sorted descending (NaN rows dropped, fixed seed)."""
    data=X.replace([np.inf,-np.inf],np.nan).copy(); target=pd.Series(y,index=X.index)
    valid=data.notna().all(axis=1)&target.notna()
    if valid.sum()<2: raise ValueError("Not enough complete rows for mutual information")
    scores=mutual_info_classif(data.loc[valid],target.loc[valid].astype(int),random_state=seed,n_neighbors=min(n_neighbors,max(1,int(valid.sum())-1)))
    return pd.Series(scores,index=X.columns,name="mi_score").sort_values(ascending=False,kind="stable")


def select_features_on_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    corr_threshold: float = SPEARMAN_CORR_THRESHOLD,
    vif_threshold: float = VIF_THRESHOLD,
    seed: int = RANDOM_SEED,
) -> Tuple[List[str], pd.DataFrame]:
    """MI ranking -> Spearman pruning -> iterative VIF removal (drop max VIF > threshold).

    Returns ``(selected, report)`` where ``report`` has one row per feature:
    ``feature, group, mi_score, mi_rank, max_abs_spearman, vif, selected, drop_reason``.
    Output file: ``METRIC_FILES['feature_selection']``. Deterministic for a fixed seed.

    Acceptance: ``test_select_features_drops_duplicate_column``.
    """
    X=X_train.replace([np.inf,-np.inf],np.nan); valid=X.notna().all(axis=1)&pd.Series(y_train,index=X.index).notna()
    X=X.loc[valid]; y=pd.Series(y_train,index=X_train.index).loc[valid].astype(int)
    mi=mutual_info_ranking(X,y,seed)
    kept,dropped=spearman_prune(X,mi,corr_threshold)
    corr=X.corr(method="spearman").abs(); active=list(kept); vif=compute_vif(X[active])
    while active and vif.max()>vif_threshold:
        drop=vif.idxmax(); active.remove(drop); vif=compute_vif(X[active]) if active else pd.Series(dtype=float)
    group={f:g for g,cols in get_feature_group_map().items() for f in cols}
    dropmap={r.feature:("spearman",r.correlated_with,float(r.rho)) for r in dropped.itertuples()}
    for f in kept:
        if f not in active: dropmap[f]=( "vif", None, np.nan)
    rows=[]
    for rank,feature in enumerate(mi.index,1):
        pair=[corr.loc[feature,k] for k in X if k!=feature]
        reason=dropmap.get(feature)
        rows.append({"feature":feature,"group":group.get(feature,"unknown"),"mi_score":mi[feature],"mi_rank":rank,
            "max_abs_spearman":float(max(pair)) if pair else 0.0,"vif":float(compute_vif(X[[feature]]).iloc[0]) if feature in active else np.nan,
            "selected":feature in active,"drop_reason":None if reason is None else reason[0] + (f":{reason[1]}" if reason[1] else "")})
    return active,pd.DataFrame(rows)
