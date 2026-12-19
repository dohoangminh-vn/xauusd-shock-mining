"""Shock morphology clustering (RQ1). Owner: TV2 — Vũ Thế Anh (24022261)."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score, normalized_mutual_info_score

from src.config import CLUSTER_K_RANGE, CLUSTER_METHODS, RANDOM_SEED


def scan_cluster_models(
    X_train: pd.DataFrame,
    k_range: Sequence[int] = CLUSTER_K_RANGE,
    methods: Sequence[str] = CLUSTER_METHODS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """StandardScaler (fit on X_train) + each method x k. Columns:
    ``method, k, silhouette, davies_bouldin, calinski_harabasz, inertia (kmeans only),
    bic (gmm only), min_cluster_size``.

    Output file: ``METRIC_FILES['cluster_selection']``.
    Acceptance: ``tests/test_tv2_unsupervised.py::test_scan_cluster_models_table``.
    """
    data=X_train.replace([np.inf,-np.inf],np.nan).dropna()
    scaler=StandardScaler().fit(data); z=scaler.transform(data); rows=[]
    for method in methods:
        for k in k_range:
            if k<2 or k>=len(z): continue
            if method=="kmeans":
                model=KMeans(n_clusters=k,n_init=10,random_state=seed).fit(z); labels=model.labels_
            elif method=="hierarchical":
                model=AgglomerativeClustering(n_clusters=k,linkage="ward").fit(z); labels=model.labels_
            elif method=="gmm":
                model=GaussianMixture(n_components=k,random_state=seed,n_init=3).fit(z); labels=model.predict(z)
            else: raise ValueError(f"Unknown clustering method: {method}")
            sizes=np.bincount(labels,minlength=k)
            rows.append({"method":method,"k":k,"silhouette":silhouette_score(z,labels),"davies_bouldin":davies_bouldin_score(z,labels),
                "calinski_harabasz":calinski_harabasz_score(z,labels),"inertia":getattr(model,"inertia_",np.nan),
                "bic":model.bic(z) if method=="gmm" else np.nan,"min_cluster_size":int(sizes.min())})
    return pd.DataFrame(rows)


def fit_final_clustering(
    X_train: pd.DataFrame, k: int, method: str = "kmeans", seed: int = RANDOM_SEED
) -> Tuple[object, object]:
    """Return ``(fitted_scaler, fitted_model)`` for the chosen (method, k)."""
    data=X_train.replace([np.inf,-np.inf],np.nan).dropna()
    scaler=StandardScaler().fit(data); z=scaler.transform(data)
    if method=="kmeans": model=KMeans(n_clusters=k,n_init=10,random_state=seed).fit(z)
    elif method=="hierarchical":
        model=AgglomerativeClustering(n_clusters=k,linkage="ward").fit(z)
        centers=np.vstack([z[model.labels_==i].mean(axis=0) for i in range(k)])
        model.centroids_=centers
    elif method=="gmm": model=GaussianMixture(n_components=k,random_state=seed,n_init=3).fit(z)
    else: raise ValueError(f"Unknown clustering method: {method}")
    return scaler,model


def assign_clusters(scaler: object, model: object, X: pd.DataFrame) -> pd.Series:
    """Cluster id for each event (Train fitted model applied to Val/Test events)."""
    x=X.replace([np.inf,-np.inf],np.nan); valid=x.notna().all(axis=1); out=pd.Series(-1,index=X.index,dtype="int64",name="cluster")
    if valid.any():
        z=scaler.transform(x.loc[valid])
        if hasattr(model,"predict"): labels=model.predict(z)
        else: labels=np.linalg.norm(z[:,None,:]-model.centroids_[None,:,:],axis=2).argmin(axis=1)
        out.loc[valid]=labels
    return out


def cluster_agreement(labels_a: pd.Series, labels_b: pd.Series) -> Dict[str, float]:
    """``{'ari': adjusted_rand_score, 'nmi': normalized_mutual_info}`` — K-Means vs HC/GMM robustness."""
    a,b=pd.Series(labels_a),pd.Series(labels_b)
    valid=a.notna()&b.notna()
    return {"ari":float(adjusted_rand_score(a[valid],b[valid])),"nmi":float(normalized_mutual_info_score(a[valid],b[valid]))}


def profile_clusters(morph: pd.DataFrame, cluster: pd.Series) -> pd.DataFrame:
    """Median of each morphology column per cluster + size + session mix, plus a proposed
    human-readable ``cluster_name`` (e.g. Flash Spike / Sustained Trend / Two-Sided Chop)
    that YOU justify from the medians. Output: ``METRIC_FILES['cluster_profiles']``.
    """
    from src.unsupervised.morphology import MORPHOLOGY_COLUMNS
    data=morph.copy(); data["cluster"]=pd.Series(cluster,index=data.index).to_numpy()
    rows=[]
    for cid,g in data.groupby("cluster",dropna=True):
        med=g[list(MORPHOLOGY_COLUMNS)].median().to_dict()
        # Names are deterministic summaries of the observed dominant shape.
        if med["reversion_ratio"]>=.55 and med["path_efficiency"]<.5: name="Flash Spike / Reversal"
        elif med["path_efficiency"]>=.65 and med["duration_bars"]>=2: name="Sustained Trend"
        else: name="Two-Sided / Mixed"
        row={"cluster":cid,"size":len(g),"cluster_name":name,**med}
        for session,share in g.session_at_start.value_counts(normalize=True).items(): row[f"session_share_{session}"]=share
        rows.append(row)
    return pd.DataFrame(rows)
