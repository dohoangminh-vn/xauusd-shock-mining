"""Stage 2B: Unsupervised Shock Morphology Clustering & Anomaly Detection Baseline (Level 1).

Owner: TV2 — Vũ Thế Anh (24022261)

Responsibilities:
    1. Shock Morphology Clustering (ex-post episode descriptors fitted strictly on Train):
       - Extract 6 morphological descriptors for every extreme-magnitude episode (M_{t,H} >= tau_M):
         cum_norm_range, peak_fwd_magnitude, mean_efficiency, wick_fraction,
         duration_bars, reversion_ratio.
       - Benchmark K-Means vs. Hierarchical Agglomerative (Ward) vs. Gaussian Mixture (GMM)
         across K in {2..6} using Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz.
       - Fit the selected K-Means clustering strictly on Train, project Val & Test episodes onto
         the frozen Train centroids, and map each sustained shock_event_id to its morphology cluster
         for TV4's Slice Analysis.
    2. Level 1 Unsupervised Anomaly Detection Baseline (zero label usage):
       - Fit StandardScaler + IsolationForest and LocalOutlierFactor(novelty=True) strictly on
         Train causal features and output continuous anomaly scores (higher = more anomalous).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

from src.config import (
    LABEL_HORIZON_BARS,
    LABELED_M15_PATH,
    RANDOM_SEED,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
    UTC_SESSIONS,
    set_global_seed,
)
from src.evaluate import configure_publication_matplotlib, save_vector_figure

MORPHOLOGY_FEATURES: Tuple[str, ...] = (
    "cum_norm_range",
    "peak_fwd_magnitude",
    "mean_efficiency",
    "wick_fraction",
    "duration_bars",
    "reversion_ratio",
)

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
SESSION_ORDER = tuple(UTC_SESSIONS.keys())


def extract_shock_morphology_vectors(
    df_labeled: pd.DataFrame,
    episode_col: str = "extreme_episode_id",
    horizon: int = LABEL_HORIZON_BARS,
) -> pd.DataFrame:
    """Aggregate ex-post morphological descriptors for each distinct extreme/shock episode."""
    work = df_labeled.reset_index(drop=True)
    n = len(work)
    eps = 1e-12

    open_arr = work["open"].to_numpy(dtype="float64")
    high_arr = work["high"].to_numpy(dtype="float64")
    low_arr = work["low"].to_numpy(dtype="float64")
    close_arr = work["close"].to_numpy(dtype="float64")
    atr_arr = work["atr_causal"].to_numpy(dtype="float64")
    mag_arr = work["fwd_magnitude"].to_numpy(dtype="float64")
    eff_arr = work["fwd_efficiency"].to_numpy(dtype="float64")
    y_arr = work["y_shock"].fillna(0.0).to_numpy(dtype="float64")
    shock_id_arr = work["shock_event_id"].to_numpy(dtype="int64")
    ep_ids = work[episode_col].to_numpy(dtype="int64")
    splits = work["split"].to_numpy()
    sessions = work["session"].to_numpy()
    timestamps = work["timestamp_utc"].to_numpy()

    unique_eps = np.unique(ep_ids[ep_ids >= 0])
    rows: List[Dict[str, Any]] = []

    for eid in unique_eps:
        idxs = np.flatnonzero(ep_ids == eid)
        s = int(idxs[0])
        e = int(idxs[-1])
        win_start = min(s + 1, n - 1)
        win_end = min(e + horizon, n - 1)

        base_atr = float(atr_arr[s])
        if not np.isfinite(base_atr) or base_atr <= eps:
            continue

        win_high = float(np.max(high_arr[win_start : win_end + 1]))
        win_low = float(np.min(low_arr[win_start : win_end + 1]))
        cum_norm_range = (win_high - win_low) / (base_atr + eps)

        peak_fwd_mag = float(np.nanmax(mag_arr[idxs]))
        mean_eff = float(np.nanmean(eff_arr[idxs]))

        # Wick fraction across excursion candles [s+1 .. e+H]
        bar_rng = high_arr[win_start : win_end + 1] - low_arr[win_start : win_end + 1]
        bar_body = np.abs(close_arr[win_start : win_end + 1] - open_arr[win_start : win_end + 1])
        valid_rng = bar_rng > eps
        if np.any(valid_rng):
            wick_frac = float(np.mean(1.0 - (bar_body[valid_rng] / bar_rng[valid_rng])))
        else:
            wick_frac = 0.0

        # Reversion ratio: how much of the peak excursion from C_s reverted by bar (e + H)
        excursions = np.abs(close_arr[win_start : win_end + 1] - close_arr[s])
        peak_exc = float(np.max(excursions)) if len(excursions) else 0.0
        end_exc = float(abs(close_arr[win_end] - close_arr[s]))
        reversion_ratio = float(np.clip(1.0 - end_exc / (peak_exc + eps), 0.0, 1.0))

        sustained_ids = shock_id_arr[idxs]
        sustained_ids = sustained_ids[sustained_ids >= 0]
        has_sustained = bool(np.any(y_arr[idxs] == 1.0))

        rows.append(
            {
                "episode_id": int(eid),
                "start_idx": s,
                "end_idx": e,
                "start_timestamp_utc": str(timestamps[s]),
                "split": str(splits[s]),
                "session": str(sessions[s]),
                "has_sustained_shock": has_sustained,
                "sustained_bar_fraction": float(np.mean(y_arr[idxs] == 1.0)),
                "primary_shock_event_id": int(sustained_ids[0]) if len(sustained_ids) else -1,
                "cum_norm_range": float(cum_norm_range),
                "peak_fwd_magnitude": peak_fwd_mag,
                "mean_efficiency": mean_eff,
                "wick_fraction": float(np.clip(wick_frac, 0.0, 1.0)),
                "duration_bars": float(e - s + 1),
                "reversion_ratio": reversion_ratio,
            }
        )

    return pd.DataFrame(rows)


def fit_shock_clustering(
    train_morphology: pd.DataFrame,
    k_range: range = range(2, 7),
    selected_k: int = 3,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate K-Means, Ward Hierarchical, and GMM strictly on Train; return final K-Means model."""
    X_raw = train_morphology.loc[:, list(MORPHOLOGY_FEATURES)].to_numpy(dtype="float64")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    rows: List[Dict[str, Any]] = []
    fitted_kmeans: Dict[int, KMeans] = {}

    for k in k_range:
        # 1. K-Means
        km = KMeans(n_clusters=k, n_init=20, random_state=seed)
        lbl_km = km.fit_predict(X_scaled)
        fitted_kmeans[k] = km
        rows.append(
            {
                "algorithm": "KMeans",
                "k": k,
                "silhouette": round(float(silhouette_score(X_scaled, lbl_km)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, lbl_km)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, lbl_km)), 2),
                "inertia": round(float(km.inertia_), 2),
            }
        )

        # 2. Hierarchical Agglomerative (Ward)
        hc = AgglomerativeClustering(n_clusters=k, linkage="ward")
        lbl_hc = hc.fit_predict(X_scaled)
        rows.append(
            {
                "algorithm": "Hierarchical_Ward",
                "k": k,
                "silhouette": round(float(silhouette_score(X_scaled, lbl_hc)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, lbl_hc)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, lbl_hc)), 2),
                "inertia": np.nan,
            }
        )

        # 3. Gaussian Mixture Model (GMM)
        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=seed)
        lbl_gmm = gmm.fit_predict(X_scaled)
        rows.append(
            {
                "algorithm": "GMM_Full",
                "k": k,
                "silhouette": round(float(silhouette_score(X_scaled, lbl_gmm)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, lbl_gmm)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, lbl_gmm)), 2),
                "inertia": np.nan,
            }
        )

    selection_df = pd.DataFrame(rows)
    final_km = fitted_kmeans[selected_k]
    artifacts = {
        "scaler": scaler,
        "kmeans": final_km,
        "selected_k": selected_k,
        "feature_names": list(MORPHOLOGY_FEATURES),
    }
    return selection_df, artifacts


def assign_descriptive_cluster_names(
    train_ep: pd.DataFrame,
    cluster_col: str = "cluster_id",
) -> Dict[int, str]:
    """Assign objective, data-driven morphology names from Train cluster centroid characteristics."""
    summary = train_ep.groupby(cluster_col)[list(MORPHOLOGY_FEATURES)].mean()
    cids = list(summary.index)

    if len(cids) == 3:
        # Identify highest-reversion/lowest-efficiency cluster (Flash Spike / Choppy Reversal),
        # highest-duration/amplitude cluster (Extended Cascade Shock),
        # and remaining clean high-efficiency impulse cluster (Sharp Sustained Impulse).
        rev_score = summary["reversion_ratio"] - summary["mean_efficiency"]
        spike_cid = int(rev_score.idxmax())
        remaining = [c for c in cids if c != spike_cid]
        cascade_cid = int(summary.loc[remaining, "duration_bars"].idxmax())
        impulse_cid = [c for c in remaining if c != cascade_cid][0]
        return {
            spike_cid: "C_Spike_Reversion",
            impulse_cid: "C_Sharp_Sustained",
            cascade_cid: "C_Extended_Cascade",
        }

    return {int(c): f"Cluster_{int(c)}" for c in cids}


def plot_clustering_selection(
    selection_df: pd.DataFrame,
    selected_k: int = 3,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    """Plot Silhouette, Davies-Bouldin, and K-Means Elbow across K in {2..6}."""
    configure_publication_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55))

    algos = [
        ("KMeans", "K-Means", OKABE_ITO[0], "o"),
        ("Hierarchical_Ward", "Ward HC", OKABE_ITO[1], "s"),
        ("GMM_Full", "GMM", OKABE_ITO[2], "^"),
    ]

    for algo_key, label, color, marker in algos:
        sub = selection_df.loc[selection_df["algorithm"] == algo_key].sort_values("k")
        axes[0].plot(sub["k"], sub["silhouette"], marker=marker, color=color, linewidth=1.4, label=label)
        axes[1].plot(sub["k"], sub["davies_bouldin"], marker=marker, color=color, linewidth=1.4, label=label)

    km_sub = selection_df.loc[selection_df["algorithm"] == "KMeans"].sort_values("k")
    axes[2].plot(km_sub["k"], km_sub["inertia"], marker="o", color=OKABE_ITO[0], linewidth=1.5)

    for ax in axes:
        ax.axvline(selected_k, color=OKABE_ITO[3], linestyle="--", linewidth=0.9, alpha=0.85)
        ax.set_xticks(sorted(selection_df["k"].unique()))
        ax.set_xlabel("Number of Clusters ($K$)")

    axes[0].set_ylabel("Silhouette Score $\\uparrow$")
    axes[0].set_title("(a) Silhouette")
    axes[0].legend(frameon=False, fontsize=7.2, loc="best")

    axes[1].set_ylabel("Davies–Bouldin Index $\\downarrow$")
    axes[1].set_title("(b) Davies–Bouldin")

    axes[2].set_ylabel("Within-Cluster SSE $\\downarrow$")
    axes[2].set_title("(c) K-Means Elbow")

    fig.tight_layout()
    out_path = save_vector_figure(fig, "unsupervised_clustering_selection", output_dir=output_dir)
    plt.close(fig)
    return out_path


def plot_morphology_profiles(
    ep_train: pd.DataFrame,
    scaler: StandardScaler,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    """Plot standardized cluster centroid heatmap and session distribution on Train."""
    configure_publication_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Z-scored centroids per morphology cluster
    names = sorted(ep_train["cluster_name"].unique())
    raw_means = ep_train.groupby("cluster_name")[list(MORPHOLOGY_FEATURES)].mean().reindex(names)
    z_means = (raw_means.to_numpy() - scaler.mean_) / scaler.scale_

    ax = axes[0]
    im = ax.imshow(z_means, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    short_labels = ["Cum.\nRange", "Peak\nMag.", "Mean\nEffic.", "Wick\nFrac.", "Dur.\n(bars)", "Rev.\nRatio"]
    ax.set_xticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, fontsize=7.5)
    for i in range(z_means.shape[0]):
        for j in range(z_means.shape[1]):
            val = z_means[i, j]
            txt_c = "white" if abs(val) > 0.85 else "#111111"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.2, color=txt_c)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
    cbar.set_label("Centroid Z-Score", fontsize=7.5)
    ax.set_title("(a) Standardized Shock Morphology Centroids (Train)")

    # Panel B: Stacked bar of morphology cluster share per UTC session (Train)
    ax = axes[1]
    ct = pd.crosstab(ep_train["session"], ep_train["cluster_name"], normalize="index").reindex(
        index=SESSION_ORDER, columns=names, fill_value=0.0
    ) * 100.0
    bottom = np.zeros(len(SESSION_ORDER))
    x = np.arange(len(SESSION_ORDER))
    short_sess = ["Asian", "LDN", "LDN–NY", "NY", "Off"]
    for idx, cname in enumerate(names):
        vals = ct[cname].to_numpy()
        ax.bar(x, vals, bottom=bottom, color=OKABE_ITO[idx], width=0.58, label=cname, alpha=0.9)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(short_sess, fontsize=7.6)
    ax.set_ylim(0, 132)
    ax.set_ylabel("Share of Extreme Episodes (%)")
    ax.set_title("(b) Morphology Mix by UTC Session (Train)")
    ax.legend(frameon=False, fontsize=6.9, loc="upper center", ncol=1)

    fig.tight_layout()
    out_path = save_vector_figure(fig, "unsupervised_morphology_profiles", output_dir=output_dir)
    plt.close(fig)
    return out_path


def run_unsupervised_anomaly_baselines(
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    seed: int = RANDOM_SEED,
    lof_neighbors: int = 35,
) -> Dict[str, np.ndarray]:
    """Fit IsolationForest and LOF (novelty=True) on Train only and score X_eval.

    Returns:
        Dict mapping model name ('isolation_forest', 'lof') to continuous anomaly scores
        (higher score = more anomalous). Zero label usage.
    """
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train.to_numpy(dtype="float64"))
    X_ev = scaler.transform(X_eval.to_numpy(dtype="float64"))

    iforest = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    iforest.fit(X_tr)
    # Negate decision_function so higher score = stronger anomaly
    score_if = -iforest.decision_function(X_ev)

    lof = LocalOutlierFactor(
        n_neighbors=lof_neighbors,
        novelty=True,
        n_jobs=-1,
    )
    lof.fit(X_tr)
    score_lof = -lof.decision_function(X_ev)

    return {
        "isolation_forest": np.asarray(score_if, dtype="float64"),
        "lof": np.asarray(score_lof, dtype="float64"),
    }


def run_morphology_clustering_pipeline(
    labeled_path: Path = LABELED_M15_PATH,
    selected_k: int = 3,
    metrics_dir: Path = RESULTS_METRICS_DIR,
    figures_dir: Path = RESULTS_FIGURES_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run full TV2 Shock Morphology Clustering strictly fitted on Train and persist artifacts."""
    set_global_seed(RANDOM_SEED)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_labeled = pd.read_csv(labeled_path)
    df_labeled["timestamp_utc"] = pd.to_datetime(df_labeled["timestamp_utc"], utc=True)

    episodes = extract_shock_morphology_vectors(df_labeled, episode_col="extreme_episode_id")
    train_ep = episodes.loc[episodes["split"] == "train"].copy()

    selection_df, artifacts = fit_shock_clustering(
        train_ep, k_range=range(2, 7), selected_k=selected_k, seed=RANDOM_SEED
    )
    selection_df.to_csv(metrics_dir / "clustering_model_selection.csv", index=False)

    # Project all episodes onto Train-fitted scaler & K-Means centroids (zero leakage!)
    scaler: StandardScaler = artifacts["scaler"]
    km: KMeans = artifacts["kmeans"]
    X_all_scaled = scaler.transform(episodes.loc[:, list(MORPHOLOGY_FEATURES)].to_numpy(dtype="float64"))
    episodes["cluster_id"] = km.predict(X_all_scaled)

    train_ep = episodes.loc[episodes["split"] == "train"].copy()
    name_map = assign_descriptive_cluster_names(train_ep, cluster_col="cluster_id")
    episodes["cluster_name"] = episodes["cluster_id"].map(name_map)
    train_ep["cluster_name"] = train_ep["cluster_id"].map(name_map)

    # Build clean per-cluster profile table on Train + split counts
    profile_rows: List[Dict[str, Any]] = []
    for cid, cname in sorted(name_map.items()):
        sub_tr = train_ep.loc[train_ep["cluster_id"] == cid]
        sub_va = episodes.loc[(episodes["split"] == "val") & (episodes["cluster_id"] == cid)]
        sub_te = episodes.loc[(episodes["split"] == "test") & (episodes["cluster_id"] == cid)]
        row: Dict[str, Any] = {
            "cluster_id": int(cid),
            "cluster_name": cname,
            "n_train": int(len(sub_tr)),
            "train_share_pct": round(len(sub_tr) / len(train_ep) * 100.0, 2),
            "n_val": int(len(sub_va)),
            "n_test": int(len(sub_te)),
            "train_sustained_shock_pct": round(float(sub_tr["has_sustained_shock"].mean() * 100.0), 2),
        }
        for feat in MORPHOLOGY_FEATURES:
            row[f"mean_{feat}"] = round(float(sub_tr[feat].mean()), 4)
        profile_rows.append(row)

    profile_df = pd.DataFrame(profile_rows).sort_values("cluster_name").reset_index(drop=True)
    profile_df.to_csv(metrics_dir / "shock_morphology_clusters.csv", index=False)

    # Map every sustained shock_event_id across train/val/test to its morphology cluster
    # (using majority/first episode containing that shock_event_id)
    shock_bars = df_labeled.loc[df_labeled["shock_event_id"] >= 0, ["shock_event_id", "extreme_episode_id", "split", "session"]]
    ev_to_ep = shock_bars.groupby("shock_event_id").first().reset_index()
    ep_lookup = episodes.set_index("episode_id")[["cluster_id", "cluster_name"]]
    ev_assign = ev_to_ep.join(ep_lookup, on="extreme_episode_id")
    ev_assign.to_csv(metrics_dir / "event_cluster_assignments.csv", index=False)

    # Generate vector figures
    plot_clustering_selection(selection_df, selected_k=selected_k, output_dir=figures_dir)
    plot_morphology_profiles(train_ep, scaler=scaler, output_dir=figures_dir)

    print(f"[OK] TV2 clustering saved to {metrics_dir} (K={selected_k}, Train episodes={len(train_ep):,})")
    return selection_df, profile_df


if __name__ == "__main__":
    run_morphology_clustering_pipeline()
