"""Stage 3: Causal Multi-Scale Feature Engineering (4 groups), Feature Selection & Level 0 Rule Baseline.

Owner: TV3 — Nguyễn Tiến Ngọc Khánh (24022363)

Input:
    data/processed/xauusd_labeled.csv (from TV2)

Output contract -> data/processed/features.csv:
    Identifier/target columns (timestamp_utc, open, high, low, close, volume, is_gap_boundary,
    session, split, atr_causal, fwd_magnitude, fwd_efficiency, fwd_peak_offset, label_valid,
    y_shock, shock_event_id, extreme_episode_id)
    PLUS 4 strictly causal, scale-invariant feature groups:
      Group 1 (volatility_multiscale):   range_atr_14, atr_14_pct, atr_ratio_4_32,
                                         rolling_std_ret_8, rolling_std_ret_32,
                                         bb_width_20, parkinson_vol_16
      Group 2 (price_action_momentum):   ret_zscore_32, abs_ret_zscore_32, body_ratio,
                                         wick_asymmetry, consec_dir_bars, past_efficiency_4
      Group 3 (tick_volume_dynamics):    vol_ratio_32, vol_tod_ratio, vol_zscore_32,
                                         vol_body_divergence
      Group 4 (temporal_session_context): hour_sin, hour_cos, is_asian, is_london,
                                         is_overlap, is_ny

Zero-leakage rule:
    - Every feature at bar t depends strictly on observations <= t.
    - Time-of-day median tick volume profile (vol_tod_ratio) and all feature selection
      statistics (Spearman correlation pruning, VIF, Mutual Information) are fitted
      strictly on split == 'train'.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import fbeta_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import (
    ATR_WINDOW,
    F_BETA,
    FEATURES_M15_PATH,
    LABELED_M15_PATH,
    RANDOM_SEED,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
    set_global_seed,
)
from src.evaluate import configure_publication_matplotlib, save_vector_figure

RAW_FEATURE_GROUPS: Dict[str, List[str]] = {
    "volatility_multiscale": [
        "range_atr_14",
        "atr_14_pct",
        "atr_ratio_4_32",
        "rolling_std_ret_8",
        "rolling_std_ret_32",
        "bb_width_20",
        "parkinson_vol_16",
    ],
    "price_action_momentum": [
        "ret_zscore_32",
        "abs_ret_zscore_32",
        "body_ratio",
        "wick_asymmetry",
        "consec_dir_bars",
        "past_efficiency_4",
    ],
    "tick_volume_dynamics": [
        "vol_ratio_32",
        "vol_tod_ratio",
        "vol_zscore_32",
        "vol_body_divergence",
    ],
    "temporal_session_context": [
        "hour_sin",
        "hour_cos",
        "is_asian",
        "is_london",
        "is_overlap",
        "is_ny",
    ],
}

META_COLUMNS: Tuple[str, ...] = (
    "timestamp_utc",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "is_gap_boundary",
    "session",
    "split",
    "atr_causal",
    "fwd_magnitude",
    "fwd_efficiency",
    "fwd_peak_offset",
    "label_valid",
    "y_shock",
    "shock_event_id",
    "extreme_episode_id",
)

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]


def _causal_intraday_log_return(df: pd.DataFrame) -> pd.Series:
    """Compute causal log-return using intra-bar ln(C_t/O_t) on gap boundaries to avoid gap jumps."""
    is_gap = df["is_gap_boundary"].astype(bool)
    prev_close = df["close"].shift(1)
    c2c = np.log(df["close"] / prev_close)
    o2c = np.log(df["close"] / df["open"])
    return pd.Series(np.where(is_gap | prev_close.isna(), o2c, c2c), index=df.index, dtype="float64")


def _causal_true_range(df: pd.DataFrame) -> pd.Series:
    is_gap = df["is_gap_boundary"].astype(bool)
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr_cont = np.maximum(hl, np.maximum(hc, lc))
    return pd.Series(np.where(is_gap | prev_close.isna(), hl, tr_cont), index=df.index, dtype="float64")


def build_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 1: Multi-scale volatility, Bollinger squeeze & Parkinson range estimator (causal)."""
    eps = 1e-12
    hl = df["high"] - df["low"]
    tr = _causal_true_range(df)
    log_ret = _causal_intraday_log_return(df)

    atr_4 = tr.rolling(4, min_periods=4).mean()
    atr_14 = tr.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()
    atr_32 = tr.rolling(32, min_periods=32).mean()

    bb_mean = df["close"].rolling(20, min_periods=20).mean()
    bb_std = df["close"].rolling(20, min_periods=20).std()

    log_hl_sq = np.log(np.maximum(df["high"] / (df["low"] + eps), 1.0)) ** 2
    parkinson_16 = np.sqrt(log_hl_sq.rolling(16, min_periods=16).mean() / (4.0 * np.log(2.0)))

    return pd.DataFrame(
        {
            "range_atr_14": hl / (atr_14 + eps),
            "atr_14_pct": (atr_14 / (df["close"] + eps)) * 100.0,
            "atr_ratio_4_32": atr_4 / (atr_32 + eps),
            "rolling_std_ret_8": log_ret.rolling(8, min_periods=8).std(),
            "rolling_std_ret_32": log_ret.rolling(32, min_periods=32).std(),
            "bb_width_20": (4.0 * bb_std) / (bb_mean + eps),
            "parkinson_vol_16": parkinson_16,
        },
        index=df.index,
    )


def build_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 2: Candlestick geometry, signed/abs return z-scores & past directional efficiency."""
    eps = 1e-12
    hl = df["high"] - df["low"]
    is_gap = df["is_gap_boundary"].astype(bool).to_numpy()
    log_ret = _causal_intraday_log_return(df)
    std_32 = log_ret.rolling(32, min_periods=32).std()

    ret_z = log_ret / (std_32 + eps)
    body_ratio = (df["close"] - df["open"]).abs() / (hl + eps)
    upper_wick = df["high"] - np.maximum(df["open"], df["close"])
    lower_wick = np.minimum(df["open"], df["close"]) - df["low"]
    wick_asym = (upper_wick - lower_wick) / (hl + eps)

    # Consecutive same-sign candle count (reset on gap boundaries, strictly causal)
    signs = np.sign(log_ret.fillna(0.0).to_numpy())
    consec = np.zeros(len(df), dtype="float64")
    run = 0.0
    for i in range(len(df)):
        s = signs[i]
        if is_gap[i] or s == 0.0:
            run = s
        elif np.sign(run) == s:
            run += s
        else:
            run = s
        consec[i] = abs(run)

    # Past 4-bar directional efficiency (falls back to intra-bar body ratio if gap occurred in last 4 bars)
    gap_in_past_4 = pd.Series(is_gap, index=df.index).rolling(4, min_periods=1).max().astype(bool)
    step_abs = (df["close"] - df["close"].shift(1)).abs()
    net_4 = (df["close"] - df["close"].shift(4)).abs()
    path_4 = step_abs.rolling(4, min_periods=4).sum()
    eff_4 = (net_4 / (path_4 + eps)).clip(0.0, 1.0)
    past_eff = eff_4.where(~gap_in_past_4 & eff_4.notna(), body_ratio)

    return pd.DataFrame(
        {
            "ret_zscore_32": ret_z,
            "abs_ret_zscore_32": ret_z.abs(),
            "body_ratio": body_ratio,
            "wick_asymmetry": wick_asym,
            "consec_dir_bars": consec,
            "past_efficiency_4": past_eff,
        },
        index=df.index,
    )


def build_volume_features(
    df: pd.DataFrame,
    train_mask: pd.Series,
    body_ratio: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Group 3: Tick volume dynamics with Train-only time-of-day median normalization."""
    eps = 1e-12
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    vol = df["volume"].astype("float64")

    vol_mean_32 = vol.rolling(32, min_periods=32).mean()
    vol_std_32 = vol.rolling(32, min_periods=32).std()
    vol_ratio_32 = vol / (vol_mean_32 + eps)
    vol_zscore_32 = (vol - vol_mean_32) / (vol_std_32 + eps)

    # Time-of-day 15-minute slot (0..95) median volume fitted strictly on Train
    slot = ts.dt.hour * 4 + (ts.dt.minute // 15)
    train_vol = vol.loc[train_mask]
    train_slot = slot.loc[train_mask]
    slot_medians = train_vol.groupby(train_slot).median().to_dict()
    global_train_med = float(train_vol.median())
    expected_tod_vol = slot.map(slot_medians).fillna(global_train_med)
    vol_tod_ratio = vol / (expected_tod_vol + eps)

    if body_ratio is None:
        hl = df["high"] - df["low"]
        body_ratio = (df["close"] - df["open"]).abs() / (hl + eps)
    vol_body_div = vol_tod_ratio / (body_ratio + 0.10)

    return pd.DataFrame(
        {
            "vol_ratio_32": vol_ratio_32,
            "vol_tod_ratio": vol_tod_ratio,
            "vol_zscore_32": vol_zscore_32,
            "vol_body_divergence": vol_body_div,
        },
        index=df.index,
    )


def build_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group 4: Cyclical UTC hour encodings and session indicators (Rollover_OffHours = ref)."""
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    hour_frac = ts.dt.hour + ts.dt.minute / 60.0
    angle = 2.0 * np.pi * hour_frac / 24.0
    sess = df["session"].astype(str)

    return pd.DataFrame(
        {
            "hour_sin": np.sin(angle),
            "hour_cos": np.cos(angle),
            "is_asian": (sess == "Asian").astype("float64"),
            "is_london": (sess == "London").astype("float64"),
            "is_overlap": (sess == "London_NY_Overlap").astype("float64"),
            "is_ny": (sess == "New_York").astype("float64"),
        },
        index=df.index,
    )


def build_all_features(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    """Assemble all 4 causal feature groups (23 raw features) without future leakage."""
    g1 = build_volatility_features(df)
    g2 = build_price_action_features(df)
    g3 = build_volume_features(df, train_mask=train_mask, body_ratio=g2["body_ratio"])
    g4 = build_temporal_features(df)
    return pd.concat([g1, g2, g3, g4], axis=1)


def get_feature_group_map(selected_features: Optional[Sequence[str]] = None) -> Dict[str, List[str]]:
    """Return {group_name: [feature_col, ...]} optionally filtered to selected features."""
    if selected_features is None:
        return {k: list(v) for k, v in RAW_FEATURE_GROUPS.items()}
    sel_set = set(selected_features)
    return {k: [f for f in v if f in sel_set] for k, v in RAW_FEATURE_GROUPS.items()}


def select_features_on_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    corr_threshold: float = 0.90,
    seed: int = RANDOM_SEED,
) -> Tuple[List[str], pd.DataFrame, pd.DataFrame]:
    """Prune highly collinear features (|Spearman| > threshold, keeping higher MI) & compute VIF on Train."""
    cols = list(X_train.columns)
    X_arr = X_train.to_numpy(dtype="float64")
    y_arr = y_train.to_numpy(dtype="int64")

    # 1. Mutual Information on Train
    mi_scores = mutual_info_classif(X_arr, y_arr, random_state=seed, n_neighbors=5)
    mi_map = dict(zip(cols, mi_scores))

    # 2. Spearman correlation matrix on Train
    corr_mat = X_train.corr(method="spearman").abs()

    # 3. Greedy collinearity pruning: for pairs with |rho| > corr_threshold, drop lower-MI feature
    dropped_reason: Dict[str, str] = {}
    pairs: List[Tuple[float, str, str]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rho = float(corr_mat.iloc[i, j])
            if rho > corr_threshold:
                pairs.append((rho, cols[i], cols[j]))
    pairs.sort(reverse=True)

    for rho, c1, c2 in pairs:
        if c1 in dropped_reason or c2 in dropped_reason:
            continue
        drop_col, keep_col = (c1, c2) if mi_map[c1] < mi_map[c2] else (c2, c1)
        dropped_reason[drop_col] = f"collinear_with_{keep_col} (|rho|={rho:.3f})"

    selected_cols = [c for c in cols if c not in dropped_reason]

    # 4. Compute VIF on Train (standardized non-constant selected features + intercept)
    X_sel_df = X_train.loc[:, selected_cols]
    non_const = [c for c in selected_cols if float(X_sel_df[c].std()) > 1e-12]
    vif_map: Dict[str, float] = {}
    if non_const:
        X_sel = X_sel_df.loc[:, non_const].to_numpy(dtype="float64")
        X_std = (X_sel - X_sel.mean(axis=0)) / X_sel.std(axis=0)
        X_vif = np.column_stack([np.ones(len(X_std)), X_std])
        for idx, col in enumerate(non_const):
            vif_map[col] = float(variance_inflation_factor(X_vif, idx + 1))

    # Map each feature to its group
    feat_to_group = {f: grp for grp, flist in RAW_FEATURE_GROUPS.items() for f in flist}

    rows: List[Dict[str, Any]] = []
    for col in cols:
        max_other_corr = float(corr_mat.loc[col].drop(index=col).max())
        rows.append(
            {
                "feature": col,
                "group": feat_to_group.get(col, "unknown"),
                "mutual_info_train": round(float(mi_map[col]), 6),
                "max_abs_spearman_train": round(max_other_corr, 4),
                "vif_post_pruning": round(vif_map[col], 3) if col in vif_map else np.nan,
                "selected": col in selected_cols,
                "drop_reason": dropped_reason.get(col, ""),
            }
        )

    report_df = pd.DataFrame(rows).sort_values(
        ["selected", "mutual_info_train"], ascending=[False, False]
    ).reset_index(drop=True)
    return selected_cols, report_df, corr_mat


def fit_predict_rule_baseline(
    df_features: pd.DataFrame,
    train_mask: pd.Series,
    val_mask: pd.Series,
    eval_mask: pd.Series,
    beta: float = F_BETA,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Level 0 Statistical Rule Baseline: composite standardized (range_atr_14 + vol_tod_ratio).

    Standardization stats are fitted strictly on Train; optimal F2 decision threshold is
    tuned strictly on Val. Returns continuous risk score on eval_mask and tuned parameters.
    """
    rule_cols = ["range_atr_14", "vol_tod_ratio"]
    tr_df = df_features.loc[train_mask, rule_cols]
    means = tr_df.mean()
    stds = tr_df.std().replace(0.0, 1.0)

    def _score(sub: pd.DataFrame) -> np.ndarray:
        z = (sub[rule_cols] - means) / stds
        # Simple equal-weight z-score rule + sigmoid mapping to [0, 1] for unified Brier/thresholding
        raw_z = 0.5 * z["range_atr_14"].to_numpy(dtype="float64") + 0.5 * z["vol_tod_ratio"].to_numpy(
            dtype="float64"
        )
        return raw_z

    val_scores = _score(df_features.loc[val_mask])
    val_y = df_features.loc[val_mask, "y_shock"].to_numpy(dtype="int64")

    # Grid search threshold on Validation percentiles to maximize F2
    grid = np.unique(np.quantile(val_scores, np.linspace(0.50, 0.99, 100)))
    best_th = float(grid[0])
    best_f2 = -1.0
    for th in grid:
        preds = (val_scores >= th).astype(int)
        f2 = float(fbeta_score(val_y, preds, beta=beta, zero_division=0))
        if f2 > best_f2:
            best_f2 = f2
            best_th = float(th)

    eval_scores = _score(df_features.loc[eval_mask])
    params: Dict[str, Any] = {
        "rule_features": rule_cols,
        "train_means": {k: round(float(v), 4) for k, v in means.items()},
        "train_stds": {k: round(float(v), 4) for k, v in stds.items()},
        "val_optimal_threshold": round(best_th, 4),
        "val_f2": round(best_f2, 4),
    }
    return eval_scores, params


def plot_feature_selection(
    report_df: pd.DataFrame,
    corr_mat: pd.DataFrame,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    """Plot Mutual Information ranking by group and Spearman correlation heatmap on Train."""
    configure_publication_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 4.1), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Mutual Information horizontal bar chart colored by feature group
    ax = axes[0]
    ordered = report_df.sort_values("mutual_info_train", ascending=True)
    grp_colors = {
        "volatility_multiscale": OKABE_ITO[0],
        "price_action_momentum": OKABE_ITO[1],
        "tick_volume_dynamics": OKABE_ITO[2],
        "temporal_session_context": OKABE_ITO[3],
    }
    colors = [grp_colors.get(g, "#777777") for g in ordered["group"]]
    alphas = [0.92 if s else 0.30 for s in ordered["selected"]]
    y_pos = np.arange(len(ordered))
    for i, (_, row) in enumerate(ordered.iterrows()):
        ax.barh(
            i,
            row["mutual_info_train"],
            color=colors[i],
            alpha=alphas[i],
            height=0.72,
            edgecolor="#333333" if not row["selected"] else "none",
            linestyle="--" if not row["selected"] else "-",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{r['feature']}{'' if r['selected'] else ' [drop]'}" for _, r in ordered.iterrows()],
        fontsize=6.8,
    )
    ax.set_xlabel("Mutual Information with Future Shock (Train)")
    ax.set_title("(a) Nonlinear Relevance (MI, Train)")

    # Legend for groups
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=grp_colors["volatility_multiscale"], label="Volatility"),
        Patch(facecolor=grp_colors["price_action_momentum"], label="Price Action"),
        Patch(facecolor=grp_colors["tick_volume_dynamics"], label="Tick Volume"),
        Patch(facecolor=grp_colors["temporal_session_context"], label="Temporal/Sess."),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=6.6, loc="lower right")

    # Panel B: Spearman |rho| heatmap on Train
    ax = axes[1]
    feat_order = [f for flist in RAW_FEATURE_GROUPS.values() for f in flist]
    c_ord = corr_mat.reindex(index=feat_order, columns=feat_order)
    im = ax.imshow(c_ord.to_numpy(), cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(feat_order)))
    ax.set_xticklabels(feat_order, rotation=90, fontsize=6.2)
    ax.set_yticks(range(len(feat_order)))
    ax.set_yticklabels(feat_order, fontsize=6.2)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
    cbar.set_label(r"$|\rho_{\mathrm{Spearman}}|$", fontsize=7.5)
    ax.set_title("(b) Feature Collinearity Matrix (Train)")

    fig.tight_layout()
    out_path = save_vector_figure(fig, "features_correlation_mi", output_dir=output_dir)
    plt.close(fig)
    return out_path


def run_feature_pipeline(
    input_path: Path = LABELED_M15_PATH,
    output_path: Optional[Path] = FEATURES_M15_PATH,
    metrics_dir: Path = RESULTS_METRICS_DIR,
    figures_dir: Path = RESULTS_FIGURES_DIR,
) -> pd.DataFrame:
    """Execute Stage 3 causal feature engineering, Train-only selection, and persist features.csv."""
    set_global_seed(RANDOM_SEED)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_labeled = pd.read_csv(input_path)
    df_labeled["timestamp_utc"] = pd.to_datetime(df_labeled["timestamp_utc"], utc=True)

    train_mask_all = df_labeled["split"] == "train"
    X_all = build_all_features(df_labeled, train_mask=train_mask_all)

    feature_cols_raw = list(X_all.columns)
    feature_valid = X_all.notna().all(axis=1)

    df_out = pd.concat(
        [df_labeled.loc[:, list(META_COLUMNS)], X_all],
        axis=1,
    )
    df_out["feature_valid"] = feature_valid
    df_out["model_ready"] = df_out["label_valid"].astype(bool) & df_out["feature_valid"].astype(bool)

    # Train-only feature selection on model_ready rows
    tr_ready = df_out["model_ready"] & (df_out["split"] == "train")
    selected_cols, report_df, corr_mat = select_features_on_train(
        df_out.loc[tr_ready, feature_cols_raw],
        df_out.loc[tr_ready, "y_shock"],
        corr_threshold=0.90,
        seed=RANDOM_SEED,
    )
    report_df.to_csv(metrics_dir / "feature_selection_mi_vif.csv", index=False)

    sel_payload = {
        "n_raw_features": len(feature_cols_raw),
        "n_selected_features": len(selected_cols),
        "selected_features": selected_cols,
        "selected_feature_groups": get_feature_group_map(selected_cols),
        "raw_feature_groups": RAW_FEATURE_GROUPS,
        "model_ready_counts": {
            sp: int((df_out["model_ready"] & (df_out["split"] == sp)).sum())
            for sp in ("train", "val", "test")
        },
    }
    (metrics_dir / "selected_features.json").write_text(
        json.dumps(sel_payload, indent=2), encoding="utf-8"
    )
    plot_feature_selection(report_df, corr_mat, output_dir=figures_dir)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(output_path, index=False)
        print(
            f"[OK] Saved features dataset: {output_path} ({len(df_out):,} bars; "
            f"{len(selected_cols)}/{len(feature_cols_raw)} features selected on Train)"
        )

    return df_out


if __name__ == "__main__":
    run_feature_pipeline()
