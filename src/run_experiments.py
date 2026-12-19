"""Master experimental runner for XAUUSD Shock Mining (Levels 0-4, CV, Calibration & Locked Test).

Owner: TV4 — Hoàng Tuấn Anh (24022249)

Zero-leakage protocol:
    - Phase A: 4-fold Expanding-Window Temporal CV strictly inside Train + Val (2021-2024).
               Every scaler, resampler, model, and F2 threshold is fit strictly inside each
               fold's training window (using an inner chronological 80/20 split for threshold tuning).
               Selects the overall Level 3 champion strictly by CV Mean PR-AUC (tie-break F2).
    - Phase B: Out-of-sample probability calibration (none / Platt / Isotonic) fitted on Val-H1
               (2024-01..2024-06) and evaluated strictly out-of-sample on Val-H2 (2024-07..2024-12);
               F2 threshold theta* and Level 4 causal hysteresis+EMA post-processing tuned strictly
               on Val-H2 for the CV champion (plus LightGBM for direct comparison).
    - Phase C: 5-seed stability check (seeds 42..46) on Train -> Val.
    - Phase D: Single locked evaluation on Test (2025-01-01..2026-02-27) using frozen parameters
               plus paired block-bootstrap significance tests (1,000 resamples).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.config import (
    DATA_PROCESSED_DIR,
    EXPANDING_CV_FOLDS,
    F_BETA,
    FEATURES_M15_PATH,
    RANDOM_SEED,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
    set_global_seed,
)
from src.evaluate import (
    configure_publication_matplotlib,
    evaluate_predictions,
    run_expanding_window_cv,
    save_vector_figure,
    summarize_cv_folds,
)
from src.features import fit_predict_rule_baseline
from src.models import (
    ProbabilityCalibrator,
    apply_event_postprocessing,
    build_interpretable_models,
    build_nonlinear_models,
    calibrate_and_tune_threshold,
)
from src.unsupervised import run_unsupervised_anomaly_baselines

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#333333"]


def _split_inner_chronological(df_tr: pd.DataFrame, val_frac: float = 0.20) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological 80/20 split strictly inside a training fold for leak-free threshold tuning."""
    cut = int(len(df_tr) * (1.0 - val_frac))
    return df_tr.iloc[:cut].reset_index(drop=True), df_tr.iloc[cut:].reset_index(drop=True)


def _fit_and_score_model(
    model_key: str,
    df_tr: pd.DataFrame,
    df_ev: pd.DataFrame,
    feature_cols: List[str],
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, float, bool]:
    """Fit specified model on df_tr (with inner-split F2 threshold), score df_ev."""
    inner_tr, inner_va = _split_inner_chronological(df_tr, val_frac=0.20)
    y_inner_va = inner_va["y_shock"].to_numpy(dtype="int64")

    if model_key == "L0_Rule_Baseline":
        combined = pd.concat([inner_tr, inner_va, df_ev], ignore_index=True)
        n1, n2 = len(inner_tr), len(inner_va)
        m_tr = pd.Series([True] * n1 + [False] * (n2 + len(df_ev)))
        m_va = pd.Series([False] * n1 + [True] * n2 + [False] * len(df_ev))
        m_ev = pd.Series([False] * (n1 + n2) + [True] * len(df_ev))
        ev_scores, params = fit_predict_rule_baseline(combined, m_tr, m_va, m_ev, beta=F_BETA)
        return ev_scores, float(params["val_optimal_threshold"]), False

    if model_key in {"L1_Isolation_Forest", "L1_LOF"}:
        sub_key = "isolation_forest" if model_key == "L1_Isolation_Forest" else "lof"
        va_scores = run_unsupervised_anomaly_baselines(
            inner_tr[feature_cols], inner_va[feature_cols], seed=seed
        )[sub_key]
        th, _ = calibrate_and_tune_threshold(va_scores, y_inner_va, beta=F_BETA)
        ev_scores = run_unsupervised_anomaly_baselines(
            df_tr[feature_cols], df_ev[feature_cols], seed=seed
        )[sub_key]
        return ev_scores, th, False

    def _build(train_y: np.ndarray) -> Any:
        pos = max(int(train_y.sum()), 1)
        neg = max(int(len(train_y) - pos), 1)
        spw = float(neg / pos)
        if model_key == "L2_Decision_Tree":
            return build_interpretable_models(seed=seed)["decision_tree"]
        if model_key == "L2_Logistic_Regression":
            return build_interpretable_models(seed=seed)["logistic_regression"]
        if model_key.startswith("L3_RF_"):
            strat = model_key.replace("L3_RF_", "")
            return build_nonlinear_models(imbalance_strategy=strat, scale_pos_weight=spw, seed=seed)["random_forest"]
        if model_key.startswith("L3_LGBM_"):
            strat = model_key.replace("L3_LGBM_", "")
            return build_nonlinear_models(imbalance_strategy=strat, scale_pos_weight=spw, seed=seed)["lightgbm"]
        raise ValueError(f"Unknown model_key: {model_key}")

    y_in_tr = inner_tr["y_shock"].to_numpy(dtype="int64")
    mdl_in = _build(y_in_tr)
    mdl_in.fit(inner_tr[feature_cols], y_in_tr)
    va_probs = mdl_in.predict_proba(inner_va[feature_cols])[:, 1]
    th, _ = calibrate_and_tune_threshold(va_probs, y_inner_va, beta=F_BETA)

    y_full_tr = df_tr["y_shock"].to_numpy(dtype="int64")
    mdl_full = _build(y_full_tr)
    mdl_full.fit(df_tr[feature_cols], y_full_tr)
    ev_probs = mdl_full.predict_proba(df_ev[feature_cols])[:, 1]
    return ev_probs, th, True


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute quantile-binned Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype="float64")
    yp = np.clip(np.asarray(y_prob, dtype="float64"), 0.0, 1.0)
    edges = np.unique(np.quantile(yp, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) <= 2:
        return float(abs(yt.mean() - yp.mean()))
    bin_ids = np.clip(np.digitize(yp, edges[1:-1], right=True), 0, len(edges) - 2)
    ece = 0.0
    n = len(yt)
    for b in range(len(edges) - 1):
        m = bin_ids == b
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(yt[m].mean()) - float(yp[m].mean()))
    return float(ece)


def paired_bootstrap_pr_auc_test(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 1000,
    block_size: int = 32,
    seed: int = RANDOM_SEED,
) -> Dict[str, float]:
    """Block-bootstrap test for difference in PR-AUC (model A minus baseline B) preserving autocorrelation."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    n_blocks = int(np.ceil(n / block_size))
    starts_pool = np.arange(0, max(1, n - block_size + 1))

    obs_a = float(average_precision_score(y_true, score_a))
    obs_b = float(average_precision_score(y_true, score_b))
    obs_diff = obs_a - obs_b

    diffs: List[float] = []
    for _ in range(n_boot):
        chosen = rng.choice(starts_pool, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in chosen])[:n]
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(float(average_precision_score(yt, score_a[idx]) - average_precision_score(yt, score_b[idx])))

    arr = np.asarray(diffs, dtype="float64")
    ci_lo, ci_hi = np.percentile(arr, [2.5, 97.5])
    p_one_sided = float(np.mean(arr <= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0))))
    return {
        "pr_auc_model": round(obs_a, 4),
        "pr_auc_baseline": round(obs_b, 4),
        "delta_pr_auc": round(obs_diff, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "p_one_sided": round(p_one_sided, 4),
        "p_two_sided": round(p_two_sided, 4),
        "n_valid_bootstraps": int(len(arr)),
    }


def _plot_calibration_reliability(
    y_val2: np.ndarray,
    cal_probs_map: Dict[str, np.ndarray],
    cal_df: pd.DataFrame,
    champion_label: str,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    configure_publication_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.95))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#666666", linestyle="--", linewidth=1.0, label="Perfect calibration")
    styles = [
        ("none", "Uncalibrated", OKABE_ITO[3], "o"),
        ("platt", "Platt Scaling", OKABE_ITO[0], "s"),
        ("isotonic", "Isotonic", OKABE_ITO[2], "^"),
    ]
    for key, label, col, mk in styles:
        p = np.clip(cal_probs_map[key], 0.0, 1.0)
        frac_pos, mean_pred = calibration_curve(y_val2, p, n_bins=10, strategy="quantile")
        brier = float(cal_df.loc[cal_df["calibration"] == key, "brier_score"].iloc[0])
        ax.plot(mean_pred, frac_pos, marker=mk, linewidth=1.5, color=col, label=f"{label} (Brier={brier:.4f})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.45)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Shock Frequency")
    ax.set_title(f"(a) Reliability Diagram — {champion_label} (Val-H2)")
    ax.legend(frameon=False, fontsize=7.0, loc="upper right")

    ax = axes[1]
    for key, label, col, _ in styles:
        ax.hist(
            np.clip(cal_probs_map[key], 0.0, 1.0),
            bins=40,
            density=True,
            histtype="step",
            linewidth=1.5,
            color=col,
            label=label,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Predicted Shock Probability")
    ax.set_ylabel("Density (log scale)")
    ax.set_title("(b) Calibration Effect on Score Distribution")
    ax.legend(frameon=False, fontsize=7.4, loc="upper right")

    fig.tight_layout()
    out_path = save_vector_figure(fig, "calibration_reliability", output_dir=output_dir)
    plt.close(fig)
    return out_path


def _plot_model_progression_and_pr_curves(
    y_test: np.ndarray,
    test_scores: Dict[str, np.ndarray],
    cv_summary_df: pd.DataFrame,
    test_ladder_df: pd.DataFrame,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    configure_publication_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.25), gridspec_kw={"width_ratios": [1.12, 1.0]})

    ax = axes[0]
    prevalence = float(y_test.mean())
    ax.axhline(prevalence, color="#777777", linestyle=":", linewidth=1.0, label=f"No-Skill ({prevalence:.3f})")
    curve_specs = [
        ("L0_Rule_Baseline", "L0: Rule Baseline", OKABE_ITO[6], "--"),
        ("L1_Isolation_Forest", "L1: Isolation Forest", OKABE_ITO[4], "-."),
        ("L2_Decision_Tree", "L2: Decision Tree", OKABE_ITO[1], ":"),
        ("L2_Logistic_Regression", "L2: Logistic Reg.", OKABE_ITO[5], "--"),
        ("L3_LGBM_best", "L3: LightGBM (Cal.)", OKABE_ITO[2], "-"),
        ("L3_RF_best", "L3: Random Forest (Cal.)", OKABE_ITO[0], "-"),
    ]
    for key, lbl, col, ls in curve_specs:
        if key not in test_scores:
            continue
        sc = test_scores[key]
        prec, rec, _ = precision_recall_curve(y_test, sc)
        ap = average_precision_score(y_test, sc)
        lw = 2.0 if key == "L3_RF_best" else 1.3
        if key == "L2_Decision_Tree":
            # Step plot avoids optimistic linear interpolation across coarse tree leaves (Davis & Goadrich)
            ax.step(rec[:-1], prec[:-1], where="post", color=col, linestyle=ls, linewidth=lw, label=f"{lbl} ({ap:.3f})")
        else:
            ax.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} ({ap:.3f})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.50)
    ax.set_xlabel("Recall (Candle-Level)")
    ax.set_ylabel("Precision (Candle-Level)")
    ax.set_title("(a) Precision–Recall Curves on Locked Test")
    ax.legend(frameon=False, fontsize=6.6, loc="upper right")

    ax = axes[1]
    ladder_map = [
        ("L0_Rule_Baseline", "L0 Rule"),
        ("L1_Isolation_Forest", "L1 IForest"),
        ("L1_LOF", "L1 LOF"),
        ("L2_Decision_Tree", "L2 DT"),
        ("L2_Logistic_Regression", "L2 LR"),
        ("L3_LGBM_best", "L3 LGBM"),
        ("L3_RF_best", "L3 RF"),
    ]
    cv_lookup = cv_summary_df.set_index("model")
    te_lookup = test_ladder_df.set_index("model_key")
    y_pos = np.arange(len(ladder_map))
    cv_means, cv_stds, te_vals, labels = [], [], [], []
    for key, short_lbl in ladder_map:
        labels.append(short_lbl)
        cv_key = str(te_lookup.loc[key, "cv_model_key"])
        cv_means.append(float(cv_lookup.loc[cv_key, "pr_auc_mean"]))
        cv_stds.append(float(cv_lookup.loc[cv_key, "pr_auc_std"]))
        te_vals.append(float(te_lookup.loc[key, "pr_auc"]))

    h = 0.36
    ax.barh(y_pos + h / 2, cv_means, xerr=cv_stds, height=h, color=OKABE_ITO[0], alpha=0.88, capsize=2.5, label="CV Mean ± Std")
    ax.barh(y_pos - h / 2, te_vals, height=h, color=OKABE_ITO[3], alpha=0.85, label="Locked Test")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlabel("PR-AUC $\\uparrow$")
    ax.set_title("(b) Model Progression: CV vs. Test")
    ax.legend(frameon=False, fontsize=7.2, loc="lower right")

    fig.tight_layout()
    out_path = save_vector_figure(fig, "model_progression_pr_curves", output_dir=output_dir)
    plt.close(fig)
    return out_path


def _plot_cv_concept_drift_folds(
    cv_folds_df: pd.DataFrame,
    test_ladder_df: pd.DataFrame,
    best_rf_key: str,
    best_lgbm_key: str,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    configure_publication_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9))
    fold_order = [f.name for f in EXPANDING_CV_FOLDS]
    x_labels = ["2023H1", "2023H2", "2024H1", "2024H2", "Test\n2025–26"]
    x = np.arange(len(x_labels))

    te_lu = test_ladder_df.set_index("model_key")
    tracks = [
        ("L0_Rule_Baseline", "L0_Rule_Baseline", "L0: Rule", OKABE_ITO[6], "--", "x"),
        ("L2_Logistic_Regression", "L2_Logistic_Regression", "L2: Logistic Reg.", OKABE_ITO[1], "-.", "s"),
        (best_lgbm_key, "L3_LGBM_best", "L3: LightGBM", OKABE_ITO[2], "-", "^"),
        (best_rf_key, "L3_RF_best", "L3: Random Forest", OKABE_ITO[0], "-", "o"),
    ]

    for cv_k, te_k, lbl, col, ls, mk in tracks:
        sub = cv_folds_df.loc[cv_folds_df["model"] == cv_k].set_index("fold").reindex(fold_order)
        pr_series = list(sub["pr_auc"].to_numpy()) + [float(te_lu.loc[te_k, "pr_auc"])]
        f2_series = list(sub["f2"].to_numpy()) + [float(te_lu.loc[te_k, "f2"])]
        axes[0].plot(x, pr_series, color=col, linestyle=ls, marker=mk, linewidth=1.5, label=lbl)
        axes[1].plot(x, f2_series, color=col, linestyle=ls, marker=mk, linewidth=1.5, label=lbl)

    for ax in axes:
        ax.axvline(3.5, color="#555555", linestyle=":", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=7.6)
        ax.set_xlabel("Evaluation Window (Expanding-Window CV → Test)")

    axes[0].set_ylabel("PR-AUC $\\uparrow$")
    axes[0].set_title("(a) PR-AUC Temporal Stability")
    axes[1].set_ylabel("$F_2$-Score $\\uparrow$")
    axes[1].set_title("(b) $F_2$-Score Temporal Stability")
    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper center", ncol=4, frameon=False, fontsize=7.4, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = save_vector_figure(fig, "cv_concept_drift_folds", output_dir=output_dir)
    plt.close(fig)
    return out_path


def _plot_level4_event_tradeoff(
    test_ladder_df: pd.DataFrame,
    champion_l3_key: str,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    configure_publication_matplotlib()
    fig, ax = plt.subplots(figsize=(6.4, 3.45))

    short_map = {
        "L0_Rule_Baseline": "L0 Rule",
        "L1_Isolation_Forest": "L1 IForest",
        "L1_LOF": "L1 LOF",
        "L2_Decision_Tree": "L2 Decision Tree",
        "L2_Logistic_Regression": "L2 LogReg",
        "L3_RF_best": "L3 RF (Cal.)",
        "L3_LGBM_best": "L3 LGBM (Cal.)",
        "L4_Best_PostProcessed": "L4 Champion + Hysteresis",
    }
    offsets = {
        "L0_Rule_Baseline": (-10, -14),
        "L1_Isolation_Forest": (-44, 9),
        "L1_LOF": (-45, -13),
        "L2_Decision_Tree": (7, 4),
        "L2_Logistic_Regression": (7, -11),
        "L3_RF_best": (7, 5),
        "L3_LGBM_best": (7, 5),
        "L4_Best_PostProcessed": (8, -12),
    }

    for idx, (_, row) in enumerate(test_ladder_df.iterrows()):
        mk_key = str(row["model_key"])
        fa = float(row["false_alarms_per_week"])
        er = float(row["event_recall"]) * 100.0
        col = OKABE_ITO[idx % len(OKABE_ITO)]
        is_l4 = mk_key == "L4_Best_PostProcessed"
        ax.scatter(
            fa,
            er,
            s=140 if is_l4 else 60,
            color=OKABE_ITO[2] if is_l4 else col,
            marker="*" if is_l4 else "o",
            zorder=5 if is_l4 else 4,
            edgecolors="#222222",
            linewidths=0.6,
        )
        dx, dy = offsets.get(mk_key, (6, 4))
        ax.annotate(
            short_map.get(mk_key, mk_key),
            (fa, er),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.3,
            fontweight="bold" if is_l4 else "normal",
        )

    l3 = test_ladder_df.loc[test_ladder_df["model_key"] == champion_l3_key].iloc[0]
    l4 = test_ladder_df.loc[test_ladder_df["model_key"] == "L4_Best_PostProcessed"].iloc[0]
    ax.annotate(
        "",
        xy=(float(l4["false_alarms_per_week"]), float(l4["event_recall"]) * 100.0),
        xytext=(float(l3["false_alarms_per_week"]), float(l3["event_recall"]) * 100.0),
        arrowprops={"arrowstyle": "->", "color": OKABE_ITO[3], "lw": 1.8},
    )
    ax.set_xlabel("False Alarms / Active Week $\\downarrow$ (Better → Left)")
    ax.set_ylabel("Event Recall (%) $\\uparrow$ (Better → Up)")
    ax.set_title("Event-Level Operating Trade-off on Locked Test (Levels 0 → 4)")
    ax.set_xlim(0.0, float(test_ladder_df["false_alarms_per_week"].max()) * 1.12)
    ax.set_ylim(25.0, 88.0)
    ax.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    out_path = save_vector_figure(fig, "level4_event_tradeoff", output_dir=output_dir)
    plt.close(fig)
    return out_path


def run_all_experiments(
    features_path: Path = FEATURES_M15_PATH,
    metrics_dir: Path = RESULTS_METRICS_DIR,
    figures_dir: Path = RESULTS_FIGURES_DIR,
    reuse_cv: bool = False,
) -> Dict[str, Any]:
    """Execute Phases A-D cleanly and save all metrics, predictions, and vector figures."""
    t0 = time.time()
    set_global_seed(RANDOM_SEED)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(features_path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    sel_meta = json.loads((metrics_dir / "selected_features.json").read_text(encoding="utf-8"))
    selected_features: List[str] = sel_meta["selected_features"]
    raw_features: List[str] = [f for flist in sel_meta["raw_feature_groups"].values() for f in flist]

    ready = df.loc[df["model_ready"].astype(bool)].reset_index(drop=True)
    df_train = ready.loc[ready["split"] == "train"].reset_index(drop=True)
    df_val = ready.loc[ready["split"] == "val"].reset_index(drop=True)
    df_test = ready.loc[ready["split"] == "test"].reset_index(drop=True)

    cv_folds_path = metrics_dir / "cv_expanding_window_folds.csv"
    cv_summary_path = metrics_dir / "cv_expanding_window_summary.csv"

    # -----------------------------------------------------------------------
    # PHASE A: 4-Fold Expanding-Window Temporal CV (Levels 0-3 + Imbalance Benchmark)
    # -----------------------------------------------------------------------
    if reuse_cv and cv_folds_path.exists() and cv_summary_path.exists():
        print("[Phase A] Reusing verified CV results from results/metrics/cv_expanding_window_*.csv")
        cv_folds_df = pd.read_csv(cv_folds_path)
        cv_summary_df = pd.read_csv(cv_summary_path)
    else:
        print("[Phase 0] Checking 23 raw vs 21 selected features on Train -> Val...")
        fs_check: Dict[str, Any] = {}
        for tag, cols in [("raw_23", raw_features), ("selected_21", selected_features)]:
            sc, th, is_p = _fit_and_score_model("L3_LGBM_none", df_train, df_val, cols, seed=RANDOM_SEED)
            fs_check[tag] = evaluate_predictions(df_val, sc, th, is_probability=is_p)
        (metrics_dir / "feature_selection_val_check.json").write_text(
            json.dumps(fs_check, indent=2), encoding="utf-8"
        )

        cv_models = [
            "L0_Rule_Baseline",
            "L1_Isolation_Forest",
            "L1_LOF",
            "L2_Decision_Tree",
            "L2_Logistic_Regression",
            "L3_RF_none",
            "L3_RF_cost_sensitive",
            "L3_RF_undersample",
            "L3_RF_smote",
            "L3_LGBM_none",
            "L3_LGBM_cost_sensitive",
            "L3_LGBM_undersample",
            "L3_LGBM_smote",
        ]
        all_fold_rows: List[pd.DataFrame] = []
        summary_rows: List[Dict[str, Any]] = []
        print(f"[Phase A] Running 4-fold Expanding-Window CV across {len(cv_models)} models...")
        for m_key in cv_models:
            tm = time.time()

            def _fold_fn(ftr: pd.DataFrame, fva: pd.DataFrame, _mk: str = m_key) -> Dict[str, float]:
                sc, th, is_p = _fit_and_score_model(_mk, ftr, fva, selected_features, seed=RANDOM_SEED)
                return evaluate_predictions(fva, sc, th, is_probability=is_p)

            fold_df = run_expanding_window_cv(ready, _fold_fn, folds=EXPANDING_CV_FOLDS)
            fold_df.insert(0, "model", m_key)
            all_fold_rows.append(fold_df)
            agg = summarize_cv_folds(fold_df)
            summary_rows.append({"model": m_key, **agg})
            print(
                f"  - {m_key:24s} | CV PR-AUC={agg['pr_auc_mean']:.4f}±{agg['pr_auc_std']:.4f} | "
                f"F2={agg['f2_mean']:.4f}±{agg['f2_std']:.4f} ({time.time() - tm:.1f}s)"
            )

        cv_folds_df = pd.concat(all_fold_rows, ignore_index=True)
        cv_summary_df = pd.DataFrame(summary_rows)
        cv_folds_df.to_csv(cv_folds_path, index=False)
        cv_summary_df.to_csv(cv_summary_path, index=False)

    # Select best RF, best LightGBM, and overall CV champion strictly from Phase A CV!
    rf_cv = cv_summary_df.loc[cv_summary_df["model"].str.startswith("L3_RF_")].sort_values(
        ["pr_auc_mean", "f2_mean"], ascending=False
    )
    lgb_cv = cv_summary_df.loc[cv_summary_df["model"].str.startswith("L3_LGBM_")].sort_values(
        ["pr_auc_mean", "f2_mean"], ascending=False
    )
    best_rf_key = str(rf_cv.iloc[0]["model"])
    best_rf_strat = best_rf_key.replace("L3_RF_", "")
    best_lgbm_key = str(lgb_cv.iloc[0]["model"])
    best_lgbm_strat = best_lgbm_key.replace("L3_LGBM_", "")

    # Overall CV champion (strictly by CV PR-AUC)
    if float(rf_cv.iloc[0]["pr_auc_mean"]) >= float(lgb_cv.iloc[0]["pr_auc_mean"]):
        champion_family = "RF"
        champion_cv_key = best_rf_key
        champion_l3_key = "L3_RF_best"
        champion_strat = best_rf_strat
    else:
        champion_family = "LGBM"
        champion_cv_key = best_lgbm_key
        champion_l3_key = "L3_LGBM_best"
        champion_strat = best_lgbm_strat

    print(
        f"[Phase A Selected] Best RF={best_rf_key} | Best LGBM={best_lgbm_key} | "
        f"Overall CV Champion={champion_cv_key}"
    )

    # -----------------------------------------------------------------------
    # PHASE B: Leak-Free Calibration (Val-H1 -> Val-H2) & Level 4 Hysteresis Tuning
    # -----------------------------------------------------------------------
    print("[Phase B] Out-of-sample Calibration (Val-H1 -> Val-H2) & Level 4 Hysteresis tuning...")
    val_ts = df_val["timestamp_utc"]
    df_val1 = df_val.loc[val_ts < pd.Timestamp("2024-07-01 00:00:00+00:00")].reset_index(drop=True)
    df_val2 = df_val.loc[val_ts >= pd.Timestamp("2024-07-01 00:00:00+00:00")].reset_index(drop=True)

    y_tr = df_train["y_shock"].to_numpy(dtype="int64")
    y_val1 = df_val1["y_shock"].to_numpy(dtype="int64")
    y_val2 = df_val2["y_shock"].to_numpy(dtype="int64")
    spw_train = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1))

    # Fit BOTH best RF and best LightGBM strictly on Train (2021-2023)
    best_rf_model = build_nonlinear_models(best_rf_strat, scale_pos_weight=spw_train, seed=RANDOM_SEED)["random_forest"]
    best_rf_model.fit(df_train[selected_features], y_tr)

    best_lgbm_model = build_nonlinear_models(best_lgbm_strat, scale_pos_weight=spw_train, seed=RANDOM_SEED)["lightgbm"]
    best_lgbm_model.fit(df_train[selected_features], y_tr)

    def _calibrate_family(model: Any, family_tag: str) -> Tuple[str, ProbabilityCalibrator, float, pd.DataFrame, Dict[str, np.ndarray]]:
        r_v1 = model.predict_proba(df_val1[selected_features])[:, 1]
        r_v2 = model.predict_proba(df_val2[selected_features])[:, 1]
        rows, objs, p_v2_map = [], {}, {}
        for method in ("none", "platt", "isotonic"):
            cal = ProbabilityCalibrator(method=method).fit(r_v1, y_val1)
            pv2 = cal.transform(r_v2)
            th_v2, _ = calibrate_and_tune_threshold(pv2, y_val2, beta=F_BETA)
            mv2 = evaluate_predictions(df_val2, pv2, th_v2, is_probability=True)
            ece = expected_calibration_error(y_val2, pv2, n_bins=10)
            objs[method] = cal
            p_v2_map[method] = pv2
            rows.append(
                {
                    "family": family_tag,
                    "calibration": method,
                    "brier_score": mv2["brier_score"],
                    "ece_10bin": round(ece, 5),
                    "pr_auc": mv2["pr_auc"],
                    "f2": mv2["f2"],
                }
            )
        cdf = pd.DataFrame(rows).sort_values("brier_score", ascending=True).reset_index(drop=True)
        best_m = str(cdf.iloc[0]["calibration"])
        th_star, _ = calibrate_and_tune_threshold(p_v2_map[best_m], y_val2, beta=F_BETA)
        return best_m, objs[best_m], th_star, cdf, p_v2_map

    rf_cal_name, rf_cal_obj, rf_theta, rf_cal_df, rf_v2_map = _calibrate_family(best_rf_model, "RF")
    lgb_cal_name, lgb_cal_obj, lgb_theta, lgb_cal_df, lgb_v2_map = _calibrate_family(best_lgbm_model, "LGBM")

    cal_all_df = pd.concat([rf_cal_df, lgb_cal_df], ignore_index=True)
    cal_all_df.to_csv(metrics_dir / "calibration_val_comparison.csv", index=False)

    if champion_family == "RF":
        champ_cal_name, champ_cal_obj, champ_theta = rf_cal_name, rf_cal_obj, rf_theta
        champ_cal_df, champ_v2_map = rf_cal_df, rf_v2_map
        champ_model = best_rf_model
    else:
        champ_cal_name, champ_cal_obj, champ_theta = lgb_cal_name, lgb_cal_obj, lgb_theta
        champ_cal_df, champ_v2_map = lgb_cal_df, lgb_v2_map
        champ_model = best_lgbm_model

    _plot_calibration_reliability(
        y_val2, champ_v2_map, champ_cal_df, champion_label=f"{champion_family} ({champion_strat})", output_dir=figures_dir
    )

    p_val2_champ = champ_v2_map[champ_cal_name]
    l3_val2_m = evaluate_predictions(df_val2, p_val2_champ, champ_theta, is_probability=True)
    print(
        f"  - Champion {champion_family} Cal={champ_cal_name} (Brier: {champ_cal_df.loc[champ_cal_df['calibration']=='none','brier_score'].iloc[0]:.5f} -> "
        f"{champ_cal_df.iloc[0]['brier_score']:.5f}) | theta*={champ_theta:.4f} | "
        f"Val-H2 EvRec={l3_val2_m['event_recall']:.3f}, FA/wk={l3_val2_m['false_alarms_per_week']:.2f}"
    )

    # Level 4 Causal EMA + Hysteresis Grid Search strictly on Val-H2
    l4_rows: List[Dict[str, Any]] = []
    for alpha in (0.40, 0.55, 0.70):
        for h_mult in (1.20, 1.40, 1.65):
            for c_mult in (0.95, 1.05, 1.15):
                for e_mult in (0.70, 0.85):
                    th_hi = float(min(0.95, champ_theta * h_mult))
                    th_cf = float(min(0.95, champ_theta * c_mult))
                    th_ex = float(min(th_cf, champ_theta * e_mult))
                    alerts_v2 = apply_event_postprocessing(
                        p_val2_champ,
                        is_gap_boundary=df_val2["is_gap_boundary"],
                        threshold_high=th_hi,
                        threshold_confirm=th_cf,
                        threshold_exit=th_ex,
                        ema_alpha=alpha,
                        cooldown_bars=0,
                    )
                    m = evaluate_predictions(
                        df_val2, p_val2_champ, threshold=champ_theta, alert_flags=alerts_v2, is_probability=True
                    )
                    l4_rows.append(
                        {
                            "ema_alpha": alpha,
                            "high_mult": h_mult,
                            "confirm_mult": c_mult,
                            "exit_mult": e_mult,
                            "threshold_high": round(th_hi, 5),
                            "threshold_confirm": round(th_cf, 5),
                            "threshold_exit": round(th_ex, 5),
                            "event_recall": m["event_recall"],
                            "false_alarms_per_week": m["false_alarms_per_week"],
                            "median_lead_time_bars": m["median_lead_time_bars"],
                            "f2_candle": m["f2"],
                            "precision_candle": m["precision"],
                        }
                    )
    l4_grid_df = pd.DataFrame(l4_rows)
    l4_grid_df.to_csv(metrics_dir / "level4_postprocessing_val_grid.csv", index=False)

    # Select Level 4 config strictly on Val-H2: retain >= 90% of L3 Event Recall while minimizing FA/week
    min_ev_rec = float(l3_val2_m["event_recall"]) * 0.90
    eligible = l4_grid_df.loc[l4_grid_df["event_recall"] >= min_ev_rec]
    if eligible.empty:
        # Safe fallback: retain >= 80% of L3 Event Recall
        eligible = l4_grid_df.loc[l4_grid_df["event_recall"] >= float(l3_val2_m["event_recall"]) * 0.80]
    if eligible.empty:
        eligible = l4_grid_df.sort_values("f2_candle", ascending=False).head(5)

    best_l4 = eligible.sort_values(["false_alarms_per_week", "event_recall"], ascending=[True, False]).iloc[0]
    l4_alpha = float(best_l4["ema_alpha"])
    l4_th_high = float(best_l4["threshold_high"])
    l4_th_conf = float(best_l4["threshold_confirm"])
    l4_th_exit = float(best_l4["threshold_exit"])
    print(
        f"  - Best Level 4 (Val-H2): alpha={l4_alpha}, hi={l4_th_high:.4f}, conf={l4_th_conf:.4f}, "
        f"exit={l4_th_exit:.4f} | EvRec={best_l4['event_recall']:.3f} (L3={l3_val2_m['event_recall']:.3f}), "
        f"FA/wk={best_l4['false_alarms_per_week']:.2f} (L3={l3_val2_m['false_alarms_per_week']:.2f})"
    )

    # -----------------------------------------------------------------------
    # PHASE C: 5-Seed Stability Check on Train -> Val
    # -----------------------------------------------------------------------
    seed_path = metrics_dir / "multiseed_stability.csv"
    if not (reuse_cv and seed_path.exists()):
        print("[Phase C] Running 5-seed stability check (seeds 42-46) on Train -> Val...")
        seed_rows: List[Dict[str, Any]] = []
        for sd in (42, 43, 44, 45, 46):
            for tag, mk in [("RF_best", best_rf_key), ("LGBM_best", best_lgbm_key)]:
                sc, th, is_p = _fit_and_score_model(mk, df_train, df_val, selected_features, seed=sd)
                m = evaluate_predictions(df_val, sc, th, is_probability=is_p)
                seed_rows.append({"model": tag, "cv_model_key": mk, "seed": sd, **m})
        pd.DataFrame(seed_rows).to_csv(seed_path, index=False)

    # -----------------------------------------------------------------------
    # PHASE D: SINGLE LOCKED TEST EVALUATION (2025-01-01 .. 2026-02-27)
    # -----------------------------------------------------------------------
    print("[Phase D] Evaluating locked Test with frozen Train+Val parameters...")
    y_val = df_val["y_shock"].to_numpy(dtype="int64")
    y_test = df_test["y_shock"].to_numpy(dtype="int64")

    test_ladder_rows: List[Dict[str, Any]] = []
    test_scores_store: Dict[str, np.ndarray] = {}

    def _run_baseline_test(model_key: str, display_name: str, level: int, cv_key: str) -> None:
        if model_key == "L0_Rule_Baseline":
            combined = pd.concat([df_train, df_val, df_test], ignore_index=True)
            n1, n2 = len(df_train), len(df_val)
            m_tr = pd.Series([True] * n1 + [False] * (n2 + len(df_test)))
            m_va = pd.Series([False] * n1 + [True] * n2 + [False] * len(df_test))
            m_te = pd.Series([False] * (n1 + n2) + [True] * len(df_test))
            sc_te, params = fit_predict_rule_baseline(combined, m_tr, m_va, m_te, beta=F_BETA)
            th, is_p = float(params["val_optimal_threshold"]), False
        elif model_key in {"L1_Isolation_Forest", "L1_LOF"}:
            sub_k = "isolation_forest" if model_key == "L1_Isolation_Forest" else "lof"
            sc_va = run_unsupervised_anomaly_baselines(
                df_train[selected_features], df_val[selected_features], seed=RANDOM_SEED
            )[sub_k]
            th, _ = calibrate_and_tune_threshold(sc_va, y_val, beta=F_BETA)
            sc_te = run_unsupervised_anomaly_baselines(
                df_train[selected_features], df_test[selected_features], seed=RANDOM_SEED
            )[sub_k]
            is_p = False
        else:
            mdl = build_interpretable_models(seed=RANDOM_SEED)[
                "decision_tree" if model_key == "L2_Decision_Tree" else "logistic_regression"
            ]
            mdl.fit(df_train[selected_features], y_tr)
            sc_va = mdl.predict_proba(df_val[selected_features])[:, 1]
            sc_te = mdl.predict_proba(df_test[selected_features])[:, 1]
            th, _ = calibrate_and_tune_threshold(sc_va, y_val, beta=F_BETA)
            is_p = True

        m = evaluate_predictions(df_test, sc_te, threshold=th, is_probability=is_p)
        test_ladder_rows.append(
            {"level": level, "model_key": model_key, "cv_model_key": cv_key, "display_name": display_name, "threshold": round(th, 5), **m}
        )
        test_scores_store[model_key] = sc_te

    _run_baseline_test("L0_Rule_Baseline", "L0: Statistical Rule Baseline", 0, "L0_Rule_Baseline")
    _run_baseline_test("L1_Isolation_Forest", "L1: Isolation Forest (Unsup.)", 1, "L1_Isolation_Forest")
    _run_baseline_test("L1_LOF", "L1: Local Outlier Factor (Unsup.)", 1, "L1_LOF")
    _run_baseline_test("L2_Decision_Tree", "L2: Decision Tree (Depth 4)", 2, "L2_Decision_Tree")
    _run_baseline_test("L2_Logistic_Regression", "L2: Logistic Regression", 2, "L2_Logistic_Regression")

    # Level 3 Calibrated RF & Calibrated LightGBM on Test
    raw_test_rf = best_rf_model.predict_proba(df_test[selected_features])[:, 1]
    p_test_rf_cal = rf_cal_obj.transform(raw_test_rf)
    m_rf_test = evaluate_predictions(df_test, p_test_rf_cal, threshold=rf_theta, is_probability=True)
    test_ladder_rows.append(
        {
            "level": 3,
            "model_key": "L3_RF_best",
            "cv_model_key": best_rf_key,
            "display_name": f"L3: Random Forest ({best_rf_strat} + {rf_cal_name})",
            "threshold": round(rf_theta, 5),
            **m_rf_test,
        }
    )
    test_scores_store["L3_RF_best"] = p_test_rf_cal

    raw_test_lgbm = best_lgbm_model.predict_proba(df_test[selected_features])[:, 1]
    p_test_lgbm_cal = lgb_cal_obj.transform(raw_test_lgbm)
    m_lgbm_test = evaluate_predictions(df_test, p_test_lgbm_cal, threshold=lgb_theta, is_probability=True)
    test_ladder_rows.append(
        {
            "level": 3,
            "model_key": "L3_LGBM_best",
            "cv_model_key": best_lgbm_key,
            "display_name": f"L3: LightGBM ({best_lgbm_strat} + {lgb_cal_name})",
            "threshold": round(lgb_theta, 5),
            **m_lgbm_test,
        }
    )
    test_scores_store["L3_LGBM_best"] = p_test_lgbm_cal

    # Level 4: CV Champion + Frozen Val-H2 Hysteresis/EMA Post-Processing
    p_test_champ = p_test_rf_cal if champion_family == "RF" else p_test_lgbm_cal
    raw_test_champ = raw_test_rf if champion_family == "RF" else raw_test_lgbm
    l4_test_alerts = apply_event_postprocessing(
        p_test_champ,
        is_gap_boundary=df_test["is_gap_boundary"],
        threshold_high=l4_th_high,
        threshold_confirm=l4_th_conf,
        threshold_exit=l4_th_exit,
        ema_alpha=l4_alpha,
        cooldown_bars=0,
    )
    l4_test_metrics = evaluate_predictions(
        df_test, p_test_champ, threshold=champ_theta, alert_flags=l4_test_alerts, is_probability=True
    )
    test_ladder_rows.append(
        {
            "level": 4,
            "model_key": "L4_Best_PostProcessed",
            "cv_model_key": champion_cv_key,
            "display_name": f"L4: {champion_family} ({champion_strat}+{champ_cal_name}) + Hysteresis",
            "threshold": round(l4_th_high, 5),
            **l4_test_metrics,
        }
    )

    test_ladder_df = pd.DataFrame(test_ladder_rows)
    test_ladder_df.to_csv(metrics_dir / "test_final_ladder.csv", index=False)

    # Full 4-strategy imbalance benchmark table (reused if already computed)
    imb_path = metrics_dir / "test_imbalance_benchmark.csv"
    if not (reuse_cv and imb_path.exists()):
        imb_rows: List[Dict[str, Any]] = []
        for fam in ("RF", "LGBM"):
            for strat in ("none", "cost_sensitive", "undersample", "smote"):
                mdl_key = "random_forest" if fam == "RF" else "lightgbm"
                mdl = build_nonlinear_models(strat, scale_pos_weight=spw_train, seed=RANDOM_SEED)[mdl_key]
                mdl.fit(df_train[selected_features], y_tr)
                p_va = mdl.predict_proba(df_val[selected_features])[:, 1]
                p_te = mdl.predict_proba(df_test[selected_features])[:, 1]
                th, _ = calibrate_and_tune_threshold(p_va, y_val, beta=F_BETA)
                m_te = evaluate_predictions(df_test, p_te, threshold=th, is_probability=True)
                cv_row = cv_summary_df.loc[cv_summary_df["model"] == f"L3_{fam}_{strat}"].iloc[0]
                imb_rows.append(
                    {
                        "family": fam,
                        "imbalance_strategy": strat,
                        "cv_pr_auc_mean": cv_row["pr_auc_mean"],
                        "cv_pr_auc_std": cv_row["pr_auc_std"],
                        "cv_f2_mean": cv_row["f2_mean"],
                        "cv_f2_std": cv_row["f2_std"],
                        "test_pr_auc": m_te["pr_auc"],
                        "test_f2": m_te["f2"],
                        "test_brier": m_te["brier_score"],
                        "test_event_recall": m_te["event_recall"],
                        "test_fa_per_week": m_te["false_alarms_per_week"],
                    }
                )
        pd.DataFrame(imb_rows).to_csv(imb_path, index=False)

    # Paired Block-Bootstrap Significance Tests (CV Champion vs baselines on Test)
    sig_tests = {
        "champion_vs_L0_rule": paired_bootstrap_pr_auc_test(
            y_test, p_test_champ, test_scores_store["L0_Rule_Baseline"], n_boot=1000, seed=RANDOM_SEED
        ),
        "champion_vs_L1_iforest": paired_bootstrap_pr_auc_test(
            y_test, p_test_champ, test_scores_store["L1_Isolation_Forest"], n_boot=1000, seed=RANDOM_SEED
        ),
        "champion_vs_L2_decision_tree": paired_bootstrap_pr_auc_test(
            y_test, p_test_champ, test_scores_store["L2_Decision_Tree"], n_boot=1000, seed=RANDOM_SEED
        ),
        "champion_vs_L2_logreg": paired_bootstrap_pr_auc_test(
            y_test, p_test_champ, test_scores_store["L2_Logistic_Regression"], n_boot=1000, seed=RANDOM_SEED
        ),
        "champion_vs_L3_runnerup": paired_bootstrap_pr_auc_test(
            y_test,
            p_test_champ,
            p_test_lgbm_cal if champion_family == "RF" else p_test_rf_cal,
            n_boot=1000,
            seed=RANDOM_SEED,
        ),
    }
    (metrics_dir / "test_statistical_significance.json").write_text(
        json.dumps(sig_tests, indent=2), encoding="utf-8"
    )

    # Persist locked Test predictions locally for post-hoc analysis & demo
    pred_df = df_test.loc[
        :,
        [
            "timestamp_utc",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "is_gap_boundary",
            "session",
            "atr_causal",
            "fwd_magnitude",
            "fwd_efficiency",
            "fwd_peak_offset",
            "y_shock",
            "shock_event_id",
            "extreme_episode_id",
            "range_atr_14",
        ],
    ].copy()
    pred_df["prob_champ_raw"] = raw_test_champ
    pred_df["prob_champ_cal"] = p_test_champ
    pred_df["prob_lgbm_cal"] = p_test_lgbm_cal
    pred_df["prob_rf_cal"] = p_test_rf_cal
    pred_df["alert_l3"] = (p_test_champ >= champ_theta).astype(int)
    pred_df["alert_l4"] = l4_test_alerts
    pred_df["score_l0_rule"] = test_scores_store["L0_Rule_Baseline"]
    pred_df["score_l1_iforest"] = test_scores_store["L1_Isolation_Forest"]
    pred_df["prob_l2_logreg"] = test_scores_store["L2_Logistic_Regression"]
    pred_df.to_csv(DATA_PROCESSED_DIR / "test_predictions.csv", index=False)

    exp_config = {
        "champion_family": champion_family,
        "champion_cv_key": champion_cv_key,
        "champion_l3_key": champion_l3_key,
        "champion_strategy": champion_strat,
        "champion_calibration": champ_cal_name,
        "theta_star_f2": champ_theta,
        "best_rf_key": best_rf_key,
        "best_rf_strategy": best_rf_strat,
        "best_rf_calibration": rf_cal_name,
        "best_lgbm_key": best_lgbm_key,
        "best_lgbm_strategy": best_lgbm_strat,
        "best_lgbm_calibration": lgb_cal_name,
        "l4_ema_alpha": l4_alpha,
        "l4_threshold_high": l4_th_high,
        "l4_threshold_confirm": l4_th_conf,
        "l4_threshold_exit": l4_th_exit,
        "scale_pos_weight_train": spw_train,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (metrics_dir / "experiment_config_frozen.json").write_text(
        json.dumps(exp_config, indent=2), encoding="utf-8"
    )

    _plot_model_progression_and_pr_curves(
        y_test, test_scores_store, cv_summary_df, test_ladder_df, output_dir=figures_dir
    )
    _plot_cv_concept_drift_folds(
        cv_folds_df, test_ladder_df, best_rf_key, best_lgbm_key, output_dir=figures_dir
    )
    _plot_level4_event_tradeoff(test_ladder_df, champion_l3_key=champion_l3_key, output_dir=figures_dir)

    print(f"\n[OK] All Phases completed in {time.time() - t0:.1f}s!")
    print(
        test_ladder_df[
            [
                "level",
                "display_name",
                "pr_auc",
                "f2",
                "brier_score",
                "event_recall",
                "false_alarms_per_week",
                "median_lead_time_bars",
            ]
        ].to_string(index=False)
    )
    return exp_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-cv", action="store_true", help="Reuse verified Phase A CV tables if present.")
    args = parser.parse_args()
    run_all_experiments(reuse_cv=args.reuse_cv)
