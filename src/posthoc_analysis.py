"""Stage 5B: Post-Hoc Ablation Study, Slice Analysis, Explainability (DT Rules + SHAP) & Error Analysis.

Owner: TV4 — Hoàng Tuấn Anh (24022249)

Reads frozen experiment config & locked Test predictions from src/run_experiments.py and produces:
    1. Feature-group Leave-One-Group-Out Ablation (CV + Locked Test) on the CV Champion:
       - results/metrics/ablation_feature_groups.csv
       - results/figures/ablation_feature_groups.pdf|.png
    2. Hard Slice Analysis (UTC Session, Onset Slice, Shock Morphology Clusters):
       - results/metrics/slice_analysis.csv
       - results/figures/slice_analysis.pdf|.png
    3. Explainability (Decision Tree IF-THEN rules, Logistic Regression coefficients, Global & Local TreeSHAP):
       - results/metrics/decision_tree_rules.txt
       - results/metrics/logreg_coefficients.csv
       - results/metrics/shap_importance.csv
       - results/figures/shap_global_summary.pdf|.png
       - results/figures/shap_local_cases.pdf|.png
    4. Close-Up Error Analysis (2 TP, 1 FN, 1 FP candlestick + probability case studies on Test):
       - results/metrics/error_analysis_cases.json
       - results/figures/error_analysis_candlesticks.pdf|.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import Patch, Rectangle
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from sklearn.tree import export_text

from src.config import (
    DATA_PROCESSED_DIR,
    EXPANDING_CV_FOLDS,
    F_BETA,
    FEATURES_M15_PATH,
    RANDOM_SEED,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
    UTC_SESSIONS,
    set_global_seed,
)
from src.evaluate import (
    configure_publication_matplotlib,
    evaluate_predictions,
    run_ablation_study,
    run_expanding_window_cv,
    save_vector_figure,
    summarize_cv_folds,
)
from src.models import (
    ProbabilityCalibrator,
    build_interpretable_models,
    build_nonlinear_models,
    calibrate_and_tune_threshold,
)
from src.run_experiments import _split_inner_chronological

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
SESSION_ORDER = tuple(UTC_SESSIONS.keys())


def _build_champion(exp_cfg: Dict[str, Any], spw: float, seed: int = RANDOM_SEED) -> Any:
    fam = exp_cfg["champion_family"]
    strat = exp_cfg["champion_strategy"]
    key = "random_forest" if fam == "RF" else "lightgbm"
    return build_nonlinear_models(strat, scale_pos_weight=spw, seed=seed)[key]


def _extract_tree_estimator(model: Any) -> Any:
    if hasattr(model, "named_steps") and "clf" in model.named_steps:
        return model.named_steps["clf"]
    return model


def _transform_for_tree_explainer(model: Any, X: pd.DataFrame) -> pd.DataFrame:
    if hasattr(model, "named_steps") and "scaler" in model.named_steps:
        arr = model.named_steps["scaler"].transform(X)
        return pd.DataFrame(arr, columns=X.columns, index=X.index)
    return X


def _extract_positive_shap(shap_raw: Any, expected_val: Any) -> tuple[np.ndarray, float]:
    if isinstance(shap_raw, list):
        sv = np.asarray(shap_raw[1], dtype="float64")
        bv = float(np.atleast_1d(expected_val)[1])
    elif np.ndim(shap_raw) == 3:
        sv = np.asarray(shap_raw[:, :, 1], dtype="float64")
        ev_arr = np.atleast_1d(expected_val)
        bv = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        sv = np.asarray(shap_raw, dtype="float64")
        bv = float(np.atleast_1d(expected_val)[0])
    return sv, bv


def run_feature_group_ablation(
    df_ready: pd.DataFrame,
    selected_groups: Dict[str, List[str]],
    exp_cfg: Dict[str, Any],
    metrics_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    """Leave-one-group-out ablation evaluated on both Expanding-Window CV and Locked Test."""
    cal_method = exp_cfg["champion_calibration"]
    spw = float(exp_cfg["scale_pos_weight_train"])

    df_train = df_ready.loc[df_ready["split"] == "train"].reset_index(drop=True)
    df_val = df_ready.loc[df_ready["split"] == "val"].reset_index(drop=True)
    df_test = df_ready.loc[df_ready["split"] == "test"].reset_index(drop=True)
    df_val1 = df_val.loc[df_val["timestamp_utc"] < pd.Timestamp("2024-07-01 00:00:00+00:00")].reset_index(drop=True)
    df_val2 = df_val.loc[df_val["timestamp_utc"] >= pd.Timestamp("2024-07-01 00:00:00+00:00")].reset_index(drop=True)

    y_tr = df_train["y_shock"].to_numpy(dtype="int64")
    y_val1 = df_val1["y_shock"].to_numpy(dtype="int64")
    y_val2 = df_val2["y_shock"].to_numpy(dtype="int64")

    def _eval_subset(cols: List[str]) -> Dict[str, float]:
        def _fold_fn(ftr: pd.DataFrame, fva: pd.DataFrame) -> Dict[str, float]:
            in_tr, in_va = _split_inner_chronological(ftr, 0.20)
            y_in = in_tr["y_shock"].to_numpy(dtype="int64")
            spw_in = float((len(y_in) - y_in.sum()) / max(y_in.sum(), 1))
            m_in = _build_champion(exp_cfg, spw=spw_in, seed=RANDOM_SEED)
            m_in.fit(in_tr[cols], y_in)
            th_in, _ = calibrate_and_tune_threshold(
                m_in.predict_proba(in_va[cols])[:, 1], in_va["y_shock"].to_numpy(dtype="int64"), beta=F_BETA
            )

            y_f = ftr["y_shock"].to_numpy(dtype="int64")
            spw_f = float((len(y_f) - y_f.sum()) / max(y_f.sum(), 1))
            m_f = _build_champion(exp_cfg, spw=spw_f, seed=RANDOM_SEED)
            m_f.fit(ftr[cols], y_f)
            return evaluate_predictions(fva, m_f.predict_proba(fva[cols])[:, 1], th_in, is_probability=True)

        cv_df = run_expanding_window_cv(df_ready, _fold_fn, folds=EXPANDING_CV_FOLDS)
        cv_agg = summarize_cv_folds(cv_df)

        mdl = _build_champion(exp_cfg, spw=spw, seed=RANDOM_SEED)
        mdl.fit(df_train[cols], y_tr)
        cal = ProbabilityCalibrator(cal_method).fit(mdl.predict_proba(df_val1[cols])[:, 1], y_val1)
        p_v2 = cal.transform(mdl.predict_proba(df_val2[cols])[:, 1])
        th, _ = calibrate_and_tune_threshold(p_v2, y_val2, beta=F_BETA)
        p_te = cal.transform(mdl.predict_proba(df_test[cols])[:, 1])
        te_m = evaluate_predictions(df_test, p_te, th, is_probability=True)

        return {
            "cv_pr_auc_mean": cv_agg["pr_auc_mean"],
            "cv_pr_auc_std": cv_agg["pr_auc_std"],
            "cv_f2_mean": cv_agg["f2_mean"],
            "pr_auc": te_m["pr_auc"],
            "f2": te_m["f2"],
            "event_recall": te_m["event_recall"],
            "false_alarms_per_week": te_m["false_alarms_per_week"],
        }

    abl_df = run_ablation_study(selected_groups, _eval_subset)
    base_cv = float(abl_df.loc[0, "cv_pr_auc_mean"])
    abl_df["delta_cv_pr_auc"] = (abl_df["cv_pr_auc_mean"] - base_cv).round(4)
    abl_df.to_csv(metrics_dir / "ablation_feature_groups.csv", index=False)

    configure_publication_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.85), sharey=True)
    y_pos = np.arange(len(abl_df))
    labels = [
        "Full (21 feat.)" if r["dropped_group"] == "none" else f"– {r['dropped_group']}"
        for _, r in abl_df.iterrows()
    ]
    colors = [OKABE_ITO[0]] + [OKABE_ITO[3]] * (len(abl_df) - 1)

    axes[0].barh(y_pos, abl_df["cv_pr_auc_mean"], xerr=abl_df["cv_pr_auc_std"], color=colors, alpha=0.88, capsize=2.5, height=0.6)
    axes[0].axvline(base_cv, color=OKABE_ITO[0], linestyle="--", linewidth=0.9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=7.6)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Expanding-Window CV PR-AUC $\\uparrow$")
    axes[0].set_title(f"(a) Feature Ablation — {exp_cfg['champion_family']} (CV)")

    base_te = float(abl_df.loc[0, "pr_auc"])
    axes[1].barh(y_pos, abl_df["pr_auc"], color=colors, alpha=0.88, height=0.6)
    axes[1].axvline(base_te, color=OKABE_ITO[0], linestyle="--", linewidth=0.9)
    for i, (_, row) in enumerate(abl_df.iterrows()):
        delta = row["delta_pr_auc"]
        txt = f"{row['pr_auc']:.4f}" if i == 0 else f"{row['pr_auc']:.4f} ({delta:+.4f})"
        axes[1].text(row["pr_auc"] + 0.002, i, txt, va="center", fontsize=7.1)
    axes[1].set_xlim(0.0, float(abl_df["pr_auc"].max()) * 1.38)
    axes[1].set_xlabel("Locked Test PR-AUC $\\uparrow$")
    axes[1].set_title(f"(b) Feature Ablation — {exp_cfg['champion_family']} (Test)")

    fig.tight_layout()
    save_vector_figure(fig, "ablation_feature_groups", output_dir=figures_dir)
    plt.close(fig)
    return abl_df


def run_slice_analysis(
    pred_df: pd.DataFrame,
    df_train: pd.DataFrame,
    exp_cfg: Dict[str, Any],
    metrics_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    """Evaluate locked Test performance by UTC session, hard Onset Slice, and Shock Morphology Cluster."""
    theta = float(exp_cfg["theta_star_f2"])
    rows: List[Dict[str, Any]] = []

    for sess in SESSION_ORDER:
        sub = pred_df.loc[pred_df["session"] == sess].reset_index(drop=True)
        if sub.empty:
            continue
        m_l3 = evaluate_predictions(sub, sub["prob_champ_cal"].to_numpy(), theta, alert_flags=sub["alert_l3"].to_numpy())
        m_l4 = evaluate_predictions(sub, sub["prob_champ_cal"].to_numpy(), theta, alert_flags=sub["alert_l4"].to_numpy())
        rows.append(
            {
                "slice_type": "utc_session",
                "slice_name": sess,
                "n_bars": len(sub),
                "n_shock_bars": int(sub["y_shock"].sum()),
                "n_true_events": m_l3["n_true_events"],
                "pr_auc": m_l3["pr_auc"],
                "f2_l3": m_l3["f2"],
                "event_recall_l3": m_l3["event_recall"],
                "fa_per_week_l3": m_l3["false_alarms_per_week"],
                "event_recall_l4": m_l4["event_recall"],
                "fa_per_week_l4": m_l4["false_alarms_per_week"],
                "median_lead_bars_l4": m_l4["median_lead_time_bars"],
            }
        )

    p85_range = float(df_train["range_atr_14"].quantile(0.85))
    onset = pred_df.loc[pred_df["range_atr_14"] >= p85_range].reset_index(drop=True)
    m_on_l3 = evaluate_predictions(onset, onset["prob_champ_cal"].to_numpy(), theta, alert_flags=onset["alert_l3"].to_numpy())
    m_on_l4 = evaluate_predictions(onset, onset["prob_champ_cal"].to_numpy(), theta, alert_flags=onset["alert_l4"].to_numpy())
    rule_ap_onset = float(average_precision_score(onset["y_shock"], onset["score_l0_rule"]))
    rows.append(
        {
            "slice_type": "hard_onset_slice",
            "slice_name": f"range_atr_ge_P85 ({p85_range:.2f}) [L0_Rule_PR={rule_ap_onset:.3f}]",
            "n_bars": len(onset),
            "n_shock_bars": int(onset["y_shock"].sum()),
            "n_true_events": m_on_l3["n_true_events"],
            "pr_auc": m_on_l3["pr_auc"],
            "f2_l3": m_on_l3["f2"],
            "event_recall_l3": m_on_l3["event_recall"],
            "fa_per_week_l3": m_on_l3["false_alarms_per_week"],
            "event_recall_l4": m_on_l4["event_recall"],
            "fa_per_week_l4": m_on_l4["false_alarms_per_week"],
            "median_lead_bars_l4": m_on_l4["median_lead_time_bars"],
        }
    )

    ev_clusters = pd.read_csv(metrics_dir / "event_cluster_assignments.csv")
    test_ev_clusters = ev_clusters.loc[ev_clusters["split"] == "test"].set_index("shock_event_id")

    for cname in sorted(test_ev_clusters["cluster_name"].dropna().unique()):
        cluster_eids = set(test_ev_clusters.loc[test_ev_clusters["cluster_name"] == cname].index.tolist())
        det_l3, det_l4 = 0, 0
        leads_l4: List[float] = []
        for eid in cluster_eids:
            idxs = np.flatnonzero(pred_df["shock_event_id"].to_numpy() == eid)
            if len(idxs) == 0:
                continue
            l3_hits = idxs[pred_df["alert_l3"].to_numpy()[idxs] == 1]
            l4_hits = idxs[pred_df["alert_l4"].to_numpy()[idxs] == 1]
            if len(l3_hits) > 0:
                det_l3 += 1
            if len(l4_hits) > 0:
                det_l4 += 1
                mags = pred_df["fwd_magnitude"].to_numpy()[idxs]
                peak_anchor = int(idxs[int(np.nanargmax(mags))])
                peak_off = int(round(float(pred_df["fwd_peak_offset"].iloc[peak_anchor])))
                leads_l4.append(max(1.0, float(peak_anchor + peak_off - int(l4_hits[0]))))

        n_ev = len(cluster_eids)
        rows.append(
            {
                "slice_type": "morphology_cluster",
                "slice_name": cname,
                "n_bars": int(pred_df["shock_event_id"].isin(cluster_eids).sum()),
                "n_shock_bars": int(pred_df["shock_event_id"].isin(cluster_eids).sum()),
                "n_true_events": n_ev,
                "pr_auc": np.nan,
                "f2_l3": np.nan,
                "event_recall_l3": round(det_l3 / max(n_ev, 1), 4),
                "fa_per_week_l3": np.nan,
                "event_recall_l4": round(det_l4 / max(n_ev, 1), 4),
                "fa_per_week_l4": np.nan,
                "median_lead_bars_l4": round(float(np.median(leads_l4)), 2) if leads_l4 else np.nan,
            }
        )

    slice_df = pd.DataFrame(rows)
    slice_df.to_csv(metrics_dir / "slice_analysis.csv", index=False)

    configure_publication_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.95))

    sess_df = slice_df.loc[slice_df["slice_type"] == "utc_session"].copy()
    x = np.arange(len(sess_df))
    w = 0.36
    axes[0].bar(x - w / 2, sess_df["event_recall_l3"] * 100.0, width=w, color=OKABE_ITO[0], label="L3 (Cal. $F_2$)", alpha=0.88)
    axes[0].bar(x + w / 2, sess_df["event_recall_l4"] * 100.0, width=w, color=OKABE_ITO[2], label="L4 (Hysteresis)", alpha=0.88)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Asian", "LDN", "LDN–NY", "NY", "Off"], fontsize=7.6)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Event Recall (%) $\\uparrow$")
    axes[0].set_title("(a) Event Recall by UTC Session (Test)")
    axes[0].legend(frameon=False, fontsize=7.2, loc="upper right")

    cl_df = slice_df.loc[slice_df["slice_type"] == "morphology_cluster"].copy()
    xc = np.arange(len(cl_df))
    axes[1].bar(xc - w / 2, cl_df["event_recall_l3"] * 100.0, width=w, color=OKABE_ITO[0], label="L3 (Cal. $F_2$)", alpha=0.88)
    axes[1].bar(xc + w / 2, cl_df["event_recall_l4"] * 100.0, width=w, color=OKABE_ITO[2], label="L4 (Hysteresis)", alpha=0.88)
    for i, (_, r) in enumerate(cl_df.iterrows()):
        axes[1].text(i - w / 2, r["event_recall_l3"] * 100 + 2, f"{r['event_recall_l3']*100:.1f}%", ha="center", fontsize=6.8)
        axes[1].text(i + w / 2, r["event_recall_l4"] * 100 + 2, f"{r['event_recall_l4']*100:.1f}%", ha="center", fontsize=6.8)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels([s.replace("C_", "").replace("_", "\n") for s in cl_df["slice_name"]], fontsize=7.4)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Event Recall (%) $\\uparrow$")
    axes[1].set_title("(b) Event Recall by Shock Morphology (Test)")

    fig.tight_layout()
    save_vector_figure(fig, "slice_analysis", output_dir=figures_dir)
    plt.close(fig)
    return slice_df


def run_explainability_and_error_analysis(
    df_ready: pd.DataFrame,
    pred_df: pd.DataFrame,
    selected_features: List[str],
    selected_groups: Dict[str, List[str]],
    exp_cfg: Dict[str, Any],
    metrics_dir: Path,
    figures_dir: Path,
) -> Dict[str, Any]:
    """Generate Decision Tree rules, LogReg coefs, global/local TreeSHAP & 4 Test candlestick cases."""
    df_train = df_ready.loc[df_ready["split"] == "train"].reset_index(drop=True)
    df_test = df_ready.loc[df_ready["split"] == "test"].reset_index(drop=True)
    y_tr = df_train["y_shock"].to_numpy(dtype="int64")

    # 1. Level 2 Interpretable Models
    interp = build_interpretable_models(seed=RANDOM_SEED)
    dt = interp["decision_tree"].fit(df_train[selected_features], y_tr)
    dt_rules = export_text(dt, feature_names=selected_features, decimals=4)
    (metrics_dir / "decision_tree_rules.txt").write_text(dt_rules, encoding="utf-8")

    lr = interp["logistic_regression"].fit(df_train[selected_features], y_tr)
    lr_coefs = lr.named_steps["clf"].coef_[0]
    feat_to_grp = {f: g for g, flist in selected_groups.items() for f in flist}
    lr_df = pd.DataFrame(
        {
            "feature": selected_features,
            "group": [feat_to_grp.get(f, "unknown") for f in selected_features],
            "std_coef": np.round(lr_coefs, 5),
            "abs_std_coef": np.round(np.abs(lr_coefs), 5),
            "odds_ratio_per_1sd": np.round(np.exp(lr_coefs), 4),
        }
    ).sort_values("abs_std_coef", ascending=False).reset_index(drop=True)
    lr_df.to_csv(metrics_dir / "logreg_coefficients.csv", index=False)

    # 2. Select 4 canonical Test cases FIRST so exact local TreeSHAP is computed for them too
    ev_clusters = pd.read_csv(metrics_dir / "event_cluster_assignments.csv")
    test_ev_map = ev_clusters.loc[ev_clusters["split"] == "test"].set_index("shock_event_id")["cluster_name"].to_dict()

    n_te = len(pred_df)
    safe_idx = (np.arange(n_te) >= 14) & (np.arange(n_te) <= n_te - 16)
    p_cal = pred_df["prob_champ_cal"].to_numpy()
    l4 = pred_df["alert_l4"].to_numpy()
    y_te = pred_df["y_shock"].to_numpy(dtype="int64")
    eids = pred_df["shock_event_id"].to_numpy(dtype="int64")
    mags = pred_df["fwd_magnitude"].to_numpy(dtype="float64")
    effs = pred_df["fwd_efficiency"].to_numpy(dtype="float64")
    gaps = pred_df["is_gap_boundary"].astype(bool).to_numpy()

    def _window_clean(idx: int) -> bool:
        return not bool(np.any(gaps[max(0, idx - 8) : min(n_te, idx + 9)]))

    c1_candidates = [
        i for i in range(14, n_te - 16)
        if l4[i] == 1 and y_te[i] == 1 and test_ev_map.get(int(eids[i])) == "C_Extended_Cascade" and _window_clean(i)
    ]
    c1_idx = max(c1_candidates, key=lambda i: mags[i] * p_cal[i]) if c1_candidates else int(np.argmax(p_cal * (y_te == 1) * safe_idx))

    c2_candidates = [
        i for i in range(14, n_te - 16)
        if l4[i] == 1 and y_te[i] == 1 and test_ev_map.get(int(eids[i])) == "C_Sharp_Sustained" and abs(i - c1_idx) > 100 and _window_clean(i)
    ]
    c2_idx = max(c2_candidates, key=lambda i: p_cal[i] * effs[i]) if c2_candidates else int(np.argmax(p_cal * (y_te == 1) * (np.abs(np.arange(n_te) - c1_idx) > 100)))

    missed_eids = {int(eid) for eid in np.unique(eids[eids >= 0]) if np.all(l4[eids == eid] == 0)}
    c3_candidates = [i for i in range(14, n_te - 16) if int(eids[i]) in missed_eids and _window_clean(i)]
    c3_idx = max(c3_candidates, key=lambda i: mags[i] / (p_cal[i] + 0.01)) if c3_candidates else int(np.argmax((y_te == 1) * (1.0 - p_cal) * safe_idx))

    c4_candidates = [
        i for i in range(14, n_te - 16)
        if l4[i] == 1 and y_te[i] == 0 and np.all(eids[i - 2 : i + 5] < 0) and _window_clean(i)
    ]
    c4_idx = max(c4_candidates, key=lambda i: p_cal[i]) if c4_candidates else int(np.argmax(p_cal * (y_te == 0) * safe_idx))

    cases_meta = [
        ("TP_1_Extended_Cascade", "Case 1 (TP): Early Cascade Detection", c1_idx),
        ("TP_2_Sharp_Sustained", "Case 2 (TP): Early Sharp Breakout", c2_idx),
        ("FN_Missed_Exogenous", "Case 3 (FN): Missed Sudden Shock", c3_idx),
        ("FP_False_Alarm", "Case 4 (FP): False Alarm / Quick Reversion", c4_idx),
    ]

    # 3. TreeSHAP on CV Champion (all 854 Test shocks + 2,146 stratified normal Test bars + 4 case bars)
    spw = float(exp_cfg["scale_pos_weight_train"])
    champ_model = _build_champion(exp_cfg, spw=spw, seed=RANDOM_SEED)
    champ_model.fit(df_train[selected_features], y_tr)
    tree_est = _extract_tree_estimator(champ_model)

    rng = np.random.default_rng(RANDOM_SEED)
    pos_indices = np.flatnonzero(y_te == 1)
    neg_indices = np.flatnonzero(y_te == 0)
    sampled_neg = rng.choice(neg_indices, size=min(2146, len(neg_indices)), replace=False)
    shap_sample_idx = np.unique(np.concatenate([pos_indices, sampled_neg, np.array([c1_idx, c2_idx, c3_idx, c4_idx])]))

    X_shap = _transform_for_tree_explainer(champ_model, df_test.iloc[shap_sample_idx][selected_features])
    explainer = shap.TreeExplainer(tree_est)
    shap_raw = explainer.shap_values(X_shap)
    shap_vals, base_val = _extract_positive_shap(shap_raw, explainer.expected_value)
    idx_to_shap_row = {int(orig_i): pos_i for pos_i, orig_i in enumerate(shap_sample_idx)}

    # Weighted global mean|SHAP| reflecting true Test class prevalence
    y_sub = y_te[shap_sample_idx]
    w_pos = float(y_te.mean()) / max(float((y_sub == 1).sum()), 1.0)
    w_neg = float(1.0 - y_te.mean()) / max(float((y_sub == 0).sum()), 1.0)
    weights = np.where(y_sub == 1, w_pos, w_neg)

    shap_rows: List[Dict[str, Any]] = []
    for j, col in enumerate(selected_features):
        sv = shap_vals[:, j]
        fv = df_test.iloc[shap_sample_idx][col].to_numpy(dtype="float64")
        rho, _ = spearmanr(fv, sv)
        shap_rows.append(
            {
                "feature": col,
                "group": feat_to_grp.get(col, "unknown"),
                "mean_abs_shap": round(float(np.sum(weights * np.abs(sv))), 5),
                "mean_shap_on_shocks": round(float(np.mean(sv[y_sub == 1])), 5),
                "spearman_value_vs_shap": round(float(rho) if np.isfinite(rho) else 0.0, 4),
            }
        )
    shap_df = pd.DataFrame(shap_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df.to_csv(metrics_dir / "shap_importance.csv", index=False)

    # Global SHAP 2-panel vector figure
    configure_publication_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.7), gridspec_kw={"width_ratios": [1.0, 1.15]})
    top12 = shap_df.head(12).iloc[::-1]
    grp_colors = {
        "volatility_multiscale": OKABE_ITO[0],
        "price_action_momentum": OKABE_ITO[1],
        "tick_volume_dynamics": OKABE_ITO[2],
        "temporal_session_context": OKABE_ITO[3],
    }
    y_pos = np.arange(len(top12))
    axes[0].barh(y_pos, top12["mean_abs_shap"], color=[grp_colors[g] for g in top12["group"]], height=0.68, alpha=0.9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top12["feature"], fontsize=7.6)
    unit_lbl = "prob. shift" if exp_cfg["champion_family"] == "RF" else "log-odds"
    axes[0].set_xlabel(f"Mean $|\\mathrm{{SHAP}}|$ ({unit_lbl}, Test)")
    axes[0].set_title("(a) Global Importance (TreeSHAP)")
    handles = [
        Patch(facecolor=grp_colors["volatility_multiscale"], label="Volatility"),
        Patch(facecolor=grp_colors["price_action_momentum"], label="Price Action"),
        Patch(facecolor=grp_colors["tick_volume_dynamics"], label="Tick Volume"),
        Patch(facecolor=grp_colors["temporal_session_context"], label="Temporal/Sess."),
    ]
    axes[0].legend(handles=handles, frameon=False, fontsize=6.7, loc="lower right")

    ax = axes[1]
    sc_ref = None
    plot_n = min(2000, len(shap_sample_idx))
    p_sub = rng.choice(len(shap_sample_idx), size=plot_n, replace=False)
    for row_i, feat in enumerate(top12["feature"]):
        j = selected_features.index(feat)
        sv_sub = shap_vals[p_sub, j]
        fv_sub = df_test.iloc[shap_sample_idx[p_sub]][feat].to_numpy(dtype="float64")
        ranks = pd.Series(fv_sub).rank(pct=True).to_numpy()
        jitter = rng.uniform(-0.22, 0.22, size=plot_n)
        sc_ref = ax.scatter(
            sv_sub,
            np.full(plot_n, row_i) + jitter,
            c=ranks,
            cmap="coolwarm",
            s=3.5,
            alpha=0.55,
            edgecolors="none",
            vmin=0.0,
            vmax=1.0,
        )
    ax.axvline(0.0, color="#222222", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.set_xlabel(f"SHAP Value ({unit_lbl})")
    ax.set_title("(b) Directional Impact (Low → High)")
    if sc_ref is not None:
        cbar = fig.colorbar(sc_ref, ax=ax, pad=0.02, fraction=0.045)
        cbar.set_ticks([0.05, 0.95])
        cbar.set_ticklabels(["Low", "High"])
        cbar.set_label("Feature Value", fontsize=7.5)

    fig.tight_layout()
    save_vector_figure(fig, "shap_global_summary", output_dir=figures_dir)
    plt.close(fig)

    # 4. Close-Up 2x2 Candlestick + Local SHAP figures for the 4 canonical cases
    case_records: List[Dict[str, Any]] = []
    theta = float(exp_cfg["theta_star_f2"])

    configure_publication_matplotlib()
    fig_cs, axes_cs = plt.subplots(2, 2, figsize=(7.16, 5.25))
    fig_sh, axes_sh = plt.subplots(2, 2, figsize=(7.16, 4.9))

    for plot_i, (cid_tag, title, idx) in enumerate(cases_meta):
        r_i, c_i = divmod(plot_i, 2)
        ax_p = axes_cs[r_i, c_i]

        win = pred_df.iloc[idx - 10 : idx + 11].reset_index(drop=True)
        rel_x = np.arange(-10, 11)
        span = max(float(win["high"].max() - win["low"].min()), 0.5)

        for k, row in win.iterrows():
            x_k = rel_x[k]
            o, h, l, c = row["open"], row["high"], row["low"], row["close"]
            col_c = OKABE_ITO[2] if c >= o else OKABE_ITO[3]
            ax_p.plot([x_k, x_k], [l, h], color="#333333", linewidth=0.8, zorder=2)
            ax_p.add_patch(
                Rectangle((x_k - 0.32, min(o, c)), 0.64, max(abs(c - o), span * 0.01), facecolor=col_c, edgecolor="#222222", linewidth=0.4, zorder=3)
            )

        ax_p.axvspan(0.5, 4.5, color=OKABE_ITO[1], alpha=0.14)
        ax_p.axvline(0.0, color=OKABE_ITO[0], linestyle="--", linewidth=1.1)

        ax_prob = ax_p.twinx()
        ax_prob.spines["top"].set_visible(False)
        ax_prob.plot(rel_x, win["prob_champ_cal"], color=OKABE_ITO[0], linewidth=1.35, marker="o", markersize=2.5)
        ax_prob.axhline(theta, color="#555555", linestyle=":", linewidth=0.85)
        ax_prob.set_ylim(0.0, max(0.25, float(win["prob_champ_cal"].max()) * 1.25))
        if c_i == 1:
            ax_prob.set_ylabel("Cal. Shock Prob.", fontsize=7.5, color=OKABE_ITO[0])
        ax_prob.tick_params(axis="y", labelsize=7.0, labelcolor=OKABE_ITO[0])

        ts_str = str(pred_df["timestamp_utc"].iloc[idx])[:16]
        sess_str = str(pred_df["session"].iloc[idx])
        short_sess_map = {
            "London_NY_Overlap": "LDN–NY",
            "Rollover_OffHours": "Off",
            "New_York": "NY",
            "London": "LDN",
            "Asian": "Asian",
        }
        sess_short = short_sess_map.get(sess_str, sess_str)
        ax_p.set_title(
            f"{title}\n{ts_str} UTC ({sess_short}) | $p={p_cal[idx]:.3f}$, $M={mags[idx]:.1f}$, $E={effs[idx]:.2f}$",
            fontsize=7.3,
        )
        ax_p.set_xlabel("Relative M15 Bars ($t=0$ = decision bar)", fontsize=7.3)
        if c_i == 0:
            ax_p.set_ylabel("XAUUSD Price (USD)", fontsize=7.5)
        ax_p.tick_params(labelsize=7.0)

        # Local SHAP at idx
        ax_s = axes_sh[r_i, c_i]
        sv_i = shap_vals[idx_to_shap_row[idx]]
        top7_idx = np.argsort(np.abs(sv_i))[-7:]
        top7_feats = [selected_features[j] for j in top7_idx]
        top7_vals = [float(sv_i[j]) for j in top7_idx]
        ax_s.barh(np.arange(7), top7_vals, color=[OKABE_ITO[3] if v >= 0 else OKABE_ITO[0] for v in top7_vals], height=0.62, alpha=0.88)
        ax_s.axvline(0.0, color="#222222", linewidth=0.8)
        ax_s.set_yticks(np.arange(7))
        ax_s.set_yticklabels([f"{f}={df_test[f].iloc[idx]:.2f}" for f in top7_feats], fontsize=6.9)
        ax_s.set_xlabel(f"Local SHAP ({unit_lbl})", fontsize=7.3)
        ax_s.set_title(f"{title} ($p={p_cal[idx]:.3f}$)", fontsize=7.7)
        ax_s.tick_params(labelsize=7.0)

        case_records.append(
            {
                "case_id": cid_tag,
                "title": title,
                "test_row_index": int(idx),
                "timestamp_utc": str(pred_df["timestamp_utc"].iloc[idx]),
                "session": sess_str,
                "cluster_name": test_ev_map.get(int(eids[idx]), "None"),
                "y_shock": int(y_te[idx]),
                "alert_l4": int(l4[idx]),
                "prob_champ_cal": round(float(p_cal[idx]), 4),
                "fwd_magnitude_atr": round(float(mags[idx]), 3),
                "fwd_efficiency": round(float(effs[idx]), 3),
                "top_shap_drivers": [
                    {
                        "feature": selected_features[int(j)],
                        "value": round(float(df_test[selected_features[int(j)]].iloc[idx]), 4),
                        "shap": round(float(sv_i[int(j)]), 4),
                    }
                    for j in top7_idx[::-1]
                ],
            }
        )

    fig_cs.tight_layout(w_pad=2.2, h_pad=1.8)
    save_vector_figure(fig_cs, "error_analysis_candlesticks", output_dir=figures_dir)
    plt.close(fig_cs)

    fig_sh.tight_layout()
    save_vector_figure(fig_sh, "shap_local_cases", output_dir=figures_dir)
    plt.close(fig_sh)

    (metrics_dir / "error_analysis_cases.json").write_text(
        json.dumps(
            {
                "champion_family": exp_cfg["champion_family"],
                "base_value": round(base_val, 5),
                "cases": case_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"top5_shap": shap_df.head(5).to_dict(orient="records"), "cases": case_records}


def run_all_posthoc(
    features_path: Path = FEATURES_M15_PATH,
    preds_path: Path = DATA_PROCESSED_DIR / "test_predictions.csv",
    metrics_dir: Path = RESULTS_METRICS_DIR,
    figures_dir: Path = RESULTS_FIGURES_DIR,
) -> None:
    set_global_seed(RANDOM_SEED)
    df = pd.read_csv(features_path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df_ready = df.loc[df["model_ready"].astype(bool)].reset_index(drop=True)

    pred_df = pd.read_csv(preds_path)
    pred_df["timestamp_utc"] = pd.to_datetime(pred_df["timestamp_utc"], utc=True)

    sel_meta = json.loads((metrics_dir / "selected_features.json").read_text(encoding="utf-8"))
    exp_cfg = json.loads((metrics_dir / "experiment_config_frozen.json").read_text(encoding="utf-8"))

    print(f"[Post-Hoc 1/3] Running Leave-One-Group-Out Feature Ablation on {exp_cfg['champion_cv_key']}...")
    abl_df = run_feature_group_ablation(
        df_ready, sel_meta["selected_feature_groups"], exp_cfg, metrics_dir, figures_dir
    )
    print(abl_df[["ablation_setting", "cv_pr_auc_mean", "delta_cv_pr_auc", "pr_auc", "delta_pr_auc", "f2"]].to_string(index=False))

    print("\n[Post-Hoc 2/3] Running Slice Analysis (UTC Session, Onset Slice, Morphology Cluster)...")
    df_train = df_ready.loc[df_ready["split"] == "train"].reset_index(drop=True)
    slice_df = run_slice_analysis(pred_df, df_train, exp_cfg, metrics_dir, figures_dir)
    print(slice_df[["slice_type", "slice_name", "n_true_events", "pr_auc", "event_recall_l3", "event_recall_l4", "fa_per_week_l4"]].to_string(index=False))

    print("\n[Post-Hoc 3/3] Running Explainability (DT Rules, LogReg, TreeSHAP) & 4-Case Error Analysis...")
    xai = run_explainability_and_error_analysis(
        df_ready, pred_df, sel_meta["selected_features"], sel_meta["selected_feature_groups"], exp_cfg, metrics_dir, figures_dir
    )
    print("Top-5 TreeSHAP features on Locked Test:")
    for item in xai["top5_shap"]:
        print(f"  - {item['feature']:22s} ({item['group']}) | mean|SHAP|={item['mean_abs_shap']:.5f} | rho={item['spearman_value_vs_shap']:+.3f}")
    print("[OK] All post-hoc analyses and vector figures generated cleanly!")


if __name__ == "__main__":
    run_all_posthoc()
