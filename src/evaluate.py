"""Stage 5: Dual-Level Evaluation (Candle + Event), Expanding-Window CV, Ablation & Plotting.

Owner: TV4 — Hoàng Tuấn Anh (24022249)

Evaluation standards (strictly no Accuracy as primary metric):
    1. Candle-level metrics:
       - PR-AUC (primary ranking metric), ROC-AUC (reference), F2-score, F1-score,
         Recall, Precision, Brier Score, Confusion Matrix counts
    2. Time-series Event-level metrics:
       - Event Recall (% of distinct shock_event_id detected at/before onset window)
       - False Alarms / Week (non-overlapping alert episodes per active 460-bar trading week)
       - Median & Mean Detection Lead Time (M15 bars and minutes before peak price excursion)
    3. Temporal robustness:
       - Mean +/- Std across 4 Expanding-Window Temporal CV folds (EXPANDING_CV_FOLDS)
       - Single locked Test evaluation (2025-01-01 .. 2026-02-27)
    4. Programmatic persistence:
       - Raw metrics saved to results/metrics/*.csv|.json
       - Vector PDFs (+ 300-DPI PNGs) saved to results/figures/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    BAR_MINUTES,
    EXPANDING_CV_FOLDS,
    F_BETA,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
    TemporalFold,
)

# 1 active XAUUSD trading week = 5 trading days x 23 active hours x 4 M15 bars/hour
ACTIVE_M15_BARS_PER_WEEK: float = 5.0 * 23.0 * 4.0


def compute_candle_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    beta: float = F_BETA,
    is_probability: bool = True,
) -> Dict[str, float]:
    """Compute PR-AUC, ROC-AUC, F2, F1, Recall, Precision, Brier Score, and confusion counts."""
    yt = np.asarray(y_true, dtype="int64")
    ys = np.asarray(y_score, dtype="float64")
    preds = (ys >= float(threshold)).astype("int64")

    has_both = len(np.unique(yt)) == 2
    pr_auc = float(average_precision_score(yt, ys)) if has_both else float("nan")
    roc_auc = float(roc_auc_score(yt, ys)) if has_both else float("nan")
    f2 = float(fbeta_score(yt, preds, beta=beta, zero_division=0))
    f1 = float(fbeta_score(yt, preds, beta=1.0, zero_division=0))
    rec = float(recall_score(yt, preds, zero_division=0))
    prec = float(precision_score(yt, preds, zero_division=0))

    if is_probability:
        brier = float(brier_score_loss(yt, np.clip(ys, 0.0, 1.0)))
    else:
        brier = float("nan")

    cm = confusion_matrix(yt, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "pr_auc": round(pr_auc, 4) if np.isfinite(pr_auc) else float("nan"),
        "roc_auc": round(roc_auc, 4) if np.isfinite(roc_auc) else float("nan"),
        "f2": round(f2, 4),
        "f1": round(f1, 4),
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "brier_score": round(brier, 5) if np.isfinite(brier) else float("nan"),
        "alert_rate_pct": round(float(preds.mean() * 100.0), 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _extract_contiguous_alert_episodes(
    alert_flags: np.ndarray,
    is_gap_boundary: np.ndarray,
) -> List[tuple[int, int]]:
    """Group contiguous alert_flags==1 bars (broken at gap boundaries) into (start, end) spans."""
    episodes: List[tuple[int, int]] = []
    in_ep = False
    start = 0
    for i, flag in enumerate(alert_flags):
        if flag == 1:
            if not in_ep:
                start = i
                in_ep = True
            elif is_gap_boundary[i]:
                episodes.append((start, i - 1))
                start = i
        else:
            if in_ep:
                episodes.append((start, i - 1))
                in_ep = False
    if in_ep:
        episodes.append((start, len(alert_flags) - 1))
    return episodes


def compute_event_metrics(
    df_eval: pd.DataFrame,
    alert_flags: np.ndarray,
) -> Dict[str, float]:
    """Compute Event Recall, False Alarms / Week, and Detection Lead Time (bars & minutes).

    Definitions:
        - True shock events: distinct `shock_event_id >= 0` in df_eval, spanning [start_pos, end_pos].
          Because `y_shock(t)=1` marks a sustained shock erupting in [t+1, t+H], firing an alert
          at `p in [start_pos, end_pos]` is strictly early detection before/during shock onset.
        - Peak bar of an event: bar with maximum `fwd_magnitude` inside [start_pos, end_pos] plus
          its `fwd_peak_offset` k* in {1..H}. Detection Lead Time = max(1, peak_pos - first_alert_pos).
        - Alert episodes: contiguous runs of `alert_flags == 1`. An alert episode is a False Alarm
          if zero bars in that episode overlap any true shock event (`shock_event_id >= 0`).
        - Active trading weeks = len(df_eval) / 460 (avoids artificially deflating FA/Week over outages).
    """
    work = df_eval.reset_index(drop=True)
    alerts = np.asarray(alert_flags, dtype="int64")
    if len(alerts) != len(work):
        raise ValueError(f"alert_flags length ({len(alerts)}) != df_eval length ({len(work)})")

    ev_ids = work["shock_event_id"].to_numpy(dtype="int64")
    gaps = work["is_gap_boundary"].astype(bool).to_numpy()
    mags = work["fwd_magnitude"].to_numpy(dtype="float64") if "fwd_magnitude" in work.columns else np.ones(len(work))
    peak_offs = (
        work["fwd_peak_offset"].fillna(2.0).to_numpy(dtype="float64")
        if "fwd_peak_offset" in work.columns
        else np.full(len(work), 2.0)
    )

    unique_events = np.unique(ev_ids[ev_ids >= 0])
    n_true_events = int(len(unique_events))
    detected_count = 0
    lead_times_bars: List[float] = []

    for eid in unique_events:
        idxs = np.flatnonzero(ev_ids == eid)
        alert_hits = idxs[alerts[idxs] == 1]
        if len(alert_hits) > 0:
            detected_count += 1
            first_alert_pos = int(alert_hits[0])
            # Locate peak excursion bar relative to event bars
            ev_mags = mags[idxs]
            best_local = int(np.nanargmax(ev_mags)) if np.any(np.isfinite(ev_mags)) else 0
            peak_anchor = int(idxs[best_local])
            peak_pos = peak_anchor + int(round(peak_offs[peak_anchor]))
            lead_bars = max(1.0, float(peak_pos - first_alert_pos))
            lead_times_bars.append(lead_bars)

    event_recall = float(detected_count / n_true_events) if n_true_events > 0 else float("nan")

    # Alert episodes & False Alarms / Week
    alert_episodes = _extract_contiguous_alert_episodes(alerts, gaps)
    n_alert_episodes = len(alert_episodes)
    n_false_alarms = 0
    for ep_start, ep_end in alert_episodes:
        if not np.any(ev_ids[ep_start : ep_end + 1] >= 0):
            n_false_alarms += 1

    active_weeks = max(len(work) / ACTIVE_M15_BARS_PER_WEEK, 1e-6)
    fa_per_week = float(n_false_alarms / active_weeks)

    med_lead_bars = float(np.median(lead_times_bars)) if lead_times_bars else float("nan")
    mean_lead_bars = float(np.mean(lead_times_bars)) if lead_times_bars else float("nan")

    return {
        "n_true_events": n_true_events,
        "n_detected_events": detected_count,
        "event_recall": round(event_recall, 4) if np.isfinite(event_recall) else float("nan"),
        "n_alert_episodes": n_alert_episodes,
        "n_false_alarm_episodes": n_false_alarms,
        "active_weeks": round(active_weeks, 2),
        "false_alarms_per_week": round(fa_per_week, 3),
        "median_lead_time_bars": round(med_lead_bars, 2) if np.isfinite(med_lead_bars) else float("nan"),
        "median_lead_time_min": round(med_lead_bars * BAR_MINUTES, 1) if np.isfinite(med_lead_bars) else float("nan"),
        "mean_lead_time_bars": round(mean_lead_bars, 2) if np.isfinite(mean_lead_bars) else float("nan"),
    }


def evaluate_predictions(
    df_eval: pd.DataFrame,
    y_score: np.ndarray,
    threshold: float,
    alert_flags: np.ndarray | None = None,
    beta: float = F_BETA,
    is_probability: bool = True,
) -> Dict[str, float]:
    """Compute unified Candle-level + Event-level metrics on df_eval."""
    y_true = df_eval["y_shock"].to_numpy(dtype="int64")
    scores = np.asarray(y_score, dtype="float64")
    if alert_flags is None:
        alerts = (scores >= float(threshold)).astype("int64")
    else:
        alerts = np.asarray(alert_flags, dtype="int64")

    candle = compute_candle_metrics(
        y_true=y_true,
        y_score=scores,
        threshold=threshold,
        beta=beta,
        is_probability=is_probability,
    )
    # If custom post-processed alert_flags were supplied, recompute binary candle F2/Rec/Prec on alerts
    if alert_flags is not None:
        candle["f2"] = round(float(fbeta_score(y_true, alerts, beta=beta, zero_division=0)), 4)
        candle["f1"] = round(float(fbeta_score(y_true, alerts, beta=1.0, zero_division=0)), 4)
        candle["recall"] = round(float(recall_score(y_true, alerts, zero_division=0)), 4)
        candle["precision"] = round(float(precision_score(y_true, alerts, zero_division=0)), 4)
        candle["alert_rate_pct"] = round(float(alerts.mean() * 100.0), 3)
        cm = confusion_matrix(y_true, alerts, labels=[0, 1])
        candle["tn"], candle["fp"], candle["fn"], candle["tp"] = (
            int(cm[0, 0]),
            int(cm[0, 1]),
            int(cm[1, 0]),
            int(cm[1, 1]),
        )

    event = compute_event_metrics(df_eval, alerts)
    return {**candle, **event}


def run_expanding_window_cv(
    df_features: pd.DataFrame,
    train_eval_fn: Callable[[pd.DataFrame, pd.DataFrame], Dict[str, float]],
    folds: Sequence[TemporalFold] = EXPANDING_CV_FOLDS,
) -> pd.DataFrame:
    """Run strictly causal Expanding-Window Temporal CV across folds and return per-fold DataFrame."""
    work = df_features.loc[df_features["model_ready"].astype(bool)].copy()
    ts = pd.to_datetime(work["timestamp_utc"], utc=True)

    rows: List[Dict[str, Any]] = []
    for fold in folds:
        tr_mask = (ts >= pd.Timestamp(fold.train_start)) & (ts <= pd.Timestamp(fold.train_end))
        va_mask = (ts >= pd.Timestamp(fold.val_start)) & (ts <= pd.Timestamp(fold.val_end))
        df_tr = work.loc[tr_mask].reset_index(drop=True)
        df_va = work.loc[va_mask].reset_index(drop=True)
        if df_tr.empty or df_va.empty:
            raise ValueError(f"Empty fold detected for {fold.name}: tr={len(df_tr)}, va={len(df_va)}")

        metrics = train_eval_fn(df_tr, df_va)
        rows.append({"fold": fold.name, "n_train": len(df_tr), "n_val": len(df_va), **metrics})

    return pd.DataFrame(rows)


def summarize_cv_folds(
    fold_df: pd.DataFrame,
    metric_cols: Sequence[str] = (
        "pr_auc",
        "roc_auc",
        "f2",
        "recall",
        "precision",
        "brier_score",
        "event_recall",
        "false_alarms_per_week",
        "median_lead_time_bars",
    ),
) -> Dict[str, float]:
    """Compute Mean and sample Std across Expanding-Window CV folds."""
    summary: Dict[str, float] = {}
    for col in metric_cols:
        if col not in fold_df.columns:
            continue
        vals = fold_df[col].dropna().to_numpy(dtype="float64")
        if len(vals) == 0:
            summary[f"{col}_mean"] = float("nan")
            summary[f"{col}_std"] = float("nan")
        else:
            summary[f"{col}_mean"] = round(float(np.mean(vals)), 4)
            summary[f"{col}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
    return summary


def run_ablation_study(
    feature_groups: Dict[str, List[str]],
    eval_fn: Callable[[List[str]], Dict[str, float]],
) -> pd.DataFrame:
    """Leave-one-group-out ablation across the 4 feature groups."""
    all_features = [f for flist in feature_groups.values() for f in flist]
    full_metrics = eval_fn(all_features)
    rows: List[Dict[str, Any]] = [
        {"ablation_setting": "Full (All 4 Groups)", "dropped_group": "none", "n_features": len(all_features), **full_metrics}
    ]
    for grp_name, grp_cols in feature_groups.items():
        subset = [f for f in all_features if f not in set(grp_cols)]
        m = eval_fn(subset)
        rows.append(
            {
                "ablation_setting": f"Drop {grp_name}",
                "dropped_group": grp_name,
                "n_features": len(subset),
                **m,
            }
        )
    out = pd.DataFrame(rows)
    if "pr_auc" in out.columns:
        base_pr = float(out.loc[0, "pr_auc"])
        out["delta_pr_auc"] = (out["pr_auc"] - base_pr).round(4)
    if "f2" in out.columns:
        base_f2 = float(out.loc[0, "f2"])
        out["delta_f2"] = (out["f2"] - base_f2).round(4)
    return out


def save_metrics_table(
    df_metrics: pd.DataFrame,
    filename: str,
    output_dir: Path = RESULTS_METRICS_DIR,
) -> Path:
    """Persist experimental metrics deterministically to results/metrics/<filename>."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    df_metrics.to_csv(out_path, index=False)
    return out_path


def configure_publication_matplotlib() -> None:
    """Configure vector-safe matplotlib defaults (Type 42 fonts, clean axes, Okabe-Ito palette)."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def save_vector_figure(
    fig: Any,
    stem: str,
    output_dir: Path = RESULTS_FIGURES_DIR,
    also_png: bool = True,
) -> Path:
    """Save figure as vector PDF (for LaTeX/report) and optional 300-DPI PNG (for README)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf")
    if also_png:
        fig.savefig(output_dir / f"{stem}.png", format="png", dpi=300)
    return pdf_path
