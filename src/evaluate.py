"""Stage 5: Dual-Level Evaluation (Candle + Event), Expanding-Window CV, Ablation & Plotting.

Owner: TV4 — Hoàng Tuấn Anh (24022249)

Evaluation standards (strictly no Accuracy as primary metric):
    1. Candle-level metrics:
       - PR-AUC (primary ranking metric), F2-score, Recall, Precision, Brier Score, Confusion Matrix
    2. Time-series Event-level metrics:
       - Event Recall (% of distinct shock_event_id detected before/during event)
       - False Alarms / Week (clustered alert episodes not matching any true shock event)
       - Detection Lead Time (bars before peak shock magnitude)
    3. Temporal robustness:
       - Mean +/- Std across 4 Expanding-Window Temporal CV folds (EXPANDING_CV_FOLDS)
       - Single locked Test evaluation (2025-01-01 .. 2026-02-27) after cross-team leakage audit
    4. Required post-hoc analyses:
       - Group Ablation Study (drop each of 4 feature groups)
       - Slice Analysis (by UTC session, Onset Slice, and TV2's shock morphology clusters)
       - Explainability (Decision Tree IF-THEN rules + global/local SHAP)
       - Error Analysis (3-5 concrete TP / FN / FP candlestick case studies on Test)

All metrics are saved programmatically to results/metrics/*.csv|.json and vector plots
to results/figures/*.pdf (+ optional high-DPI .png for README preview).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Sequence

import numpy as np
import pandas as pd

from src.config import (
    EXPANDING_CV_FOLDS,
    F_BETA,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
    TemporalFold,
)


def compute_candle_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    beta: float = F_BETA,
) -> Dict[str, float]:
    """Compute PR-AUC, F2-score, Recall, Precision, Brier Score, and confusion counts."""
    raise NotImplementedError("TV4 (Hoàng Tuấn Anh): Implement candle-level metric suite.")


def compute_event_metrics(
    df_eval: pd.DataFrame,
    alert_flags: np.ndarray,
) -> Dict[str, float]:
    """Compute Event Recall, False Alarms / Week, and median Detection Lead Time."""
    raise NotImplementedError("TV4 (Hoàng Tuấn Anh): Implement event-level evaluation metrics.")


def run_expanding_window_cv(
    df_features: pd.DataFrame,
    train_eval_fn: Callable[[pd.DataFrame, pd.DataFrame], Dict[str, float]],
    folds: Sequence[TemporalFold] = EXPANDING_CV_FOLDS,
) -> pd.DataFrame:
    """Run strictly causal Expanding-Window Temporal CV and return per-fold + Mean/Std table."""
    raise NotImplementedError("TV4 (Hoàng Tuấn Anh): Implement Expanding-Window Temporal CV runner.")


def run_ablation_study(
    df_features: pd.DataFrame,
    feature_groups: Dict[str, list[str]],
    eval_fn: Callable[[list[str]], Dict[str, float]],
) -> pd.DataFrame:
    """Leave-one-group-out ablation across the 4 feature groups."""
    raise NotImplementedError("TV4 (Hoàng Tuấn Anh): Implement leave-one-group-out ablation.")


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
