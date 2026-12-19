"""Stage 2A: Anti-tautology Forward-Window Sustained Shock labeling & event segmentation.

Owner: TV2 — Vũ Thế Anh (24022261)

Input:
    data/processed/xauusd_clean.csv (from TV1)

Output contract -> data/processed/xauusd_labeled.csv:
    All columns from xauusd_clean.csv PLUS:
    - atr_causal (float64: causal ATR_N(t) using only data <= t)
    - fwd_magnitude (float64: M_{t,H} = max_{1<=k<=H} |C_{t+k} - C_t| / ATR_N(t))
    - fwd_efficiency (float64: E_{t,H} = |C_{t+H} - C_t| / sum_{k=1..H} |C_{t+k} - C_{t+k-1}|)
    - fwd_peak_offset (float64: k* in {1..H} maximizing |C_{t+k} - C_t|, for Lead Time)
    - fwd_direction (float64: sign(C_{t+H} - C_t) in {-1, 0, +1})
    - label_valid (bool: False if warmup < N or forward window [t+1, t+H] crosses any gap boundary)
    - y_shock (float64 nullable: 1.0 if M_{t,H} >= tau_M AND E_{t,H} >= tau_E else 0.0; NaN if invalid)
    - shock_event_id (int64: -1 for non-shock; contiguous sustained shock runs >= 0)
    - is_extreme_move (float64 nullable: 1.0 if M_{t,H} >= tau_M else 0.0; NaN if invalid)
    - extreme_episode_id (int64: -1 for normal; contiguous M >= tau_M episodes >= 0 for clustering)

Zero-leakage rule:
    Thresholds (tau_M, tau_E) MUST be estimated strictly on the training split (or each
    Expanding-Window CV train fold) and applied unchanged to Validation and Test.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ATR_WINDOW,
    CLEAN_M15_PATH,
    EFFICIENCY_THRESHOLD,
    LABEL_HORIZON_BARS,
    LABELED_M15_PATH,
    MAGNITUDE_QUANTILE,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
    SENSITIVITY_HORIZONS,
)
from src.evaluate import configure_publication_matplotlib, save_vector_figure

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]


@dataclass(frozen=True)
class ShockThresholds:
    """Fitted shock labeling parameters learned strictly on a training window."""

    horizon: int
    atr_window: int
    magnitude_quantile: float
    tau_m: float
    tau_e: float


def compute_causal_atr(df: pd.DataFrame, window: int = ATR_WINDOW) -> pd.Series:
    """Compute strictly causal Average True Range using bars <= t (safe across gap boundaries)."""
    prev_close = df["close"].shift(1)
    is_gap = df["is_gap_boundary"].astype(bool)

    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr_cont = np.maximum(hl, np.maximum(hc, lc))

    # On gap boundaries (rollover/weekend/outage), use intra-bar High - Low only
    true_range = pd.Series(np.where(is_gap, hl, tr_cont), index=df.index, dtype="float64")
    atr = true_range.rolling(window=window, min_periods=window).mean()
    return atr.rename("atr_causal")


def compute_forward_window_metrics(
    df: pd.DataFrame,
    atr: pd.Series,
    horizon: int = LABEL_HORIZON_BARS,
) -> pd.DataFrame:
    """Compute M_{t,H}, E_{t,H}, peak offset k*, direction, and label_valid mask."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    close = df["close"].astype("float64")
    is_gap = df["is_gap_boundary"].astype(bool)
    n = len(df)
    eps = 1e-12

    future_gap_any = pd.Series(False, index=df.index)
    moves = np.full((n, horizon), np.nan, dtype="float64")
    path_sum = np.zeros(n, dtype="float64")

    for k in range(1, horizon + 1):
        shifted_gap = is_gap.shift(-k)
        future_gap_any = future_gap_any | shifted_gap.isna() | shifted_gap.fillna(True).astype(bool)

        move_k = (close.shift(-k) - close).abs().to_numpy(dtype="float64")
        moves[:, k - 1] = move_k

        step_k = (close.shift(-k) - close.shift(-(k - 1))).abs().to_numpy(dtype="float64")
        path_sum += step_k

    # Safe argmax/max across future steps 1..H
    valid_moves = np.all(np.isfinite(moves), axis=1)
    max_abs_move = np.full(n, np.nan, dtype="float64")
    peak_offset = np.full(n, np.nan, dtype="float64")
    if valid_moves.any():
        mv = moves[valid_moves]
        max_abs_move[valid_moves] = np.max(mv, axis=1)
        peak_offset[valid_moves] = np.argmax(mv, axis=1) + 1.0

    net_signed = (close.shift(-horizon) - close).to_numpy(dtype="float64")
    net_abs = np.abs(net_signed)
    direction = np.sign(net_signed)

    atr_arr = atr.to_numpy(dtype="float64")
    fwd_mag = np.where(np.isfinite(atr_arr) & (atr_arr > eps), max_abs_move / (atr_arr + eps), np.nan)
    fwd_eff = np.where(np.isfinite(path_sum) & (path_sum > eps), net_abs / (path_sum + eps), 0.0)
    fwd_eff = np.where(valid_moves, np.clip(fwd_eff, 0.0, 1.0), np.nan)

    label_valid = (
        (~future_gap_any.to_numpy(dtype=bool))
        & np.isfinite(atr_arr)
        & (atr_arr > eps)
        & np.isfinite(fwd_mag)
        & np.isfinite(fwd_eff)
    )

    return pd.DataFrame(
        {
            "atr_causal": atr_arr,
            "fwd_magnitude": np.where(label_valid, fwd_mag, np.nan),
            "fwd_efficiency": np.where(label_valid, fwd_eff, np.nan),
            "fwd_peak_offset": np.where(label_valid, peak_offset, np.nan),
            "fwd_direction": np.where(label_valid, direction, np.nan),
            "label_valid": label_valid,
        },
        index=df.index,
    )


def fit_shock_thresholds(
    train_metrics: pd.DataFrame,
    horizon: int = LABEL_HORIZON_BARS,
    atr_window: int = ATR_WINDOW,
    magnitude_quantile: float = MAGNITUDE_QUANTILE,
    tau_e: float = EFFICIENCY_THRESHOLD,
) -> ShockThresholds:
    """Estimate tau_M quantile strictly on valid training rows."""
    valid = train_metrics.loc[train_metrics["label_valid"].astype(bool), "fwd_magnitude"].dropna()
    if valid.empty:
        raise ValueError("No valid training rows available to fit shock thresholds.")
    tau_m = float(valid.quantile(magnitude_quantile))
    return ShockThresholds(
        horizon=horizon,
        atr_window=atr_window,
        magnitude_quantile=magnitude_quantile,
        tau_m=tau_m,
        tau_e=float(tau_e),
    )


def segment_contiguous_events(
    binary_flags: pd.Series,
    is_gap_boundary: pd.Series,
) -> pd.Series:
    """Group contiguous positive bars (split across gap boundaries) into event IDs >= 0, else -1."""
    pos = binary_flags.fillna(0.0).to_numpy(dtype=float) == 1.0
    gap = is_gap_boundary.astype(bool).to_numpy()
    event_ids = np.full(len(pos), -1, dtype="int64")

    curr_id = -1
    in_event = False
    for i in range(len(pos)):
        if pos[i]:
            if (not in_event) or gap[i]:
                curr_id += 1
                in_event = True
            event_ids[i] = curr_id
        else:
            in_event = False

    return pd.Series(event_ids, index=binary_flags.index, dtype="int64")


def apply_shock_labels(
    df: pd.DataFrame,
    metrics: pd.DataFrame,
    thresholds: ShockThresholds,
) -> pd.DataFrame:
    """Apply fixed ShockThresholds across splits and segment shock & extreme episodes."""
    out = df.copy()
    for col in (
        "atr_causal",
        "fwd_magnitude",
        "fwd_efficiency",
        "fwd_peak_offset",
        "fwd_direction",
        "label_valid",
    ):
        out[col] = metrics[col]

    valid = out["label_valid"].astype(bool)
    is_extreme = pd.Series(np.nan, index=out.index, dtype="float64")
    is_extreme.loc[valid] = (out.loc[valid, "fwd_magnitude"] >= thresholds.tau_m).astype(float)

    y_shock = pd.Series(np.nan, index=out.index, dtype="float64")
    y_shock.loc[valid] = (
        (out.loc[valid, "fwd_magnitude"] >= thresholds.tau_m)
        & (out.loc[valid, "fwd_efficiency"] >= thresholds.tau_e)
    ).astype(float)

    out["y_shock"] = y_shock
    out["shock_event_id"] = segment_contiguous_events(y_shock, out["is_gap_boundary"])
    out["is_extreme_move"] = is_extreme
    out["extreme_episode_id"] = segment_contiguous_events(is_extreme, out["is_gap_boundary"])
    return out


def run_horizon_sensitivity(
    df: pd.DataFrame,
    horizons: Sequence[int] = SENSITIVITY_HORIZONS,
    quantiles: Sequence[float] = (0.95, 0.97),
    tau_es: Sequence[float] = (0.45, 0.50, 0.55),
) -> pd.DataFrame:
    """Compare shock prevalence, event count, and Train->Val stability strictly on Train/Val."""
    df_tv = df.loc[df["split"].isin(["train", "val"])].reset_index(drop=True)
    atr = compute_causal_atr(df_tv, window=ATR_WINDOW)
    train_mask = df_tv["split"] == "train"
    val_mask = df_tv["split"] == "val"

    rows: List[Dict[str, Any]] = []
    for h in horizons:
        metrics = compute_forward_window_metrics(df_tv, atr, horizon=h)
        train_metrics = metrics.loc[train_mask]
        for q in quantiles:
            for te in tau_es:
                th = fit_shock_thresholds(
                    train_metrics,
                    horizon=h,
                    atr_window=ATR_WINDOW,
                    magnitude_quantile=q,
                    tau_e=te,
                )
                labeled = apply_shock_labels(df_tv, metrics, th)

                tr = labeled.loc[train_mask & labeled["label_valid"]]
                va = labeled.loc[val_mask & labeled["label_valid"]]

                tr_rate = float(tr["y_shock"].mean() * 100.0)
                va_rate = float(va["y_shock"].mean() * 100.0)

                tr_ev_ids = labeled.loc[train_mask & (labeled["shock_event_id"] >= 0), "shock_event_id"]
                va_ev_ids = labeled.loc[val_mask & (labeled["shock_event_id"] >= 0), "shock_event_id"]
                tr_durations = tr_ev_ids.value_counts()

                rows.append(
                    {
                        "horizon_bars": h,
                        "horizon_minutes": h * 15,
                        "magnitude_quantile": q,
                        "tau_m_train": round(th.tau_m, 4),
                        "tau_e": te,
                        "train_valid_bars": int(len(tr)),
                        "train_shock_bars": int((tr["y_shock"] == 1.0).sum()),
                        "train_shock_rate_pct": round(tr_rate, 3),
                        "train_events": int(tr_ev_ids.nunique()),
                        "train_median_event_bars": float(tr_durations.median()) if len(tr_durations) else 0.0,
                        "val_valid_bars": int(len(va)),
                        "val_shock_bars": int((va["y_shock"] == 1.0).sum()),
                        "val_shock_rate_pct": round(va_rate, 3),
                        "val_events": int(va_ev_ids.nunique()),
                        "val_minus_train_rate_pct": round(va_rate - tr_rate, 3),
                    }
                )

    return pd.DataFrame(rows)


def plot_labeling_sensitivity(
    sens_df: pd.DataFrame,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    """Plot sensitivity of Train & Val shock prevalence across H in {2,4,8}, P95/P97, and tau_E."""
    configure_publication_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True)

    for ax, q, title_tag in zip(axes, (0.95, 0.97), ("(a) Magnitude Quantile $P_{95}$", "(b) Magnitude Quantile $P_{97}$")):
        sub = sens_df.loc[sens_df["magnitude_quantile"] == q]
        for idx, te in enumerate(sorted(sub["tau_e"].unique())):
            s = sub.loc[sub["tau_e"] == te].sort_values("horizon_bars")
            c = OKABE_ITO[idx % len(OKABE_ITO)]
            ax.plot(
                s["horizon_bars"],
                s["train_shock_rate_pct"],
                marker="o",
                linewidth=1.5,
                color=c,
                label=rf"Train ($\tau_E={te:.2f}$)",
            )
            ax.plot(
                s["horizon_bars"],
                s["val_shock_rate_pct"],
                marker="s",
                linewidth=1.2,
                linestyle="--",
                color=c,
                alpha=0.8,
                label=rf"Val ($\tau_E={te:.2f}$)",
            )
        ax.axhspan(2.0, 5.0, color="#cccccc", alpha=0.22, label="Target 2–5% band" if q == 0.95 else None)
        ax.set_xticks([2, 4, 8])
        ax.set_xticklabels(["H=2\n(30m)", "H=4\n(60m)", "H=8\n(120m)"])
        ax.set_xlabel("Forward Window Horizon $H$")
        ax.set_title(title_tag)

    axes[0].set_ylim(1.75, 5.15)
    axes[0].set_ylabel("Sustained Shock Prevalence (%)")
    axes[0].legend(frameon=False, fontsize=7.0, ncol=2, loc="lower left")
    fig.tight_layout()
    out_path = save_vector_figure(fig, "labeling_sensitivity", output_dir=output_dir)
    plt.close(fig)
    return out_path


def run_labeling(
    input_path: Path = CLEAN_M15_PATH,
    output_path: Optional[Path] = LABELED_M15_PATH,
    metrics_dir: Path = RESULTS_METRICS_DIR,
    figures_dir: Path = RESULTS_FIGURES_DIR,
) -> pd.DataFrame:
    """Execute Stage 2A labeling sensitivity + official labeling and persist artifacts."""
    df_clean = pd.read_csv(input_path)
    df_clean["timestamp_utc"] = pd.to_datetime(df_clean["timestamp_utc"], utc=True)

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Horizon & quantile sensitivity strictly on Train/Val
    sens_df = run_horizon_sensitivity(df_clean)
    sens_df.to_csv(metrics_dir / "labeling_sensitivity.csv", index=False)
    plot_labeling_sensitivity(sens_df, output_dir=figures_dir)

    # 2. Fit official thresholds strictly on Train (H=4, P95, tau_E=0.50)
    atr = compute_causal_atr(df_clean, window=ATR_WINDOW)
    fwd_metrics = compute_forward_window_metrics(df_clean, atr, horizon=LABEL_HORIZON_BARS)
    train_mask = df_clean["split"] == "train"
    thresholds = fit_shock_thresholds(
        fwd_metrics.loc[train_mask],
        horizon=LABEL_HORIZON_BARS,
        atr_window=ATR_WINDOW,
        magnitude_quantile=MAGNITUDE_QUANTILE,
        tau_e=EFFICIENCY_THRESHOLD,
    )
    df_labeled = apply_shock_labels(df_clean, fwd_metrics, thresholds)

    # 3. Summarize split statistics (Test counts recorded strictly for audit, never used for tuning)
    split_summary: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        sub = df_labeled.loc[df_labeled["split"] == sp]
        val_sub = sub.loc[sub["label_valid"]]
        shocks = val_sub.loc[val_sub["y_shock"] == 1.0]
        ev_counts = shocks["shock_event_id"].value_counts()
        ext = val_sub.loc[val_sub["is_extreme_move"] == 1.0]
        split_summary[sp] = {
            "total_bars": int(len(sub)),
            "valid_label_bars": int(len(val_sub)),
            "excluded_boundary_warmup_bars": int(len(sub) - len(val_sub)),
            "extreme_move_bars": int(len(ext)),
            "extreme_move_episodes": int(ext["extreme_episode_id"].nunique()),
            "sustained_shock_bars": int(len(shocks)),
            "sustained_shock_rate_pct": round(float(val_sub["y_shock"].mean() * 100.0), 3),
            "sustained_shock_events": int(shocks["shock_event_id"].nunique()),
            "median_event_duration_bars": float(ev_counts.median()) if len(ev_counts) else 0.0,
            "mean_event_duration_bars": round(float(ev_counts.mean()), 2) if len(ev_counts) else 0.0,
        }

    summary_payload = {
        "fitted_thresholds_train_only": asdict(thresholds),
        "splits": split_summary,
    }
    (metrics_dir / "labeling_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_labeled.to_csv(output_path, index=False)
        print(f"[OK] Saved labeled M15 dataset: {output_path} ({len(df_labeled):,} bars)")

    print(f"[OK] Fitted Train thresholds: tau_M={thresholds.tau_m:.4f}, tau_E={thresholds.tau_e:.2f}")
    return df_labeled


if __name__ == "__main__":
    run_labeling()
