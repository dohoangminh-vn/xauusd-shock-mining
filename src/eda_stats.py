"""Stage 1B: Exploratory Data Analysis, Statistical Testing & Publication Figures (TV1).

Owner: TV1 — Đỗ Hoàng Minh (24022399)

Scientific discipline:
    - All statistical inference (fat-tails, ACF, session shock heatmaps, Kruskal-Wallis,
      Mann-Whitney U + Cliff's Delta + Benjamini-Hochberg FDR) is strictly confined to
      the Training split (2021-2023).
    - Annual Concept Drift diagnostics inspect Train + Val (2021-2024) only; the Test
      split (2025-2026) remains strictly sealed until Day-7 final evaluation.
    - All plots are exported as vector PDFs (Type 42 fonts, Okabe-Ito colorblind-safe
      palette, top/right spines removed) alongside 300-DPI PNG previews.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import acf

from src.config import (
    ATR_WINDOW,
    CLEAN_M15_PATH,
    EFFICIENCY_THRESHOLD,
    LABEL_HORIZON_BARS,
    MAGNITUDE_QUANTILE,
    RANDOM_SEED,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
    UTC_SESSIONS,
    set_global_seed,
)
from src.evaluate import configure_publication_matplotlib, save_vector_figure

# Okabe-Ito colorblind-safe palette
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "bluish_green": "#009E73",
    "sky_blue": "#56B4E9",
    "reddish_purple": "#CC79A7",
    "yellow": "#F0E442",
    "gray": "#595959",
}

SESSION_ORDER: Tuple[str, ...] = tuple(UTC_SESSIONS.keys())

EDA_CAUSAL_FEATURES: Tuple[str, ...] = (
    "range_atr",
    "atr_14_pct",
    "atr_ratio_4_32",
    "abs_log_return",
    "abs_ret_zscore_32",
    "rolling_std_ret_8",
    "rolling_std_ret_32",
    "body_ratio",
    "wick_asymmetry",
    "past_efficiency_4",
    "vol_ratio_32",
    "vol_zscore_32",
)


def compute_eda_causal_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal (<= t), scale-invariant base indicators on xauusd_clean.csv."""
    work = df.copy()
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True)

    prev_close = work["close"].shift(1)
    is_gap = work["is_gap_boundary"].astype(bool)

    # Intraday log-return (masked across gap boundaries so rollover/weekend gaps are excluded)
    log_ret = np.log(work["close"] / prev_close)
    log_ret = log_ret.where(~is_gap, np.nan)
    work["log_return"] = log_ret
    work["abs_log_return"] = log_ret.abs()

    # Causal True Range & ATR (on gap boundaries, use intra-bar High - Low)
    hl = work["high"] - work["low"]
    hc = (work["high"] - prev_close).abs()
    lc = (work["low"] - prev_close).abs()
    tr_cont = np.maximum(hl, np.maximum(hc, lc))
    true_range = pd.Series(np.where(is_gap, hl, tr_cont), index=work.index, dtype="float64")

    atr_4 = true_range.rolling(4, min_periods=4).mean()
    atr_14 = true_range.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()
    atr_32 = true_range.rolling(32, min_periods=32).mean()

    eps = 1e-12
    work["atr_14"] = atr_14
    work["atr_14_pct"] = (atr_14 / (work["close"] + eps)) * 100.0
    work["range_atr"] = hl / (atr_14 + eps)
    work["atr_ratio_4_32"] = atr_4 / (atr_32 + eps)

    # Candlestick geometry
    work["body_ratio"] = (work["close"] - work["open"]).abs() / (hl + eps)
    upper_wick = work["high"] - np.maximum(work["open"], work["close"])
    lower_wick = np.minimum(work["open"], work["close"]) - work["low"]
    work["wick_asymmetry"] = (upper_wick - lower_wick) / (hl + eps)

    # Rolling return volatility & z-score (strictly causal)
    std_8 = work["log_return"].rolling(8, min_periods=6).std()
    std_32 = work["log_return"].rolling(32, min_periods=20).std()
    work["rolling_std_ret_8"] = std_8
    work["rolling_std_ret_32"] = std_32
    work["abs_ret_zscore_32"] = (work["log_return"].abs()) / (std_32 + eps)

    # Past 4-bar (60 min) directional efficiency (masked if any gap occurred inside last 4 bars)
    gap_in_past_4 = is_gap.rolling(4, min_periods=4).max().fillna(1.0).astype(bool)
    step_abs = (work["close"] - prev_close).abs()
    net_4 = (work["close"] - work["close"].shift(4)).abs()
    path_4 = step_abs.rolling(4, min_periods=4).sum()
    past_eff_4 = (net_4 / (path_4 + eps)).where(~gap_in_past_4, np.nan)
    work["past_efficiency_4"] = past_eff_4

    # Tick volume dynamics (strictly causal)
    vol_mean_32 = work["volume"].rolling(32, min_periods=20).mean()
    vol_std_32 = work["volume"].rolling(32, min_periods=20).std()
    work["vol_ratio_32"] = work["volume"] / (vol_mean_32 + eps)
    work["vol_zscore_32"] = (work["volume"] - vol_mean_32) / (vol_std_32 + eps)

    return work


def compute_eda_forward_shock_proxy(
    df_ind: pd.DataFrame,
    horizon: int = LABEL_HORIZON_BARS,
    magnitude_quantile: float = MAGNITUDE_QUANTILE,
    tau_e: float = EFFICIENCY_THRESHOLD,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute Train-calibrated Forward-Window Sustained Shock proxy for anti-tautology EDA.

    Note:
        This mirrors the Section 3 mathematical specification (H=4, P95, tau_E=0.50) solely
        for Day-1/3 EDA & hypothesis testing before TV2 finalizes sensitivity analysis.
        Thresholds are fitted strictly on split == 'train'.
    """
    work = df_ind.copy()
    close = work["close"]
    atr = work["atr_14"]
    is_gap = work["is_gap_boundary"].astype(bool)
    eps = 1e-12

    # Forward window [t+1, t+H]: invalidate if any bar in [t+1..t+H] is a gap boundary
    future_gap_any = pd.Series(False, index=work.index)
    max_abs_move = pd.Series(0.0, index=work.index, dtype="float64")
    path_sum = pd.Series(0.0, index=work.index, dtype="float64")

    for k in range(1, horizon + 1):
        shifted_gap = is_gap.shift(-k)
        future_gap_any = future_gap_any | shifted_gap.isna() | shifted_gap.fillna(True).astype(bool)

        move_k = (close.shift(-k) - close).abs()
        max_abs_move = np.maximum(max_abs_move, move_k)

        step_k = (close.shift(-k) - close.shift(-(k - 1))).abs()
        path_sum = path_sum + step_k

    net_move = (close.shift(-horizon) - close).abs()
    fwd_mag = max_abs_move / (atr + eps)
    fwd_eff = net_move / (path_sum + eps)

    valid_mask = (~future_gap_any) & atr.notna() & fwd_mag.notna() & fwd_eff.notna()
    train_valid = valid_mask & (work["split"] == "train")

    tau_m = float(fwd_mag.loc[train_valid].quantile(magnitude_quantile))

    proxy = pd.Series(np.nan, index=work.index, dtype="float64")
    proxy.loc[valid_mask] = (
        (fwd_mag.loc[valid_mask] >= tau_m) & (fwd_eff.loc[valid_mask] >= tau_e)
    ).astype(float)

    work["eda_fwd_magnitude"] = fwd_mag.where(valid_mask, np.nan)
    work["eda_fwd_efficiency"] = fwd_eff.where(valid_mask, np.nan)
    work["eda_proxy_valid"] = valid_mask
    work["eda_proxy_shock"] = proxy

    train_rate = float(proxy.loc[train_valid].mean())
    val_valid = valid_mask & (work["split"] == "val")
    val_rate = float(proxy.loc[val_valid].mean()) if val_valid.any() else float("nan")

    meta = {
        "horizon_bars": horizon,
        "magnitude_quantile": magnitude_quantile,
        "tau_m_train": round(tau_m, 4),
        "tau_e": tau_e,
        "train_valid_bars": int(train_valid.sum()),
        "train_proxy_shock_bars": int((proxy.loc[train_valid] == 1.0).sum()),
        "train_proxy_shock_rate_pct": round(train_rate * 100.0, 3),
        "val_valid_bars": int(val_valid.sum()),
        "val_proxy_shock_bars": int((proxy.loc[val_valid] == 1.0).sum()),
        "val_proxy_shock_rate_pct": round(val_rate * 100.0, 3),
    }
    return work, meta


def classify_cliffs_delta(delta: float) -> str:
    """Romano et al. (2006) effect size thresholds for Cliff's Delta."""
    ad = abs(delta)
    if ad < 0.147:
        return "negligible"
    if ad < 0.330:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def run_mann_whitney_suite(
    df_train: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "eda_proxy_shock",
) -> pd.DataFrame:
    """Run Mann-Whitney U + Cliff's Delta + BH-FDR / Bonferroni correction strictly on Train."""
    rows: List[Dict[str, Any]] = []
    valid_target = df_train[target_col].isin([0, 1, 0.0, 1.0])
    sub = df_train.loc[valid_target]

    for col in feature_cols:
        x_shock = sub.loc[sub[target_col] == 1, col].dropna().to_numpy(dtype="float64")
        x_norm = sub.loc[sub[target_col] == 0, col].dropna().to_numpy(dtype="float64")
        if len(x_shock) == 0 or len(x_norm) == 0:
            continue

        res = stats.mannwhitneyu(x_shock, x_norm, alternative="two-sided")
        u_stat = float(res.statistic)
        p_val = float(res.pvalue)
        n1, n0 = len(x_shock), len(x_norm)

        # Closed-form exact Cliff's Delta == Rank-Biserial correlation for Mann-Whitney U
        cliffs_delta = (2.0 * u_stat) / (n1 * n0) - 1.0

        q25_s, med_s, q75_s = np.percentile(x_shock, [25, 50, 75])
        q25_n, med_n, q75_n = np.percentile(x_norm, [25, 50, 75])

        rows.append(
            {
                "feature": col,
                "n_shock": n1,
                "n_normal": n0,
                "median_shock": float(med_s),
                "iqr_shock": float(q75_s - q25_s),
                "median_normal": float(med_n),
                "iqr_normal": float(q75_n - q25_n),
                "u_statistic": u_stat,
                "p_value": p_val,
                "cliffs_delta": float(cliffs_delta),
                "abs_cliffs_delta": float(abs(cliffs_delta)),
                "effect_magnitude": classify_cliffs_delta(cliffs_delta),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    _, q_fdr, _, _ = multipletests(out["p_value"], alpha=0.05, method="fdr_bh")
    _, p_bonf, _, _ = multipletests(out["p_value"], alpha=0.05, method="bonferroni")
    out["p_bonferroni"] = p_bonf
    out["q_bh_fdr"] = q_fdr
    out["significant_fdr_005"] = out["q_bh_fdr"] < 0.05
    out = out.sort_values("abs_cliffs_delta", ascending=False).reset_index(drop=True)
    return out


def compute_fat_tails_and_acf(df_train: pd.DataFrame) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Quantify fat tails, normality rejection, and volatility clustering ACF strictly on Train."""
    ret = df_train["log_return"].dropna().to_numpy(dtype="float64")
    abs_ret = np.abs(ret)
    rng_atr = df_train["range_atr"].dropna().to_numpy(dtype="float64")

    ret_mean = float(np.mean(ret))
    ret_std = float(np.std(ret, ddof=1))
    z_ret = (ret - ret_mean) / ret_std

    jb_stat, jb_p = stats.jarque_bera(ret)

    nlags = 96  # 24 hours of M15 bars
    acf_ret = acf(ret, nlags=nlags, fft=True)
    acf_abs = acf(abs_ret, nlags=nlags, fft=True)
    acf_rng = acf(rng_atr, nlags=nlags, fft=True)

    lb_lags = [12, 24, 48, 96]
    lb_ret = acorr_ljungbox(ret, lags=lb_lags, return_df=True)
    lb_abs = acorr_ljungbox(abs_ret, lags=lb_lags, return_df=True)
    lb_rng = acorr_ljungbox(rng_atr, lags=lb_lags, return_df=True)

    acf_df = pd.DataFrame(
        {
            "lag": np.arange(nlags + 1),
            "acf_log_return": acf_ret,
            "acf_abs_log_return": acf_abs,
            "acf_range_atr": acf_rng,
        }
    )

    summary = {
        "split": "train (2021-01-01 to 2023-12-31)",
        "log_return_stats": {
            "n": int(len(ret)),
            "mean": ret_mean,
            "std": ret_std,
            "median": float(np.median(ret)),
            "iqr": float(np.percentile(ret, 75) - np.percentile(ret, 25)),
            "skewness": float(stats.skew(ret)),
            "excess_kurtosis": float(stats.kurtosis(ret, fisher=True)),
            "jarque_bera_stat": float(jb_stat),
            "jarque_bera_p": float(jb_p),
            "emp_tail_gt_3sigma_pct": round(float(np.mean(np.abs(z_ret) > 3.0) * 100.0), 4),
            "gaussian_tail_gt_3sigma_pct": 0.2700,
            "emp_tail_gt_5sigma_pct": round(float(np.mean(np.abs(z_ret) > 5.0) * 100.0), 4),
            "gaussian_tail_gt_5sigma_pct": 0.000057,
            "emp_tail_gt_8sigma_pct": round(float(np.mean(np.abs(z_ret) > 8.0) * 100.0), 4),
        },
        "range_atr_stats": {
            "n": int(len(rng_atr)),
            "mean": float(np.mean(rng_atr)),
            "std": float(np.std(rng_atr, ddof=1)),
            "median": float(np.median(rng_atr)),
            "p95": float(np.percentile(rng_atr, 95)),
            "p99": float(np.percentile(rng_atr, 99)),
            "skewness": float(stats.skew(rng_atr)),
            "excess_kurtosis": float(stats.kurtosis(rng_atr, fisher=True)),
        },
        "selected_acf_lags": {
            str(lag): {
                "log_return": round(float(acf_ret[lag]), 4),
                "abs_log_return": round(float(acf_abs[lag]), 4),
                "range_atr": round(float(acf_rng[lag]), 4),
            }
            for lag in (1, 2, 4, 8, 16, 48, 92, 96)
        },
        "ljung_box_tests": {
            str(lag): {
                "log_return_stat": round(float(lb_ret.loc[lag, "lb_stat"]), 2),
                "log_return_p": float(lb_ret.loc[lag, "lb_pvalue"]),
                "abs_log_return_stat": round(float(lb_abs.loc[lag, "lb_stat"]), 2),
                "abs_log_return_p": float(lb_abs.loc[lag, "lb_pvalue"]),
                "range_atr_stat": round(float(lb_rng.loc[lag, "lb_stat"]), 2),
                "range_atr_p": float(lb_rng.loc[lag, "lb_pvalue"]),
            }
            for lag in lb_lags
        },
    }
    return summary, acf_df


def run_session_tests(df_train: pd.DataFrame) -> Dict[str, Any]:
    """Test whether volatility & forward-shock proxy differ significantly across UTC sessions."""
    results: Dict[str, Any] = {"split": "train (2021-01-01 to 2023-12-31)"}

    for metric_col in ("range_atr", "abs_log_return", "volume"):
        groups = [
            df_train.loc[df_train["session"] == s, metric_col].dropna().to_numpy()
            for s in SESSION_ORDER
        ]
        h_stat, p_val = stats.kruskal(*groups)
        n_total = sum(len(g) for g in groups)
        k_groups = len(groups)
        # Epsilon-squared effect size for Kruskal-Wallis
        eps_sq = float((h_stat - k_groups + 1) / (n_total - k_groups))
        results[f"kruskal_{metric_col}"] = {
            "h_statistic": round(float(h_stat), 3),
            "p_value": float(p_val),
            "epsilon_squared": round(eps_sq, 5),
            "session_medians": {
                s: round(float(np.median(g)), 6) for s, g in zip(SESSION_ORDER, groups)
            },
        }

    # Chi-square test of independence: session vs forward-window shock proxy
    valid = df_train.loc[df_train["eda_proxy_valid"]]
    ct = pd.crosstab(valid["session"], valid["eda_proxy_shock"]).reindex(SESSION_ORDER)
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    n_obs = float(ct.to_numpy().sum())
    cramers_v = float(np.sqrt(chi2 / (n_obs * (min(ct.shape) - 1))))

    shock_rates = (ct[1.0] / ct.sum(axis=1) * 100.0).to_dict()
    results["chi2_session_vs_shock_proxy"] = {
        "chi2_statistic": round(float(chi2), 3),
        "dof": int(dof),
        "p_value": float(p_chi),
        "cramers_v": round(cramers_v, 5),
        "session_shock_rate_pct": {k: round(float(v), 3) for k, v in shock_rates.items()},
    }
    return results


def build_year_session_summary(df_train_val: pd.DataFrame) -> pd.DataFrame:
    """Summarize price level, scale-invariant volatility & proxy shock rate across Train + Val."""
    work = df_train_val.copy()
    work["year"] = work["timestamp_utc"].dt.year

    summary = (
        work.groupby(["year", "session"], observed=True)
        .agg(
            n_bars=("close", "size"),
            median_close_usd=("close", "median"),
            median_atr_pct=("atr_14_pct", "median"),
            median_range_atr=("range_atr", "median"),
            median_volume=("volume", "median"),
            valid_proxy_bars=("eda_proxy_valid", "sum"),
            proxy_shock_bars=("eda_proxy_shock", lambda s: int((s == 1.0).sum())),
        )
        .reset_index()
    )
    summary["proxy_shock_rate_pct"] = (
        summary["proxy_shock_bars"] / summary["valid_proxy_bars"].replace(0, np.nan) * 100.0
    ).round(3)
    return summary


# ---------------------------------------------------------------------------
# Vector Publication Figures (Okabe-Ito, Type 42 fonts, clean axes)
# ---------------------------------------------------------------------------
def plot_fat_tails_and_qq(
    df_train: pd.DataFrame,
    fat_tail_meta: Dict[str, Any],
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    """Figure 1: Log-return density (log-y scale) vs Gaussian & Normal QQ-plot (Train)."""
    configure_publication_matplotlib()
    ret = df_train["log_return"].dropna().to_numpy(dtype="float64")
    mu, sigma = float(np.mean(ret)), float(np.std(ret, ddof=1))
    z = (ret - mu) / sigma

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0))

    # Panel A: Standardized return log-density vs N(0, 1)
    ax = axes[0]
    z_clip = z[(z >= -10) & (z <= 10)]
    ax.hist(
        z_clip,
        bins=120,
        density=True,
        alpha=0.55,
        color=OKABE_ITO["blue"],
        label="Empirical XAUUSD M15",
    )
    xs = np.linspace(-10, 10, 400)
    ax.plot(
        xs,
        stats.norm.pdf(xs),
        color=OKABE_ITO["vermilion"],
        linewidth=1.5,
        linestyle="--",
        label=r"Gaussian $\mathcal{N}(0, 1)$",
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 5.0)
    ax.set_xlim(-10, 10)
    ax.set_xlabel("Standardized M15 Log-Return ($z$-score)")
    ax.set_ylabel("Probability Density (log scale)")
    ax.set_title("(a) Heavy-Tailed Return Distribution (Train)")
    kurt = fat_tail_meta["log_return_stats"]["excess_kurtosis"]
    t5 = fat_tail_meta["log_return_stats"]["emp_tail_gt_5sigma_pct"]
    ax.text(
        0.04,
        0.06,
        f"Excess Kurtosis = {kurt:.2f}\n" + r"$P(|z|>5) = $" + f"{t5:.3f}%",
        transform=ax.transAxes,
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
    )
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Normal QQ-plot
    ax = axes[1]
    (osm, osr), (slope, intercept, _) = stats.probplot(z, dist="norm")
    # Subsample dense center while keeping all extreme tails for lightweight vector PDF
    n_pts = len(osm)
    idx_keep = np.unique(
        np.concatenate(
            [
                np.arange(0, min(400, n_pts)),
                np.linspace(0, n_pts - 1, 800, dtype=int),
                np.arange(max(0, n_pts - 400), n_pts),
            ]
        )
    )
    ax.scatter(
        osm[idx_keep],
        osr[idx_keep],
        s=8,
        alpha=0.65,
        color=OKABE_ITO["blue"],
        edgecolors="none",
        label="Empirical quantiles",
    )
    q_line = np.array([osm[0], osm[-1]])
    ax.plot(
        q_line,
        slope * q_line + intercept,
        color=OKABE_ITO["vermilion"],
        linewidth=1.4,
        linestyle="--",
        label="Normal reference",
    )
    ax.set_xlabel("Theoretical Normal Quantiles")
    ax.set_ylabel("Observed Standardized Quantiles")
    ax.set_title("(b) Normal Q-Q Plot (Train)")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    out_path = save_vector_figure(fig, "eda_fat_tails_qq", output_dir=output_dir)
    plt.close(fig)
    return out_path


def plot_volatility_acf(
    acf_df: pd.DataFrame,
    n_train: int,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    """Figure 2: ACF of signed returns vs absolute returns & Range/ATR across 24h (96 lags)."""
    configure_publication_matplotlib()
    lags = acf_df["lag"].to_numpy()[1:]
    ci = 1.96 / np.sqrt(n_train)

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), sharey=True)

    ax = axes[0]
    ax.plot(
        lags,
        acf_df["acf_abs_log_return"].to_numpy()[1:],
        color=OKABE_ITO["blue"],
        linewidth=1.5,
        label=r"$|\mathrm{log\text{-}return}_t|$",
    )
    ax.plot(
        lags,
        acf_df["acf_log_return"].to_numpy()[1:],
        color=OKABE_ITO["vermilion"],
        linewidth=1.1,
        alpha=0.85,
        label=r"Signed $\mathrm{log\text{-}return}_t$",
    )
    ax.axhline(ci, color=OKABE_ITO["gray"], linestyle=":", linewidth=0.9)
    ax.axhline(-ci, color=OKABE_ITO["gray"], linestyle=":", linewidth=0.9)
    ax.axhline(0.0, color="#333333", linewidth=0.6)
    ax.axvline(96, color=OKABE_ITO["orange"], linestyle="--", linewidth=0.9, alpha=0.8, label="24h (lag 96)")
    ax.set_xlabel("Lag (M15 bars; 4 lags = 1 hour)")
    ax.set_ylabel("Autocorrelation (ACF)")
    ax.set_title("(a) Return vs. Volatility Clustering")
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1]
    ax.plot(
        lags,
        acf_df["acf_range_atr"].to_numpy()[1:],
        color=OKABE_ITO["bluish_green"],
        linewidth=1.5,
        label=r"Normalized $\mathrm{Range}_t / \mathrm{ATR}_{14}(t)$",
    )
    ax.axhline(ci, color=OKABE_ITO["gray"], linestyle=":", linewidth=0.9, label="95% white-noise band")
    ax.axhline(-ci, color=OKABE_ITO["gray"], linestyle=":", linewidth=0.9)
    ax.axhline(0.0, color="#333333", linewidth=0.6)
    ax.axvline(96, color=OKABE_ITO["orange"], linestyle="--", linewidth=0.9, alpha=0.8)
    ax.set_xlabel("Lag (M15 bars; 4 lags = 1 hour)")
    ax.set_title("(b) Normalized Range Persistence")
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    out_path = save_vector_figure(fig, "eda_volatility_acf", output_dir=output_dir)
    plt.close(fig)
    return out_path


def plot_session_heatmap(
    df_train: pd.DataFrame,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    """Figure 3: Heatmap of forward-shock proxy incidence (%) by UTC Hour x Weekday (Train)."""
    configure_publication_matplotlib()
    valid = df_train.loc[df_train["eda_proxy_valid"]].copy()
    valid["utc_hour"] = valid["timestamp_utc"].dt.hour
    valid["weekday"] = valid["timestamp_utc"].dt.day_of_week  # 0=Mon..4=Fri

    # Restrict to active Mon-Fri trading days (Sun 22-23 UTC rollover is sparse open)
    weekdays_only = valid.loc[valid["weekday"].isin([0, 1, 2, 3, 4])]
    pivot = (
        weekdays_only.pivot_table(
            index="weekday",
            columns="utc_hour",
            values="eda_proxy_shock",
            aggfunc="mean",
        )
        .reindex(index=[0, 1, 2, 3, 4], columns=range(24))
        * 100.0
    )

    fig, ax = plt.subplots(figsize=(7.16, 3.15))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0.0)

    ax.set_yticks(range(5))
    ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri"])
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)], fontsize=7.5)
    ax.set_xlabel("UTC Hour of Day")
    ax.set_ylabel("Weekday (UTC)")
    ax.set_title(
        "Forward-Window Sustained Shock Proxy Incidence (%) by UTC Hour & Weekday (Train)",
        pad=20,
    )

    # Mark session boundaries
    for boundary in (7, 12, 16, 21):
        ax.axvline(boundary - 0.5, color="#1f1f1f", linestyle="--", linewidth=0.9, alpha=0.8)

    # Annotate session names cleanly between heatmap top edge and title
    session_midpoints = [
        (3.0, "Asian"),
        (9.0, "London"),
        (13.5, "LDN–NY"),
        (18.0, "New York"),
        (22.0, "Off"),
    ]
    for x_pos, label in session_midpoints:
        ax.text(x_pos, -0.62, label, ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
    cbar.set_label("Shock Proxy Rate (%)")

    fig.tight_layout()
    out_path = save_vector_figure(fig, "eda_session_heatmap", output_dir=output_dir)
    plt.close(fig)
    return out_path


def plot_concept_drift_by_year(
    df_train_val: pd.DataFrame,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    """Figure 4: Price non-stationarity & monthly volatility/shock Concept Drift (Train + Val)."""
    configure_publication_matplotlib()
    work = df_train_val.copy()
    work["month"] = work["timestamp_utc"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()

    monthly = (
        work.groupby("month")
        .agg(
            close_mean=("close", "mean"),
            atr_pct_med=("atr_14_pct", "median"),
            shock_rate_pct=("eda_proxy_shock", lambda s: float(s.dropna().mean() * 100.0)),
        )
        .reset_index()
    )

    fig, axes = plt.subplots(2, 1, figsize=(7.16, 4.3), sharex=True)

    # Panel A: Price level shift (USD)
    ax = axes[0]
    ax.plot(monthly["month"], monthly["close_mean"], color=OKABE_ITO["blue"], linewidth=1.6)
    ax.axvline(pd.Timestamp("2024-01-01"), color=OKABE_ITO["gray"], linestyle="--", linewidth=1.0)
    ax.text(pd.Timestamp("2024-01-15"), monthly["close_mean"].min() * 1.03, "Val (2024)", fontsize=8, color=OKABE_ITO["gray"])
    ax.text(pd.Timestamp("2021-02-01"), monthly["close_mean"].max() * 0.93, "Train (2021–2023) | Test (2025–2026) sealed", fontsize=8, color=OKABE_ITO["gray"])
    ax.set_ylabel("Mean Close Price (USD)")
    ax.set_title("(a) XAUUSD Price Level Non-Stationarity (Scale-Invariance Motivation)")

    # Panel B: Scale-invariant ATR (%) & Forward Shock Proxy Rate (%)
    ax = axes[1]
    l1 = ax.plot(
        monthly["month"],
        monthly["atr_pct_med"],
        color=OKABE_ITO["bluish_green"],
        linewidth=1.5,
        label=r"Median $\mathrm{ATR}_{14}$ (% of price)",
    )
    ax.set_ylabel(r"Median $\mathrm{ATR}_{14}$ (%)", color=OKABE_ITO["bluish_green"])
    ax.tick_params(axis="y", labelcolor=OKABE_ITO["bluish_green"])
    ax.axvline(pd.Timestamp("2024-01-01"), color=OKABE_ITO["gray"], linestyle="--", linewidth=1.0)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(
        monthly["month"],
        monthly["shock_rate_pct"],
        color=OKABE_ITO["vermilion"],
        linewidth=1.3,
        linestyle="-.",
        label="Forward-Shock Proxy Rate (%)",
    )
    ax2.set_ylabel("Shock Proxy Rate (%)", color=OKABE_ITO["vermilion"])
    ax2.tick_params(axis="y", labelcolor=OKABE_ITO["vermilion"])

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.set_ylim(0.05, 0.185)
    ax2.set_ylim(1.5, 7.2)
    ax.legend(lines, labels, frameon=False, loc="upper left", ncol=2, fontsize=8)
    ax.set_title("(b) Volatility Regime & Shock-Rate Drift Across Months (Concept Drift)")
    ax.set_xlabel("Month (UTC)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    out_path = save_vector_figure(fig, "eda_concept_drift_by_year", output_dir=output_dir)
    plt.close(fig)
    return out_path


def plot_effect_sizes(
    mw_df: pd.DataFrame,
    output_dir: Path = RESULTS_FIGURES_DIR,
) -> Path:
    """Figure 5: Horizontal bar chart of Cliff's Delta effect sizes with BH-FDR significance."""
    configure_publication_matplotlib()
    ordered = mw_df.sort_values("abs_cliffs_delta", ascending=True)

    colors = [
        OKABE_ITO["vermilion"] if d >= 0 else OKABE_ITO["blue"]
        for d in ordered["cliffs_delta"]
    ]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y_pos = np.arange(len(ordered))
    ax.barh(y_pos, ordered["cliffs_delta"], color=colors, height=0.65, alpha=0.88)
    ax.axvline(0.0, color="#222222", linewidth=0.8)
    for thresh in (-0.147, 0.147):
        ax.axvline(thresh, color=OKABE_ITO["gray"], linestyle=":", linewidth=0.9)

    for idx, (_, row) in enumerate(ordered.iterrows()):
        q = row["q_bh_fdr"]
        stars = "***" if q < 1e-3 else ("**" if q < 1e-2 else ("*" if q < 0.05 else "ns"))
        d = row["cliffs_delta"]
        offset = 0.008 if d >= 0 else -0.008
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, idx, f"{d:+.3f} ({stars})", va="center", ha=ha, fontsize=7.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ordered["feature"])
    max_abs = max(0.25, float(ordered["abs_cliffs_delta"].max()) + 0.09)
    ax.set_xlim(-max_abs, max_abs)
    ax.set_xlabel(r"Cliff's Delta ($\delta$, Shock vs. Normal on Train; dotted = $\pm 0.147$ small effect)")
    ax.set_title("Non-Parametric Causal Feature Separation (Mann–Whitney U + BH-FDR, Train)")

    fig.tight_layout()
    out_path = save_vector_figure(fig, "eda_effect_sizes", output_dir=output_dir)
    plt.close(fig)
    return out_path


def run_eda_and_stats(
    clean_path: Path = CLEAN_M15_PATH,
    metrics_dir: Path = RESULTS_METRICS_DIR,
    figures_dir: Path = RESULTS_FIGURES_DIR,
) -> Dict[str, Any]:
    """Execute full TV1 EDA, non-parametric hypothesis testing, and vector figure generation."""
    set_global_seed(RANDOM_SEED)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_clean = pd.read_csv(clean_path)
    df_ind = compute_eda_causal_indicators(df_clean)
    df_ind, proxy_meta = compute_eda_forward_shock_proxy(df_ind)

    df_train = df_ind.loc[df_ind["split"] == "train"].copy()
    df_train_val = df_ind.loc[df_ind["split"].isin(["train", "val"])].copy()

    # 1. Fat-tails & ACF (Train only)
    fat_acf_summary, acf_df = compute_fat_tails_and_acf(df_train)
    fat_acf_summary["eda_proxy_meta"] = proxy_meta
    (metrics_dir / "eda_fat_tails_acf_tests.json").write_text(
        json.dumps(fat_acf_summary, indent=2), encoding="utf-8"
    )
    acf_df.to_csv(metrics_dir / "eda_acf_series.csv", index=False)

    # 2. Session Kruskal-Wallis & Chi-Square (Train only)
    session_tests = run_session_tests(df_train)
    (metrics_dir / "eda_kruskal_sessions.json").write_text(
        json.dumps(session_tests, indent=2), encoding="utf-8"
    )

    # 3. Year x Session summary (Train + Val; Test sealed)
    ys_summary = build_year_session_summary(df_train_val)
    ys_summary.to_csv(metrics_dir / "eda_summary_by_year_session.csv", index=False)

    # 4. Mann-Whitney U + Cliff's Delta + BH-FDR (Train only)
    mw_df = run_mann_whitney_suite(df_train, EDA_CAUSAL_FEATURES, target_col="eda_proxy_shock")
    mw_df.to_csv(metrics_dir / "eda_mann_whitney_stats.csv", index=False)

    # 5. Publication vector figures
    fig_paths = {
        "fat_tails_qq": str(plot_fat_tails_and_qq(df_train, fat_acf_summary, output_dir=figures_dir)),
        "volatility_acf": str(
            plot_volatility_acf(acf_df, fat_acf_summary["log_return_stats"]["n"], output_dir=figures_dir)
        ),
        "session_heatmap": str(plot_session_heatmap(df_train, output_dir=figures_dir)),
        "concept_drift": str(plot_concept_drift_by_year(df_train_val, output_dir=figures_dir)),
        "effect_sizes": str(plot_effect_sizes(mw_df, output_dir=figures_dir)),
    }

    print(f"[OK] TV1 EDA metrics saved to {metrics_dir}")
    print(f"[OK] TV1 vector figures saved to {figures_dir} ({len(fig_paths)} PDFs + PNGs)")
    return {
        "proxy_meta": proxy_meta,
        "fat_acf_summary": fat_acf_summary,
        "session_tests": session_tests,
        "mann_whitney_top5": mw_df.head(5).to_dict(orient="records"),
        "figures": fig_paths,
    }


if __name__ == "__main__":
    run_eda_and_stats()
