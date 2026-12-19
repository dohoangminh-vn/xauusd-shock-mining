"""EDA statistics & hypothesis tests (RQ1). Owner: TV1 — Đỗ Hoàng Minh (24022399).

Every function returns a tidy DataFrame that the notebook saves with
``save_metrics(df, METRIC_FILES[...])``; plots are drawn in the notebook from these tables.
All tests that use labels run on ``split == 'train'`` only.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf as _acf
from scipy.stats import mannwhitneyu


def log_returns(df: pd.DataFrame) -> pd.Series:
    """``r_t = ln(C_t / C_{t-1})`` computed WITHIN continuous segments (NaN on every
    ``is_gap_boundary`` row so weekend/outage jumps are not counted as intraday moves).

    Acceptance: ``tests/test_tv1_eda.py::test_log_returns_nan_on_gap_boundary``.
    """
    out = np.log(df["close"] / df["close"].shift(1))
    return out.mask(df["is_gap_boundary"].astype(bool)).rename("log_return")


def distribution_summary(series: pd.Series, name: str) -> pd.DataFrame:
    """One-row table: ``name, n, mean, std, skew, excess_kurtosis, jb_stat, jb_pvalue,
    p01, p99, share_beyond_3sd`` (``scipy.stats.skew``, ``kurtosis(fisher=True)``, ``jarque_bera``).

    Acceptance: ``tests/test_tv1_eda.py::test_distribution_summary_normal_vs_t``.
    """
    x = pd.Series(series).dropna().to_numpy(dtype=float)
    if not len(x):
        raise ValueError("distribution_summary requires at least one finite observation")
    x = x[np.isfinite(x)]
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
    jb = stats.jarque_bera(x)
    return pd.DataFrame([{"name": name, "n": len(x), "mean": np.mean(x), "std": sd,
        "skew": stats.skew(x, bias=False) if len(x) > 2 else np.nan,
        "excess_kurtosis": stats.kurtosis(x, fisher=True, bias=False) if len(x) > 3 else np.nan,
        "jb_stat": jb.statistic, "jb_pvalue": jb.pvalue, "p01": np.quantile(x, .01),
        "p99": np.quantile(x, .99), "share_beyond_3sd": np.mean(np.abs(x-np.mean(x)) > 3*sd) if sd else 0.0}])


def acf_table(series: pd.Series, nlags: int = 96, name: str = "") -> pd.DataFrame:
    """Columns ``name, lag, acf, ci_low, ci_high`` (``statsmodels.tsa.stattools.acf`` with
    ``alpha=0.05``, NaNs dropped). Use on ``|r_t|`` and ``range/ATR`` to show volatility clustering.
    """
    x = pd.Series(series).dropna().to_numpy(dtype=float)
    if not len(x):
        return pd.DataFrame(columns=["name", "lag", "acf", "ci_low", "ci_high"])
    vals, bounds = _acf(x, nlags=min(nlags, len(x)-1), alpha=.05, fft=True)
    return pd.DataFrame({"name": name, "lag": np.arange(len(vals)), "acf": vals,
                         "ci_low": bounds[:, 0]-vals, "ci_high": bounds[:, 1]-vals})


def shock_rate_heatmap(df_labeled: pd.DataFrame) -> pd.DataFrame:
    """Pivot of mean ``y_shock`` (valid rows) with index = UTC hour (0-23), columns = weekday (0-4)."""
    df = df_labeled.loc[df_labeled["label_valid"]].copy()
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["hour"], df["weekday"] = ts.dt.hour, ts.dt.dayofweek
    return df.pivot_table(index="hour", columns="weekday", values="y_shock", aggfunc="mean").reindex(index=range(24), columns=range(5))


def shock_rate_by(df_labeled: pd.DataFrame, by: str) -> pd.DataFrame:
    """Shock prevalence + event counts grouped by ``by`` (``'session'``, ``'year'``, ``'split'``).

    Columns: ``<by>, n_valid, n_positive, positive_rate, n_events, events_per_week``.
    ``by='year'`` is the Concept-Drift evidence table.
    """
    df = df_labeled.loc[df_labeled["label_valid"]].copy()
    if by == "year":
        df[by] = pd.to_datetime(df["timestamp_utc"], utc=True).dt.year
    if by not in df:
        raise KeyError(by)
    rows = []
    for key, g in df.groupby(by, observed=True, dropna=False):
        positives = g["y_shock"].eq(1)
        events = g.loc[positives, "shock_event_id"].nunique() if "shock_event_id" in g else int(positives.sum())
        weeks = max((pd.to_datetime(g.timestamp_utc, utc=True).max()-pd.to_datetime(g.timestamp_utc, utc=True).min()).total_seconds()/604800, 1/7) if len(g) else np.nan
        rows.append({by: key, "n_valid": len(g), "n_positive": int(positives.sum()), "positive_rate": g["y_shock"].mean(), "n_events": int(events), "events_per_week": events/weeks})
    return pd.DataFrame(rows)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta = P(X > Y) - P(X < Y) in [-1, 1] (use the Mann-Whitney U identity
    ``delta = 2U/(n_x n_y) - 1`` for O(n log n)).

    Acceptance: ``tests/test_tv1_eda.py::test_cliffs_delta_extremes``.
    """
    x, y = np.asarray(x), np.asarray(y)
    if not len(x) or not len(y): return float("nan")
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2*u/(len(x)*len(y))-1)


def benjamini_hochberg(pvalues: Sequence[float], alpha: float = 0.05) -> pd.DataFrame:
    """Return ``p_value, q_value, reject`` (BH step-up, monotone q-values).

    Acceptance: ``tests/test_tv1_eda.py::test_benjamini_hochberg_matches_reference``.
    """
    p = np.asarray(pvalues, dtype=float)
    if np.isnan(p).any() or ((p < 0) | (p > 1)).any(): raise ValueError("p-values must be finite and in [0, 1]")
    n = len(p); order = np.argsort(p); ranked = p[order]
    qrank = np.minimum.accumulate((ranked*n/np.arange(1, n+1))[::-1])[::-1] if n else ranked
    q = np.empty(n); q[order] = np.minimum(qrank, 1)
    return pd.DataFrame({"p_value": p, "q_value": q, "reject": q <= alpha})


def mann_whitney_table(
    df: pd.DataFrame, feature_cols: Sequence[str], target_col: str = "y_shock", alpha: float = 0.05
) -> pd.DataFrame:
    """Shock vs normal comparison for every feature on the rows given (pass Train only).

    Columns: ``feature, n_shock, n_normal, median_shock, median_normal, u_stat, p_value,
    q_value, reject_h0, cliffs_delta, effect_magnitude`` sorted by ``|cliffs_delta|`` desc.
    ``effect_magnitude``: negligible < 0.147 <= small < 0.33 <= medium < 0.474 <= large.

    Output file: ``METRIC_FILES['eda_mann_whitney']``.
    """
    rows = []
    y = df[target_col]
    for feature in feature_cols:
        a = pd.to_numeric(df.loc[y.eq(1), feature], errors="coerce").dropna().to_numpy()
        b = pd.to_numeric(df.loc[y.eq(0), feature], errors="coerce").dropna().to_numpy()
        if not len(a) or not len(b): continue
        test = mannwhitneyu(a, b, alternative="two-sided")
        delta = cliffs_delta(a, b); magnitude = abs(delta)
        effect = "negligible" if magnitude < .147 else "small" if magnitude < .33 else "medium" if magnitude < .474 else "large"
        rows.append({"feature": feature, "n_shock": len(a), "n_normal": len(b), "median_shock": np.median(a), "median_normal": np.median(b), "u_stat": test.statistic, "p_value": test.pvalue, "cliffs_delta": delta, "effect_magnitude": effect})
    out = pd.DataFrame(rows)
    if out.empty: return out.assign(q_value=[], reject_h0=[])
    bh = benjamini_hochberg(out["p_value"], alpha)
    out["q_value"], out["reject_h0"] = bh.q_value.to_numpy(), bh.reject.to_numpy()
    return out.sort_values("cliffs_delta", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
