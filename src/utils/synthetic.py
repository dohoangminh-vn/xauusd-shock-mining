"""Synthetic XAUUSD-like data for unit tests and for developing before the real file is ready.

* ``make_synthetic_m1``      -> raw MT4-style M1 frame (Europe/Helsinki naive time, Title-case columns)
* ``make_synthetic_clean``   -> M15 frame that already satisfies the ``xauusd_clean`` contract
* ``make_synthetic_labeled`` -> adds label columns from the generator's GROUND TRUTH shocks

The labeled fixture deliberately does NOT call ``src.labeling``: downstream members (TV3, TV4)
can build and test their code before TV2 finishes. ``fwd_magnitude`` / ``fwd_efficiency`` are
left NaN because the synthetic labels come from the injected shock schedule, not the formulas.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ATR_WINDOW,
    GAP_THRESHOLD_MINUTES,
    LABEL_HORIZON_BARS,
    SESSION_NAMES,
    UTC_SESSIONS,
    WEEKEND_GAP_MINUTES,
)
from src.utils.splits import assign_split

# Short blocks inside each split and inside every CV validation window
DEFAULT_BLOCKS: Tuple[Tuple[str, str], ...] = (
    ("2022-11-01", "2022-12-31"),   # train
    ("2023-05-01", "2023-06-30"),   # train   (fold_1 eval)
    ("2023-09-01", "2023-10-31"),   # train   (fold_2 eval)
    ("2024-03-01", "2024-04-30"),   # val     (fold_3 eval)
    ("2024-09-01", "2024-10-31"),   # val     (fold_4 eval)
    ("2025-03-01", "2025-04-30"),   # test
)


def _session_of_hour(hours: np.ndarray) -> np.ndarray:
    out = np.empty(len(hours), dtype=object)
    for name, (lo, hi) in UTC_SESSIONS.items():
        out[(hours >= lo) & (hours < hi)] = name
    return out


def _simulate_path(
    n: int, rng: np.random.Generator, shock_prob: float, start_price: float, segment_start: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (open, high, low, close, vol_mult, shock_start_flags) with GARCH-like volatility."""
    base_sigma = 0.0012
    sigma = np.empty(n)
    ret = np.empty(n)
    vol_mult = np.ones(n)
    shock_start = np.zeros(n, dtype=bool)

    # inject shocks: 6-bar volatility build-up, then a 5-bar directional move
    candidates = np.flatnonzero(rng.random(n) < shock_prob)
    drift = np.zeros(n)
    for s in candidates:
        if s < 40 or s + 6 >= n:
            continue
        if segment_start[s - 8 : s + 6].any():       # keep shocks away from gaps
            continue
        shock_start[s] = True
        vol_mult[s - 6 : s] *= np.linspace(1.3, 2.2, 6)
        direction = rng.choice([-1.0, 1.0])
        drift[s : s + 5] += direction * base_sigma * rng.uniform(3.0, 5.0)
        vol_mult[s : s + 5] *= 2.5

    s2 = base_sigma**2
    for i in range(n):
        if i == 0 or segment_start[i]:
            s2 = base_sigma**2
        sigma[i] = np.sqrt(s2) * vol_mult[i]
        ret[i] = drift[i] + sigma[i] * rng.standard_t(df=4) / np.sqrt(2.0)
        innovation = ret[i] / vol_mult[i]          # keep injected bursts out of the GARCH recursion
        s2 = min(0.05 * base_sigma**2 + 0.10 * innovation**2 + 0.85 * s2, (4 * base_sigma) ** 2)

    close = start_price * np.exp(np.cumsum(ret))
    open_ = np.empty(n)
    open_[0] = start_price
    open_[1:] = close[:-1] * np.exp(rng.normal(0, base_sigma * 0.1, n - 1))
    wick = np.abs(rng.normal(0, 1, (2, n))) * sigma * 0.6
    high = np.maximum(open_, close) * (1 + wick[0])
    low = np.minimum(open_, close) * (1 - wick[1])
    return open_, high, low, close, vol_mult, shock_start


def make_synthetic_clean(
    blocks: Sequence[Tuple[str, str]] = DEFAULT_BLOCKS,
    seed: int = 7,
    shock_prob: float = 0.006,
    start_price: float = 1800.0,
    return_shock_starts: bool = False,
) -> pd.DataFrame | Tuple[pd.DataFrame, np.ndarray]:
    """M15 bars satisfying ``validate_clean`` (Mon-Fri, daily break 21:00-22:00 UTC)."""
    rng = np.random.default_rng(seed)
    stamps = []
    for start, end in blocks:
        idx = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta("23:45:00"), freq="15min", tz="UTC")
        keep = (idx.dayofweek < 5) & (idx.hour != 21) & ~((idx.dayofweek == 4) & (idx.hour >= 21))
        stamps.append(idx[keep])
    ts = stamps[0].append(stamps[1:]) if len(stamps) > 1 else stamps[0]

    gap = pd.Series(ts).diff().dt.total_seconds().div(60).to_numpy()
    segment_start = np.isnan(gap) | (gap >= GAP_THRESHOLD_MINUTES)
    o, h, l, c, vol_mult, shock_start = _simulate_path(len(ts), rng, shock_prob, start_price, segment_start)

    hours = ts.hour.to_numpy()
    hour_profile = 1.0 + 0.8 * np.exp(-((hours - 14) ** 2) / 8.0)
    volume = rng.poisson(120 * hour_profile * vol_mult).astype(float)

    df = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "open": o, "high": h, "low": l, "close": c, "volume": volume,
            "prev_gap_min": gap,
            "is_gap_boundary": segment_start,
            "is_weekend_open": np.nan_to_num(gap, nan=0.0) >= WEEKEND_GAP_MINUTES,
            "session": pd.Categorical(_session_of_hour(hours), categories=list(SESSION_NAMES)),
        }
    )
    df["split"] = assign_split(df["timestamp_utc"]).to_numpy()
    if (df["split"] == "out_of_range").any():
        raise ValueError("blocks must lie inside the configured study window")
    return (df, np.flatnonzero(shock_start)) if return_shock_starts else df


def make_synthetic_labeled(
    blocks: Sequence[Tuple[str, str]] = DEFAULT_BLOCKS,
    horizon: int = LABEL_HORIZON_BARS,
    seed: int = 7,
) -> pd.DataFrame:
    """Synthetic clean bars + contract label columns, using injected shocks as ground truth."""
    clean, starts = make_synthetic_clean(blocks=blocks, seed=seed, return_shock_starts=True)
    df = clean.copy()
    n = len(df)
    boundary = df["is_gap_boundary"].to_numpy()

    # crude placeholder ATR (simple mean of high-low) — the real one is TV2's job
    seg = np.cumsum(boundary)
    hl = pd.Series(df["high"].to_numpy() - df["low"].to_numpy())
    df["atr_causal"] = hl.groupby(seg).transform(lambda s: s.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()).to_numpy()
    df["fwd_magnitude"] = np.nan
    df["fwd_efficiency"] = np.nan

    # a row is valid if ATR exists and no gap boundary inside (t, t+H]
    crosses = np.zeros(n, dtype=bool)
    for k in range(1, horizon + 1):
        shifted = np.zeros(n, dtype=bool)
        shifted[: n - k] = boundary[k:]
        crosses |= shifted
    crosses[n - horizon :] = True
    valid = ~crosses & df["atr_causal"].notna().to_numpy()

    y = np.zeros(n)
    for s in starts:
        y[max(s - horizon + 1, 0) : min(s + 3, n)] = 1.0
    y = np.where(valid, y, np.nan)

    event_id = np.full(n, -1, dtype=np.int64)
    current, prev_pos = -1, False
    for i in range(n):
        pos = y[i] == 1.0
        if pos and (not prev_pos or boundary[i]):
            current += 1
        if pos:
            event_id[i] = current
        prev_pos = pos
    df["label_valid"] = valid
    df["y_shock"] = y
    df["shock_event_id"] = event_id
    return df


def make_synthetic_m1(
    start: str = "2024-01-08",
    n_days: int = 10,
    seed: int = 11,
    start_price: float = 2000.0,
    date_format: str = "%Y-%m-%d %H:%M:%S",
    drop_fraction: float = 0.02,
) -> pd.DataFrame:
    """Raw M1 frame mimicking the Kaggle MT4 export (server time = Europe/Helsinki, naive).

    Trading hours in server time: Mon-Fri 01:00-23:59 (daily maintenance 00:00-00:59).
    A small random fraction of minutes is dropped to mimic missing M1 ticks.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_days * 24 * 60, freq="1min")
    keep = (idx.dayofweek < 5) & (idx.hour >= 1) & (rng.random(len(idx)) >= drop_fraction)
    idx = idx[keep]
    n = len(idx)
    ret = rng.standard_t(df=4, size=n) * 0.0003
    close = start_price * np.exp(np.cumsum(ret))
    open_ = np.r_[start_price, close[:-1]]
    wick = np.abs(rng.normal(0, 0.0002, (2, n)))
    high = np.maximum(open_, close) * (1 + wick[0])
    low = np.minimum(open_, close) * (1 - wick[1])
    return pd.DataFrame(
        {
            "Date": idx.strftime(date_format),
            "Open": open_.round(3), "High": high.round(3), "Low": low.round(3), "Close": close.round(3),
            "Volume": rng.poisson(15, n),
        }
    )
