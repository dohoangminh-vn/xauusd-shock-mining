"""Unit tests for Stage 1B EDA & statistical tests (src/eda_stats.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eda_stats import (
    EDA_CAUSAL_FEATURES,
    classify_cliffs_delta,
    compute_eda_causal_indicators,
    compute_eda_forward_shock_proxy,
    run_mann_whitney_suite,
)


def _make_synthetic_clean_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    ts = pd.date_range("2023-01-02 00:00:00+00:00", periods=n, freq="15min")
    rets = rng.normal(0.0, 0.001, size=n)
    close = 2000.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[2000.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0001, 0.001, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0001, 0.001, size=n))
    vol = rng.uniform(50.0, 300.0, size=n)
    is_gap = np.zeros(n, dtype=bool)
    is_gap[0] = True
    is_gap[100] = True  # synthetic rollover gap
    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "prev_gap_min": np.where(is_gap, 60.0, 15.0),
            "is_gap_boundary": is_gap,
            "is_weekend_open": False,
            "session": "London",
            "split": ["train"] * (n - 40) + ["val"] * 40,
        }
    )


def test_causal_indicators_have_zero_future_leakage() -> None:
    df1 = _make_synthetic_clean_df(160)
    df2 = df1.copy()
    # Perturb everything strictly AFTER bar t=110
    df2.loc[111:, ["open", "high", "low", "close", "volume"]] *= 2.5

    ind1 = compute_eda_causal_indicators(df1)
    ind2 = compute_eda_causal_indicators(df2)

    for col in EDA_CAUSAL_FEATURES:
        s1 = ind1.loc[:110, col]
        s2 = ind2.loc[:110, col]
        pd.testing.assert_series_equal(s1, s2, check_names=True)


def test_forward_proxy_invalidates_gap_crossing_windows() -> None:
    df = _make_synthetic_clean_df(160)
    ind = compute_eda_causal_indicators(df)
    out, _ = compute_eda_forward_shock_proxy(ind, horizon=4)
    # Gap at index 100 must invalidate bars 96, 97, 98, 99 whose [t+1..t+4] hits 100
    assert not out.loc[96:99, "eda_proxy_valid"].any()
    assert out.loc[96:99, "eda_proxy_shock"].isna().all()


def test_mann_whitney_cliffs_delta_exact_bounds() -> None:
    df = pd.DataFrame(
        {
            "f_perfect_pos": [10, 11, 12, 13, 1, 2, 3, 4],
            "f_perfect_neg": [1, 2, 3, 4, 10, 11, 12, 13],
            "eda_proxy_shock": [1, 1, 1, 1, 0, 0, 0, 0],
        }
    )
    res = run_mann_whitney_suite(df, ["f_perfect_pos", "f_perfect_neg"])
    by_feat = res.set_index("feature")
    assert by_feat.loc["f_perfect_pos", "cliffs_delta"] == pytest.approx(1.0)
    assert by_feat.loc["f_perfect_neg", "cliffs_delta"] == pytest.approx(-1.0)
    assert by_feat.loc["f_perfect_pos", "effect_magnitude"] == "large"
    assert classify_cliffs_delta(0.10) == "negligible"
    assert classify_cliffs_delta(0.20) == "small"
    assert classify_cliffs_delta(0.40) == "medium"
