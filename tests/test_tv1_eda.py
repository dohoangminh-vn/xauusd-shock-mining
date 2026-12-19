"""TV1 acceptance tests — EDA statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eda.stats import benjamini_hochberg, cliffs_delta, distribution_summary, log_returns, mann_whitney_table

pytestmark = pytest.mark.tv1


def test_log_returns_nan_on_gap_boundary(synthetic_clean):
    r = log_returns(synthetic_clean)
    assert r[synthetic_clean["is_gap_boundary"]].isna().all()
    inside = ~synthetic_clean["is_gap_boundary"]
    expected = np.log(synthetic_clean["close"] / synthetic_clean["close"].shift(1))[inside]
    np.testing.assert_allclose(r[inside], expected)


def test_distribution_summary_normal_vs_t():
    rng = np.random.default_rng(0)
    normal = distribution_summary(pd.Series(rng.normal(size=20000)), "normal")
    heavy = distribution_summary(pd.Series(rng.standard_t(4, size=20000)), "t4")
    assert {"skew", "excess_kurtosis", "jb_pvalue"} <= set(normal.columns)
    assert heavy["excess_kurtosis"].iloc[0] > normal["excess_kurtosis"].iloc[0] + 1


def test_cliffs_delta_extremes():
    assert cliffs_delta(np.array([5, 6, 7]), np.array([1, 2, 3])) == pytest.approx(1.0)
    assert cliffs_delta(np.array([1, 2, 3]), np.array([5, 6, 7])) == pytest.approx(-1.0)
    assert cliffs_delta(np.array([1, 2, 3]), np.array([1, 2, 3])) == pytest.approx(0.0)


def test_benjamini_hochberg_matches_reference():
    out = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(out["q_value"], [0.02, 0.04, 0.04, 0.02])
    assert out["reject"].all()


def test_mann_whitney_table_ranks_shifted_feature_first():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(500), np.ones(50)]
    df = pd.DataFrame({"noise": rng.normal(size=550), "signal": rng.normal(size=550) + 1.5 * y, "y_shock": y})
    table = mann_whitney_table(df, ["noise", "signal"])
    assert table.iloc[0]["feature"] == "signal"
    assert table.iloc[0]["reject_h0"] and table.iloc[0]["cliffs_delta"] > 0.5
