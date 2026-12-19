"""Unit tests for Stage 3 causal feature engineering & Level 0 rule baseline (TV3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    RAW_FEATURE_GROUPS,
    build_all_features,
    fit_predict_rule_baseline,
    select_features_on_train,
)


def _make_labeled_df(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(77)
    ts = pd.date_range("2023-01-02 00:00:00+00:00", periods=n, freq="15min")
    rets = rng.normal(0.0, 0.001, size=n)
    close = 2000.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[2000.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0002, 0.0012, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0002, 0.0012, size=n))
    vol = rng.uniform(80.0, 600.0, size=n)
    is_gap = np.zeros(n, dtype=bool)
    is_gap[0] = True
    is_gap[90] = True
    y_shock = (rng.uniform(size=n) > 0.92).astype(float)
    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "is_gap_boundary": is_gap,
            "session": np.where(ts.hour < 7, "Asian", "London"),
            "split": ["train"] * (n - 80) + ["val"] * 40 + ["test"] * 40,
            "atr_causal": 2.0,
            "fwd_magnitude": 1.5,
            "fwd_efficiency": 0.5,
            "fwd_peak_offset": 2.0,
            "label_valid": True,
            "y_shock": y_shock,
            "shock_event_id": -1,
            "extreme_episode_id": -1,
        }
    )


def test_all_features_strictly_causal_zero_future_leakage() -> None:
    df1 = _make_labeled_df(240)
    df2 = df1.copy()
    # Wildly alter ALL bars strictly after index t = 180 (inside Val/Test, outside Train mask)
    df2.loc[181:, ["open", "high", "low", "close", "volume"]] *= 4.0

    train_mask = df1["split"] == "train"
    X1 = build_all_features(df1, train_mask=train_mask)
    X2 = build_all_features(df2, train_mask=train_mask)

    all_cols = [f for flist in RAW_FEATURE_GROUPS.values() for f in flist]
    assert list(X1.columns) == all_cols
    # Every single feature at bars <= 180 must be bit-for-bit identical
    pd.testing.assert_frame_equal(X1.iloc[:181], X2.iloc[:181])


def test_scale_invariance_of_price_features() -> None:
    df1 = _make_labeled_df(200)
    df2 = df1.copy()
    # Multiply entire price level by 3.0x (simulating gold rising from $1,700 -> $5,100)
    for col in ("open", "high", "low", "close"):
        df2[col] = df2[col] * 3.0

    train_mask = df1["split"] == "train"
    X1 = build_all_features(df1, train_mask=train_mask).iloc[40:]
    X2 = build_all_features(df2, train_mask=train_mask).iloc[40:]

    # EVERY single feature must be invariant to price level scaling!
    pd.testing.assert_frame_equal(X1, X2, rtol=1e-6, atol=1e-6)


def test_feature_selection_and_rule_baseline_train_val_only() -> None:
    df = _make_labeled_df(240)
    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"
    test_mask = df["split"] == "test"

    X = build_all_features(df, train_mask=train_mask)
    full = pd.concat([df, X], axis=1)
    valid_tr = train_mask & X.notna().all(axis=1)

    sel, report, _ = select_features_on_train(
        full.loc[valid_tr, X.columns], full.loc[valid_tr, "y_shock"], corr_threshold=0.90
    )
    assert len(sel) >= 12
    assert set(sel).issubset(set(X.columns))
    assert "mutual_info_train" in report.columns

    scores, params = fit_predict_rule_baseline(
        full, train_mask=valid_tr, val_mask=val_mask, eval_mask=test_mask
    )
    assert len(scores) == int(test_mask.sum())
    assert np.isfinite(scores).all()
    assert "val_optimal_threshold" in params
