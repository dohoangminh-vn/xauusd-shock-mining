"""Unit tests for Stage 2A labeling & Stage 2B unsupervised mining (TV2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.labeling import (
    apply_shock_labels,
    compute_causal_atr,
    compute_forward_window_metrics,
    fit_shock_thresholds,
    segment_contiguous_events,
)
from src.unsupervised import (
    MORPHOLOGY_FEATURES,
    extract_shock_morphology_vectors,
    fit_shock_clustering,
    run_unsupervised_anomaly_baselines,
)


def _make_clean_df(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    ts = pd.date_range("2023-01-02 00:00:00+00:00", periods=n, freq="15min")
    rets = rng.normal(0.0, 0.001, size=n)
    # Inject artificial directional shock jumps
    rets[60:64] = 0.006
    rets[120:124] = -0.006
    rets[180:182] = [0.010, -0.0095]  # flash spike & immediate reversion
    close = 2000.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[2000.0, close[:-1]]
    high = np.maximum(open_, close) * 1.0005
    low = np.minimum(open_, close) * 0.9995
    vol = rng.uniform(100.0, 500.0, size=n)
    is_gap = np.zeros(n, dtype=bool)
    is_gap[0] = True
    is_gap[100] = True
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
            "session": "London_NY_Overlap",
            "split": ["train"] * 160 + ["val"] * 40 + ["test"] * 40,
        }
    )


def test_causal_atr_and_forward_gap_exclusion() -> None:
    df = _make_clean_df(240)
    atr = compute_causal_atr(df, window=14)
    assert atr.iloc[:13].isna().all()
    assert atr.iloc[13:].notna().all()

    metrics = compute_forward_window_metrics(df, atr, horizon=4)
    # Bars 96..99 have [t+1..t+4] crossing gap at index 100 -> must be invalid
    assert not metrics.loc[96:99, "label_valid"].any()
    assert metrics.loc[96:99, "fwd_magnitude"].isna().all()
    # Last 4 bars cannot look H=4 ahead -> must be invalid
    assert not metrics.loc[236:239, "label_valid"].any()


def test_fit_thresholds_train_only_and_event_segmentation() -> None:
    df = _make_clean_df(240)
    atr = compute_causal_atr(df, window=14)
    metrics = compute_forward_window_metrics(df, atr, horizon=4)
    train_metrics = metrics.loc[df["split"] == "train"]

    th = fit_shock_thresholds(train_metrics, horizon=4, magnitude_quantile=0.90, tau_e=0.50)
    labeled = apply_shock_labels(df, metrics, th)

    # Sustained directional shock around bar 58-60 must trigger y_shock == 1
    assert labeled.loc[56:61, "y_shock"].max() == 1.0
    # Event IDs are contiguous integers >= 0 on positives, -1 elsewhere
    pos = labeled["y_shock"] == 1.0
    assert (labeled.loc[pos, "shock_event_id"] >= 0).all()
    assert (labeled.loc[~pos, "shock_event_id"] == -1).all()

    # Gap breaks an otherwise contiguous positive run into 2 separate event IDs
    flags = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    gaps = pd.Series([False, False, False, True, False, False])
    eids = segment_contiguous_events(flags, gaps)
    assert eids.tolist() == [-1, 0, 0, 1, 1, -1]


def test_morphology_clustering_and_unsupervised_baselines() -> None:
    df = _make_clean_df(240)
    atr = compute_causal_atr(df, window=14)
    metrics = compute_forward_window_metrics(df, atr, horizon=4)
    th = fit_shock_thresholds(metrics.loc[df["split"] == "train"], horizon=4, magnitude_quantile=0.80, tau_e=0.50)
    labeled = apply_shock_labels(df, metrics, th)

    episodes = extract_shock_morphology_vectors(labeled)
    assert not episodes.empty
    for col in MORPHOLOGY_FEATURES:
        assert episodes[col].notna().all()

    train_ep = episodes.loc[episodes["split"] == "train"]
    if len(train_ep) >= 6:
        sel_df, art = fit_shock_clustering(train_ep, k_range=range(2, 4), selected_k=2)
        assert set(sel_df["algorithm"]) == {"KMeans", "Hierarchical_Ward", "GMM_Full"}
        assert art["selected_k"] == 2

    rng = np.random.default_rng(42)
    X_tr = pd.DataFrame(rng.normal(size=(120, 4)), columns=["a", "b", "c", "d"])
    X_ev = pd.DataFrame(rng.normal(size=(30, 4)), columns=["a", "b", "c", "d"])
    X_ev.iloc[0] = 25.0  # obvious outlier
    scores = run_unsupervised_anomaly_baselines(X_tr, X_ev, seed=42, lof_neighbors=15)
    assert set(scores.keys()) == {"isolation_forest", "lof"}
    assert scores["isolation_forest"][0] == pytest.approx(np.max(scores["isolation_forest"]))
    assert scores["lof"][0] == pytest.approx(np.max(scores["lof"]))
