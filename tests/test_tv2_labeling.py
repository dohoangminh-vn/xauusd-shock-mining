"""TV2 acceptance tests — forward-window labels & events."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MAGNITUDE_QUANTILE
from src.labeling.atr import causal_atr, true_range
from src.labeling.events import build_event_table, segment_events
from src.labeling.forward import forward_efficiency, forward_magnitude, forward_window_valid
from src.labeling.pipeline import build_labeled
from src.labeling.sensitivity import run_label_sensitivity
from src.labeling.thresholds import ShockThresholds, apply_shock_labels, fit_shock_thresholds
from src.utils.leakage import assert_causal

pytestmark = pytest.mark.tv2

CLOSE = [100.0, 101.0, 103.0, 102.0, 100.0]


def _frame(close, boundary=None):
    close = np.asarray(close, dtype=float)
    n = len(close)
    b = np.zeros(n, dtype=bool) if boundary is None else np.asarray(boundary)
    return pd.DataFrame({"open": close, "high": close + 0.5, "low": close - 0.5, "close": close, "is_gap_boundary": b})


def test_true_range_ignores_gap_close():
    df = pd.DataFrame({"high": [10.0, 51.0, 52.0], "low": [9.0, 49.0, 50.0], "close": [9.5, 50.0, 51.0],
                       "is_gap_boundary": [True, True, False]})
    tr = true_range(df)
    assert tr.iloc[1] == pytest.approx(2.0)          # not |51 - 9.5|
    assert tr.iloc[2] == pytest.approx(2.0)


def test_causal_atr_is_causal(synthetic_clean):
    assert_causal(lambda d: causal_atr(d), synthetic_clean.head(2000), cutoff=1200)


def test_forward_magnitude_worked_example():
    df = _frame(CLOSE)
    out = forward_magnitude(df, pd.Series(1.0, index=df.index), horizon=2, mode="close")
    np.testing.assert_allclose(out, [3, 2, 3, np.nan, np.nan])


def test_forward_efficiency_worked_example():
    out = forward_efficiency(_frame(CLOSE), horizon=2)
    np.testing.assert_allclose(out, [1, 1 / 3, 1, np.nan, np.nan])


def test_forward_efficiency_flat_path_is_zero():
    out = forward_efficiency(_frame([100.0] * 5), horizon=2)
    np.testing.assert_allclose(out[:3], [0, 0, 0])


def test_forward_window_valid_excludes_gap_crossing():
    boundary = [True, False, False, False, True, False, False, False]
    df = _frame(np.linspace(100, 101, 8), boundary)
    valid = forward_window_valid(df, pd.Series(1.0, index=df.index), horizon=2)
    assert valid.tolist() == [True, True, False, False, True, True, False, False]


def test_fit_shock_thresholds_uses_only_fit_rows():
    rng = np.random.default_rng(0)
    metrics = pd.DataFrame({"fwd_magnitude": rng.gamma(2.0, size=1000), "fwd_efficiency": rng.random(1000),
                            "label_valid": True})
    fit = pd.Series(np.arange(1000) < 600)
    a = fit_shock_thresholds(metrics, fit)
    metrics.loc[~fit, "fwd_magnitude"] *= 100
    b = fit_shock_thresholds(metrics, fit)
    assert a.tau_m == pytest.approx(b.tau_m)
    assert a.tau_m == pytest.approx(np.quantile(metrics.loc[fit, "fwd_magnitude"], MAGNITUDE_QUANTILE), rel=1e-6)


def test_apply_shock_labels_nan_when_invalid():
    metrics = pd.DataFrame({"fwd_magnitude": [5.0, 5.0, 0.1, 5.0], "fwd_efficiency": [0.9, 0.1, 0.9, 0.9],
                            "label_valid": [True, True, True, False]})
    th = ShockThresholds(4, 14, "close", 0.95, tau_m=2.0, tau_e=0.5)
    y = apply_shock_labels(metrics, th)
    assert y.iloc[:3].tolist() == [1.0, 0.0, 0.0] and np.isnan(y.iloc[3])


def test_segment_events_worked_example():
    y = pd.Series([0, 1, 1, 0, 1, np.nan, 1, 1], dtype=float)
    ids = segment_events(y, pd.Series([False] * 8))
    assert ids.tolist() == [-1, 0, 0, -1, 1, -1, 2, 2]


def test_segment_events_splits_at_gap():
    y = pd.Series([1, 1, 1, 1], dtype=float)
    ids = segment_events(y, pd.Series([False, False, True, False]))
    assert ids.tolist() == [0, 0, 1, 1]


def test_build_labeled_end_to_end_and_test_independent(synthetic_clean):
    labeled, th = build_labeled(synthetic_clean)            # validates the contract internally
    train_rate = labeled.loc[labeled["label_valid"] & labeled["split"].eq("train"), "y_shock"].mean()
    assert 0 < train_rate <= 0.06
    future = synthetic_clean.copy()
    test_rows = future["split"].eq("test")
    future.loc[test_rows, ["open", "high", "low", "close"]] *= 3.0
    _, th2 = build_labeled(future)
    assert th.tau_m == pytest.approx(th2.tau_m)              # thresholds never see Test


def test_build_event_table_columns(synthetic_labeled):
    events = build_event_table(synthetic_labeled)
    assert len(events) == synthetic_labeled["shock_event_id"].max() + 1
    assert {"shock_event_id", "start_idx", "end_idx", "peak_idx", "n_bars", "direction"} <= set(events.columns)
    assert (events["peak_idx"] > events["start_idx"]).all()


def test_label_sensitivity_never_touches_test(synthetic_clean):
    table = run_label_sensitivity(synthetic_clean, horizons=(2, 4), magnitude_quantiles=(0.95,), efficiency_thresholds=(0.5,))
    assert len(table) == 2
    assert not any("test" in c for c in table.columns)
