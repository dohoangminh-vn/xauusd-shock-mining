"""TV4 acceptance tests — candle/event metrics, ablation, slices."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.ablation import run_ablation_study
from src.evaluation.candle import compute_candle_metrics
from src.evaluation.event import alert_episodes, compute_event_metrics
from src.evaluation.slices import onset_mask

pytestmark = pytest.mark.tv4


def test_candle_metrics_perfect_classifier():
    m = compute_candle_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1]))
    assert m["pr_auc"] == pytest.approx(1.0) and m["f_beta"] == pytest.approx(1.0)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 0, 2, 0)
    assert m["brier"] == pytest.approx(np.mean([0.01, 0.04, 0.04, 0.01]))


def test_candle_metrics_single_class_does_not_crash():
    m = compute_candle_metrics(np.zeros(5, dtype=int), np.linspace(0, 1, 5), np.zeros(5, dtype=int))
    assert np.isnan(m["pr_auc"]) and np.isnan(m["roc_auc"])


def test_candle_metrics_brier_nan_for_raw_scores():
    m = compute_candle_metrics(np.array([0, 1]), np.array([-3.0, 5.0]), np.array([0, 1]))
    assert np.isnan(m["brier"])


def test_alert_episodes_example():
    ep = alert_episodes(np.array([0, 1, 1, 0, 1]))
    assert list(map(tuple, ep[["start_idx", "end_idx"]].to_numpy())) == [(1, 2), (4, 4)]


def test_event_metrics_worked_example():
    ts = pd.Series(pd.date_range("2024-01-01", periods=20, freq=pd.Timedelta(days=14) / 19, tz="UTC"))
    events = pd.DataFrame({"start_idx": [3, 12], "end_idx": [5, 13], "peak_idx": [7, 15]})
    alerts = np.zeros(20, dtype=int)
    alerts[[2, 8, 9, 18]] = 1
    m = compute_event_metrics(alerts, events, ts, tolerance_bars=2)
    assert m["event_recall"] == pytest.approx(0.5)
    assert (m["n_alert_episodes"], m["n_false_episodes"]) == (3, 2)
    assert m["false_alarms_per_week"] == pytest.approx(1.0)
    assert m["median_lead_bars"] == pytest.approx(5)


def test_ablation_rows_and_deltas():
    groups = {"g1": ["a", "b"], "g2": ["c"], "g3": ["d"], "g4": ["e"]}

    def evaluate(cols):
        return {"candle_pr_auc": len(cols) / 10, "candle_f_beta": 0.5, "event_event_recall": 0.5}

    table = run_ablation_study(evaluate, groups, selected=["a", "b", "c", "d", "e"])
    assert table["config"].tolist() == ["full", "drop_g1", "drop_g2", "drop_g3", "drop_g4"]
    row = table.set_index("config").loc["drop_g1"]
    assert row["n_features"] == 3 and row["delta_candle_pr_auc"] == pytest.approx(-0.2)


def test_onset_mask_example():
    df = pd.DataFrame({"range_atr": [1, 1, 1, 1, 3, 3, 1, 1, 1, 1, 2.5]})
    assert np.flatnonzero(onset_mask(df, 2.0, 4)).tolist() == [4, 10]
