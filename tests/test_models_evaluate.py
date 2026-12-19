"""Unit tests for Stage 4 & 5 models, calibration, post-processing, and dual-level evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    compute_candle_metrics,
    compute_event_metrics,
    evaluate_predictions,
    run_ablation_study,
)
from src.models import (
    ProbabilityCalibrator,
    apply_event_postprocessing,
    build_interpretable_models,
    build_nonlinear_models,
    calibrate_and_tune_threshold,
)


def test_candle_and_event_metrics_exact_lead_time_and_false_alarms() -> None:
    # 460 bars = exactly 1 active trading week; 2 true shock events at bars [20..22] and [100..101]
    n = 460
    ev_ids = np.full(n, -1, dtype="int64")
    ev_ids[20:23] = 0
    ev_ids[100:102] = 1

    df_eval = pd.DataFrame(
        {
            "y_shock": (ev_ids >= 0).astype(int),
            "shock_event_id": ev_ids,
            "is_gap_boundary": np.zeros(n, dtype=bool),
            "fwd_magnitude": np.where(ev_ids >= 0, 5.0, 1.0),
            "fwd_peak_offset": np.full(n, 3.0),
        }
    )
    # Alerts: catch event 0 at bar 20 (peak = 20+3=23 -> lead=3 bars=45m), miss event 1,
    # plus 2 separate false alarm episodes at bars 50-51 and 300.
    alerts = np.zeros(n, dtype="int64")
    alerts[20] = 1
    alerts[50:52] = 1
    alerts[300] = 1

    ev = compute_event_metrics(df_eval, alerts)
    assert ev["n_true_events"] == 2
    assert ev["n_detected_events"] == 1
    assert ev["event_recall"] == pytest.approx(0.5)
    assert ev["n_alert_episodes"] == 3
    assert ev["n_false_alarm_episodes"] == 2
    assert ev["active_weeks"] == pytest.approx(1.0)
    assert ev["false_alarms_per_week"] == pytest.approx(2.0)
    assert ev["median_lead_time_bars"] == pytest.approx(3.0)
    assert ev["median_lead_time_min"] == pytest.approx(45.0)

    cm = compute_candle_metrics(df_eval["y_shock"].to_numpy(), alerts.astype(float), threshold=0.5)
    assert cm["tp"] == 1
    assert cm["fp"] == 3
    assert cm["fn"] == 4


def test_event_postprocessing_suppresses_isolated_spike_and_merges_burst() -> None:
    # Isolated 1-bar weak spike at idx 1 (0.48 < high 0.65) -> suppressed
    # Sustained buildup at idx 5,6,7 -> triggers and stays unified across slight dip at idx 7
    # Strong single-bar breakout at idx 10 (0.72 >= 0.65) -> fires immediately (zero lag)
    probs = np.array([0.10, 0.48, 0.10, 0.10, 0.10, 0.50, 0.55, 0.42, 0.10, 0.10, 0.72, 0.10])
    gaps = np.zeros(len(probs), dtype=bool)
    alerts = apply_event_postprocessing(
        probs,
        is_gap_boundary=gaps,
        threshold_high=0.65,
        threshold_confirm=0.45,
        threshold_exit=0.35,
        ema_alpha=0.70,
        cooldown_bars=0,
    )
    assert alerts[1] == 0  # isolated weak spike suppressed
    assert alerts[6] == 1 and alerts[7] == 1  # unified sustained alert episode
    assert alerts[10] == 1  # strong breakout fires immediately with zero lag


def test_calibrators_and_models_fit_predict() -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(300, 6)), columns=[f"f{i}" for i in range(6)])
    y = (X["f0"] + 0.5 * X["f1"] + rng.normal(scale=0.5, size=300) > 1.3).astype(int)

    interp = build_interpretable_models(seed=42)
    for name, mdl in interp.items():
        mdl.fit(X, y)
        p = mdl.predict_proba(X)[:, 1]
        assert p.shape == (300,)
        assert np.all((p >= 0.0) & (p <= 1.0))

    for strat in ("none", "cost_sensitive", "undersample", "smote"):
        nl = build_nonlinear_models(imbalance_strategy=strat, scale_pos_weight=10.0, seed=42)
        for name, mdl in nl.items():
            mdl.fit(X, y)
            p = mdl.predict_proba(X)[:, 1]
            assert p.shape == (300,)

    # Calibration tests
    raw_p = np.clip(1.0 / (1.0 + np.exp(-X["f0"].to_numpy())), 0.01, 0.99)
    for method in ("none", "platt", "isotonic"):
        cal = ProbabilityCalibrator(method=method).fit(raw_p, y.to_numpy())
        p_cal = cal.transform(raw_p)
        assert np.all((p_cal >= 0.0) & (p_cal <= 1.0))

    th, info = calibrate_and_tune_threshold(raw_p, y.to_numpy())
    assert 0.0 <= th <= 1.0
    assert info["val_f2"] >= 0.0


def test_ablation_runner_returns_full_plus_drop_rows() -> None:
    groups = {"g1": ["a", "b"], "g2": ["c"]}
    df_abl = run_ablation_study(groups, lambda cols: {"pr_auc": 0.1 * len(cols), "f2": 0.05 * len(cols)})
    assert len(df_abl) == 3
    assert df_abl.loc[0, "ablation_setting"] == "Full (All 4 Groups)"
    assert df_abl.loc[1, "delta_pr_auc"] == pytest.approx(-0.2)
