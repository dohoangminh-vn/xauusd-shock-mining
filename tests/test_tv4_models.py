"""TV4 acceptance tests — models, imbalance, calibration, thresholds, post-processing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.calibration import apply_calibrator, fit_calibrator
from src.models.imbalance import build_model, positive_weight
from src.models.interpretable import extract_tree_rules
from src.models.postprocess import cooldown_filter, dual_threshold_alerts
from src.models.threshold import tune_threshold_fbeta

pytestmark = pytest.mark.tv4


def _toy(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["f1", "f2", "f3", "f4"])
    X.iloc[::97, 2] = np.nan
    y = ((X["f1"] + 0.5 * X["f2"] + rng.normal(scale=0.5, size=n)) > 2.2).astype(int).to_numpy()
    return X, y


def test_positive_weight():
    assert positive_weight(np.array([0, 0, 0, 1])) == pytest.approx(3.0)


@pytest.mark.parametrize("family", ["decision_tree", "logistic_regression", "random_forest", "lightgbm"])
@pytest.mark.parametrize("strategy", ["none", "cost_sensitive", "undersample", "smote"])
def test_build_model_strategies(family, strategy):
    if family == "lightgbm":
        pytest.importorskip("lightgbm")
    if strategy in ("undersample", "smote"):
        pytest.importorskip("imblearn")
    X, y = _toy()
    params = {"decision_tree": {"max_depth": 3}, "random_forest": {"n_estimators": 20}}.get(family, {})
    model = build_model(family, params, strategy, y)
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),) and np.all((proba >= 0) & (proba <= 1))


def test_tune_threshold_fbeta_worked_example():
    theta, best = tune_threshold_fbeta(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]), beta=2.0)
    assert theta == pytest.approx(0.35)
    assert best == pytest.approx((5 * (2 / 3) * 1) / (4 * (2 / 3) + 1))


@pytest.mark.parametrize("method", ["none", "sigmoid", "isotonic"])
def test_calibration_outputs_probabilities(method):
    rng = np.random.default_rng(0)
    s = rng.normal(size=1000)
    y = (s + rng.normal(size=1000) > 1).astype(int)
    p = apply_calibrator(fit_calibrator(s, y, method), np.sort(s))
    if method != "none":
        assert np.all((p >= 0) & (p <= 1)) and np.all(np.diff(p) >= -1e-12)


def test_cooldown_filter_worked_example():
    assert cooldown_filter(np.array([1, 1, 1, 0, 0, 0, 1]), 4).tolist() == [1, 0, 0, 0, 0, 0, 1]


def test_cooldown_filter_resets_on_gap():
    reset = np.array([False, False, True, False])
    assert cooldown_filter(np.array([1, 1, 1, 1]), 4, reset=reset).tolist() == [1, 0, 1, 0]


def test_dual_threshold_alerts_worked_example():
    out = dual_threshold_alerts(np.array([0.9, 0.6, 0.6, 0.4, 0.6, 0.2]), 0.8, 0.5)
    assert out.tolist() == [1, 1, 1, 0, 0, 0]


def test_extract_tree_rules_mentions_features():
    X, y = _toy()
    model = build_model("decision_tree", {"max_depth": 3}, "cost_sensitive", y).fit(X, y)
    rules = extract_tree_rules(model, list(X.columns))
    assert {"rule", "n_samples", "positive_rate", "lift"} <= set(rules.columns)
    assert rules["rule"].str.contains("f1").any()
