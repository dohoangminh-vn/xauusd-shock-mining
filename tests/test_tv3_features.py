"""TV3 acceptance tests — causal, scale-invariant features, selection, rule baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.pipeline import build_feature_frame
from src.features.price_action import build_price_action_features
from src.features.registry import get_feature_group_map
from src.features.rule_baseline import rule_scores, tune_rule_baseline
from src.features.selection import select_features_on_train
from src.features.temporal import build_temporal_features
from src.features.volatility import build_volatility_features
from src.features.volume import build_volume_features, fit_volume_tod_profile
from src.utils.leakage import assert_causal

pytestmark = pytest.mark.tv3

GROUPS = get_feature_group_map()


@pytest.fixture
def frame(synthetic_clean):
    return synthetic_clean.head(3000).reset_index(drop=True)


def _builders(df):
    profile = fit_volume_tod_profile(df, df["split"].eq("train"))
    return {
        "volatility_multiscale": build_volatility_features,
        "price_action_momentum": build_price_action_features,
        "tick_volume_dynamics": lambda d: build_volume_features(d, profile),
        "temporal_session_context": build_temporal_features,
    }


@pytest.mark.parametrize("group", list(GROUPS))
def test_builder_columns_match_registry(frame, group):
    out = _builders(frame)[group](frame)
    assert list(out.columns) == GROUPS[group]
    assert out.index.equals(frame.index)


@pytest.mark.parametrize("group", list(GROUPS))
def test_builder_is_causal(frame, group):
    assert_causal(_builders(frame)[group], frame, cutoff=2000)


@pytest.mark.parametrize("group", list(GROUPS))
def test_builder_is_scale_invariant(frame, group):
    build = _builders(frame)[group]
    scaled = frame.copy()
    scaled[["open", "high", "low", "close"]] *= 10.0
    pd.testing.assert_frame_equal(build(frame), build(scaled), check_exact=False, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("group", list(GROUPS))
def test_builder_has_no_inf(frame, group):
    out = _builders(frame)[group](frame)
    assert not np.isinf(out.to_numpy(dtype=float)).any()


def test_volume_tod_profile_uses_fit_rows_only(frame):
    fit = frame["split"].eq("train")
    a = fit_volume_tod_profile(frame, fit)
    changed = frame.copy()
    changed.loc[~fit, "volume"] *= 50
    pd.testing.assert_series_equal(a, fit_volume_tod_profile(changed, fit))
    assert (a > 0).all()


def test_select_features_drops_duplicate_column():
    rng = np.random.default_rng(0)
    a = rng.normal(size=3000)
    X = pd.DataFrame({"a": a, "a_copy": 2 * a + rng.normal(scale=1e-3, size=3000), "c": rng.normal(size=3000)})
    y = pd.Series((a + rng.normal(scale=0.5, size=3000) > 1.5).astype(int))
    selected, report = select_features_on_train(X, y)
    assert len({"a", "a_copy"} & set(selected)) == 1
    assert set(report["feature"]) == {"a", "a_copy", "c"}
    assert selected == select_features_on_train(X, y)[0]           # deterministic


def test_rule_baseline_finds_planted_threshold():
    rng = np.random.default_rng(0)
    x = rng.gamma(2.0, size=5000)
    df = pd.DataFrame({"range_atr": x, "abs_ret_z": rng.random(5000), "y_shock": (x > 5.0).astype(float),
                       "label_valid": True})
    rule = tune_rule_baseline(df, pd.Series(True, index=df.index))
    assert rule.feature == "range_atr" and rule.tuned_fbeta > 0.95
    np.testing.assert_allclose(rule_scores(df, rule), x)


def test_build_feature_frame_end_to_end(synthetic_labeled):
    feats = build_feature_frame(synthetic_labeled)       # validates the contract internally
    assert len(feats) == len(synthetic_labeled)
