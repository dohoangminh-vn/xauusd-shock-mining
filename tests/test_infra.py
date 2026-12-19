"""Shared infrastructure — these tests must ALWAYS pass."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.evaluation.cv import check_protocol, run_expanding_window_cv, summarize_cv
from src.evaluation.reporting import README_END, README_START, dataframe_to_markdown, update_readme_results
from src.features.registry import FEATURE_REGISTRY, all_feature_names, get_feature_group_map
from src.models.ladder import LADDER, ScoredOutput
from src.utils.io import load_clean, load_labeled, save_table
from src.utils.leakage import LeakageError, assert_causal, scan_source_for_future_access
from src.utils.schemas import DataContractError, validate_clean, validate_labeled
from src.utils.splits import (
    apply_embargo, assign_split, fold_protocol, holdout_protocol, inner_tune_split, split_mask,
)

pytestmark = pytest.mark.infra


# ---------------------------------------------------------------- config
def test_splits_are_ordered_and_disjoint():
    bounds = [pd.Timestamp(v) for name in config.SPLIT_NAMES for v in config.SPLIT_BOUNDS[name]]
    assert bounds == sorted(bounds)
    assert config.TRAIN_END < config.VAL_START < config.VAL_END < config.TEST_START


def test_cv_folds_expand_inside_train_val():
    prev_end = None
    for fold in config.EXPANDING_CV_FOLDS:
        assert fold.train_start == config.TRAIN_START
        assert pd.Timestamp(fold.train_end) < pd.Timestamp(fold.val_start)
        assert pd.Timestamp(fold.val_end) <= pd.Timestamp(config.VAL_END)
        if prev_end is not None:
            assert pd.Timestamp(fold.train_end) > prev_end
        prev_end = pd.Timestamp(fold.train_end)


def test_embargo_covers_longest_label_horizon():
    assert config.EMBARGO_BARS >= max(config.SENSITIVITY_HORIZONS)


def test_metric_file_names_unique():
    assert len(set(config.METRIC_FILES.values())) == len(config.METRIC_FILES)


# ---------------------------------------------------------------- splits
def test_assign_split_boundaries():
    ts = pd.Series(pd.to_datetime(
        ["2020-12-31 23:45", "2021-01-01 00:00", "2023-12-31 23:45", "2024-01-01 00:00",
         "2025-01-01 00:00", "2026-03-01 00:00"], utc=True))
    assert assign_split(ts).tolist() == ["out_of_range", "train", "train", "val", "test", "out_of_range"]


def test_test_split_is_locked(synthetic_clean):
    if config.TEST_UNLOCKED:
        pytest.skip("Test already unlocked")
    with pytest.raises(PermissionError):
        split_mask(synthetic_clean, "test")
    with pytest.raises(PermissionError):
        holdout_protocol(synthetic_clean, "test")


def test_apply_embargo_drops_last_rows():
    mask = pd.Series([True] * 10 + [False] * 5)
    out = apply_embargo(mask, 3)
    assert out.sum() == 7 and not out.iloc[7:10].any()


def test_inner_tune_split_is_chronological():
    mask = pd.Series([True] * 100)
    fit, tune = inner_tune_split(mask, tune_fraction=0.2, embargo_bars=5)
    assert tune.sum() == 20 and fit.sum() == 75
    assert np.flatnonzero(fit).max() < np.flatnonzero(tune).min()


def test_fold_protocols_valid_on_synthetic(synthetic_clean):
    for fold in config.EXPANDING_CV_FOLDS:
        masks = fold_protocol(synthetic_clean, fold)
        check_protocol(synthetic_clean, masks)
        assert masks.fit.any() and masks.tune.any() and masks.evaluate.any()


# ---------------------------------------------------------------- schemas & io
def test_synthetic_frames_satisfy_contracts(synthetic_clean, synthetic_labeled):
    validate_clean(synthetic_clean)
    validate_labeled(synthetic_labeled)


def test_contract_reports_ohlc_violation(synthetic_clean):
    synthetic_clean.loc[5, "high"] = synthetic_clean.loc[5, "low"] * 0.5
    with pytest.raises(DataContractError, match="high < max"):
        validate_clean(synthetic_clean)


def test_contract_reports_label_on_invalid_row(synthetic_labeled):
    row = synthetic_labeled.index[~synthetic_labeled["label_valid"]][0]
    synthetic_labeled.loc[row, "y_shock"] = 0.0
    with pytest.raises(DataContractError, match="NaN where not label_valid"):
        validate_labeled(synthetic_labeled)


def test_csv_round_trip_keeps_contract(tmp_path, synthetic_clean, synthetic_labeled):
    save_table(synthetic_clean, tmp_path / "c.csv")
    save_table(synthetic_labeled, tmp_path / "l.csv")
    validate_clean(load_clean(tmp_path / "c.csv"))
    validate_labeled(load_labeled(tmp_path / "l.csv"))


# ---------------------------------------------------------------- leakage guards
def test_assert_causal_accepts_rolling_and_rejects_future_shift(synthetic_clean):
    df = synthetic_clean.head(500)
    assert_causal(lambda d: d["close"].rolling(10).mean(), df, cutoff=300)
    with pytest.raises(LeakageError):
        assert_causal(lambda d: d["close"].shift(-1), df, cutoff=300)


def test_scan_source_flags_negative_shift(tmp_path):
    from src.config import PROJECT_ROOT

    bad = PROJECT_ROOT / "src" / "_tmp_leak_probe.py"
    bad.write_text("x = df['close'].shift(-2)\n")
    try:
        hits = scan_source_for_future_access([bad])
        assert len(hits) == 1
    finally:
        bad.unlink()


def test_src_has_no_leakage_patterns():
    hits = scan_source_for_future_access()
    assert hits.empty, hits.to_string()


# ---------------------------------------------------------------- registries
def test_feature_registry_shape():
    groups = get_feature_group_map()
    assert tuple(groups) == config.FEATURE_GROUP_NAMES
    assert all(groups.values())
    names = all_feature_names()
    assert 16 <= len(names) <= 20 and len(set(names)) == len(names)
    assert set(config.RULE_BASELINE_CANDIDATES) <= set(names)
    assert {s.group for s in FEATURE_REGISTRY} == set(config.FEATURE_GROUP_NAMES)


def test_ladder_registry():
    keys = [s.key for s in LADDER]
    assert len(keys) == len(set(keys))
    assert {s.level for s in LADDER} == {0, 1, 2, 3, 4}


# ---------------------------------------------------------------- cv runner & reporting
def test_cv_runner_with_dummy_model(synthetic_labeled):
    rng = np.random.default_rng(0)

    def fit_predict(df, masks):
        n = int(masks.evaluate.sum())
        return ScoredOutput(scores=rng.random(n), threshold=0.5, alerts=np.zeros(n, dtype=int))

    def evaluate(df_eval, out):
        return {"mean_score": float(np.mean(out.scores)), "pos_rate": float(df_eval["y_shock"].mean())}

    table = run_expanding_window_cv(synthetic_labeled, fit_predict, evaluate)
    assert table["fold"].tolist() == [f.name for f in config.EXPANDING_CV_FOLDS]
    summary = summarize_cv(table)
    assert "mean_score_fmt" in summary.columns and "±" in summary.loc[0, "mean_score_fmt"]


def test_markdown_and_readme_update(tmp_path):
    md = dataframe_to_markdown(pd.DataFrame({"model": ["a"], "pr_auc": [0.12345]}))
    assert "0.123" in md
    readme = tmp_path / "README.md"
    readme.write_text(f"head\n{README_START}\nold\n{README_END}\ntail\n")
    update_readme_results(md, readme)
    text = readme.read_text()
    assert "old" not in text and "0.123" in text and text.endswith("tail\n")
