"""TV2 acceptance tests — morphology clustering & anomaly baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.labeling.events import build_event_table
from src.unsupervised.anomaly import fit_score_anomaly_baselines
from src.unsupervised.clustering import scan_cluster_models
from src.unsupervised.morphology import MORPHOLOGY_COLUMNS, extract_event_morphology

pytestmark = pytest.mark.tv2


def test_extract_event_morphology_shape(synthetic_labeled):
    events = build_event_table(synthetic_labeled)
    morph = extract_event_morphology(synthetic_labeled, events)
    assert len(morph) == len(events)
    assert set(MORPHOLOGY_COLUMNS) <= set(morph.columns)
    assert np.isfinite(morph[list(MORPHOLOGY_COLUMNS)].to_numpy(dtype=float)).all()


def test_scan_cluster_models_table():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [6, 6], [0, 6]])
    X = pd.DataFrame(np.vstack([c + rng.normal(scale=0.5, size=(80, 2)) for c in centers]), columns=["a", "b"])
    table = scan_cluster_models(X, k_range=(2, 3, 4), methods=("kmeans",))
    assert {"method", "k", "silhouette", "davies_bouldin"} <= set(table.columns)
    assert table.loc[table["silhouette"].idxmax(), "k"] == 3


def test_anomaly_scores_rank_outlier_highest():
    rng = np.random.default_rng(0)
    X_train = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    X_eval = pd.DataFrame(rng.normal(size=(50, 4)), columns=list("abcd"))
    X_eval.iloc[17] = [12, -12, 12, -12]
    scores = fit_score_anomaly_baselines(X_train, X_eval)
    assert set(scores) == {"isolation_forest", "lof"}
    for s in scores.values():
        assert len(s) == 50 and int(np.nanargmax(s)) == 17
