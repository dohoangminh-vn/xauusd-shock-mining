"""Stage 2B orchestrator (wiring implemented): morphology clustering + Level-1 anomaly scores.

Requires ``xauusd_labeled.csv``, ``shock_events.csv`` and ``features.csv`` (anomaly part).
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    ANOMALY_SCORES_PATH,
    EVENT_CLUSTERS_PATH,
    METRIC_FILES,
    SHOCK_EVENTS_PATH,
)
from src.features.registry import selected_or_all_features
from src.unsupervised.anomaly import fit_score_anomaly_baselines
from src.unsupervised.clustering import assign_clusters, fit_final_clustering, profile_clusters, scan_cluster_models
from src.unsupervised.morphology import MORPHOLOGY_COLUMNS, extract_event_morphology
from src.utils.io import load_features, load_labeled, load_table, save_metrics, save_table, write_run_metadata

FINAL_K: int | None = None          # TODO(TV2): set after reading cluster_model_selection.csv
FINAL_METHOD: str = "kmeans"


def run_unsupervised() -> None:
    labeled = load_labeled()
    events = load_table(SHOCK_EVENTS_PATH)
    morph = extract_event_morphology(labeled, events)
    train_morph = morph[morph["split"] == "train"]
    X_train = train_morph[list(MORPHOLOGY_COLUMNS)]
    save_metrics(scan_cluster_models(X_train), METRIC_FILES["cluster_selection"])

    if FINAL_K is None:
        print("[unsupervised] Set FINAL_K in src/unsupervised/pipeline.py after reviewing the scan, then rerun.")
    else:
        scaler, model = fit_final_clustering(X_train, FINAL_K, FINAL_METHOD)
        morph["cluster"] = assign_clusters(scaler, model, morph[list(MORPHOLOGY_COLUMNS)]).to_numpy()
        save_table(morph, EVENT_CLUSTERS_PATH)
        save_metrics(profile_clusters(morph[morph["split"] == "train"], morph.loc[morph["split"] == "train", "cluster"]),
                     METRIC_FILES["cluster_profiles"])

    feats = load_features()
    cols = selected_or_all_features()
    train = feats["split"].eq("train")
    scores = fit_score_anomaly_baselines(feats.loc[train, cols], feats[cols])
    out = pd.DataFrame({"timestamp_utc": feats["timestamp_utc"], "split": feats["split"], **scores})
    save_table(out, ANOMALY_SCORES_PATH)
    write_run_metadata("unsupervised", {"final_k": FINAL_K, "method": FINAL_METHOD})
