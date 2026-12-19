"""Leave-one-group-out ablation (RQ3). Owner: TV4 — Hoàng Tuấn Anh (24022249)."""

from __future__ import annotations

from typing import Callable, Dict, List

import pandas as pd


def run_ablation_study(
    evaluate_feature_set: Callable[[List[str]], Dict[str, float]],
    group_map: Dict[str, List[str]],
    selected: List[str],
    metrics: tuple[str, ...] = ("candle_pr_auc", "candle_f_beta", "event_event_recall"),
) -> pd.DataFrame:
    """Rows: ``config`` in ['full', 'drop_<group>' for each group] (only features in ``selected``),
    ``n_features``, each metric, and ``delta_<metric>`` = value - full value.

    ``evaluate_feature_set(cols)`` runs the chosen best model through CV with those columns and
    returns mean metrics. Output: ``METRIC_FILES['ablation']``.
    Acceptance: ``tests/test_tv4_evaluation.py::test_ablation_rows_and_deltas``.
    """
    configs=[("full",list(selected))]
    configs.extend((f"drop_{group}",[f for f in selected if f not in cols]) for group,cols in group_map.items())
    results=[]
    for name,cols in configs:
        metrics=evaluate_feature_set(cols)
        results.append({"config":name,"n_features":len(cols),**{m:metrics.get(m,float("nan")) for m in metrics}})
    base=results[0]
    for row in results:
        for metric in metrics:
            row[f"delta_{metric}"]=row.get(metric,float("nan"))-base.get(metric,float("nan"))
    return pd.DataFrame(results)
