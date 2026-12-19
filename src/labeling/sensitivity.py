"""Label sensitivity grid on Train/Val. Owner: TV2 — Vũ Thế Anh (24022261)."""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from src.labeling.atr import causal_atr
from src.labeling.forward import forward_magnitude, forward_efficiency, forward_window_valid
from src.labeling.thresholds import fit_shock_thresholds, apply_shock_labels
from src.labeling.events import segment_events

from src.config import SENSITIVITY_EFFICIENCY_THRESHOLDS, SENSITIVITY_HORIZONS, SENSITIVITY_MAGNITUDE_QUANTILES


def run_label_sensitivity(
    df_clean: pd.DataFrame,
    horizons: Sequence[int] = SENSITIVITY_HORIZONS,
    magnitude_quantiles: Sequence[float] = SENSITIVITY_MAGNITUDE_QUANTILES,
    efficiency_thresholds: Sequence[float] = SENSITIVITY_EFFICIENCY_THRESHOLDS,
) -> pd.DataFrame:
    """For every (H, q, tau_E): fit on Train, apply to Train+Val (never Test). Columns:

    ``horizon, magnitude_quantile, tau_e, tau_m, train_pos_rate, val_pos_rate,
    train_events, val_events, median_event_bars, valid_share``.

    Decision rule to document in research_log.md: choose the combo whose Train positive rate
    falls in ``config.TARGET_POSITIVE_RATE`` and whose Val rate is closest to Train's.
    Output file: ``METRIC_FILES['label_sensitivity']``.
    """
    from src.config import TARGET_POSITIVE_RATE
    data=df_clean.loc[df_clean.split.isin(["train","val"])].reset_index(drop=True)
    rows=[]
    for h in horizons:
        atr=causal_atr(data)
        for q in magnitude_quantiles:
            for te in efficiency_thresholds:
                metrics=pd.DataFrame({"atr_causal":atr,"fwd_magnitude":forward_magnitude(data,atr,h),
                    "fwd_efficiency":forward_efficiency(data,h),"label_valid":forward_window_valid(data,atr,h)})
                th=fit_shock_thresholds(metrics,data.split.eq("train"),horizon=h,magnitude_quantile=q,tau_e=te)
                y=apply_shock_labels(metrics,th)
                event_ids=segment_events(y,data.is_gap_boundary)
                rates={}; counts={}
                for split in ("train","val"):
                    mask=data.split.eq(split)&metrics.label_valid
                    rates[split]=float(y.loc[mask].mean()) if mask.any() else float("nan")
                    counts[split]=int(event_ids.loc[mask & event_ids.ge(0)].nunique())
                event_lengths=event_ids[event_ids.ge(0)].value_counts()
                rows.append({"horizon":h,"magnitude_quantile":q,"tau_e":te,"tau_m":th.tau_m,
                    "train_pos_rate":rates["train"],"val_pos_rate":rates["val"],"train_events":counts["train"],"val_events":counts["val"],
                    "median_event_bars":float(event_lengths.median()) if len(event_lengths) else float("nan"),
                    "valid_share":float(metrics.label_valid.mean()),"within_target_rate":TARGET_POSITIVE_RATE[0] <= rates["train"] <= TARGET_POSITIVE_RATE[1]})
    return pd.DataFrame(rows)
