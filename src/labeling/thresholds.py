"""Fit (tau_M, tau_E) on Train only and apply them everywhere. Owner: TV2 — Vũ Thế Anh (24022261)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import pandas as pd
import numpy as np

from src.config import ATR_WINDOW, EFFICIENCY_THRESHOLD, LABEL_HORIZON_BARS, MAGNITUDE_MODE, MAGNITUDE_QUANTILE


@dataclass(frozen=True)
class ShockThresholds:
    """Fitted labeling parameters (saved to ``config.LABEL_THRESHOLDS_PATH``)."""

    horizon: int
    atr_window: int
    magnitude_mode: str
    magnitude_quantile: float
    tau_m: float
    tau_e: float
    fitted_on: str = "train"
    n_fit_rows: int = 0

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def fit_shock_thresholds(
    metrics: pd.DataFrame,
    fit_mask: pd.Series,
    horizon: int = LABEL_HORIZON_BARS,
    atr_window: int = ATR_WINDOW,
    magnitude_mode: str = MAGNITUDE_MODE,
    magnitude_quantile: float = MAGNITUDE_QUANTILE,
    tau_e: float = EFFICIENCY_THRESHOLD,
) -> ShockThresholds:
    """``tau_M`` = ``magnitude_quantile`` of ``fwd_magnitude`` over rows where
    ``fit_mask & label_valid``. ``tau_E`` is a fixed constant.

    ``metrics`` must contain ``fwd_magnitude``, ``label_valid``. Values outside ``fit_mask``
    must have zero influence (test perturbs them).

    Acceptance: ``test_fit_shock_thresholds_uses_only_fit_rows``.
    """
    if not 0 < magnitude_quantile < 1: raise ValueError("magnitude_quantile must be in (0, 1)")
    mask = pd.Series(fit_mask, index=metrics.index).astype(bool) & metrics["label_valid"].astype(bool)
    values = metrics.loc[mask, "fwd_magnitude"]
    values = values[np.isfinite(values.to_numpy(dtype=float))]
    if values.empty: raise ValueError("No valid fit rows available to fit shock thresholds")
    return ShockThresholds(horizon, atr_window, magnitude_mode, magnitude_quantile,
                           float(values.quantile(magnitude_quantile)), float(tau_e), "train", len(values))


def apply_shock_labels(metrics: pd.DataFrame, thresholds: ShockThresholds) -> pd.Series:
    """``y_shock = 1.0 if (M >= tau_M and E >= tau_E) else 0.0`` on valid rows, NaN otherwise.

    Acceptance: ``test_apply_shock_labels_nan_when_invalid``.
    """
    valid = metrics["label_valid"].astype(bool)
    labels = pd.Series(float("nan"), index=metrics.index, dtype="float64")
    labels.loc[valid] = ((metrics.loc[valid, "fwd_magnitude"] >= thresholds.tau_m) &
                         (metrics.loc[valid, "fwd_efficiency"] >= thresholds.tau_e)).astype(float)
    return labels.rename("y_shock")
