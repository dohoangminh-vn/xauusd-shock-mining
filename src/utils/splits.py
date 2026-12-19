"""Chronological split and expanding-window fold helpers (shared, implemented).

These helpers are the ONLY sanctioned way to obtain Train / Val / Test / fold masks.
Never slice by row position or use a random (shuffled) split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    EMBARGO_BARS,
    EXPANDING_CV_FOLDS,
    SPLIT_BOUNDS,
    TEST_UNLOCKED,
    TUNE_FRACTION,
    TemporalFold,
)

TS_COL = "timestamp_utc"


def _ts(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _as_utc_series(timestamps: pd.Series | pd.DatetimeIndex) -> pd.Series:
    ts = pd.Series(pd.to_datetime(timestamps))
    if ts.dt.tz is None:
        raise ValueError("timestamps must be timezone-aware (UTC); got naive datetimes")
    return ts.dt.tz_convert("UTC")


def assign_split(timestamps: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Map each UTC timestamp to 'train' | 'val' | 'test' | 'out_of_range'."""
    ts = _as_utc_series(timestamps)
    out = pd.Series("out_of_range", index=ts.index, dtype=object)
    for name, (start, end) in SPLIT_BOUNDS.items():
        out[(ts >= _ts(start)) & (ts <= _ts(end))] = name
    return out


def split_mask(df: pd.DataFrame, name: str, allow_test: bool | None = None) -> pd.Series:
    """Boolean mask for one split, read from the ``split`` column.

    Requesting ``'test'`` raises unless ``config.TEST_UNLOCKED`` is True (or ``allow_test``
    is passed explicitly, e.g. by unit tests on synthetic data).
    """
    if name not in SPLIT_BOUNDS:
        raise ValueError(f"unknown split {name!r}")
    unlocked = TEST_UNLOCKED if allow_test is None else allow_test
    if name == "test" and not unlocked:
        raise PermissionError(
            "Test split is locked. Set TEST_UNLOCKED=True in src/config.py only after the "
            "Day-7 leakage audit (and log it in docs/research_log.md)."
        )
    return df["split"].eq(name)


def window_mask(df: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Mask of rows with ``start <= timestamp_utc <= end``."""
    ts = _as_utc_series(df[TS_COL])
    return pd.Series((ts >= _ts(start)) & (ts <= _ts(end)), index=df.index)


def apply_embargo(train_mask: pd.Series, embargo_bars: int = EMBARGO_BARS) -> pd.Series:
    """Drop the last ``embargo_bars`` True rows of a training mask.

    Forward labels of the final training bars look ``H`` bars ahead, i.e. into the
    evaluation window. Removing them avoids label leakage across the boundary.
    """
    if embargo_bars <= 0:
        return train_mask.copy()
    out = train_mask.copy()
    true_idx = np.flatnonzero(out.to_numpy())
    if len(true_idx):
        out.iloc[true_idx[-embargo_bars:]] = False
    return out


def fold_masks(
    df: pd.DataFrame, fold: TemporalFold, embargo_bars: int = EMBARGO_BARS
) -> Tuple[pd.Series, pd.Series]:
    """Return ``(train_mask, eval_mask)`` for one expanding-window fold (embargo applied)."""
    train = apply_embargo(window_mask(df, fold.train_start, fold.train_end), embargo_bars)
    evaluation = window_mask(df, fold.val_start, fold.val_end)
    return train, evaluation


def iter_folds(
    df: pd.DataFrame,
    folds: Sequence[TemporalFold] = EXPANDING_CV_FOLDS,
    embargo_bars: int = EMBARGO_BARS,
) -> Iterator[Tuple[TemporalFold, pd.Series, pd.Series]]:
    """Yield ``(fold, train_mask, eval_mask)`` for every expanding-window fold."""
    for fold in folds:
        train, evaluation = fold_masks(df, fold, embargo_bars)
        yield fold, train, evaluation


@dataclass(frozen=True)
class ProtocolMasks:
    """Row masks for one fit -> tune -> evaluate run.

    * ``fit``      — rows used to fit scalers, selectors, resamplers and the model.
    * ``tune``     — later rows used ONLY for probability calibration, threshold theta*,
                     cooldown choice (never for fitting the model itself).
    * ``evaluate`` — rows on which metrics are reported. Never used for any choice.
    """

    name: str
    fit: pd.Series
    tune: pd.Series
    evaluate: pd.Series


def inner_tune_split(
    train_mask: pd.Series, tune_fraction: float = TUNE_FRACTION, embargo_bars: int = EMBARGO_BARS
) -> Tuple[pd.Series, pd.Series]:
    """Split a training mask chronologically: first ``1 - tune_fraction`` -> fit (with embargo),
    last ``tune_fraction`` -> tune."""
    idx = np.flatnonzero(train_mask.to_numpy())
    cut = int(len(idx) * (1 - tune_fraction))
    fit = pd.Series(False, index=train_mask.index)
    tune = pd.Series(False, index=train_mask.index)
    fit.iloc[idx[:cut]] = True
    tune.iloc[idx[cut:]] = True
    return apply_embargo(fit, embargo_bars), tune


def fold_protocol(df: pd.DataFrame, fold: TemporalFold, embargo_bars: int = EMBARGO_BARS) -> ProtocolMasks:
    """Expanding-window fold: fit/tune carved from the fold's train window, evaluate on its val window."""
    train, evaluation = fold_masks(df, fold, embargo_bars)
    fit, tune = inner_tune_split(train, embargo_bars=embargo_bars)
    return ProtocolMasks(fold.name, fit, tune, evaluation)


def holdout_protocol(df: pd.DataFrame, stage: str, embargo_bars: int = EMBARGO_BARS) -> ProtocolMasks:
    """The two hold-out protocols.

    * ``stage='val'``  -> fit/tune inside Train, evaluate on Val (model selection report).
    * ``stage='test'`` -> fit on Train, tune on Val, evaluate on Test (one shot; needs TEST_UNLOCKED).
      The model is NOT refit on Train+Val so that calibration / theta* stay out-of-sample.
    """
    if stage == "val":
        fit, tune = inner_tune_split(split_mask(df, "train"), embargo_bars=embargo_bars)
        return ProtocolMasks("holdout_val", fit, tune, split_mask(df, "val"))
    if stage == "test":
        test = split_mask(df, "test")
        return ProtocolMasks(
            "holdout_test",
            apply_embargo(split_mask(df, "train"), embargo_bars),
            apply_embargo(split_mask(df, "val"), embargo_bars),
            test,
        )
    raise ValueError("stage must be 'val' or 'test'")
