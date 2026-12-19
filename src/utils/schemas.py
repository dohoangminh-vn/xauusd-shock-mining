"""Executable data contracts between pipeline stages (shared, implemented).

Each stage MUST call the matching ``validate_*`` function before writing its output, and
the next stage calls it again after reading. A ``DataContractError`` lists every violation
at once so the owner can fix them in one pass. Human-readable version:
``docs/data_contracts.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import GAP_THRESHOLD_MINUTES, SESSION_NAMES, SPLIT_NAMES


class DataContractError(ValueError):
    """Raised when a dataframe violates a stage contract."""


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: str                     # "datetime_utc" | "float" | "int" | "bool" | "category"
    nullable: bool = False
    allowed: Optional[Sequence[str]] = None
    description: str = ""


CLEAN_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("timestamp_utc", "datetime_utc", description="Bar open time (left label), UTC"),
    ColumnSpec("open", "float"),
    ColumnSpec("high", "float"),
    ColumnSpec("low", "float"),
    ColumnSpec("close", "float"),
    ColumnSpec("volume", "float", description="Tick volume (sum of M1 tick counts)"),
    ColumnSpec("prev_gap_min", "float", nullable=True, description="Minutes since previous bar; NaN on row 0"),
    ColumnSpec("is_gap_boundary", "bool", description="prev_gap_min >= GAP_THRESHOLD_MINUTES or row 0"),
    ColumnSpec("is_weekend_open", "bool", description="First bar after a >= 24h break"),
    ColumnSpec("session", "category", allowed=SESSION_NAMES),
    ColumnSpec("split", "category", allowed=SPLIT_NAMES),
)

LABEL_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("atr_causal", "float", nullable=True, description="ATR_N(t) from bars <= t"),
    ColumnSpec("fwd_magnitude", "float", nullable=True, description="M_{t,H}"),
    ColumnSpec("fwd_efficiency", "float", nullable=True, description="E_{t,H} in [0, 1]"),
    ColumnSpec("label_valid", "bool"),
    ColumnSpec("y_shock", "float", nullable=True, description="1.0 / 0.0, NaN iff not label_valid"),
    ColumnSpec("shock_event_id", "int", description="-1 if not a shock bar, else event id >= 0"),
)
LABELED_COLUMNS: tuple[ColumnSpec, ...] = CLEAN_COLUMNS + LABEL_COLUMNS

FEATURE_ID_COLUMNS: tuple[str, ...] = (
    "timestamp_utc", "session", "split", "is_gap_boundary",
    "label_valid", "y_shock", "shock_event_id",
)


# ---------------------------------------------------------------------------
# Generic checks
# ---------------------------------------------------------------------------
def _check_columns(df: pd.DataFrame, specs: Iterable[ColumnSpec]) -> List[str]:
    errors: List[str] = []
    for spec in specs:
        if spec.name not in df.columns:
            errors.append(f"missing column '{spec.name}'")
            continue
        col = df[spec.name]
        if not spec.nullable and col.isna().any():
            errors.append(f"'{spec.name}' has {int(col.isna().sum())} nulls but is not nullable")
        if spec.kind == "datetime_utc":
            if not pd.api.types.is_datetime64_any_dtype(col) or getattr(col.dt, "tz", None) is None:
                errors.append(f"'{spec.name}' must be tz-aware datetime (UTC)")
            elif str(col.dt.tz) != "UTC":
                errors.append(f"'{spec.name}' timezone is {col.dt.tz}, expected UTC")
        elif spec.kind == "float" and not pd.api.types.is_numeric_dtype(col):
            errors.append(f"'{spec.name}' must be numeric")
        elif spec.kind == "int" and not pd.api.types.is_integer_dtype(col):
            errors.append(f"'{spec.name}' must be integer dtype, got {col.dtype}")
        elif spec.kind == "bool" and not pd.api.types.is_bool_dtype(col):
            errors.append(f"'{spec.name}' must be bool dtype, got {col.dtype}")
        if spec.allowed is not None:
            bad = set(col.dropna().astype(str).unique()) - set(spec.allowed)
            if bad:
                errors.append(f"'{spec.name}' has unexpected values {sorted(bad)[:5]}")
    return errors


def _raise(stage: str, errors: List[str]) -> None:
    if errors:
        bullet = "\n  - ".join(errors)
        raise DataContractError(f"[{stage}] {len(errors)} contract violation(s):\n  - {bullet}")


# ---------------------------------------------------------------------------
# Stage contracts
# ---------------------------------------------------------------------------
def clean_contract_errors(df: pd.DataFrame) -> List[str]:
    errors = _check_columns(df, CLEAN_COLUMNS)
    if errors:
        return errors
    ts = df["timestamp_utc"]
    if not ts.is_monotonic_increasing or ts.duplicated().any():
        errors.append("timestamp_utc must be strictly increasing and unique")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        errors.append("prices must be > 0")
    if (df["high"] < df[["open", "close"]].max(axis=1)).any():
        errors.append("high < max(open, close) on some rows")
    if (df["low"] > df[["open", "close"]].min(axis=1)).any():
        errors.append("low > min(open, close) on some rows")
    if (df["volume"] < 0).any():
        errors.append("volume must be >= 0")
    expected_boundary = df["prev_gap_min"].isna() | (df["prev_gap_min"] >= GAP_THRESHOLD_MINUTES)
    if not df["is_gap_boundary"].equals(expected_boundary.rename("is_gap_boundary")):
        errors.append("is_gap_boundary must equal (prev_gap_min >= GAP_THRESHOLD_MINUTES) | row 0")
    if (df["is_weekend_open"] & ~df["is_gap_boundary"]).any():
        errors.append("is_weekend_open rows must also be gap boundaries")
    order = df["split"].map({name: i for i, name in enumerate(SPLIT_NAMES)})
    if not order.is_monotonic_increasing:
        errors.append("split must be chronological: all train rows, then val, then test")
    return errors


def labeled_contract_errors(df: pd.DataFrame) -> List[str]:
    errors = clean_contract_errors(df)
    errors += _check_columns(df, LABEL_COLUMNS)
    if errors:
        return errors
    valid = df["label_valid"]
    if df.loc[valid, "y_shock"].isna().any():
        errors.append("y_shock must be non-null where label_valid")
    if df.loc[~valid, "y_shock"].notna().any():
        errors.append("y_shock must be NaN where not label_valid")
    if not df.loc[valid, "y_shock"].isin([0.0, 1.0]).all():
        errors.append("y_shock must be 0/1")
    is_shock = df["y_shock"].eq(1.0)
    if (df.loc[is_shock, "shock_event_id"] < 0).any():
        errors.append("every y_shock == 1 row needs shock_event_id >= 0")
    if (df.loc[~is_shock, "shock_event_id"] != -1).any():
        errors.append("non-shock rows must have shock_event_id == -1")
    eff = df["fwd_efficiency"].dropna()
    if ((eff < -1e-9) | (eff > 1 + 1e-9)).any():
        errors.append("fwd_efficiency must lie in [0, 1]")
    return errors


def features_contract_errors(df: pd.DataFrame, feature_cols: Sequence[str]) -> List[str]:
    errors = [f"missing id/target column '{c}'" for c in FEATURE_ID_COLUMNS if c not in df.columns]
    errors += [f"missing feature column '{c}'" for c in feature_cols if c not in df.columns]
    if errors:
        return errors
    feats = df[list(feature_cols)]
    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(feats[c])]
    if non_numeric:
        errors.append(f"non-numeric features: {non_numeric}")
        return errors
    if np.isinf(feats.to_numpy(dtype=float)).any():
        errors.append("features contain +/-inf (guard every division)")
    usable = df["label_valid"]
    nan_share = feats[usable].isna().mean()
    too_sparse = nan_share[nan_share > 0.05]
    if not too_sparse.empty:
        errors.append(f"> 5% NaN on label_valid rows: {too_sparse.round(3).to_dict()}")
    return errors


def validate_clean(df: pd.DataFrame) -> pd.DataFrame:
    _raise("xauusd_clean", clean_contract_errors(df))
    return df


def validate_labeled(df: pd.DataFrame) -> pd.DataFrame:
    _raise("xauusd_labeled", labeled_contract_errors(df))
    return df


def validate_features(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    _raise("features", features_contract_errors(df, feature_cols))
    return df
