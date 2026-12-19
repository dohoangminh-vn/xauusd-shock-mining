"""Leakage guards used by unit tests and the Day-7 audit (shared, implemented)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT


class LeakageError(AssertionError):
    """A transform output at time t changed when only data after t was modified."""


def assert_causal(
    transform: Callable[[pd.DataFrame], pd.DataFrame | pd.Series],
    df: pd.DataFrame,
    cutoff: int,
    perturb_cols: Sequence[str] = ("open", "high", "low", "close", "volume"),
    seed: int = 0,
    atol: float = 1e-9,
) -> None:
    """Fail if outputs at rows ``<= cutoff`` depend on rows ``> cutoff``.

    The future rows (``cutoff + 1 ..``) of ``perturb_cols`` are multiplied by random
    factors (OHLC stay internally consistent); the transform is recomputed and outputs
    at rows ``0..cutoff`` must be identical.
    """
    if not 0 < cutoff < len(df) - 1:
        raise ValueError("cutoff must leave rows on both sides")
    base = transform(df.copy())
    rng = np.random.default_rng(seed)
    future = df.copy()
    pos = np.arange(len(df)) > cutoff
    price_cols = [c for c in ("open", "high", "low", "close") if c in perturb_cols]
    if price_cols:
        factor = rng.uniform(0.7, 1.3, size=pos.sum())
        for col in price_cols:
            future.loc[pos, col] = future.loc[pos, col].to_numpy() * factor
    for col in perturb_cols:
        if col not in price_cols and col in future.columns:
            future.loc[pos, col] = future.loc[pos, col].to_numpy() * rng.uniform(0.2, 5.0, size=pos.sum())
    perturbed = transform(future)

    a = _as_frame(base).iloc[: cutoff + 1]
    b = _as_frame(perturbed).iloc[: cutoff + 1]
    bad: List[str] = []
    for col in a.columns:
        x, y = a[col].to_numpy(dtype=float), b[col].to_numpy(dtype=float)
        same = np.isclose(x, y, atol=atol, equal_nan=True)
        if not same.all():
            bad.append(f"{col} (first diff at row {int(np.argmin(same))})")
    if bad:
        raise LeakageError("non-causal outputs: " + ", ".join(bad))


def _as_frame(obj: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if isinstance(obj, pd.Series):
        return obj.to_frame(obj.name or "value")
    return obj.select_dtypes(include=[np.number, "bool"]).astype(float)


_FUTURE_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\.shift\(\s*-\s*\d", "shift with negative lag (looks into the future)"),
    (r"center\s*=\s*True", "centered rolling window uses future bars"),
    (r"bfill\(|fillna\([^)]*method\s*=\s*['\"]bfill", "backward fill pulls future values"),
    (r"train_test_split|KFold\(|shuffle\s*=\s*True", "random split / shuffled CV"),
)


def scan_source_for_future_access(
    paths: Optional[Iterable[Path]] = None,
    allow_files: Sequence[str] = ("src/labeling/forward.py", "src/utils/leakage.py"),
) -> pd.DataFrame:
    """Grep project sources for leakage-prone patterns (Day-7 audit helper).

    ``src/labeling/forward.py`` is allowed to look ahead: it builds the TARGET.
    Every remaining hit must be justified in docs/research_log.md.
    """
    if paths is None:
        paths = sorted((PROJECT_ROOT / "src").rglob("*.py"))
    rows = []
    for path in paths:
        rel = Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
        if rel in allow_files:
            continue
        for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for pattern, why in _FUTURE_PATTERNS:
                if re.search(pattern, line):
                    rows.append({"file": rel, "line": lineno, "issue": why, "code": line.strip()})
    return pd.DataFrame(rows, columns=["file", "line", "issue", "code"])
