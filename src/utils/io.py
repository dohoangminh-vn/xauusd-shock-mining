"""Deterministic readers/writers for every pipeline artifact (shared, implemented).

CSV loses dtypes (tz-aware datetimes, bools, nullable ints). Always read processed files
through ``load_clean`` / ``load_labeled`` / ``load_features`` so that every member gets
identical dtypes.
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.config import (
    CLEAN_M15_PATH,
    FEATURES_M15_PATH,
    LABELED_M15_PATH,
    PROJECT_ROOT,
    RANDOM_SEED,
    RESULTS_METRICS_DIR,
    RESULTS_RUNS_DIR,
)

_BOOL_COLS = ("is_gap_boundary", "is_weekend_open", "label_valid", "is_warmup")


def _restore_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    if "timestamp_utc" in df.columns:
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    for col in _BOOL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().map({"true": True, "false": False}).astype(bool)
    if "shock_event_id" in df.columns:
        df["shock_event_id"] = df["shock_event_id"].astype("int64")
    if "y_shock" in df.columns:
        df["y_shock"] = df["y_shock"].astype("float64")
    return df


def save_table(df: pd.DataFrame, path: Path) -> Path:
    """Write CSV (or Parquet if the suffix is .parquet), creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path


def load_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run the upstream stage first (see README §6)")
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return _restore_dtypes(df)


def load_clean(path: Path = CLEAN_M15_PATH) -> pd.DataFrame:
    return load_table(path)


def load_labeled(path: Path = LABELED_M15_PATH) -> pd.DataFrame:
    return load_table(path)


def load_features(path: Path = FEATURES_M15_PATH) -> pd.DataFrame:
    return load_table(path)


def save_json(obj: Any, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_metrics(df: pd.DataFrame, filename: str, output_dir: Path = RESULTS_METRICS_DIR) -> Path:
    """Persist a results table to results/metrics/<filename> (use names from config.METRIC_FILES)."""
    return save_table(df, Path(output_dir) / filename)


def _git_revision() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def write_run_metadata(stage: str, extra: Optional[Dict[str, Any]] = None) -> Path:
    """Record git revision, seed, library versions and timing for a pipeline stage run."""
    import numpy
    import sklearn

    meta = {
        "stage": stage,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_revision": _git_revision(),
        "random_seed": RANDOM_SEED,
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": numpy.__version__,
        "sklearn": sklearn.__version__,
        **(extra or {}),
    }
    return save_json(meta, RESULTS_RUNS_DIR / f"{stage}.json")
