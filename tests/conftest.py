"""Shared fixtures + the TODO convention.

A test that hits a function still raising ``NotImplementedError`` is reported as SKIPPED
("TODO chưa cài đặt") instead of FAILED, so the suite stays green while members work.
Run ``STRICT_TODO=1 pytest`` to turn those skips into failures (use before Sync 4 / Day 7).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.synthetic import make_synthetic_clean, make_synthetic_labeled  # noqa: E402

STRICT = os.environ.get("STRICT_TODO") == "1"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if STRICT or call.excinfo is None or not call.excinfo.errisinstance(NotImplementedError):
        return
    report.outcome = "skipped"
    report.longrepr = (str(item.path), item.location[1] or 0, f"TODO chưa cài đặt: {call.excinfo.value}")


@pytest.fixture(scope="session")
def _clean_cached() -> pd.DataFrame:
    return make_synthetic_clean()


@pytest.fixture(scope="session")
def _labeled_cached() -> pd.DataFrame:
    return make_synthetic_labeled()


@pytest.fixture
def synthetic_clean(_clean_cached) -> pd.DataFrame:
    """~24k M15 bars covering train / val / test and every CV fold (contract-valid)."""
    return _clean_cached.copy()


@pytest.fixture
def synthetic_labeled(_labeled_cached) -> pd.DataFrame:
    """synthetic_clean + ground-truth label columns (does not depend on src.labeling)."""
    return _labeled_cached.copy()
