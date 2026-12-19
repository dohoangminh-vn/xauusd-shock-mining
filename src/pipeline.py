"""Single entry point for every stage.

Usage
-----
    python -m src.pipeline data          # TV1  raw CSV -> xauusd_clean.csv
    python -m src.pipeline label         # TV2  -> xauusd_labeled.csv, shock_events.csv, label_thresholds.json
    python -m src.pipeline features      # TV3  -> features.csv, selected_features.json
    python -m src.pipeline unsupervised  # TV2  -> cluster tables, anomaly_scores.csv
    python -m src.pipeline models        # TV4  -> cv_expanding_window_results.csv
    python -m src.pipeline final-test    # TV4  one-shot Test (requires TEST_UNLOCKED)
    python -m src.pipeline all           # data -> label -> features -> unsupervised -> models
    python -m src.pipeline audit         # leakage-pattern scan of src/ (Day-7 checklist)
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Callable, Dict

from src.config import RANDOM_SEED, set_global_seed


def _data() -> None:
    from src.data.pipeline import run_data_prep
    run_data_prep()


def _label() -> None:
    from src.labeling.pipeline import run_labeling
    run_labeling()


def _features() -> None:
    from src.features.pipeline import run_feature_pipeline
    run_feature_pipeline()


def _unsupervised() -> None:
    from src.unsupervised.pipeline import run_unsupervised
    run_unsupervised()


def _models() -> None:
    from src.models.train import run_model_selection
    run_model_selection()


def _final_test() -> None:
    from src.evaluation.final import run_final_test
    print(run_final_test())


def _audit() -> None:
    from src.utils.leakage import scan_source_for_future_access
    hits = scan_source_for_future_access()
    if hits.empty:
        print("[audit] no leakage-prone patterns found in src/")
    else:
        print(hits.to_string(index=False))
        sys.exit(1)


STAGES: Dict[str, Callable[[], None]] = {
    "data": _data,
    "label": _label,
    "features": _features,
    "unsupervised": _unsupervised,
    "models": _models,
    "final-test": _final_test,
    "audit": _audit,
}
ALL_ORDER = ("data", "label", "features", "unsupervised", "models")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="XAUUSD shock-mining pipeline")
    parser.add_argument("stage", choices=[*STAGES, "all"])
    args = parser.parse_args(argv)
    set_global_seed(RANDOM_SEED)
    for name in ALL_ORDER if args.stage == "all" else (args.stage,):
        t0 = time.perf_counter()
        print(f"[pipeline] >>> {name}")
        try:
            STAGES[name]()
        except NotImplementedError as exc:
            print(f"[pipeline] stage '{name}' is blocked by an unimplemented function: {exc}", file=sys.stderr)
            return 2
        except (FileNotFoundError, PermissionError, FileExistsError) as exc:
            print(f"[pipeline] stage '{name}' cannot run: {exc}", file=sys.stderr)
            return 1
        print(f"[pipeline] <<< {name} ({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
