"""Download and extract the XAUUSD Kaggle dataset into data/raw/.

Usage:
    python scripts/download_data.py

Prerequisites:
    Configure Kaggle API credentials at ~/.kaggle/kaggle.json
    (or set KAGGLE_USERNAME and KAGGLE_KEY environment variables).
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_RAW_DIR, KAGGLE_DATASET, RAW_M1_FILENAME, RAW_M15_FILENAME


def main() -> int:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    m1_path = DATA_RAW_DIR / RAW_M1_FILENAME
    m15_path = DATA_RAW_DIR / RAW_M15_FILENAME

    if m1_path.exists() or m15_path.exists():
        found = m1_path if m1_path.exists() else m15_path
        print(f"[OK] Raw dataset already present: {found}")
        return 0

    print(f"[INFO] Downloading {KAGGLE_DATASET} into {DATA_RAW_DIR} ...")
    cmd = [
        sys.executable,
        "-m",
        "kaggle.cli",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(DATA_RAW_DIR),
    ]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(
            "[ERROR] Kaggle CLI download failed.\n"
            "Make sure `kaggle` is installed and ~/.kaggle/kaggle.json is configured,\n"
            "or download manually from:\n"
            f"  https://www.kaggle.com/datasets/{KAGGLE_DATASET}\n"
            f"and extract the CSV file into {DATA_RAW_DIR}.",
            file=sys.stderr,
        )
        return result.returncode

    zip_files = sorted(DATA_RAW_DIR.glob("*.zip"))
    if not zip_files:
        print("[ERROR] Download completed but no .zip archive was found.", file=sys.stderr)
        return 1

    archive_path = zip_files[-1]
    print(f"[INFO] Extracting {archive_path.name} ...")
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(DATA_RAW_DIR)
    archive_path.unlink()

    extracted = [p.name for p in sorted(DATA_RAW_DIR.iterdir()) if p.name != ".gitkeep"]
    print(f"[OK] Ready in {DATA_RAW_DIR}: {extracted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
