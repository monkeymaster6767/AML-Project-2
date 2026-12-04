#!/usr/bin/env python3
"""Download the competition data files from Kaggle."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aml2026.config import COMPETITION, data_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Download competition data from Kaggle.")
    parser.add_argument("--competition", default=COMPETITION)
    parser.add_argument("--data-dir", default=str(data_dir()))
    parser.add_argument(
        "--files",
        nargs="*",
        default=["train.pkl", "test.pkl"],
        help="Which files to download (default: train.pkl test.pkl).",
    )
    args = parser.parse_args()

    for fname in args.files:
        cmd = [
            "kaggle",
            "competitions",
            "download",
            args.competition,
            "-f",
            fname,
            "-p",
            args.data_dir,
        ]
        print(f"$ {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
