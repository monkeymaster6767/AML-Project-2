#!/usr/bin/env python3
"""Submit a submission file to Kaggle.

Example::

    python scripts/submit.py --file submissions/submission.csv --message "frame_diff"
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aml2026.config import COMPETITION, submissions_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit a submission file to Kaggle.")
    parser.add_argument(
        "--file",
        default=str(submissions_dir() / "submission.csv"),
        help="Path to the submission CSV.",
    )
    parser.add_argument("--message", default="submission", help="Submission message.")
    parser.add_argument("--competition", default=COMPETITION)
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1

    cmd = [
        "kaggle",
        "competitions",
        "submit",
        "-c",
        args.competition,
        "-f",
        str(path),
        "-m",
        args.message,
    ]
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
