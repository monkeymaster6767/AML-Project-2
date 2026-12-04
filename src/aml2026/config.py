"""Configuration and filesystem paths for the experiment repo."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_SUBMISSIONS_DIR = REPO_ROOT / "submissions"

TRAIN_PKL = "train.pkl"
TEST_PKL = "test.pkl"
SAMPLE_CSV = "sample.csv"

COMPETITION = "eth-aml-2026-project-task-2"


def _kaggle_input_dir() -> Path | None:
    """Return the competition data dir when running inside a Kaggle Notebook."""
    base = Path("/kaggle/input")
    candidate = base / COMPETITION
    if candidate.is_dir() and (candidate / TRAIN_PKL).exists():
        return candidate
    return None


def data_dir() -> Path:
    """Resolve the data directory.

    Priority: ``AML_DATA_DIR`` env var > auto-detected Kaggle input dir >
    the local ``data/`` directory.
    """
    if "AML_DATA_DIR" in os.environ:
        return Path(os.environ["AML_DATA_DIR"])
    kaggle = _kaggle_input_dir()
    if kaggle is not None:
        return kaggle
    return DEFAULT_DATA_DIR


def submissions_dir() -> Path:
    return Path(os.environ.get("AML_SUBMISSIONS_DIR", DEFAULT_SUBMISSIONS_DIR))
