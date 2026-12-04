#!/usr/bin/env python3
"""Generate a submission.csv for a model.

Example::

    python scripts/make_submission.py --model frame_diff --params '{"threshold": 40}' \
        --output submissions/submission.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aml2026.config import data_dir, submissions_dir, TEST_PKL
from aml2026.data import load_test
from aml2026.encoding import build_submission, save_submission
from aml2026.models import build_model, load_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a submission file from a model.")
    parser.add_argument(
        "--model",
        help="Model registry name or module.path:Class (ignored if --load is given).",
    )
    parser.add_argument("--params", default="{}", help="JSON string of model hyperparameters")
    parser.add_argument("--load", help="Path to a saved model (.pkl) to use instead of --model")
    parser.add_argument("--output", default=str(submissions_dir() / "submission.csv"))
    parser.add_argument("--data-dir", default=str(data_dir()))
    args = parser.parse_args()

    if args.load:
        model = load_model(args.load)
        print(f"Loaded model from {args.load}")
    else:
        if not args.model:
            parser.error("either --model or --load is required")
        model = build_model(args.model, **json.loads(args.params))

    test_path = f"{args.data_dir}/{TEST_PKL}"
    print(f"Loading test data from {test_path} ...")
    test_items = load_test(test_path)
    print(f"Loaded {len(test_items)} test videos.")

    predictions = {}
    for item in test_items:
        name = item["name"]
        print(f"  predicting {name} {item['video'].shape} ...")
        predictions[name] = model.predict(item["video"])  # no box at test time

    df = build_submission(predictions)
    save_submission(df, args.output)
    print(f"\nWrote {len(df)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
