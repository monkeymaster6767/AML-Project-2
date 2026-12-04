#!/usr/bin/env python3
"""Train a model on the full training set and save it for later submission.

Example::

    python scripts/train.py --model frame_diff --params '{"threshold": 40}' \
        --output checkpoints/frame_diff.pkl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aml2026.config import data_dir, TRAIN_PKL
from aml2026.data import filter_by_dataset, load_train, sample_items
from aml2026.models import build_model, save_model


def parse_datasets(value: str | None) -> list[str] | None:
    if not value or value.lower() in ("all", "none"):
        return None
    return [d.strip().lower() for d in value.split(",")]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a model and save it.")
    parser.add_argument("--model", required=True, help="Model registry name or module.path:Class")
    parser.add_argument("--params", default="{}", help="JSON string of model hyperparameters")
    parser.add_argument("--output", default="checkpoints/model.pkl")
    parser.add_argument("--data-dir", default=str(data_dir()))
    parser.add_argument(
        "--datasets",
        default=None,
        help="Comma-separated subset of videos to use (e.g. 'expert').",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Cap the number of training videos (deterministic; for fast tinkering).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_path = f"{args.data_dir}/{TRAIN_PKL}"
    print(f"Loading training data from {train_path} ...")
    items = load_train(train_path)
    print(f"Loaded {len(items)} training videos.")

    datasets = parse_datasets(args.datasets)
    items = filter_by_dataset(items, datasets)
    if datasets:
        print(f"Using dataset subset: {datasets} -> {len(items)} videos.")

    items = sample_items(items, args.max_videos, args.seed)
    if args.max_videos:
        print(f"Using {len(items)} videos (--max-videos {args.max_videos}).")

    model = build_model(args.model, **json.loads(args.params))
    model.fit(items)
    save_model(model, args.output)
    print(f"Saved model to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
