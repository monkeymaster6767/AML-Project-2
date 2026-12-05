#!/usr/bin/env python3
"""Run cross-validation for a model.

The primary metric is the median IoU over validation videos, matching the
competition's evaluation (median Jaccard index over all test videos).

Example::

    python scripts/validate.py --model frame_diff --params '{"threshold": 40}' --folds 5
    python scripts/validate.py --model frame_diff --datasets expert   # expert videos only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aml2026.config import data_dir, TRAIN_PKL
from aml2026.data import dataset_counts, filter_by_dataset, load_train, sample_items
from aml2026.models import build_model
from aml2026.validation import cross_validate


def parse_datasets(value: str | None) -> list[str] | None:
    if not value or value.lower() in ("all", "none"):
        return None
    return [d.strip().lower() for d in value.split(",")]


QUICK = {"epochs": 3, "size": 96, "folds": 2, "max_videos": 8, "datasets": "expert"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-validate a model.")
    parser.add_argument("--model", required=True, help="Model registry name or module.path:Class")
    parser.add_argument("--params", default="{}", help="JSON string of model hyperparameters")
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metric", default="iou", choices=["iou", "dice", "precision", "recall"])
    parser.add_argument(
        "--datasets",
        default=None,
        help="Comma-separated subset of videos to use (e.g. 'expert' or 'expert,amateur').",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Cap the number of training videos (deterministic; for fast tinkering).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast-tinkering preset: folds=2, max-videos=8, datasets=expert, "
        "epochs=3, size=96 (explicit flags still win).",
    )
    parser.add_argument("--data-dir", default=str(data_dir()))
    parser.add_argument(
        "--dump-dir",
        default=None,
        help="If set, save per-video error breakdown, overlay PNGs, and npz dumps here.",
    )
    parser.add_argument(
        "--gif",
        action="store_true",
        help="Also write a full-video animated GIF per validation video (requires --dump-dir).",
    )
    args = parser.parse_args()

    params = json.loads(args.params)

    if args.quick:
        params.setdefault("epochs", QUICK["epochs"])
        params.setdefault("size", QUICK["size"])
        if args.folds is None:
            args.folds = QUICK["folds"]
        if args.max_videos is None:
            args.max_videos = QUICK["max_videos"]
        if args.datasets is None:
            args.datasets = QUICK["datasets"]

    folds = args.folds if args.folds is not None else 5

    train_path = f"{args.data_dir}/{TRAIN_PKL}"
    print(f"Loading training data from {train_path} ...")
    items = load_train(train_path)
    print(f"Loaded {len(items)} training videos (counts by dataset: {dataset_counts(items)}).")

    datasets = parse_datasets(args.datasets)
    items = filter_by_dataset(items, datasets)
    if datasets:
        print(f"Using dataset subset: {datasets} -> {len(items)} videos.")

    items = sample_items(items, args.max_videos, args.seed)
    if args.max_videos:
        print(f"Using {len(items)} videos (--max-videos {args.max_videos}).")

    def factory():
        return build_model(args.model, **params)

    print(
        f"Cross-validating '{args.model}' "
        f"(folds={folds}, seed={args.seed}, metric={args.metric}, params={params})"
    )
    results, summary = cross_validate(
        factory, items, n_folds=folds, seed=args.seed, metric=args.metric, verbose=True,
        dump_dir=args.dump_dir, gif=args.gif,
    )
    print(
        f"\nCV {args.metric}: median={summary['median']:.4f}  "
        f"(mean={summary['mean']:.4f} ± {summary['std']:.4f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
