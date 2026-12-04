"""Validation and cross-validation loop for experimentation.

The competition metric is the **median** Jaccard index (IoU) over the test
videos, where each video's IoU is computed over its full segmentation mask
(pooled across all frames). Because training videos only annotate three frames,
validation computes the same per-video IoU pooled over those annotated frames.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .data import labeled_frames

ModelFactory = Callable[[], Any]


@dataclass
class FoldResult:
    fold: int
    train_ids: list[str]
    val_ids: list[str]
    score: float  # median over validation videos (primary metric)
    mean: float
    per_video: dict[str, float] = field(default_factory=dict)


def make_folds(n: int, n_folds: int, seed: int = 42) -> list[np.ndarray]:
    """Deterministic random split of ``range(n)`` into ``n_folds`` val sets."""
    if n_folds < 2 or n_folds > n:
        raise ValueError(f"n_folds must be in [2, {n}] (got {n_folds}).")
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    return [fold for fold in np.array_split(idx, n_folds)]


def _confusion(pred: np.ndarray, target: np.ndarray) -> tuple[int, int, int]:
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    tp = int(np.logical_and(pred, target).sum())
    fp = int(np.logical_and(pred, ~target).sum())
    fn = int(np.logical_and(~pred, target).sum())
    return tp, fp, fn


def _metric_from_confusion(tp: int, fp: int, fn: int, metric: str) -> float:
    if metric == "iou":
        denom = tp + fp + fn
        return 1.0 if denom == 0 else tp / denom
    if metric == "dice":
        denom = 2 * tp + fp + fn
        return 1.0 if denom == 0 else 2 * tp / denom
    if metric == "precision":
        denom = tp + fp
        return 1.0 if denom == 0 else tp / denom
    if metric == "recall":
        denom = tp + fn
        return 1.0 if denom == 0 else tp / denom
    raise ValueError(f"Unknown metric '{metric}'")


def video_score(model: Any, item: dict[str, Any], metric: str = "iou") -> float:
    """Per-video score pooled over the annotated frames (mirrors grading)."""
    pred = model.predict(item["video"], box=item.get("box"))
    label = item["label"]

    tp = fp = fn = 0
    for frame in labeled_frames(item):
        t, f, n = _confusion(pred[..., frame], label[..., frame])
        tp += t
        fp += f
        fn += n
    return _metric_from_confusion(tp, fp, fn, metric)


def cross_validate(
    model_factory: ModelFactory,
    items: list[dict[str, Any]],
    n_folds: int = 5,
    seed: int = 42,
    metric: str = "iou",
    verbose: bool = True,
) -> tuple[list[FoldResult], dict[str, float]]:
    """Run K-fold cross-validation.

    Each fold score is the **median** ``metric`` over its validation videos
    (matching the competition's median-over-videos aggregation). Returns
    ``(results, summary)`` where ``summary`` holds ``median``/``mean``/``std``
    of the fold scores.
    """
    folds = make_folds(len(items), n_folds, seed)
    results: list[FoldResult] = []

    for fold, val_idx in enumerate(folds):
        val_idx = np.asarray(val_idx)
        train_mask = np.ones(len(items), dtype=bool)
        train_mask[val_idx] = False
        train_idx = np.where(train_mask)[0]

        train_items = [items[i] for i in train_idx]
        val_items = [items[i] for i in val_idx]

        model = model_factory()
        model.fit(train_items)

        per_video = {it["name"]: video_score(model, it, metric) for it in val_items}
        scores = list(per_video.values())
        fold_median = float(np.median(scores))
        fold_mean = float(np.mean(scores))

        results.append(
            FoldResult(
                fold=fold,
                train_ids=[items[i]["name"] for i in train_idx],
                val_ids=[it["name"] for it in val_items],
                score=fold_median,
                mean=fold_mean,
                per_video=per_video,
            )
        )

        if verbose:
            print(
                f"  fold {fold}: median {metric}={fold_median:.4f} "
                f"(mean={fold_mean:.4f}, val videos: {len(val_items)})"
            )

    fold_scores = [r.score for r in results]
    summary = {
        "median": float(np.median(fold_scores)),
        "mean": float(np.mean(fold_scores)),
        "std": float(np.std(fold_scores)),
    }
    return results, summary


def evaluate(
    model: Any,
    items: Sequence[dict[str, Any]],
    metric: str = "iou",
) -> dict[str, float]:
    """Evaluate a model, returning per-video pooled scores."""
    return {it["name"]: video_score(model, it, metric) for it in items}
