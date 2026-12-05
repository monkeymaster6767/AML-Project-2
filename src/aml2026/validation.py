"""Validation and cross-validation loop for experimentation.

The competition metric is the **median** Jaccard index (IoU) over the test
videos, where each video's IoU is computed over its full segmentation mask
(pooled across all frames). Because training videos only annotate three frames,
validation computes the same per-video IoU pooled over those annotated frames.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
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


def _save_overlay(
    path: Path,
    frame: np.ndarray,
    label: np.ndarray,
    pred: np.ndarray,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tp = pred & label
    fp = pred & ~label
    fn = ~pred & label

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    axes[0].imshow(frame, cmap="gray")
    axes[0].set_title("frame")
    axes[1].imshow(label, cmap="gray")
    axes[1].set_title("ground truth")
    axes[2].imshow(pred, cmap="gray")
    axes[2].set_title("prediction")

    overlay = np.zeros((*frame.shape, 4), dtype=float)
    overlay[tp] = (0.0, 1.0, 0.0, 0.6)  # green = correct
    overlay[fp] = (0.0, 0.0, 1.0, 0.8)  # blue = false positive
    overlay[fn] = (1.0, 0.0, 0.0, 0.8)  # red = false negative
    axes[3].imshow(frame, cmap="gray")
    axes[3].imshow(overlay)
    axes[3].set_title("error (G=TP, B=FP, R=FN)")

    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def _save_video_gif(
    path: Path,
    video: np.ndarray,
    pred: np.ndarray,
    label: np.ndarray,
    labeled: list[int],
    max_dim: int = 256,
    fps: int = 10,
) -> None:
    """Write an animated GIF of a full video with prediction + GT overlays.

    Prediction is tinted green on every frame; ground truth is tinted red on the
    labeled frames (marked with ``*`` in the frame-number corner).
    """
    from PIL import Image, ImageDraw

    h, w, t = video.shape
    scale = max_dim / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    step = max(1, t // 60)  # cap ~60 frames per gif
    labeled = set(labeled)

    green = np.array([0.0, 255.0, 0.0])
    red = np.array([255.0, 0.0, 0.0])

    frames: list[Image.Image] = []
    for i in range(0, t, step):
        fr = video[..., i].astype(np.float32)
        rgb = np.stack([fr, fr, fr], axis=-1)
        pr = pred[..., i]
        rgb[pr] = rgb[pr] * 0.4 + green * 0.6
        if i in labeled:
            lb = label[..., i]
            rgb[lb] = rgb[lb] * 0.3 + red * 0.7
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        im = Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR)
        draw = ImageDraw.Draw(im)
        draw.text((2, 2), f"{i}{'*' if i in labeled else ''}", fill=255)
        frames.append(im)

    if not frames:
        return

    first = frames[0].quantize(colors=256, method=Image.MEDIANCUT)
    quantized = [first] + [f.quantize(colors=256, palette=first) for f in frames[1:]]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=int(1000 / fps),
        loop=0,
    )


def dump_val_predictions(
    model: Any,
    val_items: list[dict[str, Any]],
    out_dir: str | Path,
    fold: int,
    metric: str = "iou",
    gif: bool = False,
) -> list[dict[str, Any]]:
    """Dump validation predictions, error maps, and per-video stats.

    Writes, under ``out_dir/fold{f}``:
      - ``overlays/{name}_f{frame}.png``  frame/GT/pred/error panel per labeled frame
      - ``npz/{name}.npz``                pred & label for the labeled frames + score
      - ``gifs/{name}.gif``               full-video animation (if ``gif`` is True)
    Returns per-video stat rows (tp/fp/fn/metric) for the summary CSV.
    """
    out_dir = Path(out_dir)
    fold_dir = out_dir / f"fold{fold}"
    overlay_dir = fold_dir / "overlays"
    npz_dir = fold_dir / "npz"
    gif_dir = fold_dir / "gifs"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    if gif:
        gif_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for item in val_items:
        name = item["name"]
        video = item["video"]
        label = item["label"]
        frames = labeled_frames(item)

        pred = model.predict(video, box=item.get("box"))

        tp = fp = fn = 0
        for frame in frames:
            t, f, n = _confusion(pred[..., frame], label[..., frame])
            tp += t
            fp += f
            fn += n
        score = _metric_from_confusion(tp, fp, fn, metric)

        rows.append(
            {
                "fold": fold,
                "name": name,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                metric: round(score, 6),
            }
        )

        np.savez_compressed(
            npz_dir / f"{name}.npz",
            name=name,
            pred=pred[..., frames],
            label=label[..., frames],
            frames=np.asarray(frames),
            score=score,
        )

        for frame in frames:
            _save_overlay(
                overlay_dir / f"{name}_f{frame}.png",
                video[..., frame],
                label[..., frame],
                pred[..., frame],
                f"{name} frame={frame} {metric}={score:.3f}",
            )

        if gif:
            _save_video_gif(
                gif_dir / f"{name}.gif",
                video,
                pred,
                label,
                frames,
            )

    return rows


def _write_dump_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def cross_validate(
    model_factory: ModelFactory,
    items: list[dict[str, Any]],
    n_folds: int = 5,
    seed: int = 42,
    metric: str = "iou",
    verbose: bool = True,
    dump_dir: str | None = None,
    gif: bool = False,
) -> tuple[list[FoldResult], dict[str, float]]:
    """Run K-fold cross-validation.

    Each fold score is the **median** ``metric`` over its validation videos
    (matching the competition's median-over-videos aggregation). Returns
    ``(results, summary)`` where ``summary`` holds ``median``/``mean``/``std``
    of the fold scores.

    If ``dump_dir`` is set, per-video error stats, overlay PNGs, and ``.npz``
    prediction/label dumps are written there for the validation videos.
    """
    folds = make_folds(len(items), n_folds, seed)
    results: list[FoldResult] = []
    dump_rows: list[dict[str, Any]] = []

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

        if dump_dir:
            dump_rows.extend(dump_val_predictions(model, val_items, dump_dir, fold, metric, gif=gif))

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

    if dump_dir and dump_rows:
        _write_dump_csv(Path(dump_dir) / "per_video.csv", dump_rows)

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
