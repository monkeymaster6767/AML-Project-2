"""Data loading for the competition pickles.

Data format
-----------
- ``train.pkl``: a list of dicts, one per training video, with keys:

  * ``name`` (str): unique video id
  * ``video`` (np.ndarray, ``(H, W, T)``, uint8): the video
  * ``box`` (np.ndarray, ``(H, W)``, bool): bounding box of the object in the
    first labelled frame (a rectangular region containing the object)
  * ``label`` (np.ndarray, ``(H, W, T)``, bool): segmentation ground truth.
    Only the frames listed in ``frames`` are annotated (non-zero).
  * ``frames`` (list[int]): the 3 frame indices that are annotated
  * ``dataset`` (str): ``"amateur"`` or ``"expert"``

- ``test.pkl``: a list of dicts with keys:

  * ``name`` (str)
  * ``video`` (np.ndarray, ``(H, W, T)``, uint8)

The test set does **not** provide a ``box`` — models must segment the object
from the video alone at submission time.
"""
from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import Any

import numpy as np

Item = dict[str, Any]


def load_zipped_pickle(path: str | Path) -> Any:
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def load_train(path: str | Path) -> list[Item]:
    return load_zipped_pickle(path)


def load_test(path: str | Path) -> list[Item]:
    return load_zipped_pickle(path)


def labeled_frames(item: Item) -> list[int]:
    """Frame indices that carry ground-truth annotation for a training item."""
    return list(item["frames"])


def video_shape(item: Item) -> tuple[int, int, int]:
    """Return ``(H, W, T)`` for an item's video."""
    h, w, t = item["video"].shape
    return h, w, t


def item_names(items: list[Item]) -> list[str]:
    return [it["name"] for it in items]


def filter_by_dataset(items: list[Item], datasets: list[str] | None) -> list[Item]:
    """Keep only items whose ``dataset`` is in ``datasets`` (or all if None)."""
    if not datasets:
        return items
    allowed = set(datasets)
    return [it for it in items if it.get("dataset") in allowed]


def dataset_counts(items: list[Item]) -> dict[str, int]:
    from collections import Counter

    return dict(Counter(it.get("dataset") for it in items))


def sample_items(items: list[Item], n: int | None, seed: int = 42) -> list[Item]:
    """Deterministically subsample ``n`` items (all if ``n`` is None/too large)."""
    if n is None or n >= len(items):
        return items
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(items))[:n]
    return [items[i] for i in sorted(idx)]
