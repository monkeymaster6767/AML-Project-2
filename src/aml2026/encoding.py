"""Conversion between binary masks and the competition submission format.

The submission encodes, per video, the **whole** ``(H, W, T)`` prediction mask
flattened in C order (the time axis varies fastest) as a run-length encoding of
the contiguous runs of ``True`` pixels. Each run becomes one CSV row::

    id    -> f"{name}_{run_index}"   (run_index is 0-based, in order)
    value -> "[start, length]"

See the provided ``task3.ipynb`` / ``data/sample.csv`` for reference.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

Run = tuple[int, int]


def mask_to_runs(mask: np.ndarray) -> list[Run]:
    """Run-length encode a boolean mask flattened in C order.

    Returns a list of ``(start, length)`` pairs for each contiguous run of
    ``True`` values.
    """
    flat = np.asarray(mask, dtype=bool).reshape(-1).astype(np.int8)
    diff = np.diff(np.pad(flat, 1, constant_values=0))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    lengths = ends - starts
    return list(zip(starts.tolist(), lengths.tolist()))


def runs_to_mask(runs: Iterable[Run], shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of :func:`mask_to_runs`."""
    total = int(np.prod(shape))
    flat = np.zeros(total, dtype=bool)
    for start, length in runs:
        flat[start : start + length] = True
    return flat.reshape(shape)


def encode_video(name: str, mask: np.ndarray) -> tuple[list[str], list[list[int]]]:
    """Encode a single ``(H, W, T)`` mask into submission rows.

    Returns ``(ids, values)`` where ``values`` is a list of ``[start, length]``
    pairs (one per run) and ``ids`` is the matching ``f"{name}_{run_index}"``.
    """
    runs = mask_to_runs(mask)
    ids = [f"{name}_{i}" for i in range(len(runs))]
    values = [[int(start), int(length)] for start, length in runs]
    return ids, values


def build_submission(
    predictions: dict[str, np.ndarray],
    order: list[str] | None = None,
) -> pd.DataFrame:
    """Build the submission ``DataFrame`` from ``name -> mask`` predictions.

    ``order`` optionally controls the order videos are written (defaults to the
    insertion order of ``predictions``).
    """
    names = list(predictions) if order is None else list(order)
    ids: list[str] = []
    values: list[list[int]] = []
    for name in names:
        vids, vals = encode_video(name, predictions[name])
        ids.extend(vids)
        values.extend(vals)
    return pd.DataFrame({"id": ids, "value": values})


def save_submission(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def read_submission_runs(path: str | Path) -> dict[str, list[Run]]:
    """Read a submission CSV back into ``name -> list[(start, length)]``.

    Useful for debugging or local scoring; combine with :func:`runs_to_mask`
    and the video shape to reconstruct full masks.
    """
    df = pd.read_csv(path)
    runs_by_name: dict[str, list[Run]] = {}
    for _, row in df.iterrows():
        name = row["id"].rsplit("_", 1)[0]
        parsed = eval(row["value"])  # noqa: S307 - value is "[start, length]"
        runs_by_name.setdefault(name, []).append((int(parsed[0]), int(parsed[1])))
    return {name: sorted(runs) for name, runs in runs_by_name.items()}
