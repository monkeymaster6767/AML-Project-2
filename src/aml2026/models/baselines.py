"""Simple baseline models.

These are video-only (except :class:`BoxFillModel`) so they can be used both in
cross-validation and to generate a real submission.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseModel, register


@register("empty")
class EmptyModel(BaseModel):
    """Always predicts an empty mask. Useful to sanity-check the pipeline."""

    def predict(self, video: np.ndarray, box: np.ndarray | None = None) -> np.ndarray:
        return np.zeros(video.shape, dtype=bool)


@register("frame_diff")
class FrameDifferenceModel(BaseModel):
    """Foreground = pixels that differ from a reference frame.

    Parameters
    ----------
    threshold: pixel intensity difference above which a pixel is foreground.
    reference: ``"first"`` (difference from the first frame) or ``"median"``
        (difference from the per-pixel temporal median).
    """

    def __init__(self, threshold: float = 25.0, reference: str = "first", **kwargs: Any):
        super().__init__(**kwargs)
        self.threshold = threshold
        self.reference = reference

    def predict(self, video: np.ndarray, box: np.ndarray | None = None) -> np.ndarray:
        v = video.astype(np.float32)
        if self.reference == "median":
            ref = np.median(v, axis=-1, keepdims=True)
        else:
            ref = v[..., :1]
        return np.abs(v - ref) > self.threshold


@register("median_bg")
class MedianBackgroundModel(BaseModel):
    """Foreground = pixels far from the per-pixel temporal median."""

    def __init__(self, threshold: float = 25.0, **kwargs: Any):
        super().__init__(**kwargs)
        self.threshold = threshold

    def predict(self, video: np.ndarray, box: np.ndarray | None = None) -> np.ndarray:
        v = video.astype(np.float32)
        background = np.median(v, axis=-1, keepdims=True)
        return np.abs(v - background) > self.threshold


@register("box_fill")
class BoxFillModel(BaseModel):
    """Fills the bounding box for every frame.

    Only usable during validation (the test set provides no box). Included as a
    reference / upper-bound-style baseline.
    """

    def predict(self, video: np.ndarray, box: np.ndarray | None = None) -> np.ndarray:
        if box is None:
            raise ValueError("BoxFillModel requires a box; the test set has none.")
        mask = np.zeros(video.shape, dtype=bool)
        mask[:] = box[..., None]
        return mask
