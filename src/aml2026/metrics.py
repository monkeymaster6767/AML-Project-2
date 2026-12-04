"""Evaluation metrics for binary video segmentation."""
from __future__ import annotations

import numpy as np


def iou(pred: np.ndarray, target: np.ndarray) -> float:
    """Intersection over Union (Jaccard index) for two binary masks."""
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


def dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Dice / F1 coefficient for two binary masks."""
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    intersection = np.logical_and(pred, target).sum()
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * intersection / denom)


def precision(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    tp = np.logical_and(pred, target).sum()
    fp = np.logical_and(pred, ~target).sum()
    if tp + fp == 0:
        return 1.0
    return float(tp / (tp + fp))


def recall(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    tp = np.logical_and(pred, target).sum()
    fn = np.logical_and(~pred, target).sum()
    if tp + fn == 0:
        return 1.0
    return float(tp / (tp + fn))


METRICS = {
    "iou": iou,
    "dice": dice,
    "precision": precision,
    "recall": recall,
}
