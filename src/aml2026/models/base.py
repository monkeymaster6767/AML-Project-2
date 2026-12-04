"""Model base class and registry."""
from __future__ import annotations

from abc import ABC, abstractmethod
import importlib
import pickle
from pathlib import Path
from typing import Any

import numpy as np

MODEL_REGISTRY: dict[str, type["BaseModel"]] = {}


def register(name: str):
    """Class decorator that registers a model under ``name``."""

    def wrapper(cls: type["BaseModel"]) -> type["BaseModel"]:
        MODEL_REGISTRY[name] = cls
        cls.name = name
        return cls

    return wrapper


def get_model(name: str) -> type["BaseModel"]:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name]


def create_model(name: str, **kwargs: Any) -> "BaseModel":
    return get_model(name)(**kwargs)


def build_model(spec: str, **params: Any) -> "BaseModel":
    """Instantiate a model from a registry name or a ``module.path:Class``.

    Examples
    --------
    ``build_model("frame_diff", threshold=40)``
    ``build_model("mymodule.models:MyModel", lr=1e-3)``
    """
    if ":" in spec:
        module_path, class_name = spec.split(":", 1)
        module = importlib.import_module(module_path)
        return getattr(module, class_name)(**params)
    return create_model(spec, **params)


class BaseModel(ABC):
    """Interface every model must implement.

    ``predict`` takes a video ``(H, W, T)`` uint8 array and returns a boolean
    mask of the same shape. ``box`` is only available for training items (the
    test set has no box); video-only models should ignore it.
    """

    name = "base"

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    @abstractmethod
    def predict(self, video: np.ndarray, box: np.ndarray | None = None) -> np.ndarray:
        """Return a boolean ``(H, W, T)`` segmentation mask for ``video``."""

    def fit(self, train_items: list[dict[str, Any]]) -> "BaseModel":
        """Optional training step (default no-op). Called by the CV loop."""
        return self


def save_model(model: "BaseModel", path: str | Path) -> None:
    """Pickle a trained model to disk (class must be importable on load)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path: str | Path) -> "BaseModel":
    with open(path, "rb") as f:
        return pickle.load(f)
