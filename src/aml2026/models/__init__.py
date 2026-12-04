"""Model registry and built-in baselines."""
from .base import (
    BaseModel,
    MODEL_REGISTRY,
    build_model,
    create_model,
    get_model,
    load_model,
    register,
    save_model,
)
from .baselines import (
    BoxFillModel,
    EmptyModel,
    FrameDifferenceModel,
    MedianBackgroundModel,
)

# Register the torch-based model only if torch is installed.
try:
    from . import solution  # noqa: F401
except ImportError:
    solution = None  # type: ignore[assignment]

__all__ = [
    "BaseModel",
    "MODEL_REGISTRY",
    "build_model",
    "create_model",
    "get_model",
    "load_model",
    "register",
    "save_model",
    "EmptyModel",
    "FrameDifferenceModel",
    "MedianBackgroundModel",
    "BoxFillModel",
    "solution",
]
