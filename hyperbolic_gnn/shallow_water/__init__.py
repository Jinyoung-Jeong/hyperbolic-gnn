"""Coupled two-dimensional shallow-water extension (Appendix A.2)."""

from importlib import import_module

from ..names import SHALLOW_WATER_MODELS

_LAZY = {"ShallowWaterGNN": ".model", "load_checkpoint": ".model"}

__all__ = ["SHALLOW_WATER_MODELS", "ShallowWaterGNN", "load_checkpoint"]


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
