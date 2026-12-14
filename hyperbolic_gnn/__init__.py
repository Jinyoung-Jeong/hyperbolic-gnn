"""Courant-Friedrichs-Lewy-aware edge design for graph neural solvers of hyperbolic transport.

The scalar Burgers models live in :mod:`hyperbolic_gnn.model`, the shallow-water
extension in :mod:`hyperbolic_gnn.shallow_water`, and the analyses behind the
paper's tables in :mod:`hyperbolic_gnn.analysis`. Names that need PyTorch are
imported on first use, so the analysis tools also run without it.
"""

from importlib import import_module

from .names import PRIMARY_MODELS, SCALAR_MODELS, SHALLOW_WATER_MODELS, public_model_name

_LAZY = {"EdgeLocalCFLGNN": ".model", "load_checkpoint": ".model", "ModelConfig": ".nn"}

__all__ = ["EdgeLocalCFLGNN", "ModelConfig", "PRIMARY_MODELS", "SCALAR_MODELS", "SHALLOW_WATER_MODELS",
           "load_checkpoint", "public_model_name"]


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
