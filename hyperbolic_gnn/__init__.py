"""CFL-aware graph neural solvers for hyperbolic transport."""

from .model import GeometryCFLGNN, ModelConfig, PrimaryAblationGNN

__all__ = ["GeometryCFLGNN", "ModelConfig", "PrimaryAblationGNN"]
