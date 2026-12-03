"""Transolver physics-attention surrogate (2D grids + arbitrary 3D unstructured point clouds)."""

from .model import (
    FourierCoordEncoding,
    PhysicsAttention,
    TransolverBlock,
    TransolverConfig,
    TransolverSurrogate,
    build_model,
)

__all__ = [
    "FourierCoordEncoding",
    "PhysicsAttention",
    "TransolverBlock",
    "TransolverConfig",
    "TransolverSurrogate",
    "build_model",
]
