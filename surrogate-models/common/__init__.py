"""Shared contracts, heads, losses, datasets, multi-fidelity wrappers, and benchmark harness
for GraPHIC low-temperature & partially magnetized plasma surrogate models.
"""

from .contracts import (
    DEFAULT_GLOBAL_PARAMS,
    DEFAULT_INPUT_CHANNELS,
    DEFAULT_OBJECTIVE_NAMES,
    DEFAULT_TARGET_CHANNELS,
    SurrogateBatch,
    SurrogateOutput,
)
from .heads import DualPoolObjectiveHead, GlobalParamFiLM
from .losses import PlasmaLossConfig, PlasmaSurrogateLoss
from .multifidelity import FidelitySpec, MultiFidelitySurrogate
from .registry import available_methods, build_method

__all__ = [
    "DEFAULT_GLOBAL_PARAMS",
    "DEFAULT_INPUT_CHANNELS",
    "DEFAULT_OBJECTIVE_NAMES",
    "DEFAULT_TARGET_CHANNELS",
    "DualPoolObjectiveHead",
    "FidelitySpec",
    "GlobalParamFiLM",
    "MultiFidelitySurrogate",
    "PlasmaLossConfig",
    "PlasmaSurrogateLoss",
    "SurrogateBatch",
    "SurrogateOutput",
    "available_methods",
    "build_method",
]
