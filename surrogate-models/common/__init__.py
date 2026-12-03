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
from .dynamics import (
    DYNAMIC_OBS_NAMES,
    DynamicNormStats,
    DynamicShootoutResult,
    GraphicTrajectoryDataset,
    MacroStepRolloutWrapper,
    SyntheticPlasmaDynamicsDataset,
    build_dynamic_method,
    format_dynamic_shootout_markdown,
    train_and_evaluate_dynamic_method,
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
    "DYNAMIC_OBS_NAMES",
    "DualPoolObjectiveHead",
    "DynamicNormStats",
    "DynamicShootoutResult",
    "FidelitySpec",
    "GlobalParamFiLM",
    "GraphicTrajectoryDataset",
    "MacroStepRolloutWrapper",
    "MultiFidelitySurrogate",
    "PlasmaLossConfig",
    "PlasmaSurrogateLoss",
    "SurrogateBatch",
    "SurrogateOutput",
    "SyntheticPlasmaDynamicsDataset",
    "available_methods",
    "build_dynamic_method",
    "build_method",
    "format_dynamic_shootout_markdown",
    "train_and_evaluate_dynamic_method",
]
