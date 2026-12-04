"""Core Multi-Objective Design Optimization (MDO) primitives for GraPHIC."""

from .evaluator import EvaluationResult
from .ledger import CampaignLedger, export_surrogate_dataset_manifest
from .optimizer import NSGA2Config, NSGA2Optimizer, propose_active_learning_wave
from .pareto import (
    crowding_distance,
    fast_non_dominated_sort,
    hypervolume_mc,
    pareto_front_indices,
)
from .space import DesignSpace, DesignVariable, ObjectiveSpec, ConstraintSpec

__all__ = [
    "CampaignLedger",
    "ConstraintSpec",
    "DesignSpace",
    "DesignVariable",
    "EvaluationResult",
    "NSGA2Config",
    "NSGA2Optimizer",
    "ObjectiveSpec",
    "crowding_distance",
    "export_surrogate_dataset_manifest",
    "fast_non_dominated_sort",
    "hypervolume_mc",
    "pareto_front_indices",
    "propose_active_learning_wave",
]
