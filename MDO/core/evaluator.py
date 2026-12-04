"""Unified evaluation contract for GraPHIC thruster MDO problem adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EvaluationResult:
    """Result of evaluating one physical thruster design with GraPHIC."""

    design_id: str
    problem: str
    fidelity: str
    params: dict[str, Any]
    objectives: dict[str, float]
    constraints: dict[str, float]
    constraint_violation: float
    feasible: bool
    wall_time_s: float
    device: str
    status: str = "ok"
    error: str | None = None
    # Canonical surrogate-models/ tensors (ready for GraphicSurrogateDataset!)
    surrogate_episode: dict[str, np.ndarray] | None = None
    # Optional extra diagnostics (e.g. centerline profiles, reference comparisons)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_ledger_record(self, episode_file: str | None = None) -> dict[str, Any]:
        return {
            "design_id": self.design_id,
            "problem": self.problem,
            "fidelity": self.fidelity,
            "status": self.status,
            "error": self.error,
            "feasible": bool(self.feasible),
            "constraint_violation": float(self.constraint_violation),
            "wall_time_s": round(float(self.wall_time_s), 3),
            "device": self.device,
            "params": self.params,
            "objectives": {k: float(v) for k, v in self.objectives.items()},
            "constraints": {k: float(v) for k, v in self.constraints.items()},
            "episode_file": episode_file,
        }
