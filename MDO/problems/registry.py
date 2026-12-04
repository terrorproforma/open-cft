"""Registry of GraPHIC thruster MDO problems."""

from __future__ import annotations

from typing import Any, Protocol

from core.evaluator import EvaluationResult
from core.space import DesignSpace


class ThrusterMDOProblem(Protocol):
    name: str
    space: DesignSpace
    nominal: dict[str, Any]

    def evaluate(
        self,
        design_id: str,
        params: dict[str, Any],
        *,
        fidelity: str = "tier0",
        device: str = "cuda",
        seed: int = 42,
    ) -> EvaluationResult: ...


def available_problems() -> tuple[str, ...]:
    return ("git_optics", "magnetic_nozzle", "spt100")


def get_problem(name: str) -> ThrusterMDOProblem:
    if name == "git_optics":
        from .git_optics import GITOpticsMDOProblem

        return GITOpticsMDOProblem()
    if name == "magnetic_nozzle":
        from .magnetic_nozzle import MagneticNozzleMDOProblem

        return MagneticNozzleMDOProblem()
    if name == "spt100":
        from .spt100 import SPT100HallMDOProblem

        return SPT100HallMDOProblem()
    raise KeyError(f"Unknown MDO problem {name!r}. Available: {available_problems()}")
