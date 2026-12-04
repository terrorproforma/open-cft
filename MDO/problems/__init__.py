"""Thruster MDO problem adapters wired directly to GraPHIC GPU PIC-MCC solvers."""

from .registry import ThrusterMDOProblem, available_problems, get_problem

__all__ = [
    "ThrusterMDOProblem",
    "available_problems",
    "get_problem",
]
