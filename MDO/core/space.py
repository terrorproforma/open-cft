"""Design-space definitions and space-filling DoE generators (Sobol & Maximin LHS).

Zero heavy dependencies: uses ``scipy.stats.qmc.Sobol`` when available and falls back
to a deterministic Van der Corput / Halton + maximin Latin Hypercube sampler in pure NumPy
so campaign planning works identically on lightweight cloud containers and local workstations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

VarScale = Literal["linear", "log", "choice"]
ObjectiveSense = Literal["maximize", "minimize"]


@dataclass(frozen=True)
class DesignVariable:
    name: str
    low: float = 0.0
    high: float = 1.0
    scale: VarScale = "linear"
    choices: tuple[Any, ...] = ()
    units: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if self.scale == "choice":
            if not self.choices:
                raise ValueError(f"Choice variable {self.name!r} requires non-empty choices")
        else:
            if self.high <= self.low:
                raise ValueError(f"Variable {self.name!r} requires high > low, got [{self.low}, {self.high}]")
            if self.scale == "log" and self.low <= 0.0:
                raise ValueError(f"Log-scale variable {self.name!r} requires low > 0, got {self.low}")

    def decode(self, u: float) -> Any:
        """Map normalized coordinate u in [0, 1] into physical parameter space."""
        u_c = float(np.clip(u, 0.0, 1.0))
        if self.scale == "choice":
            idx = min(int(math.floor(u_c * len(self.choices))), len(self.choices) - 1)
            return self.choices[idx]
        if self.scale == "log":
            return float(10.0 ** (math.log10(self.low) + u_c * (math.log10(self.high) - math.log10(self.low))))
        return float(self.low + u_c * (self.high - self.low))

    def encode(self, val: Any) -> float:
        """Map physical parameter value into normalized coordinate u in [0, 1]."""
        if self.scale == "choice":
            idx = list(self.choices).index(val)
            return (idx + 0.5) / len(self.choices)
        v = float(val)
        if self.scale == "log":
            lo, hi = math.log10(self.low), math.log10(self.high)
            return float(np.clip((math.log10(max(v, 1.0e-30)) - lo) / (hi - lo), 0.0, 1.0))
        return float(np.clip((v - self.low) / (self.high - self.low), 0.0, 1.0))


@dataclass(frozen=True)
class ObjectiveSpec:
    name: str
    sense: ObjectiveSense  # "maximize" or "minimize"
    units: str = ""
    ref_worst: float = 0.0  # reference point coordinate for hypervolume (in physical units)


@dataclass(frozen=True)
class ConstraintSpec:
    """Inequality constraint expressed as ``value <= upper`` and/or ``value >= lower``."""

    name: str
    lower: float | None = None
    upper: float | None = None
    units: str = ""

    def violation(self, value: float) -> float:
        """Return non-negative constraint violation (0.0 when feasible)."""
        v = 0.0
        if self.lower is not None and value < self.lower:
            scale = max(abs(self.lower), 1.0)
            v += (self.lower - value) / scale
        if self.upper is not None and value > self.upper:
            scale = max(abs(self.upper), 1.0)
            v += (value - self.upper) / scale
        return float(v)


def _halton_sequence(n: int, dim: int, seed: int = 42) -> np.ndarray:
    """Deterministic Owen-jittered Halton low-discrepancy sequence in [0, 1]^dim."""
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71]
    if dim > len(primes):
        raise ValueError(f"Dimension {dim} exceeds built-in prime table ({len(primes)})")
    rng = np.random.default_rng(seed)
    out = np.zeros((n, dim), dtype=np.float64)
    for d in range(dim):
        base = primes[d]
        shift = float(rng.uniform(0.0, 1.0))
        for i in range(n):
            f = 1.0
            r = 0.0
            idx = i + 1
            while idx > 0:
                f /= base
                r += f * (idx % base)
                idx //= base
            out[i, d] = (r + shift) % 1.0
    return out


def _maximin_lhs(n: int, dim: int, seed: int = 42, trials: int = 16) -> np.ndarray:
    """Pure-NumPy maximin Latin Hypercube Sampling in [0, 1]^dim."""
    rng = np.random.default_rng(seed)
    best_u: np.ndarray | None = None
    best_min_dist = -1.0
    for _ in range(max(trials, 1)):
        u = np.zeros((n, dim), dtype=np.float64)
        for d in range(dim):
            perm = rng.permutation(n)
            u[:, d] = (perm + rng.uniform(0.0, 1.0, size=n)) / n
        if n <= 512:
            diff = u[:, None, :] - u[None, :, :]
            dists = np.linalg.norm(diff, axis=-1)
            np.fill_diagonal(dists, np.inf)
            min_d = float(dists.min())
        else:
            min_d = 0.0
        if min_d > best_min_dist:
            best_min_dist = min_d
            best_u = u
    assert best_u is not None
    return best_u


@dataclass
class DesignSpace:
    name: str
    variables: tuple[DesignVariable, ...]
    objectives: tuple[ObjectiveSpec, ...]
    constraints: tuple[ConstraintSpec, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return len(self.variables)

    def decode_vector(self, u: Sequence[float] | np.ndarray) -> dict[str, Any]:
        if len(u) != self.dim:
            raise ValueError(f"Expected vector of length {self.dim}, got {len(u)}")
        return {var.name: var.decode(float(u[i])) for i, var in enumerate(self.variables)}

    def encode_dict(self, params: dict[str, Any]) -> np.ndarray:
        return np.array([var.encode(params[var.name]) for var in self.variables], dtype=np.float64)

    def sample_unit(
        self,
        n: int,
        *,
        method: Literal["sobol", "lhs", "halton", "random"] = "sobol",
        seed: int = 42,
    ) -> np.ndarray:
        """Generate N space-filling points in [0, 1]^dim."""
        if n <= 0:
            return np.zeros((0, self.dim), dtype=np.float64)
        if method == "sobol":
            try:
                from scipy.stats import qmc

                sampler = qmc.Sobol(d=self.dim, scramble=True, seed=seed)
                # Use power-of-two draw sliced to N for exact Sobol balance properties
                m = int(math.ceil(math.log2(max(n, 2))))
                pts = sampler.random_base2(m=m)[:n]
                return np.asarray(pts, dtype=np.float64)
            except ImportError:
                return _halton_sequence(n, self.dim, seed=seed)
        if method == "lhs":
            return _maximin_lhs(n, self.dim, seed=seed)
        if method == "halton":
            return _halton_sequence(n, self.dim, seed=seed)
        rng = np.random.default_rng(seed)
        return rng.uniform(0.0, 1.0, size=(n, self.dim))

    def sample_designs(
        self,
        n: int,
        *,
        method: Literal["sobol", "lhs", "halton", "random"] = "sobol",
        seed: int = 42,
        include_nominal: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate N physical parameter dictionaries (optionally pinning nominal baseline at index 0)."""
        if include_nominal is not None and n >= 1:
            u = self.sample_unit(n - 1, method=method, seed=seed)
            out = [dict(include_nominal)]
            out.extend(self.decode_vector(row) for row in u)
            return out
        u = self.sample_unit(n, method=method, seed=seed)
        return [self.decode_vector(row) for row in u]

    def objectives_to_minimization(self, obj_dict: dict[str, float]) -> np.ndarray:
        """Convert physical objective dict to minimization-convention vector."""
        vals = []
        for spec in self.objectives:
            v = float(obj_dict[spec.name])
            vals.append(-v if spec.sense == "maximize" else v)
        return np.asarray(vals, dtype=np.float64)

    def total_constraint_violation(self, metrics: dict[str, float]) -> float:
        return float(sum(c.violation(float(metrics[c.name])) for c in self.constraints if c.name in metrics))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "variables": [
                {
                    "name": v.name,
                    "low": v.low,
                    "high": v.high,
                    "scale": v.scale,
                    "choices": list(v.choices),
                    "units": v.units,
                    "description": v.description,
                }
                for v in self.variables
            ],
            "objectives": [
                {"name": o.name, "sense": o.sense, "units": o.units, "ref_worst": o.ref_worst}
                for o in self.objectives
            ],
            "constraints": [
                {"name": c.name, "lower": c.lower, "upper": c.upper, "units": c.units}
                for c in self.constraints
            ],
            "metadata": self.metadata,
        }
