"""Typed SI contracts for the axisymmetric (r,z) electrostatic PIC-MCC.

Every object here is immutable, validated on construction, and fails closed on
nonfinite or contradictory input.  Arrays use the codebase's radial-major
layout ``values[r_index][z_index]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, sqrt
from numbers import Real
from typing import Literal

import numpy as np

EPSILON_0_F_PER_M = 8.8541878128e-12
ELEMENTARY_CHARGE_C = 1.602176634e-19
ELECTRON_MASS_KG = 9.1093837139e-31
XENON_MASS_KG = 2.1801714e-25  # 131.293 u (CIAAW standard atomic weight) x 1.66053906660e-27 kg
LIGHT_SPEED_M_PER_S = 299792458.0
BOLTZMANN_J_PER_K = 1.380649e-23
EV_J = ELEMENTARY_CHARGE_C


class PIC2DError(Exception):
    """Base error for the axisymmetric PIC workstream."""


class PIC2DValidationError(PIC2DError, ValueError):
    """An input violates the documented numerical or physical contract."""


class PIC2DConvergenceError(PIC2DError, RuntimeError):
    """A numerical solve failed its explicit residual contract."""


class PIC2DDeviceError(PIC2DError, RuntimeError):
    """An optional execution device is unavailable."""


class PIC2DStabilityError(PIC2DError, RuntimeError):
    """A fail-closed stability gate rejected the configured or observed state."""


def _finite(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    converted = float(value)
    if not isfinite(converted):
        raise PIC2DValidationError(f"{name} must be finite")
    return converted


def _positive(name: str, value: object) -> float:
    converted = _finite(name, value)
    if converted <= 0.0:
        raise PIC2DValidationError(f"{name} must be positive")
    return converted


def _nonnegative(name: str, value: object) -> float:
    converted = _finite(name, value)
    if converted < 0.0:
        raise PIC2DValidationError(f"{name} must be non-negative")
    return converted


def _integer(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    converted = int(value)
    if converted < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return converted


@dataclass(frozen=True, slots=True)
class ChannelGeometry:
    """Axisymmetric channel: straight bore, then a linear divergent exit cone.

    ``wall_radius_m(z)`` is ``bore_radius_m`` for ``z <= cone_start_z_m`` and
    grows linearly to ``exit_radius_m`` at ``z_max_m``.  The anode face is the
    plane ``z_min_m``; the channel exit plane is ``z_max_m``.

    v2.0 (plume block): when ``plume_radius_m``/``plume_length_m`` are set the
    domain is the L-shaped union of the channel and the plume box
    ``r <= plume_radius_m, z_max_m <= z <= z_max_m + plume_length_m``.  The
    wall radius jumps to ``plume_radius_m`` at the exit plane, so the channel
    walls and the thruster's front face (``z = z_max_m, r > exit_radius_m``)
    become internal boundaries of one bounding box; the far-field boundary is
    ``r = plume_radius_m`` (``z >= z_max_m``) and ``z = domain_z_max_m``.  The
    front face is a dielectric (surface charge) for
    ``r <= body_dielectric_radius_m`` and a grounded conductor beyond (the
    steel pole/magnet/shell stack of the P2 design starts at 4.4 mm).
    """

    bore_radius_m: float
    z_min_m: float
    z_max_m: float
    cone_start_z_m: float
    exit_radius_m: float
    plume_radius_m: float | None = None
    plume_length_m: float | None = None
    body_dielectric_radius_m: float | None = None
    inner_bore_radius_m: float = 0.0
    inner_dielectric_radius_m: float = 0.0

    def __post_init__(self) -> None:
        bore = _positive("bore_radius_m", self.bore_radius_m)
        z_min = _finite("z_min_m", self.z_min_m)
        z_max = _finite("z_max_m", self.z_max_m)
        cone = _finite("cone_start_z_m", self.cone_start_z_m)
        exit_radius = _positive("exit_radius_m", self.exit_radius_m)
        inner_bore = _nonnegative("inner_bore_radius_m", self.inner_bore_radius_m)
        inner_diel = _nonnegative("inner_dielectric_radius_m", self.inner_dielectric_radius_m)
        if not z_min < z_max:
            raise PIC2DValidationError("z_max_m must exceed z_min_m")
        if not z_min <= cone <= z_max:
            raise PIC2DValidationError("cone_start_z_m must lie within [z_min_m, z_max_m]")
        if cone == z_max and exit_radius != bore:
            raise PIC2DValidationError("a zero-length cone must keep exit_radius_m == bore_radius_m")
        if inner_bore > 0.0:
            if inner_bore >= min(bore, exit_radius):
                raise PIC2DValidationError(
                    "inner_bore_radius_m must be strictly less than min(bore_radius_m, exit_radius_m)"
                )
            if inner_diel > inner_bore:
                raise PIC2DValidationError(
                    "inner_dielectric_radius_m must not exceed inner_bore_radius_m"
                )
        elif inner_diel > 0.0:
            raise PIC2DValidationError("inner_dielectric_radius_m requires inner_bore_radius_m > 0")
        for name, value in (
            ("bore_radius_m", bore), ("z_min_m", z_min), ("z_max_m", z_max),
            ("cone_start_z_m", cone), ("exit_radius_m", exit_radius),
            ("inner_bore_radius_m", inner_bore), ("inner_dielectric_radius_m", inner_diel),
        ):
            object.__setattr__(self, name, value)
        if (self.plume_radius_m is None) != (self.plume_length_m is None):
            raise PIC2DValidationError("plume_radius_m and plume_length_m must be given together")
        if self.plume_radius_m is not None:
            plume_radius = _positive("plume_radius_m", self.plume_radius_m)
            plume_length = _positive("plume_length_m", self.plume_length_m)
            if plume_radius <= max(bore, exit_radius):
                raise PIC2DValidationError("plume_radius_m must exceed max(bore_radius_m, exit_radius_m) (the front face needs a finite width)")
            object.__setattr__(self, "plume_radius_m", plume_radius)
            object.__setattr__(self, "plume_length_m", plume_length)
            body = exit_radius if self.body_dielectric_radius_m is None else _positive("body_dielectric_radius_m", self.body_dielectric_radius_m)
            if not exit_radius <= body <= plume_radius:
                raise PIC2DValidationError("body_dielectric_radius_m must lie within [exit_radius_m, plume_radius_m]")
            object.__setattr__(self, "body_dielectric_radius_m", body)
        elif self.body_dielectric_radius_m is not None:
            raise PIC2DValidationError("body_dielectric_radius_m requires a plume region")

    @property
    def has_plume(self) -> bool:
        return self.plume_radius_m is not None

    @property
    def is_annular(self) -> bool:
        return self.inner_bore_radius_m > 0.0

    @property
    def max_radius_m(self) -> float:
        return max(self.bore_radius_m, self.exit_radius_m) if self.plume_radius_m is None else self.plume_radius_m

    @property
    def domain_z_max_m(self) -> float:
        """End of the simulated domain (the channel exit plane without a plume)."""

        return self.z_max_m if self.plume_length_m is None else self.z_max_m + self.plume_length_m

    @property
    def length_m(self) -> float:
        """Axial extent of the simulated domain (channel + plume)."""

        return self.domain_z_max_m - self.z_min_m

    @property
    def channel_length_m(self) -> float:
        return self.z_max_m - self.z_min_m

    def wall_radius_m(self, z_m: np.ndarray | float) -> np.ndarray:
        z = np.asarray(z_m, dtype=np.float64)
        if self.cone_start_z_m >= self.z_max_m:
            radius = np.full_like(z, self.bore_radius_m)
        else:
            slope = (self.exit_radius_m - self.bore_radius_m) / (self.z_max_m - self.cone_start_z_m)
            radius = self.bore_radius_m + slope * np.clip(z - self.cone_start_z_m, 0.0, self.z_max_m - self.cone_start_z_m)
        if self.plume_radius_m is not None:
            radius = np.where(z >= self.z_max_m, self.plume_radius_m, radius)
        return radius

    def to_dict(self) -> dict[str, float]:
        record: dict[str, float] = {
            "bore_radius_m": self.bore_radius_m,
            "z_min_m": self.z_min_m,
            "z_max_m": self.z_max_m,
            "cone_start_z_m": self.cone_start_z_m,
            "exit_radius_m": self.exit_radius_m,
        }
        if self.plume_radius_m is not None:
            # (keys present only with a plume, so channel-only config identities are unchanged)
            record["plume_radius_m"] = self.plume_radius_m
            record["plume_length_m"] = float(self.plume_length_m)
            record["body_dielectric_radius_m"] = float(self.body_dielectric_radius_m)
        if self.inner_bore_radius_m > 0.0:
            # (keys present only for annular channels, so cylindrical CFT identities are unchanged)
            record["inner_bore_radius_m"] = self.inner_bore_radius_m
            if self.inner_dielectric_radius_m > 0.0:
                record["inner_dielectric_radius_m"] = self.inner_dielectric_radius_m
        return record


@dataclass(frozen=True, slots=True)
class Grid2D:
    """Uniform node-centred (r,z) mesh over the geometry bounding box."""

    geometry: ChannelGeometry
    radial_cells: int
    axial_cells: int

    def __post_init__(self) -> None:
        nr = _integer("radial_cells", self.radial_cells, 2)
        nz = _integer("axial_cells", self.axial_cells, 2)
        object.__setattr__(self, "radial_cells", nr)
        object.__setattr__(self, "axial_cells", nz)
        if not isfinite(self.dr_m) or self.dr_m <= 0.0 or not isfinite(self.dz_m) or self.dz_m <= 0.0:
            raise PIC2DValidationError("grid spacing must be finite and positive")
        # The straight bore radius must lie on a radial grid line so the
        # straight dielectric wall is represented exactly (no staircase there).
        bore_index = self.geometry.bore_radius_m / self.dr_m
        if abs(bore_index - round(bore_index)) > 1.0e-9 or round(bore_index) < 1:
            raise PIC2DValidationError(
                "bore_radius_m must be an integer number (>=1) of radial cells"
            )
        if self.geometry.inner_bore_radius_m > 0.0:
            inner_index = self.geometry.inner_bore_radius_m / self.dr_m
            if (
                abs(inner_index - round(inner_index)) > 1.0e-9
                or round(inner_index) < 1
                or round(inner_index) >= round(bore_index)
            ):
                raise PIC2DValidationError(
                    "inner_bore_radius_m must be an integer number (>=1) of radial cells strictly below bore_radius_m"
                )
            if self.geometry.inner_dielectric_radius_m > 0.0:
                inner_diel_index = self.geometry.inner_dielectric_radius_m / self.dr_m
                if (
                    abs(inner_diel_index - round(inner_diel_index)) > 1.0e-9
                    or round(inner_diel_index) < 1
                    or round(inner_diel_index) > round(inner_index)
                ):
                    raise PIC2DValidationError(
                        "inner_dielectric_radius_m must be an integer number (>=1) of radial cells within inner_bore_radius_m"
                    )
        if self.geometry.has_plume:
            # v2.0: the exit plane, the exit lip and the dielectric/conductor split of the
            # front face must lie on grid lines so the L-shaped domain is represented exactly.
            for name, value, spacing in (
                ("z_max_m (channel exit plane)", self.geometry.channel_length_m, self.dz_m),
                ("exit_radius_m", self.geometry.exit_radius_m, self.dr_m),
                ("body_dielectric_radius_m", float(self.geometry.body_dielectric_radius_m), self.dr_m),
            ):
                index = value / spacing
                if abs(index - round(index)) > 1.0e-9 or round(index) < 1:
                    raise PIC2DValidationError(f"{name} must be an integer number of cells for a plume domain")

    @property
    def dr_m(self) -> float:
        return self.geometry.max_radius_m / self.radial_cells

    @property
    def dz_m(self) -> float:
        return self.geometry.length_m / self.axial_cells

    @property
    def node_shape(self) -> tuple[int, int]:
        return (self.radial_cells + 1, self.axial_cells + 1)

    @property
    def cell_shape(self) -> tuple[int, int]:
        return (self.radial_cells, self.axial_cells)

    @property
    def r_m(self) -> np.ndarray:
        return np.arange(self.radial_cells + 1, dtype=np.float64) * self.dr_m

    @property
    def z_m(self) -> np.ndarray:
        return self.geometry.z_min_m + np.arange(self.axial_cells + 1, dtype=np.float64) * self.dz_m

    def to_dict(self) -> dict[str, object]:
        return {
            "geometry": self.geometry.to_dict(),
            "radial_cells": self.radial_cells,
            "axial_cells": self.axial_cells,
            "dr_m": self.dr_m,
            "dz_m": self.dz_m,
            "layout": "radial-major; values[r_index][z_index]",
        }


@dataclass(frozen=True, slots=True)
class Species2D:
    """One kinetic macro-particle species with a uniform macro weight."""

    name: str
    charge_c: float
    mass_kg: float
    macro_weight: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PIC2DValidationError("species name must be non-empty")
        charge = _finite("charge_c", self.charge_c)
        if charge == 0.0:
            raise PIC2DValidationError("kinetic species charge must be nonzero")
        object.__setattr__(self, "charge_c", charge)
        object.__setattr__(self, "mass_kg", _positive("mass_kg", self.mass_kg))
        object.__setattr__(self, "macro_weight", _positive("macro_weight", self.macro_weight))

    @property
    def charge_to_mass(self) -> float:
        return self.charge_c / self.mass_kg

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "charge_c": self.charge_c,
            "mass_kg": self.mass_kg,
            "macro_weight": self.macro_weight,
        }


def electron_species(macro_weight: float) -> Species2D:
    return Species2D("e-", -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, macro_weight)


def xenon_ion_species(macro_weight: float) -> Species2D:
    return Species2D("Xe+", ELEMENTARY_CHARGE_C, XENON_MASS_KG, macro_weight)


@dataclass(slots=True)
class ParticleArrays:
    """Structure-of-arrays particle state for one species (CPU reference).

    ``r_m``/``z_m`` are cylindrical positions.  ``vr``, ``vt``, ``vz`` are the
    radial, azimuthal and axial velocity components in the particle's own
    meridional frame.  In the leapfrog cycle the stored velocity is
    ``v^(n-1/2)`` at position ``x^n``.
    """

    r_m: np.ndarray
    z_m: np.ndarray
    vr_m_per_s: np.ndarray
    vt_m_per_s: np.ndarray
    vz_m_per_s: np.ndarray
    charge_state: np.ndarray | None = None
    weight_mult: np.ndarray | None = None

    def __post_init__(self) -> None:
        arrays = [
            np.ascontiguousarray(np.asarray(values, dtype=np.float64))
            for values in (self.r_m, self.z_m, self.vr_m_per_s, self.vt_m_per_s, self.vz_m_per_s)
        ]
        (self.r_m, self.z_m, self.vr_m_per_s, self.vt_m_per_s, self.vz_m_per_s) = arrays
        if self.charge_state is not None:
            self.charge_state = np.ascontiguousarray(np.asarray(self.charge_state, dtype=np.int32))
        if self.weight_mult is not None:
            self.weight_mult = np.ascontiguousarray(np.asarray(self.weight_mult, dtype=np.float64))
        self.validate()

    def validate(self) -> None:
        arrays = (self.r_m, self.z_m, self.vr_m_per_s, self.vt_m_per_s, self.vz_m_per_s)
        if any(values.ndim != 1 for values in arrays):
            raise PIC2DValidationError("particle arrays must be one-dimensional")
        if len({values.shape[0] for values in arrays}) != 1:
            raise PIC2DValidationError("particle arrays must have equal length")
        if any(not np.isfinite(values).all() for values in arrays):
            raise PIC2DValidationError("particle state must contain only finite values")
        if self.r_m.size and np.any(self.r_m < 0.0):
            raise PIC2DValidationError("particle radius must be non-negative")
        if self.charge_state is not None:
            if self.charge_state.ndim != 1 or self.charge_state.shape[0] != self.r_m.shape[0]:
                raise PIC2DValidationError("charge_state must be a 1-D array matching particle count")
            if self.charge_state.size and np.any(self.charge_state < 1):
                raise PIC2DValidationError("particle charge_state must be >= 1")
        if self.weight_mult is not None:
            if self.weight_mult.ndim != 1 or self.weight_mult.shape[0] != self.r_m.shape[0]:
                raise PIC2DValidationError("weight_mult must be a 1-D array matching particle count")
            if self.weight_mult.size and (not np.isfinite(self.weight_mult).all() or np.any(self.weight_mult <= 0.0)):
                raise PIC2DValidationError("particle weight_mult must be finite and strictly positive")

    @property
    def count(self) -> int:
        return int(self.r_m.shape[0])

    @classmethod
    def empty(cls) -> "ParticleArrays":
        zeros = np.zeros(0, dtype=np.float64)
        return cls(zeros, zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy())

    def copy(self) -> "ParticleArrays":
        return ParticleArrays(
            self.r_m.copy(), self.z_m.copy(), self.vr_m_per_s.copy(),
            self.vt_m_per_s.copy(), self.vz_m_per_s.copy(),
            None if self.charge_state is None else self.charge_state.copy(),
            None if self.weight_mult is None else self.weight_mult.copy(),
        )

    def select(self, mask: np.ndarray) -> "ParticleArrays":
        return ParticleArrays(
            self.r_m[mask], self.z_m[mask], self.vr_m_per_s[mask],
            self.vt_m_per_s[mask], self.vz_m_per_s[mask],
            None if self.charge_state is None else self.charge_state[mask],
            None if self.weight_mult is None else self.weight_mult[mask],
        )

    def append(self, other: "ParticleArrays") -> "ParticleArrays":
        if self.charge_state is None and other.charge_state is None:
            q_out = None
        else:
            q_self = np.ones(self.count, dtype=np.int32) if self.charge_state is None else self.charge_state
            q_other = np.ones(other.count, dtype=np.int32) if other.charge_state is None else other.charge_state
            q_out = np.concatenate((q_self, q_other))
        if self.weight_mult is None and other.weight_mult is None:
            w_out = None
        else:
            w_self = np.ones(self.count, dtype=np.float64) if self.weight_mult is None else self.weight_mult
            w_other = np.ones(other.count, dtype=np.float64) if other.weight_mult is None else other.weight_mult
            w_out = np.concatenate((w_self, w_other))
        return ParticleArrays(
            np.concatenate((self.r_m, other.r_m)),
            np.concatenate((self.z_m, other.z_m)),
            np.concatenate((self.vr_m_per_s, other.vr_m_per_s)),
            np.concatenate((self.vt_m_per_s, other.vt_m_per_s)),
            np.concatenate((self.vz_m_per_s, other.vz_m_per_s)),
            q_out,
            w_out,
        )

    def speed_squared(self) -> np.ndarray:
        return self.vr_m_per_s**2 + self.vt_m_per_s**2 + self.vz_m_per_s**2


@dataclass(frozen=True, slots=True)
class PoissonConfig2D:
    """Field-solve method; every path publishes only against a recomputed true residual.

    * ``direct``: exact block-Thomas factorisation on the host (columns blocked
      along z); identical on the CPU and Warp backends.
    * ``device-direct``: exact block-Thomas on the device (rows blocked along r,
      one CUDA graph, no host synchronisation); the CPU backend maps it to
      ``direct``.  Agrees with ``direct`` to roundoff, not bitwise.
    * ``pcg``: Jacobi preconditioned conjugate gradient (host or device).
    * ``device-mg`` (poisson_gmg_v1): geometric multigrid with a FIXED number of
      V(mg_pre_sweeps, mg_post_sweeps) cycles of damped Jacobi (``mg_omega``),
      operator-dependent transfers and Galerkin coarse operators down to a dense
      coarsest solve (``poisson_mg.py`` / ``warp_poisson_mg.py``); warm-started from
      the previous potential; graph-capturable.  Convergence is not iterated on but
      verified against the same contract (every step on the device, read at each host
      sync) and the run stops fail-closed if a fixed-count solve misses it.  The CPU
      backend runs the same cycles in numpy.  The ``mg_*`` parameters enter the
      configuration identity only for this method, so every existing identity is
      unchanged; a different solver is a different ``config_sha256``.

    The contract is ``true residual <= max(absolute_tolerance, relative_tolerance * |rhs|)``.
    """

    method: Literal["direct", "device-direct", "pcg", "device-mg"] = "direct"
    relative_tolerance: float = 1.0e-10
    absolute_tolerance: float = 0.0
    max_iterations: int = 20_000
    preconditioner: Literal["jacobi"] = "jacobi"
    # device-mg (poisson_gmg_v1) parameters; ignored (and absent from the identity) for other methods
    mg_cycles: int = 14
    mg_pre_sweeps: int = 2
    mg_post_sweeps: int = 2
    mg_omega: float = 0.8
    mg_coarsest_max_unknowns: int = 1024
    # Optional bounded residual-controlled V-cycle batching (None = fixed mg_cycles; omitted from to_dict when None)
    mg_batch_cycles: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative_tolerance", _positive("relative_tolerance", self.relative_tolerance))
        object.__setattr__(self, "absolute_tolerance", _nonnegative("absolute_tolerance", self.absolute_tolerance))
        object.__setattr__(self, "max_iterations", _integer("max_iterations", self.max_iterations, 1))
        if self.preconditioner != "jacobi":
            raise PIC2DValidationError("only the Jacobi preconditioner is implemented")
        if self.method not in ("direct", "device-direct", "pcg", "device-mg"):
            raise PIC2DValidationError("Poisson method must be 'direct', 'device-direct', 'pcg' or 'device-mg'")
        object.__setattr__(self, "mg_cycles", _integer("mg_cycles", self.mg_cycles, 1))
        object.__setattr__(self, "mg_pre_sweeps", _integer("mg_pre_sweeps", self.mg_pre_sweeps, 0))
        object.__setattr__(self, "mg_post_sweeps", _integer("mg_post_sweeps", self.mg_post_sweeps, 0))
        object.__setattr__(self, "mg_coarsest_max_unknowns", _integer("mg_coarsest_max_unknowns", self.mg_coarsest_max_unknowns, 1))
        if self.mg_batch_cycles is not None:
            batch = _integer("mg_batch_cycles", self.mg_batch_cycles, 1)
            if batch > self.mg_cycles:
                raise PIC2DValidationError("mg_batch_cycles must be <= mg_cycles")
            object.__setattr__(self, "mg_batch_cycles", batch)
        omega = self.mg_omega
        if isinstance(omega, bool) or not isinstance(omega, (int, float)) or not isfinite(omega) or not (0.0 < omega <= 1.0):
            raise PIC2DValidationError("mg_omega must lie in (0, 1]")
        object.__setattr__(self, "mg_omega", float(omega))
        if self.method == "device-mg" and self.mg_pre_sweeps + self.mg_post_sweeps == 0:
            raise PIC2DValidationError("device-mg needs at least one smoothing sweep per level")

    def to_dict(self) -> dict[str, object]:
        record: dict[str, object] = {
            "method": self.method,
            "relative_tolerance": self.relative_tolerance,
            "absolute_tolerance": self.absolute_tolerance,
            "max_iterations": self.max_iterations,
            "preconditioner": self.preconditioner,
        }
        if self.method == "device-mg":
            mg: dict[str, object] = {
                "cycles": self.mg_cycles,
                "pre_sweeps": self.mg_pre_sweeps,
                "post_sweeps": self.mg_post_sweeps,
                "omega": self.mg_omega,
                "coarsest_max_unknowns": self.mg_coarsest_max_unknowns,
            }
            if self.mg_batch_cycles is not None:
                mg["batch_cycles"] = self.mg_batch_cycles
            record["multigrid"] = mg
        return record


@dataclass(frozen=True, slots=True)
class StabilityLimits:
    """Fail-closed explicit-PIC admission thresholds."""

    max_omega_pe_dt: float = 0.2
    max_omega_ce_dt: float = 0.2
    max_cell_debye_ratio: float = 1.0
    max_particle_courant: float = 1.0
    max_collision_probability: float = 0.1

    def __post_init__(self) -> None:
        for name in (
            "max_omega_pe_dt", "max_omega_ce_dt", "max_cell_debye_ratio",
            "max_particle_courant", "max_collision_probability",
        ):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))
        if self.max_collision_probability >= 1.0:
            raise PIC2DValidationError("max_collision_probability must be < 1")

    def to_dict(self) -> dict[str, float]:
        return {
            "max_omega_pe_dt": self.max_omega_pe_dt,
            "max_omega_ce_dt": self.max_omega_ce_dt,
            "max_cell_debye_ratio": self.max_cell_debye_ratio,
            "max_particle_courant": self.max_particle_courant,
            "max_collision_probability": self.max_collision_probability,
        }


@dataclass(frozen=True, slots=True)
class StabilityReport2D:
    """Published explicit-PIC metrics; ``violations`` is empty when admitted."""

    dt_s: float
    reference_density_per_m3: float
    reference_electron_temperature_ev: float
    max_b_t: float
    omega_pe_rad_per_s: float
    omega_pe_dt: float
    omega_ce_rad_per_s: float
    omega_ce_dt: float
    debye_length_m: float
    cell_debye_ratio: float
    max_electron_speed_m_per_s: float
    particle_courant: float
    max_collision_probability: float
    violations: tuple[str, ...]

    @property
    def stable(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict[str, object]:
        return {
            "dt_s": self.dt_s,
            "reference_density_per_m3": self.reference_density_per_m3,
            "reference_electron_temperature_ev": self.reference_electron_temperature_ev,
            "max_b_t": self.max_b_t,
            "omega_pe_rad_per_s": self.omega_pe_rad_per_s,
            "omega_pe_dt": self.omega_pe_dt,
            "omega_ce_rad_per_s": self.omega_ce_rad_per_s,
            "omega_ce_dt": self.omega_ce_dt,
            "debye_length_m": self.debye_length_m,
            "cell_debye_ratio": self.cell_debye_ratio,
            "max_electron_speed_m_per_s": self.max_electron_speed_m_per_s,
            "particle_courant": self.particle_courant,
            "max_collision_probability": self.max_collision_probability,
            "violations": list(self.violations),
            "stable": self.stable,
        }


def stability_report(
    grid: Grid2D,
    dt_s: float,
    *,
    reference_density_per_m3: float,
    reference_electron_temperature_ev: float,
    max_b_t: float,
    max_electron_energy_ev: float,
    max_collision_probability: float = 0.0,
    limits: StabilityLimits = StabilityLimits(),
    relax_omega_pe: bool = False,
    relax_debye: bool = False,
    relax_omega_ce: bool = False,
    min_dr_m: float | None = None,
    min_dz_m: float | None = None,
    max_dr_m: float | None = None,
    max_dz_m: float | None = None,
) -> StabilityReport2D:
    """Evaluate explicit-PIC gates for a configured or observed state.

    Every metric must be finite; a nonfinite metric raises rather than
    publishing a partial report.  The report is a necessary admission gate,
    not proof that sheaths, gyro-orbits, or mean free paths are resolved.
    """

    dt = _positive("dt_s", dt_s)
    density = _nonnegative("reference_density_per_m3", reference_density_per_m3)
    temperature = _positive("reference_electron_temperature_ev", reference_electron_temperature_ev)
    b_max = _nonnegative("max_b_t", max_b_t)
    energy = _positive("max_electron_energy_ev", max_electron_energy_ev)
    probability = _nonnegative("max_collision_probability", max_collision_probability)
    omega_pe = sqrt(density * ELEMENTARY_CHARGE_C**2 / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG))
    omega_ce = ELEMENTARY_CHARGE_C * b_max / ELECTRON_MASS_KG
    if density > 0.0:
        debye = sqrt(EPSILON_0_F_PER_M * temperature * EV_J / (density * ELEMENTARY_CHARGE_C**2))
    else:
        debye = float("inf")
    eff_max_dr = grid.dr_m if max_dr_m is None else _positive("max_dr_m", max_dr_m)
    eff_max_dz = grid.dz_m if max_dz_m is None else _positive("max_dz_m", max_dz_m)
    eff_min_dr = grid.dr_m if min_dr_m is None else _positive("min_dr_m", min_dr_m)
    eff_min_dz = grid.dz_m if min_dz_m is None else _positive("min_dz_m", min_dz_m)
    cell = max(eff_max_dr, eff_max_dz)
    cell_ratio = 0.0 if not isfinite(debye) else cell / debye
    gamma = 1.0 + energy * EV_J / (ELECTRON_MASS_KG * LIGHT_SPEED_M_PER_S**2)
    speed = LIGHT_SPEED_M_PER_S * sqrt(1.0 - gamma**-2)
    courant = speed * dt / min(eff_min_dr, eff_min_dz)
    metrics = (omega_pe * dt, omega_ce * dt, cell_ratio, courant, probability)
    if any(not isfinite(value) for value in metrics):
        raise PIC2DValidationError("stability metrics are not finite")
    violations: list[str] = []
    if not relax_omega_pe and omega_pe * dt > limits.max_omega_pe_dt:
        violations.append("plasma-frequency timestep limit exceeded")
    if not relax_omega_ce and omega_ce * dt > limits.max_omega_ce_dt:
        violations.append("cyclotron timestep limit exceeded")
    if not relax_debye and cell_ratio > limits.max_cell_debye_ratio:
        violations.append("cell size exceeds the Debye-length limit")
    if courant > limits.max_particle_courant:
        violations.append("particle Courant limit exceeded")
    if probability > limits.max_collision_probability:
        violations.append("null-collision probability limit exceeded")
    return StabilityReport2D(
        dt, density, temperature, b_max, omega_pe, omega_pe * dt, omega_ce, omega_ce * dt,
        debye if isfinite(debye) else float("inf"), cell_ratio, speed, courant, probability,
        tuple(violations),
    )


def require_stable(report: StabilityReport2D) -> StabilityReport2D:
    if not report.stable:
        raise PIC2DStabilityError("stability gate rejected the run: " + "; ".join(report.violations))
    return report


@dataclass(frozen=True, slots=True)
class BoundaryPotentials:
    anode_v: float
    exit_v: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "anode_v", _finite("anode_v", self.anode_v))
        object.__setattr__(self, "exit_v", _finite("exit_v", self.exit_v))

    def to_dict(self) -> dict[str, float]:
        return {"anode_v": self.anode_v, "exit_v": self.exit_v}


@dataclass(frozen=True, slots=True)
class DielectricWallConfig:
    """Opt-in finite-permittivity dielectric wall with grounded outer backing.

    When ``enabled=True``, solid cells outside the channel plasma up to
    ``outer_radius_m`` (default: ``body_dielectric_radius_m`` for plume geometries,
    ``max_radius_m`` for channel-only geometries) enter the finite-volume Poisson
    operator with permittivity ``relative_permittivity * epsilon_0``, and the outer
    cylindrical backing boundary is held at Dirichlet ``backing_potential_v`` (0 V).
    When ``enabled=False`` (default), legacy zero-field Neumann walls are unchanged.
    """

    enabled: bool = False
    relative_permittivity: float = 9.8
    backing_potential_v: float = 0.0
    outer_radius_m: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise PIC2DValidationError("dielectric.enabled must be a bool")
        eps_r = _positive("relative_permittivity", self.relative_permittivity)
        if eps_r < 1.0:
            raise PIC2DValidationError("relative_permittivity must be >= 1.0")
        object.__setattr__(self, "relative_permittivity", eps_r)
        object.__setattr__(self, "backing_potential_v", _finite("backing_potential_v", self.backing_potential_v))
        if self.outer_radius_m is not None:
            object.__setattr__(self, "outer_radius_m", _positive("outer_radius_m", self.outer_radius_m))

    def to_dict(self) -> dict[str, object]:
        record: dict[str, object] = {
            "enabled": self.enabled,
            "relative_permittivity": self.relative_permittivity,
            "backing_potential_v": self.backing_potential_v,
        }
        if self.outer_radius_m is not None:
            record["outer_radius_m"] = self.outer_radius_m
        return record


@dataclass(frozen=True, slots=True)
class FieldSchemeConfig:
    """Opt-in energy-conserving gather (Lewis 1970) and semi-implicit ECsim
    stabilisation (Barnes 2021 / Lapenta 2017 / Marks & Gorodetsky 2025).

    * ``gather="mc"``: legacy momentum-conserving bilinear gather of nodal E.
    * ``gather="ec"``: Lewis (1970) energy-conserving staggered edge-field gather
      (exact negative gradient of bilinear potential ``phi_h``), eliminating
      finite-grid numerical heating for ``dx / lambda_D > pi``.
    * ``semi_implicit_c``: dimensionless Barnes/ECsim dielectric susceptibility
      weight ``C >= 0`` multiplying edge conductances by ``1 + C * dt^2 * omega_pe^2``.
      ``C = 0`` is standard explicit Poisson; ``C = 0.25..0.5`` stabilises plasma
      oscillations for ``omega_pe * dt > 1``.
    * ``relax_explicit_stability_gates``: when True, exempts EC-PIC from the
      explicit Debye-length gate and ECsim from the explicit ``omega_pe * dt`` gate.
    * ``exact_ecsim``: when True, enables Full Exact Energy-Conserving ECsim
      (implicit-midpoint Boris predictor, magnetically-weighted mass matrix /
      conductances, predicted midpoint current divergence, and implicit-midpoint
      electron push ``v_bar = alpha (v^n + 0.5 dt q/m E^{n+theta})``,
      ``v^{n+1} = 2 v_bar - v^n``, ``x^{n+1} = x^n + v_bar dt``).
    * ``implicit_theta``: implicitness parameter ``theta in [0.5, 1.0]`` used
      when ``exact_ecsim=True`` (``0.5`` = exact energy conservation; ``> 0.5``
      adds controlled high-frequency damping).
    * ``ecsim_solver``: GPU/CPU linear solver selection for ECsim:
      ``"auto"`` (legacy ``pcg`` for modified-Poisson, ``mg`` for ``exact_ecsim``),
      ``"pcg"`` (Jacobi-PCG), ``"mg"`` (CUDA-graphed FP32/FP64 ``WarpECsimMG``),
      or ``"mass-matrix"`` (exact particle-level matrix-free ``M_imp`` Krylov
      preconditioned by ``WarpECsimMG``).
    """

    gather: Literal["mc", "ec"] = "mc"
    semi_implicit_c: float = 0.0
    relax_explicit_stability_gates: bool = False
    exact_ecsim: bool = False
    implicit_theta: float = 0.5
    ecsim_solver: Literal["auto", "pcg", "mg", "mass-matrix"] = "auto"
    shape_order: Literal[1, 2] = 1
    pusher_mode: Literal["boris", "exact_angle", "subcycled"] = "boris"
    max_sub_omega_ce_dt: float = 0.2
    max_substeps: int = 16

    def __post_init__(self) -> None:
        if self.gather not in ("mc", "ec"):
            raise PIC2DValidationError("field_scheme.gather must be 'mc' or 'ec'")
        object.__setattr__(self, "semi_implicit_c", _nonnegative("semi_implicit_c", self.semi_implicit_c))
        if not isinstance(self.relax_explicit_stability_gates, bool):
            raise PIC2DValidationError("relax_explicit_stability_gates must be a bool")
        if not isinstance(self.exact_ecsim, bool):
            raise PIC2DValidationError("exact_ecsim must be a bool")
        theta = self.implicit_theta
        if isinstance(theta, bool) or not isinstance(theta, (int, float)) or not isfinite(theta) or not (0.5 <= theta <= 1.0):
            raise PIC2DValidationError("implicit_theta must lie in [0.5, 1.0]")
        object.__setattr__(self, "implicit_theta", float(theta))
        if self.ecsim_solver not in ("auto", "pcg", "mg", "mass-matrix"):
            raise PIC2DValidationError("ecsim_solver must be 'auto', 'pcg', 'mg', or 'mass-matrix'")
        if self.exact_ecsim and self.gather != "ec":
            raise PIC2DValidationError("exact_ecsim=True requires gather='ec'")
        if isinstance(self.shape_order, bool) or self.shape_order not in (1, 2):
            raise PIC2DValidationError("shape_order must be 1 (CIC) or 2 (TSC quadratic B-spline)")
        if self.pusher_mode not in ("boris", "exact_angle", "subcycled"):
            raise PIC2DValidationError("pusher_mode must be 'boris', 'exact_angle', or 'subcycled'")
        object.__setattr__(self, "max_sub_omega_ce_dt", _positive("max_sub_omega_ce_dt", self.max_sub_omega_ce_dt))
        object.__setattr__(self, "max_substeps", _integer("max_substeps", self.max_substeps, 1))

    @property
    def active(self) -> bool:
        return (
            self.gather != "mc"
            or self.semi_implicit_c > 0.0
            or self.exact_ecsim
            or self.shape_order != 1
            or self.pusher_mode != "boris"
        )

    def to_dict(self) -> dict[str, object]:
        record: dict[str, object] = {
            "gather": self.gather,
            "semi_implicit_c": self.semi_implicit_c,
        }
        if self.relax_explicit_stability_gates:
            record["relax_explicit_stability_gates"] = True
        if self.exact_ecsim:
            record["exact_ecsim"] = True
            record["implicit_theta"] = self.implicit_theta
        if self.ecsim_solver != "auto":
            record["ecsim_solver"] = self.ecsim_solver
        if self.shape_order != 1:
            record["shape_order"] = self.shape_order
        if self.pusher_mode != "boris":
            record["pusher_mode"] = self.pusher_mode
            if self.pusher_mode == "subcycled":
                record["max_sub_omega_ce_dt"] = self.max_sub_omega_ce_dt
                record["max_substeps"] = self.max_substeps
        return record


__all__ = [
    "BOLTZMANN_J_PER_K",
    "BoundaryPotentials",
    "ChannelGeometry",
    "DielectricWallConfig",
    "ELECTRON_MASS_KG",
    "ELEMENTARY_CHARGE_C",
    "EPSILON_0_F_PER_M",
    "EV_J",
    "FieldSchemeConfig",
    "Grid2D",
    "LIGHT_SPEED_M_PER_S",
    "PIC2DConvergenceError",
    "PIC2DDeviceError",
    "PIC2DError",
    "PIC2DStabilityError",
    "PIC2DValidationError",
    "ParticleArrays",
    "PoissonConfig2D",
    "Species2D",
    "StabilityLimits",
    "StabilityReport2D",
    "XENON_MASS_KG",
    "electron_species",
    "require_stable",
    "stability_report",
    "xenon_ion_species",
]
