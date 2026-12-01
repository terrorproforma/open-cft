# ruff: noqa: SIM102  (nested single-condition ifs are kept deliberately inside Warp kernels)
"""Conservative phase-space particle merging & splitting (variable-weight macro-particles).

Implements exact conservative N-to-2 velocity-binned merging and 1-to-2 sparse-cell
splitting on both CPU (NumPy) and NVIDIA Warp (CPU / CUDA), following Vranic et al.
(2015, *Comput. Phys. Commun.* 191, 65-73) and PIConGPU (2024) cell-parallel resampling.

Conservation contract (proven algebraically and verified to machine precision):

* **N-to-2 merger** (:func:`merge_cluster_n_to_2`): given a cluster of ``N >= 3``
  particles in the same spatial cell, charge state, and velocity sub-bin with positive
  weights ``w_i``, positions ``x_i = (r_i, z_i)``, and velocities ``v_i = (v_r, v_t, v_z)``:

  .. math::
      W_{\\mathrm{tot}} = \\sum_{i=1}^{N} w_i, \\quad
      \\mathbf{x}_{\\mathrm{cm}} = \\frac{1}{W_{\\mathrm{tot}}} \\sum_i w_i \\mathbf{x}_i, \\quad
      \\mathbf{v}_{\\mathrm{cm}} = \\frac{1}{W_{\\mathrm{tot}}} \\sum_i w_i \\mathbf{v}_i,

  .. math::
      \\Delta v^2 = \\frac{1}{W_{\\mathrm{tot}}} \\sum_i w_i \\|\\mathbf{v}_i - \\mathbf{v}_{\\mathrm{cm}}\\|^2
      = e_{\\mathrm{mean}} - \\|\\mathbf{v}_{\\mathrm{cm}}\\|^2 \\ge 0.

  Emitting 2 particles with weights ``w_1 = w_2 = W_tot / 2``, positions
  ``x_1 = x_2 = x_cm``, and velocities
  ``v_1 = v_cm + sqrt(dv2) * u_hat``, ``v_2 = v_cm - sqrt(dv2) * u_hat`` (for any unit
  vector ``u_hat``, chosen along the principal variance direction of the 3x3 weighted
  velocity covariance matrix with isotropic fallback to ``(v_0 - v_cm) / |v_0 - v_cm|``)
  conserves:

  1. total weight (and charge ``q * W_tot``): ``w_1 + w_2 = W_tot``;
  2. center-of-mass position (inside the same convex cell): ``w_1 x_1 + w_2 x_2 = W_tot x_cm``;
  3. all 3 momentum components: ``w_1 v_1 + w_2 v_2 = W_tot v_cm``;
  4. total kinetic energy:
     ``w_1 |v_1|^2 + w_2 |v_2|^2 = W_tot (|v_cm|^2 + dv2) = sum_i w_i |v_i|^2``.

* **1-to-2 splitter** (:func:`split_sparse_cells`): in sparse ``(cell, charge_state)``
  groups with ``0 < count < target_ppc_min``, splits the heaviest eligible particles
  (``weight >= 2 * min_weight``) into two equal-weight particles ``w / 2`` with identical
  velocity and symmetric cell-bounded position offset ``(r ± dr_off, z ± dz_off)``,
  conserving total weight, charge, 3D momentum, kinetic energy, and center-of-mass
  position identically while keeping both children inside the parent spatial cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real
from typing import Any

import numpy as np

from .mesh import cell_index
from .models import (
    Grid2D,
    ParticleArrays,
    PIC2DDeviceError,
    PIC2DValidationError,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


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


def _integer(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    converted = int(value)
    if converted < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return converted


# --------------------------------------------------------------------------- data contracts


@dataclass(slots=True)
class WeightedParticleArrays:
    """Structure-of-arrays variable-weight macro-particle state.

    Extends :class:`ParticleArrays` with per-particle positive ``weight`` (real
    particles represented per macro-particle) and integer ``charge_state >= 1``.
    """

    r_m: np.ndarray
    z_m: np.ndarray
    vr_m_per_s: np.ndarray
    vt_m_per_s: np.ndarray
    vz_m_per_s: np.ndarray
    weight: np.ndarray
    charge_state: np.ndarray | None = None

    def __post_init__(self) -> None:
        arrays = [
            np.ascontiguousarray(np.asarray(values, dtype=np.float64))
            for values in (
                self.r_m,
                self.z_m,
                self.vr_m_per_s,
                self.vt_m_per_s,
                self.vz_m_per_s,
                self.weight,
            )
        ]
        (
            self.r_m,
            self.z_m,
            self.vr_m_per_s,
            self.vt_m_per_s,
            self.vz_m_per_s,
            self.weight,
        ) = arrays
        if self.charge_state is None:
            self.charge_state = np.ones(self.r_m.shape[0], dtype=np.int32)
        else:
            self.charge_state = np.ascontiguousarray(np.asarray(self.charge_state, dtype=np.int32))
        self.validate()

    def validate(self) -> None:
        float_arrays = (
            self.r_m,
            self.z_m,
            self.vr_m_per_s,
            self.vt_m_per_s,
            self.vz_m_per_s,
            self.weight,
        )
        if any(values.ndim != 1 for values in float_arrays):
            raise PIC2DValidationError("weighted particle arrays must be one-dimensional")
        if len({values.shape[0] for values in float_arrays}) != 1:
            raise PIC2DValidationError("weighted particle arrays must have equal length")
        if any(not np.isfinite(values).all() for values in float_arrays):
            raise PIC2DValidationError("weighted particle state must contain only finite values")
        if self.r_m.size and np.any(self.r_m < 0.0):
            raise PIC2DValidationError("particle radius must be non-negative")
        if self.weight.size and np.any(self.weight <= 0.0):
            raise PIC2DValidationError("particle weight must be strictly positive")
        assert self.charge_state is not None
        if self.charge_state.ndim != 1 or self.charge_state.shape[0] != self.r_m.shape[0]:
            raise PIC2DValidationError("charge_state must be a 1-D array matching particle count")
        if self.charge_state.size and np.any(self.charge_state < 1):
            raise PIC2DValidationError("particle charge_state must be >= 1")

    @property
    def count(self) -> int:
        return int(self.r_m.shape[0])

    @property
    def total_weight(self) -> float:
        return float(np.sum(self.weight))

    @classmethod
    def empty(cls) -> WeightedParticleArrays:
        zeros = np.zeros(0, dtype=np.float64)
        return cls(
            zeros,
            zeros.copy(),
            zeros.copy(),
            zeros.copy(),
            zeros.copy(),
            zeros.copy(),
            np.zeros(0, dtype=np.int32),
        )

    @classmethod
    def from_particle_arrays(
        cls,
        particles: ParticleArrays,
        weight: float | np.ndarray = 1.0,
    ) -> WeightedParticleArrays:
        """Promote a uniform-weight :class:`ParticleArrays` to variable-weight storage."""

        if isinstance(weight, (np.ndarray, list, tuple)):
            w_arr = np.ascontiguousarray(np.asarray(weight, dtype=np.float64))
        else:
            w_scalar = _positive("weight", weight)
            w_arr = np.full(particles.count, w_scalar, dtype=np.float64)
        q_arr = (
            np.ones(particles.count, dtype=np.int32)
            if particles.charge_state is None
            else particles.charge_state.copy()
        )
        return cls(
            r_m=particles.r_m.copy(),
            z_m=particles.z_m.copy(),
            vr_m_per_s=particles.vr_m_per_s.copy(),
            vt_m_per_s=particles.vt_m_per_s.copy(),
            vz_m_per_s=particles.vz_m_per_s.copy(),
            weight=w_arr,
            charge_state=q_arr,
        )

    def to_particle_arrays(self, *, include_charge_state: bool = True) -> ParticleArrays:
        """Project to :class:`ParticleArrays` (drops per-particle weights)."""

        assert self.charge_state is not None
        return ParticleArrays(
            r_m=self.r_m.copy(),
            z_m=self.z_m.copy(),
            vr_m_per_s=self.vr_m_per_s.copy(),
            vt_m_per_s=self.vt_m_per_s.copy(),
            vz_m_per_s=self.vz_m_per_s.copy(),
            charge_state=self.charge_state.copy() if include_charge_state else None,
        )

    def copy(self) -> WeightedParticleArrays:
        assert self.charge_state is not None
        return WeightedParticleArrays(
            self.r_m.copy(),
            self.z_m.copy(),
            self.vr_m_per_s.copy(),
            self.vt_m_per_s.copy(),
            self.vz_m_per_s.copy(),
            self.weight.copy(),
            self.charge_state.copy(),
        )

    def select(self, mask: np.ndarray) -> WeightedParticleArrays:
        assert self.charge_state is not None
        return WeightedParticleArrays(
            self.r_m[mask],
            self.z_m[mask],
            self.vr_m_per_s[mask],
            self.vt_m_per_s[mask],
            self.vz_m_per_s[mask],
            self.weight[mask],
            self.charge_state[mask],
        )

    def append(self, other: WeightedParticleArrays) -> WeightedParticleArrays:
        assert self.charge_state is not None
        assert other.charge_state is not None
        return WeightedParticleArrays(
            np.concatenate((self.r_m, other.r_m)),
            np.concatenate((self.z_m, other.z_m)),
            np.concatenate((self.vr_m_per_s, other.vr_m_per_s)),
            np.concatenate((self.vt_m_per_s, other.vt_m_per_s)),
            np.concatenate((self.vz_m_per_s, other.vz_m_per_s)),
            np.concatenate((self.weight, other.weight)),
            np.concatenate((self.charge_state, other.charge_state)),
        )

    def speed_squared(self) -> np.ndarray:
        return self.vr_m_per_s**2 + self.vt_m_per_s**2 + self.vz_m_per_s**2


@dataclass(frozen=True, slots=True)
class ResamplingConfig:
    """Configuration for conservative cell-level particle merging and splitting."""

    target_ppc_min: int = 16
    target_ppc_max: int = 128
    min_weight: float = 1.0
    max_weight_ratio: float = 100.0
    velocity_bins_per_axis: int = 2
    split_position_jitter_frac: float = 0.05

    def __post_init__(self) -> None:
        ppc_min = _integer("target_ppc_min", self.target_ppc_min, 0)
        ppc_max = _integer("target_ppc_max", self.target_ppc_max, 2)
        if ppc_min > ppc_max:
            raise PIC2DValidationError("target_ppc_min must be <= target_ppc_max")
        min_w = _positive("min_weight", self.min_weight)
        max_ratio = _finite("max_weight_ratio", self.max_weight_ratio)
        if max_ratio < 1.0:
            raise PIC2DValidationError("max_weight_ratio must be >= 1.0")
        vbins = _integer("velocity_bins_per_axis", self.velocity_bins_per_axis, 1)
        jitter = _finite("split_position_jitter_frac", self.split_position_jitter_frac)
        if not (0.0 <= jitter <= 0.5):
            raise PIC2DValidationError("split_position_jitter_frac must lie in [0.0, 0.5]")
        object.__setattr__(self, "target_ppc_min", ppc_min)
        object.__setattr__(self, "target_ppc_max", ppc_max)
        object.__setattr__(self, "min_weight", min_w)
        object.__setattr__(self, "max_weight_ratio", max_ratio)
        object.__setattr__(self, "velocity_bins_per_axis", vbins)
        object.__setattr__(self, "split_position_jitter_frac", jitter)

    def to_dict(self) -> dict[str, int | float]:
        return {
            "target_ppc_min": self.target_ppc_min,
            "target_ppc_max": self.target_ppc_max,
            "min_weight": self.min_weight,
            "max_weight_ratio": self.max_weight_ratio,
            "velocity_bins_per_axis": self.velocity_bins_per_axis,
            "split_position_jitter_frac": self.split_position_jitter_frac,
        }


_DEFAULT_CONFIG = ResamplingConfig()


@dataclass(frozen=True, slots=True)
class ResamplingResult:
    """Output state, merge/split counts, and exact conservation diagnostics."""

    particles: WeightedParticleArrays
    merged_in: int
    merged_out: int
    split_in: int
    split_out: int
    rel_weight_err: float
    rel_momentum_err: float
    rel_energy_err: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "output_count": self.particles.count,
            "merged_in": self.merged_in,
            "merged_out": self.merged_out,
            "split_in": self.split_in,
            "split_out": self.split_out,
            "rel_weight_err": self.rel_weight_err,
            "rel_momentum_err": self.rel_momentum_err,
            "rel_energy_err": self.rel_energy_err,
        }


# --------------------------------------------------------------------------- shared scalar math


def _conservation_errors(
    before: WeightedParticleArrays,
    after: WeightedParticleArrays,
) -> tuple[float, float, float]:
    """Compute relative conservation errors in total weight, 3D momentum, and kinetic energy."""

    if before.count == 0 and after.count == 0:
        return 0.0, 0.0, 0.0

    w_before = float(np.sum(before.weight))
    w_after = float(np.sum(after.weight))
    if w_before == 0.0:
        rel_w = 0.0 if w_after == 0.0 else float("inf")
    else:
        rel_w = abs(w_after - w_before) / w_before

    p_before = np.array(
        [
            float(np.sum(before.weight * before.vr_m_per_s)),
            float(np.sum(before.weight * before.vt_m_per_s)),
            float(np.sum(before.weight * before.vz_m_per_s)),
        ],
        dtype=np.float64,
    )
    p_after = np.array(
        [
            float(np.sum(after.weight * after.vr_m_per_s)),
            float(np.sum(after.weight * after.vt_m_per_s)),
            float(np.sum(after.weight * after.vz_m_per_s)),
        ],
        dtype=np.float64,
    )
    p_scale = float(np.sum(before.weight * np.sqrt(before.speed_squared())))
    dp_norm = float(np.linalg.norm(p_after - p_before))
    if p_scale == 0.0:
        rel_p = 0.0 if dp_norm == 0.0 else float("inf")
    else:
        rel_p = dp_norm / p_scale

    e_before = float(np.sum(before.weight * before.speed_squared()))
    e_after = float(np.sum(after.weight * after.speed_squared()))
    if e_before == 0.0:
        rel_e = 0.0 if e_after == 0.0 else float("inf")
    else:
        rel_e = abs(e_after - e_before) / e_before

    return rel_w, rel_p, rel_e


def _jacobi_principal_direction_cpu(
    c_rr: float,
    c_tt: float,
    c_zz: float,
    c_rt: float,
    c_rz: float,
    c_tz: float,
    dvr: np.ndarray,
    dvt: np.ndarray,
    dvz: np.ndarray,
) -> tuple[float, float, float]:
    """Deterministic 6-sweep 3x3 symmetric Jacobi principal eigenvector with isotropic fallback.

    Mirrors ``_jacobi_principal_direction_device`` identically so CPU and Warp select the
    same unit orientation vector ``u_hat`` (canonicalised sign) to machine precision.
    """

    a00 = float(c_rr)
    a11 = float(c_tt)
    a22 = float(c_zz)
    a01 = float(c_rt)
    a02 = float(c_rz)
    a12 = float(c_tz)

    v00, v01, v02 = 1.0, 0.0, 0.0
    v10, v11, v12 = 0.0, 1.0, 0.0
    v20, v21, v22 = 0.0, 0.0, 1.0

    scale = abs(a00) + abs(a11) + abs(a22)
    eps = 1.0e-30 * max(scale, 1.0)

    for _ in range(6):
        # Pair (0, 1)
        if abs(a01) > eps:
            tau = (a11 - a00) / (2.0 * a01)
            t = (1.0 / (tau + sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + sqrt(1.0 + tau * tau)))
            c = 1.0 / sqrt(1.0 + t * t)
            s = t * c
            a00 -= t * a01
            a11 += t * a01
            a01 = 0.0
            na02 = c * a02 - s * a12
            na12 = s * a02 + c * a12
            a02, a12 = na02, na12
            nv00, nv01 = c * v00 - s * v01, s * v00 + c * v01
            nv10, nv11 = c * v10 - s * v11, s * v10 + c * v11
            nv20, nv21 = c * v20 - s * v21, s * v20 + c * v21
            v00, v01, v10, v11, v20, v21 = nv00, nv01, nv10, nv11, nv20, nv21

        # Pair (0, 2)
        if abs(a02) > eps:
            tau = (a22 - a00) / (2.0 * a02)
            t = (1.0 / (tau + sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + sqrt(1.0 + tau * tau)))
            c = 1.0 / sqrt(1.0 + t * t)
            s = t * c
            a00 -= t * a02
            a22 += t * a02
            a02 = 0.0
            na01 = c * a01 - s * a12
            na12 = s * a01 + c * a12
            a01, a12 = na01, na12
            nv00, nv02 = c * v00 - s * v02, s * v00 + c * v02
            nv10, nv12 = c * v10 - s * v12, s * v10 + c * v12
            nv20, nv22 = c * v20 - s * v22, s * v20 + c * v22
            v00, v02, v10, v12, v20, v22 = nv00, nv02, nv10, nv12, nv20, nv22

        # Pair (1, 2)
        if abs(a12) > eps:
            tau = (a22 - a11) / (2.0 * a12)
            t = (1.0 / (tau + sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + sqrt(1.0 + tau * tau)))
            c = 1.0 / sqrt(1.0 + t * t)
            s = t * c
            a11 -= t * a12
            a22 += t * a12
            a12 = 0.0
            na01 = c * a01 - s * a02
            na02 = s * a01 + c * a02
            a01, a02 = na01, na02
            nv01, nv02 = c * v01 - s * v02, s * v01 + c * v02
            nv11, nv12 = c * v11 - s * v12, s * v11 + c * v12
            nv21, nv22 = c * v21 - s * v22, s * v21 + c * v22
            v01, v02, v11, v12, v21, v22 = nv01, nv02, nv11, nv12, nv21, nv22

    # Identify largest and second-largest eigenvalues
    if a00 >= a11 and a00 >= a22:
        lam1 = a00
        lam2 = max(a11, a22)
        ux, uy, uz = v00, v10, v20
    elif a11 >= a00 and a11 >= a22:
        lam1 = a11
        lam2 = max(a00, a22)
        ux, uy, uz = v01, v11, v21
    else:
        lam1 = a22
        lam2 = max(a00, a11)
        ux, uy, uz = v02, v12, v22

    # Isotropic / degenerate top-eigenvalue fallback: (v_k - v_cm) / |v_k - v_cm|
    if lam1 <= (1.0 + 1.0e-6) * max(lam2, 0.0):
        found = False
        for k in range(len(dvr)):
            dx = float(dvr[k])
            dy = float(dvt[k])
            dz = float(dvz[k])
            n2 = dx * dx + dy * dy + dz * dz
            if n2 > 0.0:
                inv_n = 1.0 / sqrt(n2)
                ux, uy, uz = dx * inv_n, dy * inv_n, dz * inv_n
                found = True
                break
        if not found:
            return 1.0, 0.0, 0.0

    norm = sqrt(ux * ux + uy * uy + uz * uz)
    if norm <= 0.0:
        return 1.0, 0.0, 0.0
    inv = 1.0 / norm
    ux, uy, uz = ux * inv, uy * inv, uz * inv
    # Canonical sign so +/- u_hat order is deterministic across CPU and GPU
    if ux < 0.0 or (ux == 0.0 and uy < 0.0) or (ux == 0.0 and uy == 0.0 and uz < 0.0):
        ux, uy, uz = -ux, -uy, -uz
    return ux, uy, uz


def _merge_indices_n_to_2_cpu(
    r: np.ndarray,
    z: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    w: np.ndarray,
    idxs: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Core N-to-2 merger on an index slice ``idxs`` (``len(idxs) >= 3``).

    Returns ``(r_cm, z_cm, vr1, vt1, vz1, vr2, vt2, vz2, w_half)``.
    """

    wi = w[idxs]
    ri = r[idxs]
    zi = z[idxs]
    vri = vr[idxs]
    vti = vt[idxs]
    vzi = vz[idxs]

    w_tot = float(np.sum(wi))
    inv_w = 1.0 / w_tot
    r_cm = float(np.sum(wi * ri)) * inv_w
    z_cm = float(np.sum(wi * zi)) * inv_w
    vr_cm = float(np.sum(wi * vri)) * inv_w
    vt_cm = float(np.sum(wi * vti)) * inv_w
    vz_cm = float(np.sum(wi * vzi)) * inv_w

    dvr = vri - vr_cm
    dvt = vti - vt_cm
    dvz = vzi - vz_cm

    # Exact cancellation-free excess thermal variance:
    # sum(w_i |v_i - v_cm|^2) / W_tot == sum(w_i |v_i|^2) / W_tot - |v_cm|^2
    c_rr = float(np.sum(wi * dvr * dvr)) * inv_w
    c_tt = float(np.sum(wi * dvt * dvt)) * inv_w
    c_zz = float(np.sum(wi * dvz * dvz)) * inv_w
    c_rt = float(np.sum(wi * dvr * dvt)) * inv_w
    c_rz = float(np.sum(wi * dvr * dvz)) * inv_w
    c_tz = float(np.sum(wi * dvt * dvz)) * inv_w

    dv2 = max(c_rr + c_tt + c_zz, 0.0)
    if dv2 > 0.0:
        dv = sqrt(dv2)
        ux, uy, uz = _jacobi_principal_direction_cpu(
            c_rr, c_tt, c_zz, c_rt, c_rz, c_tz, dvr, dvt, dvz
        )
    else:
        dv = 0.0
        ux, uy, uz = 1.0, 0.0, 0.0

    vr1 = vr_cm + dv * ux
    vt1 = vt_cm + dv * uy
    vz1 = vz_cm + dv * uz
    vr2 = vr_cm - dv * ux
    vt2 = vt_cm - dv * uy
    vz2 = vz_cm - dv * uz
    return r_cm, z_cm, vr1, vt1, vz1, vr2, vt2, vz2, 0.5 * w_tot


# --------------------------------------------------------------------------- public CPU APIs


def merge_cluster_n_to_2(particles: WeightedParticleArrays) -> WeightedParticleArrays:
    """Conservatively merge a single cluster of ``N >= 3`` like-charge particles into 2.

    Conserves total weight (and charge), center-of-mass position ``(r_cm, z_cm)``,
    all 3 momentum components ``(p_r, p_t, p_z)``, and total kinetic energy
    ``sum(w_i * |v_i|^2)`` to float64 machine precision.
    """

    if particles.count < 3:
        raise PIC2DValidationError(
            f"merge_cluster_n_to_2 requires at least 3 particles, got {particles.count}"
        )
    assert particles.charge_state is not None
    q0 = int(particles.charge_state[0])
    if not np.all(particles.charge_state == q0):
        raise PIC2DValidationError("merge_cluster_n_to_2 requires uniform charge_state")

    idxs = np.arange(particles.count, dtype=np.int64)
    r_cm, z_cm, vr1, vt1, vz1, vr2, vt2, vz2, w_half = _merge_indices_n_to_2_cpu(
        particles.r_m,
        particles.z_m,
        particles.vr_m_per_s,
        particles.vt_m_per_s,
        particles.vz_m_per_s,
        particles.weight,
        idxs,
    )
    return WeightedParticleArrays(
        r_m=np.array([r_cm, r_cm], dtype=np.float64),
        z_m=np.array([z_cm, z_cm], dtype=np.float64),
        vr_m_per_s=np.array([vr1, vr2], dtype=np.float64),
        vt_m_per_s=np.array([vt1, vt2], dtype=np.float64),
        vz_m_per_s=np.array([vz1, vz2], dtype=np.float64),
        weight=np.array([w_half, w_half], dtype=np.float64),
        charge_state=np.array([q0, q0], dtype=np.int32),
    )


# --------------------------------------------------------------------------- exact 2-atom W2 diagnostics


def _exact_2atom_w2_core(
    points: np.ndarray,
    weights: np.ndarray,
    target_points: np.ndarray,
    target_weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute ``(W_2^2, transport_fraction_split)`` between ``mu_N`` and a 2-atom ``mu_2``.

    By Kantorovich duality, for any two-atom target measure
    ``mu_2 = alpha * delta_{y_0} + (1 - alpha) * delta_{y_1}`` in ``R^d`` (``d >= 1``),
    every feasible transport plan assigning mass ``q_i in [0, p_i]`` from ``x_i`` to ``y_0``
    and ``p_i - q_i`` to ``y_1`` (with ``sum_i q_i = alpha``) has quadratic cost

    .. math::
        J(q) = \\sum_{i=1}^N p_i \\|x_i - y_1\\|^2
             + \\alpha (\\|y_0\\|^2 - \\|y_1\\|^2)
             + 2 \\sum_{i=1}^N q_i (x_i - m) \\cdot (y_1 - y_0),

    where ``m = (y_0 + y_1) / 2``.  Minimizing ``J(q)`` therefore reduces identically to
    sorting ``x_i`` ascending by the 1D projection ``s_i = (x_i - m) . (y_1 - y_0)`` and
    filling the ``alpha`` mass quota from the left, splitting at most one atom fractionally
    in ``O(N log N)`` time.  Summing the resulting non-negative squared distances directly
    avoids catastrophic cancellation for arbitrary drift offsets.
    """

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    if pts.ndim != 2 or pts.shape[0] < 1 or pts.shape[1] < 1:
        raise PIC2DValidationError(
            f"points must be a non-empty 1-D or 2-D array, got shape {pts.shape}"
        )

    tpts = np.asarray(target_points, dtype=np.float64)
    if tpts.ndim == 1 and tpts.shape[0] == 2 and pts.shape[1] == 1:
        tpts = tpts[:, None]
    if tpts.ndim != 2 or tpts.shape[0] != 2 or tpts.shape[1] != pts.shape[1]:
        raise PIC2DValidationError(
            f"target_points must have shape (2, {pts.shape[1]}), got {tpts.shape}"
        )

    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != pts.shape[0]:
        raise PIC2DValidationError(
            f"weights must be a 1-D array of length {pts.shape[0]}, got shape {w.shape}"
        )

    if not (np.isfinite(pts).all() and np.isfinite(tpts).all() and np.isfinite(w).all()):
        raise PIC2DValidationError("points, target_points, and weights must contain only finite values")
    if np.any(w < 0.0):
        raise PIC2DValidationError("weights must be non-negative")
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise PIC2DValidationError("weights must have strictly positive total mass")

    if target_weights is None:
        alpha = 0.5
    else:
        tw = np.asarray(target_weights, dtype=np.float64)
        if tw.ndim != 1 or tw.shape[0] != 2:
            raise PIC2DValidationError(
                f"target_weights must be a 1-D array of length 2, got shape {tw.shape}"
            )
        if not np.isfinite(tw).all():
            raise PIC2DValidationError("target_weights must contain only finite values")
        if np.any(tw < 0.0):
            raise PIC2DValidationError("target_weights must be non-negative")
        tw_sum = float(np.sum(tw))
        if tw_sum <= 0.0:
            raise PIC2DValidationError("target_weights must have strictly positive total mass")
        alpha = float(tw[0] / tw_sum)

    p = w / w_sum
    y0 = tpts[0]
    y1 = tpts[1]
    u = y1 - y0

    # Boundary target splits or degenerate y_0 == y_1 require no 1D sorting or mass splitting
    if alpha <= 0.0:
        diff1 = pts - y1
        w2_sq = float(np.einsum("i,ij,ij->", p, diff1, diff1))
        return max(w2_sq, 0.0), 0.0
    if alpha >= 1.0 or float(np.dot(u, u)) == 0.0:
        diff0 = pts - y0
        w2_sq = float(np.einsum("i,ij,ij->", p, diff0, diff0))
        return max(w2_sq, 0.0), 0.0

    # Shift-invariant 1D projection along hyperplane normal u = y_1 - y_0
    mid = 0.5 * (y0 + y1)
    s = (pts - mid) @ u

    order = np.argsort(s, kind="quicksort")
    p_sorted = p[order]
    cdf = np.cumsum(p_sorted)
    k = int(np.searchsorted(cdf, alpha, side="left"))
    n = pts.shape[0]
    if k >= n:
        diff0 = pts - y0
        w2_sq = float(np.einsum("i,ij,ij->", p, diff0, diff0))
        return max(w2_sq, 0.0), 0.0

    c_prev = float(cdf[k - 1]) if k > 0 else 0.0
    pk = float(p_sorted[k])
    q_to_0 = min(max(alpha - c_prev, 0.0), pk)
    q_to_1 = pk - q_to_0

    w2_sq = 0.0
    if k > 0:
        diff0 = pts[order[:k]] - y0
        w2_sq += float(np.einsum("i,ij,ij->", p_sorted[:k], diff0, diff0))

    xk = pts[order[k]]
    if q_to_0 > 0.0:
        dk0 = xk - y0
        w2_sq += q_to_0 * float(np.dot(dk0, dk0))
    if q_to_1 > 0.0:
        dk1 = xk - y1
        w2_sq += q_to_1 * float(np.dot(dk1, dk1))

    if k + 1 < n:
        diff1 = pts[order[k + 1 :]] - y1
        w2_sq += float(np.einsum("i,ij,ij->", p_sorted[k + 1 :], diff1, diff1))

    split_tol = 1.0e-15 * pk
    split_frac = pk if (q_to_0 > split_tol and q_to_1 > split_tol) else 0.0
    return max(w2_sq, 0.0), split_frac


def exact_2atom_w2_squared(
    points: np.ndarray,
    weights: np.ndarray,
    target_points: np.ndarray,
    target_weights: np.ndarray | None = None,
) -> float:
    """Exact squared Wasserstein-2 distance ``W_2^2(mu_N, mu_2)`` in ``O(N log N)``.

    Computes the mathematically exact squared Euclidean Wasserstein-2 distance between
    an arbitrary ``N``-atom empirical measure ``mu_N`` in ``R^d`` (``d >= 1``) with
    non-negative ``weights`` and any two-atom target measure ``mu_2`` supported at
    ``target_points`` (shape ``(2, d)``) with ``target_weights`` (default ``[0.5, 0.5]``).
    Both ``weights`` and ``target_weights`` are normalized internally to unit probability mass.
    """

    w2_sq, _ = _exact_2atom_w2_core(points, weights, target_points, target_weights)
    return w2_sq


def exact_2atom_w2_distance(
    points: np.ndarray,
    weights: np.ndarray,
    target_points: np.ndarray,
    target_weights: np.ndarray | None = None,
) -> float:
    """Exact Wasserstein-2 distance ``W_2(mu_N, mu_2) = sqrt(W_2^2)`` in ``O(N log N)``."""

    w2_sq, _ = _exact_2atom_w2_core(points, weights, target_points, target_weights)
    return sqrt(w2_sq)


def merge_cluster_n_to_2_w2_metric(
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    w: np.ndarray,
    out_vr: np.ndarray,
    out_vt: np.ndarray,
    out_vz: np.ndarray,
    out_w: np.ndarray,
) -> dict[str, float]:
    """Exact 3D velocity-space ``W_2`` distortion diagnostic for an N-to-2 cluster merge.

    Parameters
    ----------
    vr, vt, vz, w:
        1-D arrays of length ``N >= 1`` giving the pre-merge 3D velocities ``(m/s)``
        and non-negative particle weights.
    out_vr, out_vt, out_vz, out_w:
        1-D arrays of length ``2`` giving the post-merge representative particle
        velocities ``(m/s)`` and weights.

    Returns
    -------
    dict[str, float]
        ``w2_m_per_s``
            Exact 3D Wasserstein-2 distance ``W_2`` in ``m/s``.
        ``w2_normalized``
            Dimensionless distortion ``W_2 / v_th``, where
            ``v_th = sqrt(sum_i w_i ||v_i - v_cm||^2 / sum_i w_i)`` is the cluster's
            3D RMS thermal speed (``0.0`` if both ``W_2 == 0`` and ``v_th == 0``).
        ``transport_fraction_split``
            Normalized probability mass of the unique Kantorovich-split atom in
            ``[0.0, 1.0]`` (``0.0`` when the optimal coupling is a pure Monge map).
    """

    vr_a = np.asarray(vr, dtype=np.float64)
    vt_a = np.asarray(vt, dtype=np.float64)
    vz_a = np.asarray(vz, dtype=np.float64)
    w_a = np.asarray(w, dtype=np.float64)
    if any(arr.ndim != 1 for arr in (vr_a, vt_a, vz_a, w_a)):
        raise PIC2DValidationError("input velocity and weight arrays must be one-dimensional")
    if len({vr_a.shape[0], vt_a.shape[0], vz_a.shape[0], w_a.shape[0]}) != 1:
        raise PIC2DValidationError("input velocity and weight arrays must have equal length")

    ovr_a = np.asarray(out_vr, dtype=np.float64)
    ovt_a = np.asarray(out_vt, dtype=np.float64)
    ovz_a = np.asarray(out_vz, dtype=np.float64)
    ow_a = np.asarray(out_w, dtype=np.float64)
    if any(arr.ndim != 1 or arr.shape[0] != 2 for arr in (ovr_a, ovt_a, ovz_a, ow_a)):
        raise PIC2DValidationError("output velocity and weight arrays must be 1-D arrays of length 2")

    points = np.column_stack((vr_a, vt_a, vz_a))
    target_points = np.column_stack((ovr_a, ovt_a, ovz_a))
    w2_sq, split_frac = _exact_2atom_w2_core(points, w_a, target_points, ow_a)
    w2 = sqrt(w2_sq)

    p = w_a / float(np.sum(w_a))
    vr_cm = float(np.dot(p, vr_a))
    vt_cm = float(np.dot(p, vt_a))
    vz_cm = float(np.dot(p, vz_a))
    dvr = vr_a - vr_cm
    dvt = vt_a - vt_cm
    dvz = vz_a - vz_cm
    dv2 = max(float(np.dot(p, dvr * dvr + dvt * dvt + dvz * dvz)), 0.0)
    v_th = sqrt(dv2)
    if v_th > 0.0:
        w2_norm = w2 / v_th
    else:
        w2_norm = 0.0 if w2 == 0.0 else float("inf")

    return {
        "w2_m_per_s": w2,
        "w2_normalized": w2_norm,
        "transport_fraction_split": split_frac,
    }


def _split_offset_cpu(
    r_val: float,
    z_val: float,
    ci: int,
    cj: int,
    dr: float,
    dz: float,
    z_min: float,
    jitter_frac: float,
) -> tuple[float, float]:
    """Symmetric cell-bounded position offset ``(delta_r, delta_z)`` keeping CM exact."""

    if jitter_frac <= 0.0:
        return 0.0, 0.0
    r_lo = ci * dr
    r_hi = (ci + 1) * dr
    z_lo = z_min + cj * dz
    z_hi = z_min + (cj + 1) * dz
    max_dr = max(0.0, min(r_val - r_lo, r_hi - r_val))
    max_dz = max(0.0, min(z_val - z_lo, z_hi - z_val))
    return min(jitter_frac * dr, 0.5 * max_dr), min(jitter_frac * dz, 0.5 * max_dz)


def _compute_vbin_cpu(
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    vr_m: float,
    vt_m: float,
    vz_m: float,
    sr: float,
    st: float,
    sz: float,
    bins_per_axis: int,
) -> np.ndarray:
    """Assign each particle in a group to its 3D velocity sub-bin in ``[0, B^3 - 1]``."""

    if bins_per_axis <= 1:
        return np.zeros(vr.shape[0], dtype=np.int32)
    if bins_per_axis == 2:
        br = (vr >= vr_m).astype(np.int32)
        bt = (vt >= vt_m).astype(np.int32)
        bz = (vz >= vz_m).astype(np.int32)
        return (br << 2) | (bt << 1) | bz

    b_f = float(bins_per_axis)
    if sr > 0.0:
        br = np.clip(np.floor(((vr - vr_m) / sr + 2.0) * (0.25 * b_f)).astype(np.int32), 0, bins_per_axis - 1)
    else:
        br = np.zeros(vr.shape[0], dtype=np.int32)
    if st > 0.0:
        bt = np.clip(np.floor(((vt - vt_m) / st + 2.0) * (0.25 * b_f)).astype(np.int32), 0, bins_per_axis - 1)
    else:
        bt = np.zeros(vt.shape[0], dtype=np.int32)
    if sz > 0.0:
        bz = np.clip(np.floor(((vz - vz_m) / sz + 2.0) * (0.25 * b_f)).astype(np.int32), 0, bins_per_axis - 1)
    else:
        bz = np.zeros(vz.shape[0], dtype=np.int32)
    return (br * bins_per_axis + bt) * bins_per_axis + bz


def _largest_valid_chunk_prefix_cpu(
    weights: np.ndarray,
    chunk_idxs: np.ndarray,
    w_cap: float,
) -> int:
    """Return largest prefix length ``m >= 3`` with ``0.5 * sum(w[:m]) <= w_cap``, or ``0``."""

    n_chunk = len(chunk_idxs)
    if n_chunk < 3:
        return 0
    total = 0.0
    best = 0
    for m in range(n_chunk):
        total += float(weights[chunk_idxs[m]])
        if m >= 2 and 0.5 * total <= w_cap:
            best = m + 1
    return best


def split_sparse_cells(
    particles: WeightedParticleArrays,
    grid: Grid2D,
    config: ResamplingConfig = _DEFAULT_CONFIG,
) -> ResamplingResult:
    """Conservatively split heaviest macro-particles 1-to-2 in sparse ``(cell, charge_state)`` groups.

    In each ``(cell_id, charge_state)`` group with ``0 < count < config.target_ppc_min``,
    the heaviest particles with ``weight >= 2 * config.min_weight`` (up to
    ``target_ppc_min - count``) are split 1-to-2 into equal-weight ``w / 2`` children
    with identical velocity and symmetric cell-bounded position offset.
    """

    if particles.count == 0 or config.target_ppc_min <= 1:
        return ResamplingResult(
            particles=particles.copy(),
            merged_in=0,
            merged_out=0,
            split_in=0,
            split_out=0,
            rel_weight_err=0.0,
            rel_momentum_err=0.0,
            rel_energy_err=0.0,
        )

    assert particles.charge_state is not None
    _nr, nz = grid.cell_shape
    dr, dz = grid.dr_m, grid.dz_m
    z_min = grid.geometry.z_min_m
    ci_arr, cj_arr, _, _ = cell_index(grid, particles.r_m, particles.z_m)
    cell_id = ci_arr * nz + cj_arr

    unique_q = np.unique(particles.charge_state)
    q_idx = np.searchsorted(unique_q, particles.charge_state)
    n_q = int(unique_q.size)
    group_id = cell_id * n_q + q_idx

    orig_idx = np.arange(particles.count, dtype=np.int64)
    order = np.lexsort((orig_idx, group_id))
    sorted_g = group_id[order]
    boundaries = np.flatnonzero(np.diff(sorted_g)) + 1
    starts = np.concatenate(([0], boundaries, [particles.count]))

    min_split_w = 2.0 * config.min_weight
    jitter = config.split_position_jitter_frac
    r_list: list[float] = []
    z_list: list[float] = []
    vr_list: list[float] = []
    vt_list: list[float] = []
    vz_list: list[float] = []
    w_list: list[float] = []
    q_list: list[int] = []

    split_in = 0
    split_out = 0

    for seg in range(len(starts) - 1):
        s0 = int(starts[seg])
        s1 = int(starts[seg + 1])
        seg_idxs = order[s0:s1]
        cnt = s1 - s0
        if cnt < config.target_ppc_min:
            # Sort descending by weight, tie-break ascending by original index
            sub_order = np.lexsort((seg_idxs, -particles.weight[seg_idxs]))
            ranked = seg_idxs[sub_order]
            need = config.target_ppc_min - cnt
            g_val = int(sorted_g[s0])
            c_val = g_val // n_q
            ci = c_val // nz
            cj = c_val % nz
            did_split = 0
            for p_raw in ranked:
                p = int(p_raw)
                wp_val = float(particles.weight[p])
                if did_split < need and wp_val >= min_split_w:
                    rv = float(particles.r_m[p])
                    zv = float(particles.z_m[p])
                    vrv = float(particles.vr_m_per_s[p])
                    vtv = float(particles.vt_m_per_s[p])
                    vzv = float(particles.vz_m_per_s[p])
                    qv = int(particles.charge_state[p])
                    off_r, off_z = _split_offset_cpu(rv, zv, ci, cj, dr, dz, z_min, jitter)
                    wh = 0.5 * wp_val
                    r_list.extend((rv + off_r, rv - off_r))
                    z_list.extend((zv + off_z, zv - off_z))
                    vr_list.extend((vrv, vrv))
                    vt_list.extend((vtv, vtv))
                    vz_list.extend((vzv, vzv))
                    w_list.extend((wh, wh))
                    q_list.extend((qv, qv))
                    did_split += 1
                    split_in += 1
                    split_out += 2
                else:
                    r_list.append(float(particles.r_m[p]))
                    z_list.append(float(particles.z_m[p]))
                    vr_list.append(float(particles.vr_m_per_s[p]))
                    vt_list.append(float(particles.vt_m_per_s[p]))
                    vz_list.append(float(particles.vz_m_per_s[p]))
                    w_list.append(wp_val)
                    q_list.append(int(particles.charge_state[p]))
        else:
            for p_raw in seg_idxs:
                p = int(p_raw)
                r_list.append(float(particles.r_m[p]))
                z_list.append(float(particles.z_m[p]))
                vr_list.append(float(particles.vr_m_per_s[p]))
                vt_list.append(float(particles.vt_m_per_s[p]))
                vz_list.append(float(particles.vz_m_per_s[p]))
                w_list.append(float(particles.weight[p]))
                q_list.append(int(particles.charge_state[p]))

    out = WeightedParticleArrays(
        r_m=np.asarray(r_list, dtype=np.float64),
        z_m=np.asarray(z_list, dtype=np.float64),
        vr_m_per_s=np.asarray(vr_list, dtype=np.float64),
        vt_m_per_s=np.asarray(vt_list, dtype=np.float64),
        vz_m_per_s=np.asarray(vz_list, dtype=np.float64),
        weight=np.asarray(w_list, dtype=np.float64),
        charge_state=np.asarray(q_list, dtype=np.int32),
    )
    rel_w, rel_p, rel_e = _conservation_errors(particles, out)
    return ResamplingResult(
        particles=out,
        merged_in=0,
        merged_out=0,
        split_in=split_in,
        split_out=split_out,
        rel_weight_err=rel_w,
        rel_momentum_err=rel_p,
        rel_energy_err=rel_e,
    )


def resample_particles_cpu(
    particles: WeightedParticleArrays,
    grid: Grid2D,
    config: ResamplingConfig = _DEFAULT_CONFIG,
) -> ResamplingResult:
    """Full cell-level conservative particle resampler (NumPy CPU reference).

    Groups particles by ``(cell_id, charge_state, velocity_bin)``:
    * Overcrowded groups (``count > target_ppc_max``) undergo conservative N-to-2
      merging inside each velocity sub-bin (falling back to a cell-charge merge only
      if ``2 * occupied_vbins > target_ppc_max``) while respecting ``max_weight_ratio``.
    * Sparse groups (``0 < count < target_ppc_min``) undergo conservative 1-to-2
      splitting of their heaviest particles with ``weight >= 2 * min_weight``.
    * In-range groups (``target_ppc_min <= count <= target_ppc_max``) pass through untouched.
    """

    if particles.count == 0:
        return ResamplingResult(
            particles=WeightedParticleArrays.empty(),
            merged_in=0,
            merged_out=0,
            split_in=0,
            split_out=0,
            rel_weight_err=0.0,
            rel_momentum_err=0.0,
            rel_energy_err=0.0,
        )

    assert particles.charge_state is not None
    _nr, nz = grid.cell_shape
    dr, dz = grid.dr_m, grid.dz_m
    z_min = grid.geometry.z_min_m
    ci_arr, cj_arr, _, _ = cell_index(grid, particles.r_m, particles.z_m)
    cell_id = ci_arr * nz + cj_arr

    unique_q = np.unique(particles.charge_state)
    q_idx = np.searchsorted(unique_q, particles.charge_state)
    n_q = int(unique_q.size)
    group_id = cell_id * n_q + q_idx

    orig_idx = np.arange(particles.count, dtype=np.int64)
    order = np.lexsort((orig_idx, group_id))
    sorted_g = group_id[order]
    boundaries = np.flatnonzero(np.diff(sorted_g)) + 1
    starts = np.concatenate(([0], boundaries, [particles.count]))

    ppc_min = config.target_ppc_min
    ppc_max = config.target_ppc_max
    min_split_w = 2.0 * config.min_weight
    jitter = config.split_position_jitter_frac
    vbins_axis = config.velocity_bins_per_axis

    r_list: list[float] = []
    z_list: list[float] = []
    vr_list: list[float] = []
    vt_list: list[float] = []
    vz_list: list[float] = []
    w_list: list[float] = []
    q_list: list[int] = []

    merged_in = 0
    merged_out = 0
    split_in = 0
    split_out = 0

    def _emit_copy(p_idx: int) -> None:
        r_list.append(float(particles.r_m[p_idx]))
        z_list.append(float(particles.z_m[p_idx]))
        vr_list.append(float(particles.vr_m_per_s[p_idx]))
        vt_list.append(float(particles.vt_m_per_s[p_idx]))
        vz_list.append(float(particles.vz_m_per_s[p_idx]))
        w_list.append(float(particles.weight[p_idx]))
        q_list.append(int(particles.charge_state[p_idx]))  # type: ignore[index]

    def _merge_sorted_segment(seg_sorted: np.ndarray, target_out: int, w_cap: float, q_val: int) -> None:
        nonlocal merged_in, merged_out
        n_seg = len(seg_sorted)
        if n_seg <= target_out or n_seg < 3:
            for p_raw in seg_sorted:
                _emit_copy(int(p_raw))
            return
        k_clusters = min(target_out // 2, n_seg - target_out)
        r_keep = target_out - 2 * k_clusters
        m_merge = n_seg - r_keep
        base = m_merge // k_clusters
        rem_c = m_merge % k_clusters
        pos = 0
        for c_idx in range(k_clusters):
            sz = base + (1 if c_idx < rem_c else 0)
            chunk = seg_sorted[pos : pos + sz]
            pos += sz
            valid_m = _largest_valid_chunk_prefix_cpu(particles.weight, chunk, w_cap)
            if valid_m >= 3:
                sub = chunk[:valid_m]
                r_cm, z_cm, vr1, vt1, vz1, vr2, vt2, vz2, wh = _merge_indices_n_to_2_cpu(
                    particles.r_m,
                    particles.z_m,
                    particles.vr_m_per_s,
                    particles.vt_m_per_s,
                    particles.vz_m_per_s,
                    particles.weight,
                    sub,
                )
                r_list.extend((r_cm, r_cm))
                z_list.extend((z_cm, z_cm))
                vr_list.extend((vr1, vr2))
                vt_list.extend((vt1, vt2))
                vz_list.extend((vz1, vz2))
                w_list.extend((wh, wh))
                q_list.extend((q_val, q_val))
                merged_in += valid_m
                merged_out += 2
                for p_raw in chunk[valid_m:]:
                    _emit_copy(int(p_raw))
            else:
                for p_raw in chunk:
                    _emit_copy(int(p_raw))
        for p_raw in seg_sorted[m_merge:]:
            _emit_copy(int(p_raw))

    for seg in range(len(starts) - 1):
        s0 = int(starts[seg])
        s1 = int(starts[seg + 1])
        seg_idxs = order[s0:s1]
        cnt = s1 - s0
        g_val = int(sorted_g[s0])
        c_val = g_val // n_q
        ci = c_val // nz
        cj = c_val % nz
        q_val = int(particles.charge_state[int(seg_idxs[0])])

        if cnt < ppc_min:
            # Sparse: split heaviest eligible particles 1-to-2
            sub_order = np.lexsort((seg_idxs, -particles.weight[seg_idxs]))
            ranked = seg_idxs[sub_order]
            need = ppc_min - cnt
            did_split = 0
            for p_raw in ranked:
                p = int(p_raw)
                wp_val = float(particles.weight[p])
                if did_split < need and wp_val >= min_split_w:
                    rv = float(particles.r_m[p])
                    zv = float(particles.z_m[p])
                    vrv = float(particles.vr_m_per_s[p])
                    vtv = float(particles.vt_m_per_s[p])
                    vzv = float(particles.vz_m_per_s[p])
                    off_r, off_z = _split_offset_cpu(rv, zv, ci, cj, dr, dz, z_min, jitter)
                    wh = 0.5 * wp_val
                    r_list.extend((rv + off_r, rv - off_r))
                    z_list.extend((zv + off_z, zv - off_z))
                    vr_list.extend((vrv, vrv))
                    vt_list.extend((vtv, vtv))
                    vz_list.extend((vzv, vzv))
                    w_list.extend((wh, wh))
                    q_list.extend((q_val, q_val))
                    did_split += 1
                    split_in += 1
                    split_out += 2
                else:
                    _emit_copy(p)
        elif cnt <= ppc_max:
            # In range: pass through verbatim
            for p_raw in seg_idxs:
                _emit_copy(int(p_raw))
        else:
            # Overcrowded: group by velocity sub-bin and merge conservatively
            wi = particles.weight[seg_idxs]
            w_tot = float(np.sum(wi))
            inv_w = 1.0 / w_tot
            w_min_cell = float(np.min(wi))
            w_cap = max(w_min_cell, config.min_weight) * config.max_weight_ratio

            vri = particles.vr_m_per_s[seg_idxs]
            vti = particles.vt_m_per_s[seg_idxs]
            vzi = particles.vz_m_per_s[seg_idxs]
            vr_m = float(np.sum(wi * vri)) * inv_w
            vt_m = float(np.sum(wi * vti)) * inv_w
            vz_m = float(np.sum(wi * vzi)) * inv_w
            if vbins_axis > 2:
                sr = sqrt(max(float(np.sum(wi * (vri - vr_m) ** 2)) * inv_w, 0.0))
                st = sqrt(max(float(np.sum(wi * (vti - vt_m) ** 2)) * inv_w, 0.0))
                sz = sqrt(max(float(np.sum(wi * (vzi - vz_m) ** 2)) * inv_w, 0.0))
            else:
                sr = st = sz = 0.0

            vb = _compute_vbin_cpu(vri, vti, vzi, vr_m, vt_m, vz_m, sr, st, sz, vbins_axis)
            vb_order = np.lexsort((seg_idxs, vb))
            seg_by_vb = seg_idxs[vb_order]
            vb_sorted = vb[vb_order]

            vb_bounds = np.flatnonzero(np.diff(vb_sorted)) + 1
            vb_starts = np.concatenate(([0], vb_bounds, [cnt]))
            n_runs = len(vb_starts) - 1

            min_total = 0
            excess_total = 0
            for r_idx in range(n_runs):
                n_b = int(vb_starts[r_idx + 1] - vb_starts[r_idx])
                min_b = min(n_b, 2)
                min_total += min_b
                excess_total += n_b - min_b

            if min_total <= ppc_max:
                extra = ppc_max - min_total
                targets = []
                used_budget = 0
                for r_idx in range(n_runs):
                    n_b = int(vb_starts[r_idx + 1] - vb_starts[r_idx])
                    min_b = min(n_b, 2)
                    if n_b > min_b and excess_total > 0:
                        add_b = (extra * (n_b - min_b)) // excess_total
                        t_b = min(n_b, min_b + add_b)
                    else:
                        t_b = n_b
                    targets.append(t_b)
                    used_budget += t_b
                rem_budget = ppc_max - used_budget
                for r_idx in range(n_runs):
                    if rem_budget <= 0:
                        break
                    n_b = int(vb_starts[r_idx + 1] - vb_starts[r_idx])
                    if targets[r_idx] < n_b:
                        targets[r_idx] += 1
                        rem_budget -= 1
                for r_idx in range(n_runs):
                    b0 = int(vb_starts[r_idx])
                    b1 = int(vb_starts[r_idx + 1])
                    bin_idxs = seg_by_vb[b0:b1]
                    t_b = targets[r_idx]
                    if (b1 - b0) > t_b:
                        w_order = np.lexsort((bin_idxs, particles.weight[bin_idxs]))
                        _merge_sorted_segment(bin_idxs[w_order], t_b, w_cap, q_val)
                    else:
                        for p_raw in bin_idxs:
                            _emit_copy(int(p_raw))
            else:
                # Coarse fallback when 2 * occupied_vbins > ppc_max: still respects cell & charge_state
                w_order = np.lexsort((seg_by_vb, particles.weight[seg_by_vb]))
                _merge_sorted_segment(seg_by_vb[w_order], ppc_max, w_cap, q_val)

    out = WeightedParticleArrays(
        r_m=np.asarray(r_list, dtype=np.float64),
        z_m=np.asarray(z_list, dtype=np.float64),
        vr_m_per_s=np.asarray(vr_list, dtype=np.float64),
        vt_m_per_s=np.asarray(vt_list, dtype=np.float64),
        vz_m_per_s=np.asarray(vz_list, dtype=np.float64),
        weight=np.asarray(w_list, dtype=np.float64),
        charge_state=np.asarray(q_list, dtype=np.int32),
    )
    rel_w, rel_p, rel_e = _conservation_errors(particles, out)
    return ResamplingResult(
        particles=out,
        merged_in=merged_in,
        merged_out=merged_out,
        split_in=split_in,
        split_out=split_out,
        rel_weight_err=rel_w,
        rel_momentum_err=rel_p,
        rel_energy_err=rel_e,
    )


# --------------------------------------------------------------------------- CUDA / CPU Warp kernels


if wp is not None:
    F64 = wp.float64
    vec3d = wp.types.vector(length=3, dtype=wp.float64)
    RESAMP_SLOT_STRIDE = wp.constant(wp.int64(4294967296))  # 2^32
    RESAMP_SLOT_SHIFT = wp.constant(wp.int64(32))

    @wp.func
    def _find_q_index(q_val: int, unique_q: wp.array(dtype=wp.int32), n_q: int) -> int:
        lo = int(0)  # noqa: UP018, RUF046
        hi = int(n_q - 1)
        while lo <= hi:
            mid = lo + ((hi - lo) >> 1)
            val = unique_q[mid]
            if val == q_val:
                return mid
            if val < q_val:
                lo = mid + 1
            else:
                hi = mid - 1
        return 0

    @wp.func
    def _resamp_key_greater(
        pa: int,
        pb: int,
        weight: wp.array(dtype=F64),
        descending: int,
    ) -> int:
        wa = weight[pa]
        wb = weight[pb]
        if descending == 0:
            if wa > wb:
                return 1
            if wa < wb:
                return 0
            if pa > pb:
                return 1
            return 0
        if wa < wb:
            return 1
        if wa > wb:
            return 0
        if pa > pb:
            return 1
        return 0

    @wp.func
    def _resamp_heapsort(
        arr: wp.array(dtype=wp.int32),
        start: int,
        n: int,
        weight: wp.array(dtype=F64),
        descending: int,
    ):
        if n <= 1:
            return
        # Build max-heap
        root = (n >> 1) - 1
        while root >= 0:
            i = int(root)
            sifting = int(1)  # noqa: UP018, RUF046
            while sifting != 0:
                left = (i << 1) + 1
                if left >= n:
                    sifting = 0
                else:
                    best = i
                    if _resamp_key_greater(arr[start + left], arr[start + best], weight, descending) != 0:
                        best = left
                    right = left + 1
                    if right < n:
                        if _resamp_key_greater(arr[start + right], arr[start + best], weight, descending) != 0:
                            best = right
                    if best == i:
                        sifting = 0
                    else:
                        tmp = arr[start + i]
                        arr[start + i] = arr[start + best]
                        arr[start + best] = tmp
                        i = best
            root -= 1

        # Extract sorted elements
        heap_end = n - 1
        while heap_end > 0:
            tmp = arr[start]
            arr[start] = arr[start + heap_end]
            arr[start + heap_end] = tmp
            i = int(0)  # noqa: UP018, RUF046
            sifting = int(1)  # noqa: UP018, RUF046
            while sifting != 0:
                left = (i << 1) + 1
                if left >= heap_end:
                    sifting = 0
                else:
                    best = i
                    if _resamp_key_greater(arr[start + left], arr[start + best], weight, descending) != 0:
                        best = left
                    right = left + 1
                    if right < heap_end:
                        if _resamp_key_greater(arr[start + right], arr[start + best], weight, descending) != 0:
                            best = right
                    if best == i:
                        sifting = 0
                    else:
                        tmp2 = arr[start + i]
                        arr[start + i] = arr[start + best]
                        arr[start + best] = tmp2
                        i = best
            heap_end -= 1

    @wp.func
    def _largest_valid_chunk_prefix_device(
        sorted_p: wp.array(dtype=wp.int32),
        c0: int,
        sz: int,
        weight: wp.array(dtype=F64),
        w_cap: F64,
    ) -> int:
        if sz < 3:
            return 0
        total = F64(0.0)
        best = int(0)  # noqa: UP018, RUF046
        for m in range(sz):
            total = total + weight[sorted_p[c0 + m]]
            if m >= 2:
                if F64(0.5) * total <= w_cap:
                    best = m + 1
        return best

    @wp.func
    def _jacobi_principal_direction_device(
        c_rr: F64,
        c_tt: F64,
        c_zz: F64,
        c_rt: F64,
        c_rz: F64,
        c_tz: F64,
        sorted_p: wp.array(dtype=wp.int32),
        c0: int,
        m_len: int,
        vr_in: wp.array(dtype=F64),
        vt_in: wp.array(dtype=F64),
        vz_in: wp.array(dtype=F64),
        vr_cm: F64,
        vt_cm: F64,
        vz_cm: F64,
    ) -> vec3d:
        a00 = c_rr
        a11 = c_tt
        a22 = c_zz
        a01 = c_rt
        a02 = c_rz
        a12 = c_tz

        v00 = F64(1.0)
        v01 = F64(0.0)
        v02 = F64(0.0)
        v10 = F64(0.0)
        v11 = F64(1.0)
        v12 = F64(0.0)
        v20 = F64(0.0)
        v21 = F64(0.0)
        v22 = F64(1.0)

        scale = wp.abs(a00) + wp.abs(a11) + wp.abs(a22)
        eps = F64(1.0e-30) * wp.max(scale, F64(1.0))

        for _sweep in range(6):
            # Pair (0, 1)
            if wp.abs(a01) > eps:
                tau = (a11 - a00) / (F64(2.0) * a01)
                t = F64(0.0)
                if tau >= F64(0.0):
                    t = F64(1.0) / (tau + wp.sqrt(F64(1.0) + tau * tau))
                else:
                    t = F64(-1.0) / (-tau + wp.sqrt(F64(1.0) + tau * tau))
                c = F64(1.0) / wp.sqrt(F64(1.0) + t * t)
                s = t * c
                a00 = a00 - t * a01
                a11 = a11 + t * a01
                a01 = F64(0.0)
                na02 = c * a02 - s * a12
                na12 = s * a02 + c * a12
                a02 = na02
                a12 = na12
                nv00 = c * v00 - s * v01
                nv01 = s * v00 + c * v01
                nv10 = c * v10 - s * v11
                nv11 = s * v10 + c * v11
                nv20 = c * v20 - s * v21
                nv21 = s * v20 + c * v21
                v00 = nv00
                v01 = nv01
                v10 = nv10
                v11 = nv11
                v20 = nv20
                v21 = nv21

            # Pair (0, 2)
            if wp.abs(a02) > eps:
                tau = (a22 - a00) / (F64(2.0) * a02)
                t = F64(0.0)
                if tau >= F64(0.0):
                    t = F64(1.0) / (tau + wp.sqrt(F64(1.0) + tau * tau))
                else:
                    t = F64(-1.0) / (-tau + wp.sqrt(F64(1.0) + tau * tau))
                c = F64(1.0) / wp.sqrt(F64(1.0) + t * t)
                s = t * c
                a00 = a00 - t * a02
                a22 = a22 + t * a02
                a02 = F64(0.0)
                na01 = c * a01 - s * a12
                na12 = s * a01 + c * a12
                a01 = na01
                a12 = na12
                nv00 = c * v00 - s * v02
                nv02 = s * v00 + c * v02
                nv10 = c * v10 - s * v12
                nv12 = s * v10 + c * v12
                nv20 = c * v20 - s * v22
                nv22 = s * v20 + c * v22
                v00 = nv00
                v02 = nv02
                v10 = nv10
                v12 = nv12
                v20 = nv20
                v22 = nv22

            # Pair (1, 2)
            if wp.abs(a12) > eps:
                tau = (a22 - a11) / (F64(2.0) * a12)
                t = F64(0.0)
                if tau >= F64(0.0):
                    t = F64(1.0) / (tau + wp.sqrt(F64(1.0) + tau * tau))
                else:
                    t = F64(-1.0) / (-tau + wp.sqrt(F64(1.0) + tau * tau))
                c = F64(1.0) / wp.sqrt(F64(1.0) + t * t)
                s = t * c
                a11 = a11 - t * a12
                a22 = a22 + t * a12
                a12 = F64(0.0)
                na01 = c * a01 - s * a02
                na02 = s * a01 + c * a02
                a01 = na01
                a02 = na02
                nv01 = c * v01 - s * v02
                nv02 = s * v01 + c * v02
                nv11 = c * v11 - s * v12
                nv12 = s * v11 + c * v12
                nv21 = c * v21 - s * v22
                nv22 = s * v21 + c * v22
                v01 = nv01
                v02 = nv02
                v11 = nv11
                v12 = nv12
                v21 = nv21
                v22 = nv22

        lam1 = F64(0.0)
        lam2 = F64(0.0)
        ux = F64(1.0)
        uy = F64(0.0)
        uz = F64(0.0)
        if a00 >= a11 and a00 >= a22:
            lam1 = a00
            lam2 = wp.max(a11, a22)
            ux = v00
            uy = v10
            uz = v20
        elif a11 >= a00 and a11 >= a22:
            lam1 = a11
            lam2 = wp.max(a00, a22)
            ux = v01
            uy = v11
            uz = v21
        else:
            lam1 = a22
            lam2 = wp.max(a00, a11)
            ux = v02
            uy = v12
            uz = v22

        if lam1 <= (F64(1.0) + F64(1.0e-6)) * wp.max(lam2, F64(0.0)):
            found = int(0)  # noqa: UP018, RUF046
            for k in range(m_len):
                if found == 0:
                    p = sorted_p[c0 + k]
                    dx = vr_in[p] - vr_cm
                    dy = vt_in[p] - vt_cm
                    dz = vz_in[p] - vz_cm
                    n2 = dx * dx + dy * dy + dz * dz
                    if n2 > F64(0.0):
                        inv_n = F64(1.0) / wp.sqrt(n2)
                        ux = dx * inv_n
                        uy = dy * inv_n
                        uz = dz * inv_n
                        found = 1
            if found == 0:
                return vec3d(F64(1.0), F64(0.0), F64(0.0))

        norm = wp.sqrt(ux * ux + uy * uy + uz * uz)
        if norm <= F64(0.0):
            return vec3d(F64(1.0), F64(0.0), F64(0.0))
        inv = F64(1.0) / norm
        ux = ux * inv
        uy = uy * inv
        uz = uz * inv
        if ux < F64(0.0) or (ux == F64(0.0) and uy < F64(0.0)) or (ux == F64(0.0) and uy == F64(0.0) and uz < F64(0.0)):
            ux = -ux
            uy = -uy
            uz = -uz
        return vec3d(ux, uy, uz)

    @wp.func
    def _emit_copy_device(
        p: int,
        out_idx: int,
        r_in: wp.array(dtype=F64),
        z_in: wp.array(dtype=F64),
        vr_in: wp.array(dtype=F64),
        vt_in: wp.array(dtype=F64),
        vz_in: wp.array(dtype=F64),
        w_in: wp.array(dtype=F64),
        q_in: wp.array(dtype=wp.int32),
        r_out: wp.array(dtype=F64),
        z_out: wp.array(dtype=F64),
        vr_out: wp.array(dtype=F64),
        vt_out: wp.array(dtype=F64),
        vz_out: wp.array(dtype=F64),
        w_out: wp.array(dtype=F64),
        q_out: wp.array(dtype=wp.int32),
    ):
        r_out[out_idx] = r_in[p]
        z_out[out_idx] = z_in[p]
        vr_out[out_idx] = vr_in[p]
        vt_out[out_idx] = vt_in[p]
        vz_out[out_idx] = vz_in[p]
        w_out[out_idx] = w_in[p]
        q_out[out_idx] = q_in[p]

    @wp.func
    def _merge_chunk_write_device(
        sorted_p: wp.array(dtype=wp.int32),
        c0: int,
        m_len: int,
        out_idx: int,
        q_val: int,
        r_in: wp.array(dtype=F64),
        z_in: wp.array(dtype=F64),
        vr_in: wp.array(dtype=F64),
        vt_in: wp.array(dtype=F64),
        vz_in: wp.array(dtype=F64),
        w_in: wp.array(dtype=F64),
        r_out: wp.array(dtype=F64),
        z_out: wp.array(dtype=F64),
        vr_out: wp.array(dtype=F64),
        vt_out: wp.array(dtype=F64),
        vz_out: wp.array(dtype=F64),
        w_out: wp.array(dtype=F64),
        q_out: wp.array(dtype=wp.int32),
    ):
        w_tot = F64(0.0)
        wr = F64(0.0)
        wz = F64(0.0)
        wvr = F64(0.0)
        wvt = F64(0.0)
        wvz = F64(0.0)
        for k in range(m_len):
            p = sorted_p[c0 + k]
            wk = w_in[p]
            w_tot = w_tot + wk
            wr = wr + wk * r_in[p]
            wz = wz + wk * z_in[p]
            wvr = wvr + wk * vr_in[p]
            wvt = wvt + wk * vt_in[p]
            wvz = wvz + wk * vz_in[p]
        inv_w = F64(1.0) / w_tot
        r_cm = wr * inv_w
        z_cm = wz * inv_w
        vr_cm = wvr * inv_w
        vt_cm = wvt * inv_w
        vz_cm = wvz * inv_w

        c_rr = F64(0.0)
        c_tt = F64(0.0)
        c_zz = F64(0.0)
        c_rt = F64(0.0)
        c_rz = F64(0.0)
        c_tz = F64(0.0)
        for k in range(m_len):
            p = sorted_p[c0 + k]
            wk = w_in[p]
            dvr = vr_in[p] - vr_cm
            dvt = vt_in[p] - vt_cm
            dvz = vz_in[p] - vz_cm
            c_rr = c_rr + wk * dvr * dvr
            c_tt = c_tt + wk * dvt * dvt
            c_zz = c_zz + wk * dvz * dvz
            c_rt = c_rt + wk * dvr * dvt
            c_rz = c_rz + wk * dvr * dvz
            c_tz = c_tz + wk * dvt * dvz
        c_rr = c_rr * inv_w
        c_tt = c_tt * inv_w
        c_zz = c_zz * inv_w
        c_rt = c_rt * inv_w
        c_rz = c_rz * inv_w
        c_tz = c_tz * inv_w

        dv2 = wp.max(c_rr + c_tt + c_zz, F64(0.0))
        dv = F64(0.0)
        u_hat = vec3d(F64(1.0), F64(0.0), F64(0.0))
        if dv2 > F64(0.0):
            dv = wp.sqrt(dv2)
            u_hat = _jacobi_principal_direction_device(
                c_rr,
                c_tt,
                c_zz,
                c_rt,
                c_rz,
                c_tz,
                sorted_p,
                c0,
                m_len,
                vr_in,
                vt_in,
                vz_in,
                vr_cm,
                vt_cm,
                vz_cm,
            )

        wh = F64(0.5) * w_tot
        r_out[out_idx] = r_cm
        z_out[out_idx] = z_cm
        vr_out[out_idx] = vr_cm + dv * u_hat[0]
        vt_out[out_idx] = vt_cm + dv * u_hat[1]
        vz_out[out_idx] = vz_cm + dv * u_hat[2]
        w_out[out_idx] = wh
        q_out[out_idx] = q_val

        r_out[out_idx + 1] = r_cm
        z_out[out_idx + 1] = z_cm
        vr_out[out_idx + 1] = vr_cm - dv * u_hat[0]
        vt_out[out_idx + 1] = vt_cm - dv * u_hat[1]
        vz_out[out_idx + 1] = vz_cm - dv * u_hat[2]
        w_out[out_idx + 1] = wh
        q_out[out_idx + 1] = q_val

    @wp.func
    def _count_segment_merge_device(
        sorted_p: wp.array(dtype=wp.int32),
        seg_start: int,
        n_seg: int,
        target_out: int,
        weight: wp.array(dtype=F64),
        w_cap: F64,
    ) -> wp.vec3i:
        """Returns ``(out_count, merged_in, merged_out)`` for one sorted merge segment."""

        if n_seg <= target_out or n_seg < 3:
            return wp.vec3i(n_seg, 0, 0)
        k_clusters = wp.min(target_out >> 1, n_seg - target_out)
        r_keep = target_out - 2 * k_clusters
        m_merge = n_seg - r_keep
        base = m_merge // k_clusters
        rem_c = m_merge - base * k_clusters

        out_cnt = int(0)  # noqa: UP018, RUF046
        m_in = int(0)  # noqa: UP018, RUF046
        m_out = int(0)  # noqa: UP018, RUF046
        pos = int(0)  # noqa: UP018, RUF046
        for c_idx in range(k_clusters):
            sz = base
            if c_idx < rem_c:
                sz = base + 1
            valid_m = _largest_valid_chunk_prefix_device(sorted_p, seg_start + pos, sz, weight, w_cap)
            if valid_m >= 3:
                out_cnt = out_cnt + 2 + (sz - valid_m)
                m_in = m_in + valid_m
                m_out = m_out + 2
            else:
                out_cnt = out_cnt + sz
            pos = pos + sz
        out_cnt = out_cnt + r_keep
        return wp.vec3i(out_cnt, m_in, m_out)

    @wp.func
    def _write_segment_merge_device(
        sorted_p: wp.array(dtype=wp.int32),
        seg_start: int,
        n_seg: int,
        target_out: int,
        out_start: int,
        w_cap: F64,
        q_val: int,
        r_in: wp.array(dtype=F64),
        z_in: wp.array(dtype=F64),
        vr_in: wp.array(dtype=F64),
        vt_in: wp.array(dtype=F64),
        vz_in: wp.array(dtype=F64),
        w_in: wp.array(dtype=F64),
        q_in: wp.array(dtype=wp.int32),
        r_out: wp.array(dtype=F64),
        z_out: wp.array(dtype=F64),
        vr_out: wp.array(dtype=F64),
        vt_out: wp.array(dtype=F64),
        vz_out: wp.array(dtype=F64),
        w_out: wp.array(dtype=F64),
        q_out: wp.array(dtype=wp.int32),
    ) -> int:
        out_pos = int(out_start)
        if n_seg <= target_out or n_seg < 3:
            for k in range(n_seg):
                _emit_copy_device(
                    sorted_p[seg_start + k],
                    out_pos,
                    r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                    r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                )
                out_pos = out_pos + 1
            return out_pos

        k_clusters = wp.min(target_out >> 1, n_seg - target_out)
        r_keep = target_out - 2 * k_clusters
        m_merge = n_seg - r_keep
        base = m_merge // k_clusters
        rem_c = m_merge - base * k_clusters

        pos = int(0)  # noqa: UP018, RUF046
        for c_idx in range(k_clusters):
            sz = base
            if c_idx < rem_c:
                sz = base + 1
            valid_m = _largest_valid_chunk_prefix_device(sorted_p, seg_start + pos, sz, w_in, w_cap)
            if valid_m >= 3:
                _merge_chunk_write_device(
                    sorted_p,
                    seg_start + pos,
                    valid_m,
                    out_pos,
                    q_val,
                    r_in, z_in, vr_in, vt_in, vz_in, w_in,
                    r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                )
                out_pos = out_pos + 2
                for k in range(valid_m, sz):
                    _emit_copy_device(
                        sorted_p[seg_start + pos + k],
                        out_pos,
                        r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                        r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                    )
                    out_pos = out_pos + 1
            else:
                for k in range(sz):
                    _emit_copy_device(
                        sorted_p[seg_start + pos + k],
                        out_pos,
                        r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                        r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                    )
                    out_pos = out_pos + 1
            pos = pos + sz

        for k in range(m_merge, n_seg):
            _emit_copy_device(
                sorted_p[seg_start + k],
                out_pos,
                r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
            )
            out_pos = out_pos + 1
        return out_pos

    @wp.kernel
    def resamp_cell_q_key_kernel(
        r_in: wp.array(dtype=F64),
        z_in: wp.array(dtype=F64),
        q_in: wp.array(dtype=wp.int32),
        unique_q: wp.array(dtype=wp.int32),
        n_q: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        keys: wp.array(dtype=wp.int64),
        values: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        ci = wp.clamp(int(wp.floor(r_in[p] / dr)), 0, nr - 1)
        cj = wp.clamp(int(wp.floor((z_in[p] - z_min) / dz)), 0, nz - 1)
        c = ci * nz + cj
        qi = _find_q_index(q_in[p], unique_q, n_q)
        g = c * n_q + qi
        keys[p] = wp.int64(g) * RESAMP_SLOT_STRIDE + wp.int64(p)
        values[p] = p

    @wp.kernel
    def resamp_group_starts_kernel(
        keys: wp.array(dtype=wp.int64),
        n_particles: int,
        starts: wp.array(dtype=wp.int32),
    ):
        g = wp.tid()
        target = wp.int64(g) * RESAMP_SLOT_STRIDE
        lo = int(0)  # noqa: UP018, RUF046
        hi = int(n_particles)
        while lo < hi:
            mid = lo + ((hi - lo) >> 1)
            if keys[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        starts[g] = lo

    @wp.kernel
    def resamp_group_moments_kernel(
        group_starts: wp.array(dtype=wp.int32),
        sorted_p: wp.array(dtype=wp.int32),
        vr_in: wp.array(dtype=F64),
        vt_in: wp.array(dtype=F64),
        vz_in: wp.array(dtype=F64),
        w_in: wp.array(dtype=F64),
        ppc_max: int,
        vbins_axis: int,
        g_vr_mean: wp.array(dtype=F64),
        g_vt_mean: wp.array(dtype=F64),
        g_vz_mean: wp.array(dtype=F64),
        g_sr: wp.array(dtype=F64),
        g_st: wp.array(dtype=F64),
        g_sz: wp.array(dtype=F64),
        g_w_min: wp.array(dtype=F64),
    ):
        g = wp.tid()
        s0 = group_starts[g]
        s1 = group_starts[g + 1]
        cnt = s1 - s0
        if cnt <= 0:
            return
        w_tot = F64(0.0)
        w_min = w_in[sorted_p[s0]]
        wvr = F64(0.0)
        wvt = F64(0.0)
        wvz = F64(0.0)
        for k in range(s0, s1):
            p = sorted_p[k]
            wk = w_in[p]
            w_tot = w_tot + wk
            w_min = wp.min(w_min, wk)
            wvr = wvr + wk * vr_in[p]
            wvt = wvt + wk * vt_in[p]
            wvz = wvz + wk * vz_in[p]
        inv_w = F64(1.0) / w_tot
        vr_m = wvr * inv_w
        vt_m = wvt * inv_w
        vz_m = wvz * inv_w
        g_vr_mean[g] = vr_m
        g_vt_mean[g] = vt_m
        g_vz_mean[g] = vz_m
        g_w_min[g] = w_min

        sr = F64(0.0)
        st = F64(0.0)
        sz = F64(0.0)
        if cnt > ppc_max and vbins_axis > 2:
            var_r = F64(0.0)
            var_t = F64(0.0)
            var_z = F64(0.0)
            for k in range(s0, s1):
                p = sorted_p[k]
                wk = w_in[p]
                dr_v = vr_in[p] - vr_m
                dt_v = vt_in[p] - vt_m
                dz_v = vz_in[p] - vz_m
                var_r = var_r + wk * dr_v * dr_v
                var_t = var_t + wk * dt_v * dt_v
                var_z = var_z + wk * dz_v * dz_v
            sr = wp.sqrt(wp.max(var_r * inv_w, F64(0.0)))
            st = wp.sqrt(wp.max(var_t * inv_w, F64(0.0)))
            sz = wp.sqrt(wp.max(var_z * inv_w, F64(0.0)))
        g_sr[g] = sr
        g_st[g] = st
        g_sz[g] = sz

    @wp.kernel
    def resamp_vbin_key_kernel(
        keys1: wp.array(dtype=wp.int64),
        vals1: wp.array(dtype=wp.int32),
        group_starts: wp.array(dtype=wp.int32),
        vr_in: wp.array(dtype=F64),
        vt_in: wp.array(dtype=F64),
        vz_in: wp.array(dtype=F64),
        g_vr_mean: wp.array(dtype=F64),
        g_vt_mean: wp.array(dtype=F64),
        g_vz_mean: wp.array(dtype=F64),
        g_sr: wp.array(dtype=F64),
        g_st: wp.array(dtype=F64),
        g_sz: wp.array(dtype=F64),
        ppc_max: int,
        vbins_axis: int,
        n_vbins: int,
        slot_stride: wp.int64,
        keys2: wp.array(dtype=wp.int64),
        vals2: wp.array(dtype=wp.int32),
    ):
        k = wp.tid()
        g = int(keys1[k] >> RESAMP_SLOT_SHIFT)
        p = vals1[k]
        cnt = group_starts[g + 1] - group_starts[g]
        vbin = int(0)  # noqa: UP018, RUF046
        if cnt > ppc_max and vbins_axis > 1:
            if vbins_axis == 2:
                br = 1 if vr_in[p] >= g_vr_mean[g] else 0
                bt = 1 if vt_in[p] >= g_vt_mean[g] else 0
                bz = 1 if vz_in[p] >= g_vz_mean[g] else 0
                vbin = (br << 2) | (bt << 1) | bz
            else:
                b_f = F64(vbins_axis)
                br = int(0)  # noqa: UP018, RUF046
                bt = int(0)  # noqa: UP018, RUF046
                bz = int(0)  # noqa: UP018, RUF046
                if g_sr[g] > F64(0.0):
                    br = wp.clamp(
                        int(wp.floor(((vr_in[p] - g_vr_mean[g]) / g_sr[g] + F64(2.0)) * (F64(0.25) * b_f))),
                        0,
                        vbins_axis - 1,
                    )
                if g_st[g] > F64(0.0):
                    bt = wp.clamp(
                        int(wp.floor(((vt_in[p] - g_vt_mean[g]) / g_st[g] + F64(2.0)) * (F64(0.25) * b_f))),
                        0,
                        vbins_axis - 1,
                    )
                if g_sz[g] > F64(0.0):
                    bz = wp.clamp(
                        int(wp.floor(((vz_in[p] - g_vz_mean[g]) / g_sz[g] + F64(2.0)) * (F64(0.25) * b_f))),
                        0,
                        vbins_axis - 1,
                    )
                vbin = (br * vbins_axis + bt) * vbins_axis + bz
        keys2[k] = (wp.int64(g) * wp.int64(n_vbins) + wp.int64(vbin)) * slot_stride + wp.int64(p)
        vals2[k] = p

    @wp.kernel
    def resamp_unpack_vbin_kernel(
        keys2: wp.array(dtype=wp.int64),
        vals2: wp.array(dtype=wp.int32),
        n_vbins: int,
        slot_stride: wp.int64,
        sorted_p: wp.array(dtype=wp.int32),
        vbin_of_sorted: wp.array(dtype=wp.int32),
    ):
        k = wp.tid()
        sorted_p[k] = vals2[k]
        gv = keys2[k] // slot_stride
        vbin_of_sorted[k] = int(gv % wp.int64(n_vbins))

    @wp.kernel
    def resamp_plan_groups_kernel(
        group_starts: wp.array(dtype=wp.int32),
        sorted_p: wp.array(dtype=wp.int32),
        vbin_of_sorted: wp.array(dtype=wp.int32),
        w_in: wp.array(dtype=F64),
        g_w_min: wp.array(dtype=F64),
        ppc_min: int,
        ppc_max: int,
        min_weight: F64,
        max_weight_ratio: F64,
        group_mode: wp.array(dtype=wp.int32),
        group_out_count: wp.array(dtype=wp.int32),
        group_merged_in: wp.array(dtype=wp.int32),
        group_merged_out: wp.array(dtype=wp.int32),
        group_split_in: wp.array(dtype=wp.int32),
        group_split_out: wp.array(dtype=wp.int32),
    ):
        g = wp.tid()
        s0 = group_starts[g]
        s1 = group_starts[g + 1]
        cnt = s1 - s0
        if cnt <= 0:
            group_mode[g] = 0
            group_out_count[g] = 0
            group_merged_in[g] = 0
            group_merged_out[g] = 0
            group_split_in[g] = 0
            group_split_out[g] = 0
            return

        if cnt < ppc_min:
            # Sparse: sort descending by (weight, -orig_idx) and count eligible splits
            _resamp_heapsort(sorted_p, s0, cnt, w_in, 1)
            min_split_w = F64(2.0) * min_weight
            need = ppc_min - cnt
            n_split = int(0)  # noqa: UP018, RUF046
            for k in range(cnt):
                if n_split < need:
                    if w_in[sorted_p[s0 + k]] >= min_split_w:
                        n_split = n_split + 1
            group_mode[g] = 1
            group_out_count[g] = cnt + n_split
            group_merged_in[g] = 0
            group_merged_out[g] = 0
            group_split_in[g] = n_split
            group_split_out[g] = 2 * n_split
            return

        if cnt <= ppc_max:
            group_mode[g] = 0
            group_out_count[g] = cnt
            group_merged_in[g] = 0
            group_merged_out[g] = 0
            group_split_in[g] = 0
            group_split_out[g] = 0
            return

        # Overcrowded: inspect velocity-bin runs in [s0, s1)
        w_cap = wp.max(g_w_min[g], min_weight) * max_weight_ratio
        min_total = int(0)  # noqa: UP018, RUF046
        excess_total = int(0)  # noqa: UP018, RUF046
        pos = int(s0)
        while pos < s1:
            vb = vbin_of_sorted[pos]
            end = pos + 1
            while end < s1 and vbin_of_sorted[end] == vb:
                end = end + 1
            n_b = end - pos
            min_b = wp.min(n_b, 2)
            min_total = min_total + min_b
            excess_total = excess_total + (n_b - min_b)
            pos = end

        if min_total <= ppc_max:
            extra = ppc_max - min_total
            # Pass 1: base used budget to determine remainder
            used_budget = int(0)  # noqa: UP018, RUF046
            pos = int(s0)
            while pos < s1:
                vb = vbin_of_sorted[pos]
                end = pos + 1
                while end < s1 and vbin_of_sorted[end] == vb:
                    end = end + 1
                n_b = end - pos
                min_b = wp.min(n_b, 2)
                t_b = n_b
                if n_b > min_b and excess_total > 0:
                    add_b = (extra * (n_b - min_b)) // excess_total
                    t_b = wp.min(n_b, min_b + add_b)
                used_budget = used_budget + t_b
                pos = end

            rem_budget = ppc_max - used_budget
            total_out = int(0)  # noqa: UP018, RUF046
            total_m_in = int(0)  # noqa: UP018, RUF046
            total_m_out = int(0)  # noqa: UP018, RUF046

            # Pass 2: sort each merged bin ascending by weight and count outputs
            pos = int(s0)
            while pos < s1:
                vb = vbin_of_sorted[pos]
                end = pos + 1
                while end < s1 and vbin_of_sorted[end] == vb:
                    end = end + 1
                n_b = end - pos
                min_b = wp.min(n_b, 2)
                t_b = n_b
                if n_b > min_b and excess_total > 0:
                    add_b = (extra * (n_b - min_b)) // excess_total
                    t_b = wp.min(n_b, min_b + add_b)
                if rem_budget > 0 and t_b < n_b:
                    t_b = t_b + 1
                    rem_budget = rem_budget - 1
                if n_b > t_b:
                    _resamp_heapsort(sorted_p, pos, n_b, w_in, 0)
                    counts = _count_segment_merge_device(sorted_p, pos, n_b, t_b, w_in, w_cap)
                    total_out = total_out + counts[0]
                    total_m_in = total_m_in + counts[1]
                    total_m_out = total_m_out + counts[2]
                else:
                    total_out = total_out + n_b
                pos = end

            group_mode[g] = 2
            group_out_count[g] = total_out
            group_merged_in[g] = total_m_in
            group_merged_out[g] = total_m_out
            group_split_in[g] = 0
            group_split_out[g] = 0
        else:
            # Coarse fallback when 2 * occupied_vbins > ppc_max
            _resamp_heapsort(sorted_p, s0, cnt, w_in, 0)
            counts = _count_segment_merge_device(sorted_p, s0, cnt, ppc_max, w_in, w_cap)
            group_mode[g] = 3
            group_out_count[g] = counts[0]
            group_merged_in[g] = counts[1]
            group_merged_out[g] = counts[2]
            group_split_in[g] = 0
            group_split_out[g] = 0

    @wp.kernel
    def resamp_write_groups_kernel(
        group_starts: wp.array(dtype=wp.int32),
        group_mode: wp.array(dtype=wp.int32),
        group_out_offsets: wp.array(dtype=wp.int32),
        sorted_p: wp.array(dtype=wp.int32),
        vbin_of_sorted: wp.array(dtype=wp.int32),
        r_in: wp.array(dtype=F64),
        z_in: wp.array(dtype=F64),
        vr_in: wp.array(dtype=F64),
        vt_in: wp.array(dtype=F64),
        vz_in: wp.array(dtype=F64),
        w_in: wp.array(dtype=F64),
        q_in: wp.array(dtype=wp.int32),
        g_w_min: wp.array(dtype=F64),
        n_q: int,
        nz: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        ppc_min: int,
        ppc_max: int,
        min_weight: F64,
        max_weight_ratio: F64,
        jitter_frac: F64,
        r_out: wp.array(dtype=F64),
        z_out: wp.array(dtype=F64),
        vr_out: wp.array(dtype=F64),
        vt_out: wp.array(dtype=F64),
        vz_out: wp.array(dtype=F64),
        w_out: wp.array(dtype=F64),
        q_out: wp.array(dtype=wp.int32),
    ):
        g = wp.tid()
        s0 = group_starts[g]
        s1 = group_starts[g + 1]
        cnt = s1 - s0
        if cnt <= 0:
            return
        mode = group_mode[g]
        out_pos = group_out_offsets[g]

        if mode == 0:
            for k in range(cnt):
                _emit_copy_device(
                    sorted_p[s0 + k],
                    out_pos,
                    r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                    r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                )
                out_pos = out_pos + 1
            return

        q_val = q_in[sorted_p[s0]]

        if mode == 1:
            # Split heaviest eligible particles 1-to-2
            c_val = g // n_q
            ci = c_val // nz
            cj = c_val - ci * nz
            r_lo = F64(ci) * dr
            r_hi = F64(ci + 1) * dr
            z_lo = z_min + F64(cj) * dz
            z_hi = z_min + F64(cj + 1) * dz
            min_split_w = F64(2.0) * min_weight
            need = ppc_min - cnt
            did_split = int(0)  # noqa: UP018, RUF046
            for k in range(cnt):
                p = sorted_p[s0 + k]
                wp_val = w_in[p]
                if did_split < need and wp_val >= min_split_w:
                    rv = r_in[p]
                    zv = z_in[p]
                    vrv = vr_in[p]
                    vtv = vt_in[p]
                    vzv = vz_in[p]
                    off_r = F64(0.0)
                    off_z = F64(0.0)
                    if jitter_frac > F64(0.0):
                        max_dr = wp.max(F64(0.0), wp.min(rv - r_lo, r_hi - rv))
                        max_dz = wp.max(F64(0.0), wp.min(zv - z_lo, z_hi - zv))
                        off_r = wp.min(jitter_frac * dr, F64(0.5) * max_dr)
                        off_z = wp.min(jitter_frac * dz, F64(0.5) * max_dz)
                    wh = F64(0.5) * wp_val
                    r_out[out_pos] = rv + off_r
                    z_out[out_pos] = zv + off_z
                    vr_out[out_pos] = vrv
                    vt_out[out_pos] = vtv
                    vz_out[out_pos] = vzv
                    w_out[out_pos] = wh
                    q_out[out_pos] = q_val

                    r_out[out_pos + 1] = rv - off_r
                    z_out[out_pos + 1] = zv - off_z
                    vr_out[out_pos + 1] = vrv
                    vt_out[out_pos + 1] = vtv
                    vz_out[out_pos + 1] = vzv
                    w_out[out_pos + 1] = wh
                    q_out[out_pos + 1] = q_val

                    out_pos = out_pos + 2
                    did_split = did_split + 1
                else:
                    _emit_copy_device(
                        p,
                        out_pos,
                        r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                        r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                    )
                    out_pos = out_pos + 1
            return

        w_cap = wp.max(g_w_min[g], min_weight) * max_weight_ratio

        if mode == 2:
            # Per-velocity-bin merge (sorted_p is already sorted inside each merged bin)
            min_total = int(0)  # noqa: UP018, RUF046
            excess_total = int(0)  # noqa: UP018, RUF046
            pos = int(s0)
            while pos < s1:
                vb = vbin_of_sorted[pos]
                end = pos + 1
                while end < s1 and vbin_of_sorted[end] == vb:
                    end = end + 1
                n_b = end - pos
                min_b = wp.min(n_b, 2)
                min_total = min_total + min_b
                excess_total = excess_total + (n_b - min_b)
                pos = end

            extra = ppc_max - min_total
            used_budget = int(0)  # noqa: UP018, RUF046
            pos = int(s0)
            while pos < s1:
                vb = vbin_of_sorted[pos]
                end = pos + 1
                while end < s1 and vbin_of_sorted[end] == vb:
                    end = end + 1
                n_b = end - pos
                min_b = wp.min(n_b, 2)
                t_b = n_b
                if n_b > min_b and excess_total > 0:
                    add_b = (extra * (n_b - min_b)) // excess_total
                    t_b = wp.min(n_b, min_b + add_b)
                used_budget = used_budget + t_b
                pos = end

            rem_budget = ppc_max - used_budget
            pos = int(s0)
            while pos < s1:
                vb = vbin_of_sorted[pos]
                end = pos + 1
                while end < s1 and vbin_of_sorted[end] == vb:
                    end = end + 1
                n_b = end - pos
                min_b = wp.min(n_b, 2)
                t_b = n_b
                if n_b > min_b and excess_total > 0:
                    add_b = (extra * (n_b - min_b)) // excess_total
                    t_b = wp.min(n_b, min_b + add_b)
                if rem_budget > 0 and t_b < n_b:
                    t_b = t_b + 1
                    rem_budget = rem_budget - 1
                out_pos = _write_segment_merge_device(
                    sorted_p, pos, n_b, t_b, out_pos, w_cap, q_val,
                    r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                    r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                )
                pos = end
            return

        # mode == 3: coarse group merge
        _write_segment_merge_device(
            sorted_p, s0, cnt, ppc_max, out_pos, w_cap, q_val,
            r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
            r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
        )

    # -- Stretched-mesh resampling kernels (Tier 2.2 / E2) ---------------------
    from .stretched_mesh import wp_stretched_cell_index_1d

    @wp.kernel
    def resamp_cell_q_key_stretched_kernel(
        r_in: wp.array(dtype=F64),
        z_in: wp.array(dtype=F64),
        q_in: wp.array(dtype=wp.int32),
        unique_q: wp.array(dtype=wp.int32),
        n_q: int,
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        keys: wp.array(dtype=wp.int64),
        values: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        ci = wp_stretched_cell_index_1d(r_in[p], F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
        cj = wp_stretched_cell_index_1d(z_in[p], z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
        c = ci * nz + cj
        qi = _find_q_index(q_in[p], unique_q, n_q)
        g = c * n_q + qi
        keys[p] = wp.int64(g) * RESAMP_SLOT_STRIDE + wp.int64(p)
        values[p] = p

    @wp.kernel
    def resamp_write_groups_stretched_kernel(
        group_starts: wp.array(dtype=wp.int32),
        group_mode: wp.array(dtype=wp.int32),
        group_out_offsets: wp.array(dtype=wp.int32),
        sorted_p: wp.array(dtype=wp.int32),
        vbin_of_sorted: wp.array(dtype=wp.int32),
        r_in: wp.array(dtype=F64),
        z_in: wp.array(dtype=F64),
        vr_in: wp.array(dtype=F64),
        vt_in: wp.array(dtype=F64),
        vz_in: wp.array(dtype=F64),
        w_in: wp.array(dtype=F64),
        q_in: wp.array(dtype=wp.int32),
        g_w_min: wp.array(dtype=F64),
        n_q: int,
        nz: int,
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64),
        dz_cells: wp.array(dtype=F64),
        ppc_min: int,
        ppc_max: int,
        min_weight: F64,
        max_weight_ratio: F64,
        jitter_frac: F64,
        r_out: wp.array(dtype=F64),
        z_out: wp.array(dtype=F64),
        vr_out: wp.array(dtype=F64),
        vt_out: wp.array(dtype=F64),
        vz_out: wp.array(dtype=F64),
        w_out: wp.array(dtype=F64),
        q_out: wp.array(dtype=wp.int32),
    ):
        g = wp.tid()
        s0 = group_starts[g]
        s1 = group_starts[g + 1]
        cnt = s1 - s0
        if cnt <= 0:
            return
        mode = group_mode[g]
        out_pos = group_out_offsets[g]

        if mode == 0:
            for k in range(cnt):
                _emit_copy_device(
                    sorted_p[s0 + k],
                    out_pos,
                    r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                    r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                )
                out_pos = out_pos + 1
            return

        q_val = q_in[sorted_p[s0]]

        if mode == 1:
            c_val = g // n_q
            ci = c_val // nz
            cj = c_val - ci * nz
            r_lo = r_nodes[ci]
            r_hi = r_nodes[ci + 1]
            dr_c = dr_cells[ci]
            z_lo = z_nodes[cj]
            z_hi = z_nodes[cj + 1]
            dz_c = dz_cells[cj]
            min_split_w = F64(2.0) * min_weight
            need = ppc_min - cnt
            did_split = int(0)  # noqa: UP018, RUF046
            for k in range(cnt):
                p = sorted_p[s0 + k]
                wp_val = w_in[p]
                if did_split < need and wp_val >= min_split_w:
                    rv = r_in[p]
                    zv = z_in[p]
                    vrv = vr_in[p]
                    vtv = vt_in[p]
                    vzv = vz_in[p]
                    off_r = F64(0.0)
                    off_z = F64(0.0)
                    if jitter_frac > F64(0.0):
                        max_dr = wp.max(F64(0.0), wp.min(rv - r_lo, r_hi - rv))
                        max_dz = wp.max(F64(0.0), wp.min(zv - z_lo, z_hi - zv))
                        off_r = wp.min(jitter_frac * dr_c, F64(0.5) * max_dr)
                        off_z = wp.min(jitter_frac * dz_c, F64(0.5) * max_dz)
                    wh = F64(0.5) * wp_val
                    r_out[out_pos] = rv + off_r
                    z_out[out_pos] = zv + off_z
                    vr_out[out_pos] = vrv
                    vt_out[out_pos] = vtv
                    vz_out[out_pos] = vzv
                    w_out[out_pos] = wh
                    q_out[out_pos] = q_val

                    r_out[out_pos + 1] = rv - off_r
                    z_out[out_pos + 1] = zv - off_z
                    vr_out[out_pos + 1] = vrv
                    vt_out[out_pos + 1] = vtv
                    vz_out[out_pos + 1] = vzv
                    w_out[out_pos + 1] = wh
                    q_out[out_pos + 1] = q_val

                    out_pos = out_pos + 2
                    did_split = did_split + 1
                else:
                    _emit_copy_device(
                        p,
                        out_pos,
                        r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                        r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                    )
                    out_pos = out_pos + 1
            return

        w_cap = wp.max(g_w_min[g], min_weight) * max_weight_ratio

        if mode == 2:
            min_total = int(0)  # noqa: UP018, RUF046
            excess_total = int(0)  # noqa: UP018, RUF046
            pos = int(s0)
            while pos < s1:
                vb = vbin_of_sorted[pos]
                end = pos + 1
                while end < s1 and vbin_of_sorted[end] == vb:
                    end = end + 1
                n_b = end - pos
                min_b = wp.min(n_b, 2)
                min_total = min_total + min_b
                excess_total = excess_total + (n_b - min_b)
                pos = end

            extra = ppc_max - min_total
            used_budget = int(0)  # noqa: UP018, RUF046
            pos = int(s0)
            while pos < s1:
                vb = vbin_of_sorted[pos]
                end = pos + 1
                while end < s1 and vbin_of_sorted[end] == vb:
                    end = end + 1
                n_b = end - pos
                min_b = wp.min(n_b, 2)
                t_b = n_b
                if n_b > min_b and excess_total > 0:
                    add_b = (extra * (n_b - min_b)) // excess_total
                    t_b = wp.min(n_b, min_b + add_b)
                used_budget = used_budget + t_b
                pos = end

            rem_budget = ppc_max - used_budget
            pos = int(s0)
            while pos < s1:
                vb = vbin_of_sorted[pos]
                end = pos + 1
                while end < s1 and vbin_of_sorted[end] == vb:
                    end = end + 1
                n_b = end - pos
                min_b = wp.min(n_b, 2)
                t_b = n_b
                if n_b > min_b and excess_total > 0:
                    add_b = (extra * (n_b - min_b)) // excess_total
                    t_b = wp.min(n_b, min_b + add_b)
                if rem_budget > 0 and t_b < n_b:
                    t_b = t_b + 1
                    rem_budget = rem_budget - 1
                out_pos = _write_segment_merge_device(
                    sorted_p, pos, n_b, t_b, out_pos, w_cap, q_val,
                    r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                    r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                )
                pos = end
            return

        _write_segment_merge_device(
            sorted_p, s0, cnt, ppc_max, out_pos, w_cap, q_val,
            r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
            r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
        )


def _resolve_stretched_device_mesh(stretched_mesh: Any, dev: Any) -> Any:
    if stretched_mesh is None:
        return None
    if hasattr(stretched_mesh, "r_nodes") and hasattr(stretched_mesh, "r_kind"):
        return stretched_mesh
    sgrid = getattr(stretched_mesh, "stretched_grid", stretched_mesh)
    from .warp_stretched_kernels import StretchedDeviceMesh

    return StretchedDeviceMesh.from_stretched_grid(sgrid, dev)


def _resolve_warp_device(device: str) -> Any:
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is unavailable")
    wp.init()
    requested = device.strip().lower()
    if requested == "cuda":
        requested = "cuda:0"
    if requested != "cpu" and not requested.startswith("cuda:"):
        raise PIC2DDeviceError("device must be 'cpu', 'cuda', or 'cuda:N'")
    try:
        return wp.get_device(requested)
    except (RuntimeError, ValueError) as error:
        raise PIC2DDeviceError(f"Warp device {requested!r} is unavailable") from error


def resample_particles_warp(
    particles: WeightedParticleArrays,
    grid: Grid2D,
    config: ResamplingConfig = _DEFAULT_CONFIG,
    *,
    device: str = "cuda:0",
    stretched_mesh: Any = None,
) -> ResamplingResult:
    """Cell-parallel conservative particle resampler running on NVIDIA Warp (CUDA or CPU).

    Uses a 2-stage radix sort (``wp.utils.radix_sort_pairs``) to group particles by
    ``(cell_id, charge_state, velocity_bin)``, a cell-parallel planning pass with
    ``wp.utils.array_scan`` prefix sums for race-free disjoint output offsets, and a
    cell-parallel write pass executing the exact same N-to-2 merger and 1-to-2 splitter
    as :func:`resample_particles_cpu`.
    """

    dev = _resolve_warp_device(device)
    n_particles = particles.count
    if n_particles == 0:
        return ResamplingResult(
            particles=WeightedParticleArrays.empty(),
            merged_in=0,
            merged_out=0,
            split_in=0,
            split_out=0,
            rel_weight_err=0.0,
            rel_momentum_err=0.0,
            rel_energy_err=0.0,
        )

    assert particles.charge_state is not None
    nr, nz = grid.cell_shape
    n_cells = nr * nz
    unique_q = np.unique(particles.charge_state).astype(np.int32, copy=False)
    n_q = int(unique_q.size)
    n_groups = n_cells * n_q
    vbins_axis = config.velocity_bins_per_axis
    n_vbins = vbins_axis**3
    slot_stride = n_particles + 1

    if n_groups * n_vbins * slot_stride >= (1 << 62):
        raise PIC2DValidationError(
            "resample_particles_warp sort key space exceeds signed int64 capacity"
        )

    # Upload inputs
    r_in = wp.array(particles.r_m, dtype=F64, device=dev)
    z_in = wp.array(particles.z_m, dtype=F64, device=dev)
    vr_in = wp.array(particles.vr_m_per_s, dtype=F64, device=dev)
    vt_in = wp.array(particles.vt_m_per_s, dtype=F64, device=dev)
    vz_in = wp.array(particles.vz_m_per_s, dtype=F64, device=dev)
    w_in = wp.array(particles.weight, dtype=F64, device=dev)
    q_in = wp.array(particles.charge_state, dtype=wp.int32, device=dev)
    unique_q_wp = wp.array(unique_q, dtype=wp.int32, device=dev)

    # Stage 1: radix sort by (cell_id, q_idx, orig_idx)
    sm = _resolve_stretched_device_mesh(stretched_mesh, dev)
    keys1 = wp.zeros(2 * n_particles, dtype=wp.int64, device=dev)
    vals1 = wp.zeros(2 * n_particles, dtype=wp.int32, device=dev)
    if sm is not None:
        wp.launch(
            resamp_cell_q_key_stretched_kernel,
            dim=n_particles,
            inputs=[
                r_in,
                z_in,
                q_in,
                unique_q_wp,
                n_q,
                sm.r_nodes,
                sm.z_nodes,
                sm.r_max,
                sm.z_min,
                sm.z_max,
                sm.r_kind,
                sm.r_strength,
                sm.r_anchor,
                sm.z_kind,
                sm.z_strength,
                sm.z_anchor,
                nr,
                nz,
                keys1,
                vals1,
            ],
            device=dev,
        )
    else:
        wp.launch(
            resamp_cell_q_key_kernel,
            dim=n_particles,
            inputs=[
                r_in,
                z_in,
                q_in,
                unique_q_wp,
                n_q,
                grid.dr_m,
                grid.dz_m,
                grid.geometry.z_min_m,
                nr,
                nz,
                keys1,
                vals1,
            ],
            device=dev,
        )
    with wp.ScopedDevice(dev):
        wp.utils.radix_sort_pairs(keys1, vals1, n_particles)

    group_starts = wp.zeros(n_groups + 1, dtype=wp.int32, device=dev)
    wp.launch(
        resamp_group_starts_kernel,
        dim=n_groups + 1,
        inputs=[keys1, n_particles, group_starts],
        device=dev,
    )

    # Per-group moments (velocity mean/std and minimum weight)
    g_vr_mean = wp.zeros(n_groups, dtype=F64, device=dev)
    g_vt_mean = wp.zeros(n_groups, dtype=F64, device=dev)
    g_vz_mean = wp.zeros(n_groups, dtype=F64, device=dev)
    g_sr = wp.zeros(n_groups, dtype=F64, device=dev)
    g_st = wp.zeros(n_groups, dtype=F64, device=dev)
    g_sz = wp.zeros(n_groups, dtype=F64, device=dev)
    g_w_min = wp.zeros(n_groups, dtype=F64, device=dev)
    wp.launch(
        resamp_group_moments_kernel,
        dim=n_groups,
        inputs=[
            group_starts,
            vals1,
            vr_in,
            vt_in,
            vz_in,
            w_in,
            config.target_ppc_max,
            vbins_axis,
            g_vr_mean,
            g_vt_mean,
            g_vz_mean,
            g_sr,
            g_st,
            g_sz,
            g_w_min,
        ],
        device=dev,
    )

    # Stage 2: radix sort by (group_id, vbin, orig_idx)
    keys2 = wp.zeros(2 * n_particles, dtype=wp.int64, device=dev)
    vals2 = wp.zeros(2 * n_particles, dtype=wp.int32, device=dev)
    wp.launch(
        resamp_vbin_key_kernel,
        dim=n_particles,
        inputs=[
            keys1,
            vals1,
            group_starts,
            vr_in,
            vt_in,
            vz_in,
            g_vr_mean,
            g_vt_mean,
            g_vz_mean,
            g_sr,
            g_st,
            g_sz,
            config.target_ppc_max,
            vbins_axis,
            n_vbins,
            wp.int64(slot_stride),
            keys2,
            vals2,
        ],
        device=dev,
    )
    with wp.ScopedDevice(dev):
        wp.utils.radix_sort_pairs(keys2, vals2, n_particles)

    sorted_p = wp.zeros(n_particles, dtype=wp.int32, device=dev)
    vbin_of_sorted = wp.zeros(n_particles, dtype=wp.int32, device=dev)
    wp.launch(
        resamp_unpack_vbin_kernel,
        dim=n_particles,
        inputs=[keys2, vals2, n_vbins, wp.int64(slot_stride), sorted_p, vbin_of_sorted],
        device=dev,
    )

    # Pass 1: cell-parallel plan, within-bin/group weight sort, and output counts
    group_mode = wp.zeros(n_groups, dtype=wp.int32, device=dev)
    group_out_count = wp.zeros(n_groups + 1, dtype=wp.int32, device=dev)
    group_out_offsets = wp.zeros(n_groups + 1, dtype=wp.int32, device=dev)
    group_merged_in = wp.zeros(n_groups, dtype=wp.int32, device=dev)
    group_merged_out = wp.zeros(n_groups, dtype=wp.int32, device=dev)
    group_split_in = wp.zeros(n_groups, dtype=wp.int32, device=dev)
    group_split_out = wp.zeros(n_groups, dtype=wp.int32, device=dev)

    wp.launch(
        resamp_plan_groups_kernel,
        dim=n_groups,
        inputs=[
            group_starts,
            sorted_p,
            vbin_of_sorted,
            w_in,
            g_w_min,
            config.target_ppc_min,
            config.target_ppc_max,
            config.min_weight,
            config.max_weight_ratio,
            group_mode,
            group_out_count,
            group_merged_in,
            group_merged_out,
            group_split_in,
            group_split_out,
        ],
        device=dev,
    )

    with wp.ScopedDevice(dev):
        wp.utils.array_scan(group_out_count, group_out_offsets, inclusive=False)

    wp.synchronize_device(dev)
    total_out = int(group_out_offsets.numpy()[n_groups])
    merged_in = int(np.sum(group_merged_in.numpy(), dtype=np.int64))
    merged_out = int(np.sum(group_merged_out.numpy(), dtype=np.int64))
    split_in = int(np.sum(group_split_in.numpy(), dtype=np.int64))
    split_out = int(np.sum(group_split_out.numpy(), dtype=np.int64))

    # Pass 2: cell-parallel race-free output write
    r_out = wp.zeros(total_out, dtype=F64, device=dev)
    z_out = wp.zeros(total_out, dtype=F64, device=dev)
    vr_out = wp.zeros(total_out, dtype=F64, device=dev)
    vt_out = wp.zeros(total_out, dtype=F64, device=dev)
    vz_out = wp.zeros(total_out, dtype=F64, device=dev)
    w_out = wp.zeros(total_out, dtype=F64, device=dev)
    q_out = wp.zeros(total_out, dtype=wp.int32, device=dev)

    if sm is not None:
        wp.launch(
            resamp_write_groups_stretched_kernel,
            dim=n_groups,
            inputs=[
                group_starts,
                group_mode,
                group_out_offsets,
                sorted_p,
                vbin_of_sorted,
                r_in,
                z_in,
                vr_in,
                vt_in,
                vz_in,
                w_in,
                q_in,
                g_w_min,
                n_q,
                nz,
                sm.r_nodes,
                sm.z_nodes,
                sm.dr_cells,
                sm.dz_cells,
                config.target_ppc_min,
                config.target_ppc_max,
                config.min_weight,
                config.max_weight_ratio,
                config.split_position_jitter_frac,
                r_out,
                z_out,
                vr_out,
                vt_out,
                vz_out,
                w_out,
                q_out,
            ],
            device=dev,
        )
    else:
        wp.launch(
            resamp_write_groups_kernel,
            dim=n_groups,
            inputs=[
                group_starts,
                group_mode,
                group_out_offsets,
                sorted_p,
                vbin_of_sorted,
                r_in,
                z_in,
                vr_in,
                vt_in,
                vz_in,
                w_in,
                q_in,
                g_w_min,
                n_q,
                nz,
                grid.dr_m,
                grid.dz_m,
                grid.geometry.z_min_m,
                config.target_ppc_min,
                config.target_ppc_max,
                config.min_weight,
                config.max_weight_ratio,
                config.split_position_jitter_frac,
                r_out,
                z_out,
                vr_out,
                vt_out,
                vz_out,
                w_out,
                q_out,
            ],
            device=dev,
        )
    wp.synchronize_device(dev)

    out = WeightedParticleArrays(
        r_m=r_out.numpy(),
        z_m=z_out.numpy(),
        vr_m_per_s=vr_out.numpy(),
        vt_m_per_s=vt_out.numpy(),
        vz_m_per_s=vz_out.numpy(),
        weight=w_out.numpy(),
        charge_state=q_out.numpy(),
    )
    rel_w, rel_p, rel_e = _conservation_errors(particles, out)
    return ResamplingResult(
        particles=out,
        merged_in=merged_in,
        merged_out=merged_out,
        split_in=split_in,
        split_out=split_out,
        rel_weight_err=rel_w,
        rel_momentum_err=rel_p,
        rel_energy_err=rel_e,
    )


def resample_device_arrays_warp(
    grid: Grid2D,
    r_in: Any,
    z_in: Any,
    vr_in: Any,
    vt_in: Any,
    vz_in: Any,
    w_in: Any,
    q_in: Any,
    n_particles: int,
    config: ResamplingConfig = _DEFAULT_CONFIG,
    *,
    device: Any,
    max_charge_state: int = 1,
    stretched_mesh: Any = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, int, int, int, int, int]:
    """Device-resident conservative N-to-2 merge & 1-to-2 split (zero host particle transfer).

    Accepts already-compacted 1-D device arrays of length ``>= n_particles`` and returns
    ``(r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out, total_out, merged_in, merged_out, split_in, split_out)``.
    """

    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is unavailable")
    dev = wp.get_device(device)
    if n_particles <= 0:
        empty_f = wp.zeros(0, dtype=F64, device=dev)
        empty_i = wp.zeros(0, dtype=wp.int32, device=dev)
        return empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, empty_i, 0, 0, 0, 0, 0

    nr, nz = grid.cell_shape
    n_cells = nr * nz
    unique_q = np.arange(1, max(int(max_charge_state), 1) + 1, dtype=np.int32)
    n_q = int(unique_q.size)
    n_groups = n_cells * n_q
    vbins_axis = config.velocity_bins_per_axis
    n_vbins = vbins_axis**3
    slot_stride = n_particles + 1
    unique_q_wp = wp.array(unique_q, dtype=wp.int32, device=dev)

    sm = _resolve_stretched_device_mesh(stretched_mesh, dev)
    keys1 = wp.zeros(2 * n_particles, dtype=wp.int64, device=dev)
    vals1 = wp.zeros(2 * n_particles, dtype=wp.int32, device=dev)
    if sm is not None:
        wp.launch(
            resamp_cell_q_key_stretched_kernel,
            dim=n_particles,
            inputs=[
                r_in, z_in, q_in, unique_q_wp, n_q,
                sm.r_nodes, sm.z_nodes, sm.r_max, sm.z_min, sm.z_max,
                sm.r_kind, sm.r_strength, sm.r_anchor,
                sm.z_kind, sm.z_strength, sm.z_anchor,
                nr, nz, keys1, vals1,
            ],
            device=dev,
        )
    else:
        wp.launch(
            resamp_cell_q_key_kernel,
            dim=n_particles,
            inputs=[
                r_in, z_in, q_in, unique_q_wp, n_q,
                grid.dr_m, grid.dz_m, grid.geometry.z_min_m, nr, nz,
                keys1, vals1,
            ],
            device=dev,
        )
    with wp.ScopedDevice(dev):
        wp.utils.radix_sort_pairs(keys1, vals1, n_particles)

    group_starts = wp.zeros(n_groups + 1, dtype=wp.int32, device=dev)
    wp.launch(resamp_group_starts_kernel, dim=n_groups + 1, inputs=[keys1, n_particles, group_starts], device=dev)

    g_vr_mean = wp.zeros(n_groups, dtype=F64, device=dev)
    g_vt_mean = wp.zeros(n_groups, dtype=F64, device=dev)
    g_vz_mean = wp.zeros(n_groups, dtype=F64, device=dev)
    g_sr = wp.zeros(n_groups, dtype=F64, device=dev)
    g_st = wp.zeros(n_groups, dtype=F64, device=dev)
    g_sz = wp.zeros(n_groups, dtype=F64, device=dev)
    g_w_min = wp.zeros(n_groups, dtype=F64, device=dev)
    wp.launch(
        resamp_group_moments_kernel,
        dim=n_groups,
        inputs=[
            group_starts, vals1, vr_in, vt_in, vz_in, w_in,
            config.target_ppc_max, vbins_axis,
            g_vr_mean, g_vt_mean, g_vz_mean, g_sr, g_st, g_sz, g_w_min,
        ],
        device=dev,
    )

    keys2 = wp.zeros(2 * n_particles, dtype=wp.int64, device=dev)
    vals2 = wp.zeros(2 * n_particles, dtype=wp.int32, device=dev)
    wp.launch(
        resamp_vbin_key_kernel,
        dim=n_particles,
        inputs=[
            keys1, vals1, group_starts, vr_in, vt_in, vz_in,
            g_vr_mean, g_vt_mean, g_vz_mean, g_sr, g_st, g_sz,
            config.target_ppc_max, vbins_axis, n_vbins, wp.int64(slot_stride),
            keys2, vals2,
        ],
        device=dev,
    )
    with wp.ScopedDevice(dev):
        wp.utils.radix_sort_pairs(keys2, vals2, n_particles)

    sorted_p = wp.zeros(n_particles, dtype=wp.int32, device=dev)
    vbin_of_sorted = wp.zeros(n_particles, dtype=wp.int32, device=dev)
    wp.launch(
        resamp_unpack_vbin_kernel,
        dim=n_particles,
        inputs=[keys2, vals2, n_vbins, wp.int64(slot_stride), sorted_p, vbin_of_sorted],
        device=dev,
    )

    group_mode = wp.zeros(n_groups, dtype=wp.int32, device=dev)
    group_out_count = wp.zeros(n_groups + 1, dtype=wp.int32, device=dev)
    group_out_offsets = wp.zeros(n_groups + 1, dtype=wp.int32, device=dev)
    group_merged_in = wp.zeros(n_groups, dtype=wp.int32, device=dev)
    group_merged_out = wp.zeros(n_groups, dtype=wp.int32, device=dev)
    group_split_in = wp.zeros(n_groups, dtype=wp.int32, device=dev)
    group_split_out = wp.zeros(n_groups, dtype=wp.int32, device=dev)

    wp.launch(
        resamp_plan_groups_kernel,
        dim=n_groups,
        inputs=[
            group_starts, sorted_p, vbin_of_sorted, w_in, g_w_min,
            config.target_ppc_min, config.target_ppc_max,
            config.min_weight, config.max_weight_ratio,
            group_mode, group_out_count,
            group_merged_in, group_merged_out, group_split_in, group_split_out,
        ],
        device=dev,
    )
    with wp.ScopedDevice(dev):
        wp.utils.array_scan(group_out_count, group_out_offsets, inclusive=False)

    wp.synchronize_device(dev)
    total_out = int(group_out_offsets.numpy()[n_groups])
    merged_in = int(np.sum(group_merged_in.numpy(), dtype=np.int64))
    merged_out = int(np.sum(group_merged_out.numpy(), dtype=np.int64))
    split_in = int(np.sum(group_split_in.numpy(), dtype=np.int64))
    split_out = int(np.sum(group_split_out.numpy(), dtype=np.int64))

    r_out = wp.zeros(max(total_out, 1), dtype=F64, device=dev)
    z_out = wp.zeros(max(total_out, 1), dtype=F64, device=dev)
    vr_out = wp.zeros(max(total_out, 1), dtype=F64, device=dev)
    vt_out = wp.zeros(max(total_out, 1), dtype=F64, device=dev)
    vz_out = wp.zeros(max(total_out, 1), dtype=F64, device=dev)
    w_out = wp.zeros(max(total_out, 1), dtype=F64, device=dev)
    q_out = wp.zeros(max(total_out, 1), dtype=wp.int32, device=dev)

    if total_out > 0:
        if sm is not None:
            wp.launch(
                resamp_write_groups_stretched_kernel,
                dim=n_groups,
                inputs=[
                    group_starts, group_mode, group_out_offsets, sorted_p, vbin_of_sorted,
                    r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                    g_w_min, n_q, nz,
                    sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
                    config.target_ppc_min, config.target_ppc_max,
                    config.min_weight, config.max_weight_ratio,
                    config.split_position_jitter_frac,
                    r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                ],
                device=dev,
            )
        else:
            wp.launch(
                resamp_write_groups_kernel,
                dim=n_groups,
                inputs=[
                    group_starts, group_mode, group_out_offsets, sorted_p, vbin_of_sorted,
                    r_in, z_in, vr_in, vt_in, vz_in, w_in, q_in,
                    g_w_min, n_q, nz,
                    grid.dr_m, grid.dz_m, grid.geometry.z_min_m,
                    config.target_ppc_min, config.target_ppc_max,
                    config.min_weight, config.max_weight_ratio,
                    config.split_position_jitter_frac,
                    r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out,
                ],
                device=dev,
            )
        wp.synchronize_device(dev)

    return r_out, z_out, vr_out, vt_out, vz_out, w_out, q_out, total_out, merged_in, merged_out, split_in, split_out


__all__ = [
    "ResamplingConfig",
    "ResamplingResult",
    "WeightedParticleArrays",
    "exact_2atom_w2_distance",
    "exact_2atom_w2_squared",
    "merge_cluster_n_to_2",
    "merge_cluster_n_to_2_w2_metric",
    "resample_device_arrays_warp",
    "resample_particles_cpu",
    "resample_particles_warp",
    "split_sparse_cells",
]
