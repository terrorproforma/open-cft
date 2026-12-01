"""Axisymmetric (2D-rz) Darwin magneto-inductive electromagnetic solver for PIC2D.

Implements a radiation-free self-consistent Darwin electromagnetic model on the
``(nr+1, nz+1)`` radial-major node grid (``values[r_index, z_index]``).  By
dropping the transverse displacement current ``eps_0 mu_0 dE_T/dt``, electromagnetic
light waves are eliminated so the timestep remains governed by plasma kinetics
(zero Courant speed-of-light restriction ``c dt < dx``), while retaining the exact
self-magnetic fields and Faraday inductive electric field relevant to CFT and
Hall-thruster discharges:

1. **Azimuthal self-field ``B_theta(r, z)``** from axial plasma current ``J_z`` via
   Ampère's law:

   ``B_theta(r, z) = (mu_0 / r) * integral_0^r J_z(r', z) r' dr'``

   integrated radially with exact piecewise-linear ``J_z`` finite-volume quadrature
   (matching the bilinear shape-function area weights of ``mesh.py``) and exact
   axis regularity ``B_theta(0, z) = 0``.  Reproduces ``B_theta = mu_0 J_0 r / 2``
   for uniform ``J_z = J_0`` to machine precision.

2. **Poloidal vector potential ``A_theta(r, z)`` and self-fields ``(B_r_self, B_z_self)``**
   from azimuthal Hall/drift current ``J_theta(r, z)`` via the axisymmetric
   vector-Poisson / Grad-Shafranov elliptic equation in flux variable
   ``psi = r A_theta``:

   ``-(d/dr((1/r) d(r A_theta)/dr) + d^2 A_theta / dz^2) = mu_0 J_theta``

   discretised as a symmetric positive-definite conservative finite-volume
   operator solved with a cached sparse LU factorisation (``scipy.sparse.linalg.splu``),
   with optional implicit skin-depth Helmholtz stabilisation
   ``(-Delta* + mu_0 * sigma_p / dt) dA_theta = mu_0 J_theta + Delta* A_theta^n``
   for high-density plasmas where the electron skin depth ``c / omega_pe`` is
   comparable to or smaller than the channel scale.  The discrete curl
   ``B_r = -dA_theta/dz``, ``B_z = (1/r) d(r A_theta)/dr`` uses commuting
   second-order operators with the exact L'Hôpital axis limit
   ``B_z(0, z) = 2 dA_theta/dr|_{r=0}``, ensuring discrete ``div(B_self) == 0``
   to machine precision at every node including the axis and boundaries.

3. **Inductive azimuthal electric field ``E_theta(r, z)``**:

   ``E_theta = -(A_theta^{n+1} - A_theta^n) / dt``

   which satisfies discrete Faraday's law ``curl(E_theta e_theta) = -dB_self/dt``
   identically to machine precision.

4. **Bilinear current deposition** (CPU reference ``deposit_current_cpu`` +
   Warp-optional GPU kernels ``deposit_current_j_rz_theta_kernel`` and
   ``ampere_b_theta_kernel``) conserving ``integral J_z dA`` against
   ``sum(q W v_z / dz)`` using ``MeshMasks.shape_volume_m3``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, pi
from numbers import Real
from typing import Any, Literal

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve

from .mesh import MeshMasks, cell_index
from .models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    LIGHT_SPEED_M_PER_S,
    Grid2D,
    PIC2DValidationError,
    ParticleArrays,
    Species2D,
)

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


MU_0_H_PER_M: float = 1.0 / (EPSILON_0_F_PER_M * LIGHT_SPEED_M_PER_S**2)

_ALLOWED_BOUNDARY_MODES = ("open", "dirichlet")
_CONFIG_KEYS = frozenset({
    "enabled",
    "include_self_b_theta",
    "include_self_b_rz",
    "include_inductive_e_theta",
    "damping_alpha",
    "max_b_self_t",
    "boundary_mode",
})


def _bool_field(name: str, value: object) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise PIC2DValidationError(f"{name} must be a boolean, not {type(value).__name__}")
    return bool(value)


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    converted = float(value)
    if not isfinite(converted):
        raise PIC2DValidationError(f"{name} must be finite")
    return converted


def _positive_real(name: str, value: object) -> float:
    converted = _finite_real(name, value)
    if converted <= 0.0:
        raise PIC2DValidationError(f"{name} must be positive")
    return converted


def _resolve_grid_and_shape_vol(
    masks_or_grid: MeshMasks | Grid2D,
) -> tuple[Grid2D, np.ndarray]:
    if isinstance(masks_or_grid, MeshMasks):
        return masks_or_grid.grid, masks_or_grid.shape_volume_m3
    if isinstance(masks_or_grid, Grid2D):
        return masks_or_grid, full_box_shape_volumes(masks_or_grid)
    raise PIC2DValidationError(
        f"expected Grid2D or MeshMasks, got {type(masks_or_grid).__name__}"
    )


def _validate_node_array(name: str, array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float64)
    if arr.shape != shape:
        raise PIC2DValidationError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise PIC2DValidationError(f"{name} must contain only finite values")
    return arr


@dataclass(frozen=True, slots=True)
class DarwinEMConfig:
    """Validated configuration for the axisymmetric Darwin magneto-inductive solver.

    Attributes
    ----------
    enabled:
        Master switch.  When ``False`` (default), the solver returns exact zero
        self-fields without altering electrostatic PIC behaviour.
    include_self_b_theta:
        Enable Ampère's law azimuthal self-magnetic field ``B_theta(r, z)`` from ``J_z``.
    include_self_b_rz:
        Enable Grad-Shafranov / vector-Poisson poloidal self-fields
        ``(B_r_self, B_z_self)`` and vector potential ``A_theta`` from ``J_theta``.
    include_inductive_e_theta:
        Enable Faraday inductive azimuthal electric field
        ``E_theta = -(A_theta^{n+1} - A_theta^n) / dt``.
    damping_alpha:
        Exponential relaxation factor in ``(0, 1]`` applied to self-field updates.
        ``1.0`` (default) applies the instantaneous Darwin solution with no lag;
        smaller values damp high-frequency particle-noise jitter across steps.
    max_b_self_t:
        Positive safety cap (in tesla) on ``|B_self|`` at any node to prevent
        unphysical PIC current noise from destabilising particle gyro-motion.
    boundary_mode:
        Outer boundary condition for ``A_theta`` (axis ``r = 0`` is always
        Dirichlet ``A_theta = 0``):

        * ``"open"`` (default): homogeneous Neumann ``d(r A_theta)/dr = 0`` at
          ``r = r_max`` (``B_z = 0``, free ``1/r`` decay) and ``dA_theta/dz = 0``
          at ``z = z_min, z_max`` (``B_r = 0``).  Exact for an infinite solenoid.
        * ``"dirichlet"``: perfectly conducting outer box ``A_theta = 0`` on
          ``r = r_max``, ``z = z_min``, ``z = z_max``.
    """

    enabled: bool = False
    include_self_b_theta: bool = True
    include_self_b_rz: bool = True
    include_inductive_e_theta: bool = True
    damping_alpha: float = 1.0
    max_b_self_t: float = 0.5
    boundary_mode: Literal["open", "dirichlet"] = "open"

    def __post_init__(self) -> None:
        enabled = _bool_field("enabled", self.enabled)
        include_b_theta = _bool_field("include_self_b_theta", self.include_self_b_theta)
        include_b_rz = _bool_field("include_self_b_rz", self.include_self_b_rz)
        include_e_theta = _bool_field("include_inductive_e_theta", self.include_inductive_e_theta)
        alpha = _positive_real("damping_alpha", self.damping_alpha)
        if alpha > 1.0:
            raise PIC2DValidationError("damping_alpha must lie in (0, 1]")
        max_b = _positive_real("max_b_self_t", self.max_b_self_t)
        if not isinstance(self.boundary_mode, str) or self.boundary_mode not in _ALLOWED_BOUNDARY_MODES:
            raise PIC2DValidationError(
                f"boundary_mode must be one of {_ALLOWED_BOUNDARY_MODES}, got {self.boundary_mode!r}"
            )
        object.__setattr__(self, "enabled", enabled)
        object.__setattr__(self, "include_self_b_theta", include_b_theta)
        object.__setattr__(self, "include_self_b_rz", include_b_rz)
        object.__setattr__(self, "include_inductive_e_theta", include_e_theta)
        object.__setattr__(self, "damping_alpha", alpha)
        object.__setattr__(self, "max_b_self_t", max_b)

    def to_dict(self) -> dict[str, object]:
        record: dict[str, object] = {
            "enabled": self.enabled,
            "include_self_b_theta": self.include_self_b_theta,
            "include_self_b_rz": self.include_self_b_rz,
            "include_inductive_e_theta": self.include_inductive_e_theta,
            "damping_alpha": self.damping_alpha,
            "max_b_self_t": self.max_b_self_t,
            "boundary_mode": self.boundary_mode,
        }
        return record

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "DarwinEMConfig":
        if not isinstance(data, Mapping):
            raise PIC2DValidationError(f"DarwinEMConfig.from_dict expects a mapping, got {type(data).__name__}")
        unknown = set(data.keys()) - _CONFIG_KEYS
        if unknown:
            raise PIC2DValidationError(f"unknown DarwinEMConfig keys: {sorted(unknown)}")
        return cls(
            enabled=data.get("enabled", False),  # type: ignore[arg-type]
            include_self_b_theta=data.get("include_self_b_theta", True),  # type: ignore[arg-type]
            include_self_b_rz=data.get("include_self_b_rz", True),  # type: ignore[arg-type]
            include_inductive_e_theta=data.get("include_inductive_e_theta", True),  # type: ignore[arg-type]
            damping_alpha=data.get("damping_alpha", 1.0),  # type: ignore[arg-type]
            max_b_self_t=data.get("max_b_self_t", 0.5),  # type: ignore[arg-type]
            boundary_mode=data.get("boundary_mode", "open"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class DarwinFieldResult:
    """Self-consistent Darwin electromagnetic fields on the ``(nr+1, nz+1)`` node mesh."""

    a_theta: np.ndarray
    b_r_self: np.ndarray
    b_theta_self: np.ndarray
    b_z_self: np.ndarray
    e_theta_ind: np.ndarray
    magnetic_energy_j: float
    max_b_self_t: float
    clamped_nodes: int = 0


def full_box_node_volumes(grid: Grid2D) -> np.ndarray:
    """Cylindrical finite-volume control volumes (m^3) partitioning the full Grid2D box."""

    nr, nz = grid.cell_shape
    r = grid.r_m
    dr = grid.dr_m
    dz = grid.dz_m
    r_mid = 0.5 * (r[:-1] + r[1:])

    area_r = np.empty(nr + 1, dtype=np.float64)
    area_r[0] = pi * r_mid[0] ** 2
    area_r[1:nr] = pi * (r_mid[1:] ** 2 - r_mid[:-1] ** 2)
    area_r[nr] = pi * (r[nr] ** 2 - r_mid[nr - 1] ** 2)

    len_z = np.full(nz + 1, dz, dtype=np.float64)
    len_z[0] = 0.5 * dz
    len_z[nz] = 0.5 * dz
    return area_r[:, None] * len_z[None, :]


def full_box_shape_volumes(grid: Grid2D) -> np.ndarray:
    """Bilinear hat shape-function node volumes (m^3) over the full Grid2D box.

    Matches ``MeshMasks.shape_volume_m3`` when every cell in the bounding box
    is active.
    """

    nr, nz = grid.cell_shape
    r = grid.r_m
    dr = grid.dr_m
    dz = grid.dz_m
    inner_shape = 2.0 * pi * dr * (2.0 * r[:-1] + r[1:]) / 6.0 * (0.5 * dz)
    outer_shape = 2.0 * pi * dr * (r[:-1] + 2.0 * r[1:]) / 6.0 * (0.5 * dz)
    vol = np.zeros((nr + 1, nz + 1), dtype=np.float64)
    for dj in (0, 1):
        vol[:-1, dj:nz + dj] += inner_shape[:, None]
        vol[1:, dj:nz + dj] += outer_shape[:, None]
    return vol


def radial_shape_areas(grid: Grid2D) -> np.ndarray:
    """Radial annular shape-function area weights ``2 pi int S_i(r) r dr`` (m^2).

    For a straight cylindrical channel, ``shape_volume_m3[i, j] == area[i] * dz_j``
    where ``dz_j = dz`` for interior axial nodes and ``0.5 * dz`` at ``j = 0, nz``.
    """

    nr = grid.radial_cells
    r = grid.r_m
    dr = grid.dr_m
    area = np.zeros(nr + 1, dtype=np.float64)
    area[:-1] += 2.0 * pi * dr * (2.0 * r[:-1] + r[1:]) / 6.0
    area[1:] += 2.0 * pi * dr * (r[:-1] + 2.0 * r[1:]) / 6.0
    return area


def collisionless_plasma_conductivity(
    n_e_per_m3: np.ndarray | float,
    dt_s: float,
) -> np.ndarray | float:
    """Collisionless Darwin plasma conductivity ``sigma_p = n_e e^2 dt / m_e`` (S/m).

    With this conductivity, the Helmholtz skin-depth term
    ``mu_0 * sigma_p / dt = mu_0 * n_e * e^2 / m_e = omega_pe^2 / c^2 = 1 / delta_e^2``
    matches the exact inverse squared collisionless electron skin depth.
    """

    dt = _positive_real("dt_s", dt_s)
    coeff = (ELEMENTARY_CHARGE_C**2 / ELECTRON_MASS_KG) * dt
    if isinstance(n_e_per_m3, np.ndarray):
        arr = np.asarray(n_e_per_m3, dtype=np.float64)
        if not np.isfinite(arr).all() or np.any(arr < 0.0):
            raise PIC2DValidationError("n_e_per_m3 must be finite and non-negative")
        return arr * coeff
    n_val = _finite_real("n_e_per_m3", n_e_per_m3)
    if n_val < 0.0:
        raise PIC2DValidationError("n_e_per_m3 must be non-negative")
    return n_val * coeff


def ampere_b_theta_cpu(grid: Grid2D, j_z_a_per_m2: np.ndarray) -> np.ndarray:
    """Compute azimuthal self-field ``B_theta(r, z)`` from ``J_z(r, z)`` via Ampère's law.

    Evaluates ``B_theta(r_i, z_j) = (mu_0 / r_i) * integral_0^{r_i} J_z(r', z_j) r' dr'``
    with exact integration of piecewise-linear ``J_z(r)`` across each radial interval
    ``[r_{i-1}, r_i]``:

    ``integral_{r_{i-1}}^{r_i} J_z(r) r dr = (dr / 6) * [J_{i-1}(2 r_{i-1} + r_i) + J_i(r_{i-1} + 2 r_i)]``

    This is exact to machine precision for both constant and linear radial profiles
    of ``J_z`` and enforces ``B_theta(0, z) = 0`` identically.
    """

    jz = _validate_node_array("j_z_a_per_m2", j_z_a_per_m2, grid.node_shape)
    r = grid.r_m
    dr = grid.dr_m
    r_lo = r[:-1, None]
    r_hi = r[1:, None]
    seg = (dr / 6.0) * (
        jz[:-1, :] * (2.0 * r_lo + r_hi) + jz[1:, :] * (r_lo + 2.0 * r_hi)
    )
    cumulative = np.cumsum(seg, axis=0)
    b_theta = np.zeros_like(jz)
    b_theta[1:, :] = (MU_0_H_PER_M / r[1:, None]) * cumulative
    return b_theta


def _diff_z_second_order(values: np.ndarray, dz: float) -> np.ndarray:
    """Second-order axial derivative ``D_z`` on ``(nr+1, nz+1)`` (central interior, 3-pt boundaries)."""

    out = np.empty_like(values, dtype=np.float64)
    inv_2dz = 0.5 / dz
    out[:, 1:-1] = (values[:, 2:] - values[:, :-2]) * inv_2dz
    out[:, 0] = (-3.0 * values[:, 0] + 4.0 * values[:, 1] - values[:, 2]) * inv_2dz
    out[:, -1] = (3.0 * values[:, -1] - 4.0 * values[:, -2] + values[:, -3]) * inv_2dz
    return out


def curl_a_theta_cpu(grid: Grid2D, a_theta_t_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(B_r, B_z) = curl(A_theta e_theta)`` on the ``(nr+1, nz+1)`` mesh.

    Uses commuting second-order finite differences in ``r`` and ``z``:

    * ``B_r = -D_z(A_theta)`` (with ``B_r[0, :] = 0`` enforced by axisymmetry)
    * ``B_z[0, :] = 2 * D_r_axis(A_theta) = (4 A_1 - A_2) / dr`` (exact L'Hôpital limit
      at ``r = 0`` for ``A_0 = 0``)
    * ``B_z[i, :] = (1 / r_i) * D_r(r * A_theta)[i, :]`` for ``i >= 1`` (central
      for ``1 <= i <= nr - 1``, 3-point backward at ``i = nr``)

    Because ``D_r`` and ``D_z`` commute identically, the matching discrete divergence
    ``divergence_b_rz_cpu(grid, B_r, B_z)`` vanishes to machine precision everywhere.
    """

    a_t = _validate_node_array("a_theta_t_m", a_theta_t_m, grid.node_shape)
    r = grid.r_m
    dr = grid.dr_m
    dz = grid.dz_m
    inv_2dr = 0.5 / dr

    b_r = -_diff_z_second_order(a_t, dz)
    b_r[0, :] = 0.0

    psi = r[:, None] * a_t
    b_z = np.empty_like(a_t)
    # Exact L'Hopital limit lim_{r->0} (1/r) d(r A)/dr = 2 dA/dr|_{r=0}, using A_0 = 0.
    b_z[0, :] = (-3.0 * a_t[0, :] + 4.0 * a_t[1, :] - a_t[2, :]) / dr
    b_z[1:-1, :] = ((psi[2:, :] - psi[:-2, :]) * inv_2dr) / r[1:-1, None]
    b_z[-1, :] = ((3.0 * psi[-1, :] - 4.0 * psi[-2, :] + psi[-3, :]) * inv_2dr) / r[-1]
    return b_r, b_z


def divergence_b_rz_cpu(
    grid: Grid2D,
    b_r_t: np.ndarray,
    b_z_t: np.ndarray,
) -> np.ndarray:
    """Compute discrete cylindrical divergence ``(1/r) d(r B_r)/dr + dB_z/dz``.

    Uses the exact same commuting second-order ``D_r`` and ``D_z`` operators as
    ``curl_a_theta_cpu`` (with axis limit ``2 dB_r/dr|_{r=0} + dB_z/dz|_{r=0}``),
    so ``divergence_b_rz_cpu(grid, *curl_a_theta_cpu(grid, A))`` vanishes to
    machine precision at every node when ``A[0, :] == 0``.
    """

    b_r = _validate_node_array("b_r_t", b_r_t, grid.node_shape)
    b_z = _validate_node_array("b_z_t", b_z_t, grid.node_shape)
    r = grid.r_m
    dr = grid.dr_m
    dz = grid.dz_m
    inv_2dr = 0.5 / dr

    dbz_dz = _diff_z_second_order(b_z, dz)
    r_br = r[:, None] * b_r

    div = np.empty_like(b_r)
    div[0, :] = (-3.0 * b_r[0, :] + 4.0 * b_r[1, :] - b_r[2, :]) / dr + dbz_dz[0, :]
    div[1:-1, :] = ((r_br[2:, :] - r_br[:-2, :]) * inv_2dr) / r[1:-1, None] + dbz_dz[1:-1, :]
    div[-1, :] = ((3.0 * r_br[-1, :] - 4.0 * r_br[-2, :] + r_br[-3, :]) * inv_2dr) / r[-1] + dbz_dz[-1, :]
    return div


def deposit_current_raw_cpu(
    masks_or_grid: MeshMasks | Grid2D,
    r_m: np.ndarray,
    z_m: np.ndarray,
    vr_m_per_s: np.ndarray,
    vt_m_per_s: np.ndarray,
    vz_m_per_s: np.ndarray,
    q_weight_c: float | np.ndarray,
    *,
    accumulate: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly deposit ``(J_r, J_theta, J_z)`` in A/m^2 from raw particle arrays.

    Each particle deposits ``q_weight_c * v`` to its four surrounding nodes using
    unit-cell bilinear weights ``w00, w10, w01, w11``, then divides by the node
    shape-function volume ``V_shape``.  For any axial slice, this conserves
    ``integral J_z dA`` against ``sum(q_weight_c * vz / dz)`` to machine precision.
    """

    grid, shape_vol = _resolve_grid_and_shape_vol(masks_or_grid)
    shape = grid.node_shape

    r_arr = np.asarray(r_m, dtype=np.float64)
    z_arr = np.asarray(z_m, dtype=np.float64)
    vr_arr = np.asarray(vr_m_per_s, dtype=np.float64)
    vt_arr = np.asarray(vt_m_per_s, dtype=np.float64)
    vz_arr = np.asarray(vz_m_per_s, dtype=np.float64)
    if any(arr.ndim != 1 for arr in (r_arr, z_arr, vr_arr, vt_arr, vz_arr)):
        raise PIC2DValidationError("particle current-deposition arrays must be 1-D")
    n_part = r_arr.shape[0]
    if any(arr.shape[0] != n_part for arr in (z_arr, vr_arr, vt_arr, vz_arr)):
        raise PIC2DValidationError("particle current-deposition arrays must have equal length")

    if accumulate is not None:
        j_r, j_t, j_z = accumulate
        for name, arr in (("j_r", j_r), ("j_theta", j_t), ("j_z", j_z)):
            if arr.shape != shape or arr.dtype != np.float64:
                raise PIC2DValidationError(f"accumulate {name} must be float64 with shape {shape}")
    else:
        j_r = np.zeros(shape, dtype=np.float64)
        j_t = np.zeros(shape, dtype=np.float64)
        j_z = np.zeros(shape, dtype=np.float64)

    if n_part == 0:
        return j_r, j_t, j_z

    if isinstance(q_weight_c, np.ndarray):
        qw = np.asarray(q_weight_c, dtype=np.float64)
        if qw.ndim != 1 or qw.shape[0] != n_part:
            raise PIC2DValidationError("q_weight_c array must be 1-D matching particle count")
    else:
        qw = _finite_real("q_weight_c", q_weight_c)

    i, j, s, t = cell_index(grid, r_arr, z_arr)
    w00 = (1.0 - s) * (1.0 - t)
    w10 = s * (1.0 - t)
    w01 = (1.0 - s) * t
    w11 = s * t

    ir_p = qw * vr_arr
    it_p = qw * vt_arr
    iz_p = qw * vz_arr

    acc_r = np.zeros(shape, dtype=np.float64)
    acc_t = np.zeros(shape, dtype=np.float64)
    acc_z = np.zeros(shape, dtype=np.float64)
    for di, dj, w in ((0, 0, w00), (1, 0, w10), (0, 1, w01), (1, 1, w11)):
        idx = (i + di, j + dj)
        np.add.at(acc_r, idx, w * ir_p)
        np.add.at(acc_t, idx, w * it_p)
        np.add.at(acc_z, idx, w * iz_p)

    inv_vol = np.where(shape_vol > 0.0, 1.0 / np.where(shape_vol > 0.0, shape_vol, 1.0), 0.0)
    j_r += acc_r * inv_vol
    j_t += acc_t * inv_vol
    j_z += acc_z * inv_vol
    return j_r, j_t, j_z


def deposit_current_cpu(
    masks_or_grid: MeshMasks | Grid2D,
    species: Species2D,
    particles: ParticleArrays,
    *,
    accumulate: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU reference bilinear current deposition ``(J_r, J_theta, J_z)`` for one species."""

    q_eff: float | np.ndarray = species.charge_c * species.macro_weight
    if particles.weight_mult is not None:
        q_eff = q_eff * particles.weight_mult
    if particles.charge_state is not None:
        q_eff = q_eff * np.maximum(particles.charge_state, 1).astype(np.float64)
    return deposit_current_raw_cpu(
        masks_or_grid,
        particles.r_m,
        particles.z_m,
        particles.vr_m_per_s,
        particles.vt_m_per_s,
        particles.vz_m_per_s,
        q_eff,
        accumulate=accumulate,
    )


def deposit_multispecies_current_cpu(
    masks_or_grid: MeshMasks | Grid2D,
    species_particles: Sequence[tuple[Species2D, ParticleArrays]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deposit total ``(J_r, J_theta, J_z)`` summed across multiple kinetic species."""

    grid, _ = _resolve_grid_and_shape_vol(masks_or_grid)
    shape = grid.node_shape
    j_r = np.zeros(shape, dtype=np.float64)
    j_t = np.zeros(shape, dtype=np.float64)
    j_z = np.zeros(shape, dtype=np.float64)
    for species, particles in species_particles:
        deposit_current_cpu(masks_or_grid, species, particles, accumulate=(j_r, j_t, j_z))
    return j_r, j_t, j_z


def _build_grad_shafranov_operator(
    grid: Grid2D,
    boundary_mode: Literal["open", "dirichlet"],
) -> tuple[sparse.csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble the SPD conservative finite-volume Grad-Shafranov matrix in ``psi = r A_theta``.

    Discretises on unknown nodes ``(i, j)``:

    ``-w_j * [(psi_{i+1,j} - psi_{i,j}) / r_{i+1/2} - (psi_{i,j} - psi_{i-1,j}) / r_{i-1/2}] / dr^2``
    ``- (w_i / r_i) * (psi_{i,j+1} - 2 psi_{i,j} + psi_{i,j-1}) / dz^2 = w_i * w_j * mu_0 * J_{theta; i, j}``

    where ``psi_{0, j} = 0`` (axis Dirichlet regularity), and for ``boundary_mode="open"``
    half-cell weights ``w_{nr} = 1/2`` and ``w_0 = w_{nz} = 1/2`` enforce homogeneous
    Neumann flux ``d(r A_theta)/dr = 0`` at ``r = r_max`` and ``dA_theta/dz = 0`` at
    ``z = z_min, z_max``.  For ``boundary_mode="dirichlet"``, ``psi = 0`` on all four
    bounding-box edges.

    Returns ``(L_psi_csc, unknown_i, unknown_j, rhs_weight, mass_weight)`` where:
    * ``rhs_weight[k] = w_i * w_j`` multiplies ``mu_0 * J_theta[i, j]``;
    * ``mass_weight[k] = w_i * w_j / r_i`` multiplies ``kappa^2[i, j] = mu_0 * sigma_p / dt``
      on the diagonal of ``L_psi`` for implicit skin-depth Helmholtz stabilisation.
    """

    nr, nz = grid.cell_shape
    r = grid.r_m
    dr = grid.dr_m
    dz = grid.dz_m
    inv_dr2 = 1.0 / (dr * dr)
    inv_dz2 = 1.0 / (dz * dz)
    r_half = 0.5 * (r[:-1] + r[1:])  # length nr: r_{i+1/2} for i = 0..nr-1

    if boundary_mode == "open":
        i_min, i_max = 1, nr
        j_min, j_max = 0, nz
    else:
        i_min, i_max = 1, nr - 1
        j_min, j_max = 1, nz - 1

    ni = i_max - i_min + 1
    nj = j_max - j_min + 1
    n_unk = ni * nj

    # Half-cell finite-volume weights for Neumann boundaries.
    wi_1d = np.ones(nr + 1, dtype=np.float64)
    wj_1d = np.ones(nz + 1, dtype=np.float64)
    if boundary_mode == "open":
        wi_1d[nr] = 0.5
        wj_1d[0] = 0.5
        wj_1d[nz] = 0.5

    ii = np.repeat(np.arange(i_min, i_max + 1, dtype=np.int64), nj)
    jj = np.tile(np.arange(j_min, j_max + 1, dtype=np.int64), ni)
    idx_map = np.full((nr + 1, nz + 1), -1, dtype=np.int64)
    idx_map[ii, jj] = np.arange(n_unk, dtype=np.int64)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    diag = np.zeros(n_unk, dtype=np.float64)

    # Radial edges (i, j) <-> (i + 1, j) for i = 0 .. nr - 1, j = j_min .. j_max
    for i_edge in range(nr):
        j_vals = np.arange(j_min, j_max + 1, dtype=np.int64)
        g_r = wj_1d[j_vals] * inv_dr2 / r_half[i_edge]
        u_lo = idx_map[i_edge, j_vals]
        u_hi = idx_map[i_edge + 1, j_vals]

        lo_active = u_lo >= 0
        hi_active = u_hi >= 0
        if np.any(lo_active):
            diag[u_lo[lo_active]] += g_r[lo_active]
        if np.any(hi_active):
            diag[u_hi[hi_active]] += g_r[hi_active]
        both = lo_active & hi_active
        if np.any(both):
            u0 = u_lo[both]
            u1 = u_hi[both]
            g = -g_r[both]
            rows.extend((u0, u1))
            cols.extend((u1, u0))
            vals.extend((g, g))

    # Axial edges (i, j) <-> (i, j + 1) for i = i_min .. i_max, j = 0 .. nz - 1
    i_vals = np.arange(i_min, i_max + 1, dtype=np.int64)
    g_z_base = (wi_1d[i_vals] / r[i_vals]) * inv_dz2
    for j_edge in range(nz):
        u_lo = idx_map[i_vals, j_edge]
        u_hi = idx_map[i_vals, j_edge + 1]
        lo_active = u_lo >= 0
        hi_active = u_hi >= 0
        if np.any(lo_active):
            diag[u_lo[lo_active]] += g_z_base[lo_active]
        if np.any(hi_active):
            diag[u_hi[hi_active]] += g_z_base[hi_active]
        both = lo_active & hi_active
        if np.any(both):
            u0 = u_lo[both]
            u1 = u_hi[both]
            g = -g_z_base[both]
            rows.extend((u0, u1))
            cols.extend((u1, u0))
            vals.extend((g, g))

    all_idx = np.arange(n_unk, dtype=np.int64)
    rows.append(all_idx)
    cols.append(all_idx)
    vals.append(diag)

    row_arr = np.concatenate(rows)
    col_arr = np.concatenate(cols)
    val_arr = np.concatenate(vals)
    mat = sparse.coo_matrix((val_arr, (row_arr, col_arr)), shape=(n_unk, n_unk)).tocsc()

    rhs_weight = wi_1d[ii] * wj_1d[jj]
    mass_weight = rhs_weight / r[ii]
    return mat, ii, jj, rhs_weight, mass_weight


class DarwinEMSolver:
    """Self-consistent axisymmetric Darwin magneto-inductive field solver.

    Caches the sparse LU factorisation of the Grad-Shafranov / vector-Poisson
    operator on ``grid`` so each PIC step executes a fast ``O(N)`` triangular
    solve for ``A_theta`` and an ``O(N)`` cumulative radial integral for
    ``B_theta``.
    """

    def __init__(
        self,
        grid_or_masks: Grid2D | MeshMasks,
        config: DarwinEMConfig | None = None,
    ) -> None:
        if isinstance(grid_or_masks, MeshMasks):
            self.masks: MeshMasks | None = grid_or_masks
            self.grid: Grid2D = grid_or_masks.grid
        elif isinstance(grid_or_masks, Grid2D):
            self.masks = None
            self.grid = grid_or_masks
        else:
            raise PIC2DValidationError(
                f"expected Grid2D or MeshMasks, got {type(grid_or_masks).__name__}"
            )
        self.config: DarwinEMConfig = DarwinEMConfig() if config is None else config
        if not isinstance(self.config, DarwinEMConfig):
            raise PIC2DValidationError(
                f"config must be a DarwinEMConfig, got {type(self.config).__name__}"
            )

        (
            self._l_psi,
            self._unk_i,
            self._unk_j,
            self._rhs_weight,
            self._mass_weight,
        ) = _build_grad_shafranov_operator(self.grid, self.config.boundary_mode)
        self._lu = splu(self._l_psi)
        self._cached_helmholtz_kappa2: float | None = None
        self._cached_helmholtz_lu: Any = None

        self._r_unk = self.grid.r_m[self._unk_i]
        self._node_volumes = full_box_node_volumes(self.grid)
        self._prev_a_theta = np.zeros(self.grid.node_shape, dtype=np.float64)
        self._prev_b_theta = np.zeros(self.grid.node_shape, dtype=np.float64)
        self._step_count = 0

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def prev_a_theta(self) -> np.ndarray:
        return self._prev_a_theta.copy()

    @property
    def prev_b_theta(self) -> np.ndarray:
        return self._prev_b_theta.copy()

    def reset(self) -> None:
        """Reset stored previous-step fields ``A_theta^n`` and ``B_theta^n`` to zero."""

        self._prev_a_theta.fill(0.0)
        self._prev_b_theta.fill(0.0)
        self._step_count = 0

    def solve_a_theta(
        self,
        j_theta_a_per_m2: np.ndarray,
        *,
        dt_s: float | None = None,
        prev_a_theta: np.ndarray | None = None,
        sigma_p_s_per_m: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Solve for ``A_theta(r, z)`` from ``J_theta(r, z)``.

        When ``sigma_p_s_per_m`` is ``None`` (or zero), solves the pure
        vector-Poisson / Grad-Shafranov equation using the cached LU factorisation:

        ``-Delta*_vec A_theta = mu_0 J_theta``

        When ``sigma_p_s_per_m`` is provided and positive, applies implicit
        skin-depth Helmholtz stabilisation in incremental form:

        ``(-Delta*_vec + mu_0 * sigma_p / dt) dA_theta = mu_0 J_theta + Delta*_vec A_theta^n``

        with ``A_theta^{n+1} = A_theta^n + dA_theta``.
        """

        shape = self.grid.node_shape
        j_t = _validate_node_array("j_theta_a_per_m2", j_theta_a_per_m2, shape)
        b_src = self._rhs_weight * (MU_0_H_PER_M * j_t[self._unk_i, self._unk_j])

        use_helmholtz = False
        kappa2_scalar: float | None = None
        kappa2_unk: np.ndarray | None = None
        if sigma_p_s_per_m is not None:
            if dt_s is None:
                raise PIC2DValidationError("dt_s is required when sigma_p_s_per_m is provided")
            dt = _positive_real("dt_s", dt_s)
            if isinstance(sigma_p_s_per_m, np.ndarray):
                sigma_arr = _validate_node_array("sigma_p_s_per_m", sigma_p_s_per_m, shape)
                if np.any(sigma_arr < 0.0):
                    raise PIC2DValidationError("sigma_p_s_per_m must be non-negative")
                if np.any(sigma_arr > 0.0):
                    use_helmholtz = True
                    kappa2_unk = (MU_0_H_PER_M / dt) * sigma_arr[self._unk_i, self._unk_j]
            else:
                sigma_val = _finite_real("sigma_p_s_per_m", sigma_p_s_per_m)
                if sigma_val < 0.0:
                    raise PIC2DValidationError("sigma_p_s_per_m must be non-negative")
                if sigma_val > 0.0:
                    use_helmholtz = True
                    kappa2_scalar = (MU_0_H_PER_M / dt) * sigma_val

        if not use_helmholtz:
            psi_unk = self._lu.solve(b_src)
        else:
            prev_a = (
                self._prev_a_theta
                if prev_a_theta is None
                else _validate_node_array("prev_a_theta", prev_a_theta, shape)
            )
            psi_prev = self._r_unk * prev_a[self._unk_i, self._unk_j]
            residual_rhs = b_src - self._l_psi.dot(psi_prev)
            if kappa2_scalar is not None:
                if self._cached_helmholtz_kappa2 != kappa2_scalar or self._cached_helmholtz_lu is None:
                    diag_shift = sparse.diags(
                        self._mass_weight * kappa2_scalar, format="csc"
                    )
                    self._cached_helmholtz_lu = splu((self._l_psi + diag_shift).tocsc())
                    self._cached_helmholtz_kappa2 = kappa2_scalar
                dpsi = self._cached_helmholtz_lu.solve(residual_rhs)
            else:
                assert kappa2_unk is not None
                diag_shift = sparse.diags(self._mass_weight * kappa2_unk, format="csc")
                dpsi = spsolve((self._l_psi + diag_shift).tocsc(), residual_rhs)
            psi_unk = psi_prev + dpsi

        a_theta = np.zeros(shape, dtype=np.float64)
        a_theta[self._unk_i, self._unk_j] = psi_unk / self._r_unk
        return a_theta

    def solve(
        self,
        j_r: np.ndarray | None,
        j_theta: np.ndarray | None,
        j_z: np.ndarray | None,
        *,
        dt_s: float | None = None,
        sigma_p_s_per_m: np.ndarray | float | None = None,
        update_state: bool = True,
    ) -> DarwinFieldResult:
        """Solve one Darwin EM step from nodal plasma currents ``(J_r, J_theta, J_z)``.

        Parameters
        ----------
        j_r, j_theta, j_z:
            Nodal current density components in A/m^2 with shape ``(nr+1, nz+1)``.
            Passing ``None`` for an unused component treats it as identically zero.
        dt_s:
            Timestep in seconds for ``E_theta = -(A_theta^{n+1} - A_theta^n) / dt``
            and optional skin-depth Helmholtz stabilisation.  If ``None``,
            ``e_theta_ind`` is returned as zeros.
        sigma_p_s_per_m:
            Optional plasma conductivity (scalar or ``(nr+1, nz+1)`` array in S/m)
            for implicit skin-depth Helmholtz stabilisation.
        update_state:
            If ``True`` (default), updates internal ``prev_a_theta`` / ``prev_b_theta``
            history for the next step's inductive electric field and EMA damping.
        """

        shape = self.grid.node_shape
        zeros = lambda: np.zeros(shape, dtype=np.float64)

        if j_r is not None:
            _validate_node_array("j_r", j_r, shape)
        j_t_arr = zeros() if j_theta is None else _validate_node_array("j_theta", j_theta, shape)
        j_z_arr = zeros() if j_z is None else _validate_node_array("j_z", j_z, shape)
        if dt_s is not None:
            dt_val: float | None = _positive_real("dt_s", dt_s)
        else:
            dt_val = None

        if not self.config.enabled:
            return DarwinFieldResult(
                a_theta=zeros(),
                b_r_self=zeros(),
                b_theta_self=zeros(),
                b_z_self=zeros(),
                e_theta_ind=zeros(),
                magnetic_energy_j=0.0,
                max_b_self_t=0.0,
                clamped_nodes=0,
            )

        alpha = self.config.damping_alpha

        # 1. Azimuthal self-field B_theta from axial current J_z
        if self.config.include_self_b_theta:
            b_theta_raw = ampere_b_theta_cpu(self.grid, j_z_arr)
            if alpha < 1.0:
                b_theta_self = (1.0 - alpha) * self._prev_b_theta + alpha * b_theta_raw
            else:
                b_theta_self = b_theta_raw
        else:
            b_theta_self = zeros()

        # 2. Poloidal vector potential A_theta, self-fields (B_r, B_z), and inductive E_theta
        if self.config.include_self_b_rz:
            a_theta_raw = self.solve_a_theta(
                j_t_arr,
                dt_s=dt_val,
                prev_a_theta=self._prev_a_theta,
                sigma_p_s_per_m=sigma_p_s_per_m,
            )
            if alpha < 1.0:
                a_theta = (1.0 - alpha) * self._prev_a_theta + alpha * a_theta_raw
            else:
                a_theta = a_theta_raw
            b_r_self, b_z_self = curl_a_theta_cpu(self.grid, a_theta)
            if self.config.include_inductive_e_theta and dt_val is not None:
                e_theta_ind = -(a_theta - self._prev_a_theta) / dt_val
            else:
                e_theta_ind = zeros()
        else:
            a_theta = zeros()
            b_r_self = zeros()
            b_z_self = zeros()
            e_theta_ind = zeros()

        # 3. Safety magnitude cap on |B_self|
        b_mag = np.sqrt(b_r_self**2 + b_theta_self**2 + b_z_self**2)
        over = b_mag > self.config.max_b_self_t
        clamped_nodes = int(np.count_nonzero(over))
        if clamped_nodes > 0:
            scale = np.where(over, self.config.max_b_self_t / np.where(over, b_mag, 1.0), 1.0)
            b_r_self = b_r_self * scale
            b_theta_self = b_theta_self * scale
            b_z_self = b_z_self * scale
            b_mag = np.minimum(b_mag, self.config.max_b_self_t)

        # 4. Self-magnetic energy U_B = integral (|B_self|^2 / (2 mu_0)) dV
        b_sq = b_r_self**2 + b_theta_self**2 + b_z_self**2
        magnetic_energy_j = float(np.sum(b_sq * self._node_volumes) / (2.0 * MU_0_H_PER_M))
        max_b_self = float(np.max(b_mag)) if b_mag.size else 0.0

        if update_state:
            self._prev_a_theta = a_theta.copy()
            self._prev_b_theta = b_theta_self.copy()
            self._step_count += 1

        return DarwinFieldResult(
            a_theta=a_theta,
            b_r_self=b_r_self,
            b_theta_self=b_theta_self,
            b_z_self=b_z_self,
            e_theta_ind=e_theta_ind,
            magnetic_energy_j=magnetic_energy_j,
            max_b_self_t=max_b_self,
            clamped_nodes=clamped_nodes,
        )


def combine_total_magnetic_field(
    b_r_ext_t: np.ndarray,
    b_z_ext_t: np.ndarray,
    darwin_result: DarwinFieldResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Superpose applied external ``(B_r, B_z)`` with self-consistent Darwin fields."""

    shape = darwin_result.b_r_self.shape
    b_r_ext = _validate_node_array("b_r_ext_t", b_r_ext_t, shape)
    b_z_ext = _validate_node_array("b_z_ext_t", b_z_ext_t, shape)
    return (
        b_r_ext + darwin_result.b_r_self,
        darwin_result.b_theta_self.copy(),
        b_z_ext + darwin_result.b_z_self,
    )


if wp is not None:
    F64 = wp.float64

    @wp.kernel
    def deposit_current_j_rz_theta_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        weight_mult: wp.array(dtype=F64),
        charge_state: wp.array(dtype=wp.int32),
        use_weight_mult: int,
        use_charge_state: int,
        count: int,
        q_macro: F64,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        inv_vol: wp.array(dtype=F64),
        j_r: wp.array(dtype=F64),
        j_theta: wp.array(dtype=F64),
        j_z: wp.array(dtype=F64),
    ):
        """Bilinearly deposit particle current densities ``(J_r, J_theta, J_z)`` onto flat ``(nr+1, nz+1)`` nodes."""

        p = wp.tid()
        if p >= count:
            return
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t

        qm = q_macro
        if use_weight_mult != 0:
            qm = qm * weight_mult[p]
        if use_charge_state != 0:
            cs = charge_state[p]
            if cs > 1:
                qm = qm * F64(cs)

        ir = qm * vr[p]
        it = qm * vt[p]
        iz = qm * vz[p]

        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1

        f00 = w00 * inv_vol[n00]
        f10 = w10 * inv_vol[n10]
        f01 = w01 * inv_vol[n01]
        f11 = w11 * inv_vol[n11]

        wp.atomic_add(j_r, n00, f00 * ir)
        wp.atomic_add(j_r, n10, f10 * ir)
        wp.atomic_add(j_r, n01, f01 * ir)
        wp.atomic_add(j_r, n11, f11 * ir)

        wp.atomic_add(j_theta, n00, f00 * it)
        wp.atomic_add(j_theta, n10, f10 * it)
        wp.atomic_add(j_theta, n01, f01 * it)
        wp.atomic_add(j_theta, n11, f11 * it)

        wp.atomic_add(j_z, n00, f00 * iz)
        wp.atomic_add(j_z, n10, f10 * iz)
        wp.atomic_add(j_z, n01, f01 * iz)
        wp.atomic_add(j_z, n11, f11 * iz)

    @wp.kernel
    def ampere_b_theta_kernel(
        j_z: wp.array(dtype=F64),
        nr: int,
        nz: int,
        dr: F64,
        mu_0: F64,
        max_b_self_t: F64,
        b_theta_out: wp.array(dtype=F64),
    ):
        """Parallel-in-z cumulative radial Ampère integral for ``B_theta(r, z)`` on flat ``(nr+1, nz+1)`` nodes."""

        j = wp.tid()
        if j > nz:
            return
        stride = nz + 1
        b_theta_out[j] = F64(0.0)
        accum = F64(0.0)
        j_prev = j_z[j]
        r_prev = F64(0.0)
        c = dr / F64(6.0)
        for i in range(1, nr + 1):
            r_curr = F64(i) * dr
            idx = i * stride + j
            j_curr = j_z[idx]
            accum = accum + c * (
                j_prev * (F64(2.0) * r_prev + r_curr)
                + j_curr * (r_prev + F64(2.0) * r_curr)
            )
            bt = (mu_0 / r_curr) * accum
            if max_b_self_t > F64(0.0):
                bt = wp.clamp(bt, -max_b_self_t, max_b_self_t)
            b_theta_out[idx] = bt
            j_prev = j_curr
            r_prev = r_curr


__all__ = [
    "MU_0_H_PER_M",
    "DarwinEMConfig",
    "DarwinEMSolver",
    "DarwinFieldResult",
    "ampere_b_theta_cpu",
    "collisionless_plasma_conductivity",
    "combine_total_magnetic_field",
    "curl_a_theta_cpu",
    "deposit_current_cpu",
    "deposit_current_raw_cpu",
    "deposit_multispecies_current_cpu",
    "divergence_b_rz_cpu",
    "full_box_node_volumes",
    "full_box_shape_volumes",
    "radial_shape_areas",
]
if wp is not None:
    __all__.extend([
        "ampere_b_theta_kernel",
        "deposit_current_j_rz_theta_kernel",
    ])
