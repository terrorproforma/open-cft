"""R6 physics diagnostics: plasma beta / self-magnetic field (§4.i) and wall sputtering / ion-SEE (§4.h).

All quantities are in explicit SI units (except temperatures and energies in eV, erosion rate
also reported in mm/kh, and incidence angles in degrees where named).  Every public dataclass
is immutable and fails closed on nonfinite, negative, or shape-mismatched inputs.

References
----------
* Plasma beta & self-magnetic field:
  - Audit §4.i / §9: ``beta = n_e e T_e / (B^2 / 2 mu_0)``, circular current loop Biot-Savart
    ``B_z(0, 0) = mu_0 I / (2 R)`` (Jackson, *Classical Electrodynamics*, §5.5).
* Low-energy Xe+ sputtering of ceramics:
  - Y. Yamamura and H. Tawara, "Energy dependence of ion-induced sputtering yields from monatomic
    solids at normal incidence", *At. Data Nucl. Data Tables* 62, 149-253 (1996),
    doi:10.1006/adnd.1996.0005.
  - Y. Yamamura, Y. Itikawa, and N. Itoh, "Angular dependence of sputtering yields of monatomic
    solids", *Radiat. Eff.* 71, 65-86 (1983), doi:10.1080/00337578308218604.
  - Y. Garnier, V. Viel, J. F. Roussel, and J. Bernard, "Low-energy xenon ion sputtering of
    ceramics investigated for stationary plasma thrusters", *J. Vac. Sci. Technol. A* 17,
    3246-3254 (1999), doi:10.1116/1.582050.
  - S. R. Gildea, T. S. Matlock, M. Martinez-Sanchez, and W. A. Hargus, "Erosion Measurements
    in a Low-Power Cusped-Field Plasma Thruster", *J. Propuls. Power* 29, 906-918 (2013),
    doi:10.2514/1.B34607.
* Ion-induced Auger secondary electron emission:
  - H. D. Hagstrum, "Theory of Auger Ejection of Electrons from Metals by Ions", *Phys. Rev.* 96,
    336-365 (1954), doi:10.1103/PhysRev.96.336.
  - R. A. Baragiola, E. V. Alonso, and A. O. Florio, "Electron emission from clean metal surfaces
    induced by low-energy light ions", *Phys. Rev. B* 19, 121-129 (1979),
    doi:10.1103/PhysRevB.19.121.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi, sqrt
from numbers import Real
from typing import Any, Literal

import numpy as np

from .models import (
    ELEMENTARY_CHARGE_C,
    EV_J,
    Grid2D,
    PIC2DValidationError,
)

MU_0_H_PER_M = 4.0e-7 * pi
AVOGADRO_PER_MOL = 6.02214076e23
SECONDS_PER_KH = 3.6e6
MM_PER_M = 1.0e3

XENON_ATOMIC_NUMBER = 54.0
XENON_ATOMIC_MASS_U = 131.293

# Declared physical bounds for slow Xe+ ion-induced Auger SEE on BN / Al2O3 ceramics (audit §4.h)
ION_SEE_BOUNDS: tuple[float, float] = (0.01, 0.10)

# Declared electrostatic-approximation admissibility thresholds (order-of-magnitude diagnostic)
ELECTROSTATIC_BETA_THRESHOLD = 0.1
ELECTROSTATIC_B_RATIO_THRESHOLD = 0.1

# Threshold below which exact direct ring summation is used instead of exact z-FFT convolution
_DIRECT_PAIR_LIMIT = 2_000_000


# -------------------------------------------------------------------------------------------------
# Validation helpers (fail-closed)
# -------------------------------------------------------------------------------------------------

def _finite_scalar(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    out = float(value)
    if not isfinite(out):
        raise PIC2DValidationError(f"{name} must be finite")
    return out


def _positive_scalar(name: str, value: object) -> float:
    out = _finite_scalar(name, value)
    if out <= 0.0:
        raise PIC2DValidationError(f"{name} must be positive")
    return out


def _nonnegative_scalar(name: str, value: object) -> float:
    out = _finite_scalar(name, value)
    if out < 0.0:
        raise PIC2DValidationError(f"{name} must be non-negative")
    return out


def _node_array(name: str, values: object, shape: tuple[int, int], *, nonnegative: bool = False) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != shape:
        raise PIC2DValidationError(f"{name} must have node shape {shape}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise PIC2DValidationError(f"{name} must contain only finite values")
    if nonnegative and np.any(arr < 0.0):
        raise PIC2DValidationError(f"{name} must be non-negative")
    return arr


def _vector_array(name: str, values: object, *, nonnegative: bool = False) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise PIC2DValidationError(f"{name} must be a 1-D array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise PIC2DValidationError(f"{name} must contain only finite values")
    if nonnegative and np.any(arr < 0.0):
        raise PIC2DValidationError(f"{name} must be non-negative")
    return arr


# -------------------------------------------------------------------------------------------------
# Part 1: Plasma beta & axisymmetric Biot-Savart self-magnetic field (§4.i)
# -------------------------------------------------------------------------------------------------

def _elliptic_ke_agm(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Complete elliptic integrals ``(K(m), E(m), K(m) - E(m))`` for ``0 <= m < 1`` via AGM.

    Uses the Legendre Arithmetic-Geometric Mean recurrence, converging quadratically to full
    float64 precision in <= 8 iterations.  Returning ``K - E`` directly avoids catastrophic
    cancellation as ``m -> 0``.
    """

    m_arr = np.asarray(m, dtype=np.float64)
    a = np.ones_like(m_arr)
    b = np.sqrt(np.maximum(1.0 - m_arr, 1.0e-300))
    # sum_{n=0}^{inf} 2^{n-1} c_n^2, starting with n=0: 0.5 * c_0^2 = 0.5 * m
    diff_sum = 0.5 * m_arr
    power_of_two = 1.0
    for _ in range(24):
        c = 0.5 * (a - b)
        a_next = 0.5 * (a + b)
        b_next = np.sqrt(a * b)
        diff_sum = diff_sum + power_of_two * (c * c)
        a, b = a_next, b_next
        power_of_two *= 2.0
        if float(np.max(np.abs(c))) <= 1.0e-15:
            break
    k_val = (0.5 * pi) / a
    k_minus_e = k_val * diff_sum
    e_val = k_val - k_minus_e
    return k_val, e_val, k_minus_e


def biot_savart_ring_field(
    r_obs_m: np.ndarray | float,
    z_obs_m: np.ndarray | float,
    r_loop_m: float,
    z_loop_m: float,
    current_a: float,
    *,
    core_radius_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact axisymmetric Biot-Savart magnetic field ``(B_r, B_z)`` [T] of a circular current ring.

    A thin circular loop of radius ``a = r_loop_m > 0`` in the plane ``z = z_loop_m`` carrying
    azimuthal current ``I = current_a`` (positive in ``+theta``) produces:

    * on-axis (``r = 0``): ``B_r = 0``, ``B_z = (mu_0 I / 2) a^2 / (a^2 + dz^2)^(3/2)``;
    * off-axis: exact complete-elliptic-integral formula (Jackson §5.5).

    If ``core_radius_m > 0`` is specified, only points with ``(a - r)^2 + dz^2 < core_radius_m^2``
    use the finite-core regularization ``alpha^2 -> core_radius_m^2`` so the self-field on the
    source node remains finite while all off-wire points stay exact.
    """

    a = _positive_scalar("r_loop_m", r_loop_m)
    z0 = _finite_scalar("z_loop_m", z_loop_m)
    cur = _finite_scalar("current_a", current_a)
    core = _nonnegative_scalar("core_radius_m", core_radius_m)

    rho, z = np.broadcast_arrays(
        np.asarray(r_obs_m, dtype=np.float64),
        np.asarray(z_obs_m, dtype=np.float64),
    )
    if not np.isfinite(rho).all() or not np.isfinite(z).all():
        raise PIC2DValidationError("observation coordinates must be finite")
    if np.any(rho < 0.0):
        raise PIC2DValidationError("observation radius must be non-negative")

    if cur == 0.0:
        zeros = np.zeros_like(rho, dtype=np.float64)
        return zeros, zeros.copy()

    dz = z - z0
    br, bz = _ring_unit_kernel(rho, a, dz, core_radius_m=core)
    return cur * br, cur * bz


def _ring_unit_kernel(
    rho: np.ndarray,
    a: np.ndarray | float,
    dz: np.ndarray,
    *,
    core_radius_m: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Unit-current Biot-Savart kernel ``(B_r / I, B_z / I)`` [T/A] for circular ring(s) at radius ``a``."""

    a_arr = np.asarray(a, dtype=np.float64)
    core2 = np.asarray(core_radius_m, dtype=np.float64) ** 2
    alpha2_raw = (a_arr - rho) ** 2 + dz * dz
    if np.any(core2 > 0.0):
        self_hit = alpha2_raw < core2
        alpha2 = np.where(self_hit, core2, alpha2_raw)
        beta2 = np.where(self_hit, (a_arr + rho) ** 2 + dz * dz + (core2 - alpha2_raw), (a_arr + rho) ** 2 + dz * dz)
    else:
        if np.any(alpha2_raw == 0.0):
            raise PIC2DValidationError(
                "observation point coincides with a zero-core filament ring; pass core_radius_m > 0"
            )
        alpha2 = alpha2_raw
        beta2 = (a_arr + rho) ** 2 + dz * dz

    beta = np.sqrt(beta2)
    m = np.clip((4.0 * a_arr * rho) / beta2, 0.0, 1.0 - 1.0e-15)
    k_val, e_val, k_minus_e = _elliptic_ke_agm(m)
    prefactor = MU_0_H_PER_M / (2.0 * pi * beta)

    bz = prefactor * (k_val + ((a_arr * a_arr - rho * rho - dz * dz) / alpha2) * e_val)

    # For small m (including rho == 0), use the exact cancellation-free power series for
    # [-K(m) + ((a^2 + rho^2 + dz^2) / alpha^2) E(m)] / rho
    # = (pi / 2) * (4 a / beta^2) * m * (3/16 + 15/64 m + 525/2048 m^2 + O(m^3)),
    # which is exact to < 1e-16 for m < 1e-4 and requires no division by rho.
    small_m = m < 1.0e-4
    with np.errstate(divide="ignore", invalid="ignore"):
        general_factor = np.where(
            small_m,
            0.0,
            (-k_minus_e + (2.0 * a_arr * rho / alpha2) * e_val) / np.where(small_m, 1.0, rho),
        )
    series_factor = (
        (0.5 * pi)
        * (4.0 * a_arr / beta2)
        * m
        * (3.0 / 16.0 + m * (15.0 / 64.0 + m * (525.0 / 2048.0)))
    )
    br = prefactor * dz * np.where(small_m, series_factor, general_factor)
    return br, bz


def _node_cross_section_area_m2(grid: Grid2D) -> np.ndarray:
    """Trapezoidal (r, z) cross-sectional area ``dA`` [m^2] associated with each grid node."""

    nr, nz = grid.cell_shape
    wr = np.full(nr + 1, grid.dr_m, dtype=np.float64)
    wr[0] = 0.5 * grid.dr_m
    wr[-1] = 0.5 * grid.dr_m
    wz = np.full(nz + 1, grid.dz_m, dtype=np.float64)
    wz[0] = 0.5 * grid.dz_m
    wz[-1] = 0.5 * grid.dz_m
    return wr[:, None] * wz[None, :]


def _next_power_of_two(n: int) -> int:
    power = 1
    while power < n:
        power <<= 1
    return power


def _biot_savart_grid_azimuthal(
    grid: Grid2D,
    ring_current_a: np.ndarray,
    *,
    core_radius_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact axisymmetric Biot-Savart sum for ring currents ``ring_current_a[i, j]`` on ``grid``.

    Uses direct summation when the source-observation pair count is small and exact FFT-accelerated
    linear convolution along ``z`` (exploiting axial shift invariance of the Biot-Savart kernel on
    the uniform grid) for dense production grids.  Both paths are algebraically identical up to
    floating-point round-off.
    """

    nr_nodes, nz_nodes = grid.node_shape
    r_nodes = grid.r_m
    z_nodes = grid.z_m
    br_out = np.zeros((nr_nodes, nz_nodes), dtype=np.float64)
    bz_out = np.zeros((nr_nodes, nz_nodes), dtype=np.float64)

    # Rings on the axis r = 0 have zero radius and produce zero magnetic field.
    active_src = ring_current_a.copy()
    active_src[0, :] = 0.0
    nz_indices = np.argwhere(active_src != 0.0)
    if nz_indices.size == 0:
        return br_out, bz_out

    n_src = int(nz_indices.shape[0])
    n_obs = nr_nodes * nz_nodes
    if n_src * n_obs <= _DIRECT_PAIR_LIMIT:
        rr = r_nodes[:, None]
        zz = z_nodes[None, :]
        for idx in range(n_src):
            i_s = int(nz_indices[idx, 0])
            j_s = int(nz_indices[idx, 1])
            cur = float(active_src[i_s, j_s])
            br_k, bz_k = _ring_unit_kernel(
                rr,
                float(r_nodes[i_s]),
                zz - float(z_nodes[j_s]),
                core_radius_m=float(core_radius_m[i_s, j_s]),
            )
            br_out += cur * br_k
            bz_out += cur * bz_k
        return br_out, bz_out

    # Dense path: exact linear convolution along z via rfft (symmetric K_z, antisymmetric K_r).
    # Note: boundary z-nodes have half-area core_radius; interior z-nodes share one uniform core
    # radius per radial row.  Handle interior sources by exact FFT convolution and any boundary
    # z-columns with distinct core radius by direct addition so core regularization matches exactly.
    n_fft = _next_power_of_two(2 * nz_nodes - 1)
    dz_lags = np.arange(nz_nodes, dtype=np.float64) * grid.dz_m  # nonnegative lags 0 .. (nz_nodes-1)
    src_rows = np.flatnonzero(np.any(active_src != 0.0, axis=1))
    # Precompute rfft of source current per active radial row
    src_fft = np.fft.rfft(active_src[src_rows, :], n=n_fft, axis=1)  # (n_src_rows, n_rfft)
    # Interior core radius per radial row (using j=1 since nz >= 2)
    row_core = core_radius_m[src_rows, 1]
    r_src = r_nodes[src_rows]

    # Accumulate observation rows in vectorized fashion over active source rows
    for i_obs in range(nr_nodes):
        rho_val = float(r_nodes[i_obs])
        # Evaluate kernel for all (src_rows, nonnegative dz_lags)
        # Shapes: a -> (n_src_rows, 1), dz -> (1, nz_nodes)
        kr_pos, kz_pos = _ring_unit_kernel(
            np.full((r_src.size, nz_nodes), rho_val, dtype=np.float64),
            r_src[:, None],
            dz_lags[None, :],
            core_radius_m=row_core[:, None],
        )
        # Pack circular linear-convolution kernels of length n_fft:
        # lag +d at index d (0 .. nz_nodes-1), lag -d at index n_fft - d (d = 1 .. nz_nodes-1)
        kz_pad = np.zeros((r_src.size, n_fft), dtype=np.float64)
        kr_pad = np.zeros((r_src.size, n_fft), dtype=np.float64)
        kz_pad[:, :nz_nodes] = kz_pos
        kr_pad[:, :nz_nodes] = kr_pos
        if nz_nodes > 1:
            kz_pad[:, n_fft - nz_nodes + 1:] = kz_pos[:, nz_nodes - 1:0:-1]
            kr_pad[:, n_fft - nz_nodes + 1:] = -kr_pos[:, nz_nodes - 1:0:-1]
        bz_spec = np.sum(np.fft.rfft(kz_pad, axis=1) * src_fft, axis=0)
        br_spec = np.sum(np.fft.rfft(kr_pad, axis=1) * src_fft, axis=0)
        bz_out[i_obs, :] = np.fft.irfft(bz_spec, n=n_fft)[:nz_nodes]
        br_out[i_obs, :] = np.fft.irfft(br_spec, n=n_fft)[:nz_nodes]

    # Exact self-core adjustment for boundary z-nodes (j = 0, j = nz_nodes - 1) where dA is half-width
    for j_b in (0, nz_nodes - 1):
        for idx_r, i_s in enumerate(src_rows):
            cur = float(active_src[i_s, j_b])
            if cur == 0.0:
                continue
            c_interior = float(row_core[idx_r])
            c_boundary = float(core_radius_m[i_s, j_b])
            if c_boundary == c_interior:
                continue
            rho_self = np.array([float(r_nodes[i_s])], dtype=np.float64)
            dz_zero = np.array([0.0], dtype=np.float64)
            _, bz_old = _ring_unit_kernel(rho_self, float(r_nodes[i_s]), dz_zero, core_radius_m=c_interior)
            _, bz_new = _ring_unit_kernel(rho_self, float(r_nodes[i_s]), dz_zero, core_radius_m=c_boundary)
            bz_out[i_s, j_b] += cur * float(bz_new[0] - bz_old[0])

    return br_out, bz_out


def _ampere_azimuthal_field_from_jz(grid: Grid2D, j_z_a_per_m2: np.ndarray) -> np.ndarray:
    """Azimuthal self-magnetic field ``B_theta(r, z)`` [T] from axial current density ``J_z``.

    By Ampere's law in axisymmetry:
        ``B_theta(r, z) = (mu_0 / r) * integral_0^r r' J_z(r', z) dr'``, ``B_theta(0, z) = 0``.
    Integrated radially with the exact trapezoidal rule on the uniform ``r`` grid.
    """

    r = grid.r_m
    integrand = r[:, None] * j_z_a_per_m2
    # Cumulative trapezoidal integral from r = 0
    seg = 0.5 * (integrand[:-1, :] + integrand[1:, :]) * grid.dr_m
    cum = np.zeros_like(j_z_a_per_m2)
    cum[1:, :] = np.cumsum(seg, axis=0)
    b_theta = np.zeros_like(j_z_a_per_m2)
    b_theta[1:, :] = MU_0_H_PER_M * cum[1:, :] / r[1:, None]
    return b_theta


@dataclass(frozen=True, slots=True)
class SelfMagneticDiagnostic:
    """Plasma beta and current-induced self-magnetic field diagnostic (§4.i)."""

    grid_shape: tuple[int, int]
    min_b_t: float
    b_applied_mag_t: np.ndarray
    null_vicinity_mask: np.ndarray
    null_vicinity_node_count: int
    beta_map: np.ndarray
    max_beta_overall: float
    max_beta_off_null: float
    mean_beta_off_null: float
    b_induced_r_t: np.ndarray
    b_induced_theta_t: np.ndarray
    b_induced_z_t: np.ndarray
    b_induced_mag_t: np.ndarray
    max_b_induced_t: float
    b_ratio_map: np.ndarray
    max_b_ratio_off_null: float
    total_azimuthal_current_a: float
    electrostatic_approximation_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "grid_shape": [int(self.grid_shape[0]), int(self.grid_shape[1])],
            "min_b_t": self.min_b_t,
            "null_vicinity_node_count": self.null_vicinity_node_count,
            "max_beta_overall": self.max_beta_overall,
            "max_beta_off_null": self.max_beta_off_null,
            "mean_beta_off_null": self.mean_beta_off_null,
            "max_b_induced_t": self.max_b_induced_t,
            "max_b_ratio_off_null": self.max_b_ratio_off_null,
            "total_azimuthal_current_a": self.total_azimuthal_current_a,
            "electrostatic_approximation_valid": self.electrostatic_approximation_valid,
            "electrostatic_thresholds": {
                "max_beta_off_null": ELECTROSTATIC_BETA_THRESHOLD,
                "max_b_ratio_off_null": ELECTROSTATIC_B_RATIO_THRESHOLD,
            },
            "method": (
                "local electron beta = (n_e e T_e) / (B^2 / 2 mu_0) with |B| floored at min_b_t in "
                "null vicinity; exact axisymmetric elliptic-integral Biot-Savart ring sum for J_theta "
                "plus Ampere coaxial-enclosed-current B_theta for J_z"
            ),
        }


def compute_plasma_beta_and_self_b(
    grid: Grid2D,
    b_r_t: np.ndarray,
    b_z_t: np.ndarray,
    n_e_m3: np.ndarray,
    t_e_ev: np.ndarray,
    j_theta_a_per_m2: np.ndarray | None = None,
    j_r_a_per_m2: np.ndarray | None = None,
    j_z_a_per_m2: np.ndarray | None = None,
    min_b_t: float = 1.0e-6,
    *,
    plasma_mask: np.ndarray | None = None,
    self_regularization_scale: float = 0.5,
) -> SelfMagneticDiagnostic:
    """Compute local plasma beta and current-induced self-magnetic field on ``grid`` (§4.i).

    Parameters
    ----------
    grid:
        Axisymmetric ``Grid2D`` defining node coordinates ``(r, z)``.
    b_r_t, b_z_t:
        Applied magnetic field components on nodes, shape ``grid.node_shape`` [T].
    n_e_m3:
        Electron number density on nodes, shape ``grid.node_shape`` [m^-3] (>= 0).
    t_e_ev:
        Electron temperature on nodes, shape ``grid.node_shape`` [eV] (>= 0).
    j_theta_a_per_m2:
        Optional azimuthal plasma current density on nodes [A/m^2]; induces ``(B_r, B_z)`` via
        exact axisymmetric Biot-Savart ring summation.
    j_r_a_per_m2:
        Optional radial plasma current density on nodes [A/m^2] (validated for finiteness/shape;
        under steady axisymmetric ``div J = 0``, ``B_theta`` is determined by ``J_z`` via Ampere's
        law).
    j_z_a_per_m2:
        Optional axial plasma current density on nodes [A/m^2]; induces ``B_theta`` via Ampere's
        law ``B_theta(r, z) = (mu_0 / r) int_0^r r' J_z(r', z) dr'``.
    min_b_t:
        Magnetic-null floor [T] (> 0).  Nodes with ``|B_applied| < min_b_t`` are flagged in
        ``null_vicinity_mask``; ``beta_map`` floors ``|B|`` at ``min_b_t`` there so every entry
        remains finite, while off-null statistics exclude the null vicinity entirely.
    plasma_mask:
        Optional boolean node mask (shape ``grid.node_shape``) restricting active plasma nodes.
    self_regularization_scale:
        Finite-core regularization scale multiplying ``sqrt(dA / pi)`` for self-node Biot-Savart
        evaluation (default ``0.5``; never alters off-ring fields).
    """

    if not isinstance(grid, Grid2D):
        raise PIC2DValidationError("grid must be a Grid2D instance")
    shape = grid.node_shape
    b_min = _positive_scalar("min_b_t", min_b_t)
    reg_scale = _positive_scalar("self_regularization_scale", self_regularization_scale)

    br = _node_array("b_r_t", b_r_t, shape)
    bz = _node_array("b_z_t", b_z_t, shape)
    ne = _node_array("n_e_m3", n_e_m3, shape, nonnegative=True)
    te = _node_array("t_e_ev", t_e_ev, shape, nonnegative=True)

    if plasma_mask is None:
        active = np.ones(shape, dtype=bool)
    else:
        active = np.asarray(plasma_mask, dtype=bool)
        if active.shape != shape:
            raise PIC2DValidationError(f"plasma_mask must have shape {shape}, got {active.shape}")

    j_theta = None if j_theta_a_per_m2 is None else _node_array("j_theta_a_per_m2", j_theta_a_per_m2, shape)
    j_r = None if j_r_a_per_m2 is None else _node_array("j_r_a_per_m2", j_r_a_per_m2, shape)
    j_z = None if j_z_a_per_m2 is None else _node_array("j_z_a_per_m2", j_z_a_per_m2, shape)
    del j_r  # validated; B_theta follows Ampere's law on coaxial circles from J_z

    b_mag = np.hypot(br, bz)
    null_mask = active & (b_mag < b_min)
    off_null = active & ~null_mask

    # Electron thermal pressure p_e = n_e * e * T_e_ev [Pa]; magnetic pressure p_B = B^2 / (2 mu_0) [Pa]
    p_e = ne * EV_J * te
    b_safe = np.maximum(b_mag, b_min)
    p_b_safe = (b_safe * b_safe) / (2.0 * MU_0_H_PER_M)
    beta_map = np.where(active, p_e / p_b_safe, 0.0)

    max_beta_overall = float(np.max(beta_map[active])) if np.any(active) else 0.0
    max_beta_off_null = float(np.max(beta_map[off_null])) if np.any(off_null) else 0.0
    mean_beta_off_null = float(np.mean(beta_map[off_null])) if np.any(off_null) else 0.0

    # Self-magnetic field from plasma currents
    d_area = _node_cross_section_area_m2(grid)
    core_radius = reg_scale * np.sqrt(d_area / pi)

    if j_theta is not None:
        j_theta_active = np.where(active, j_theta, 0.0)
        ring_currents = j_theta_active * d_area
        total_azimuthal_current_a = float(np.sum(ring_currents))
        b_ind_r, b_ind_z = _biot_savart_grid_azimuthal(grid, ring_currents, core_radius_m=core_radius)
    else:
        total_azimuthal_current_a = 0.0
        b_ind_r = np.zeros(shape, dtype=np.float64)
        b_ind_z = np.zeros(shape, dtype=np.float64)

    if j_z is not None:
        j_z_active = np.where(active, j_z, 0.0)
        b_ind_theta = _ampere_azimuthal_field_from_jz(grid, j_z_active)
    else:
        b_ind_theta = np.zeros(shape, dtype=np.float64)

    b_ind_mag = np.sqrt(b_ind_r * b_ind_r + b_ind_theta * b_ind_theta + b_ind_z * b_ind_z)
    max_b_induced_t = float(np.max(b_ind_mag[active])) if np.any(active) else 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        b_ratio_map = np.where(off_null, b_ind_mag / np.where(off_null, b_mag, 1.0), 0.0)
    max_b_ratio_off_null = float(np.max(b_ratio_map[off_null])) if np.any(off_null) else 0.0

    electrostatic_valid = bool(
        max_beta_off_null < ELECTROSTATIC_BETA_THRESHOLD
        and max_b_ratio_off_null < ELECTROSTATIC_B_RATIO_THRESHOLD
    )

    return SelfMagneticDiagnostic(
        grid_shape=shape,
        min_b_t=b_min,
        b_applied_mag_t=b_mag,
        null_vicinity_mask=null_mask,
        null_vicinity_node_count=int(np.count_nonzero(null_mask)),
        beta_map=beta_map,
        max_beta_overall=max_beta_overall,
        max_beta_off_null=max_beta_off_null,
        mean_beta_off_null=mean_beta_off_null,
        b_induced_r_t=b_ind_r,
        b_induced_theta_t=b_ind_theta,
        b_induced_z_t=b_ind_z,
        b_induced_mag_t=b_ind_mag,
        max_b_induced_t=max_b_induced_t,
        b_ratio_map=b_ratio_map,
        max_b_ratio_off_null=max_b_ratio_off_null,
        total_azimuthal_current_a=total_azimuthal_current_a,
        electrostatic_approximation_valid=electrostatic_valid,
    )


# -------------------------------------------------------------------------------------------------
# Part 2: Wall sputtering (Yamamura-Tawara 1996 / Garnier 1999) & ion-induced SEE (§4.h)
# -------------------------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SputterMaterial:
    """Declared low-energy Xe+ sputtering and ion-induced Auger SEE parameters for one ceramic.

    Normal-incidence sputtering yield follows the Yamamura & Tawara (1996) reduced-energy
    nuclear-stopping threshold form calibrated to Garnier et al. (1999) ceramic measurements:

        ``Y_0(E) = Q_eff * s_n^TF(eps(E)) * (1 - sqrt(E_th / E))^s``   for ``E > E_th``, else ``0``.

    Oblique incidence follows the Yamamura et al. (1983) angular enhancement factor:

        ``f(theta) = (cos theta)^(-f_ang) * exp[-Sigma * (1 / cos theta - 1)]``,
        ``Sigma = f_ang * cos(theta_opt)``,

    so ``f(0) = 1``, ``f`` peaks at ``theta = theta_opt``, and ``f(90 deg) = 0``.

    Ion-induced Auger SEE follows a bounded Hagstrum (1954) / Baragiola (1979) potential + weak
    kinetic emission estimate clipped to ``ION_SEE_BOUNDS = (0.01, 0.10)``.
    """

    name: str
    effective_target_z: float
    effective_target_mass_u: float
    mass_density_kg_per_m3: float
    atomic_density_per_m3: float
    threshold_energy_ev: float
    q_effective: float
    threshold_exponent: float
    angular_exponent_f: float
    angular_peak_deg: float
    ion_see_potential_yield: float
    ion_see_kinetic_increment: float
    ion_see_kinetic_scale_ev: float
    citations: tuple[str, ...]
    uncertainty_note: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PIC2DValidationError("sputter material name must be non-empty")
        for attr in (
            "effective_target_z",
            "effective_target_mass_u",
            "mass_density_kg_per_m3",
            "atomic_density_per_m3",
            "threshold_energy_ev",
            "q_effective",
            "threshold_exponent",
            "angular_exponent_f",
            "ion_see_kinetic_scale_ev",
        ):
            object.__setattr__(self, attr, _positive_scalar(attr, getattr(self, attr)))
        peak_deg = _finite_scalar("angular_peak_deg", self.angular_peak_deg)
        if not (0.0 < peak_deg < 90.0):
            raise PIC2DValidationError("angular_peak_deg must lie strictly in (0, 90)")
        object.__setattr__(self, "angular_peak_deg", peak_deg)
        g0 = _finite_scalar("ion_see_potential_yield", self.ion_see_potential_yield)
        gk = _nonnegative_scalar("ion_see_kinetic_increment", self.ion_see_kinetic_increment)
        if not (ION_SEE_BOUNDS[0] <= g0 <= ION_SEE_BOUNDS[1]):
            raise PIC2DValidationError(
                f"ion_see_potential_yield must lie within declared physical bounds {ION_SEE_BOUNDS}"
            )
        object.__setattr__(self, "ion_see_potential_yield", g0)
        object.__setattr__(self, "ion_see_kinetic_increment", gk)

    @property
    def reduced_energy_factor_per_ev(self) -> float:
        """Lindhard Thomas-Fermi reduced-energy coefficient ``eps / E`` [eV^-1] for Xe+ projectile."""

        z1, m1 = XENON_ATOMIC_NUMBER, XENON_ATOMIC_MASS_U
        z2, m2 = self.effective_target_z, self.effective_target_mass_u
        screening = sqrt(z1 ** (2.0 / 3.0) + z2 ** (2.0 / 3.0))
        return (0.03255 / (z1 * z2 * screening)) * (m2 / (m1 + m2))

    @property
    def angular_sigma(self) -> float:
        """Yamamura (1983) angular decay constant ``Sigma = f * cos(theta_opt)``."""

        return self.angular_exponent_f * float(np.cos(np.radians(self.angular_peak_deg)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "effective_target_z": self.effective_target_z,
            "effective_target_mass_u": self.effective_target_mass_u,
            "mass_density_kg_per_m3": self.mass_density_kg_per_m3,
            "atomic_density_per_m3": self.atomic_density_per_m3,
            "threshold_energy_ev": self.threshold_energy_ev,
            "q_effective": self.q_effective,
            "threshold_exponent": self.threshold_exponent,
            "angular_exponent_f": self.angular_exponent_f,
            "angular_peak_deg": self.angular_peak_deg,
            "ion_see_potential_yield": self.ion_see_potential_yield,
            "ion_see_kinetic_increment": self.ion_see_kinetic_increment,
            "ion_see_kinetic_scale_ev": self.ion_see_kinetic_scale_ev,
            "ion_see_bounds": list(ION_SEE_BOUNDS),
            "citations": list(self.citations),
            "uncertainty_note": self.uncertainty_note,
        }


SPUTTER_MATERIALS: dict[str, SputterMaterial] = {
    "BN": SputterMaterial(
        name="BN",
        effective_target_z=6.0,                     # mean Z of B (5) and N (7)
        effective_target_mass_u=12.409,             # mean atomic mass of BN (24.818 u / 2)
        mass_density_kg_per_m3=2100.0,              # hot-pressed hexagonal BN ceramic
        atomic_density_per_m3=2.0 * 2100.0 * AVOGADRO_PER_MOL / 24.818e-3,  # 1.019e29 atoms/m^3
        threshold_energy_ev=35.0,                   # low-energy Xe+ on BN threshold (~35 eV)
        q_effective=18.0,                           # gives ~0.46 atoms/ion (~0.028 mm^3/C) at 300 eV normal
        threshold_exponent=2.5,                     # Yamamura-Tawara (1996) low-energy exponent
        angular_exponent_f=2.2,                     # ~1.9x angular peak around 65 deg (Garnier 1999)
        angular_peak_deg=65.0,
        ion_see_potential_yield=0.020,              # Hagstrum (1954) / Baragiola (1979) bracket [0.01, 0.10]
        ion_see_kinetic_increment=0.030,
        ion_see_kinetic_scale_ev=500.0,
        citations=(
            "Yamamura & Tawara, At. Data Nucl. Data Tables 62, 149-253 (1996), doi:10.1006/adnd.1996.0005",
            "Yamamura, Itikawa & Itoh, Radiat. Eff. 71, 65-86 (1983), doi:10.1080/00337578308218604",
            "Garnier, Viel, Roussel & Bernard, J. Vac. Sci. Technol. A 17, 3246-3254 (1999), doi:10.1116/1.582050",
            "Hagstrum, Phys. Rev. 96, 336-365 (1954), doi:10.1103/PhysRev.96.336",
            "Baragiola, Alonso & Florio, Phys. Rev. B 19, 121-129 (1979), doi:10.1103/PhysRevB.19.121",
        ),
        uncertainty_note=(
            "Calibrated to Garnier et al. (1999) low-energy Xe+ ceramic sputtering (~0.02-0.04 mm^3/C "
            "at 300 eV normal incidence) with Yamamura-Tawara (1996) energy scaling and Yamamura (1983) "
            "oblique peaking (~65 deg). Declared factor-2 uncertainty across BN grades, binder content "
            "(e.g. BNSiO2 vs pure HP-BN), porosity, and surface roughness; applicability 0-2000 eV Xe+. "
            "Ion-induced SEE is a diagnostic bracket within [0.01, 0.10] (audit §4.h)."
        ),
    ),
    "Al2O3": SputterMaterial(
        name="Al2O3",
        effective_target_z=10.0,                    # stoichiometry-weighted Z of Al2O3: (2*13 + 3*8)/5 = 10
        effective_target_mass_u=20.392,             # mean atomic mass of Al2O3 (101.961 u / 5)
        mass_density_kg_per_m3=3950.0,              # sintered polycrystalline alpha-Al2O3
        atomic_density_per_m3=5.0 * 3950.0 * AVOGADRO_PER_MOL / 101.961e-3,  # 1.167e29 atoms/m^3
        threshold_energy_ev=55.0,                   # higher binding/threshold than BN (~50-60 eV)
        q_effective=12.0,                           # gives ~0.20 atoms/ion (~0.011 mm^3/C) at 300 eV normal
        threshold_exponent=2.5,
        angular_exponent_f=2.0,                     # ~1.8x angular peak around 65 deg
        angular_peak_deg=65.0,
        ion_see_potential_yield=0.030,              # slightly above BN, strictly within [0.01, 0.10]
        ion_see_kinetic_increment=0.045,
        ion_see_kinetic_scale_ev=500.0,
        citations=(
            "Yamamura & Tawara, At. Data Nucl. Data Tables 62, 149-253 (1996), doi:10.1006/adnd.1996.0005",
            "Yamamura, Itikawa & Itoh, Radiat. Eff. 71, 65-86 (1983), doi:10.1080/00337578308218604",
            "Garnier, Viel, Roussel & Bernard, J. Vac. Sci. Technol. A 17, 3246-3254 (1999), doi:10.1116/1.582050",
            "Hagstrum, Phys. Rev. 96, 336-365 (1954), doi:10.1103/PhysRev.96.336",
            "Baragiola, Alonso & Florio, Phys. Rev. B 19, 121-129 (1979), doi:10.1103/PhysRevB.19.121",
        ),
        uncertainty_note=(
            "Calibrated to Garnier et al. (1999) low-energy Xe+ Al2O3 sputtering (~2-3x lower volumetric "
            "erosion than BN at 200-500 eV, higher threshold ~55 eV) with Yamamura-Tawara (1996) energy "
            "scaling and Yamamura (1983) oblique peaking (~65 deg). Declared factor-2 uncertainty across "
            "alumina purity, grain size, and preferential oxygen sputtering; applicability 0-2000 eV Xe+. "
            "Ion-induced SEE is a diagnostic bracket within [0.01, 0.10] (audit §4.h)."
        ),
    ),
}


def resolve_sputter_material(material: str | SputterMaterial) -> SputterMaterial:
    """Resolve a declared ceramic preset (``'BN'`` or ``'Al2O3'``) or validate a custom model."""

    if isinstance(material, SputterMaterial):
        return material
    if not isinstance(material, str) or material not in SPUTTER_MATERIALS:
        raise PIC2DValidationError(
            f"unknown sputter material {material!r}; expected one of {sorted(SPUTTER_MATERIALS)}"
        )
    return SPUTTER_MATERIALS[material]


def _thomas_fermi_nuclear_stopping(eps: np.ndarray) -> np.ndarray:
    """Yamamura & Tawara (1996) / Lindhard Thomas-Fermi reduced nuclear stopping ``s_n^TF(eps)``."""

    sqrt_eps = np.sqrt(np.maximum(eps, 0.0))
    num = 3.441 * sqrt_eps * np.log(eps + 2.718281828459045)
    den = 1.0 + 6.355 * sqrt_eps + eps * (6.882 * sqrt_eps - 1.708)
    return np.where(eps > 0.0, num / den, 0.0)


def sputter_angular_factor(
    incidence_angle_deg: np.ndarray | float,
    material: str | SputterMaterial = "BN",
) -> np.ndarray:
    """Yamamura (1983) incidence-angle sputtering factor ``f(theta)`` (``theta = 0`` normal, ``90`` grazing)."""

    mat = resolve_sputter_material(material)
    theta_deg = np.asarray(incidence_angle_deg, dtype=np.float64)
    if not np.isfinite(theta_deg).all():
        raise PIC2DValidationError("incidence_angle_deg must be finite")
    if np.any((theta_deg < 0.0) | (theta_deg > 90.0)):
        raise PIC2DValidationError("incidence_angle_deg must lie in [0, 90]")

    cos_t = np.cos(np.radians(theta_deg))
    grazing = cos_t <= 1.0e-12
    safe_cos = np.where(grazing, 1.0, cos_t)
    sec_t = 1.0 / safe_cos
    sigma = mat.angular_sigma
    with np.errstate(over="ignore", under="ignore"):
        val = np.power(sec_t, mat.angular_exponent_f) * np.exp(-sigma * (sec_t - 1.0))
    return np.where(grazing, 0.0, val)


def sputter_yield_atoms_per_ion(
    energy_ev: np.ndarray | float,
    incidence_angle_deg: np.ndarray | float = 0.0,
    material: str | SputterMaterial = "BN",
) -> np.ndarray:
    """Yamamura-Tawara (1996) / Garnier (1999) Xe+ sputter yield [atoms/ion] for BN or Al2O3.

    Returns strictly ``0.0`` for ``energy_ev <= threshold_energy_ev`` and for grazing incidence
    ``incidence_angle_deg == 90``.
    """

    mat = resolve_sputter_material(material)
    energy = np.asarray(energy_ev, dtype=np.float64)
    if not np.isfinite(energy).all():
        raise PIC2DValidationError("energy_ev must be finite")
    if np.any(energy < 0.0):
        raise PIC2DValidationError("energy_ev must be non-negative")

    ang_factor = sputter_angular_factor(incidence_angle_deg, mat)
    energy_b, ang_b = np.broadcast_arrays(energy, ang_factor)

    above = energy_b > mat.threshold_energy_ev
    safe_e = np.where(above, energy_b, mat.threshold_energy_ev)
    eps = safe_e * mat.reduced_energy_factor_per_ev
    sn = _thomas_fermi_nuclear_stopping(eps)
    thresh_term = np.power(np.maximum(1.0 - np.sqrt(mat.threshold_energy_ev / safe_e), 0.0), mat.threshold_exponent)
    y0 = np.where(above, mat.q_effective * sn * thresh_term, 0.0)
    return y0 * ang_b


def ion_induced_see_yield(
    energy_ev: np.ndarray | float,
    material: str | SputterMaterial = "BN",
) -> np.ndarray:
    """Hagstrum (1954) / Baragiola (1979) ion-induced Auger SEE yield ``gamma_i(E, material)``.

    Bounded strictly within the declared physical bracket ``ION_SEE_BOUNDS = (0.01, 0.10)`` for
    slow Xe+ on BN and Al2O3 ceramics (audit §4.h).
    """

    mat = resolve_sputter_material(material)
    energy = np.asarray(energy_ev, dtype=np.float64)
    if not np.isfinite(energy).all():
        raise PIC2DValidationError("energy_ev must be finite")
    if np.any(energy < 0.0):
        raise PIC2DValidationError("energy_ev must be non-negative")

    raw = mat.ion_see_potential_yield + mat.ion_see_kinetic_increment * (
        energy / (energy + mat.ion_see_kinetic_scale_ev)
    )
    return np.clip(raw, ION_SEE_BOUNDS[0], ION_SEE_BOUNDS[1])


@dataclass(frozen=True, slots=True)
class WallErosionDiagnostic:
    """Per-column and integrated wall sputtering & ion-induced SEE diagnostic (§4.h)."""

    material: str
    sputter_model: SputterMaterial
    mode: Literal["column_mean", "binned_energy_angle"]
    column_ion_flux_m2_s: np.ndarray
    column_sputter_yield: np.ndarray
    column_sputtered_atom_flux_m2_s: np.ndarray
    column_erosion_rate_m_per_s: np.ndarray
    column_erosion_rate_mm_per_kh: np.ndarray
    column_ion_see_yield: np.ndarray
    column_wall_ion_current_density_a_per_m2: np.ndarray
    column_ion_see_current_density_a_per_m2: np.ndarray
    peak_sputter_yield: float
    peak_erosion_rate_m_per_s: float
    peak_erosion_rate_mm_per_kh: float
    peak_erosion_column: int
    wall_area_m2: np.ndarray | None
    total_sputtered_atoms_per_s: float | None
    wall_ion_current_a: float | None
    ion_see_current_a: float | None
    ion_see_to_wall_ion_current_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "material": self.material,
            "mode": self.mode,
            "axial_columns": int(self.column_ion_flux_m2_s.size),
            "peak_sputter_yield_atoms_per_ion": self.peak_sputter_yield,
            "peak_erosion_rate_m_per_s": self.peak_erosion_rate_m_per_s,
            "peak_erosion_rate_mm_per_kh": self.peak_erosion_rate_mm_per_kh,
            "peak_erosion_column": self.peak_erosion_column,
            "total_sputtered_atoms_per_s": self.total_sputtered_atoms_per_s,
            "wall_ion_current_a": self.wall_ion_current_a,
            "ion_see_current_a": self.ion_see_current_a,
            "ion_see_to_wall_ion_current_ratio": self.ion_see_to_wall_ion_current_ratio,
            "sputter_model": self.sputter_model.to_dict(),
        }


def _resolve_wall_area(
    nz: int,
    *,
    wall_area_m2: np.ndarray | float | None,
    grid: Grid2D | None,
) -> np.ndarray | None:
    if wall_area_m2 is not None and grid is not None:
        raise PIC2DValidationError("specify either wall_area_m2 or grid, not both")
    if grid is not None:
        if not isinstance(grid, Grid2D):
            raise PIC2DValidationError("grid must be a Grid2D instance")
        if grid.axial_cells != nz:
            raise PIC2DValidationError(
                f"grid.axial_cells ({grid.axial_cells}) does not match wall column count ({nz})"
            )
        dz = grid.dz_m
        wall_radius = grid.geometry.wall_radius_m(grid.z_m[:-1] + 0.5 * dz)
        return 2.0 * pi * wall_radius * dz
    if wall_area_m2 is None:
        return None
    if isinstance(wall_area_m2, Real) and not isinstance(wall_area_m2, (bool, np.bool_)):
        val = _positive_scalar("wall_area_m2", wall_area_m2)
        return np.full(nz, val, dtype=np.float64)
    area = _vector_array("wall_area_m2", wall_area_m2)
    if area.shape != (nz,):
        raise PIC2DValidationError(f"wall_area_m2 must have shape ({nz},), got {area.shape}")
    if np.any(area <= 0.0):
        raise PIC2DValidationError("wall_area_m2 entries must be positive")
    return area


def _assemble_wall_erosion_diagnostic(
    *,
    mat: SputterMaterial,
    mode: Literal["column_mean", "binned_energy_angle"],
    col_flux: np.ndarray,
    col_sputtered_flux: np.ndarray,
    col_see_flux: np.ndarray,
    area: np.ndarray | None,
) -> WallErosionDiagnostic:
    has_flux = col_flux > 0.0
    safe_flux = np.where(has_flux, col_flux, 1.0)
    col_yield = np.where(has_flux, col_sputtered_flux / safe_flux, 0.0)
    col_gamma_i = np.where(has_flux, col_see_flux / safe_flux, 0.0)

    erosion_m_s = col_sputtered_flux / mat.atomic_density_per_m3
    erosion_mm_kh = erosion_m_s * (MM_PER_M * SECONDS_PER_KH)
    j_ion = col_flux * ELEMENTARY_CHARGE_C
    j_see = col_see_flux * ELEMENTARY_CHARGE_C

    if col_flux.size > 0:
        peak_col = int(np.argmax(erosion_m_s))
        peak_yield = float(np.max(col_yield))
        peak_erosion_m_s = float(erosion_m_s[peak_col])
        peak_erosion_mm_kh = float(erosion_mm_kh[peak_col])
    else:
        peak_col = 0
        peak_yield = 0.0
        peak_erosion_m_s = 0.0
        peak_erosion_mm_kh = 0.0

    total_sputtered: float | None
    wall_ion_a: float | None
    ion_see_a: float | None
    if area is not None:
        total_sputtered = float(np.sum(col_sputtered_flux * area))
        wall_ion_a = float(np.sum(j_ion * area))
        ion_see_a = float(np.sum(j_see * area))
        ratio = ion_see_a / wall_ion_a if wall_ion_a > 0.0 else 0.0
    else:
        total_sputtered = None
        wall_ion_a = None
        ion_see_a = None
        total_flux = float(np.sum(col_flux))
        ratio = float(np.sum(col_see_flux)) / total_flux if total_flux > 0.0 else 0.0

    return WallErosionDiagnostic(
        material=mat.name,
        sputter_model=mat,
        mode=mode,
        column_ion_flux_m2_s=col_flux,
        column_sputter_yield=col_yield,
        column_sputtered_atom_flux_m2_s=col_sputtered_flux,
        column_erosion_rate_m_per_s=erosion_m_s,
        column_erosion_rate_mm_per_kh=erosion_mm_kh,
        column_ion_see_yield=col_gamma_i,
        column_wall_ion_current_density_a_per_m2=j_ion,
        column_ion_see_current_density_a_per_m2=j_see,
        peak_sputter_yield=peak_yield,
        peak_erosion_rate_m_per_s=peak_erosion_m_s,
        peak_erosion_rate_mm_per_kh=peak_erosion_mm_kh,
        peak_erosion_column=peak_col,
        wall_area_m2=None if area is None else area.copy(),
        total_sputtered_atoms_per_s=total_sputtered,
        wall_ion_current_a=wall_ion_a,
        ion_see_current_a=ion_see_a,
        ion_see_to_wall_ion_current_ratio=ratio,
    )


def evaluate_wall_erosion_and_ion_see(
    wall_ion_flux_m2_s: np.ndarray,
    wall_ion_mean_energy_ev: np.ndarray,
    wall_ion_mean_angle_deg: np.ndarray | None = None,
    material: str = "BN",
    *,
    wall_area_m2: np.ndarray | float | None = None,
    grid: Grid2D | None = None,
    sputter_model: SputterMaterial | None = None,
) -> WallErosionDiagnostic:
    """Evaluate wall sputtering erosion and ion-induced SEE from per-column mean PIC2D wall maps.

    Accepts the exact 1-D per-axial-column arrays emitted by ``Simulation.diagnostic_arrays()``:
    ``wall_ion_flux_per_m2_s`` [m^-2 s^-1] and ``wall_ion_mean_energy_ev`` [eV], with an optional
    per-column incidence angle (degrees from wall normal; defaults to ``0.0 deg`` normal incidence).
    Pass ``grid`` or ``wall_area_m2`` to obtain area-integrated total sputtered atom rate [atoms/s]
    and wall / ion-SEE currents [A].
    """

    mat = resolve_sputter_material(material if sputter_model is None else sputter_model)
    flux = _vector_array("wall_ion_flux_m2_s", wall_ion_flux_m2_s, nonnegative=True)
    energy = _vector_array("wall_ion_mean_energy_ev", wall_ion_mean_energy_ev, nonnegative=True)
    if flux.shape != energy.shape:
        raise PIC2DValidationError(
            f"wall_ion_flux_m2_s shape {flux.shape} != wall_ion_mean_energy_ev shape {energy.shape}"
        )
    nz = int(flux.size)
    if wall_ion_mean_angle_deg is None:
        angle = np.zeros(nz, dtype=np.float64)
    else:
        angle = _vector_array("wall_ion_mean_angle_deg", wall_ion_mean_angle_deg)
        if angle.shape != flux.shape:
            raise PIC2DValidationError(
                f"wall_ion_mean_angle_deg shape {angle.shape} != wall_ion_flux_m2_s shape {flux.shape}"
            )
    area = _resolve_wall_area(nz, wall_area_m2=wall_area_m2, grid=grid)

    y_col = sputter_yield_atoms_per_ion(energy, angle, mat)
    gamma_col = ion_induced_see_yield(energy, mat)
    sputtered_flux = flux * y_col
    see_flux = flux * gamma_col
    return _assemble_wall_erosion_diagnostic(
        mat=mat,
        mode="column_mean",
        col_flux=flux,
        col_sputtered_flux=sputtered_flux,
        col_see_flux=see_flux,
        area=area,
    )


def evaluate_wall_erosion_and_ion_see_binned(
    wall_ion_energy_angle_map: np.ndarray,
    energy_centers_ev: np.ndarray,
    angle_centers_deg: np.ndarray,
    material: str = "BN",
    *,
    wall_area_m2: np.ndarray | float | None = None,
    grid: Grid2D | None = None,
    counts_are_macro_counts: bool = False,
    macro_weight: float | None = None,
    window_s: float | None = None,
    sputter_model: SputterMaterial | None = None,
) -> WallErosionDiagnostic:
    """Evaluate wall sputtering and ion-SEE on a binned ``(z_col, E_bin, angle_bin)`` wall map.

    Parameters
    ----------
    wall_ion_energy_angle_map:
        3-D non-negative array of shape ``(nz, n_e, n_angle)`` giving either ion flux [m^-2 s^-1]
        per bin (default) or macro-ion counts when ``counts_are_macro_counts=True`` (which requires
        ``macro_weight``, ``window_s``, and either ``grid`` or ``wall_area_m2``).
    energy_centers_ev:
        1-D array of bin center energies [eV], shape ``(n_e,)``.
    angle_centers_deg:
        1-D array of bin center incidence angles from wall normal [deg] in ``[0, 90]``,
        shape ``(n_angle,)``.
    """

    mat = resolve_sputter_material(material if sputter_model is None else sputter_model)
    matrix = np.asarray(wall_ion_energy_angle_map, dtype=np.float64)
    if matrix.ndim != 3:
        raise PIC2DValidationError(
            f"wall_ion_energy_angle_map must be 3-D (z_col, E_bin, angle_bin), got shape {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise PIC2DValidationError("wall_ion_energy_angle_map must contain only finite values")
    if np.any(matrix < 0.0):
        raise PIC2DValidationError("wall_ion_energy_angle_map must be non-negative")

    energies = _vector_array("energy_centers_ev", energy_centers_ev, nonnegative=True)
    angles = _vector_array("angle_centers_deg", angle_centers_deg)
    nz, n_e, n_a = matrix.shape
    if energies.size != n_e:
        raise PIC2DValidationError(
            f"energy_centers_ev length ({energies.size}) must match matrix axis 1 ({n_e})"
        )
    if angles.size != n_a:
        raise PIC2DValidationError(
            f"angle_centers_deg length ({angles.size}) must match matrix axis 2 ({n_a})"
        )

    area = _resolve_wall_area(nz, wall_area_m2=wall_area_m2, grid=grid)

    if counts_are_macro_counts:
        if area is None or macro_weight is None or window_s is None:
            raise PIC2DValidationError(
                "counts_are_macro_counts=True requires macro_weight, window_s, and wall_area_m2 or grid"
            )
        w = _positive_scalar("macro_weight", macro_weight)
        dt = _positive_scalar("window_s", window_s)
        flux_matrix = matrix * (w / dt) / area[:, None, None]
    else:
        flux_matrix = matrix

    y_grid = sputter_yield_atoms_per_ion(energies[:, None], angles[None, :], mat)       # (n_e, n_a)
    gamma_e = ion_induced_see_yield(energies, mat)                                      # (n_e,)

    col_flux = np.sum(flux_matrix, axis=(1, 2))
    col_sputtered_flux = np.einsum("jea,ea->j", flux_matrix, y_grid)
    col_see_flux = np.einsum("jea,e->j", flux_matrix, gamma_e)
    return _assemble_wall_erosion_diagnostic(
        mat=mat,
        mode="binned_energy_angle",
        col_flux=col_flux,
        col_sputtered_flux=col_sputtered_flux,
        col_see_flux=col_see_flux,
        area=area,
    )


__all__ = [
    "AVOGADRO_PER_MOL",
    "ELECTROSTATIC_BETA_THRESHOLD",
    "ELECTROSTATIC_B_RATIO_THRESHOLD",
    "ION_SEE_BOUNDS",
    "MM_PER_M",
    "MU_0_H_PER_M",
    "SECONDS_PER_KH",
    "SPUTTER_MATERIALS",
    "XENON_ATOMIC_MASS_U",
    "XENON_ATOMIC_NUMBER",
    "SelfMagneticDiagnostic",
    "SputterMaterial",
    "WallErosionDiagnostic",
    "biot_savart_ring_field",
    "compute_plasma_beta_and_self_b",
    "evaluate_wall_erosion_and_ion_see",
    "evaluate_wall_erosion_and_ion_see_binned",
    "ion_induced_see_yield",
    "resolve_sputter_material",
    "sputter_angular_factor",
    "sputter_yield_atoms_per_ion",
]
