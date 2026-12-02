"""Benchmark M1: Axisymmetric 2D-rz Magnetic Nozzle / Helicon Plume Expansion
and Plasma Detachment PIC Benchmark natively on NVIDIA Warp (CUDA + CPU).

Implements the canonical axisymmetric expanding magnetic-nozzle plasma
acceleration and detachment problem of:

    E. Ahedo and M. Merino, "Two-dimensional supersonic plasma acceleration in
    a magnetic nozzle," Phys. Plasmas 17, 073501 (2010),
    DOI: 10.1063/1.3442736.

    K. Takahashi, T. Lafleur, C. Charles, P. Alexander, and R. W. Boswell,
    "Electron diamagnetic effect on axial force in an expanding plasma:
    Experiments and theory," Phys. Rev. Lett. 107, 235001 (2011),
    DOI: 10.1103/PhysRevLett.107.235001.

    K. Takahashi, "Helicon-type radiofrequency plasma thrusters and magnetic
    plasma nozzles," Rev. Mod. Plasma Phys. 3, 3 (2019),
    DOI: 10.1007/s41614-019-0024-2.

    M. Martinez-Sanchez, J. Navarro-Cavalle, and E. Ahedo, "Electron cooling
    and finite potential drop in a magnetized plasma expansion,"
    Phys. Plasmas 22, 053501 (2015), DOI: 10.1063/1.4919627.

Architecture & Numerical Contract
---------------------------------
* **Exact C^infty divergence-free solenoidal magnetic nozzle field**
  ``(B_r, B_z, psi)`` computed analytically via Arithmetic-Geometric Mean (AGM)
  complete elliptic integrals ``K(m), E(m)`` from a physical circular current
  loop / finite solenoid at ``z = 0, R_coil = 3.0 cm`` so
  ``B_r = -(1/r) d(psi)/dz``, ``B_z = +(1/r) d(psi)/dr``, and discrete Stokes
  flux conservation holds to ``< 1e-15``.
* **Pure-Warp GPU + CPU 2D-rz axisymmetric implicit-dielectric-screened /
  ECsim Poisson solver** (FP64 residual ``< 1e-11``, zero per-step host sync,
  CUDA-graph-capturable) using an exact radial eigendecomposition + batched
  variable-permittivity axial Thomas tridiagonal preconditioner inside
  device-side Preconditioned Conjugate Gradient (PCG).
* **Exact ``int64`` fixed-point cylindrical CIC charge deposition** with exact
  cylindrical shape volumes ``V_cic`` (including ``pi/3 dr^2 dz`` on axis) and
  FVM geometric volumes ``V_geom`` (``pi/4 dr^2 dz`` on axis).
* **Full 2D3V cylindrical Boris pusher** ``(v_r, v_theta, v_z)`` with exact 3D
  Cartesian move and cylindrical velocity projection conserving ``|v|^2``,
  canonical angular momentum ``P_theta``, adiabatic electron magnetic moment
  ``mu = m_e v_perp^2 / (2 B)``, and self-consistent azimuthal diamagnetic
  electron current ``J_theta(r, z)``.
* **Current-free floating-throat boundary**: sonic Bohm ions
  (``v_iz = c_s0 = sqrt(e T_e0 / m_i)``, ``M_0 = 1.0``) + warm isotropic
  Maxwellian electrons (``T_e0 = 15.0 eV``) injected across ``z = 0, r <= R_0``,
  with Neumann upstream potential (``d(phi)/dz = 0``) and in-place thermal
  reservoir re-injection of reflected electrons so ``I_e,out = I_i,out`` and
  the ambipolar potential drop ``Delta_phi`` emerge self-consistently.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from math import isfinite, log, pi, sqrt
from numbers import Real
from typing import Any, Literal

import numpy as np

from .cuda_tile_engine import TileSmem2DEngine, tile_smem_2d_available
from .models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    XENON_MASS_KG,
    PIC2DDeviceError,
    PIC2DValidationError,
)

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


ARGON_MASS_KG: float = 6.6335209e-26  # 39.948 u x 1.66053906660e-27 kg
FIXED_POINT_BITS: int = 40
FIXED_POINT_SCALE_INT: int = 1 << FIXED_POINT_BITS
FIXED_POINT_SCALE: float = float(FIXED_POINT_SCALE_INT)


#: Ahedo & Merino (2010), Takahashi et al. (2011/2019), and Martinez-Sanchez
#: et al. (2015) analytical / experimental reference bands for Benchmark M1.
MAGNOZZLE_ANALYTICAL_REF: dict[str, Any] = {
    "benchmark": "M1: Axisymmetric 2D-rz Magnetic Nozzle / Helicon Plume Expansion",
    "citations": [
        "E. Ahedo and M. Merino, 'Two-dimensional supersonic plasma acceleration in a magnetic nozzle,' Phys. Plasmas 17, 073501 (2010), DOI: 10.1063/1.3442736.",
        "K. Takahashi, T. Lafleur, C. Charles, P. Alexander, and R. W. Boswell, 'Electron diamagnetic effect on axial force in an expanding plasma: Experiments and theory,' Phys. Rev. Lett. 107, 235001 (2011), DOI: 10.1103/PhysRevLett.107.235001.",
        "K. Takahashi, 'Helicon-type radiofrequency plasma thrusters and magnetic plasma nozzles,' Rev. Mod. Plasma Phys. 3, 3 (2019), DOI: 10.1007/s41614-019-0024-2.",
        "M. Martinez-Sanchez, J. Navarro-Cavalle, and E. Ahedo, 'Electron cooling and finite potential drop in a magnetized plasma expansion,' Phys. Plasmas 22, 053501 (2015), DOI: 10.1063/1.4919627.",
    ],
    "canonical_geometry_m": {
        "r_max_m": 0.08,
        "l_z_m": 0.16,
        "r_throat_m": 0.015,
        "r_coil_m": 0.030,
        "b0_t": 0.030,
        "te0_ev": 15.0,
        "m0": 1.0,
    },
    "theory_targets": {
        "effective_polytropic_gamma_e_range": [1.10, 1.40],
        "takahashi_measured_gamma_e_range": [1.15, 1.30],
        "downstream_mach_range": [2.5, 3.8],
        "ambipolar_drop_norm_ar": 0.5 * log(ARGON_MASS_KG / (2.0 * pi * ELECTRON_MASS_KG)),
        "ambipolar_drop_norm_xe": 0.5 * log(XENON_MASS_KG / (2.0 * pi * ELECTRON_MASS_KG)),
        "magnetic_thrust_augmentation_positive": True,
        "inertial_detachment_condition": "theta_ion < theta_B",
        "b_decay_factor_min": 10.0,
        "b_exit_max_mt": 2.5,
    },
}


# =============================================================================
# Input Validation & Device Resolution Helpers
# =============================================================================


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    out = float(value)
    if not isfinite(out):
        raise PIC2DValidationError(f"{name} must be finite")
    return out


def _positive_real(name: str, value: object) -> float:
    out = _finite_real(name, value)
    if out <= 0.0:
        raise PIC2DValidationError(f"{name} must be positive")
    return out


def _nonnegative_real(name: str, value: object) -> float:
    out = _finite_real(name, value)
    if out < 0.0:
        raise PIC2DValidationError(f"{name} must be non-negative")
    return out


def _int_min(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    out = int(value)
    if out < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return out


def _resolve_device(device: str | Any) -> Any:
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is required for MagneticNozzleSolver")
    wp.init()
    if not isinstance(device, str):
        return device
    req = device.strip().lower()
    if req == "auto":
        return wp.get_device("cuda:0") if wp.is_cuda_available() else wp.get_device("cpu")
    if req == "cuda":
        req = "cuda:0"
    try:
        return wp.get_device(req)
    except (RuntimeError, ValueError) as exc:
        raise PIC2DDeviceError(f"Warp device {device!r} is unavailable") from exc


# =============================================================================
# Exact C^infty Divergence-Free Biot-Savart / Elliptic-Integral Magnetic Nozzle
# =============================================================================


def ellipk_agm(m: np.ndarray) -> np.ndarray:
    """Complete elliptic integral of the first kind ``K(m)`` via AGM to < 1e-15.

    Pure-NumPy vectorized Arithmetic-Geometric Mean (no SciPy dependency).
    Valid for ``0 <= m < 1`` (parameter convention ``m = k^2``).
    """
    m_arr = np.asarray(m, dtype=np.float64)
    if np.any((m_arr < 0.0) | (m_arr >= 1.0)):
        raise PIC2DValidationError("ellipk_agm requires 0 <= m < 1")
    a = np.ones_like(m_arr, dtype=np.float64)
    b = np.sqrt(1.0 - m_arr)
    for _ in range(16):
        a_next = 0.5 * (a + b)
        b_next = np.sqrt(a * b)
        if float(np.max(np.abs(a_next - b_next))) <= 1.0e-15:
            a = a_next
            break
        a = a_next
        b = b_next
    return (0.5 * pi) / a


def ellipke_agm(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Complete elliptic integrals ``(K(m), E(m))`` via AGM to full FP64 (< 1e-15)."""
    m_arr = np.asarray(m, dtype=np.float64)
    if np.any((m_arr < 0.0) | (m_arr >= 1.0)):
        raise PIC2DValidationError("ellipke_agm requires 0 <= m < 1")
    a = np.ones_like(m_arr, dtype=np.float64)
    b = np.sqrt(1.0 - m_arr)
    c = np.sqrt(m_arr)
    sum_c2 = 0.5 * c * c
    pow2 = 1.0
    for _ in range(16):
        c_next = 0.5 * (a - b)
        a_next = 0.5 * (a + b)
        b_next = np.sqrt(a * b)
        pow2 *= 2.0
        sum_c2 = sum_c2 + 0.5 * pow2 * c_next * c_next
        a = a_next
        b = b_next
        if float(np.max(np.abs(c_next))) <= 1.0e-15:
            break
    k_val = (0.5 * pi) / a
    e_val = k_val * (1.0 - sum_c2)
    return k_val, e_val


@dataclass(frozen=True, slots=True)
class MagneticNozzleFieldSpec:
    """Physical circular current loop / finite solenoid magnetic nozzle specification.

    Default is a single physical circular coil centered at ``z = 0``, radius
    ``R_coil = 3.0 cm`` with finite conductor core radius ``delta = 0.5 cm`` so
    that ``(psi, B_r, B_z)`` is ``C^infty`` everywhere on ``[0, 8 cm] x [0, 16 cm]``
    with exact analytic curl ``B_r = -(1/r) d(psi)/dz``, ``B_z = +(1/r) d(psi)/dr``.
    Optional ``solenoid_length_m > 0`` with ``n_turns > 1`` forms a finite-length
    multi-turn solenoid centered at ``z = z_coil_m`` by exact linear superposition.
    """

    b0_t: float = 0.030
    r_coil_m: float = 0.030
    z_coil_m: float = 0.0
    coil_core_radius_m: float = 0.005
    solenoid_length_m: float = 0.0
    n_turns: int = 1

    def __post_init__(self) -> None:
        _positive_real("b0_t", self.b0_t)
        _positive_real("r_coil_m", self.r_coil_m)
        _finite_real("z_coil_m", self.z_coil_m)
        _positive_real("coil_core_radius_m", self.coil_core_radius_m)
        _nonnegative_real("solenoid_length_m", self.solenoid_length_m)
        _int_min("n_turns", self.n_turns, 1)


def _single_loop_unit_flux_and_field(
    r: np.ndarray,
    z: np.ndarray,
    a: float,
    z_c: float,
    delta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Biot-Savart ``(psi, B_r, B_z)`` for a unit-constant circular loop.

    With ``D^2 = (a + r)^2 + (z - z_c)^2 + delta^2`` and ``m = 4 a r / D^2``:

        psi(r, z) = D * ((1 - m/2) K(m) - E(m))
        B_r(r, z) = -(1/r) d(psi)/dz
                  = (z - z_c) / (r D) * (-K(m) + ((2 - m) / (2 (1 - m))) E(m))
        B_z(r, z) = +(1/r) d(psi)/dr
                  = (1 / D) * (K(m) + ((a^2 - r^2 - (z - z_c)^2 - delta^2)
                                       / ((a - r)^2 + (z - z_c)^2 + delta^2)) E(m))

    Uses exact 5-term power series for ``m < 1e-4`` so there is zero ``0/0``
    cancellation near the symmetry axis ``r -> 0``.
    """
    zeta = z - z_c
    delta2 = delta * delta
    ap_r = a + r
    am_r = a - r
    d2 = ap_r * ap_r + zeta * zeta + delta2
    d = np.sqrt(d2)
    om_m_num = am_r * am_r + zeta * zeta + delta2  # D^2 * (1 - m)
    m = (4.0 * a * r) / d2

    k_val, e_val = ellipke_agm(m)

    # Small-m exact Taylor expansions (accurate to < 1e-17 for m < 1e-4):
    # f(m) = (1 - m/2) K(m) - E(m)
    #      = (pi/32) m^2 * (1 + (3/4) m + (75/128) m^2 + (245/512) m^3 + (6615/16384) m^4)
    # g(m) = (2 - m) E(m) - 2 (1 - m) K(m)
    #      = (3 pi / 16) m^2 * (1 + (1/4) m + (15/128) m^2 + (35/512) m^3 + (735/16384) m^4)
    small = m < 1.0e-4

    f_direct = (1.0 - 0.5 * m) * k_val - e_val
    f_series = (
        (pi / 32.0)
        * (m * m)
        * (
            1.0
            + m
            * (
                0.75
                + m
                * (
                    75.0 / 128.0
                    + m * (245.0 / 512.0 + m * (6615.0 / 16384.0))
                )
            )
        )
    )
    f_m = np.where(small, f_series, f_direct)
    psi = d * f_m

    # B_r = (zeta / (2 r D (1 - m))) * ((2 - m) E(m) - 2 (1 - m) K(m))
    # Notice m^2 / r = 16 a^2 r / D^4, which is completely regular at r = 0!
    g_direct = (2.0 - m) * e_val - 2.0 * (1.0 - m) * k_val
    r_safe = np.where(r > 0.0, r, 1.0)
    br_direct = (zeta / (2.0 * r_safe * d * (1.0 - m))) * g_direct
    g_over_m2_series = (3.0 * pi / 16.0) * (
        1.0
        + m
        * (
            0.25
            + m
            * (
                15.0 / 128.0
                + m * (35.0 / 512.0 + m * (735.0 / 16384.0))
            )
        )
    )
    br_series = (zeta / (2.0 * d * (1.0 - m))) * (16.0 * a * a * r / (d2 * d2)) * g_over_m2_series
    b_r = np.where(small, br_series, br_direct)
    b_r = np.where(r == 0.0, 0.0, b_r)

    # B_z is completely nonsingular everywhere including r == 0
    num_e = a * a - r * r - zeta * zeta - delta2
    b_z = (k_val + (num_e / om_m_num) * e_val) / d

    return psi, b_r, b_z


def magnetic_nozzle_flux_and_field(
    r_m: np.ndarray,
    z_m: np.ndarray,
    spec: MagneticNozzleFieldSpec | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact divergence-free ``(psi, B_r, B_z)`` on arbitrary ``(r_m, z_m)``.

    Normalized so ``B_z(0, 0) == spec.b0_t`` exactly.
    Returns ``(psi_wb_per_2pi, b_r_t, b_z_t)`` as contiguous float64 arrays.
    """
    s = spec if spec is not None else MagneticNozzleFieldSpec()
    r = np.asarray(r_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    r, z = np.broadcast_arrays(r, z)

    if s.n_turns == 1 or s.solenoid_length_m == 0.0:
        z_loops = np.array([s.z_coil_m], dtype=np.float64)
    else:
        z_loops = np.linspace(
            s.z_coil_m - 0.5 * s.solenoid_length_m,
            s.z_coil_m + 0.5 * s.solenoid_length_m,
            s.n_turns,
            dtype=np.float64,
        )

    psi_sum = np.zeros_like(r, dtype=np.float64)
    br_sum = np.zeros_like(r, dtype=np.float64)
    bz_sum = np.zeros_like(r, dtype=np.float64)
    bz0_sum = 0.0

    r0 = np.array(0.0, dtype=np.float64)
    z0 = np.array(0.0, dtype=np.float64)
    for zc in z_loops:
        p_k, br_k, bz_k = _single_loop_unit_flux_and_field(
            r, z, s.r_coil_m, float(zc), s.coil_core_radius_m
        )
        psi_sum += p_k
        br_sum += br_k
        bz_sum += bz_k
        _, _, bz0_k = _single_loop_unit_flux_and_field(
            r0, z0, s.r_coil_m, float(zc), s.coil_core_radius_m
        )
        bz0_sum += float(bz0_k)

    scale = s.b0_t / bz0_sum
    psi = np.ascontiguousarray(scale * psi_sum, dtype=np.float64)
    b_r = np.ascontiguousarray(np.where(r == 0.0, 0.0, scale * br_sum), dtype=np.float64)
    b_z = np.ascontiguousarray(scale * bz_sum, dtype=np.float64)
    return psi, b_r, b_z


def verify_magnetic_divergence_free(
    r_m: np.ndarray,
    z_m: np.ndarray,
    psi: np.ndarray,
    b_r_t: np.ndarray,
    b_z_t: np.ndarray,
    *,
    spec: MagneticNozzleFieldSpec | None = None,
) -> dict[str, float]:
    """Verify exact ``div(B) == 0`` via discrete Stokes flux conservation and analytic check."""
    r = np.asarray(r_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    dr = float(r[1] - r[0])
    dz = float(z[1] - z[0])

    # 1. Exact cell-integrated Stokes flux conservation from psi:
    #    Phi_r = -2 pi d_z(psi),  Phi_z = +2 pi d_r(psi)
    #    Net flux out of every cell (i, j) vanishes identically to IEEE roundoff (< 1e-15).
    phi_r_edge = -2.0 * pi * (psi[:, 1:] - psi[:, :-1])
    phi_z_edge = 2.0 * pi * (psi[1:, :] - psi[:-1, :])
    cell_net_flux = (phi_r_edge[1:, :] - phi_r_edge[:-1, :]) + (
        phi_z_edge[:, 1:] - phi_z_edge[:, :-1]
    )
    flux_scale = max(
        float(np.max(np.abs(phi_r_edge))),
        float(np.max(np.abs(phi_z_edge))),
        1.0e-30,
    )
    max_stokes_rel = float(np.max(np.abs(cell_net_flux))) / flux_scale

    # 2. Second-order cell-centered FD div(B) = (1/r) d(r B_r)/dr + dB_z/dz
    r_col = r[:, None]
    r_br = r_col * b_r_t
    r_br_lo = 0.5 * (r_br[:-1, :-1] + r_br[:-1, 1:])
    r_br_hi = 0.5 * (r_br[1:, :-1] + r_br[1:, 1:])
    r_mid = 0.5 * (r[:-1] + r[1:])[:, None]
    d_rbr_dr = (r_br_hi - r_br_lo) / (dr * r_mid)

    bz_lo = 0.5 * (b_z_t[:-1, :-1] + b_z_t[1:, :-1])
    bz_hi = 0.5 * (b_z_t[:-1, 1:] + b_z_t[1:, 1:])
    dbz_dz = (bz_hi - bz_lo) / dz

    div_b_fd = d_rbr_dr + dbz_dz
    b_scale = max(float(np.max(np.hypot(b_r_t, b_z_t))) / min(dr, dz), 1.0e-30)

    out: dict[str, float] = {
        "max_stokes_flux_abs_wb": float(np.max(np.abs(cell_net_flux))),
        "max_stokes_flux_rel": max_stokes_rel,
        "max_fd_div_b_t_per_m": float(np.max(np.abs(div_b_fd))),
        "max_fd_div_b_rel": float(np.max(np.abs(div_b_fd))) / b_scale,
        "axis_max_abs_br_t": float(np.max(np.abs(b_r_t[0, :]))),
        "b0_throat_t": float(b_z_t[0, 0]),
        "b_exit_axis_t": float(b_z_t[0, -1]),
        "axial_decay_factor": float(b_z_t[0, 0] / max(abs(float(b_z_t[0, -1])), 1.0e-30)),
    }

    # 3. Optional high-order point-wise continuum div(B) check via tiny step h = 1e-6 m
    if spec is not None:
        h = 1.0e-6
        rr, zz = np.meshgrid(r[1:-1], z[1:-1], indexing="ij")
        _, br_rp, _ = magnetic_nozzle_flux_and_field(rr + h, zz, spec)
        _, br_rm, _ = magnetic_nozzle_flux_and_field(rr - h, zz, spec)
        _, _, bz_zp = magnetic_nozzle_flux_and_field(rr, zz + h, spec)
        _, _, bz_zm = magnetic_nozzle_flux_and_field(rr, zz - h, spec)
        div_cont = ((rr + h) * br_rp - (rr - h) * br_rm) / (2.0 * h * rr) + (
            bz_zp - bz_zm
        ) / (2.0 * h)
        b_ref = max(spec.b0_t / spec.r_coil_m, 1.0e-30)
        out["max_continuum_div_b_rel"] = float(np.max(np.abs(div_cont))) / b_ref

    return out


# =============================================================================
# Configuration & Result Dataclasses
# =============================================================================


@dataclass(frozen=True, slots=True)
class MagneticNozzleConfig:
    """Typed, validated configuration for Benchmark M1 (2D-rz Magnetic Nozzle PIC)."""

    nr: int = 64
    nz: int = 128
    r_max_m: float = 0.08
    l_z_m: float = 0.16
    r_throat_m: float = 0.015
    r_coil_m: float = 0.030
    z_coil_m: float = 0.0
    coil_core_radius_m: float = 0.005
    solenoid_length_m: float = 0.0
    n_turns: int = 1
    b0_t: float = 0.030
    te0_ev: float = 15.0
    ti0_ev: float = 0.2
    n0_m3: float = 1.0e16
    throat_radial_alpha: float = 0.7
    propellant: Literal["Ar", "Xe"] = "Ar"
    ion_mass_kg: float | None = None
    dt_s: float = 80.0e-12
    ppc_throat: int = 32
    scheme: Literal["ecsim", "explicit_cic"] = "ecsim"
    ecsim_theta: float = 1.0
    ecsim_pcg_iters: int = 14
    prefill_plume: bool = False
    capacity_factor: float = 6.0
    compact_interval: int = 512
    use_cuda_graph: bool = True
    seed: int = 2010
    device: str = "auto"

    def __post_init__(self) -> None:
        _int_min("nr", self.nr, 8)
        _int_min("nz", self.nz, 16)
        r_max = _positive_real("r_max_m", self.r_max_m)
        _positive_real("l_z_m", self.l_z_m)
        r_throat = _positive_real("r_throat_m", self.r_throat_m)
        if not r_throat < r_max:
            raise PIC2DValidationError("r_throat_m must be strictly less than r_max_m")
        _positive_real("r_coil_m", self.r_coil_m)
        _finite_real("z_coil_m", self.z_coil_m)
        _positive_real("coil_core_radius_m", self.coil_core_radius_m)
        _nonnegative_real("solenoid_length_m", self.solenoid_length_m)
        _int_min("n_turns", self.n_turns, 1)
        _positive_real("b0_t", self.b0_t)
        _positive_real("te0_ev", self.te0_ev)
        _positive_real("ti0_ev", self.ti0_ev)
        _positive_real("n0_m3", self.n0_m3)
        alpha = _finite_real("throat_radial_alpha", self.throat_radial_alpha)
        if not (0.0 <= alpha < 1.0):
            raise PIC2DValidationError("throat_radial_alpha must lie in [0, 1)")
        if self.propellant not in ("Ar", "Xe"):
            raise PIC2DValidationError(f"unsupported propellant {self.propellant!r}; expected 'Ar' or 'Xe'")
        if self.ion_mass_kg is not None:
            _positive_real("ion_mass_kg", self.ion_mass_kg)
        _positive_real("dt_s", self.dt_s)
        _int_min("ppc_throat", self.ppc_throat, 1)
        if self.scheme not in ("ecsim", "explicit_cic"):
            raise PIC2DValidationError(f"unsupported scheme {self.scheme!r}")
        theta = _finite_real("ecsim_theta", self.ecsim_theta)
        if not (0.0 <= theta <= 2.0):
            raise PIC2DValidationError("ecsim_theta must lie in [0, 2]")
        _int_min("ecsim_pcg_iters", self.ecsim_pcg_iters, 1)
        cap = _positive_real("capacity_factor", self.capacity_factor)
        if cap < 1.5:
            raise PIC2DValidationError("capacity_factor must be >= 1.5")
        _int_min("compact_interval", self.compact_interval, 1)
        _int_min("seed", self.seed, 0)

    @property
    def dr_m(self) -> float:
        return self.r_max_m / float(self.nr)

    @property
    def dz_m(self) -> float:
        return self.l_z_m / float(self.nz)

    @property
    def effective_ion_mass_kg(self) -> float:
        if self.ion_mass_kg is not None:
            return float(self.ion_mass_kg)
        return ARGON_MASS_KG if self.propellant == "Ar" else XENON_MASS_KG

    @property
    def bohm_speed_m_per_s(self) -> float:
        return sqrt(EV_J * self.te0_ev / self.effective_ion_mass_kg)

    @property
    def electron_thermal_speed_m_per_s(self) -> float:
        return sqrt(EV_J * self.te0_ev / ELECTRON_MASS_KG)

    @property
    def ion_thermal_speed_m_per_s(self) -> float:
        return sqrt(EV_J * self.ti0_ev / self.effective_ion_mass_kg)

    @property
    def field_spec(self) -> MagneticNozzleFieldSpec:
        return MagneticNozzleFieldSpec(
            b0_t=self.b0_t,
            r_coil_m=self.r_coil_m,
            z_coil_m=self.z_coil_m,
            coil_core_radius_m=self.coil_core_radius_m,
            solenoid_length_m=self.solenoid_length_m,
            n_turns=self.n_turns,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dr_m"] = self.dr_m
        d["dz_m"] = self.dz_m
        d["effective_ion_mass_kg"] = self.effective_ion_mass_kg
        d["bohm_speed_m_per_s"] = self.bohm_speed_m_per_s
        return d


@dataclass(slots=True)
class MagneticNozzleResult:
    """Comprehensive 2D fields, centerline diagnostics, thrust & detachment telemetry."""

    config: MagneticNozzleConfig
    device: str
    total_steps: int
    duration_s: float
    elapsed_s: float
    r_m: np.ndarray
    z_m: np.ndarray
    # Full 2D (nr+1, nz+1) steady-state averaged fields
    phi_v: np.ndarray
    n_e_m3: np.ndarray
    n_i_m3: np.ndarray
    t_e_ev: np.ndarray
    t_e_perp_ev: np.ndarray
    t_e_par_ev: np.ndarray
    v_iz_kms: np.ndarray
    v_ir_kms: np.ndarray
    j_theta_a_m2: np.ndarray
    b_r_t: np.ndarray
    b_z_t: np.ndarray
    psi: np.ndarray
    # 1D centerline profiles (length nz+1)
    centerline: dict[str, np.ndarray]
    # Scalar summaries, Ahedo & Merino / Takahashi diagnostics, & performance
    summary: dict[str, Any]
    magnetic_divergence: dict[str, float]
    history: dict[str, np.ndarray]
    performance: dict[str, Any]


# =============================================================================
# NVIDIA Warp Kernels (Identical CUDA + CPU Execution)
# =============================================================================

if wp is not None:
    F64 = wp.float64
    I64 = wp.int64
    I32 = wp.int32

    @wp.func
    def _hash_u32(x: wp.uint32) -> wp.uint32:
        h = x ^ wp.uint32(0x9E3779B9)
        h = (h ^ (h >> wp.uint32(16))) * wp.uint32(0x85EBCA6B)
        h = (h ^ (h >> wp.uint32(13))) * wp.uint32(0xC2B2AE35)
        return h ^ (h >> wp.uint32(16))

    @wp.func
    def _rand_uniform(seed: int, step: int, idx: int, stream: int) -> F64:
        k = (
            wp.uint32(seed) * wp.uint32(747796405)
            ^ wp.uint32(step) * wp.uint32(2891336453)
            ^ wp.uint32(idx) * wp.uint32(277803737)
            ^ wp.uint32(stream) * wp.uint32(1597334677)
        )
        h = _hash_u32(k)
        # Map uint32 -> strictly open interval (0, 1) to guarantee safe log(u)
        return (F64(h) + F64(0.5)) * F64(2.3283064365386963e-10)

    @wp.func
    def _deposit_cic_rz_fp(
        r: F64,
        z: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        fp_grid: wp.array(dtype=I64),
    ):
        """Exact int64 fixed-point bilinear CIC deposition onto (nr+1, nz+1)."""
        fr = r * inv_dr
        fz = z * inv_dz
        ir = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        iz = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        sr = wp.clamp(fr - F64(ir), F64(0.0), F64(1.0))
        sz = wp.clamp(fz - F64(iz), F64(0.0), F64(1.0))

        om_r = F64(1.0) - sr
        om_z = F64(1.0) - sz
        fp_scale = F64(1099511627776.0)
        fp_one = I64(1099511627776)
        q00 = I64(wp.rint(om_r * om_z * fp_scale))
        q10 = I64(wp.rint(sr * om_z * fp_scale))
        q01 = I64(wp.rint(om_r * sz * fp_scale))
        q11 = fp_one - q00 - q10 - q01

        stride = nz + 1
        row0 = ir * stride
        row1 = row0 + stride
        if q00 != I64(0):
            wp.atomic_add(fp_grid, row0 + iz, q00)
        if q10 != I64(0):
            wp.atomic_add(fp_grid, row1 + iz, q10)
        if q01 != I64(0):
            wp.atomic_add(fp_grid, row0 + iz + 1, q01)
        if q11 != I64(0):
            wp.atomic_add(fp_grid, row1 + iz + 1, q11)

    @wp.func
    def _gather_b_rz(
        r: F64,
        z: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        br_grid: wp.array(dtype=F64),
        bz_grid: wp.array(dtype=F64),
    ) -> wp.vec2d:
        fr = r * inv_dr
        fz = z * inv_dz
        ir = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        iz = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        sr = wp.clamp(fr - F64(ir), F64(0.0), F64(1.0))
        sz = wp.clamp(fz - F64(iz), F64(0.0), F64(1.0))
        om_r = F64(1.0) - sr
        om_z = F64(1.0) - sz
        w00 = om_r * om_z
        w10 = sr * om_z
        w01 = om_r * sz
        w11 = sr * sz
        stride = nz + 1
        row0 = ir * stride
        row1 = row0 + stride
        br = (
            w00 * br_grid[row0 + iz]
            + w10 * br_grid[row1 + iz]
            + w01 * br_grid[row0 + iz + 1]
            + w11 * br_grid[row1 + iz + 1]
        )
        bz = (
            w00 * bz_grid[row0 + iz]
            + w10 * bz_grid[row1 + iz]
            + w01 * bz_grid[row0 + iz + 1]
            + w11 * bz_grid[row1 + iz + 1]
        )
        return wp.vec2d(br, bz)

    @wp.func
    def _gather_e_lewis_rz(
        r: F64,
        z: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        phi_grid: wp.array(dtype=F64),
    ) -> wp.vec2d:
        """Lewis (1970) energy-conserving staggered edge-field gather: exact -grad(phi_h)."""
        fr = r * inv_dr
        fz = z * inv_dz
        ir = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        iz = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        sr = wp.clamp(fr - F64(ir), F64(0.0), F64(1.0))
        sz = wp.clamp(fz - F64(iz), F64(0.0), F64(1.0))
        stride = nz + 1
        row0 = ir * stride
        row1 = row0 + stride
        p00 = phi_grid[row0 + iz]
        p10 = phi_grid[row1 + iz]
        p01 = phi_grid[row0 + iz + 1]
        p11 = phi_grid[row1 + iz + 1]
        er = -((F64(1.0) - sz) * (p10 - p00) + sz * (p11 - p01)) * inv_dr
        ez = -((F64(1.0) - sr) * (p01 - p00) + sr * (p11 - p10)) * inv_dz
        return wp.vec2d(er, ez)

    @wp.func
    def _boris_cyl_step(
        r: F64,
        z: F64,
        vr: F64,
        vt: F64,
        vz: F64,
        er: F64,
        ez: F64,
        br: F64,
        bz: F64,
        half_qm_dt: F64,
        dt: F64,
    ) -> tuple[F64, F64, F64, F64, F64]:
        """Exact 3D Boris velocity push + 3D Cartesian move + cylindrical projection.

        Conserves ``|v|^2`` to machine precision under pure ``B`` and preserves
        centrifugal/Coriolis acceleration, canonical angular momentum ``P_theta``,
        and adiabatic magnetic moment ``mu = m v_perp^2 / (2 B)``.
        """
        vxm = vr + half_qm_dt * er
        vym = vt
        vzm = vz + half_qm_dt * ez

        tr = half_qm_dt * br
        tz = half_qm_dt * bz
        inv_t2 = F64(2.0) / (F64(1.0) + tr * tr + tz * tz)
        sr = tr * inv_t2
        sz = tz * inv_t2

        # v' = v- + v- x (tr, 0, tz)
        vxp = vxm + vym * tz
        vyp = vym + vzm * tr - vxm * tz
        vzp = vzm - vym * tr

        # v+ = v- + v' x (sr, 0, sz)
        vx_plus = vxm + vyp * sz
        vy_plus = vym + vzp * sr - vxp * sz
        vz_plus = vzm - vyp * sr

        vx1 = vx_plus + half_qm_dt * er
        vy1 = vy_plus
        vz1 = vz_plus + half_qm_dt * ez

        # 3D Cartesian move from (r, 0, z), then exact cylindrical projection
        x1 = r + vx1 * dt
        y1 = vy1 * dt
        z1 = z + vz1 * dt
        r1 = wp.sqrt(x1 * x1 + y1 * y1)
        if r1 > F64(0.0):
            inv_r1 = F64(1.0) / r1
            ca = x1 * inv_r1
            sa = y1 * inv_r1
            vr1 = vx1 * ca + vy1 * sa
            vt1 = -vx1 * sa + vy1 * ca
        else:
            vr1 = wp.abs(vx1)
            vt1 = F64(0.0)
        return r1, z1, vr1, vt1, vz1

    # ----------------------------------------------------------------- Poisson / PCG Kernels

    @wp.kernel
    def _assemble_fvm_system_kernel(
        ne_fp: wp.array(dtype=I64),
        ni_fp: wp.array(dtype=I64),
        ne_pred_fp: wp.array(dtype=I64),
        ni_pred_fp: wp.array(dtype=I64),
        br_grid: wp.array(dtype=F64),
        bz_grid: wp.array(dtype=F64),
        vol_cic_inv: wp.array(dtype=F64),
        vol_geom: wp.array(dtype=F64),
        rhs_out: wp.array(dtype=F64),
        eps_r_node: wp.array(dtype=F64),
        eps_z_node: wp.array(dtype=F64),
        nr: int,
        nz: int,
        wp_weight: F64,
        e_over_eps0: F64,
        chi_e_coeff: F64,
        chi_i_coeff: F64,
        half_qm_e_dt: F64,
        half_qm_i_dt: F64,
        use_ecsim: int,
    ):
        """Assemble normalized FVM RHS ``(rho / eps0) * V_geom`` and magnetized ECsim permittivities."""
        tid = wp.tid()
        stride = nz + 1
        i = tid // stride
        j = tid - i * stride
        fp_inv = F64(1.0 / 1099511627776.0)
        inv_v = vol_cic_inv[tid]

        if use_ecsim != 0:
            ne_src = F64(ne_pred_fp[tid]) * fp_inv * wp_weight * inv_v
            ni_src = F64(ni_pred_fp[tid]) * fp_inv * wp_weight * inv_v
            ne_cur = F64(ne_fp[tid]) * fp_inv * wp_weight * inv_v
            ni_cur = F64(ni_fp[tid]) * fp_inv * wp_weight * inv_v
            br = br_grid[tid]
            bz = bz_grid[tid]
            ter = half_qm_e_dt * br
            tez = half_qm_e_dt * bz
            inv_e = F64(1.0) / (F64(1.0) + ter * ter + tez * tez)
            tir = half_qm_i_dt * br
            tiz = half_qm_i_dt * bz
            inv_i = F64(1.0) / (F64(1.0) + tir * tir + tiz * tiz)
            chi_rr = (
                chi_e_coeff * ne_cur * (F64(1.0) + ter * ter) * inv_e
                + chi_i_coeff * ni_cur * (F64(1.0) + tir * tir) * inv_i
            )
            chi_zz = (
                chi_e_coeff * ne_cur * (F64(1.0) + tez * tez) * inv_e
                + chi_i_coeff * ni_cur * (F64(1.0) + tiz * tiz) * inv_i
            )
            eps_r_node[tid] = F64(1.0) + chi_rr
            eps_z_node[tid] = F64(1.0) + chi_zz
        else:
            ne_src = F64(ne_fp[tid]) * fp_inv * wp_weight * inv_v
            ni_src = F64(ni_fp[tid]) * fp_inv * wp_weight * inv_v
            eps_r_node[tid] = F64(1.0)
            eps_z_node[tid] = F64(1.0)

        if i < nr and j < nz:
            rhs_out[i * nz + j] = (ni_src - ne_src) * e_over_eps0 * vol_geom[tid]

    @wp.kernel
    def _compute_eps_z_bar_kernel(
        eps_r_node: wp.array(dtype=F64),
        eps_z_node: wp.array(dtype=F64),
        eps_r_bar: wp.array(dtype=F64),
        eps_z_bar: wp.array(dtype=F64),
        nr: int,
        nz: int,
    ):
        """Compute radially averaged ``(eps_r_bar[j], eps_z_bar[j+1/2])`` for separable preconditioner."""
        j = wp.tid()
        stride = nz + 1
        er_min = F64(1.0e300)
        er_max = F64(0.0)
        ez_min = F64(1.0e300)
        ez_max = F64(0.0)
        for i in range(nr):
            idx0 = i * stride + j
            idx1 = (i + 1) * stride + j
            er_f = F64(0.5) * (eps_r_node[idx0] + eps_r_node[idx1])
            ez_f = F64(0.5) * (eps_z_node[idx0] + eps_z_node[idx0 + 1])
            er_min = wp.min(er_min, er_f)
            er_max = wp.max(er_max, er_f)
            ez_min = wp.min(ez_min, ez_f)
            ez_max = wp.max(ez_max, ez_f)
        # Geometric mean centers condition number of P^-1 A around 1.0
        eps_r_bar[j] = wp.sqrt(er_min * er_max)
        eps_z_bar[j] = wp.sqrt(ez_min * ez_max)

    @wp.kernel
    def _apply_axisym_fvm_kernel(
        x_in: wp.array(dtype=F64),
        eps_r_node: wp.array(dtype=F64),
        eps_z_node: wp.array(dtype=F64),
        a_area: wp.array(dtype=F64),
        g_r: wp.array(dtype=F64),
        h_z: wp.array(dtype=F64),
        inv_dz: F64,
        nr: int,
        nz: int,
        y_out: wp.array(dtype=F64),
    ):
        """Exact symmetric 5-point axisymmetric FVM matvec ``y = A(eps_r, eps_z) x``."""
        tid = wp.tid()
        i = tid // nz
        j = tid - i * nz
        stride = nz + 1
        n_idx = i * stride + j
        xc = x_in[tid]
        hj = h_z[j]
        ai = a_area[i]

        # +r face (always present; i+1 == nr is grounded Dirichlet phi = 0)
        er_p = F64(0.5) * (eps_r_node[n_idx] + eps_r_node[n_idx + stride])
        c_rp = hj * g_r[i] * er_p
        acc = c_rp * xc
        if i + 1 < nr:
            acc = acc - c_rp * x_in[tid + nz]

        # -r face (i > 0)
        if i > 0:
            er_m = F64(0.5) * (eps_r_node[n_idx - stride] + eps_r_node[n_idx])
            c_rm = hj * g_r[i - 1] * er_m
            acc = acc + c_rm * (xc - x_in[tid - nz])

        # +z face (always present; j+1 == nz is grounded Dirichlet phi = 0)
        ez_p = F64(0.5) * (eps_z_node[n_idx] + eps_z_node[n_idx + 1])
        c_zp = ai * inv_dz * ez_p
        acc = acc + c_zp * xc
        if j + 1 < nz:
            acc = acc - c_zp * x_in[tid + 1]

        # -z face (j > 0; j == 0 is Neumann d(phi)/dz = 0)
        if j > 0:
            ez_m = F64(0.5) * (eps_z_node[n_idx - 1] + eps_z_node[n_idx])
            c_zm = ai * inv_dz * ez_m
            acc = acc + c_zm * (xc - x_in[tid - 1])

        y_out[tid] = acc

    @wp.kernel
    def _radial_transform_kernel(
        mat: wp.array(dtype=F64),
        x_in: wp.array(dtype=F64),
        y_out: wp.array(dtype=F64),
        nr: int,
        nz: int,
    ):
        """Dense ``(nr x nr)`` radial eigenmode transform across all axial columns ``j``."""
        tid = wp.tid()
        k = tid // nz
        j = tid - k * nz
        row_off = k * nr
        acc = F64(0.0)
        for i in range(nr):
            acc = acc + mat[row_off + i] * x_in[i * nz + j]
        y_out[tid] = acc

    @wp.kernel
    def _thomas_var_z_kernel(
        rhs_mode: wp.array(dtype=F64),
        lam_r: wp.array(dtype=F64),
        h_z: wp.array(dtype=F64),
        eps_r_bar: wp.array(dtype=F64),
        eps_z_bar: wp.array(dtype=F64),
        work_cprime: wp.array(dtype=F64),
        inv_dz: F64,
        nz: int,
    ):
        """Batched variable-coefficient Thomas tridiagonal solve in ``z`` for each radial mode ``k``."""
        k = wp.tid()
        lk = lam_r[k]
        base = k * nz

        # j = 0 (Neumann at z = 0)
        ez_p = eps_z_bar[0] * inv_dz
        b0 = ez_p + lk * h_z[0] * eps_r_bar[0]
        c0 = -ez_p
        inv_d = F64(1.0) / b0
        work_cprime[base] = c0 * inv_d
        prev = rhs_mode[base] * inv_d
        rhs_mode[base] = prev

        # Forward elimination j = 1 .. nz - 1
        for j in range(1, nz):
            idx = base + j
            ez_m = eps_z_bar[j - 1] * inv_dz
            ez_p = eps_z_bar[j] * inv_dz
            aj = -ez_m
            bj = ez_m + ez_p + lk * h_z[j] * eps_r_bar[j]
            cj = -ez_p
            inv_d = F64(1.0) / (bj - aj * work_cprime[idx - 1])
            work_cprime[idx] = cj * inv_d
            prev = (rhs_mode[idx] - aj * prev) * inv_d
            rhs_mode[idx] = prev

        # Back substitution
        nxt = prev
        for step in range(1, nz):
            j = nz - 1 - step
            idx = base + j
            nxt = rhs_mode[idx] - work_cprime[idx] * nxt
            rhs_mode[idx] = nxt

    @wp.kernel
    def _pcg_init_residual_kernel(
        rhs: wp.array(dtype=F64),
        ax: wp.array(dtype=F64),
        r_vec: wp.array(dtype=F64),
        n_unk: int,
    ):
        tid = wp.tid()
        if tid < n_unk:
            r_vec[tid] = rhs[tid] - ax[tid]

    @wp.kernel
    def _pcg_copy_p_and_col_dot_kernel(
        r_vec: wp.array(dtype=F64),
        z_vec: wp.array(dtype=F64),
        p_vec: wp.array(dtype=F64),
        col_sums: wp.array(dtype=F64),
        nr: int,
        nz: int,
    ):
        """Copy ``p = z`` and compute per-column ``r . z`` with zero FP64 atomics."""
        j = wp.tid()
        acc = F64(0.0)
        for i in range(nr):
            idx = i * nz + j
            zv = z_vec[idx]
            p_vec[idx] = zv
            acc = acc + r_vec[idx] * zv
        col_sums[j] = acc

    @wp.kernel
    def _pcg_finalize_init_rz_kernel(
        col_sums: wp.array(dtype=F64),
        scalars: wp.array(dtype=F64),
        nz: int,
    ):
        acc = F64(0.0)
        for j in range(nz):
            acc = acc + col_sums[j]
        scalars[0] = acc

    @wp.kernel
    def _pcg_dot_col_kernel(
        a_vec: wp.array(dtype=F64),
        b_vec: wp.array(dtype=F64),
        col_sums: wp.array(dtype=F64),
        nr: int,
        nz: int,
    ):
        """Deterministic zero-atomic per-column dot product ``sum_i a[i, j] * b[i, j]``."""
        j = wp.tid()
        acc = F64(0.0)
        for i in range(nr):
            idx = i * nz + j
            acc = acc + a_vec[idx] * b_vec[idx]
        col_sums[j] = acc

    @wp.kernel
    def _pcg_update_xr_from_cols_kernel(
        x_vec: wp.array(dtype=F64),
        r_vec: wp.array(dtype=F64),
        p_vec: wp.array(dtype=F64),
        ap_vec: wp.array(dtype=F64),
        col_sums: wp.array(dtype=F64),
        scalars: wp.array(dtype=F64),
        in_slot: int,
        nz: int,
        n_unk: int,
    ):
        """Full-SM parallel ``x += alpha p, r -= alpha Ap`` reading L1-cached col_sums."""
        tid = wp.tid()
        if tid < n_unk:
            pap = F64(0.0)
            for jj in range(nz):
                pap = pap + col_sums[jj]
            rz = scalars[in_slot]
            alpha = F64(0.0)
            if pap > F64(1.0e-300):
                alpha = rz / pap
            x_vec[tid] = x_vec[tid] + alpha * p_vec[tid]
            r_vec[tid] = r_vec[tid] - alpha * ap_vec[tid]

    @wp.kernel
    def _pcg_update_p_from_cols_kernel(
        z_vec: wp.array(dtype=F64),
        p_vec: wp.array(dtype=F64),
        col_sums: wp.array(dtype=F64),
        scalars: wp.array(dtype=F64),
        in_slot: int,
        out_slot: int,
        nz: int,
        n_unk: int,
    ):
        """Race-free full-SM parallel ``p = z + beta p`` with ping-pong scalar slots."""
        tid = wp.tid()
        if tid < n_unk:
            rz_new = F64(0.0)
            for jj in range(nz):
                rz_new = rz_new + col_sums[jj]
            rz_old = scalars[in_slot]
            beta = F64(0.0)
            if rz_old > F64(1.0e-300):
                beta = rz_new / rz_old
            p_vec[tid] = z_vec[tid] + beta * p_vec[tid]
            if tid == 0:
                scalars[out_slot] = rz_new

    @wp.kernel
    def _scatter_phi_full_kernel(
        x_unk: wp.array(dtype=F64),
        phi_full: wp.array(dtype=F64),
        nr: int,
        nz: int,
    ):
        """Copy unknown vector ``(nr, nz)`` into full ``(nr+1, nz+1)`` with grounded outer/exit walls."""
        tid = wp.tid()
        stride = nz + 1
        i = tid // stride
        j = tid - i * stride
        if i < nr and j < nz:
            phi_full[tid] = x_unk[i * nz + j]
        else:
            phi_full[tid] = F64(0.0)

    @wp.kernel
    def _gather_phi_unk_kernel(
        phi_full: wp.array(dtype=F64),
        x_unk: wp.array(dtype=F64),
        nr: int,
        nz: int,
    ):
        tid = wp.tid()
        i = tid // nz
        j = tid - i * nz
        x_unk[tid] = phi_full[i * (nz + 1) + j]

    # ----------------------------------------------------------------- PIC Step Kernels

    @wp.kernel
    def _zero_fp_pair_kernel(a: wp.array(dtype=I64), b: wp.array(dtype=I64)):
        tid = wp.tid()
        a[tid] = I64(0)
        b[tid] = I64(0)

    @wp.kernel
    def _deposit_current_species_kernel(
        pr: wp.array(dtype=F64),
        pz: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        tail_slot: int,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        fp_grid: wp.array(dtype=I64),
    ):
        p = wp.tid()
        if p >= state_i32[tail_slot]:
            return
        r = pr[p]
        if r < F64(0.0):
            return
        _deposit_cic_rz_fp(r, pz[p], inv_dr, inv_dz, nr, nz, fp_grid)

    @wp.kernel
    def _predict_free_deposit_kernel(
        pr: wp.array(dtype=F64),
        pz: wp.array(dtype=F64),
        pvr: wp.array(dtype=F64),
        pvt: wp.array(dtype=F64),
        pvz: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        tail_slot: int,
        br_grid: wp.array(dtype=F64),
        bz_grid: wp.array(dtype=F64),
        r_max: F64,
        l_z: F64,
        r_throat: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        half_qm_dt: F64,
        dt: F64,
        is_electron: int,
        fp_pred_grid: wp.array(dtype=I64),
    ):
        """Zero-E magnetic-Boris free-streaming prediction and fixed-point CIC deposition."""
        p = wp.tid()
        if p >= state_i32[tail_slot]:
            return
        r = pr[p]
        if r < F64(0.0):
            return
        z = pz[p]
        b = _gather_b_rz(r, z, inv_dr, inv_dz, nr, nz, br_grid, bz_grid)
        r1, z1, _vr1, _vt1, _vz1 = _boris_cyl_step(
            r, z, pvr[p], pvt[p], pvz[p], F64(0.0), F64(0.0), b[0], b[1], half_qm_dt, dt
        )
        # Reflect predicted electrons at insulating upstream plane z = 0; clamp open exits
        if z1 < F64(0.0):
            if is_electron != 0:
                z1 = -z1
            else:
                z1 = F64(0.0)
        z1 = wp.min(z1, l_z)
        r1 = wp.min(r1, r_max)
        _deposit_cic_rz_fp(r1, z1, inv_dr, inv_dz, nr, nz, fp_pred_grid)

    @wp.kernel
    def _push_deposit_electrons_kernel(
        pr: wp.array(dtype=F64),
        pz: wp.array(dtype=F64),
        pvr: wp.array(dtype=F64),
        pvt: wp.array(dtype=F64),
        pvz: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        phi_grid: wp.array(dtype=F64),
        br_grid: wp.array(dtype=F64),
        bz_grid: wp.array(dtype=F64),
        ne_fp: wp.array(dtype=I64),
        counters_i32: wp.array(dtype=I32),
        r_max: F64,
        l_z: F64,
        r_throat: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        half_qm_e_dt: F64,
        dt: F64,
        v_th_e: F64,
        dz_m: F64,
        seed: int,
    ):
        """3D cylindrical Boris push for magnetized electrons + floating-throat re-thermalization."""
        p = wp.tid()
        if p >= state_i32[1]:
            return
        r = pr[p]
        if r < F64(0.0):
            return
        z = pz[p]
        e = _gather_e_lewis_rz(r, z, inv_dr, inv_dz, nr, nz, phi_grid)
        b = _gather_b_rz(r, z, inv_dr, inv_dz, nr, nz, br_grid, bz_grid)
        r1, z1, vr1, vt1, vz1 = _boris_cyl_step(
            r, z, pvr[p], pvt[p], pvz[p], e[0], e[1], b[0], b[1], half_qm_e_dt, dt
        )

        # Open downstream / radial vacuum boundaries: absorb & record escaping current
        if r1 >= r_max or z1 >= l_z:
            pr[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 0, 1)  # n_e_out
            return

        # Upstream boundary z < 0: floating-throat thermal reservoir re-injection for r <= R_0,
        # and zero-current specular reflection on the insulating upstream faceplate (r > R_0)
        # so zero spurious DC electron current leaks through the upstream dielectric plane.
        if z1 < F64(0.0):
            if r1 <= r_throat:
                step = state_i32[0]
                u1 = _rand_uniform(seed, step, p, 1)
                u2 = _rand_uniform(seed, step, p, 2)
                u3 = _rand_uniform(seed, step, p, 3)
                u4 = _rand_uniform(seed, step, p, 4)
                # Flux-weighted forward half-Maxwellian vz (Rayleigh) + isotropic (vr, vt)
                vz_new = v_th_e * wp.sqrt(F64(-2.0) * wp.log(u1))
                amp = v_th_e * wp.sqrt(F64(-2.0) * wp.log(u2))
                ang = F64(6.283185307179586) * u3
                vr_new = amp * wp.cos(ang)
                vt_new = amp * wp.sin(ang)
                z_new = wp.min(u4 * vz_new * dt, F64(0.9) * dz_m)
                r1 = wp.clamp(r1, F64(0.0), r_throat * F64(0.999999))
                pr[p] = r1
                pz[p] = z_new
                pvr[p] = vr_new
                pvt[p] = vt_new
                pvz[p] = vz_new
                wp.atomic_add(counters_i32, 2, 1)  # n_e_reflected
                _deposit_cic_rz_fp(r1, z_new, inv_dr, inv_dz, nr, nz, ne_fp)
                return
            z_ref = wp.min(-z1, F64(0.9) * dz_m)
            pr[p] = r1
            pz[p] = z_ref
            pvr[p] = vr1
            pvt[p] = vt1
            pvz[p] = wp.abs(vz1)
            wp.atomic_add(counters_i32, 3, 1)  # n_e_backwall_reflected
            _deposit_cic_rz_fp(r1, z_ref, inv_dr, inv_dz, nr, nz, ne_fp)
            return

        pr[p] = r1
        pz[p] = z1
        pvr[p] = vr1
        pvt[p] = vt1
        pvz[p] = vz1
        _deposit_cic_rz_fp(r1, z1, inv_dr, inv_dz, nr, nz, ne_fp)

    @wp.kernel
    def _push_deposit_ions_kernel(
        pr: wp.array(dtype=F64),
        pz: wp.array(dtype=F64),
        pvr: wp.array(dtype=F64),
        pvt: wp.array(dtype=F64),
        pvz: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        phi_grid: wp.array(dtype=F64),
        br_grid: wp.array(dtype=F64),
        bz_grid: wp.array(dtype=F64),
        ni_fp: wp.array(dtype=I64),
        counters_i32: wp.array(dtype=I32),
        r_max: F64,
        l_z: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        half_qm_i_dt: F64,
        dt: F64,
    ):
        """Full 3D cylindrical Boris push for kinetic ions."""
        p = wp.tid()
        if p >= state_i32[2]:
            return
        r = pr[p]
        if r < F64(0.0):
            return
        z = pz[p]
        e = _gather_e_lewis_rz(r, z, inv_dr, inv_dz, nr, nz, phi_grid)
        b = _gather_b_rz(r, z, inv_dr, inv_dz, nr, nz, br_grid, bz_grid)
        r1, z1, vr1, vt1, vz1 = _boris_cyl_step(
            r, z, pvr[p], pvt[p], pvz[p], e[0], e[1], b[0], b[1], half_qm_i_dt, dt
        )

        if r1 >= r_max or z1 >= l_z:
            pr[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 1, 1)  # n_i_out
            return
        if z1 < F64(0.0):
            pr[p] = F64(-1.0)
            wp.atomic_add(counters_i32, 4, 1)  # n_i_backwall
            return

        pr[p] = r1
        pz[p] = z1
        pvr[p] = vr1
        pvt[p] = vt1
        pvz[p] = vz1
        _deposit_cic_rz_fp(r1, z1, inv_dr, inv_dz, nr, nz, ni_fp)

    @wp.kernel
    def _prepare_throat_injection_kernel(
        state_i32: wp.array(dtype=I32),
        counters_i32: wp.array(dtype=I32),
        cum_counters_i64: wp.array(dtype=I64),
        acc_f64: wp.array(dtype=F64),
        pairs_per_step: F64,
        e_cap: int,
        i_cap: int,
        inj_launch_dim: int,
    ):
        """Accumulate step counters & schedule matched sonic-ion + Maxwellian-electron pairs."""
        # Record step counters into cumulative 64-bit ledger
        for c in range(5):
            cum_counters_i64[c] = cum_counters_i64[c] + I64(counters_i32[c])
            counters_i32[c] = 0

        acc = acc_f64[0] + pairs_per_step
        n_inj = int(wp.floor(acc))
        acc_f64[0] = acc - F64(n_inj)

        n_inj = wp.min(n_inj, inj_launch_dim)
        e_tail = state_i32[1]
        i_tail = state_i32[2]
        if e_tail + n_inj > e_cap:
            n_inj = wp.max(0, e_cap - e_tail)
        if i_tail + n_inj > i_cap:
            n_inj = wp.max(0, i_cap - i_tail)

        state_i32[3] = e_tail
        state_i32[4] = i_tail
        state_i32[5] = n_inj
        state_i32[1] = e_tail + n_inj
        state_i32[2] = i_tail + n_inj
        state_i32[0] = state_i32[0] + 1
        cum_counters_i64[5] = cum_counters_i64[5] + I64(n_inj)

    @wp.kernel
    def _inject_throat_pairs_kernel(
        er: wp.array(dtype=F64),
        ez: wp.array(dtype=F64),
        evr: wp.array(dtype=F64),
        evt: wp.array(dtype=F64),
        evz: wp.array(dtype=F64),
        ir: wp.array(dtype=F64),
        iz: wp.array(dtype=F64),
        ivr: wp.array(dtype=F64),
        ivt: wp.array(dtype=F64),
        ivz: wp.array(dtype=F64),
        state_i32: wp.array(dtype=I32),
        ne_fp: wp.array(dtype=I64),
        ni_fp: wp.array(dtype=I64),
        r_throat: F64,
        alpha_r: F64,
        cs0: F64,
        v_th_e: F64,
        v_th_i: F64,
        dt: F64,
        dz_m: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        seed: int,
    ):
        """Inject matched sonic Bohm ions + warm isotropic Maxwellian electrons at z = 0, r <= R_0."""
        k = wp.tid()
        n_inj = state_i32[5]
        if k >= n_inj:
            return
        step = state_i32[0]
        e_idx = state_i32[3] + k
        i_idx = state_i32[4] + k

        # Exact inverse CDF for radial density profile n(r) ~ 1 - alpha_r * (r / R_0)^2
        u_r = _rand_uniform(seed, step, k, 11)
        if alpha_r > F64(1.0e-9):
            disc = F64(1.0) - F64(2.0) * alpha_r * (F64(1.0) - F64(0.5) * alpha_r) * u_r
            u_sq = (F64(1.0) - wp.sqrt(wp.max(disc, F64(0.0)))) / alpha_r
        else:
            u_sq = u_r
        r0 = r_throat * wp.sqrt(wp.clamp(u_sq, F64(0.0), F64(0.999999)))

        # Sonic Bohm ion (v_iz = c_s0 + thermal spread)
        ui1 = _rand_uniform(seed, step, k, 12)
        ui2 = _rand_uniform(seed, step, k, 13)
        ui3 = _rand_uniform(seed, step, k, 14)
        ui4 = _rand_uniform(seed, step, k, 15)
        ui_z = _rand_uniform(seed, step, k, 16)
        amp_i1 = v_th_i * wp.sqrt(F64(-2.0) * wp.log(ui1))
        ang_i1 = F64(6.283185307179586) * ui2
        vr_i = amp_i1 * wp.cos(ang_i1)
        vt_i = amp_i1 * wp.sin(ang_i1)
        amp_i2 = v_th_i * wp.sqrt(F64(-2.0) * wp.log(ui3))
        vz_i = wp.max(cs0 + amp_i2 * wp.cos(F64(6.283185307179586) * ui4), F64(0.1) * cs0)
        z_i = wp.min(ui_z * vz_i * dt, F64(0.9) * dz_m)

        ir[i_idx] = r0
        iz[i_idx] = z_i
        ivr[i_idx] = vr_i
        ivt[i_idx] = vt_i
        ivz[i_idx] = vz_i
        _deposit_cic_rz_fp(r0, z_i, inv_dr, inv_dz, nr, nz, ni_fp)

        # Warm Maxwellian electron (Rayleigh flux-weighted vz, Gaussian vr, vt)
        ue1 = _rand_uniform(seed, step, k, 21)
        ue2 = _rand_uniform(seed, step, k, 22)
        ue3 = _rand_uniform(seed, step, k, 23)
        ue_z = _rand_uniform(seed, step, k, 24)
        vz_e = v_th_e * wp.sqrt(F64(-2.0) * wp.log(ue1))
        amp_e = v_th_e * wp.sqrt(F64(-2.0) * wp.log(ue2))
        ang_e = F64(6.283185307179586) * ue3
        vr_e = amp_e * wp.cos(ang_e)
        vt_e = amp_e * wp.sin(ang_e)
        z_e = wp.min(ue_z * vz_e * dt, F64(0.9) * dz_m)

        er[e_idx] = r0
        ez[e_idx] = z_e
        evr[e_idx] = vr_e
        evt[e_idx] = vt_e
        evz[e_idx] = vz_e
        _deposit_cic_rz_fp(r0, z_e, inv_dr, inv_dz, nr, nz, ne_fp)

    # ----------------------------------------------------------------- Compaction & Diagnostics

    @wp.kernel
    def _compact_species_kernel(
        src_r: wp.array(dtype=F64),
        src_z: wp.array(dtype=F64),
        src_vr: wp.array(dtype=F64),
        src_vt: wp.array(dtype=F64),
        src_vz: wp.array(dtype=F64),
        dst_r: wp.array(dtype=F64),
        dst_z: wp.array(dtype=F64),
        dst_vr: wp.array(dtype=F64),
        dst_vt: wp.array(dtype=F64),
        dst_vz: wp.array(dtype=F64),
        n_tail: int,
        out_count: wp.array(dtype=I32),
    ):
        p = wp.tid()
        if p >= n_tail:
            return
        r = src_r[p]
        if r < F64(0.0):
            return
        d = wp.atomic_add(out_count, 0, 1)
        dst_r[d] = r
        dst_z[d] = src_z[p]
        dst_vr[d] = src_vr[p]
        dst_vt[d] = src_vt[p]
        dst_vz[d] = src_vz[p]

    @wp.kernel
    def _accumulate_moments_rz_kernel(
        pr: wp.array(dtype=F64),
        pz: wp.array(dtype=F64),
        pvr: wp.array(dtype=F64),
        pvt: wp.array(dtype=F64),
        pvz: wp.array(dtype=F64),
        n_tail: int,
        br_grid: wp.array(dtype=F64),
        bz_grid: wp.array(dtype=F64),
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        w_sum: wp.array(dtype=F64),
        vr_sum: wp.array(dtype=F64),
        vt_sum: wp.array(dtype=F64),
        vz_sum: wp.array(dtype=F64),
        v2_sum: wp.array(dtype=F64),
        vpar_sum: wp.array(dtype=F64),
        vpar2_sum: wp.array(dtype=F64),
        vperp2_sum: wp.array(dtype=F64),
        mu_sum: wp.array(dtype=F64),
    ):
        """Accumulate smooth bilinear CIC velocity & magnetic-moment moments on (nr+1, nz+1)."""
        p = wp.tid()
        if p >= n_tail:
            return
        r = pr[p]
        if r < F64(0.0):
            return
        z = pz[p]
        vr = pvr[p]
        vt = pvt[p]
        vz = pvz[p]
        v2 = vr * vr + vt * vt + vz * vz

        b = _gather_b_rz(r, z, inv_dr, inv_dz, nr, nz, br_grid, bz_grid)
        bmag = wp.sqrt(b[0] * b[0] + b[1] * b[1])
        if bmag > F64(1.0e-12):
            inv_b = F64(1.0) / bmag
            vpar = (vr * b[0] + vz * b[1]) * inv_b
            vperp2 = wp.max(v2 - vpar * vpar, F64(0.0))
            mu_over_m = F64(0.5) * vperp2 * inv_b
        else:
            vpar = vz
            vperp2 = vr * vr + vt * vt
            mu_over_m = F64(0.0)

        fr = r * inv_dr
        fz = z * inv_dz
        ir = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        iz = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        sr = wp.clamp(fr - F64(ir), F64(0.0), F64(1.0))
        sz = wp.clamp(fz - F64(iz), F64(0.0), F64(1.0))
        om_r = F64(1.0) - sr
        om_z = F64(1.0) - sz

        stride = nz + 1
        row0 = ir * stride
        row1 = row0 + stride

        for corner in range(4):
            if corner == 0:
                idx = row0 + iz
                wt = om_r * om_z
            elif corner == 1:
                idx = row1 + iz
                wt = sr * om_z
            elif corner == 2:
                idx = row0 + iz + 1
                wt = om_r * sz
            else:
                idx = row1 + iz + 1
                wt = sr * sz
            if wt > F64(0.0):
                wp.atomic_add(w_sum, idx, wt)
                wp.atomic_add(vr_sum, idx, wt * vr)
                wp.atomic_add(vt_sum, idx, wt * vt)
                wp.atomic_add(vz_sum, idx, wt * vz)
                wp.atomic_add(v2_sum, idx, wt * v2)
                wp.atomic_add(vpar_sum, idx, wt * vpar)
                wp.atomic_add(vpar2_sum, idx, wt * vpar * vpar)
                wp.atomic_add(vperp2_sum, idx, wt * vperp2)
                wp.atomic_add(mu_sum, idx, wt * mu_over_m)


# =============================================================================
# Pure-Warp Axisymmetric 2D-rz Variable-Permittivity ECsim Poisson Solver
# =============================================================================


class AxisymmetricPoissonRZ:
    """Pure-Warp GPU + CPU 2D-rz axisymmetric SPD FVM Poisson / ECsim solver.

    Solves the symmetric cylindrical finite-volume equation on ``(nr+1, nz+1)``:

    .. math::

        -\\frac{1}{r}\\frac{\\partial}{\\partial r}\\!\\left(
            r \\varepsilon_0 \\varepsilon_r \\frac{\\partial \\phi}{\\partial r}
        \\right)
        -\\frac{\\partial}{\\partial z}\\!\\left(
            \\varepsilon_0 \\varepsilon_z \\frac{\\partial \\phi}{\\partial z}
        \\right) = \\rho

    with axisymmetry at ``r = 0``, floating Neumann ``d(phi)/dz = 0`` at the
    upstream throat ``z = 0``, and grounded Dirichlet ``phi = 0`` on the outer
    radial (``r = R_max``) and downstream exit (``z = L_z``) vacuum boundaries.

    Uses an exact radial eigendecomposition + batched variable-permittivity
    axial Thomas tridiagonal preconditioner inside device-side FP64 PCG
    (zero per-step host sync, 100% CUDA-graph-capturable):
    * Vacuum (``eps_r = eps_z = 1``): exact direct solve in 1 pass (< 1e-13).
    * Variable-permittivity ECsim: FP64 relative residual ``< 1e-11`` in ~12-20
      PCG iterations on both CPU and CUDA.
    """

    def __init__(
        self,
        nr: int,
        nz: int,
        dr_m: float,
        dz_m: float,
        device: str | Any = "auto",
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for AxisymmetricPoissonRZ")
        self.nr = _int_min("nr", nr, 4)
        self.nz = _int_min("nz", nz, 4)
        self.dr_m = _positive_real("dr_m", dr_m)
        self.dz_m = _positive_real("dz_m", dz_m)
        self.inv_dz = 1.0 / self.dz_m
        self.device = _resolve_device(device)
        self.n_unk = self.nr * self.nz
        self.n_nodes = (self.nr + 1) * (self.nz + 1)

        # Cylindrical FVM dual radial areas A_i, radial edge factors g_r[i], axial weights h_z[j]
        r_nodes = np.arange(self.nr + 1, dtype=np.float64) * self.dr_m
        a_area = np.empty(self.nr, dtype=np.float64)
        a_area[0] = 0.25 * pi * self.dr_m * self.dr_m
        for i in range(1, self.nr):
            a_area[i] = 2.0 * pi * r_nodes[i] * self.dr_m

        g_r = 2.0 * pi * (np.arange(self.nr, dtype=np.float64) + 0.5)

        h_z = np.full(self.nz, self.dz_m, dtype=np.float64)
        h_z[0] = 0.5 * self.dz_m  # Neumann half-cell at z = 0

        # Full node geometric volumes V_geom and exact bilinear CIC shape volumes V_cic
        a_geom_full = np.empty(self.nr + 1, dtype=np.float64)
        a_geom_full[: self.nr] = a_area
        a_geom_full[self.nr] = pi * (self.nr - 0.25) * self.dr_m * self.dr_m

        a_cic_full = np.empty(self.nr + 1, dtype=np.float64)
        a_cic_full[0] = (pi / 3.0) * self.dr_m * self.dr_m
        for i in range(1, self.nr):
            a_cic_full[i] = 2.0 * pi * r_nodes[i] * self.dr_m
        a_cic_full[self.nr] = pi * (self.nr - 1.0 / 3.0) * self.dr_m * self.dr_m

        h_z_full = np.full(self.nz + 1, self.dz_m, dtype=np.float64)
        h_z_full[0] = 0.5 * self.dz_m
        h_z_full[self.nz] = 0.5 * self.dz_m

        self.vol_geom_2d = np.outer(a_geom_full, h_z_full)
        self.vol_cic_2d = np.outer(a_cic_full, h_z_full)
        self.a_area_host = a_area
        self.g_r_host = g_r
        self.h_z_host = h_z

        # Exact radial generalized eigendecomposition: M_r^{-1/2} K_r M_r^{-1/2} = Q_r Lambda_r Q_r^T
        k_r = np.zeros((self.nr, self.nr), dtype=np.float64)
        for i in range(self.nr):
            k_r[i, i] = g_r[i] + (g_r[i - 1] if i > 0 else 0.0)
            if i + 1 < self.nr:
                k_r[i, i + 1] = -g_r[i]
                k_r[i + 1, i] = -g_r[i]
        inv_sqrt_m = 1.0 / np.sqrt(a_area)
        s_r = (inv_sqrt_m[:, None] * k_r) * inv_sqrt_m[None, :]
        lam_r, q_r = np.linalg.eigh(s_r)
        lam_r = np.maximum(lam_r, 1.0e-15)

        # Forward transform F = Q_r^T M_r^{-1/2}, Inverse transform B = M_r^{-1/2} Q_r = F^T
        fwd_mat = np.ascontiguousarray(q_r.T * inv_sqrt_m[None, :], dtype=np.float64)
        inv_mat = np.ascontiguousarray(inv_sqrt_m[:, None] * q_r, dtype=np.float64)

        dev = self.device
        self.a_area_dev = wp.array(a_area, dtype=wp.float64, device=dev)
        self.g_r_dev = wp.array(g_r, dtype=wp.float64, device=dev)
        self.h_z_dev = wp.array(h_z, dtype=wp.float64, device=dev)
        self.vol_geom_dev = wp.array(self.vol_geom_2d.ravel(), dtype=wp.float64, device=dev)
        self.vol_cic_inv_dev = wp.array((1.0 / self.vol_cic_2d).ravel(), dtype=wp.float64, device=dev)
        self.lam_r_dev = wp.array(lam_r, dtype=wp.float64, device=dev)
        self.fwd_mat_dev = wp.array(fwd_mat.ravel(), dtype=wp.float64, device=dev)
        self.inv_mat_dev = wp.array(inv_mat.ravel(), dtype=wp.float64, device=dev)

        # Device scratch buffers for zero-sync PCG & separable preconditioner
        self.x_unk = wp.zeros(self.n_unk, dtype=wp.float64, device=dev)
        self.r_vec = wp.zeros(self.n_unk, dtype=wp.float64, device=dev)
        self.z_vec = wp.zeros(self.n_unk, dtype=wp.float64, device=dev)
        self.p_vec = wp.zeros(self.n_unk, dtype=wp.float64, device=dev)
        self.ap_vec = wp.zeros(self.n_unk, dtype=wp.float64, device=dev)
        self.mode_buf = wp.zeros(self.n_unk, dtype=wp.float64, device=dev)
        self.work_cprime = wp.zeros(self.n_unk, dtype=wp.float64, device=dev)
        self.eps_r_bar = wp.ones(self.nz, dtype=wp.float64, device=dev)
        self.eps_z_bar = wp.ones(self.nz, dtype=wp.float64, device=dev)
        self.col_sums = wp.zeros(self.nz, dtype=wp.float64, device=dev)
        self.scalars = wp.zeros(4, dtype=wp.float64, device=dev)
        self._tile_engine: Any = None
        if getattr(self.device, "is_cuda", False) and 2 <= self.nz <= 512 and tile_smem_2d_available():
            try:
                self._tile_engine = TileSmem2DEngine.get(int(self.device.ordinal))
            except Exception:
                self._tile_engine = None

    def _launch_preconditioner(self, in_vec: Any, out_vec: Any) -> None:
        assert wp is not None
        dev = self.device
        wp.launch(
            _radial_transform_kernel,
            dim=self.n_unk,
            inputs=[self.fwd_mat_dev, in_vec, self.mode_buf, self.nr, self.nz],
            device=dev,
        )
        if self._tile_engine is not None:
            self._tile_engine.pcr_var_z_f64(
                self.mode_buf,
                self.lam_r_dev,
                self.h_z_dev,
                self.eps_r_bar,
                self.eps_z_bar,
                inv_dz=self.inv_dz,
                nr=self.nr,
                nz=self.nz,
            )
        else:
            wp.launch(
                _thomas_var_z_kernel,
                dim=self.nr,
                inputs=[
                    self.mode_buf,
                    self.lam_r_dev,
                    self.h_z_dev,
                    self.eps_r_bar,
                    self.eps_z_bar,
                    self.work_cprime,
                    self.inv_dz,
                    self.nz,
                ],
                device=dev,
            )
        wp.launch(
            _radial_transform_kernel,
            dim=self.n_unk,
            inputs=[self.inv_mat_dev, self.mode_buf, out_vec, self.nr, self.nz],
            device=dev,
        )

    def launch_solve_direct_vacuum(self, rhs_unk: Any, phi_full_out: Any) -> None:
        """Exact 1-shot direct solve for vacuum ``eps_r = eps_z = 1`` (< 1e-13 residual)."""
        assert wp is not None
        dev = self.device
        self.eps_r_bar.fill_(1.0)
        self.eps_z_bar.fill_(1.0)
        self._launch_preconditioner(rhs_unk, self.x_unk)
        wp.launch(
            _scatter_phi_full_kernel,
            dim=self.n_nodes,
            inputs=[self.x_unk, phi_full_out, self.nr, self.nz],
            device=dev,
        )

    def launch_solve_pcg(
        self,
        rhs_unk: Any,
        eps_r_node: Any,
        eps_z_node: Any,
        phi_full_inout: Any,
        *,
        n_iters: int = 12,
        warm_start: bool = True,
    ) -> None:
        """Zero-host-sync, CUDA-graph-capturable FP64 PCG solve (full-SM parallel, zero atomics)."""
        assert wp is not None
        dev = self.device
        wp.launch(
            _compute_eps_z_bar_kernel,
            dim=self.nz,
            inputs=[eps_r_node, eps_z_node, self.eps_r_bar, self.eps_z_bar, self.nr, self.nz],
            device=dev,
        )
        if warm_start:
            wp.launch(
                _gather_phi_unk_kernel,
                dim=self.n_unk,
                inputs=[phi_full_inout, self.x_unk, self.nr, self.nz],
                device=dev,
            )
        else:
            self._launch_preconditioner(rhs_unk, self.x_unk)

        wp.launch(
            _apply_axisym_fvm_kernel,
            dim=self.n_unk,
            inputs=[
                self.x_unk,
                eps_r_node,
                eps_z_node,
                self.a_area_dev,
                self.g_r_dev,
                self.h_z_dev,
                self.inv_dz,
                self.nr,
                self.nz,
                self.ap_vec,
            ],
            device=dev,
        )
        wp.launch(
            _pcg_init_residual_kernel,
            dim=self.n_unk,
            inputs=[rhs_unk, self.ap_vec, self.r_vec, self.n_unk],
            device=dev,
        )
        self._launch_preconditioner(self.r_vec, self.z_vec)
        if self._tile_engine is not None:
            wp.copy(self.p_vec, self.z_vec)
            self._tile_engine.dot_f64(self.r_vec, self.z_vec, self.scalars, 0, self.n_unk)
            for it in range(n_iters):
                in_slot = it & 1
                out_slot = 1 - in_slot
                wp.launch(
                    _apply_axisym_fvm_kernel,
                    dim=self.n_unk,
                    inputs=[
                        self.p_vec,
                        eps_r_node,
                        eps_z_node,
                        self.a_area_dev,
                        self.g_r_dev,
                        self.h_z_dev,
                        self.inv_dz,
                        self.nr,
                        self.nz,
                        self.ap_vec,
                    ],
                    device=dev,
                )
                self._tile_engine.dot_f64(self.p_vec, self.ap_vec, self.scalars, 2, self.n_unk)
                self._tile_engine.pcg_update_xr_f64(
                    self.x_unk, self.r_vec, self.p_vec, self.ap_vec, self.scalars, in_slot, 2, self.n_unk
                )
                self._launch_preconditioner(self.r_vec, self.z_vec)
                self._tile_engine.dot_f64(self.r_vec, self.z_vec, self.scalars, out_slot, self.n_unk)
                self._tile_engine.pcg_update_p_f64(
                    self.z_vec, self.p_vec, self.scalars, in_slot, out_slot, self.n_unk
                )
        else:
            wp.launch(
                _pcg_copy_p_and_col_dot_kernel,
                dim=self.nz,
                inputs=[self.r_vec, self.z_vec, self.p_vec, self.col_sums, self.nr, self.nz],
                device=dev,
            )
            wp.launch(
                _pcg_finalize_init_rz_kernel,
                dim=1,
                inputs=[self.col_sums, self.scalars, self.nz],
                device=dev,
            )

            for it in range(n_iters):
                in_slot = it & 1
                out_slot = 1 - in_slot
                wp.launch(
                    _apply_axisym_fvm_kernel,
                    dim=self.n_unk,
                    inputs=[
                        self.p_vec,
                        eps_r_node,
                        eps_z_node,
                        self.a_area_dev,
                        self.g_r_dev,
                        self.h_z_dev,
                        self.inv_dz,
                        self.nr,
                        self.nz,
                        self.ap_vec,
                    ],
                    device=dev,
                )
                wp.launch(
                    _pcg_dot_col_kernel,
                    dim=self.nz,
                    inputs=[self.p_vec, self.ap_vec, self.col_sums, self.nr, self.nz],
                    device=dev,
                )
                wp.launch(
                    _pcg_update_xr_from_cols_kernel,
                    dim=self.n_unk,
                    inputs=[
                        self.x_unk,
                        self.r_vec,
                        self.p_vec,
                        self.ap_vec,
                        self.col_sums,
                        self.scalars,
                        in_slot,
                        self.nz,
                        self.n_unk,
                    ],
                    device=dev,
                )
                self._launch_preconditioner(self.r_vec, self.z_vec)
                wp.launch(
                    _pcg_dot_col_kernel,
                    dim=self.nz,
                    inputs=[self.r_vec, self.z_vec, self.col_sums, self.nr, self.nz],
                    device=dev,
                )
                wp.launch(
                    _pcg_update_p_from_cols_kernel,
                    dim=self.n_unk,
                    inputs=[
                        self.z_vec,
                        self.p_vec,
                        self.col_sums,
                        self.scalars,
                        in_slot,
                        out_slot,
                        self.nz,
                        self.n_unk,
                    ],
                    device=dev,
                )

        wp.launch(
            _scatter_phi_full_kernel,
            dim=self.n_nodes,
            inputs=[self.x_unk, phi_full_inout, self.nr, self.nz],
            device=dev,
        )

    def apply_operator_numpy(
        self,
        phi_full: np.ndarray,
        eps_r_node: np.ndarray | None = None,
        eps_z_node: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact host reference evaluation of ``A(eps_r, eps_z) phi`` on ``(nr, nz)`` unknowns."""
        phi = np.asarray(phi_full, dtype=np.float64)
        er = (
            np.ones((self.nr + 1, self.nz + 1), dtype=np.float64)
            if eps_r_node is None
            else np.asarray(eps_r_node, dtype=np.float64)
        )
        ez = (
            np.ones((self.nr + 1, self.nz + 1), dtype=np.float64)
            if eps_z_node is None
            else np.asarray(eps_z_node, dtype=np.float64)
        )
        # Radial faces (nr, nz)
        er_f = 0.5 * (er[:-1, :-1] + er[1:, :-1])
        c_rp = self.h_z_host[None, :] * self.g_r_host[:, None] * er_f
        # Axial faces (nr, nz)
        ez_f = 0.5 * (ez[:-1, :-1] + ez[:-1, 1:])
        c_zp = self.a_area_host[:, None] * self.inv_dz * ez_f

        p_unk = phi[:-1, :-1]
        out = c_rp * (p_unk - phi[1:, :-1]) + c_zp * (p_unk - phi[:-1, 1:])
        out[1:, :] += c_rp[:-1, :] * (p_unk[1:, :] - p_unk[:-1, :])
        out[:, 1:] += c_zp[:, :-1] * (p_unk[:, 1:] - p_unk[:, :-1])
        return out

    def relative_residual(
        self,
        phi_full: np.ndarray,
        rho_full: np.ndarray,
        eps_r_node: np.ndarray | None = None,
        eps_z_node: np.ndarray | None = None,
    ) -> float:
        """Compute exact FP64 relative L2 residual ``||A phi - b||_2 / max(||b||_2, 1e-30)``."""
        rhs = (np.asarray(rho_full, dtype=np.float64)[:-1, :-1] / EPSILON_0_F_PER_M) * self.vol_geom_2d[
            :-1, :-1
        ]
        lhs = self.apply_operator_numpy(phi_full, eps_r_node, eps_z_node)
        res_norm = float(np.linalg.norm(lhs - rhs))
        rhs_norm = max(float(np.linalg.norm(rhs)), 1.0e-30)
        return res_norm / rhs_norm

    def solve_numpy(
        self,
        rho_full: np.ndarray,
        *,
        eps_r_node: np.ndarray | None = None,
        eps_z_node: np.ndarray | None = None,
        pcg_iters: int = 24,
    ) -> np.ndarray:
        """Solve ``A(eps_r, eps_z) phi = (rho / eps0) V_geom`` on the bound Warp device."""
        assert wp is not None
        dev = self.device
        rho = np.asarray(rho_full, dtype=np.float64)
        rhs = (rho[:-1, :-1] / EPSILON_0_F_PER_M) * self.vol_geom_2d[:-1, :-1]
        rhs_dev = wp.array(np.ascontiguousarray(rhs.ravel()), dtype=wp.float64, device=dev)
        phi_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        if eps_r_node is None and eps_z_node is None:
            self.launch_solve_direct_vacuum(rhs_dev, phi_dev)
        else:
            er = (
                np.ones((self.nr + 1, self.nz + 1), dtype=np.float64)
                if eps_r_node is None
                else np.asarray(eps_r_node, dtype=np.float64)
            )
            ez = (
                np.ones((self.nr + 1, self.nz + 1), dtype=np.float64)
                if eps_z_node is None
                else np.asarray(eps_z_node, dtype=np.float64)
            )
            er_dev = wp.array(np.ascontiguousarray(er.ravel()), dtype=wp.float64, device=dev)
            ez_dev = wp.array(np.ascontiguousarray(ez.ravel()), dtype=wp.float64, device=dev)
            self.launch_solve_pcg(
                rhs_dev, er_dev, ez_dev, phi_dev, n_iters=pcg_iters, warm_start=False
            )
        wp.synchronize_device(dev)
        return phi_dev.numpy().reshape(self.nr + 1, self.nz + 1)


# =============================================================================
# Ahedo & Merino (2010) / Takahashi Analytical Diagnostics Helpers
# =============================================================================


def fit_polytropic_exponent(
    n_profile: np.ndarray,
    t_e_profile: np.ndarray,
    delta_phi_profile: np.ndarray,
    *,
    te0_ev: float,
    z_m: np.ndarray,
    l_z_m: float,
) -> dict[str, float]:
    """Fit effective polytropic exponent ``gamma_e`` from centerline expansion profiles.

    Evaluates both:
      1. Temperature-density relation: ``T_e(z) / T_e0 = (n(z) / n_0)^(gamma_e - 1)``
      2. Polytropic ambipolar potential law (Ahedo & Merino 2010 / Martinez-Sanchez 2015):
         ``e Delta_phi(z) / T_e0 = (gamma_e / (gamma_e - 1)) * (1 - (n(z) / n_0)^(gamma_e - 1))``
    """
    n_arr = np.asarray(n_profile, dtype=np.float64)
    te_arr = np.asarray(t_e_profile, dtype=np.float64)
    dphi_arr = np.asarray(delta_phi_profile, dtype=np.float64)
    z_arr = np.asarray(z_m, dtype=np.float64)

    # Reference throat station at the potential maximum inside the throat entrance
    # (skips the 1-cell source-sheath injection layer at j = 0)
    j_search_hi = max(3, min(n_arr.size // 6, 8))
    phi_from_zero = -dphi_arr  # phi(z) - phi(0)
    j_ref = int(np.argmax(phi_from_zero[:j_search_hi]))
    n_ref = float(max(n_arr[j_ref], 1.0))
    te_ref = float(te_arr[j_ref]) if te_arr[j_ref] > 0.5 else float(te0_ev)
    phi_ref_offset = float(dphi_arr[j_ref])

    # Fit region: bulk quasi-neutral expanding nozzle where density drops smoothly
    # and electron statistics are well-populated (n / n_ref in [0.05, 0.85])
    n_ratio = n_arr / n_ref
    mask = (
        (z_arr > z_arr[j_ref])
        & (z_arr <= 0.80 * l_z_m)
        & (n_ratio >= 0.05)
        & (n_ratio <= 0.88)
        & (te_arr >= 0.5)
    )
    if int(np.count_nonzero(mask)) < 4:
        mask = (
            (z_arr > z_arr[j_ref])
            & (z_arr <= 0.85 * l_z_m)
            & (n_ratio >= 0.02)
            & (n_ratio <= 0.92)
            & (te_arr >= 0.2)
        )

    if int(np.count_nonzero(mask)) < 3:
        return {
            "gamma_e_temp_fit": 1.0,
            "gamma_e_potential_fit": 1.0,
            "gamma_e_effective": 1.0,
            "potential_r2": 0.0,
            "te_ref_ev": te_ref,
        }

    nr_sel = np.clip(n_ratio[mask], 1.0e-6, 0.999999)
    ln_nr = np.log(nr_sel)  # negative values
    ln_tr = np.log(np.clip(te_arr[mask] / max(te_ref, 1.0e-6), 1.0e-6, 10.0))

    # 1. Constrained origin regression: ln(T/T_ref) = (gamma_e - 1) * ln(n/n_ref)
    denom_t = float(np.dot(ln_nr, ln_nr))
    slope_t = float(np.dot(ln_nr, ln_tr) / denom_t) if denom_t > 1.0e-12 else 0.0
    gamma_temp = float(np.clip(1.0 + slope_t, 1.0, 2.0))

    # 2. Direct 1D nonlinear least-squares fit of e * (Delta_phi - phi_ref_offset) / T_ref
    #    against f(gamma; n/n_ref) = (gamma / (gamma - 1)) * (1 - (n/n_ref)^(gamma - 1))
    y_obs = (dphi_arr[mask] - phi_ref_offset) / max(te_ref, 1.0e-6)
    gammas = np.linspace(1.001, 1.80, 800)
    best_gamma = 1.001
    best_sse = float("inf")
    best_pred = -ln_nr
    for g in gammas:
        gm1 = g - 1.0
        pred = (g / gm1) * (1.0 - np.power(nr_sel, gm1))
        diff = y_obs - pred
        sse = float(np.dot(diff, diff))
        if sse < best_sse:
            best_sse = sse
            best_gamma = float(g)
            best_pred = pred

    ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    r2 = 1.0 - best_sse / ss_tot if ss_tot > 1.0e-12 else 0.0

    # Primary effective polytropic exponent from the Ahedo & Merino / Takahashi
    # ambipolar potential relation e * Delta_phi / T_e0 vs n / n_0
    gamma_eff = best_gamma if best_gamma > 1.002 else gamma_temp
    return {
        "gamma_e_temp_fit": gamma_temp,
        "gamma_e_potential_fit": best_gamma,
        "gamma_e_effective": gamma_eff,
        "potential_r2": float(r2),
        "te_ref_ev": te_ref,
        "max_norm_drop_fit": float(np.max(best_pred)) if best_pred.size > 0 else 0.0,
    }


def compute_nozzle_thrust_and_detachment(
    r_m: np.ndarray,
    z_m: np.ndarray,
    n_e_m3: np.ndarray,
    n_i_m3: np.ndarray,
    t_e_par_ev: np.ndarray,
    v_iz_m_s: np.ndarray,
    v_ir_m_s: np.ndarray,
    j_theta_a_m2: np.ndarray,
    b_r_t: np.ndarray,
    b_z_t: np.ndarray,
    psi: np.ndarray,
    *,
    r_throat_m: float,
    ion_mass_kg: float,
    ti0_ev: float,
) -> dict[str, float]:
    """Compute magnetic nozzle thrust augmentation ``F_mag`` and inertial detachment angles.

    * Magnetic Lorentz thrust: ``F_mag = integral(-J_theta * B_r * 2 pi r dr dz)``
    * Throat momentum + thermal pressure thrust ``F_0`` across ``z = 0, r <= R_0``
    * Exit ion momentum flux thrust ``F_exit`` across ``z = z_exit``
    * Downstream inertial plasma detachment: ion streamline divergence angle
      ``theta_ion = atan2(v_ir, v_iz)`` vs magnetic field angle ``theta_B = atan2(B_r, B_z)``
      in the expanding plume periphery (``psi`` tube near the throat edge, ``z in [0.45 L_z, 0.85 L_z]``).
    """
    r = np.asarray(r_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    dr = float(r[1] - r[0])
    dz = float(z[1] - z[0])
    nr = r.size - 1
    nz = z.size - 1

    # Exact trapezoidal integration weights in (r, z)
    wr = np.full(nr + 1, dr, dtype=np.float64)
    wr[0] = 0.5 * dr
    wr[-1] = 0.5 * dr
    wz = np.full(nz + 1, dz, dtype=np.float64)
    wz[0] = 0.5 * dz
    wz[-1] = 0.5 * dz
    dvol = (2.0 * pi * r * wr)[:, None] * wz[None, :]

    # 1. Magnetic nozzle Lorentz thrust F_mag = integral(-J_theta * B_r * 2 pi r dr dz)
    # Restrict integration to expanding nozzle region where B_z >= 0 and plasma is present
    f_density = -j_theta_a_m2 * b_r_t
    f_mag_n = float(np.sum(f_density * dvol))
    f_mag_plume_n = float(np.sum(np.where(b_z_t >= 0.0, f_density, 0.0) * dvol))

    # 2. Throat thrust F_0 = integral_{0}^{R_0} (m_i n_i v_iz^2 + n_e e T_e,par + n_i e T_i0) 2 pi r dr
    # Evaluate at j_th = 1 (first interior axial plane past injection edge)
    j_th = min(1, nz)
    throat_mask = r <= r_throat_m + 0.5 * dr
    w_th = wr * throat_mask
    p_th = (
        ion_mass_kg * n_i_m3[:, j_th] * (v_iz_m_s[:, j_th] ** 2)
        + EV_J * n_e_m3[:, j_th] * np.maximum(t_e_par_ev[:, j_th], 0.0)
        + EV_J * n_i_m3[:, j_th] * ti0_ev
    )
    f0_n = float(np.sum(p_th * 2.0 * pi * r * w_th))

    # 3. Exit ion momentum flux thrust F_exit at z = 0.90 L_z
    j_ex = max(1, round(0.90 * nz))
    p_ex = (
        ion_mass_kg * n_i_m3[:, j_ex] * (v_iz_m_s[:, j_ex] ** 2)
        + EV_J * n_e_m3[:, j_ex] * np.maximum(t_e_par_ev[:, j_ex], 0.0)
    )
    f_exit_n = float(np.sum(p_ex * 2.0 * pi * r * wr))

    f_total_n = f0_n + f_mag_n
    aug_ratio = f_total_n / max(f0_n, 1.0e-30)

    # 4. Downstream inertial plasma detachment angle: theta_ion vs theta_B
    # Evaluate in the expanding downstream off-axis plume where:
    #   - z in [0.40 L_z, 0.85 L_z]
    #   - r >= 0.5 * R_0 (off-axis so magnetic field flares significantly, theta_B > 10 deg)
    #   - B_z > 0 and B_r > 0 (open expanding field lines)
    #   - Significant ion density (n_i >= 0.02 * n_i(0, j)) and forward flow v_iz > 0
    rr, zz = np.meshgrid(r, z, indexing="ij")
    l_z = float(z[-1])
    ni_axis_col = np.maximum(n_i_m3[0, :], 1.0)[None, :]
    psi_throat = float(np.interp(r_throat_m, r, psi[:, 0]))
    plume_edge_mask = (
        (zz >= 0.40 * l_z)
        & (zz <= 0.85 * l_z)
        & (rr >= 0.6 * r_throat_m)
        & (psi >= 0.25 * psi_throat)
        & (psi <= 1.25 * psi_throat)
        & (b_z_t > 0.0)
        & (b_r_t > 0.0)
        & (v_iz_m_s > 0.0)
        & (n_i_m3 >= 0.02 * ni_axis_col)
    )
    if int(np.count_nonzero(plume_edge_mask)) < 4:
        plume_edge_mask = (
            (zz >= 0.35 * l_z)
            & (zz <= 0.90 * l_z)
            & (rr >= 0.5 * r_throat_m)
            & (b_z_t > 0.0)
            & (b_r_t > 0.0)
            & (v_iz_m_s > 0.0)
            & (n_i_m3 > 0.0)
        )

    theta_ion_rad = np.arctan2(v_ir_m_s, np.maximum(v_iz_m_s, 1.0))
    theta_b_rad = np.arctan2(b_r_t, np.maximum(b_z_t, 1.0e-12))

    if int(np.count_nonzero(plume_edge_mask)) > 0:
        w_det = (n_i_m3 * dvol)[plume_edge_mask]
        w_sum = max(float(np.sum(w_det)), 1.0e-30)
        theta_ion_deg = float(np.degrees(np.sum(theta_ion_rad[plume_edge_mask] * w_det) / w_sum))
        theta_b_deg = float(np.degrees(np.sum(theta_b_rad[plume_edge_mask] * w_det) / w_sum))
    else:
        theta_ion_deg = 0.0
        theta_b_deg = 0.0

    # Also evaluate along the throat-edge flux tube psi(r, z) = psi(0.75 R_0, 0) at z = 0.70 L_z
    psi_75 = float(np.interp(0.75 * r_throat_m, r, psi[:, 0]))
    j_70 = max(1, min(nz - 1, round(0.70 * nz)))
    # Find radius where psi(:, j_70) crosses psi_75 while B_z > 0
    valid_r = np.where(b_z_t[:, j_70] > 0.0)[0]
    if valid_r.size >= 2:
        psi_col = psi[valid_r, j_70]
        r_col = r[valid_r]
        r_75 = float(np.interp(psi_75, psi_col, r_col))
        vz_75 = float(np.interp(r_75, r, v_iz_m_s[:, j_70]))
        vr_75 = float(np.interp(r_75, r, v_ir_m_s[:, j_70]))
        bz_75 = float(np.interp(r_75, r, b_z_t[:, j_70]))
        br_75 = float(np.interp(r_75, r, b_r_t[:, j_70]))
        theta_ion_edge_deg = float(np.degrees(np.arctan2(vr_75, max(vz_75, 1.0))))
        theta_b_edge_deg = float(np.degrees(np.arctan2(br_75, max(bz_75, 1.0e-12))))
    else:
        theta_ion_edge_deg = theta_ion_deg
        theta_b_edge_deg = theta_b_deg

    # Peak diamagnetic azimuthal current magnitude inside expanding nozzle
    j_theta_min = float(np.min(j_theta_a_m2))

    return {
        "f0_throat_mn": f0_n * 1.0e3,
        "f_mag_mn": f_mag_n * 1.0e3,
        "f_mag_plume_mn": f_mag_plume_n * 1.0e3,
        "f_total_mn": f_total_n * 1.0e3,
        "f_exit_mn": f_exit_n * 1.0e3,
        "thrust_augmentation_ratio": aug_ratio,
        "magnetic_thrust_fraction": f_mag_n / max(f0_n, 1.0e-30),
        "j_theta_min_a_m2": j_theta_min,
        "theta_ion_deg": theta_ion_deg,
        "theta_b_deg": theta_b_deg,
        "detachment_deficit_deg": theta_b_deg - theta_ion_deg,
        "theta_ion_flux_edge_deg": theta_ion_edge_deg,
        "theta_b_flux_edge_deg": theta_b_edge_deg,
        "detached": bool(theta_ion_deg < theta_b_deg),
    }


# =============================================================================
# Full Kinetic 2D3V Magnetic Nozzle PIC Solver (NVIDIA Warp CUDA + CPU)
# =============================================================================


class MagneticNozzleSolver:
    """High-throughput 2D3V axisymmetric magnetic nozzle PIC solver on NVIDIA Warp.

    Supports both ``cuda:0`` (with whole-step CUDA Graph capture and zero per-step
    host synchronization) and identical ``cpu`` execution.
    """

    def __init__(self, config: MagneticNozzleConfig | None = None) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for MagneticNozzleSolver")
        self.config = config if config is not None else MagneticNozzleConfig()
        cfg = self.config
        self.device = _resolve_device(cfg.device)
        self.device_str = str(self.device)
        self.is_cuda = self.device_str.startswith("cuda")

        self.nr = cfg.nr
        self.nz = cfg.nz
        self.dr = cfg.dr_m
        self.dz = cfg.dz_m
        self.inv_dr = 1.0 / self.dr
        self.inv_dz = 1.0 / self.dz
        self.n_nodes = (self.nr + 1) * (self.nz + 1)
        self.n_unk = self.nr * self.nz

        self.r_m = np.linspace(0.0, cfg.r_max_m, self.nr + 1, dtype=np.float64)
        self.z_m = np.linspace(0.0, cfg.l_z_m, self.nz + 1, dtype=np.float64)
        rr, zz = np.meshgrid(self.r_m, self.z_m, indexing="ij")

        # Exact C^infty Biot-Savart magnetic nozzle field
        self.psi_2d, self.br_2d, self.bz_2d = magnetic_nozzle_flux_and_field(
            rr, zz, cfg.field_spec
        )
        self.magnetic_divergence = verify_magnetic_divergence_free(
            self.r_m, self.z_m, self.psi_2d, self.br_2d, self.bz_2d, spec=cfg.field_spec
        )

        # Axisymmetric 2D-rz FVM / ECsim Poisson solver
        self.poisson = AxisymmetricPoissonRZ(
            self.nr, self.nz, self.dr, self.dz, device=self.device
        )

        # Physical species constants
        self.m_i = cfg.effective_ion_mass_kg
        self.cs0 = cfg.bohm_speed_m_per_s
        self.v_th_e = cfg.electron_thermal_speed_m_per_s
        self.v_th_i = cfg.ion_thermal_speed_m_per_s
        self.half_qm_e_dt = -0.5 * (ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG) * cfg.dt_s
        self.half_qm_i_dt = +0.5 * (ELEMENTARY_CHARGE_C / self.m_i) * cfg.dt_s
        self.e_over_eps0 = ELEMENTARY_CHARGE_C / EPSILON_0_F_PER_M
        self.use_ecsim_int = 1 if cfg.scheme == "ecsim" else 0
        self.chi_e_coeff = (
            cfg.ecsim_theta
            * (cfg.dt_s * cfg.dt_s / EPSILON_0_F_PER_M)
            * (ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG)
        )
        self.chi_i_coeff = (
            cfg.ecsim_theta
            * (cfg.dt_s * cfg.dt_s / EPSILON_0_F_PER_M)
            * (ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C / self.m_i)
        )

        # Compute macro-particle weight from throat plasma density and ppc_throat
        # Throat area A_th = pi R_0^2; mean throat density n_mean = n0 * (1 - alpha/2)
        n_mean_throat = cfg.n0_m3 * (1.0 - 0.5 * cfg.throat_radial_alpha)
        throat_area = pi * cfg.r_throat_m * cfg.r_throat_m
        # Physical ion injection rate across throat (ions/s): Gamma_i = n_mean * c_s0 * A_th
        self.ion_flux_per_s = n_mean_throat * self.cs0 * throat_area
        # Target macro-particles in a throat slice of length l_z (mean density ~ 0.45 * n_mean in expanding plume)
        n_cells_throat_r = max(1.0, cfg.r_throat_m / self.dr)
        # Choose macro-weight so throat cells (r <= R_0) hold ~ppc_throat particles per cell
        throat_cell_vol_avg = throat_area * self.dz / n_cells_throat_r
        self.macro_weight = (n_mean_throat * throat_cell_vol_avg) / float(cfg.ppc_throat)
        self.pairs_per_step = (self.ion_flux_per_s * cfg.dt_s) / self.macro_weight
        self.inj_launch_dim = max(64, int(np.ceil(self.pairs_per_step * 4.0)) + 32)

        # Estimate steady-state active macro-particle count: N_ss ~ Gamma_i * (L_z / (1.8 c_s0)) / w_p
        est_ss_particles = max(
            4096,
            int(np.ceil((self.ion_flux_per_s * (cfg.l_z_m / (1.5 * self.cs0))) / self.macro_weight)),
        )
        self.capacity = max(
            16384,
            int(np.ceil(est_ss_particles * cfg.capacity_factor))
            + self.inj_launch_dim * (cfg.compact_interval + 4),
        )

        dev = self.device
        # Static magnetic field device arrays
        self.br_dev = wp.array(np.ascontiguousarray(self.br_2d.ravel()), dtype=wp.float64, device=dev)
        self.bz_dev = wp.array(np.ascontiguousarray(self.bz_2d.ravel()), dtype=wp.float64, device=dev)

        # Field & fixed-point charge device arrays
        self.ne_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)
        self.ni_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)
        self.ne_pred_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)
        self.ni_pred_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)
        self.rhs_unk = wp.zeros(self.n_unk, dtype=wp.float64, device=dev)
        self.eps_r_node = wp.ones(self.n_nodes, dtype=wp.float64, device=dev)
        self.eps_z_node = wp.ones(self.n_nodes, dtype=wp.float64, device=dev)
        self.phi_full = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)

        # Particle SoA buffers (double-buffered for GPU compaction)
        self.er = wp.full(self.capacity, -1.0, dtype=wp.float64, device=dev)
        self.ez = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.evr = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.evt = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.evz = wp.zeros(self.capacity, dtype=wp.float64, device=dev)

        self.ir = wp.full(self.capacity, -1.0, dtype=wp.float64, device=dev)
        self.iz = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.ivr = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.ivt = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.ivz = wp.zeros(self.capacity, dtype=wp.float64, device=dev)

        self.tmp_r = wp.full(self.capacity, -1.0, dtype=wp.float64, device=dev)
        self.tmp_z = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.tmp_vr = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.tmp_vt = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.tmp_vz = wp.zeros(self.capacity, dtype=wp.float64, device=dev)
        self.compact_count = wp.zeros(1, dtype=wp.int32, device=dev)

        # Device state & counters:
        # state_i32: [0]=step, [1]=e_tail, [2]=i_tail, [3]=e_inj_start, [4]=i_inj_start, [5]=n_inj
        self.state_i32 = wp.zeros(8, dtype=wp.int32, device=dev)
        # counters_i32 (per-step): [0]=e_out, [1]=i_out, [2]=e_reflected, [3]=e_backwall, [4]=i_backwall
        self.counters_i32 = wp.zeros(8, dtype=wp.int32, device=dev)
        # cum_counters_i64: [0..4]=cumulative above, [5]=cum_pairs_injected
        self.cum_counters_i64 = wp.zeros(8, dtype=wp.int64, device=dev)
        self.acc_f64 = wp.zeros(2, dtype=wp.float64, device=dev)

        # Diagnostic moment accumulators on device (for 1 species at a time)
        self.m_w = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.m_vr = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.m_vt = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.m_vz = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.m_v2 = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.m_vpar = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.m_vpar2 = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.m_vperp2 = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.m_mu = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)

        # CUDA Graph state
        self._graph: Any = None
        self._graph_launch_dim: int = 0
        self.graph_captures: int = 0
        self.compactions: int = 0

        self._initialize_plasma()

    def _initialize_plasma(self) -> None:
        """Seed initial quasi-neutral expanding flux-tube plasma (or empty start)."""
        assert wp is not None
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        if cfg.prefill_plume:
            # Seed matched (e-, i+) pairs along the expanding magnetic flux tube
            # psi(r, z) <= psi(R_0, 0) with flux-conserving density n(z) = n0 * (B_z(0,z)/B_0)
            # and sonic Bohm ions (M = 1.0 everywhere initially -- NO pre-acceleration!)
            # plus warm isotropic Maxwellian electrons at T_e0.
            n_mean_throat = cfg.n0_m3 * (1.0 - 0.5 * cfg.throat_radial_alpha)
            throat_area = pi * cfg.r_throat_m * cfg.r_throat_m
            # Flux conservation: n(z) * A_tube(z) = const = n_mean_throat * throat_area!
            # Thus total ions per unit z is CONSTANT along the nozzle until the flux tube
            # intersects R_max!
            n_seed = round((n_mean_throat * throat_area * cfg.l_z_m * 0.75) / self.macro_weight)
            n_seed = max(256, min(n_seed, self.capacity // 3))

            z0 = rng.uniform(1.0e-5, cfg.l_z_m * 0.98, size=n_seed)
            # Local magnetic expansion radius R_tube(z) = R_0 * sqrt(B_0 / B_z(0, z)), capped at 0.90 R_max
            bz_axis = np.interp(z0, self.z_m, self.bz_2d[0, :])
            r_tube = np.minimum(
                cfg.r_throat_m * np.sqrt(cfg.b0_t / np.maximum(bz_axis, 1.0e-6)),
                0.88 * cfg.r_max_m,
            )
            u_r = rng.uniform(0.0, 1.0, size=n_seed)
            if cfg.throat_radial_alpha > 1.0e-9:
                alpha = cfg.throat_radial_alpha
                disc = np.maximum(1.0 - 2.0 * alpha * (1.0 - 0.5 * alpha) * u_r, 0.0)
                u_sq = (1.0 - np.sqrt(disc)) / alpha
            else:
                u_sq = u_r
            r0 = r_tube * np.sqrt(np.clip(u_sq, 0.0, 0.999999))

            # Sonic Bohm ions (M_0 = 1.0, purely axial + small thermal spread T_i0)
            i_vr0 = rng.normal(0.0, self.v_th_i, size=n_seed)
            i_vt0 = rng.normal(0.0, self.v_th_i, size=n_seed)
            i_vz0 = np.maximum(self.cs0 + rng.normal(0.0, self.v_th_i, size=n_seed), 0.1 * self.cs0)

            # Warm isotropic Maxwellian electrons at T_e0
            e_vr0 = rng.normal(0.0, self.v_th_e, size=n_seed)
            e_vt0 = rng.normal(0.0, self.v_th_e, size=n_seed)
            e_vz0 = rng.normal(0.0, self.v_th_e, size=n_seed)

            dev = self.device
            wp.copy(self.er, wp.array(r0, dtype=wp.float64, device=dev), count=n_seed)
            wp.copy(self.ez, wp.array(z0, dtype=wp.float64, device=dev), count=n_seed)
            wp.copy(self.evr, wp.array(e_vr0, dtype=wp.float64, device=dev), count=n_seed)
            wp.copy(self.evt, wp.array(e_vt0, dtype=wp.float64, device=dev), count=n_seed)
            wp.copy(self.evz, wp.array(e_vz0, dtype=wp.float64, device=dev), count=n_seed)

            wp.copy(self.ir, wp.array(r0, dtype=wp.float64, device=dev), count=n_seed)
            wp.copy(self.iz, wp.array(z0, dtype=wp.float64, device=dev), count=n_seed)
            wp.copy(self.ivr, wp.array(i_vr0, dtype=wp.float64, device=dev), count=n_seed)
            wp.copy(self.ivt, wp.array(i_vt0, dtype=wp.float64, device=dev), count=n_seed)
            wp.copy(self.ivz, wp.array(i_vz0, dtype=wp.float64, device=dev), count=n_seed)
        else:
            n_seed = 0

        dev = self.device
        init_state = np.array([0, n_seed, n_seed, 0, 0, 0, 0, 0], dtype=np.int32)
        wp.copy(self.state_i32, wp.array(init_state, dtype=wp.int32, device=dev))
        self.counters_i32.zero_()
        self.cum_counters_i64.zero_()
        self.acc_f64.zero_()
        self.phi_full.zero_()

        # Initial charge deposition
        self.ne_fp.zero_()
        self.ni_fp.zero_()
        if n_seed > 0:
            wp.launch(
                _deposit_current_species_kernel,
                dim=n_seed,
                inputs=[
                    self.er,
                    self.ez,
                    self.state_i32,
                    1,
                    self.inv_dr,
                    self.inv_dz,
                    self.nr,
                    self.nz,
                    self.ne_fp,
                ],
                device=dev,
            )
            wp.launch(
                _deposit_current_species_kernel,
                dim=n_seed,
                inputs=[
                    self.ir,
                    self.iz,
                    self.state_i32,
                    2,
                    self.inv_dr,
                    self.inv_dz,
                    self.nr,
                    self.nz,
                    self.ni_fp,
                ],
                device=dev,
            )
        wp.synchronize_device(dev)

    # ----------------------------------------------------------------- Step Launchers

    def _launch_step_body(self, p_dim: int) -> None:
        """Launch one complete zero-host-sync PIC step (CUDA-graph-capturable)."""
        assert wp is not None
        cfg = self.config
        dev = self.device

        # 1. If ECsim / implicit-dielectric-screened: predict free-streaming positions
        if self.use_ecsim_int != 0:
            wp.launch(
                _zero_fp_pair_kernel,
                dim=self.n_nodes,
                inputs=[self.ne_pred_fp, self.ni_pred_fp],
                device=dev,
            )
            wp.launch(
                _predict_free_deposit_kernel,
                dim=p_dim,
                inputs=[
                    self.er,
                    self.ez,
                    self.evr,
                    self.evt,
                    self.evz,
                    self.state_i32,
                    1,
                    self.br_dev,
                    self.bz_dev,
                    cfg.r_max_m,
                    cfg.l_z_m,
                    cfg.r_throat_m,
                    self.inv_dr,
                    self.inv_dz,
                    self.nr,
                    self.nz,
                    self.half_qm_e_dt,
                    cfg.dt_s,
                    1,
                    self.ne_pred_fp,
                ],
                device=dev,
            )
            wp.launch(
                _predict_free_deposit_kernel,
                dim=p_dim,
                inputs=[
                    self.ir,
                    self.iz,
                    self.ivr,
                    self.ivt,
                    self.ivz,
                    self.state_i32,
                    2,
                    self.br_dev,
                    self.bz_dev,
                    cfg.r_max_m,
                    cfg.l_z_m,
                    cfg.r_throat_m,
                    self.inv_dr,
                    self.inv_dz,
                    self.nr,
                    self.nz,
                    self.half_qm_i_dt,
                    cfg.dt_s,
                    0,
                    self.ni_pred_fp,
                ],
                device=dev,
            )

        # 2. Assemble FVM RHS and magnetized ECsim permittivities
        wp.launch(
            _assemble_fvm_system_kernel,
            dim=self.n_nodes,
            inputs=[
                self.ne_fp,
                self.ni_fp,
                self.ne_pred_fp,
                self.ni_pred_fp,
                self.br_dev,
                self.bz_dev,
                self.poisson.vol_cic_inv_dev,
                self.poisson.vol_geom_dev,
                self.rhs_unk,
                self.eps_r_node,
                self.eps_z_node,
                self.nr,
                self.nz,
                self.macro_weight,
                self.e_over_eps0,
                self.chi_e_coeff,
                self.chi_i_coeff,
                self.half_qm_e_dt,
                self.half_qm_i_dt,
                self.use_ecsim_int,
            ],
            device=dev,
        )

        # 3. Axisymmetric 2D-rz Poisson / ECsim solve (FP64, zero host sync)
        if self.use_ecsim_int != 0:
            self.poisson.launch_solve_pcg(
                self.rhs_unk,
                self.eps_r_node,
                self.eps_z_node,
                self.phi_full,
                n_iters=cfg.ecsim_pcg_iters,
                warm_start=True,
            )
        else:
            self.poisson.launch_solve_direct_vacuum(self.rhs_unk, self.phi_full)

        # 4. Zero current-step fixed-point grids and run fused 3D cylindrical Boris push + deposit
        wp.launch(
            _zero_fp_pair_kernel,
            dim=self.n_nodes,
            inputs=[self.ne_fp, self.ni_fp],
            device=dev,
        )
        wp.launch(
            _push_deposit_electrons_kernel,
            dim=p_dim,
            inputs=[
                self.er,
                self.ez,
                self.evr,
                self.evt,
                self.evz,
                self.state_i32,
                self.phi_full,
                self.br_dev,
                self.bz_dev,
                self.ne_fp,
                self.counters_i32,
                cfg.r_max_m,
                cfg.l_z_m,
                cfg.r_throat_m,
                self.inv_dr,
                self.inv_dz,
                self.nr,
                self.nz,
                self.half_qm_e_dt,
                cfg.dt_s,
                self.v_th_e,
                self.dz,
                cfg.seed,
            ],
            device=dev,
        )
        wp.launch(
            _push_deposit_ions_kernel,
            dim=p_dim,
            inputs=[
                self.ir,
                self.iz,
                self.ivr,
                self.ivt,
                self.ivz,
                self.state_i32,
                self.phi_full,
                self.br_dev,
                self.bz_dev,
                self.ni_fp,
                self.counters_i32,
                cfg.r_max_m,
                cfg.l_z_m,
                self.inv_dr,
                self.inv_dz,
                self.nr,
                self.nz,
                self.half_qm_i_dt,
                cfg.dt_s,
            ],
            device=dev,
        )

        # 5. Continuous throat injection of sonic Bohm ions + Maxwellian electrons
        wp.launch(
            _prepare_throat_injection_kernel,
            dim=1,
            inputs=[
                self.state_i32,
                self.counters_i32,
                self.cum_counters_i64,
                self.acc_f64,
                self.pairs_per_step,
                self.capacity,
                self.capacity,
                self.inj_launch_dim,
            ],
            device=dev,
        )
        wp.launch(
            _inject_throat_pairs_kernel,
            dim=self.inj_launch_dim,
            inputs=[
                self.er,
                self.ez,
                self.evr,
                self.evt,
                self.evz,
                self.ir,
                self.iz,
                self.ivr,
                self.ivt,
                self.ivz,
                self.state_i32,
                self.ne_fp,
                self.ni_fp,
                cfg.r_throat_m,
                cfg.throat_radial_alpha,
                self.cs0,
                self.v_th_e,
                self.v_th_i,
                cfg.dt_s,
                self.dz,
                self.inv_dr,
                self.inv_dz,
                self.nr,
                self.nz,
                cfg.seed,
            ],
            device=dev,
        )

    def _compute_launch_dim(self, max_tail: int) -> int:
        # Round up with headroom so CUDA Graph does not recapture during a compaction interval
        headroom = max_tail + self.inj_launch_dim * (self.config.compact_interval + 4) + 2048
        # Bucket to power-of-2 / 4096 increments up to capacity
        bucket = ((headroom + 4095) // 4096) * 4096
        return min(self.capacity, max(4096, bucket))

    def _ensure_graph(self, p_dim: int) -> None:
        assert wp is not None
        if self._graph is not None and self._graph_launch_dim >= p_dim:
            return
        # Warm up kernels on stream before capture
        wp.synchronize_device(self.device)
        with wp.ScopedCapture(self.device) as capture:
            self._launch_step_body(p_dim)
        self._graph = capture.graph
        self._graph_launch_dim = p_dim
        self.graph_captures += 1

    def compact_particles(self) -> tuple[int, int]:
        """Compact live electrons and ions on device to reclaim dead slots."""
        assert wp is not None
        dev = self.device
        st = self.state_i32.numpy()
        e_tail = int(st[1])
        i_tail = int(st[2])

        # Compact electrons
        self.compact_count.zero_()
        if e_tail > 0:
            wp.launch(
                _compact_species_kernel,
                dim=e_tail,
                inputs=[
                    self.er,
                    self.ez,
                    self.evr,
                    self.evt,
                    self.evz,
                    self.tmp_r,
                    self.tmp_z,
                    self.tmp_vr,
                    self.tmp_vt,
                    self.tmp_vz,
                    e_tail,
                    self.compact_count,
                ],
                device=dev,
            )
        new_e = int(self.compact_count.numpy()[0])
        if new_e > 0:
            wp.copy(self.er, self.tmp_r, count=new_e)
            wp.copy(self.ez, self.tmp_z, count=new_e)
            wp.copy(self.evr, self.tmp_vr, count=new_e)
            wp.copy(self.evt, self.tmp_vt, count=new_e)
            wp.copy(self.evz, self.tmp_vz, count=new_e)

        # Compact ions
        self.compact_count.zero_()
        if i_tail > 0:
            wp.launch(
                _compact_species_kernel,
                dim=i_tail,
                inputs=[
                    self.ir,
                    self.iz,
                    self.ivr,
                    self.ivt,
                    self.ivz,
                    self.tmp_r,
                    self.tmp_z,
                    self.tmp_vr,
                    self.tmp_vt,
                    self.tmp_vz,
                    i_tail,
                    self.compact_count,
                ],
                device=dev,
            )
        new_i = int(self.compact_count.numpy()[0])
        if new_i > 0:
            wp.copy(self.ir, self.tmp_r, count=new_i)
            wp.copy(self.iz, self.tmp_z, count=new_i)
            wp.copy(self.ivr, self.tmp_vr, count=new_i)
            wp.copy(self.ivt, self.tmp_vt, count=new_i)
            wp.copy(self.ivz, self.tmp_vz, count=new_i)

        st[1] = new_e
        st[2] = new_i
        wp.copy(self.state_i32, wp.array(st, dtype=wp.int32, device=dev))
        wp.synchronize_device(dev)
        self.compactions += 1
        return new_e, new_i

    def step_many(self, n_steps: int) -> None:
        """Advance ``n_steps`` using CUDA Graph capture (on CUDA) or direct Warp launches."""
        assert wp is not None
        if n_steps <= 0:
            return
        cfg = self.config
        dev = self.device
        use_graph = self.is_cuda and cfg.use_cuda_graph
        remaining = int(n_steps)
        while remaining > 0:
            st = self.state_i32.numpy()
            max_tail = max(int(st[1]), int(st[2]))
            # Compact if buffer approaches capacity or on regular cadence
            chunk = min(remaining, cfg.compact_interval)
            needed = max_tail + int(np.ceil(self.pairs_per_step * chunk)) + self.inj_launch_dim
            if needed >= self.capacity - 1024:
                self.compact_particles()
                st = self.state_i32.numpy()
                max_tail = max(int(st[1]), int(st[2]))
            p_dim = self._compute_launch_dim(max_tail)
            if use_graph:
                self._ensure_graph(p_dim)
                for _ in range(chunk):
                    wp.capture_launch(self._graph)
            else:
                for _ in range(chunk):
                    self._launch_step_body(p_dim)
            wp.synchronize_device(dev)
            remaining -= chunk
            if remaining > 0:
                self.compact_particles()

    # ----------------------------------------------------------------- Diagnostics Extraction

    def current_poisson_relative_residual(self) -> float:
        """Verify the exact FP64 residual of the most recent axisymmetric Poisson/ECsim solve."""
        wp.synchronize_device(self.device)
        phi = self.phi_full.numpy().reshape(self.nr + 1, self.nz + 1)
        rhs = self.rhs_unk.numpy().reshape(self.nr, self.nz)
        er = self.eps_r_node.numpy().reshape(self.nr + 1, self.nz + 1)
        ez = self.eps_z_node.numpy().reshape(self.nr + 1, self.nz + 1)
        lhs = self.poisson.apply_operator_numpy(phi, er, ez)
        res_norm = float(np.linalg.norm(lhs - rhs))
        rhs_norm = max(float(np.linalg.norm(rhs)), 1.0e-30)
        return res_norm / rhs_norm

    def check_fixed_point_charge_conservation(self) -> dict[str, float]:
        """Verify exact ``int64`` fixed-point charge conservation against live particle counts."""
        wp.synchronize_device(self.device)
        st = self.state_i32.numpy()
        e_tail = int(st[1])
        i_tail = int(st[2])
        e_alive = int(np.count_nonzero(self.er.numpy()[:e_tail] >= 0.0)) if e_tail > 0 else 0
        i_alive = int(np.count_nonzero(self.ir.numpy()[:i_tail] >= 0.0)) if i_tail > 0 else 0
        ne_fp_sum = int(np.sum(self.ne_fp.numpy(), dtype=np.int64))
        ni_fp_sum = int(np.sum(self.ni_fp.numpy(), dtype=np.int64))
        expected_e = e_alive * FIXED_POINT_SCALE_INT
        expected_i = i_alive * FIXED_POINT_SCALE_INT
        rel_e = abs(ne_fp_sum - expected_e) / max(expected_e, 1)
        rel_i = abs(ni_fp_sum - expected_i) / max(expected_i, 1)
        return {
            "e_alive": float(e_alive),
            "i_alive": float(i_alive),
            "e_fp_exact_diff": float(ne_fp_sum - expected_e),
            "i_fp_exact_diff": float(ni_fp_sum - expected_i),
            "e_rel_error": float(rel_e),
            "i_rel_error": float(rel_i),
        }

    def _sample_species_moments(self, species: Literal["e", "i"]) -> dict[str, np.ndarray]:
        assert wp is not None
        dev = self.device
        for arr in (
            self.m_w,
            self.m_vr,
            self.m_vt,
            self.m_vz,
            self.m_v2,
            self.m_vpar,
            self.m_vpar2,
            self.m_vperp2,
            self.m_mu,
        ):
            arr.zero_()
        st = self.state_i32.numpy()
        if species == "e":
            n_tail = int(st[1])
            pr, pz, pvr, pvt, pvz = self.er, self.ez, self.evr, self.evt, self.evz
        else:
            n_tail = int(st[2])
            pr, pz, pvr, pvt, pvz = self.ir, self.iz, self.ivr, self.ivt, self.ivz
        if n_tail > 0:
            wp.launch(
                _accumulate_moments_rz_kernel,
                dim=n_tail,
                inputs=[
                    pr,
                    pz,
                    pvr,
                    pvt,
                    pvz,
                    n_tail,
                    self.br_dev,
                    self.bz_dev,
                    self.inv_dr,
                    self.inv_dz,
                    self.nr,
                    self.nz,
                    self.m_w,
                    self.m_vr,
                    self.m_vt,
                    self.m_vz,
                    self.m_v2,
                    self.m_vpar,
                    self.m_vpar2,
                    self.m_vperp2,
                    self.m_mu,
                ],
                device=dev,
            )
        wp.synchronize_device(dev)
        shape = (self.nr + 1, self.nz + 1)
        return {
            "w": self.m_w.numpy().reshape(shape).copy(),
            "vr": self.m_vr.numpy().reshape(shape).copy(),
            "vt": self.m_vt.numpy().reshape(shape).copy(),
            "vz": self.m_vz.numpy().reshape(shape).copy(),
            "v2": self.m_v2.numpy().reshape(shape).copy(),
            "vpar": self.m_vpar.numpy().reshape(shape).copy(),
            "vpar2": self.m_vpar2.numpy().reshape(shape).copy(),
            "vperp2": self.m_vperp2.numpy().reshape(shape).copy(),
            "mu": self.m_mu.numpy().reshape(shape).copy(),
        }

    def run(
        self,
        *,
        total_steps: int,
        diag_interval: int | None = None,
        avg_window_fraction: float = 0.30,
        verbose: bool = False,
    ) -> MagneticNozzleResult:
        """Run ``total_steps`` and collect time-averaged 2D fields, centerline & thrust diagnostics."""
        total_steps = _int_min("total_steps", total_steps, 1)
        if diag_interval is None:
            diag_interval = max(1, total_steps // 25)
        diag_interval = max(1, min(int(diag_interval), total_steps))
        avg_start_step = max(1, round(total_steps * (1.0 - avg_window_fraction)))

        shape = (self.nr + 1, self.nz + 1)
        phi_acc = np.zeros(shape, dtype=np.float64)
        e_acc = {k: np.zeros(shape, dtype=np.float64) for k in ("w", "vr", "vt", "vz", "v2", "vpar", "vpar2", "vperp2", "mu")}
        i_acc = {k: np.zeros(shape, dtype=np.float64) for k in ("w", "vr", "vt", "vz", "v2", "vpar", "vpar2", "vperp2", "mu")}
        n_avg_samples = 0

        hist_t: list[float] = []
        hist_phi0: list[float] = []
        hist_ne: list[int] = []
        hist_ni: list[int] = []
        hist_ie_out: list[float] = []
        hist_ii_out: list[float] = []
        hist_m_exit: list[float] = []

        prev_cum = self.cum_counters_i64.numpy().copy()
        prev_step = int(self.state_i32.numpy()[0])
        sum_active_particles = 0.0
        n_particle_samples = 0
        avg_e_out_start = 0
        avg_i_out_start = 0
        avg_step_start = 0
        have_avg_start = False

        t0 = time.perf_counter()
        steps_done = 0
        while steps_done < total_steps:
            chunk = min(diag_interval, total_steps - steps_done)
            self.step_many(chunk)
            steps_done += chunk

            cur_step = int(self.state_i32.numpy()[0])
            cur_cum = self.cum_counters_i64.numpy().copy()
            d_steps = max(1, cur_step - prev_step)
            dt_win = d_steps * self.config.dt_s

            ie_out = float(cur_cum[0] - prev_cum[0]) * self.macro_weight * ELEMENTARY_CHARGE_C / dt_win
            ii_out = float(cur_cum[1] - prev_cum[1]) * self.macro_weight * ELEMENTARY_CHARGE_C / dt_win
            prev_cum = cur_cum
            prev_step = cur_step

            phi_now = self.phi_full.numpy().reshape(shape)
            e_m = self._sample_species_moments("e")
            i_m = self._sample_species_moments("i")

            n_e_now = round(float(np.sum(e_m["w"])))
            n_i_now = round(float(np.sum(i_m["w"])))
            sum_active_particles += float(n_e_now + n_i_now)
            n_particle_samples += 1

            # Centerline exit Mach estimate (r <= 2 dr, z = 0.85 L_z)
            j_ex = max(1, min(self.nz - 1, round(0.85 * self.nz)))
            i_core = max(1, min(self.nr, round(0.35 * self.config.r_throat_m / self.dr)))
            w_ex = float(np.sum(i_m["w"][: i_core + 1, j_ex]))
            vz_ex = float(np.sum(i_m["vz"][: i_core + 1, j_ex])) / max(w_ex, 1.0e-30)
            m_ex_now = vz_ex / self.cs0

            hist_t.append(cur_step * self.config.dt_s)
            hist_phi0.append(float(phi_now[0, 0]))
            hist_ne.append(n_e_now)
            hist_ni.append(n_i_now)
            hist_ie_out.append(ie_out)
            hist_ii_out.append(ii_out)
            hist_m_exit.append(m_ex_now)

            if steps_done >= avg_start_step:
                if not have_avg_start:
                    avg_e_out_start = int(cur_cum[0])
                    avg_i_out_start = int(cur_cum[1])
                    avg_step_start = cur_step
                    have_avg_start = True
                phi_acc += phi_now
                for k in e_acc:
                    e_acc[k] += e_m[k]
                    i_acc[k] += i_m[k]
                n_avg_samples += 1

            if verbose:
                print(
                    f"[M1] step {steps_done:7d}/{total_steps} "
                    f"t={cur_step * self.config.dt_s * 1e6:6.3f} us | "
                    f"phi0={phi_now[0, 0]:6.2f} V | M_ex={m_ex_now:4.2f} | "
                    f"Ne={n_e_now:7d} Ni={n_i_now:7d} | "
                    f"Ie={ie_out*1e3:6.2f} mA Ii={ii_out*1e3:6.2f} mA",
                    flush=True,
                )

        # Always guarantee at least 1 averaging sample
        if n_avg_samples == 0:
            phi_acc += self.phi_full.numpy().reshape(shape)
            e_m = self._sample_species_moments("e")
            i_m = self._sample_species_moments("i")
            for k in e_acc:
                e_acc[k] += e_m[k]
                i_acc[k] += i_m[k]
            n_avg_samples = 1

        elapsed_s = time.perf_counter() - t0
        poisson_res = self.current_poisson_relative_residual()
        charge_cons = self.check_fixed_point_charge_conservation()

        # Finalize time-averaged 2D fields
        inv_ns = 1.0 / float(n_avg_samples)
        phi_v = phi_acc * inv_ns
        vol_cic = self.poisson.vol_cic_2d

        ew = e_acc["w"]
        iw = i_acc["w"]
        n_e_m3 = (ew * inv_ns * self.macro_weight) / vol_cic
        n_i_m3 = (iw * inv_ns * self.macro_weight) / vol_cic

        ew_safe = np.where(ew > 1.0e-12, ew, 1.0)
        iw_safe = np.where(iw > 1.0e-12, iw, 1.0)
        e_mask = ew > 1.0e-12
        i_mask = iw > 1.0e-12

        e_vr_mean = np.where(e_mask, e_acc["vr"] / ew_safe, 0.0)
        e_vt_mean = np.where(e_mask, e_acc["vt"] / ew_safe, 0.0)
        e_vz_mean = np.where(e_mask, e_acc["vz"] / ew_safe, 0.0)
        e_v2_mean = np.where(e_mask, e_acc["v2"] / ew_safe, 0.0)
        e_vpar_mean = np.where(e_mask, e_acc["vpar"] / ew_safe, 0.0)
        e_vpar2_mean = np.where(e_mask, e_acc["vpar2"] / ew_safe, 0.0)
        e_vperp2_mean = np.where(e_mask, e_acc["vperp2"] / ew_safe, 0.0)
        e_mu_mean = np.where(e_mask, ELECTRON_MASS_KG * (e_acc["mu"] / ew_safe), 0.0)

        u_e_sq = e_vr_mean**2 + e_vt_mean**2 + e_vz_mean**2
        t_e_ev = np.maximum(0.0, (ELECTRON_MASS_KG / (3.0 * EV_J)) * (e_v2_mean - u_e_sq))
        t_e_par_ev = np.maximum(
            0.0, (ELECTRON_MASS_KG / EV_J) * (e_vpar2_mean - e_vpar_mean**2)
        )
        t_e_perp_ev = np.maximum(
            0.0,
            (ELECTRON_MASS_KG / (2.0 * EV_J))
            * np.maximum(0.0, e_vperp2_mean - (u_e_sq - e_vpar_mean**2)),
        )

        v_ir_m_s = np.where(i_mask, i_acc["vr"] / iw_safe, 0.0)
        v_it_m_s = np.where(i_mask, i_acc["vt"] / iw_safe, 0.0)
        v_iz_m_s = np.where(i_mask, i_acc["vz"] / iw_safe, 0.0)

        # Azimuthal current density J_theta = -e n_e u_{e,theta} + e n_i u_{i,theta}
        j_theta_a_m2 = ELEMENTARY_CHARGE_C * (n_i_m3 * v_it_m_s - n_e_m3 * e_vt_mean)

        # Centerline profiles (paraxial core average over r <= 0.4 R_0 for low statistical noise)
        i_core = max(1, min(self.nr, round(0.40 * self.config.r_throat_m / self.dr)))
        e_core_w = np.sum(ew[: i_core + 1, :], axis=0)
        i_core_w = np.sum(iw[: i_core + 1, :], axis=0)
        e_core_safe = np.where(e_core_w > 1.0e-12, e_core_w, 1.0)
        i_core_safe = np.where(i_core_w > 1.0e-12, i_core_w, 1.0)

        phi_axis = phi_v[0, :].copy()
        j_peak = int(np.argmax(phi_axis[: max(3, min(self.nz // 6, 8))]))
        phi_throat_peak = float(phi_axis[j_peak])
        delta_phi_axis = phi_throat_peak - phi_axis
        ne_axis = np.sum(n_e_m3[: i_core + 1, :] * vol_cic[: i_core + 1, :], axis=0) / np.sum(
            vol_cic[: i_core + 1, :], axis=0
        )
        ni_axis = np.sum(n_i_m3[: i_core + 1, :] * vol_cic[: i_core + 1, :], axis=0) / np.sum(
            vol_cic[: i_core + 1, :], axis=0
        )
        viz_axis = np.where(
            i_core_w > 1.0e-12, np.sum(i_acc["vz"][: i_core + 1, :], axis=0) / i_core_safe, 0.0
        )
        mach_axis = viz_axis / self.cs0

        te_axis = np.where(
            e_core_w > 1.0e-12,
            np.sum(t_e_ev[: i_core + 1, :] * ew[: i_core + 1, :], axis=0) / e_core_safe,
            0.0,
        )
        te_perp_axis = np.where(
            e_core_w > 1.0e-12,
            np.sum(t_e_perp_ev[: i_core + 1, :] * ew[: i_core + 1, :], axis=0) / e_core_safe,
            0.0,
        )
        te_par_axis = np.where(
            e_core_w > 1.0e-12,
            np.sum(t_e_par_ev[: i_core + 1, :] * ew[: i_core + 1, :], axis=0) / e_core_safe,
            0.0,
        )
        mu_axis = np.where(
            e_core_w > 1.0e-12,
            np.sum(e_mu_mean[: i_core + 1, :] * ew[: i_core + 1, :], axis=0) / e_core_safe,
            0.0,
        )

        polytropic = fit_polytropic_exponent(
            ne_axis,
            te_axis,
            delta_phi_axis,
            te0_ev=self.config.te0_ev,
            z_m=self.z_m,
            l_z_m=self.config.l_z_m,
        )
        thrust_det = compute_nozzle_thrust_and_detachment(
            self.r_m,
            self.z_m,
            n_e_m3,
            n_i_m3,
            t_e_par_ev,
            v_iz_m_s,
            v_ir_m_s,
            j_theta_a_m2,
            self.br_2d,
            self.bz_2d,
            self.psi_2d,
            r_throat_m=self.config.r_throat_m,
            ion_mass_kg=self.m_i,
            ti0_ev=self.config.ti0_ev,
        )

        # Averaging-window current-free balance
        final_cum = self.cum_counters_i64.numpy()
        final_step = int(self.state_i32.numpy()[0])
        if have_avg_start and final_step > avg_step_start:
            dt_avg = (final_step - avg_step_start) * self.config.dt_s
            i_e_out_avg = float(final_cum[0] - avg_e_out_start) * self.macro_weight * ELEMENTARY_CHARGE_C / dt_avg
            i_i_out_avg = float(final_cum[1] - avg_i_out_start) * self.macro_weight * ELEMENTARY_CHARGE_C / dt_avg
        else:
            i_e_out_avg = hist_ie_out[-1] if hist_ie_out else 0.0
            i_i_out_avg = hist_ii_out[-1] if hist_ii_out else 0.0

        j_ex_85 = max(1, min(self.nz - 1, round(0.85 * self.nz)))
        j_th_1 = min(2, self.nz)
        m_throat = float(mach_axis[j_th_1])
        m_exit = float(mach_axis[j_ex_85])
        m_peak = float(np.max(mach_axis[1 : self.nz]))
        delta_phi_total = float(delta_phi_axis[j_ex_85])
        norm_delta_phi = delta_phi_total / self.config.te0_ev
        te_throat = float(te_axis[j_th_1])
        te_exit = float(te_axis[j_ex_85])
        te_perp_throat = float(te_perp_axis[j_th_1])
        te_perp_exit = float(te_perp_axis[j_ex_85])

        mean_total_particles = sum_active_particles / max(n_particle_samples, 1)
        steps_per_sec = float(total_steps) / max(elapsed_s, 1.0e-9)
        ns_per_pstep = (
            (elapsed_s * 1.0e9) / max(float(total_steps) * mean_total_particles, 1.0)
        )

        centerline: dict[str, np.ndarray] = {
            "z_mm": self.z_m * 1.0e3,
            "phi_v": phi_axis,
            "delta_phi_v": delta_phi_axis,
            "norm_delta_phi": delta_phi_axis / self.config.te0_ev,
            "n_e_m3": ne_axis,
            "n_i_m3": ni_axis,
            "ln_n0_over_n": np.log(np.maximum(ne_axis[j_th_1], 1.0) / np.maximum(ne_axis, 1.0)),
            "v_iz_kms": viz_axis * 1.0e-3,
            "mach": mach_axis,
            "t_e_ev": te_axis,
            "t_e_perp_ev": te_perp_axis,
            "t_e_par_ev": te_par_axis,
            "mu_j_per_t": mu_axis,
            "b_z_mt": self.bz_2d[0, :] * 1.0e3,
        }

        summary: dict[str, Any] = {
            "propellant": self.config.propellant,
            "bohm_speed_kms": self.cs0 * 1.0e-3,
            "phi_throat_v": phi_throat_peak,
            "delta_phi_exit_v": delta_phi_total,
            "norm_delta_phi_exit": norm_delta_phi,
            "mach_throat": m_throat,
            "mach_exit": m_exit,
            "mach_peak": m_peak,
            "v_iz_exit_kms": float(viz_axis[j_ex_85] * 1.0e-3),
            "t_e_throat_ev": te_throat,
            "t_e_exit_ev": te_exit,
            "t_e_perp_throat_ev": te_perp_throat,
            "t_e_perp_exit_ev": te_perp_exit,
            "gamma_e_temp_fit": polytropic["gamma_e_temp_fit"],
            "gamma_e_potential_fit": polytropic["gamma_e_potential_fit"],
            "gamma_e_effective": polytropic["gamma_e_effective"],
            "polytropic_potential_r2": polytropic["potential_r2"],
            "i_e_out_a": i_e_out_avg,
            "i_i_out_a": i_i_out_avg,
            "current_balance_ratio": i_e_out_avg / max(i_i_out_avg, 1.0e-12),
            "e_reflected_total": int(final_cum[2]),
            "pairs_injected_total": int(final_cum[5]),
            "poisson_residual_rel": poisson_res,
            "charge_conservation_e_rel": charge_cons["e_rel_error"],
            "charge_conservation_i_rel": charge_cons["i_rel_error"],
            **thrust_det,
        }

        performance: dict[str, Any] = {
            "total_steps": int(total_steps),
            "duration_us": float(total_steps * self.config.dt_s * 1.0e6),
            "elapsed_s": float(elapsed_s),
            "steps_per_sec": float(steps_per_sec),
            "ms_per_step": float(1.0e3 / max(steps_per_sec, 1.0e-9)),
            "mean_total_particles": float(mean_total_particles),
            "ns_per_particle_step": float(ns_per_pstep),
            "particle_steps_per_sec": float(steps_per_sec * mean_total_particles),
            "graph_captures": int(self.graph_captures),
            "compactions": int(self.compactions),
            "macro_weight": float(self.macro_weight),
            "pairs_per_step": float(self.pairs_per_step),
            "avg_samples": int(n_avg_samples),
        }

        history: dict[str, np.ndarray] = {
            "time_s": np.asarray(hist_t, dtype=np.float64),
            "phi_throat_v": np.asarray(hist_phi0, dtype=np.float64),
            "n_e_particles": np.asarray(hist_ne, dtype=np.int64),
            "n_i_particles": np.asarray(hist_ni, dtype=np.int64),
            "i_e_out_a": np.asarray(hist_ie_out, dtype=np.float64),
            "i_i_out_a": np.asarray(hist_ii_out, dtype=np.float64),
            "mach_exit": np.asarray(hist_m_exit, dtype=np.float64),
        }

        return MagneticNozzleResult(
            config=self.config,
            device=self.device_str,
            total_steps=int(total_steps),
            duration_s=float(total_steps * self.config.dt_s),
            elapsed_s=float(elapsed_s),
            r_m=self.r_m.copy(),
            z_m=self.z_m.copy(),
            phi_v=phi_v,
            n_e_m3=n_e_m3,
            n_i_m3=n_i_m3,
            t_e_ev=t_e_ev,
            t_e_perp_ev=t_e_perp_ev,
            t_e_par_ev=t_e_par_ev,
            v_iz_kms=v_iz_m_s * 1.0e-3,
            v_ir_kms=v_ir_m_s * 1.0e-3,
            j_theta_a_m2=j_theta_a_m2,
            b_r_t=self.br_2d.copy(),
            b_z_t=self.bz_2d.copy(),
            psi=self.psi_2d.copy(),
            centerline=centerline,
            summary=summary,
            magnetic_divergence=dict(self.magnetic_divergence),
            history=history,
            performance=performance,
        )
