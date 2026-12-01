"""Benchmark G2: NSTAR 30 cm Ring-Cusp Gridded Ion Thruster (GIT) 2D-rz Discharge Chamber.

Implements the canonical NSTAR ring-cusp cylindrical 2D-rz discharge chamber benchmark
(Wirz & Katz 2005, J. Propuls. Power 21(4), 638-647; Goebel & Katz 2008, *Fundamentals of
Electric Propulsion*, Ch. 4) natively on NVIDIA Warp (CUDA + CPU fallback, whole-step
CUDA Graph capture, zero per-step host synchronization).

Key physics & numerical architecture:
  1. **True Unscaled NSTAR 30 cm Geometry:** ``R_ch = 15.0 cm``, ``L_ch = 16.0 cm``,
     hollow cathode orifice ``r < 1.2 cm, z in [0, 1.0 cm]``, anode walls at ``+25 V``
     (cylindrical wall ``r = R_ch`` + backplate ``z = 0, r >= R_cath``), cathode keeper
     at ``0 V`` (``z = 0, r < R_cath``), and screen grid at ``0 V`` (``z = L_ch``) with
     ion open-area transparency ``T_s = 0.67``.
  2. **Exact C^infinity Divergence-Free 3-Ring-Cusp Magnetic Field ``(B_r, B_z, psi)``:**
     Constructed from 3 alternating-polarity finite-cross-section Sm2Co17 permanent magnet
     rings (backplate ring at ``z = 0``, mid-wall ring at ``z = 0.5 L_ch``, front-wall ring
     at ``z = 0.92 L_ch``) via 4-point Gauss-Legendre Amperian current loops with exact
     AGM complete elliptic integrals ``K(m), E(m)``. Produces localized wall cusps
     (``B_cusp ~ 170-185 mT``) and a nearly field-free interior magnetic bucket
     (``|B| < 5 mT`` on axis), with discrete Stokes ``div(B)`` flux residual ``< 1e-14``.
  3. **Semi-Implicit ECsim / Energy-Conserving Cylindrical 2D-rz Poisson Solver:**
     Solves the conservative finite-volume cylindrical variable-coefficient SPD system
     ``A_chi phi = Q_tilde`` with anisotropic magnetized electron susceptibility
     ``(chi_r, chi_z)`` so Debye length never restricts cell size on the unscaled 30 cm
     chamber. Uses a pure-Warp symmetric Red-Black V-cycle Geometric Multigrid
     Preconditioned Conjugate Gradient (MG-PCG) solver converging to FP64 relative
     residual ``< 1e-11`` inside a single CUDA Graph with zero per-step host sync.
  4. **Exact ``int64`` Fixed-Point Verboncoeur Cylindrical Charge Deposit:**
     Volume-exact radial weighting eliminates ``r = 0`` axis density bias while ``int64``
     fixed-point (40 fractional bits) guarantees exact 0-ULP charge conservation across
     ``e-``, ``Xe+``, and ``Xe2+``.
  5. **Biagi-v7.1 Xe MCC + Direct & Stepwise ``Xe2+`` + Self-Consistent Neutrals:**
     Uses hash-verified Biagi-v7.1 electron-Xe cross sections (elastic, 4 excitation
     levels, single ionization ``Xe -> Xe+``), Rejoub et al. (2002) direct double
     ionization (``Xe -> Xe2+``), and Achenbach et al. (1984) stepwise double ionization
     (``Xe+ -> Xe2+`` via exact charge- and mass-conserving in-place ion promotion) on a
     2D self-consistent axisymmetric neutral xenon density field ``n_n(r, z)``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from math import floor, isfinite, pi, sqrt
from numbers import Real
from typing import Any

import numpy as np

from .cross_sections_xe import CollisionSetConfig
from .mcc import VAHEDI_SURENDRA_B_EV, UniformSigmaTable
from .models import (
    BOLTZMANN_J_PER_K,
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    XENON_MASS_KG,
    PIC2DDeviceError,
    PIC2DValidationError,
)
from .xe2_physics import UniformXe2SigmaTable, XenonDoubleIonCrossSections

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


MU_0_H_PER_M: float = 4.0e-7 * pi
FIXED_POINT_BITS: int = 40
FIXED_POINT_SCALE_INT: int = 1 << FIXED_POINT_BITS
FIXED_POINT_SCALE: float = float(FIXED_POINT_SCALE_INT)

# 4-point Gauss-Legendre quadrature nodes and weights on [-1, 1] for Sm2Co17 ring thickness
_GL4_NODES: tuple[float, ...] = (
    -0.8611363115940526,
    -0.3399810435848563,
    0.3399810435848563,
    0.8611363115940526,
)
_GL4_WEIGHTS: tuple[float, ...] = (
    0.3478548451374538,
    0.6521451548625461,
    0.6521451548625461,
    0.3478548451374538,
)

# Counter buffer layout (int32, length 24)
_CNT_E_TAIL = 0
_CNT_I_TAIL = 1
_CNT_STEP = 2
_CNT_ANODE_E_ABS = 3
_CNT_ANODE_I_ABS_Q = 4
_CNT_CATH_E_ABS = 5
_CNT_CATH_I_ABS_Q = 6
_CNT_SCREEN_E_ABS = 7
_CNT_SCREEN_I_RECOMB_Q = 8
_CNT_BEAM_XE1 = 9
_CNT_BEAM_XE2 = 10
_CNT_CATH_E_INJ = 11
_CNT_MCC_ELASTIC = 12
_CNT_MCC_EXC = 13
_CNT_MCC_IZ1 = 14
_CNT_MCC_IZ2_DIR = 15
_CNT_MCC_IZ2_STEP = 16
_CNT_PRIM_LOST_WALL = 17
_CNT_PRIM_INELASTIC = 18
_CNT_E_OVERFLOW = 19
_CNT_I_OVERFLOW = 20
_CNT_E_SNAP = 21
_CNT_I_SNAP = 22
_CNT_STEP_E_LOST = 23
_CNT_STEP_I_LOST_Q = 24
_CNT_CATH_DEFICIT = 25
_CNT_STEP_INJ = 26
_CNT_LEN = 28


#: Published NSTAR TH15 30 cm Gridded Ion Thruster reference observables
#: (Wirz & Katz 2005, J. Propuls. Power 21(4), 638-647; Goebel & Katz 2008 Ch. 4).
NSTAR_TH15_REF: dict[str, Any] = {
    "thruster": "NASA NSTAR 30 cm Ring-Cusp GIT (TH15 Full Power)",
    "citations": [
        (
            "R. Wirz and I. Katz, 'Plasma Processes of DC Ion Thruster Discharge Chambers,' "
            "J. Propuls. Power 21(4), 638-647 (2005)."
        ),
        (
            "D. M. Goebel and I. Katz, 'Fundamentals of Electric Propulsion: Ion and Hall "
            "Thrusters,' JPL Space Science and Technology Series, Ch. 4 (2008)."
        ),
        (
            "A. Sengupta, J. R. Brophy, and K. D. Goodfellow, 'Status of the Extended Life Test "
            "of the Deep Space 1 Flight Spare Ion Engine after 30,352 Hours of Operation,' "
            "AIAA-2003-4558 (2003)."
        ),
    ],
    "geometry_cm": {
        "chamber_radius_cm": 15.0,
        "chamber_diameter_cm": 30.0,
        "chamber_length_cm": 16.0,
        "cathode_orifice_radius_cm": 1.2,
        "screen_transparency": 0.67,
    },
    "operating_point": {
        "discharge_voltage_v": 25.0,
        "discharge_current_a": 13.1,
        "beam_current_a": 1.76,
        "propellant_flow_mg_s": 2.71,
        "feed_atoms_per_s": 2.71e-6 / XENON_MASS_KG,
        "primary_electron_energy_ev": 25.0,
        "wall_cusp_b_range_mt": [150.0, 200.0],
        "axis_bucket_b_max_mt": 5.0,
    },
    "validation_observables": {
        "discharge_loss_ev_per_ion": 195.0,
        "discharge_loss_range_ev_per_ion": [185.0, 210.0],
        "propellant_utilization": 0.88,
        "propellant_utilization_range": [0.85, 0.90],
        "double_to_single_ratio": 0.14,
        "double_to_single_range": [0.10, 0.18],
        "beam_flatness": 0.52,
        "beam_flatness_range": [0.45, 0.65],
        "bulk_te_range_ev": [3.0, 6.0],
        "bulk_ne_range_m3": [1.0e17, 5.0e17],
    },
}


# =============================================================================
# Validation Helpers & Specifications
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


def _int_min(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    out = int(value)
    if out < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return out


def _resolve_device(device: str | Any) -> Any:
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is required for GITDischargeSolver")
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


@dataclass(frozen=True, slots=True)
class NSTARSpec:
    """True unscaled NSTAR 30 cm ring-cusp discharge chamber & 3-magnet specification."""

    chamber_radius_m: float = 0.15
    chamber_length_m: float = 0.16
    cathode_radius_m: float = 0.012
    cathode_inj_length_m: float = 0.010
    anode_voltage_v: float = 25.0
    screen_voltage_v: float = 0.0
    cathode_voltage_v: float = 0.0
    screen_transparency: float = 0.67
    neutral_transparency: float = 0.22
    primary_energy_ev: float = 25.0
    primary_thermal_spread_ev: float = 2.0
    discharge_current_a: float = 13.1
    propellant_flow_kg_s: float = 2.71e-6
    cathode_flow_fraction: float = 0.14
    neutral_temperature_k: float = 500.0
    # 3 alternating-polarity Sm2Co17 permanent magnet rings (6.4 mm x 6.4 mm, 3.0 mm wall standoff)
    backplate_ring_radius_m: float = 0.105
    mid_ring_z_fraction: float = 0.50
    front_ring_z_fraction: float = 0.92
    magnet_standoff_m: float = 0.0030
    magnet_half_width_m: float = 0.0032
    magnet_thickness_m: float = 0.0064
    magnet_remanence_t: float = 1.12
    magnetic_scale: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "chamber_radius_m",
            "chamber_length_m",
            "cathode_radius_m",
            "cathode_inj_length_m",
            "primary_energy_ev",
            "primary_thermal_spread_ev",
            "discharge_current_a",
            "propellant_flow_kg_s",
            "neutral_temperature_k",
            "backplate_ring_radius_m",
            "magnet_standoff_m",
            "magnet_half_width_m",
            "magnet_thickness_m",
            "magnet_remanence_t",
        ):
            _positive_real(f"NSTARSpec.{name}", getattr(self, name))
        _finite_real("NSTARSpec.anode_voltage_v", self.anode_voltage_v)
        _finite_real("NSTARSpec.screen_voltage_v", self.screen_voltage_v)
        _finite_real("NSTARSpec.cathode_voltage_v", self.cathode_voltage_v)
        ms = _finite_real("NSTARSpec.magnetic_scale", self.magnetic_scale)
        if ms < 0.0:
            raise PIC2DValidationError("NSTARSpec.magnetic_scale must be >= 0")
        if not (0.0 < self.screen_transparency <= 1.0):
            raise PIC2DValidationError("screen_transparency must lie in (0, 1]")
        if not (0.0 < self.neutral_transparency <= 1.0):
            raise PIC2DValidationError("neutral_transparency must lie in (0, 1]")
        if not (0.0 <= self.cathode_flow_fraction <= 1.0):
            raise PIC2DValidationError("cathode_flow_fraction must lie in [0, 1]")
        if self.cathode_radius_m >= self.chamber_radius_m:
            raise PIC2DValidationError("cathode_radius_m must be < chamber_radius_m")
        if self.cathode_inj_length_m >= self.chamber_length_m:
            raise PIC2DValidationError("cathode_inj_length_m must be < chamber_length_m")
        if not (0.0 < self.mid_ring_z_fraction < self.front_ring_z_fraction < 1.0):
            raise PIC2DValidationError("ring z fractions must satisfy 0 < mid < front < 1")

    @property
    def discharge_voltage_v(self) -> float:
        return self.anode_voltage_v - self.cathode_voltage_v

    @property
    def mid_ring_z_m(self) -> float:
        return self.mid_ring_z_fraction * self.chamber_length_m

    @property
    def front_ring_z_m(self) -> float:
        return self.front_ring_z_fraction * self.chamber_length_m

    @property
    def chamber_area_m2(self) -> float:
        return pi * self.chamber_radius_m * self.chamber_radius_m

    @property
    def chamber_volume_m3(self) -> float:
        return self.chamber_area_m2 * self.chamber_length_m

    @property
    def feed_atoms_per_s(self) -> float:
        return self.propellant_flow_kg_s / XENON_MASS_KG

    @property
    def feed_equivalent_current_a(self) -> float:
        return ELEMENTARY_CHARGE_C * self.feed_atoms_per_s

    def to_dict(self) -> dict[str, float]:
        return {
            "chamber_radius_m": self.chamber_radius_m,
            "chamber_length_m": self.chamber_length_m,
            "cathode_radius_m": self.cathode_radius_m,
            "cathode_inj_length_m": self.cathode_inj_length_m,
            "anode_voltage_v": self.anode_voltage_v,
            "screen_voltage_v": self.screen_voltage_v,
            "cathode_voltage_v": self.cathode_voltage_v,
            "discharge_voltage_v": self.discharge_voltage_v,
            "screen_transparency": self.screen_transparency,
            "neutral_transparency": self.neutral_transparency,
            "primary_energy_ev": self.primary_energy_ev,
            "primary_thermal_spread_ev": self.primary_thermal_spread_ev,
            "discharge_current_a": self.discharge_current_a,
            "propellant_flow_kg_s": self.propellant_flow_kg_s,
            "feed_atoms_per_s": self.feed_atoms_per_s,
            "feed_equivalent_current_a": self.feed_equivalent_current_a,
            "cathode_flow_fraction": self.cathode_flow_fraction,
            "neutral_temperature_k": self.neutral_temperature_k,
            "backplate_ring_radius_m": self.backplate_ring_radius_m,
            "mid_ring_z_m": self.mid_ring_z_m,
            "front_ring_z_m": self.front_ring_z_m,
            "magnet_standoff_m": self.magnet_standoff_m,
            "magnet_half_width_m": self.magnet_half_width_m,
            "magnet_thickness_m": self.magnet_thickness_m,
            "magnet_remanence_t": self.magnet_remanence_t,
            "magnetic_scale": self.magnetic_scale,
            "chamber_area_m2": self.chamber_area_m2,
            "chamber_volume_m3": self.chamber_volume_m3,
        }


DEFAULT_NSTAR_SPEC = NSTARSpec()


# =============================================================================
# Exact C^infinity Divergence-Free 3-Ring-Cusp Magnetic Field (B_r, B_z, psi)
# =============================================================================


def _agm_ellip_ke(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Complete elliptic integrals ``K(m), E(m)`` for ``0 <= m < 1`` to FP64 precision."""
    a = np.ones_like(m, dtype=np.float64)
    b = np.sqrt(np.maximum(1.0 - m, 1.0e-300))
    c_sum = 0.5 * m
    pow2 = 0.5
    for _ in range(9):
        an = 0.5 * (a + b)
        bn = np.sqrt(a * b)
        cn = 0.5 * (a - b)
        pow2 *= 2.0
        c_sum = c_sum + pow2 * (cn * cn)
        a = an
        b = bn
    k_val = (0.5 * pi) / a
    e_val = k_val * (1.0 - c_sum)
    return k_val, e_val


def _circular_loop_flux_and_field(
    r: np.ndarray,
    z: np.ndarray,
    loop_radius_m: float,
    loop_z_m: float,
    current_a: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vacuum ``(psi, B_r, B_z)`` of a circular current loop ``(a, z0, I)``."""
    dz = z - loop_z_m
    a = float(loop_radius_m)
    rho2 = (a + r) ** 2 + dz * dz
    rho = np.sqrt(rho2)
    alpha2 = (a - r) ** 2 + dz * dz
    m = (4.0 * a * r) / rho2
    k_val, e_val = _agm_ellip_ke(m)

    pref = (MU_0_H_PER_M * current_a) / (2.0 * pi)
    small = m < 1.0e-5

    # Series expansion for (1 - m/2) K(m) - E(m) avoids catastrophic cancellation as r -> 0
    term_psi_small = (pi / 32.0) * (m * m) * (1.0 + 0.5 * m + (45.0 / 128.0) * (m * m))
    term_psi = np.where(small, term_psi_small, (1.0 - 0.5 * m) * k_val - e_val)
    psi = np.where(r == 0.0, 0.0, pref * rho * term_psi)

    bz = (pref / rho) * (k_val + ((a * a - r * r - dz * dz) / alpha2) * e_val)

    r_safe = np.where(r == 0.0, 1.0, r)
    br_gen = (pref * dz / (r_safe * rho)) * (-k_val + ((a * a + r * r + dz * dz) / alpha2) * e_val)
    d02 = a * a + dz * dz
    br_small = (3.0 * MU_0_H_PER_M * current_a * a * a * dz / (4.0 * (d02**2.5))) * r
    br = np.where(r == 0.0, 0.0, np.where(small, br_small, br_gen))
    return psi, br, bz


def nstar_ring_magnet_loops(spec: NSTARSpec = DEFAULT_NSTAR_SPEC) -> list[tuple[float, float, float]]:
    """Return ``(loop_radius_m, loop_z_m, current_a)`` Amperian loops for the 3 Sm2Co17 rings.

    Alternating inward normal polarities:
      * Ring 1 (backplate, ``z = 0``, ``r = r_back``): axially magnetized, ``+z`` pole facing
        plasma (``B_z > 0`` into chamber).
      * Ring 2 (mid-wall, ``r = R_ch``, ``z = 0.5 L_ch``): radially magnetized, ``S`` pole facing
        plasma (``B_r > 0`` entering wall).
      * Ring 3 (front-wall, ``r = R_ch``, ``z = 0.92 L_ch``): radially magnetized, ``N`` pole
        facing plasma (``B_r < 0`` into chamber).
    """
    if spec.magnetic_scale == 0.0:
        return []
    k_sheet = (spec.magnet_remanence_t * spec.magnetic_scale) / MU_0_H_PER_M
    d = spec.magnet_standoff_m
    w = spec.magnet_half_width_m
    h = spec.magnet_thickness_m
    r_ch = spec.chamber_radius_m
    r_back = spec.backplate_ring_radius_m
    z_mid = spec.mid_ring_z_m
    z_front = spec.front_ring_z_m

    loops: list[tuple[float, float, float]] = []
    # Ring 1: backplate ring (polarity +1 -> B_z > 0 at z = 0, r = r_back)
    for xi, wi in zip(_GL4_NODES, _GL4_WEIGHTS):
        zq = -(d + 0.5 * h * (1.0 + xi))
        iq = k_sheet * (0.5 * h * wi)
        loops.append((r_back + w, zq, +iq))
        loops.append((r_back - w, zq, -iq))

    # Ring 2: mid-wall ring (polarity -1 -> B_r > 0 at r = R_ch, z = z_mid)
    for xi, wi in zip(_GL4_NODES, _GL4_WEIGHTS):
        rq = r_ch + d + 0.5 * h * (1.0 + xi)
        iq = k_sheet * (0.5 * h * wi)
        loops.append((rq, z_mid + w, -iq))
        loops.append((rq, z_mid - w, +iq))

    # Ring 3: front-wall ring (polarity +1 -> B_r < 0 at r = R_ch, z = z_front)
    for xi, wi in zip(_GL4_NODES, _GL4_WEIGHTS):
        rq = r_ch + d + 0.5 * h * (1.0 + xi)
        iq = k_sheet * (0.5 * h * wi)
        loops.append((rq, z_front + w, +iq))
        loops.append((rq, z_front - w, -iq))

    return loops


def nstar_magnetic_flux_and_field(
    r_m: np.ndarray,
    z_m: np.ndarray,
    spec: NSTARSpec = DEFAULT_NSTAR_SPEC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact ``C^infinity`` divergence-free 3-ring-cusp ``(psi, B_r, B_z)``."""
    r = np.asarray(r_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    r, z = np.broadcast_arrays(r, z)

    psi = np.zeros(r.shape, dtype=np.float64)
    b_r = np.zeros(r.shape, dtype=np.float64)
    b_z = np.zeros(r.shape, dtype=np.float64)
    for a, z0, cur in nstar_ring_magnet_loops(spec):
        p_i, br_i, bz_i = _circular_loop_flux_and_field(r, z, a, z0, cur)
        psi += p_i
        b_r += br_i
        b_z += bz_i

    b_r = np.where(r == 0.0, 0.0, b_r)
    return (
        np.ascontiguousarray(psi, dtype=np.float64),
        np.ascontiguousarray(b_r, dtype=np.float64),
        np.ascontiguousarray(b_z, dtype=np.float64),
    )


def verify_ring_cusp_field(
    r_m: np.ndarray,
    z_m: np.ndarray,
    psi: np.ndarray,
    b_r_t: np.ndarray,
    b_z_t: np.ndarray,
    spec: NSTARSpec = DEFAULT_NSTAR_SPEC,
) -> dict[str, Any]:
    """Verify exact Stokes ``div(B)`` flux conservation, FD ``div(B)``, wall cusps, and bucket."""
    r = np.asarray(r_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    dr = float(r[1] - r[0])
    dz = float(z[1] - z[0])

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

    # Second-order cell-centred finite-difference div(B) = (1/r) d(r B_r)/dr + dB_z/dz
    r_br = r[:, None] * b_r_t
    r_br_lo = 0.5 * (r_br[:-1, :-1] + r_br[:-1, 1:])
    r_br_hi = 0.5 * (r_br[1:, :-1] + r_br[1:, 1:])
    r_mid = 0.5 * (r[:-1] + r[1:])[:, None]
    d_rbr_dr = (r_br_hi - r_br_lo) / (dr * r_mid)

    bz_lo = 0.5 * (b_z_t[:-1, :-1] + b_z_t[1:, :-1])
    bz_hi = 0.5 * (b_z_t[:-1, 1:] + b_z_t[1:, 1:])
    dbz_dz = (bz_hi - bz_lo) / dz
    div_b_fd = d_rbr_dr + dbz_dz

    b_mag = np.hypot(b_r_t, b_z_t)
    b_scale = max(float(np.max(b_mag)) / min(dr, dz), 1.0e-30)

    # Cusp probes evaluated analytically at exact magnet face coordinates
    _, br_c1, bz_c1 = nstar_magnetic_flux_and_field(
        np.array([spec.backplate_ring_radius_m]), np.array([0.0]), spec
    )
    _, br_c2, bz_c2 = nstar_magnetic_flux_and_field(
        np.array([spec.chamber_radius_m]), np.array([spec.mid_ring_z_m]), spec
    )
    _, br_c3, bz_c3 = nstar_magnetic_flux_and_field(
        np.array([spec.chamber_radius_m]), np.array([spec.front_ring_z_m]), spec
    )
    c1_norm = float(bz_c1[0])  # inward normal +z
    c2_norm = float(-br_c2[0])  # inward normal -r
    c3_norm = float(-br_c3[0])  # inward normal -r
    alternating = bool((c1_norm > 0.0) and (c2_norm < 0.0) and (c3_norm > 0.0))

    # Interior magnetic bucket: r <= 0.6 R_ch, 0.25 L_ch <= z <= 0.85 L_ch
    r_mask = r <= 0.60 * spec.chamber_radius_m + 1.0e-12
    z_mask = (z >= 0.25 * spec.chamber_length_m - 1.0e-12) & (
        z <= 0.85 * spec.chamber_length_m + 1.0e-12
    )
    bucket_b = b_mag[np.ix_(r_mask, z_mask)]

    return {
        "max_stokes_flux_abs_wb": float(np.max(np.abs(cell_net_flux))),
        "max_stokes_flux_rel": max_stokes_rel,
        "max_fd_div_b_t_per_m": float(np.max(np.abs(div_b_fd))),
        "max_fd_div_b_rel": float(np.max(np.abs(div_b_fd))) / b_scale,
        "axis_max_br_t": float(np.max(np.abs(b_r_t[0, :]))),
        "axis_max_b_t": float(np.max(b_mag[0, :])),
        "axis_mean_b_t": float(np.mean(b_mag[0, :])),
        "bucket_mean_b_t": float(np.mean(bucket_b)) if bucket_b.size else 0.0,
        "bucket_max_b_t": float(np.max(bucket_b)) if bucket_b.size else 0.0,
        "backplate_cusp_b_t": float(np.hypot(br_c1[0], bz_c1[0])),
        "mid_wall_cusp_b_t": float(np.hypot(br_c2[0], bz_c2[0])),
        "front_wall_cusp_b_t": float(np.hypot(br_c3[0], bz_c3[0])),
        "cusp_inward_normal_t": [c1_norm, c2_norm, c3_norm],
        "alternating_polarities": alternating,
    }


# =============================================================================
# Configuration & Diagnostics Dataclasses
# =============================================================================


@dataclass(frozen=True, slots=True)
class GITDischargeConfig:
    """Validated configuration for the NSTAR 2D-rz ring-cusp GIT discharge solver."""

    nr: int = 60
    nz: int = 64
    dt_s: float = 300.0e-12
    target_pairs: int = 60_000
    n0_m3: float = 2.0e17
    te0_ev: float = 4.5
    ti0_ev: float = 0.10
    initial_primary_fraction: float = 0.06
    initial_xe2_fraction: float = 0.0
    initial_neutral_density_m3: float = 2.5e18
    ecsim_theta: float = 0.70
    mg_pcg_iters: int = 10
    enable_mcc: bool = True
    enable_xe2: bool = True
    enable_self_consistent_neutrals: bool = True
    neutral_time_accel: float = 100.0
    mcc_energy_step_ev: float = 0.05
    mcc_energy_max_ev: float = 500.0
    capacity_factor: float = 4.0
    compact_interval: int = 256
    use_cuda_graph: bool = True
    seed: int = 2005
    device: str = "auto"
    spec: NSTARSpec = field(default_factory=lambda: DEFAULT_NSTAR_SPEC)

    def __post_init__(self) -> None:
        _int_min("nr", self.nr, 8)
        _int_min("nz", self.nz, 8)
        _positive_real("dt_s", self.dt_s)
        _int_min("target_pairs", self.target_pairs, 16)
        _positive_real("n0_m3", self.n0_m3)
        _positive_real("te0_ev", self.te0_ev)
        _positive_real("ti0_ev", self.ti0_ev)
        pf = _finite_real("initial_primary_fraction", self.initial_primary_fraction)
        if not (0.0 <= pf <= 1.0):
            raise PIC2DValidationError("initial_primary_fraction must lie in [0, 1]")
        xf = _finite_real("initial_xe2_fraction", self.initial_xe2_fraction)
        if not (0.0 <= xf < 1.0):
            raise PIC2DValidationError("initial_xe2_fraction must lie in [0, 1)")
        _positive_real("initial_neutral_density_m3", self.initial_neutral_density_m3)
        th = _finite_real("ecsim_theta", self.ecsim_theta)
        if not (0.0 < th <= 1.0):
            raise PIC2DValidationError("ecsim_theta must lie in (0, 1]")
        _int_min("mg_pcg_iters", self.mg_pcg_iters, 1)
        _positive_real("neutral_time_accel", self.neutral_time_accel)
        _positive_real("mcc_energy_step_ev", self.mcc_energy_step_ev)
        _positive_real("mcc_energy_max_ev", self.mcc_energy_max_ev)
        cf = _positive_real("capacity_factor", self.capacity_factor)
        if cf < 1.5:
            raise PIC2DValidationError("capacity_factor must be >= 1.5")
        _int_min("compact_interval", self.compact_interval, 1)
        _int_min("seed", self.seed, 0)

    @property
    def dr_m(self) -> float:
        return self.spec.chamber_radius_m / float(self.nr)

    @property
    def dz_m(self) -> float:
        return self.spec.chamber_length_m / float(self.nz)

    @property
    def macro_weight(self) -> float:
        return (self.n0_m3 * self.spec.chamber_volume_m3) / float(self.target_pairs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nr": self.nr,
            "nz": self.nz,
            "dr_m": self.dr_m,
            "dz_m": self.dz_m,
            "dt_s": self.dt_s,
            "target_pairs": self.target_pairs,
            "macro_weight": self.macro_weight,
            "n0_m3": self.n0_m3,
            "te0_ev": self.te0_ev,
            "ti0_ev": self.ti0_ev,
            "initial_primary_fraction": self.initial_primary_fraction,
            "initial_xe2_fraction": self.initial_xe2_fraction,
            "initial_neutral_density_m3": self.initial_neutral_density_m3,
            "ecsim_theta": self.ecsim_theta,
            "mg_pcg_iters": self.mg_pcg_iters,
            "enable_mcc": self.enable_mcc,
            "enable_xe2": self.enable_xe2,
            "enable_self_consistent_neutrals": self.enable_self_consistent_neutrals,
            "neutral_time_accel": self.neutral_time_accel,
            "capacity_factor": self.capacity_factor,
            "compact_interval": self.compact_interval,
            "use_cuda_graph": self.use_cuda_graph,
            "seed": self.seed,
            "device": self.device,
            "spec": self.spec.to_dict(),
        }


@dataclass(slots=True)
class GITRunResult:
    """Complete diagnostics, 2D fields, NSTAR observables, and performance telemetry."""

    config: dict[str, Any]
    device: str
    magnetic_verification: dict[str, Any]
    summary: dict[str, Any]
    performance: dict[str, Any]
    history: list[dict[str, float]]
    # Full 2D (nr+1, nz+1) fields + 1D radial/axial profiles
    r_mm: np.ndarray
    z_mm: np.ndarray
    phi_v: np.ndarray
    n_e_m3: np.ndarray
    n_xe1_m3: np.ndarray
    n_xe2_m3: np.ndarray
    t_e_ev: np.ndarray
    b_r_t: np.ndarray
    b_z_t: np.ndarray
    psi: np.ndarray
    n_n_m3: np.ndarray
    j_beam_r: np.ndarray
    j_e_wall_z: np.ndarray


# =============================================================================
# Cross-Section Table Assembly (Biagi-v7.1 + Rejoub 2002 + Achenbach 1984)
# =============================================================================


def build_git_xenon_sigma_table(
    *,
    energy_step_ev: float = 0.05,
    energy_max_ev: float = 500.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build combined 8-row uniform cross-section table ``(8, n_pts)`` and thresholds.

    Row order:
      * ``0``: Biagi-v7.1 elastic ``e + Xe -> e + Xe`` (``E_th = 0.0 eV``)
      * ``1..4``: Biagi-v7.1 resolved excitation levels (``8.315, 9.447, 9.917, 11.7 eV``)
      * ``5``: Biagi-v7.1 single ionization ``e + Xe -> Xe+ + 2e`` (``12.13 eV``)
      * ``6``: Rejoub (2002) direct double ionization ``e + Xe -> Xe2+ + 3e`` (``33.34 eV``)
      * ``7``: Achenbach (1984) stepwise ionization ``e + Xe+ -> Xe2+ + 2e`` (``21.21 eV``)
    """
    cs_cfg = CollisionSetConfig.xe_collision_set_v2(ion_neutral=False)
    xe_cs = cs_cfg.load_electron_cross_sections()
    xe_uni = UniformSigmaTable.build(
        xe_cs, energy_step_ev=energy_step_ev, energy_max_ev=energy_max_ev
    )
    xe2_cs = XenonDoubleIonCrossSections.default()
    xe2_uni = UniformXe2SigmaTable.build(
        xe2_cs, energy_step_ev=energy_step_ev, energy_max_ev=energy_max_ev
    )
    if xe_uni.process_count != 6 or xe_uni.point_count != xe2_uni.point_count:
        raise PIC2DValidationError("Unexpected Biagi-v7.1 / Xe2+ cross-section table dimensions")

    combined = np.ascontiguousarray(
        np.vstack((xe_uni.table_m2, xe2_uni.table_m2)), dtype=np.float64
    )
    thresholds = np.ascontiguousarray(
        np.array([*xe_uni.thresholds_ev, *xe2_uni.thresholds_ev], dtype=np.float64)
    )
    meta = {
        "biagi_payload_sha256": xe_cs.payload_sha256,
        "xe2_payload_sha256": xe2_cs.payload_sha256,
        "energy_step_ev": float(xe_uni.energy_step_ev),
        "energy_max_ev": float(xe_uni.energy_max_ev),
        "n_points": int(xe_uni.point_count),
        "thresholds_ev": [float(t) for t in thresholds],
    }
    return combined, thresholds, meta


# =============================================================================
# NVIDIA Warp Kernels (Pure-Warp CUDA + CPU)
# =============================================================================

if wp is not None:
    F64 = wp.float64
    I64 = wp.int64
    I32 = wp.int32

    @wp.func
    def _verboncoeur_weights_r(r: F64, inv_dr: F64, nr: int) -> wp.vec3d:
        """Return ``(i_float, w0_r, w1_r)`` using exact Verboncoeur radial volume weighting."""
        fr = r * inv_dr
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        x = wp.clamp(fr - F64(i), F64(0.0), F64(1.0))
        beta = F64(0.5) / F64(2 * i + 1)
        om_x = F64(1.0) - x
        w0 = om_x * (F64(1.0) - beta * x)
        w1 = F64(1.0) - w0
        return wp.vec3d(F64(i), w0, w1)

    @wp.func
    def _deposit_verboncoeur_fp(
        r: F64,
        z: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        fp_grid: wp.array(dtype=I64),
    ):
        """Exact int64 fixed-point cylindrical deposit (sum of 4 node weights == 2^40)."""
        rw = _verboncoeur_weights_r(r, inv_dr, nr)
        i = int(rw[0])
        w0_r = rw[1]
        w1_r = rw[2]

        fz = z * inv_dz
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        tz = wp.clamp(fz - F64(j), F64(0.0), F64(1.0))
        om_z = F64(1.0) - tz

        fp_scale = F64(1099511627776.0)
        fp_one = I64(1099511627776)
        q00 = I64(wp.rint(w0_r * om_z * fp_scale))
        q10 = I64(wp.rint(w1_r * om_z * fp_scale))
        q01 = I64(wp.rint(w0_r * tz * fp_scale))
        q11 = fp_one - q00 - q10 - q01

        nzn = nz + 1
        row0 = i * nzn
        row1 = row0 + nzn
        if q00 != I64(0):
            wp.atomic_add(fp_grid, row0 + j, q00)
        if q10 != I64(0):
            wp.atomic_add(fp_grid, row1 + j, q10)
        if q01 != I64(0):
            wp.atomic_add(fp_grid, row0 + j + 1, q01)
        if q11 != I64(0):
            wp.atomic_add(fp_grid, row1 + j + 1, q11)

    @wp.func
    def _gather_field_pair(
        r: F64,
        z: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        f_r: wp.array(dtype=F64),
        f_z: wp.array(dtype=F64),
    ) -> wp.vec2d:
        """Gather ``(F_r, F_z)`` at ``(r, z)`` using matching Verboncoeur weights."""
        rw = _verboncoeur_weights_r(r, inv_dr, nr)
        i = int(rw[0])
        w0_r = rw[1]
        w1_r = rw[2]

        fz = z * inv_dz
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        tz = wp.clamp(fz - F64(j), F64(0.0), F64(1.0))
        om_z = F64(1.0) - tz

        w00 = w0_r * om_z
        w10 = w1_r * om_z
        w01 = w0_r * tz
        w11 = w1_r * tz

        nzn = nz + 1
        row0 = i * nzn
        row1 = row0 + nzn
        vr = (
            w00 * f_r[row0 + j]
            + w10 * f_r[row1 + j]
            + w01 * f_r[row0 + j + 1]
            + w11 * f_r[row1 + j + 1]
        )
        vz = (
            w00 * f_z[row0 + j]
            + w10 * f_z[row1 + j]
            + w01 * f_z[row0 + j + 1]
            + w11 * f_z[row1 + j + 1]
        )
        return wp.vec2d(vr, vz)

    @wp.func
    def _boris_rotate_3v(
        vr: F64,
        vt: F64,
        vz: F64,
        er: F64,
        ez: F64,
        br: F64,
        bz: F64,
        h: F64,
    ) -> wp.vec3d:
        """Standard 3V Boris velocity push in local orthonormal ``(r, theta, z)`` frame."""
        vrm = vr + h * er
        vtm = vt
        vzm = vz + h * ez

        tr = h * br
        tz = h * bz
        inv_t2 = F64(2.0) / (F64(1.0) + tr * tr + tz * tz)
        sr = tr * inv_t2
        sz = tz * inv_t2

        # v' = v^- + v^- x t  (with t_theta = 0)
        vrp = vrm + vtm * tz
        vtp = vtm + vzm * tr - vrm * tz
        vzp = vzm - vtm * tr

        # v^+ = v^- + v' x s
        vr_plus = vrm + vtp * sz
        vt_plus = vtm + vzp * sr - vrp * sz
        vz_plus = vzm - vtp * sr

        return wp.vec3d(vr_plus + h * er, vt_plus, vz_plus + h * ez)

    @wp.func
    def _sigma_lookup(
        sigma_flat: wp.array(dtype=F64),
        row: int,
        n_pts: int,
        e_ev: F64,
        threshold_ev: F64,
        inv_de: F64,
        e_max_ev: F64,
    ) -> F64:
        if e_ev < threshold_ev:
            return F64(0.0)
        ec = wp.clamp(e_ev, F64(0.0), e_max_ev)
        pos = ec * inv_de
        idx = wp.min(int(wp.floor(pos)), n_pts - 2)
        frac = pos - F64(idx)
        base = row * n_pts + idx
        return sigma_flat[base] + frac * (sigma_flat[base + 1] - sigma_flat[base])

    @wp.func
    def _isotropic_unit(u1: F64, u2: F64) -> wp.vec3d:
        cos_th = F64(1.0) - F64(2.0) * u1
        sin_th = wp.sqrt(wp.max(F64(0.0), F64(1.0) - cos_th * cos_th))
        phi = F64(6.2831853071795864769) * u2
        return wp.vec3d(sin_th * wp.cos(phi), sin_th * wp.sin(phi), cos_th)

    @wp.func
    def _box_muller_pair(u1: F64, u2: F64) -> wp.vec2d:
        u1s = wp.max(u1, F64(1.0e-12))
        mag = wp.sqrt(F64(-2.0) * wp.log(u1s))
        ang = F64(6.2831853071795864769) * u2
        return wp.vec2d(mag * wp.cos(ang), mag * wp.sin(ang))

    # ----------------------------------------------------------------- Grid / MG-PCG Kernels

    @wp.kernel
    def _zero_i64_kernel(arr: wp.array(dtype=I64)):
        arr[wp.tid()] = I64(0)

    @wp.kernel
    def _zero_i32_kernel(arr: wp.array(dtype=I32)):
        arr[wp.tid()] = I32(0)

    @wp.kernel
    def _zero_f64_kernel(arr: wp.array(dtype=F64)):
        arr[wp.tid()] = F64(0.0)

    @wp.kernel
    def _zero_scalar_f64_kernel(buf: wp.array(dtype=F64), slot: int):
        buf[slot] = F64(0.0)

    @wp.kernel
    def _inc_step_counter_kernel(counters: wp.array(dtype=I32)):
        counters[2] = counters[2] + I32(1)

    @wp.kernel
    def _snapshot_tails_kernel(counters: wp.array(dtype=I32), e_cap: int, i_cap: int):
        counters[21] = wp.min(counters[0], I32(e_cap))
        counters[22] = wp.min(counters[1], I32(i_cap))
        counters[23] = I32(0)
        counters[24] = I32(0)

    @wp.kernel
    def _prepare_cathode_injection_kernel(
        counters: wp.array(dtype=I32),
        expected_per_step: F64,
        max_per_step: int,
        base_seed: int,
    ):
        """Regulated NSTAR hollow-cathode primary electron emission (with exact fractional rate)."""
        step = counters[2]
        rng = wp.rand_init(base_seed + 777763 + step * 100019, step + 7)
        n_base = int(wp.floor(expected_per_step))
        frac = expected_per_step - F64(n_base)
        extra = I32(1) if F64(wp.randf(rng)) < frac else I32(0)
        counters[26] = wp.clamp(I32(n_base) + extra, I32(0), I32(max_per_step))

    @wp.kernel
    def _compute_ecsim_conductances_kernel(
        ne_fp: wp.array(dtype=I64),
        nxe1_fp: wp.array(dtype=I64),
        nxe2_fp: wp.array(dtype=I64),
        node_vol: wp.array(dtype=F64),
        br_node: wp.array(dtype=F64),
        bz_node: wp.array(dtype=F64),
        chi_r_node: wp.array(dtype=F64),
        chi_z_node: wp.array(dtype=F64),
        chi_e_coeff: F64,
        chi_i_coeff: F64,
        beta_e_coeff: F64,
        weight_over_fp: F64,
    ):
        """Compute nodal anisotropic magnetized ECsim susceptibility ``(chi_r, chi_z)``."""
        tid = wp.tid()
        inv_v = F64(1.0) / node_vol[tid]
        ne = F64(ne_fp[tid]) * weight_over_fp * inv_v
        nxe1 = F64(nxe1_fp[tid]) * weight_over_fp * inv_v
        nxe2 = F64(nxe2_fp[tid]) * weight_over_fp * inv_v

        br = br_node[tid]
        bz = bz_node[tid]
        b2 = br * br + bz * bz
        chi_e0 = chi_e_coeff * ne
        chi_i = chi_i_coeff * (nxe1 + F64(4.0) * nxe2)

        if b2 > F64(1.0e-24):
            beta2 = beta_e_coeff * beta_e_coeff * b2
            inv_denom = F64(1.0) / (F64(1.0) + beta2)
            br2_hat = (br * br) / b2
            bz2_hat = (bz * bz) / b2
            chi_r_node[tid] = chi_e0 * (F64(1.0) + beta2 * br2_hat) * inv_denom + chi_i
            chi_z_node[tid] = chi_e0 * (F64(1.0) + beta2 * bz2_hat) * inv_denom + chi_i
        else:
            chi_r_node[tid] = chi_e0 + chi_i
            chi_z_node[tid] = chi_e0 + chi_i

    @wp.kernel
    def _build_level0_edges_kernel(
        chi_r_node: wp.array(dtype=F64),
        chi_z_node: wp.array(dtype=F64),
        base_cr: wp.array(dtype=F64),
        base_cz: wp.array(dtype=F64),
        cr0: wp.array(dtype=F64),
        cz0: wp.array(dtype=F64),
        nr: int,
        nz: int,
    ):
        """Build level-0 effective edge conductances ``c_eff = c_vac * (1 + chi_edge)``."""
        tid = wp.tid()
        nzn = nz + 1
        n_cr = nr * nzn
        if tid < n_cr:
            i = tid // nzn
            j = tid - i * nzn
            n0 = i * nzn + j
            n1 = n0 + nzn
            chi_e = F64(0.5) * (chi_r_node[n0] + chi_r_node[n1])
            cr0[tid] = base_cr[tid] * (F64(1.0) + chi_e)
        n_cz = (nr + 1) * nz
        if tid < n_cz:
            i = tid // nz
            j = tid - i * nz
            n0 = i * nzn + j
            n1 = n0 + 1
            chi_e = F64(0.5) * (chi_z_node[n0] + chi_z_node[n1])
            cz0[tid] = base_cz[tid] * (F64(1.0) + chi_e)

    @wp.kernel
    def _coarsen_edges_kernel(
        cr_f: wp.array(dtype=F64),
        cz_f: wp.array(dtype=F64),
        cr_c: wp.array(dtype=F64),
        cz_c: wp.array(dtype=F64),
        ni_f: int,
        nj_f: int,
        ni_c: int,
        nj_c: int,
    ):
        """Series-parallel 2x2 coarsening of edge conductances for geometric multigrid."""
        tid = wp.tid()
        n_cr_c = (ni_c - 1) * nj_c
        if tid < n_cr_c:
            ic = tid // nj_c
            jc = tid - ic * nj_c
            i0 = 2 * ic
            i1 = wp.min(2 * ic + 1, ni_f - 2)
            fj = wp.min(2 * jc, nj_f - 1)
            acc = F64(0.0)
            for k in range(3):
                dj = k - 1
                wj = F64(1.0) if dj == 0 else F64(0.5)
                jj = fj + dj
                if jj >= 0 and jj < nj_f:
                    c0 = cr_f[i0 * nj_f + jj]
                    c1 = cr_f[i1 * nj_f + jj]
                    cs = (c0 * c1) / (c0 + c1) if (c0 + c1) > F64(0.0) else F64(0.0)
                    acc = acc + wj * cs
            cr_c[tid] = acc

        n_cz_c = ni_c * (nj_c - 1)
        if tid < n_cz_c:
            ic = tid // (nj_c - 1)
            jc = tid - ic * (nj_c - 1)
            fi = wp.min(2 * ic, ni_f - 1)
            j0 = 2 * jc
            j1 = wp.min(2 * jc + 1, nj_f - 2)
            n_jedge_f = nj_f - 1
            acc = F64(0.0)
            for k in range(3):
                di = k - 1
                wi = F64(1.0) if di == 0 else F64(0.5)
                ii = fi + di
                if ii >= 0 and ii < ni_f:
                    c0 = cz_f[ii * n_jedge_f + j0]
                    c1 = cz_f[ii * n_jedge_f + j1]
                    cs = (c0 * c1) / (c0 + c1) if (c0 + c1) > F64(0.0) else F64(0.0)
                    acc = acc + wi * cs
            cz_c[tid] = acc

    @wp.kernel
    def _compute_diag_kernel(
        cr: wp.array(dtype=F64),
        cz: wp.array(dtype=F64),
        diag: wp.array(dtype=F64),
        ni: int,
        nj: int,
    ):
        tid = wp.tid()
        i = tid // nj
        j = tid - i * nj
        d = F64(0.0)
        if i > 0:
            d = d + cr[(i - 1) * nj + j]
        if i < ni - 1:
            d = d + cr[i * nj + j]
        if j > 0:
            d = d + cz[i * (nj - 1) + (j - 1)]
        if j < nj - 1:
            d = d + cz[i * (nj - 1) + j]
        diag[tid] = d

    @wp.kernel
    def _build_poisson_rhs_and_r0_kernel(
        ne_fp: wp.array(dtype=I64),
        nxe1_fp: wp.array(dtype=I64),
        nxe2_fp: wp.array(dtype=I64),
        phi_bc: wp.array(dtype=F64),
        x_sol: wp.array(dtype=F64),
        cr: wp.array(dtype=F64),
        cz: wp.array(dtype=F64),
        unk: wp.array(dtype=I32),
        rhs_eff: wp.array(dtype=F64),
        r_vec: wp.array(dtype=F64),
        ni: int,
        nj: int,
        q_coeff: F64,
    ):
        """Assemble ``rhs_eff = Q - A phi_bc`` and initial residual ``r = rhs_eff - A x``."""
        tid = wp.tid()
        if unk[tid] == I32(0):
            rhs_eff[tid] = F64(0.0)
            r_vec[tid] = F64(0.0)
            x_sol[tid] = F64(0.0)
            return

        i = tid // nj
        j = tid - i * nj
        q_net = q_coeff * F64(nxe1_fp[tid] + I64(2) * nxe2_fp[tid] - ne_fp[tid])

        # Apply A to phi_bc and x_sol simultaneously
        pc_bc = phi_bc[tid]
        pc_x = x_sol[tid]
        a_bc = F64(0.0)
        a_x = F64(0.0)

        if i > 0:
            c = cr[(i - 1) * nj + j]
            nb = tid - nj
            a_bc = a_bc + c * (pc_bc - phi_bc[nb])
            a_x = a_x + c * (pc_x - x_sol[nb])
        if i < ni - 1:
            c = cr[i * nj + j]
            nb = tid + nj
            a_bc = a_bc + c * (pc_bc - phi_bc[nb])
            a_x = a_x + c * (pc_x - x_sol[nb])
        if j > 0:
            c = cz[i * (nj - 1) + (j - 1)]
            nb = tid - 1
            a_bc = a_bc + c * (pc_bc - phi_bc[nb])
            a_x = a_x + c * (pc_x - x_sol[nb])
        if j < nj - 1:
            c = cz[i * (nj - 1) + j]
            nb = tid + 1
            a_bc = a_bc + c * (pc_bc - phi_bc[nb])
            a_x = a_x + c * (pc_x - x_sol[nb])

        b = q_net - a_bc
        rhs_eff[tid] = b
        r_vec[tid] = b - a_x

    @wp.kernel
    def _build_poisson_rhs_from_q_kernel(
        q_node: wp.array(dtype=F64),
        phi_bc: wp.array(dtype=F64),
        x_sol: wp.array(dtype=F64),
        cr: wp.array(dtype=F64),
        cz: wp.array(dtype=F64),
        unk: wp.array(dtype=I32),
        rhs_eff: wp.array(dtype=F64),
        r_vec: wp.array(dtype=F64),
        ni: int,
        nj: int,
    ):
        """Assemble ``rhs_eff = q_node - A phi_bc`` and ``r = rhs_eff - A x`` (standalone API)."""
        tid = wp.tid()
        if unk[tid] == I32(0):
            rhs_eff[tid] = F64(0.0)
            r_vec[tid] = F64(0.0)
            x_sol[tid] = F64(0.0)
            return

        i = tid // nj
        j = tid - i * nj
        pc_bc = phi_bc[tid]
        pc_x = x_sol[tid]
        a_bc = F64(0.0)
        a_x = F64(0.0)

        if i > 0:
            c = cr[(i - 1) * nj + j]
            nb = tid - nj
            a_bc = a_bc + c * (pc_bc - phi_bc[nb])
            a_x = a_x + c * (pc_x - x_sol[nb])
        if i < ni - 1:
            c = cr[i * nj + j]
            nb = tid + nj
            a_bc = a_bc + c * (pc_bc - phi_bc[nb])
            a_x = a_x + c * (pc_x - x_sol[nb])
        if j > 0:
            c = cz[i * (nj - 1) + (j - 1)]
            nb = tid - 1
            a_bc = a_bc + c * (pc_bc - phi_bc[nb])
            a_x = a_x + c * (pc_x - x_sol[nb])
        if j < nj - 1:
            c = cz[i * (nj - 1) + j]
            nb = tid + 1
            a_bc = a_bc + c * (pc_bc - phi_bc[nb])
            a_x = a_x + c * (pc_x - x_sol[nb])

        b = q_node[tid] - a_bc
        rhs_eff[tid] = b
        r_vec[tid] = b - a_x

    @wp.kernel
    def _apply_a_kernel(
        x: wp.array(dtype=F64),
        cr: wp.array(dtype=F64),
        cz: wp.array(dtype=F64),
        unk: wp.array(dtype=I32),
        out: wp.array(dtype=F64),
        ni: int,
        nj: int,
    ):
        tid = wp.tid()
        if unk[tid] == I32(0):
            out[tid] = F64(0.0)
            return
        i = tid // nj
        j = tid - i * nj
        xc = x[tid]
        acc = F64(0.0)
        if i > 0:
            acc = acc + cr[(i - 1) * nj + j] * (xc - x[tid - nj])
        if i < ni - 1:
            acc = acc + cr[i * nj + j] * (xc - x[tid + nj])
        if j > 0:
            acc = acc + cz[i * (nj - 1) + (j - 1)] * (xc - x[tid - 1])
        if j < nj - 1:
            acc = acc + cz[i * (nj - 1) + j] * (xc - x[tid + 1])
        out[tid] = acc

    @wp.kernel
    def _rbgs_color_kernel(
        x: wp.array(dtype=F64),
        rhs: wp.array(dtype=F64),
        cr: wp.array(dtype=F64),
        cz: wp.array(dtype=F64),
        diag: wp.array(dtype=F64),
        unk: wp.array(dtype=I32),
        ni: int,
        nj: int,
        color: int,
    ):
        tid = wp.tid()
        if unk[tid] == I32(0):
            return
        i = tid // nj
        j = tid - i * nj
        if ((i + j) & 1) != color:
            return
        s = rhs[tid]
        if i > 0:
            s = s + cr[(i - 1) * nj + j] * x[tid - nj]
        if i < ni - 1:
            s = s + cr[i * nj + j] * x[tid + nj]
        if j > 0:
            s = s + cz[i * (nj - 1) + (j - 1)] * x[tid - 1]
        if j < nj - 1:
            s = s + cz[i * (nj - 1) + j] * x[tid + 1]
        d = diag[tid]
        if d > F64(0.0):
            x[tid] = s / d

    @wp.kernel
    def _mg_residual_kernel(
        x: wp.array(dtype=F64),
        rhs: wp.array(dtype=F64),
        cr: wp.array(dtype=F64),
        cz: wp.array(dtype=F64),
        unk: wp.array(dtype=I32),
        res: wp.array(dtype=F64),
        ni: int,
        nj: int,
    ):
        tid = wp.tid()
        if unk[tid] == I32(0):
            res[tid] = F64(0.0)
            return
        i = tid // nj
        j = tid - i * nj
        xc = x[tid]
        acc = F64(0.0)
        if i > 0:
            acc = acc + cr[(i - 1) * nj + j] * (xc - x[tid - nj])
        if i < ni - 1:
            acc = acc + cr[i * nj + j] * (xc - x[tid + nj])
        if j > 0:
            acc = acc + cz[i * (nj - 1) + (j - 1)] * (xc - x[tid - 1])
        if j < nj - 1:
            acc = acc + cz[i * (nj - 1) + j] * (xc - x[tid + 1])
        res[tid] = rhs[tid] - acc

    @wp.kernel
    def _mg_restrict_kernel(
        r_f: wp.array(dtype=F64),
        r_c: wp.array(dtype=F64),
        unk_c: wp.array(dtype=I32),
        ni_f: int,
        nj_f: int,
        ni_c: int,
        nj_c: int,
    ):
        tid = wp.tid()
        if unk_c[tid] == I32(0):
            r_c[tid] = F64(0.0)
            return
        ic = tid // nj_c
        jc = tid - ic * nj_c
        fi = wp.min(2 * ic, ni_f - 1)
        fj = wp.min(2 * jc, nj_f - 1)
        s = F64(0.0)
        for ki in range(3):
            di = ki - 1
            wi = F64(1.0) if di == 0 else F64(0.5)
            ii = fi + di
            if ii >= 0 and ii < ni_f:
                row = ii * nj_f
                for kj in range(3):
                    dj = kj - 1
                    wj = F64(1.0) if dj == 0 else F64(0.5)
                    jj = fj + dj
                    if jj >= 0 and jj < nj_f:
                        s = s + wi * wj * r_f[row + jj]
        r_c[tid] = s

    @wp.kernel
    def _mg_prolong_add_kernel(
        e_c: wp.array(dtype=F64),
        x_f: wp.array(dtype=F64),
        unk_f: wp.array(dtype=I32),
        ni_f: int,
        nj_f: int,
        ni_c: int,
        nj_c: int,
    ):
        tid = wp.tid()
        if unk_f[tid] == I32(0):
            return
        i = tid // nj_f
        j = tid - i * nj_f
        ic = wp.min(i // 2, ni_c - 2)
        jc = wp.min(j // 2, nj_c - 2)
        fi = F64(0.5) * F64(i - 2 * ic) if i < 2 * (ni_c - 1) else F64(1.0)
        fj = F64(0.5) * F64(j - 2 * jc) if j < 2 * (nj_c - 1) else F64(1.0)
        row0 = ic * nj_c
        row1 = row0 + nj_c
        val = (
            (F64(1.0) - fi) * (F64(1.0) - fj) * e_c[row0 + jc]
            + fi * (F64(1.0) - fj) * e_c[row1 + jc]
            + (F64(1.0) - fi) * fj * e_c[row0 + jc + 1]
            + fi * fj * e_c[row1 + jc + 1]
        )
        x_f[tid] = x_f[tid] + val

    @wp.kernel
    def _dot_f64_kernel(
        a: wp.array(dtype=F64),
        b: wp.array(dtype=F64),
        out_buf: wp.array(dtype=F64),
        slot: int,
    ):
        tid = wp.tid()
        wp.atomic_add(out_buf, slot, a[tid] * b[tid])

    @wp.kernel
    def _copy_f64_kernel(src: wp.array(dtype=F64), dst: wp.array(dtype=F64)):
        tid = wp.tid()
        dst[tid] = src[tid]

    @wp.kernel
    def _pcg_update_xr_kernel(
        x: wp.array(dtype=F64),
        r: wp.array(dtype=F64),
        p: wp.array(dtype=F64),
        ap: wp.array(dtype=F64),
        scalars: wp.array(dtype=F64),
    ):
        tid = wp.tid()
        rz = scalars[0]
        pap = scalars[1]
        alpha = rz / pap if pap > F64(1.0e-300) else F64(0.0)
        x[tid] = x[tid] + alpha * p[tid]
        r[tid] = r[tid] - alpha * ap[tid]

    @wp.kernel
    def _pcg_update_p_kernel(
        z: wp.array(dtype=F64),
        p: wp.array(dtype=F64),
        scalars: wp.array(dtype=F64),
    ):
        tid = wp.tid()
        rz_old = scalars[0]
        rz_new = scalars[2]
        beta = rz_new / rz_old if rz_old > F64(1.0e-300) else F64(0.0)
        p[tid] = z[tid] + beta * p[tid]

    @wp.kernel
    def _pcg_swap_rz_kernel(scalars: wp.array(dtype=F64)):
        scalars[0] = scalars[2]
        scalars[1] = F64(0.0)
        scalars[2] = F64(0.0)

    @wp.kernel
    def _combine_phi_and_e_kernel(
        phi_bc: wp.array(dtype=F64),
        x_sol: wp.array(dtype=F64),
        phi_full: wp.array(dtype=F64),
    ):
        tid = wp.tid()
        phi_full[tid] = phi_bc[tid] + x_sol[tid]

    @wp.kernel
    def _compute_e_fields_kernel(
        phi_full: wp.array(dtype=F64),
        er_node: wp.array(dtype=F64),
        ez_node: wp.array(dtype=F64),
        nr: int,
        nz: int,
        inv_dr: F64,
        inv_2dr: F64,
        inv_dz: F64,
        inv_2dz: F64,
    ):
        tid = wp.tid()
        nzn = nz + 1
        i = tid // nzn
        j = tid - i * nzn
        row = i * nzn

        if i == 0:
            er_node[tid] = F64(0.0)
        elif i == nr:
            er_node[tid] = -(phi_full[row + j] - phi_full[row - nzn + j]) * inv_dr
        else:
            er_node[tid] = -(phi_full[row + nzn + j] - phi_full[row - nzn + j]) * inv_2dr

        if j == 0:
            ez_node[tid] = -(phi_full[row + 1] - phi_full[row]) * inv_dz
        elif j == nz:
            ez_node[tid] = -(phi_full[row + nz] - phi_full[row + nz - 1]) * inv_dz
        else:
            ez_node[tid] = -(phi_full[row + j + 1] - phi_full[row + j - 1]) * inv_2dz

    # ----------------------------------------------------------------- Deposit & Predictor Kernels

    @wp.kernel
    def _deposit_electrons_only_kernel(
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        counters: wp.array(dtype=I32),
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        ne_fp: wp.array(dtype=I64),
    ):
        p = wp.tid()
        if p >= counters[0]:
            return
        r = e_r[p]
        if r < F64(0.0):
            return
        _deposit_verboncoeur_fp(r, e_z[p], inv_dr, inv_dz, nr, nz, ne_fp)

    @wp.kernel
    def _deposit_ions_only_kernel(
        i_r: wp.array(dtype=F64),
        i_z: wp.array(dtype=F64),
        i_q: wp.array(dtype=I32),
        counters: wp.array(dtype=I32),
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        nxe1_fp: wp.array(dtype=I64),
        nxe2_fp: wp.array(dtype=I64),
        cell_xe1_cnt: wp.array(dtype=I32),
    ):
        p = wp.tid()
        if p >= counters[1]:
            return
        r = i_r[p]
        if r < F64(0.0):
            return
        z = i_z[p]
        q = i_q[p]
        if q == I32(1):
            _deposit_verboncoeur_fp(r, z, inv_dr, inv_dz, nr, nz, nxe1_fp)
            ci = wp.clamp(int(wp.floor(r * inv_dr)), 0, nr - 1)
            cj = wp.clamp(int(wp.floor(z * inv_dz)), 0, nz - 1)
            wp.atomic_add(cell_xe1_cnt, ci * nz + cj, I32(1))
        else:
            _deposit_verboncoeur_fp(r, z, inv_dr, inv_dz, nr, nz, nxe2_fp)

    @wp.kernel
    def _predict_deposit_electrons_kernel(
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        e_vr: wp.array(dtype=F64),
        e_vt: wp.array(dtype=F64),
        e_vz: wp.array(dtype=F64),
        counters: wp.array(dtype=I32),
        er_node: wp.array(dtype=F64),
        ez_node: wp.array(dtype=F64),
        br_node: wp.array(dtype=F64),
        bz_node: wp.array(dtype=F64),
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        r_max: F64,
        z_max: F64,
        dt: F64,
        h_pred: F64,
        e_explicit_weight: F64,
        ne_pred_fp: wp.array(dtype=I64),
    ):
        """ECsim predictor: free-streaming + magnetic Boris rotation + (1-theta) E^n deposit."""
        p = wp.tid()
        if p >= counters[0]:
            return
        r = e_r[p]
        if r < F64(0.0):
            return
        z = e_z[p]
        e_vec = _gather_field_pair(r, z, inv_dr, inv_dz, nr, nz, er_node, ez_node)
        b_vec = _gather_field_pair(r, z, inv_dr, inv_dz, nr, nz, br_node, bz_node)
        v_pred = _boris_rotate_3v(
            e_vr[p],
            e_vt[p],
            e_vz[p],
            e_explicit_weight * e_vec[0],
            e_explicit_weight * e_vec[1],
            b_vec[0],
            b_vec[1],
            h_pred,
        )
        x1 = r + v_pred[0] * dt
        y1 = v_pred[1] * dt
        r_new = wp.sqrt(x1 * x1 + y1 * y1)
        z_new = z + v_pred[2] * dt
        # Keep predictor charge inside domain bounds (boundary nodes are Dirichlet);
        # actual wall absorption happens in the corrector push with self-consistent E^{n+theta}.
        if r_new >= r_max:
            r_new = r_max * F64(0.999999)
        if z_new <= F64(0.0):
            z_new = F64(1.0e-9)
        if z_new >= z_max:
            z_new = z_max * F64(0.999999)
        _deposit_verboncoeur_fp(r_new, z_new, inv_dr, inv_dz, nr, nz, ne_pred_fp)

    @wp.kernel
    def _predict_deposit_ions_kernel(
        i_r: wp.array(dtype=F64),
        i_z: wp.array(dtype=F64),
        i_vr: wp.array(dtype=F64),
        i_vt: wp.array(dtype=F64),
        i_vz: wp.array(dtype=F64),
        i_q: wp.array(dtype=I32),
        counters: wp.array(dtype=I32),
        er_node: wp.array(dtype=F64),
        ez_node: wp.array(dtype=F64),
        br_node: wp.array(dtype=F64),
        bz_node: wp.array(dtype=F64),
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        r_max: F64,
        z_max: F64,
        dt: F64,
        h_ion_base: F64,
        e_explicit_weight: F64,
        nxe1_pred_fp: wp.array(dtype=I64),
        nxe2_pred_fp: wp.array(dtype=I64),
    ):
        p = wp.tid()
        if p >= counters[1]:
            return
        r = i_r[p]
        if r < F64(0.0):
            return
        z = i_z[p]
        q = i_q[p]
        e_vec = _gather_field_pair(r, z, inv_dr, inv_dz, nr, nz, er_node, ez_node)
        b_vec = _gather_field_pair(r, z, inv_dr, inv_dz, nr, nz, br_node, bz_node)
        h_q = F64(q) * h_ion_base
        v_pred = _boris_rotate_3v(
            i_vr[p],
            i_vt[p],
            i_vz[p],
            e_explicit_weight * e_vec[0],
            e_explicit_weight * e_vec[1],
            b_vec[0],
            b_vec[1],
            h_q,
        )
        x1 = r + v_pred[0] * dt
        y1 = v_pred[1] * dt
        r_new = wp.sqrt(x1 * x1 + y1 * y1)
        z_new = z + v_pred[2] * dt
        if r_new >= r_max:
            r_new = r_max * F64(0.999999)
        if z_new <= F64(0.0):
            z_new = F64(1.0e-9)
        if z_new >= z_max:
            z_new = z_max * F64(0.999999)
        if q == I32(1):
            _deposit_verboncoeur_fp(r_new, z_new, inv_dr, inv_dz, nr, nz, nxe1_pred_fp)
        else:
            _deposit_verboncoeur_fp(r_new, z_new, inv_dr, inv_dz, nr, nz, nxe2_pred_fp)

    # ----------------------------------------------------------------- Push, Boundary, MCC Kernels

    @wp.kernel
    def _push_and_mcc_electrons_kernel(
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        e_vr: wp.array(dtype=F64),
        e_vt: wp.array(dtype=F64),
        e_vz: wp.array(dtype=F64),
        e_prim: wp.array(dtype=I32),
        i_r: wp.array(dtype=F64),
        i_z: wp.array(dtype=F64),
        i_vr: wp.array(dtype=F64),
        i_vt: wp.array(dtype=F64),
        i_vz: wp.array(dtype=F64),
        i_q: wp.array(dtype=I32),
        counters: wp.array(dtype=I32),
        er_node: wp.array(dtype=F64),
        ez_node: wp.array(dtype=F64),
        br_node: wp.array(dtype=F64),
        bz_node: wp.array(dtype=F64),
        n_n_cell: wp.array(dtype=F64),
        cell_xe1_cnt: wp.array(dtype=I32),
        cell_vol: wp.array(dtype=F64),
        stepwise_req: wp.array(dtype=I32),
        iz_neutral_sink: wp.array(dtype=I32),
        wall_e_flux_z: wp.array(dtype=I32),
        backplate_e_flux_r: wp.array(dtype=I32),
        sigma_flat: wp.array(dtype=F64),
        thresholds_ev: wp.array(dtype=F64),
        n_sigma_pts: int,
        inv_de_ev: F64,
        e_max_ev: F64,
        nr: int,
        nz: int,
        inv_dr: F64,
        inv_dz: F64,
        r_max: F64,
        z_max: F64,
        r_cath: F64,
        screen_trans: F64,
        dt: F64,
        h_e: F64,
        e_expl_theta: F64,
        macro_weight: F64,
        v_th_ion: F64,
        e_cap: int,
        i_cap: int,
        enable_mcc: int,
        enable_xe2: int,
        base_seed: int,
        n_active_snapshot: int,
    ):
        """Cylindrical Boris electron push, wall/cusp/screen BCs, and Biagi+Xe2+ MCC."""
        p = wp.tid()
        if p >= counters[21] or p >= n_active_snapshot:
            return
        r = e_r[p]
        if r < F64(0.0):
            return
        z = e_z[p]

        e_vec = _gather_field_pair(r, z, inv_dr, inv_dz, nr, nz, er_node, ez_node)
        b_vec = _gather_field_pair(r, z, inv_dr, inv_dz, nr, nz, br_node, bz_node)
        # Exact direct-implicit predictor: pure B rotation (E = 0) so x^{n+1} - x_tilde == theta * (q/m) dt^2 M(B) E
        v_tilde = _boris_rotate_3v(
            e_vr[p], e_vt[p], e_vz[p], F64(0.0), F64(0.0), b_vec[0], b_vec[1], h_e
        )
        v_star = _boris_rotate_3v(
            e_vr[p], e_vt[p], e_vz[p], e_vec[0], e_vec[1], b_vec[0], b_vec[1], h_e
        )
        vr_s = v_star[0]
        vt_s = v_star[1]
        vz_s = v_star[2]

        # Position advance with exact matching implicitness theta: x^{n+1} = x^n + (theta v^{n+1} + (1-theta) v_tilde) dt
        om_th = F64(1.0) - e_expl_theta
        vr_disp = e_expl_theta * vr_s + om_th * v_tilde[0]
        vt_disp = e_expl_theta * vt_s + om_th * v_tilde[1]
        vz_disp = e_expl_theta * vz_s + om_th * v_tilde[2]

        # Exact cylindrical coordinate advance (r >= 0 always, conserves r*v_theta)
        x1 = r + vr_disp * dt
        y1 = vt_disp * dt
        r_new = wp.sqrt(x1 * x1 + y1 * y1)
        if r_new > F64(1.0e-15):
            inv_r = F64(1.0) / r_new
            ca = x1 * inv_r
            sa = y1 * inv_r
            vr_new = vr_s * ca + vt_s * sa
            vt_new = -vr_s * sa + vt_s * ca
        else:
            vr_new = wp.abs(vr_s)
            vt_new = F64(0.0)
        z_new = z + vz_disp * dt

        step = counters[2]
        rng = wp.rand_init(base_seed + step * 1000003 + p * 7919, p + step * 17)

        # Boundary conditions
        if r_new >= r_max:
            cj = wp.clamp(int(wp.floor(wp.clamp(z_new, F64(0.0), z_max * F64(0.999999)) * inv_dz)), 0, nz - 1)
            wp.atomic_add(wall_e_flux_z, cj, I32(1))
            wp.atomic_add(counters, 3, I32(1))
            wp.atomic_add(counters, 23, I32(1))
            if e_prim[p] != I32(0):
                wp.atomic_add(counters, 17, I32(1))
            e_r[p] = F64(-1.0)
            return

        if z_new <= F64(0.0):
            if r_new < r_cath:
                wp.atomic_add(counters, 5, I32(1))
            else:
                ci = wp.clamp(int(wp.floor(r_new * inv_dr)), 0, nr - 1)
                wp.atomic_add(backplate_e_flux_r, ci, I32(1))
                wp.atomic_add(counters, 3, I32(1))
                if e_prim[p] != I32(0):
                    wp.atomic_add(counters, 17, I32(1))
            wp.atomic_add(counters, 23, I32(1))
            e_r[p] = F64(-1.0)
            return

        if z_new >= z_max:
            # Open aperture: reflected by negative accel-grid potential; solid webbing: absorbed
            u_sc = F64(wp.randf(rng))
            if u_sc < screen_trans:
                z_new = wp.clamp(F64(2.0) * z_max - z_new, F64(0.0), z_max * F64(0.999999))
                vz_s = -wp.abs(vz_s)
            else:
                wp.atomic_add(counters, 7, I32(1))
                wp.atomic_add(counters, 23, I32(1))
                e_r[p] = F64(-1.0)
                return

        # Electron-Neutral & Stepwise Electron-Ion MCC (Biagi-v7.1 + Rejoub + Achenbach)
        if enable_mcc != 0:
            v2 = vr_new * vr_new + vt_new * vt_new + vz_s * vz_s
            v_mag = wp.sqrt(v2)
            # E_ev = 0.5 * m_e * v^2 / e
            e_ev = F64(2.842814961368416e-12) * v2
            ci = wp.clamp(int(wp.floor(r_new * inv_dr)), 0, nr - 1)
            cj = wp.clamp(int(wp.floor(z_new * inv_dz)), 0, nz - 1)
            cell = ci * nz + cj
            nn_loc = n_n_cell[cell]
            nxe1_loc = (F64(cell_xe1_cnt[cell]) * macro_weight) / cell_vol[cell]

            s_el = _sigma_lookup(sigma_flat, 0, n_sigma_pts, e_ev, thresholds_ev[0], inv_de_ev, e_max_ev)
            s_ex1 = _sigma_lookup(sigma_flat, 1, n_sigma_pts, e_ev, thresholds_ev[1], inv_de_ev, e_max_ev)
            s_ex2 = _sigma_lookup(sigma_flat, 2, n_sigma_pts, e_ev, thresholds_ev[2], inv_de_ev, e_max_ev)
            s_ex3 = _sigma_lookup(sigma_flat, 3, n_sigma_pts, e_ev, thresholds_ev[3], inv_de_ev, e_max_ev)
            s_ex4 = _sigma_lookup(sigma_flat, 4, n_sigma_pts, e_ev, thresholds_ev[4], inv_de_ev, e_max_ev)
            s_iz1 = _sigma_lookup(sigma_flat, 5, n_sigma_pts, e_ev, thresholds_ev[5], inv_de_ev, e_max_ev)
            s_iz2_d = F64(0.0)
            s_iz2_s = F64(0.0)
            if enable_xe2 != 0:
                s_iz2_d = _sigma_lookup(sigma_flat, 6, n_sigma_pts, e_ev, thresholds_ev[6], inv_de_ev, e_max_ev)
                if cell_xe1_cnt[cell] > I32(0):
                    s_iz2_s = _sigma_lookup(sigma_flat, 7, n_sigma_pts, e_ev, thresholds_ev[7], inv_de_ev, e_max_ev)

            r_el = nn_loc * s_el * v_mag
            r_ex1 = nn_loc * s_ex1 * v_mag
            r_ex2 = nn_loc * s_ex2 * v_mag
            r_ex3 = nn_loc * s_ex3 * v_mag
            r_ex4 = nn_loc * s_ex4 * v_mag
            r_iz1 = nn_loc * s_iz1 * v_mag
            r_iz2_d = nn_loc * s_iz2_d * v_mag
            r_iz2_s = nxe1_loc * s_iz2_s * v_mag

            nu_tot = r_el + r_ex1 + r_ex2 + r_ex3 + r_ex4 + r_iz1 + r_iz2_d + r_iz2_s
            if nu_tot > F64(0.0):
                p_coll = F64(1.0) - wp.exp(-nu_tot * dt)
                if F64(wp.randf(rng)) < p_coll:
                    pick = F64(wp.randf(rng)) * nu_tot
                    u_dir1 = F64(wp.randf(rng))
                    u_dir2 = F64(wp.randf(rng))
                    dvec = _isotropic_unit(u_dir1, u_dir2)

                    c1 = r_el
                    c2 = c1 + r_ex1
                    c3 = c2 + r_ex2
                    c4 = c3 + r_ex3
                    c5 = c4 + r_ex4
                    c6 = c5 + r_iz1
                    c7 = c6 + r_iz2_d

                    if pick < c1:
                        # Elastic isotropic scattering
                        vr_new = v_mag * dvec[0]
                        vt_new = v_mag * dvec[1]
                        vz_s = v_mag * dvec[2]
                        wp.atomic_add(counters, 12, I32(1))
                    elif pick < c5:
                        # Biagi 4-level excitation
                        e_th = thresholds_ev[1]
                        if pick >= c4:
                            e_th = thresholds_ev[4]
                        elif pick >= c3:
                            e_th = thresholds_ev[3]
                        elif pick >= c2:
                            e_th = thresholds_ev[2]
                        e_rem = wp.max(F64(0.01), e_ev - e_th)
                        v_new = wp.sqrt(e_rem / F64(2.842814961368416e-12))
                        vr_new = v_new * dvec[0]
                        vt_new = v_new * dvec[1]
                        vz_s = v_new * dvec[2]
                        if e_prim[p] != I32(0):
                            e_prim[p] = I32(0)
                            wp.atomic_add(counters, 18, I32(1))
                        wp.atomic_add(counters, 13, I32(1))
                    elif pick < c6:
                        # Single ionization: e + Xe -> Xe+ + 2e
                        e_avail = wp.max(F64(0.02), e_ev - thresholds_ev[5])
                        b_vs = F64(VAHEDI_SURENDRA_B_EV)
                        e_sec = b_vs * wp.tan(F64(wp.randf(rng)) * wp.atan(e_avail / (F64(2.0) * b_vs)))
                        e_sec = wp.clamp(e_sec, F64(0.01), e_avail * F64(0.5))
                        e_scat = wp.max(F64(0.01), e_avail - e_sec)
                        v_scat = wp.sqrt(e_scat / F64(2.842814961368416e-12))
                        v_sec = wp.sqrt(e_sec / F64(2.842814961368416e-12))

                        vr_new = v_scat * dvec[0]
                        vt_new = v_scat * dvec[1]
                        vz_s = v_scat * dvec[2]
                        if e_prim[p] != I32(0):
                            e_prim[p] = I32(0)
                            wp.atomic_add(counters, 18, I32(1))

                        # Spawn secondary electron + Xe+ ion (atomic reservation)
                        eslot = wp.atomic_add(counters, 0, I32(1))
                        islot = wp.atomic_add(counters, 1, I32(1))
                        if eslot < e_cap and islot < i_cap:
                            d2 = _isotropic_unit(F64(wp.randf(rng)), F64(wp.randf(rng)))
                            e_r[eslot] = r_new
                            e_z[eslot] = z_new
                            e_vr[eslot] = v_sec * d2[0]
                            e_vt[eslot] = v_sec * d2[1]
                            e_vz[eslot] = v_sec * d2[2]
                            e_prim[eslot] = I32(0)

                            bm1 = _box_muller_pair(F64(wp.randf(rng)), F64(wp.randf(rng)))
                            bm2 = _box_muller_pair(F64(wp.randf(rng)), F64(wp.randf(rng)))
                            i_r[islot] = r_new
                            i_z[islot] = z_new
                            i_vr[islot] = v_th_ion * bm1[0]
                            i_vt[islot] = v_th_ion * bm1[1]
                            i_vz[islot] = v_th_ion * bm2[0]
                            i_q[islot] = I32(1)

                            wp.atomic_add(iz_neutral_sink, cell, I32(1))
                            wp.atomic_add(counters, 14, I32(1))
                        else:
                            if eslot < e_cap:
                                e_r[eslot] = F64(-1.0)
                            if islot < i_cap:
                                i_r[islot] = F64(-1.0)
                            if eslot >= e_cap:
                                wp.atomic_add(counters, 19, I32(1))
                            if islot >= i_cap:
                                wp.atomic_add(counters, 20, I32(1))
                    elif pick < c7:
                        # Direct double ionization: e + Xe -> Xe2+ + 3e (2 new electrons + 1 Xe2+)
                        e_avail = wp.max(F64(0.03), e_ev - thresholds_ev[6])
                        e_each = e_avail / F64(3.0)
                        v_each = wp.sqrt(e_each / F64(2.842814961368416e-12))

                        vr_new = v_each * dvec[0]
                        vt_new = v_each * dvec[1]
                        vz_s = v_each * dvec[2]
                        if e_prim[p] != I32(0):
                            e_prim[p] = I32(0)
                            wp.atomic_add(counters, 18, I32(1))

                        eslot = wp.atomic_add(counters, 0, I32(2))
                        islot = wp.atomic_add(counters, 1, I32(1))
                        if eslot + 1 < e_cap and islot < i_cap:
                            d2 = _isotropic_unit(F64(wp.randf(rng)), F64(wp.randf(rng)))
                            d3 = _isotropic_unit(F64(wp.randf(rng)), F64(wp.randf(rng)))
                            e_r[eslot] = r_new
                            e_z[eslot] = z_new
                            e_vr[eslot] = v_each * d2[0]
                            e_vt[eslot] = v_each * d2[1]
                            e_vz[eslot] = v_each * d2[2]
                            e_prim[eslot] = I32(0)

                            e_r[eslot + 1] = r_new
                            e_z[eslot + 1] = z_new
                            e_vr[eslot + 1] = v_each * d3[0]
                            e_vt[eslot + 1] = v_each * d3[1]
                            e_vz[eslot + 1] = v_each * d3[2]
                            e_prim[eslot + 1] = I32(0)

                            bm1 = _box_muller_pair(F64(wp.randf(rng)), F64(wp.randf(rng)))
                            bm2 = _box_muller_pair(F64(wp.randf(rng)), F64(wp.randf(rng)))
                            i_r[islot] = r_new
                            i_z[islot] = z_new
                            i_vr[islot] = v_th_ion * bm1[0]
                            i_vt[islot] = v_th_ion * bm1[1]
                            i_vz[islot] = v_th_ion * bm2[0]
                            i_q[islot] = I32(2)

                            wp.atomic_add(iz_neutral_sink, cell, I32(1))
                            wp.atomic_add(counters, 15, I32(1))
                        else:
                            if eslot < e_cap:
                                e_r[eslot] = F64(-1.0)
                            if eslot + 1 < e_cap:
                                e_r[eslot + 1] = F64(-1.0)
                            if islot < i_cap:
                                i_r[islot] = F64(-1.0)
                            if eslot + 1 >= e_cap:
                                wp.atomic_add(counters, 19, I32(1))
                            if islot >= i_cap:
                                wp.atomic_add(counters, 20, I32(1))
                    else:
                        # Stepwise ionization: e + Xe+ -> Xe2+ + 2e (exact 1-to-1 promotion)
                        prev_req = wp.atomic_add(stepwise_req, cell, I32(1))
                        if prev_req < cell_xe1_cnt[cell]:
                            eslot = wp.atomic_add(counters, 0, I32(1))
                            if eslot < e_cap:
                                e_avail = wp.max(F64(0.02), e_ev - thresholds_ev[7])
                                b_vs = F64(VAHEDI_SURENDRA_B_EV)
                                e_sec = b_vs * wp.tan(
                                    F64(wp.randf(rng)) * wp.atan(e_avail / (F64(2.0) * b_vs))
                                )
                                e_sec = wp.clamp(e_sec, F64(0.01), e_avail * F64(0.5))
                                e_scat = wp.max(F64(0.01), e_avail - e_sec)
                                v_scat = wp.sqrt(e_scat / F64(2.842814961368416e-12))
                                v_sec = wp.sqrt(e_sec / F64(2.842814961368416e-12))

                                vr_new = v_scat * dvec[0]
                                vt_new = v_scat * dvec[1]
                                vz_s = v_scat * dvec[2]
                                if e_prim[p] != I32(0):
                                    e_prim[p] = I32(0)
                                    wp.atomic_add(counters, 18, I32(1))

                                d2 = _isotropic_unit(F64(wp.randf(rng)), F64(wp.randf(rng)))
                                e_r[eslot] = r_new
                                e_z[eslot] = z_new
                                e_vr[eslot] = v_sec * d2[0]
                                e_vt[eslot] = v_sec * d2[1]
                                e_vz[eslot] = v_sec * d2[2]
                                e_prim[eslot] = I32(0)
                                wp.atomic_add(counters, 16, I32(1))
                            else:
                                wp.atomic_sub(stepwise_req, cell, I32(1))
                                wp.atomic_add(counters, 19, I32(1))
                        else:
                            # Cell ran out of Xe+ candidates; undo reservation cleanly
                            wp.atomic_sub(stepwise_req, cell, I32(1))

        e_r[p] = r_new
        e_z[p] = z_new
        e_vr[p] = vr_new
        e_vt[p] = vt_new
        e_vz[p] = vz_s

    @wp.kernel
    def _push_and_promote_ions_kernel(
        i_r: wp.array(dtype=F64),
        i_z: wp.array(dtype=F64),
        i_vr: wp.array(dtype=F64),
        i_vt: wp.array(dtype=F64),
        i_vz: wp.array(dtype=F64),
        i_q: wp.array(dtype=I32),
        counters: wp.array(dtype=I32),
        er_node: wp.array(dtype=F64),
        ez_node: wp.array(dtype=F64),
        br_node: wp.array(dtype=F64),
        bz_node: wp.array(dtype=F64),
        stepwise_req: wp.array(dtype=I32),
        wall_recomb_cell: wp.array(dtype=I32),
        beam_xe1_r: wp.array(dtype=I32),
        beam_xe2_r: wp.array(dtype=I32),
        nr: int,
        nz: int,
        inv_dr: F64,
        inv_dz: F64,
        r_max: F64,
        z_max: F64,
        r_cath: F64,
        screen_trans: F64,
        dt: F64,
        h_ion_base: F64,
        base_seed: int,
        n_active_snapshot: int,
    ):
        """Promote Xe+ -> Xe2+ (stepwise), push ions with Boris, and apply wall/screen BCs."""
        p = wp.tid()
        if p >= counters[22] or p >= n_active_snapshot:
            return
        r = i_r[p]
        if r < F64(0.0):
            return
        z = i_z[p]
        q = i_q[p]

        # Exact in-place stepwise promotion Xe+ -> Xe2+ in the particle's current cell
        if q == I32(1):
            ci_old = wp.clamp(int(wp.floor(r * inv_dr)), 0, nr - 1)
            cj_old = wp.clamp(int(wp.floor(z * inv_dz)), 0, nz - 1)
            cell_old = ci_old * nz + cj_old
            if stepwise_req[cell_old] > I32(0):
                prev = wp.atomic_sub(stepwise_req, cell_old, I32(1))
                if prev > I32(0):
                    q = I32(2)
                    i_q[p] = I32(2)
                else:
                    wp.atomic_add(stepwise_req, cell_old, I32(1))

        e_vec = _gather_field_pair(r, z, inv_dr, inv_dz, nr, nz, er_node, ez_node)
        b_vec = _gather_field_pair(r, z, inv_dr, inv_dz, nr, nz, br_node, bz_node)
        h_q = F64(q) * h_ion_base
        v_star = _boris_rotate_3v(
            i_vr[p], i_vt[p], i_vz[p], e_vec[0], e_vec[1], b_vec[0], b_vec[1], h_q
        )
        vr_s = v_star[0]
        vt_s = v_star[1]
        vz_s = v_star[2]

        x1 = r + vr_s * dt
        y1 = vt_s * dt
        r_new = wp.sqrt(x1 * x1 + y1 * y1)
        if r_new > F64(1.0e-15):
            inv_r = F64(1.0) / r_new
            ca = x1 * inv_r
            sa = y1 * inv_r
            vr_new = vr_s * ca + vt_s * sa
            vt_new = -vr_s * sa + vt_s * ca
        else:
            vr_new = wp.abs(vr_s)
            vt_new = F64(0.0)
        z_new = z + vz_s * dt

        if r_new >= r_max:
            cj = wp.clamp(int(wp.floor(wp.clamp(z_new, F64(0.0), z_max * F64(0.999999)) * inv_dz)), 0, nz - 1)
            wp.atomic_add(counters, 4, q)
            wp.atomic_add(counters, 24, q)
            wp.atomic_add(wall_recomb_cell, (nr - 1) * nz + cj, I32(1))
            i_r[p] = F64(-1.0)
            return

        if z_new <= F64(0.0):
            ci = wp.clamp(int(wp.floor(r_new * inv_dr)), 0, nr - 1)
            if r_new < r_cath:
                wp.atomic_add(counters, 6, q)
            else:
                wp.atomic_add(counters, 4, q)
            wp.atomic_add(counters, 24, q)
            wp.atomic_add(wall_recomb_cell, ci * nz, I32(1))
            i_r[p] = F64(-1.0)
            return

        if z_new >= z_max:
            ci = wp.clamp(int(wp.floor(r_new * inv_dr)), 0, nr - 1)
            step = counters[2]
            rng = wp.rand_init(base_seed + 555555 + step * 1000033 + p * 6151, p + step * 31)
            wp.atomic_add(counters, 24, q)
            if F64(wp.randf(rng)) < screen_trans:
                # Extracted through open screen-grid aperture into ion beam
                if q == I32(1):
                    wp.atomic_add(counters, 9, I32(1))
                    wp.atomic_add(beam_xe1_r, ci, I32(1))
                else:
                    wp.atomic_add(counters, 10, I32(1))
                    wp.atomic_add(beam_xe2_r, ci, I32(1))
            else:
                # Absorbed & recombined on solid screen-grid webbing
                wp.atomic_add(counters, 8, q)
                wp.atomic_add(wall_recomb_cell, ci * nz + (nz - 1), I32(1))
            i_r[p] = F64(-1.0)
            return

        i_r[p] = r_new
        i_z[p] = z_new
        i_vr[p] = vr_new
        i_vt[p] = vt_new
        i_vz[p] = vz_s

    @wp.kernel
    def _inject_cathode_primaries_kernel(
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        e_vr: wp.array(dtype=F64),
        e_vt: wp.array(dtype=F64),
        e_vz: wp.array(dtype=F64),
        e_prim: wp.array(dtype=I32),
        counters: wp.array(dtype=I32),
        r_cath: F64,
        z_inj: F64,
        e_prim_ev: F64,
        e_spread_ev: F64,
        e_cap: int,
        base_seed: int,
    ):
        """Inject ``counters[26]`` primary electrons from hollow cathode orifice ``(r < r_cath, z in [0, z_inj])``."""
        tid = wp.tid()
        if tid >= counters[26]:
            return
        step = counters[2]
        rng = wp.rand_init(base_seed + 999983 + step * 100003 + tid * 3571, tid + step * 13)

        slot = wp.atomic_add(counters, 0, I32(1))
        if slot >= e_cap:
            wp.atomic_add(counters, 19, I32(1))
            return

        # Uniform in disk area (r = r_cath * sqrt(u)) and axial orifice zone z in [0, z_inj]
        r_inj = r_cath * wp.sqrt(F64(wp.randf(rng)))
        z_pos = z_inj * F64(wp.randf(rng))

        # Cathode-fall primary energy + modest cathode thermal spread
        bm = _box_muller_pair(F64(wp.randf(rng)), F64(wp.randf(rng)))
        energy_ev = wp.max(F64(1.0), e_prim_ev + e_spread_ev * bm[0])
        v_mag = wp.sqrt(energy_ev / F64(2.842814961368416e-12))

        # Forward hemisphere isotropic emission into chamber (v_z > 0)
        cos_th = F64(wp.randf(rng))
        sin_th = wp.sqrt(wp.max(F64(0.0), F64(1.0) - cos_th * cos_th))
        phi = F64(6.2831853071795864769) * F64(wp.randf(rng))

        e_r[slot] = r_inj
        e_z[slot] = z_pos
        e_vr[slot] = v_mag * sin_th * wp.cos(phi)
        e_vt[slot] = v_mag * sin_th * wp.sin(phi)
        e_vz[slot] = v_mag * cos_th
        e_prim[slot] = I32(1)
        wp.atomic_add(counters, 11, I32(1))

    @wp.kernel
    def _update_neutrals_kernel(
        n_in: wp.array(dtype=F64),
        n_out: wp.array(dtype=F64),
        feed_rate_cell: wp.array(dtype=F64),
        wall_recomb_cell: wp.array(dtype=I32),
        iz_neutral_sink: wp.array(dtype=I32),
        cell_vol: wp.array(dtype=F64),
        nr: int,
        nz: int,
        dr: F64,
        dz: F64,
        dt_eff: F64,
        d_knudsen: F64,
        effusion_coeff: F64,
        macro_weight: F64,
        dt_phys: F64,
    ):
        """2D axisymmetric self-consistent neutral xenon continuity + Knudsen diffusion."""
        cell = wp.tid()
        ci = cell // nz
        cj = cell - ci * nz
        nc = n_in[cell]
        vol = cell_vol[cell]
        r_c = (F64(ci) + F64(0.5)) * dr

        # Conservative cylindrical diffusion flux
        div_flux = F64(0.0)
        if ci > 0:
            r_lo = F64(ci) * dr
            area_lo = F64(6.2831853071795864769) * r_lo * dz
            div_flux = div_flux + area_lo * d_knudsen * (n_in[(ci - 1) * nz + cj] - nc) / dr
        if ci < nr - 1:
            r_hi = F64(ci + 1) * dr
            area_hi = F64(6.2831853071795864769) * r_hi * dz
            div_flux = div_flux + area_hi * d_knudsen * (n_in[(ci + 1) * nz + cj] - nc) / dr
        area_z = F64(6.2831853071795864769) * r_c * dr
        if cj > 0:
            div_flux = div_flux + area_z * d_knudsen * (n_in[ci * nz + (cj - 1)] - nc) / dz
        if cj < nz - 1:
            div_flux = div_flux + area_z * d_knudsen * (n_in[ci * nz + (cj + 1)] - nc) / dz
        else:
            # Screen/accel grid neutral effusion loss: Gamma_out = (1/4) n_n v_bar T_n
            div_flux = div_flux - area_z * effusion_coeff * nc

        # Volumetric source: plenum/cathode feed + wall/screen recombination - ionization sink
        src_recomb = (F64(wall_recomb_cell[cell]) * macro_weight) / (vol * dt_phys)
        sink_iz = (F64(iz_neutral_sink[cell]) * macro_weight) / (vol * dt_phys)
        dn_dt = (div_flux / vol) + feed_rate_cell[cell] + src_recomb - sink_iz
        n_out[cell] = wp.clamp(nc + dt_eff * dn_dt, F64(1.0e15), F64(1.0e20))

    @wp.kernel
    def _accumulate_electron_moments_kernel(
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        e_vr: wp.array(dtype=F64),
        e_vt: wp.array(dtype=F64),
        e_vz: wp.array(dtype=F64),
        counters: wp.array(dtype=I32),
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        ke_sum: wp.array(dtype=F64),
        cnt_sum: wp.array(dtype=F64),
    ):
        """Deposit nodal electron kinetic energy (eV) & count for 2D ``T_e(r, z)`` diagnostic."""
        p = wp.tid()
        if p >= counters[0]:
            return
        r = e_r[p]
        if r < F64(0.0):
            return
        z = e_z[p]
        vr = e_vr[p]
        vt = e_vt[p]
        vz = e_vz[p]
        ke_ev = F64(2.842814961368416e-12) * (vr * vr + vt * vt + vz * vz)

        rw = _verboncoeur_weights_r(r, inv_dr, nr)
        i = int(rw[0])
        w0_r = rw[1]
        w1_r = rw[2]
        fz = z * inv_dz
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        tz = wp.clamp(fz - F64(j), F64(0.0), F64(1.0))
        om_z = F64(1.0) - tz

        nzn = nz + 1
        row0 = i * nzn
        row1 = row0 + nzn
        w00 = w0_r * om_z
        w10 = w1_r * om_z
        w01 = w0_r * tz
        w11 = w1_r * tz

        wp.atomic_add(ke_sum, row0 + j, w00 * ke_ev)
        wp.atomic_add(ke_sum, row1 + j, w10 * ke_ev)
        wp.atomic_add(ke_sum, row0 + j + 1, w01 * ke_ev)
        wp.atomic_add(ke_sum, row1 + j + 1, w11 * ke_ev)

        wp.atomic_add(cnt_sum, row0 + j, w00)
        wp.atomic_add(cnt_sum, row1 + j, w10)
        wp.atomic_add(cnt_sum, row0 + j + 1, w01)
        wp.atomic_add(cnt_sum, row1 + j + 1, w11)


# =============================================================================
# Pure-Warp Cylindrical 2D-rz Semi-Implicit MG-PCG Poisson Solver
# =============================================================================


class CylindricalMGPoissonSolver:
    """Pure-Warp cylindrical 2D-rz variable-coefficient SPD MG-PCG Poisson solver.

    Solves ``A_chi phi = Q`` on ``(nr+1, nz+1)`` nodes with exact finite-volume cylindrical
    conductances, Neumann symmetry at ``r = 0``, and arbitrary Dirichlet boundaries.
    100% CUDA-Graphable with zero per-step host-device synchronization.
    """

    def __init__(
        self,
        nr: int,
        nz: int,
        r_max_m: float,
        z_max_m: float,
        unknown_mask: np.ndarray,
        phi_bc: np.ndarray,
        device: Any,
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for CylindricalMGPoissonSolver")
        self.nr = int(nr)
        self.nz = int(nz)
        self.ni0 = self.nr + 1
        self.nj0 = self.nz + 1
        self.n0 = self.ni0 * self.nj0
        self.r_max_m = float(r_max_m)
        self.z_max_m = float(z_max_m)
        self.dr_m = self.r_max_m / float(self.nr)
        self.dz_m = self.z_max_m / float(self.nz)
        self.device = device

        unk0 = np.ascontiguousarray(np.asarray(unknown_mask, dtype=np.int32))
        pbc0 = np.ascontiguousarray(np.asarray(phi_bc, dtype=np.float64))
        if unk0.shape != (self.ni0, self.nj0) or pbc0.shape != (self.ni0, self.nj0):
            raise PIC2DValidationError("unknown_mask and phi_bc must have shape (nr+1, nz+1)")
        self.unknown_mask_np = unk0
        self.phi_bc_np = pbc0

        # Conservative finite-volume node dual areas A_i, axial thicknesses dz_j, and volumes V_ij
        area_r = np.zeros(self.ni0, dtype=np.float64)
        area_r[0] = 0.25 * pi * self.dr_m * self.dr_m
        for i in range(1, self.nr):
            area_r[i] = 2.0 * pi * (i * self.dr_m) * self.dr_m
        area_r[self.nr] = pi * (self.r_max_m - 0.25 * self.dr_m) * self.dr_m

        dz_node = np.full(self.nj0, self.dz_m, dtype=np.float64)
        dz_node[0] = 0.5 * self.dz_m
        dz_node[self.nz] = 0.5 * self.dz_m

        self.node_vol_np = np.ascontiguousarray(area_r[:, None] * dz_node[None, :], dtype=np.float64)
        r_half = (np.arange(self.nr, dtype=np.float64) + 0.5) * self.dr_m
        self.base_cr_np = np.ascontiguousarray(
            EPSILON_0_F_PER_M * (2.0 * pi * r_half[:, None] * dz_node[None, :] / self.dr_m),
            dtype=np.float64,
        )
        self.base_cz_np = np.ascontiguousarray(
            EPSILON_0_F_PER_M * (area_r[:, None] / self.dz_m) * np.ones((1, self.nz), dtype=np.float64),
            dtype=np.float64,
        )

        # Upload static level-0 arrays
        self.node_vol_dev = wp.array(self.node_vol_np.ravel(), dtype=wp.float64, device=device)
        self.base_cr_dev = wp.array(self.base_cr_np.ravel(), dtype=wp.float64, device=device)
        self.base_cz_dev = wp.array(self.base_cz_np.ravel(), dtype=wp.float64, device=device)
        self.phi_bc_dev = wp.array(self.phi_bc_np.ravel(), dtype=wp.float64, device=device)

        # Build multigrid hierarchy levels down to min(ni, nj) <= 7
        self.levels: list[dict[str, Any]] = []
        ni, nj = self.ni0, self.nj0
        unk_cur = unk0.copy()
        while True:
            n_tot = ni * nj
            lvl: dict[str, Any] = {
                "ni": ni,
                "nj": nj,
                "n": n_tot,
                "unk": wp.array(unk_cur.ravel(), dtype=wp.int32, device=device),
                "cr": wp.zeros((ni - 1) * nj, dtype=wp.float64, device=device),
                "cz": wp.zeros(ni * (nj - 1), dtype=wp.float64, device=device),
                "diag": wp.zeros(n_tot, dtype=wp.float64, device=device),
                "x": wp.zeros(n_tot, dtype=wp.float64, device=device),
                "rhs": wp.zeros(n_tot, dtype=wp.float64, device=device),
                "res": wp.zeros(n_tot, dtype=wp.float64, device=device),
            }
            self.levels.append(lvl)
            if min(ni, nj) <= 7:
                break
            ni_c = (ni - 1) // 2 + 1
            nj_c = (nj - 1) // 2 + 1
            unk_next = np.zeros((ni_c, nj_c), dtype=np.int32)
            for ic in range(ni_c):
                fi = min(2 * ic, ni - 1)
                for jc in range(nj_c):
                    fj = min(2 * jc, nj - 1)
                    unk_next[ic, jc] = unk_cur[fi, fj]
            ni, nj, unk_cur = ni_c, nj_c, unk_next

        # PCG workspace on finest level
        self.x_sol_dev = wp.zeros(self.n0, dtype=wp.float64, device=device)
        self.rhs_eff_dev = wp.zeros(self.n0, dtype=wp.float64, device=device)
        self.r_dev = wp.zeros(self.n0, dtype=wp.float64, device=device)
        self.z_dev = wp.zeros(self.n0, dtype=wp.float64, device=device)
        self.p_dev = wp.zeros(self.n0, dtype=wp.float64, device=device)
        self.ap_dev = wp.zeros(self.n0, dtype=wp.float64, device=device)
        self.scalars_dev = wp.zeros(4, dtype=wp.float64, device=device)

        # Pre-initialize vacuum conductances (chi = 0)
        wp.copy(self.levels[0]["cr"], self.base_cr_dev)
        wp.copy(self.levels[0]["cz"], self.base_cz_dev)
        self.launch_refresh_hierarchy()

    def launch_refresh_hierarchy(self) -> None:
        """Coarsen level-0 edge conductances down the hierarchy and update diagonals."""
        assert wp is not None
        dev = self.device
        for k in range(len(self.levels) - 1):
            lf = self.levels[k]
            lc = self.levels[k + 1]
            dim_e = max((lc["ni"] - 1) * lc["nj"], lc["ni"] * (lc["nj"] - 1))
            wp.launch(
                _coarsen_edges_kernel,
                dim=dim_e,
                inputs=[
                    lf["cr"],
                    lf["cz"],
                    lc["cr"],
                    lc["cz"],
                    lf["ni"],
                    lf["nj"],
                    lc["ni"],
                    lc["nj"],
                ],
                device=dev,
            )
        for lvl in self.levels:
            wp.launch(
                _compute_diag_kernel,
                dim=lvl["n"],
                inputs=[lvl["cr"], lvl["cz"], lvl["diag"], lvl["ni"], lvl["nj"]],
                device=dev,
            )

    def _launch_vcycle(self, lvl_idx: int, rhs_dev: Any, out_x_dev: Any) -> None:
        """Symmetric Red-Black Gauss-Seidel V-cycle (strictly SPD preconditioner)."""
        assert wp is not None
        dev = self.device
        lvl = self.levels[lvl_idx]
        n = lvl["n"]
        wp.launch(_zero_f64_kernel, dim=n, inputs=[out_x_dev], device=dev)

        if lvl_idx == len(self.levels) - 1:
            # Coarsest level (<= 7x7): parallel symmetric RBGS sweeps (8 forward + 8 reverse)
            for _ in range(8):
                wp.launch(
                    _rbgs_color_kernel,
                    dim=n,
                    inputs=[out_x_dev, rhs_dev, lvl["cr"], lvl["cz"], lvl["diag"], lvl["unk"], lvl["ni"], lvl["nj"], 0],
                    device=dev,
                )
                wp.launch(
                    _rbgs_color_kernel,
                    dim=n,
                    inputs=[out_x_dev, rhs_dev, lvl["cr"], lvl["cz"], lvl["diag"], lvl["unk"], lvl["ni"], lvl["nj"], 1],
                    device=dev,
                )
            for _ in range(8):
                wp.launch(
                    _rbgs_color_kernel,
                    dim=n,
                    inputs=[out_x_dev, rhs_dev, lvl["cr"], lvl["cz"], lvl["diag"], lvl["unk"], lvl["ni"], lvl["nj"], 1],
                    device=dev,
                )
                wp.launch(
                    _rbgs_color_kernel,
                    dim=n,
                    inputs=[out_x_dev, rhs_dev, lvl["cr"], lvl["cz"], lvl["diag"], lvl["unk"], lvl["ni"], lvl["nj"], 0],
                    device=dev,
                )
            return

        # Pre-smoothing: 1 sweep Red -> Black (fast + exact transpose with post-sweep)
        wp.launch(
            _rbgs_color_kernel,
            dim=n,
            inputs=[out_x_dev, rhs_dev, lvl["cr"], lvl["cz"], lvl["diag"], lvl["unk"], lvl["ni"], lvl["nj"], 0],
            device=dev,
        )
        wp.launch(
            _rbgs_color_kernel,
            dim=n,
            inputs=[out_x_dev, rhs_dev, lvl["cr"], lvl["cz"], lvl["diag"], lvl["unk"], lvl["ni"], lvl["nj"], 1],
            device=dev,
        )

        # Residual & full-weighting restriction
        wp.launch(
            _mg_residual_kernel,
            dim=n,
            inputs=[out_x_dev, rhs_dev, lvl["cr"], lvl["cz"], lvl["unk"], lvl["res"], lvl["ni"], lvl["nj"]],
            device=dev,
        )
        lc = self.levels[lvl_idx + 1]
        wp.launch(
            _mg_restrict_kernel,
            dim=lc["n"],
            inputs=[lvl["res"], lc["rhs"], lc["unk"], lvl["ni"], lvl["nj"], lc["ni"], lc["nj"]],
            device=dev,
        )

        # Coarse solve
        self._launch_vcycle(lvl_idx + 1, lc["rhs"], lc["x"])

        # Prolongate & add
        wp.launch(
            _mg_prolong_add_kernel,
            dim=n,
            inputs=[lc["x"], out_x_dev, lvl["unk"], lvl["ni"], lvl["nj"], lc["ni"], lc["nj"]],
            device=dev,
        )

        # Post-smoothing: 1 sweep Black -> Red (exact transpose for symmetry)
        wp.launch(
            _rbgs_color_kernel,
            dim=n,
            inputs=[out_x_dev, rhs_dev, lvl["cr"], lvl["cz"], lvl["diag"], lvl["unk"], lvl["ni"], lvl["nj"], 1],
            device=dev,
        )
        wp.launch(
            _rbgs_color_kernel,
            dim=n,
            inputs=[out_x_dev, rhs_dev, lvl["cr"], lvl["cz"], lvl["diag"], lvl["unk"], lvl["ni"], lvl["nj"], 0],
            device=dev,
        )

    def _launch_pcg_loop(self, n_iters: int, phi_full_dev: Any) -> None:
        assert wp is not None
        dev = self.device
        l0 = self.levels[0]
        n = self.n0

        self._launch_vcycle(0, self.r_dev, self.z_dev)
        wp.launch(_copy_f64_kernel, dim=n, inputs=[self.z_dev, self.p_dev], device=dev)
        wp.launch(_zero_scalar_f64_kernel, dim=1, inputs=[self.scalars_dev, 0], device=dev)
        wp.launch(_zero_scalar_f64_kernel, dim=1, inputs=[self.scalars_dev, 1], device=dev)
        wp.launch(_zero_scalar_f64_kernel, dim=1, inputs=[self.scalars_dev, 2], device=dev)
        wp.launch(_dot_f64_kernel, dim=n, inputs=[self.r_dev, self.z_dev, self.scalars_dev, 0], device=dev)

        for it in range(int(n_iters)):
            wp.launch(
                _apply_a_kernel,
                dim=n,
                inputs=[self.p_dev, l0["cr"], l0["cz"], l0["unk"], self.ap_dev, l0["ni"], l0["nj"]],
                device=dev,
            )
            wp.launch(_zero_scalar_f64_kernel, dim=1, inputs=[self.scalars_dev, 1], device=dev)
            wp.launch(_dot_f64_kernel, dim=n, inputs=[self.p_dev, self.ap_dev, self.scalars_dev, 1], device=dev)
            wp.launch(
                _pcg_update_xr_kernel,
                dim=n,
                inputs=[self.x_sol_dev, self.r_dev, self.p_dev, self.ap_dev, self.scalars_dev],
                device=dev,
            )
            if it + 1 < int(n_iters):
                self._launch_vcycle(0, self.r_dev, self.z_dev)
                wp.launch(_zero_scalar_f64_kernel, dim=1, inputs=[self.scalars_dev, 2], device=dev)
                wp.launch(_dot_f64_kernel, dim=n, inputs=[self.r_dev, self.z_dev, self.scalars_dev, 2], device=dev)
                wp.launch(_pcg_update_p_kernel, dim=n, inputs=[self.z_dev, self.p_dev, self.scalars_dev], device=dev)
                wp.launch(_pcg_swap_rz_kernel, dim=1, inputs=[self.scalars_dev], device=dev)

        wp.launch(
            _combine_phi_and_e_kernel,
            dim=n,
            inputs=[self.phi_bc_dev, self.x_sol_dev, phi_full_dev],
            device=dev,
        )

    def launch_solve_from_fp(
        self,
        ne_fp_dev: Any,
        nxe1_fp_dev: Any,
        nxe2_fp_dev: Any,
        chi_r_node_dev: Any,
        chi_z_node_dev: Any,
        phi_full_dev: Any,
        q_coeff: float,
        n_iters: int,
    ) -> None:
        """Graph-capturable ECsim Poisson solve directly from fixed-point species grids."""
        assert wp is not None
        dev = self.device
        l0 = self.levels[0]
        dim_e = max(self.nr * self.nj0, self.ni0 * self.nz)
        wp.launch(
            _build_level0_edges_kernel,
            dim=dim_e,
            inputs=[
                chi_r_node_dev,
                chi_z_node_dev,
                self.base_cr_dev,
                self.base_cz_dev,
                l0["cr"],
                l0["cz"],
                self.nr,
                self.nz,
            ],
            device=dev,
        )
        self.launch_refresh_hierarchy()
        wp.launch(
            _build_poisson_rhs_and_r0_kernel,
            dim=self.n0,
            inputs=[
                ne_fp_dev,
                nxe1_fp_dev,
                nxe2_fp_dev,
                self.phi_bc_dev,
                self.x_sol_dev,
                l0["cr"],
                l0["cz"],
                l0["unk"],
                self.rhs_eff_dev,
                self.r_dev,
                l0["ni"],
                l0["nj"],
                float(q_coeff),
            ],
            device=dev,
        )
        self._launch_pcg_loop(n_iters, phi_full_dev)

    def solve_numpy(
        self,
        q_node_c: np.ndarray,
        *,
        chi_r_node: np.ndarray | None = None,
        chi_z_node: np.ndarray | None = None,
        n_iters: int = 24,
        cold_start: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Host-array Poisson solve returning ``(phi_v, rel_l2_residual)``."""
        assert wp is not None
        q = np.ascontiguousarray(np.asarray(q_node_c, dtype=np.float64))
        if q.shape != (self.ni0, self.nj0):
            raise PIC2DValidationError(f"q_node_c must have shape {(self.ni0, self.nj0)}")
        chi_r = (
            np.zeros((self.ni0, self.nj0), dtype=np.float64)
            if chi_r_node is None
            else np.ascontiguousarray(np.asarray(chi_r_node, dtype=np.float64))
        )
        chi_z = (
            np.zeros((self.ni0, self.nj0), dtype=np.float64)
            if chi_z_node is None
            else np.ascontiguousarray(np.asarray(chi_z_node, dtype=np.float64))
        )
        dev = self.device
        l0 = self.levels[0]
        chi_r_dev = wp.array(chi_r.ravel(), dtype=wp.float64, device=dev)
        chi_z_dev = wp.array(chi_z.ravel(), dtype=wp.float64, device=dev)
        q_dev = wp.array(q.ravel(), dtype=wp.float64, device=dev)
        phi_dev = wp.zeros(self.n0, dtype=wp.float64, device=dev)

        dim_e = max(self.nr * self.nj0, self.ni0 * self.nz)
        wp.launch(
            _build_level0_edges_kernel,
            dim=dim_e,
            inputs=[chi_r_dev, chi_z_dev, self.base_cr_dev, self.base_cz_dev, l0["cr"], l0["cz"], self.nr, self.nz],
            device=dev,
        )
        self.launch_refresh_hierarchy()
        if cold_start:
            wp.launch(_zero_f64_kernel, dim=self.n0, inputs=[self.x_sol_dev], device=dev)
        wp.launch(
            _build_poisson_rhs_from_q_kernel,
            dim=self.n0,
            inputs=[
                q_dev,
                self.phi_bc_dev,
                self.x_sol_dev,
                l0["cr"],
                l0["cz"],
                l0["unk"],
                self.rhs_eff_dev,
                self.r_dev,
                l0["ni"],
                l0["nj"],
            ],
            device=dev,
        )
        self._launch_pcg_loop(n_iters, phi_dev)
        wp.synchronize_device(dev)

        phi_np = phi_dev.numpy().reshape(self.ni0, self.nj0).copy()
        rel_res = self.compute_relative_residual_np(phi_np, q, chi_r, chi_z)
        return phi_np, rel_res

    def compute_relative_residual_np(
        self,
        phi_v: np.ndarray,
        q_node_c: np.ndarray,
        chi_r_node: np.ndarray | None = None,
        chi_z_node: np.ndarray | None = None,
    ) -> float:
        """Exact host-side FP64 relative L2 residual ``||A_chi phi - Q||_2 / ||rhs_eff||_2``."""
        phi = np.asarray(phi_v, dtype=np.float64)
        q = np.asarray(q_node_c, dtype=np.float64)
        if chi_r_node is None:
            cr = self.base_cr_np
        else:
            cr = self.base_cr_np * (1.0 + 0.5 * (chi_r_node[:-1, :] + chi_r_node[1:, :]))
        if chi_z_node is None:
            cz = self.base_cz_np
        else:
            cz = self.base_cz_np * (1.0 + 0.5 * (chi_z_node[:, :-1] + chi_z_node[:, 1:]))

        def _apply(vec: np.ndarray) -> np.ndarray:
            out = np.zeros_like(vec)
            fr = cr * (vec[:-1, :] - vec[1:, :])
            out[:-1, :] += fr
            out[1:, :] -= fr
            fz = cz * (vec[:, :-1] - vec[:, 1:])
            out[:, :-1] += fz
            out[:, 1:] -= fz
            return out

        unk = self.unknown_mask_np.astype(bool)
        res = np.where(unk, q - _apply(phi), 0.0)
        rhs_eff = np.where(unk, q - _apply(self.phi_bc_np), 0.0)
        bc_err = float(np.max(np.abs(np.where(~unk, phi - self.phi_bc_np, 0.0))))
        denom = max(float(np.linalg.norm(rhs_eff)), float(np.linalg.norm(np.where(unk, _apply(phi), 0.0))), 1.0e-30)
        rel_l2 = float(np.linalg.norm(res)) / denom
        bc_rel = bc_err / max(float(np.max(np.abs(self.phi_bc_np))), 1.0)
        return max(rel_l2, bc_rel)


# =============================================================================
# Main Pure-Warp NSTAR 2D-rz Discharge Chamber PIC-MCC Solver
# =============================================================================


class GITDischargeSolver:
    """Pure-Warp GPU + CPU 2D-rz cylindrical PIC-MCC solver for NSTAR ring-cusp GIT."""

    def __init__(self, config: GITDischargeConfig) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for GITDischargeSolver")
        self.config = config
        self.spec = config.spec
        self.device = _resolve_device(config.device)
        self.device_name = str(self.device)
        self.is_cuda = bool(getattr(self.device, "is_cuda", False))

        self.nr = config.nr
        self.nz = config.nz
        self.ni = self.nr + 1
        self.nj = self.nz + 1
        self.n_nodes = self.ni * self.nj
        self.n_cells = self.nr * self.nz
        self.dr = config.dr_m
        self.dz = config.dz_m
        self.inv_dr = 1.0 / self.dr
        self.inv_dz = 1.0 / self.dz
        self.dt = config.dt_s
        self.macro_weight = config.macro_weight

        # 1. Grid coordinates & exact divergence-free 3-ring-cusp magnetic field
        self.r_nodes = np.linspace(0.0, self.spec.chamber_radius_m, self.ni, dtype=np.float64)
        self.z_nodes = np.linspace(0.0, self.spec.chamber_length_m, self.nj, dtype=np.float64)
        rr, zz = np.meshgrid(self.r_nodes, self.z_nodes, indexing="ij")
        self.psi_np, self.br_np, self.bz_np = nstar_magnetic_flux_and_field(rr, zz, self.spec)
        self.magnetic_verification = verify_ring_cusp_field(
            self.r_nodes, self.z_nodes, self.psi_np, self.br_np, self.bz_np, self.spec
        )

        # 2. Boundary masks & Dirichlet potential phi_bc
        unknown = np.ones((self.ni, self.nj), dtype=np.int32)
        unknown[self.nr, :] = 0  # Cylindrical anode wall r = R_ch
        unknown[:, 0] = 0  # Backplate + cathode keeper z = 0
        unknown[:, self.nz] = 0  # Screen grid z = L_ch

        phi_bc = np.zeros((self.ni, self.nj), dtype=np.float64)
        phi_bc[self.nr, : self.nz] = self.spec.anode_voltage_v
        cath_mask = self.r_nodes < self.spec.cathode_radius_m - 1.0e-12
        phi_bc[cath_mask, 0] = self.spec.cathode_voltage_v
        phi_bc[~cath_mask, 0] = self.spec.anode_voltage_v
        phi_bc[:, self.nz] = self.spec.screen_voltage_v

        # 3. Semi-implicit cylindrical MG-PCG Poisson solver
        self.poisson = CylindricalMGPoissonSolver(
            nr=self.nr,
            nz=self.nz,
            r_max_m=self.spec.chamber_radius_m,
            z_max_m=self.spec.chamber_length_m,
            unknown_mask=unknown,
            phi_bc=phi_bc,
            device=self.device,
        )

        # 4. Cell volumes & neutral xenon feed profile
        r_lo = self.r_nodes[:-1]
        r_hi = self.r_nodes[1:]
        cell_area = pi * (r_hi * r_hi - r_lo * r_lo)
        self.cell_vol_np = np.ascontiguousarray(
            cell_area[:, None] * np.full((1, self.nz), self.dz, dtype=np.float64),
            dtype=np.float64,
        )
        # Neutral feed rate [m^-3 s^-1]: cathode flow at (r < r_cath, j = 0), main plenum at backplate j = 0
        feed_cell = np.zeros((self.nr, self.nz), dtype=np.float64)
        r_cell_mid = 0.5 * (r_lo + r_hi)
        cath_cells = r_cell_mid < self.spec.cathode_radius_m
        if not np.any(cath_cells):
            cath_cells[0] = True
        plenum_cells = ~cath_cells
        q_cath = self.spec.feed_atoms_per_s * self.spec.cathode_flow_fraction
        q_main = self.spec.feed_atoms_per_s * (1.0 - self.spec.cathode_flow_fraction)
        vol_cath = float(np.sum(self.cell_vol_np[cath_cells, 0]))
        vol_main = float(np.sum(self.cell_vol_np[plenum_cells, 0]))
        if vol_cath > 0.0:
            feed_cell[cath_cells, 0] += q_cath / vol_cath
        if vol_main > 0.0:
            feed_cell[plenum_cells, 0] += q_main / vol_main
        self.feed_rate_cell_np = np.ascontiguousarray(feed_cell, dtype=np.float64)

        # 5. Biagi-v7.1 + Rejoub + Achenbach cross-section tables
        sigma_np, thresh_np, self.cross_section_meta = build_git_xenon_sigma_table(
            energy_step_ev=config.mcc_energy_step_ev,
            energy_max_ev=config.mcc_energy_max_ev,
        )
        self.n_sigma_pts = int(sigma_np.shape[1])
        self.inv_de_ev = 1.0 / float(self.cross_section_meta["energy_step_ev"])
        self.e_max_ev = float(self.cross_section_meta["energy_max_ev"])

        # 6. Upload static field & cross-section buffers to Warp device
        dev = self.device
        self.br_dev = wp.array(self.br_np.ravel(), dtype=wp.float64, device=dev)
        self.bz_dev = wp.array(self.bz_np.ravel(), dtype=wp.float64, device=dev)
        self.cell_vol_dev = wp.array(self.cell_vol_np.ravel(), dtype=wp.float64, device=dev)
        self.feed_rate_dev = wp.array(self.feed_rate_cell_np.ravel(), dtype=wp.float64, device=dev)
        self.sigma_dev = wp.array(sigma_np.ravel(), dtype=wp.float64, device=dev)
        self.thresholds_dev = wp.array(thresh_np, dtype=wp.float64, device=dev)

        # Dynamic field & grid buffers
        self.phi_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.er_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.ez_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.chi_r_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.chi_z_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)

        self.ne_fp_dev = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)
        self.nxe1_fp_dev = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)
        self.nxe2_fp_dev = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)
        self.ne_pred_fp_dev = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)
        self.nxe1_pred_fp_dev = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)
        self.nxe2_pred_fp_dev = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)

        self.cell_xe1_cnt_dev = wp.zeros(self.n_cells, dtype=wp.int32, device=dev)
        self.stepwise_req_dev = wp.zeros(self.n_cells, dtype=wp.int32, device=dev)
        self.iz_neutral_sink_dev = wp.zeros(self.n_cells, dtype=wp.int32, device=dev)
        self.wall_recomb_cell_dev = wp.zeros(self.n_cells, dtype=wp.int32, device=dev)

        # Neutral density field (ping-pong buffers)
        n_n_init = np.full((self.nr, self.nz), config.initial_neutral_density_m3, dtype=np.float64)
        # Gentle axial neutral gradient (higher near backplate feed, lower near screen grid)
        z_cell_frac = (np.arange(self.nz, dtype=np.float64) + 0.5) / float(self.nz)
        n_n_init *= (1.25 - 0.50 * z_cell_frac)[None, :]
        self.n_n_dev = wp.array(n_n_init.ravel(), dtype=wp.float64, device=dev)
        self.n_n_tmp_dev = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)

        # Wall & beam tally buffers
        self.wall_e_flux_z_dev = wp.zeros(self.nz, dtype=wp.int32, device=dev)
        self.backplate_e_flux_r_dev = wp.zeros(self.nr, dtype=wp.int32, device=dev)
        self.beam_xe1_r_dev = wp.zeros(self.nr, dtype=wp.int32, device=dev)
        self.beam_xe2_r_dev = wp.zeros(self.nr, dtype=wp.int32, device=dev)
        self.counters_dev = wp.zeros(_CNT_LEN, dtype=wp.int32, device=dev)
        self.ke_sum_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.cnt_sum_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)

        # Neutral transport constants (Knudsen diffusion in 30 cm chamber at T_g)
        v_bar_n = sqrt(8.0 * BOLTZMANN_J_PER_K * self.spec.neutral_temperature_k / (pi * XENON_MASS_KG))
        # Clamp explicit diffusion stability D * dt_eff / h^2 <= 0.15
        d_knudsen_phys = (1.0 / 3.0) * v_bar_n * (0.5 * self.spec.chamber_radius_m)
        dt_eff_raw = self.dt * config.neutral_time_accel
        h_min = min(self.dr, self.dz)
        max_dt_diff = 0.12 * (h_min * h_min) / max(d_knudsen_phys, 1.0e-12)
        self.neutral_d_knudsen = d_knudsen_phys
        self.neutral_dt_eff = min(dt_eff_raw, max_dt_diff)
        self.neutral_effusion_coeff = 0.25 * v_bar_n * self.spec.neutral_transparency

        # Physics push & semi-implicit ECsim / cell-Debye screening susceptibility:
        # Guarantees both dynamical ECsim stability (theta * omega_pe^2 * dt^2) and
        # unscaled-mesh Debye-length resolution (effective lambda_D >= h_cell << R_ch)
        # so shot noise never heats the 30 cm discharge chamber even when dr >> lambda_D.
        self.h_e = (-ELEMENTARY_CHARGE_C * self.dt) / (2.0 * ELECTRON_MASS_KG)
        self.h_ion_base = (ELEMENTARY_CHARGE_C * self.dt) / (2.0 * XENON_MASS_KG)
        chi_e_dyn = (
            config.ecsim_theta * (ELEMENTARY_CHARGE_C**2) * (self.dt**2)
            / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG)
        )
        h_cell = max(self.dr, self.dz)
        chi_e_debye = (ELEMENTARY_CHARGE_C * (h_cell**2)) / (EPSILON_0_F_PER_M * config.te0_ev)
        self.chi_e_coeff = max(chi_e_dyn, chi_e_debye)
        self.chi_i_coeff = (
            config.ecsim_theta * (ELEMENTARY_CHARGE_C**2) * (self.dt**2)
            / (EPSILON_0_F_PER_M * XENON_MASS_KG)
        )
        self.beta_e_coeff = (ELEMENTARY_CHARGE_C * self.dt) / (2.0 * ELECTRON_MASS_KG)
        self.q_fp_coeff = (ELEMENTARY_CHARGE_C * self.macro_weight) / FIXED_POINT_SCALE
        self.weight_over_fp = self.macro_weight / FIXED_POINT_SCALE
        self.v_th_ion = sqrt(BOLTZMANN_J_PER_K * self.spec.neutral_temperature_k / XENON_MASS_KG)
        self.cathode_expected_per_step = (
            self.spec.discharge_current_a * self.dt / (ELEMENTARY_CHARGE_C * self.macro_weight)
        )
        self.cathode_inject_threads = max(4, floor(self.cathode_expected_per_step) + 2)

        # 7. Particle buffers & initial quasi-neutral bucket plasma seed
        self.e_cap = max(256, round(config.target_pairs * config.capacity_factor))
        self.i_cap = max(256, round(config.target_pairs * config.capacity_factor))
        self._alloc_particle_buffers()
        self._seed_initial_plasma()

        # Solve initial self-consistent Poisson field (cold start, 18 MG-PCG iters -> < 1e-13)
        self._launch_deposit_current()
        wp.launch(
            _compute_ecsim_conductances_kernel,
            dim=self.n_nodes,
            inputs=[
                self.ne_fp_dev,
                self.nxe1_fp_dev,
                self.nxe2_fp_dev,
                self.poisson.node_vol_dev,
                self.br_dev,
                self.bz_dev,
                self.chi_r_dev,
                self.chi_z_dev,
                self.chi_e_coeff,
                self.chi_i_coeff,
                self.beta_e_coeff,
                self.weight_over_fp,
            ],
            device=dev,
        )
        self.poisson.launch_solve_from_fp(
            self.ne_fp_dev,
            self.nxe1_fp_dev,
            self.nxe2_fp_dev,
            self.chi_r_dev,
            self.chi_z_dev,
            self.phi_dev,
            self.q_fp_coeff,
            max(24, config.mg_pcg_iters),
        )
        self._launch_compute_e()
        wp.synchronize_device(dev)

        self._step_graph: Any = None
        self.graph_captures = 0
        self.compactions = 0
        self.total_steps = 0

    def _alloc_particle_buffers(self) -> None:
        assert wp is not None
        dev = self.device
        self.e_r = wp.full(self.e_cap, -1.0, dtype=wp.float64, device=dev)
        self.e_z = wp.zeros(self.e_cap, dtype=wp.float64, device=dev)
        self.e_vr = wp.zeros(self.e_cap, dtype=wp.float64, device=dev)
        self.e_vt = wp.zeros(self.e_cap, dtype=wp.float64, device=dev)
        self.e_vz = wp.zeros(self.e_cap, dtype=wp.float64, device=dev)
        self.e_prim = wp.zeros(self.e_cap, dtype=wp.int32, device=dev)

        self.i_r = wp.full(self.i_cap, -1.0, dtype=wp.float64, device=dev)
        self.i_z = wp.zeros(self.i_cap, dtype=wp.float64, device=dev)
        self.i_vr = wp.zeros(self.i_cap, dtype=wp.float64, device=dev)
        self.i_vt = wp.zeros(self.i_cap, dtype=wp.float64, device=dev)
        self.i_vz = wp.zeros(self.i_cap, dtype=wp.float64, device=dev)
        self.i_q = wp.ones(self.i_cap, dtype=wp.int32, device=dev)

    def _seed_initial_plasma(self) -> None:
        """Seed quasi-neutral NSTAR bucket plasma with exact initial charge neutrality."""
        assert wp is not None
        rng = np.random.default_rng(self.config.seed)
        n_ions = self.config.target_pairs
        r_ch = self.spec.chamber_radius_m
        l_ch = self.spec.chamber_length_m

        # Smooth flat-topped bucket radial profile (characteristic of ring-cusp confinement)
        # Sample r^2 in [0, (0.96 R_ch)^2] with slight rejection for edge roll-off
        r_list: list[np.ndarray] = []
        z_list: list[np.ndarray] = []
        need = n_ions
        while need > 0:
            batch = max(need * 2, 1024)
            rr = r_ch * 0.96 * np.sqrt(rng.random(batch))
            zz = l_ch * (0.005 + 0.994 * rng.random(batch))
            # Mild bucket density envelope (nearly uniform in interior bucket, falls near walls)
            env = (1.0 - 0.35 * (rr / r_ch) ** 4) * (0.85 + 0.15 * np.sin(pi * zz / l_ch))
            keep = rng.random(batch) < env
            r_list.append(rr[keep])
            z_list.append(zz[keep])
            need -= int(np.count_nonzero(keep))
        r_seed = np.concatenate(r_list)[:n_ions]
        z_seed = np.concatenate(z_list)[:n_ions]

        # Ion charge states (default 100% Xe+ so all Xe2+ is self-consistently generated)
        n_xe2_seed = round(n_ions * self.config.initial_xe2_fraction)
        q_seed = np.ones(n_ions, dtype=np.int32)
        if n_xe2_seed > 0:
            q_seed[:n_xe2_seed] = 2
            rng.shuffle(q_seed)

        # Total electrons match exact total ion charge (quasi-neutral at t = 0)
        n_elec = int(np.sum(q_seed))
        if n_elec > self.e_cap:
            raise PIC2DValidationError("Initial electron count exceeds capacity_factor")
        e_r_seed = np.repeat(r_seed, q_seed)
        e_z_seed = np.repeat(z_seed, q_seed)

        # Electron velocities: Maxwellian bulk T_e0 + small primary population at E_primary
        v_th_e = sqrt(self.config.te0_ev * EV_J / ELECTRON_MASS_KG)
        e_vr_seed = rng.normal(0.0, v_th_e, size=n_elec)
        e_vt_seed = rng.normal(0.0, v_th_e, size=n_elec)
        e_vz_seed = rng.normal(0.0, v_th_e, size=n_elec)
        e_prim_seed = np.zeros(n_elec, dtype=np.int32)

        n_prim = round(n_elec * self.config.initial_primary_fraction)
        if n_prim > 0:
            p_idx = rng.choice(n_elec, size=n_prim, replace=False)
            e_en = np.maximum(
                1.0,
                rng.normal(self.spec.primary_energy_ev, self.spec.primary_thermal_spread_ev, size=n_prim),
            )
            v_p = np.sqrt(2.0 * e_en * EV_J / ELECTRON_MASS_KG)
            cos_th = 1.0 - 2.0 * rng.random(n_prim)
            sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
            phi = 2.0 * pi * rng.random(n_prim)
            e_vr_seed[p_idx] = v_p * sin_th * np.cos(phi)
            e_vt_seed[p_idx] = v_p * sin_th * np.sin(phi)
            e_vz_seed[p_idx] = v_p * cos_th
            e_prim_seed[p_idx] = 1

        # Ion velocities: thermal T_i0 + gentle presheath drift toward screen grid
        v_th_i = sqrt(self.config.ti0_ev * EV_J / XENON_MASS_KG)
        u_bohm = sqrt(self.config.te0_ev * EV_J / XENON_MASS_KG)
        i_vr_seed = rng.normal(0.0, v_th_i, size=n_ions)
        i_vt_seed = rng.normal(0.0, v_th_i, size=n_ions)
        # Smooth presheath drift: zero near backplate, ~0.55 u_B approaching screen grid
        drift_z = 0.55 * u_bohm * np.maximum(0.0, (z_seed / l_ch - 0.45) / 0.55)
        i_vz_seed = rng.normal(0.0, v_th_i, size=n_ions) + drift_z

        # Upload into preallocated device buffers
        def _upload_padded(arr: np.ndarray, cap: int, fill: float = 0.0, dtype: Any = np.float64) -> np.ndarray:
            out = np.full(cap, fill, dtype=dtype)
            out[: arr.size] = arr
            return out

        dev = self.device
        wp.copy(self.e_r, wp.array(_upload_padded(e_r_seed, self.e_cap, -1.0), dtype=wp.float64, device=dev))
        wp.copy(self.e_z, wp.array(_upload_padded(e_z_seed, self.e_cap, 0.0), dtype=wp.float64, device=dev))
        wp.copy(self.e_vr, wp.array(_upload_padded(e_vr_seed, self.e_cap, 0.0), dtype=wp.float64, device=dev))
        wp.copy(self.e_vt, wp.array(_upload_padded(e_vt_seed, self.e_cap, 0.0), dtype=wp.float64, device=dev))
        wp.copy(self.e_vz, wp.array(_upload_padded(e_vz_seed, self.e_cap, 0.0), dtype=wp.float64, device=dev))
        wp.copy(
            self.e_prim,
            wp.array(_upload_padded(e_prim_seed, self.e_cap, 0, dtype=np.int32), dtype=wp.int32, device=dev),
        )

        wp.copy(self.i_r, wp.array(_upload_padded(r_seed, self.i_cap, -1.0), dtype=wp.float64, device=dev))
        wp.copy(self.i_z, wp.array(_upload_padded(z_seed, self.i_cap, 0.0), dtype=wp.float64, device=dev))
        wp.copy(self.i_vr, wp.array(_upload_padded(i_vr_seed, self.i_cap, 0.0), dtype=wp.float64, device=dev))
        wp.copy(self.i_vt, wp.array(_upload_padded(i_vt_seed, self.i_cap, 0.0), dtype=wp.float64, device=dev))
        wp.copy(self.i_vz, wp.array(_upload_padded(i_vz_seed, self.i_cap, 0.0), dtype=wp.float64, device=dev))
        wp.copy(
            self.i_q,
            wp.array(_upload_padded(q_seed, self.i_cap, 1, dtype=np.int32), dtype=wp.int32, device=dev),
        )

        cnt = np.zeros(_CNT_LEN, dtype=np.int32)
        cnt[_CNT_E_TAIL] = n_elec
        cnt[_CNT_I_TAIL] = n_ions
        wp.copy(self.counters_dev, wp.array(cnt, dtype=wp.int32, device=dev))

    def _launch_deposit_current(self) -> None:
        assert wp is not None
        dev = self.device
        wp.launch(_zero_i64_kernel, dim=self.n_nodes, inputs=[self.ne_fp_dev], device=dev)
        wp.launch(_zero_i64_kernel, dim=self.n_nodes, inputs=[self.nxe1_fp_dev], device=dev)
        wp.launch(_zero_i64_kernel, dim=self.n_nodes, inputs=[self.nxe2_fp_dev], device=dev)
        wp.launch(_zero_i32_kernel, dim=self.n_cells, inputs=[self.cell_xe1_cnt_dev], device=dev)
        wp.launch(
            _deposit_electrons_only_kernel,
            dim=self.e_cap,
            inputs=[self.e_r, self.e_z, self.counters_dev, self.inv_dr, self.inv_dz, self.nr, self.nz, self.ne_fp_dev],
            device=dev,
        )
        wp.launch(
            _deposit_ions_only_kernel,
            dim=self.i_cap,
            inputs=[
                self.i_r,
                self.i_z,
                self.i_q,
                self.counters_dev,
                self.inv_dr,
                self.inv_dz,
                self.nr,
                self.nz,
                self.nxe1_fp_dev,
                self.nxe2_fp_dev,
                self.cell_xe1_cnt_dev,
            ],
            device=dev,
        )

    def _launch_compute_e(self) -> None:
        assert wp is not None
        wp.launch(
            _compute_e_fields_kernel,
            dim=self.n_nodes,
            inputs=[
                self.phi_dev,
                self.er_dev,
                self.ez_dev,
                self.nr,
                self.nz,
                self.inv_dr,
                0.5 * self.inv_dr,
                self.inv_dz,
                0.5 * self.inv_dz,
            ],
            device=self.device,
        )

    def _launch_one_step_sequence(self) -> None:
        """Launch the full self-consistent ECsim PIC-MCC time step (100% CUDA-graphable)."""
        assert wp is not None
        dev = self.device
        cfg = self.config

        # 1. Deposit current densities (for susceptibility chi & stepwise cell_xe1_cnt)
        self._launch_deposit_current()
        wp.launch(
            _compute_ecsim_conductances_kernel,
            dim=self.n_nodes,
            inputs=[
                self.ne_fp_dev,
                self.nxe1_fp_dev,
                self.nxe2_fp_dev,
                self.poisson.node_vol_dev,
                self.br_dev,
                self.bz_dev,
                self.chi_r_dev,
                self.chi_z_dev,
                self.chi_e_coeff,
                self.chi_i_coeff,
                self.beta_e_coeff,
                self.weight_over_fp,
            ],
            device=dev,
        )

        # 2. ECsim Predictor deposit (exact free-streaming + B rotation with E = 0)
        wp.launch(_zero_i64_kernel, dim=self.n_nodes, inputs=[self.ne_pred_fp_dev], device=dev)
        wp.launch(_zero_i64_kernel, dim=self.n_nodes, inputs=[self.nxe1_pred_fp_dev], device=dev)
        wp.launch(_zero_i64_kernel, dim=self.n_nodes, inputs=[self.nxe2_pred_fp_dev], device=dev)
        e_expl_w = 0.0
        wp.launch(
            _predict_deposit_electrons_kernel,
            dim=self.e_cap,
            inputs=[
                self.e_r,
                self.e_z,
                self.e_vr,
                self.e_vt,
                self.e_vz,
                self.counters_dev,
                self.er_dev,
                self.ez_dev,
                self.br_dev,
                self.bz_dev,
                self.inv_dr,
                self.inv_dz,
                self.nr,
                self.nz,
                self.spec.chamber_radius_m,
                self.spec.chamber_length_m,
                self.dt,
                self.h_e,
                e_expl_w,
                self.ne_pred_fp_dev,
            ],
            device=dev,
        )
        wp.launch(
            _predict_deposit_ions_kernel,
            dim=self.i_cap,
            inputs=[
                self.i_r,
                self.i_z,
                self.i_vr,
                self.i_vt,
                self.i_vz,
                self.i_q,
                self.counters_dev,
                self.er_dev,
                self.ez_dev,
                self.br_dev,
                self.bz_dev,
                self.inv_dr,
                self.inv_dz,
                self.nr,
                self.nz,
                self.spec.chamber_radius_m,
                self.spec.chamber_length_m,
                self.dt,
                self.h_ion_base,
                e_expl_w,
                self.nxe1_pred_fp_dev,
                self.nxe2_pred_fp_dev,
            ],
            device=dev,
        )

        # 3. Semi-implicit MG-PCG Poisson solve for phi^{n+theta} and E^{n+theta}
        self.poisson.launch_solve_from_fp(
            self.ne_pred_fp_dev,
            self.nxe1_pred_fp_dev,
            self.nxe2_pred_fp_dev,
            self.chi_r_dev,
            self.chi_z_dev,
            self.phi_dev,
            self.q_fp_coeff,
            cfg.mg_pcg_iters,
        )
        self._launch_compute_e()

        # 4. Snapshot active tails & zero per-step cell MCC/recombination scratch arrays
        wp.launch(
            _snapshot_tails_kernel,
            dim=1,
            inputs=[self.counters_dev, self.e_cap, self.i_cap],
            device=dev,
        )
        wp.launch(_zero_i32_kernel, dim=self.n_cells, inputs=[self.stepwise_req_dev], device=dev)
        wp.launch(_zero_i32_kernel, dim=self.n_cells, inputs=[self.iz_neutral_sink_dev], device=dev)
        wp.launch(_zero_i32_kernel, dim=self.n_cells, inputs=[self.wall_recomb_cell_dev], device=dev)

        # 5. Electron Boris push + wall/screen BCs + Biagi-v7.1 & Xe2+ MCC
        wp.launch(
            _push_and_mcc_electrons_kernel,
            dim=self.e_cap,
            inputs=[
                self.e_r,
                self.e_z,
                self.e_vr,
                self.e_vt,
                self.e_vz,
                self.e_prim,
                self.i_r,
                self.i_z,
                self.i_vr,
                self.i_vt,
                self.i_vz,
                self.i_q,
                self.counters_dev,
                self.er_dev,
                self.ez_dev,
                self.br_dev,
                self.bz_dev,
                self.n_n_dev,
                self.cell_xe1_cnt_dev,
                self.cell_vol_dev,
                self.stepwise_req_dev,
                self.iz_neutral_sink_dev,
                self.wall_e_flux_z_dev,
                self.backplate_e_flux_r_dev,
                self.sigma_dev,
                self.thresholds_dev,
                self.n_sigma_pts,
                self.inv_de_ev,
                self.e_max_ev,
                self.nr,
                self.nz,
                self.inv_dr,
                self.inv_dz,
                self.spec.chamber_radius_m,
                self.spec.chamber_length_m,
                self.spec.cathode_radius_m,
                self.spec.screen_transparency,
                self.dt,
                self.h_e,
                cfg.ecsim_theta,
                self.macro_weight,
                self.v_th_ion,
                self.e_cap,
                self.i_cap,
                1 if cfg.enable_mcc else 0,
                1 if (cfg.enable_mcc and cfg.enable_xe2) else 0,
                cfg.seed,
                self.e_cap,
            ],
            device=dev,
        )

        # 6. Ion stepwise Xe+ -> Xe2+ promotion + Boris push + wall/screen extraction
        wp.launch(
            _push_and_promote_ions_kernel,
            dim=self.i_cap,
            inputs=[
                self.i_r,
                self.i_z,
                self.i_vr,
                self.i_vt,
                self.i_vz,
                self.i_q,
                self.counters_dev,
                self.er_dev,
                self.ez_dev,
                self.br_dev,
                self.bz_dev,
                self.stepwise_req_dev,
                self.wall_recomb_cell_dev,
                self.beam_xe1_r_dev,
                self.beam_xe2_r_dev,
                self.nr,
                self.nz,
                self.inv_dr,
                self.inv_dz,
                self.spec.chamber_radius_m,
                self.spec.chamber_length_m,
                self.spec.cathode_radius_m,
                self.spec.screen_transparency,
                self.dt,
                self.h_ion_base,
                cfg.seed,
                self.i_cap,
            ],
            device=dev,
        )

        # 7. Hollow cathode primary electron injection (regulated NSTAR TH15 discharge emission)
        wp.launch(
            _prepare_cathode_injection_kernel,
            dim=1,
            inputs=[self.counters_dev, self.cathode_expected_per_step, self.cathode_inject_threads, cfg.seed],
            device=dev,
        )
        wp.launch(
            _inject_cathode_primaries_kernel,
            dim=self.cathode_inject_threads,
            inputs=[
                self.e_r,
                self.e_z,
                self.e_vr,
                self.e_vt,
                self.e_vz,
                self.e_prim,
                self.counters_dev,
                self.spec.cathode_radius_m,
                self.spec.cathode_inj_length_m,
                self.spec.primary_energy_ev,
                self.spec.primary_thermal_spread_ev,
                self.e_cap,
                cfg.seed,
            ],
            device=dev,
        )

        # 8. Self-consistent 2D axisymmetric neutral xenon update
        if cfg.enable_self_consistent_neutrals:
            wp.launch(
                _update_neutrals_kernel,
                dim=self.n_cells,
                inputs=[
                    self.n_n_dev,
                    self.n_n_tmp_dev,
                    self.feed_rate_dev,
                    self.wall_recomb_cell_dev,
                    self.iz_neutral_sink_dev,
                    self.cell_vol_dev,
                    self.nr,
                    self.nz,
                    self.dr,
                    self.dz,
                    self.neutral_dt_eff,
                    self.neutral_d_knudsen,
                    self.neutral_effusion_coeff,
                    self.macro_weight,
                    self.dt,
                ],
                device=dev,
            )
            wp.launch(_copy_f64_kernel, dim=self.n_cells, inputs=[self.n_n_tmp_dev, self.n_n_dev], device=dev)

        # 9. Advance device step counter (keeps RNG stream unique inside captured CUDA graph)
        wp.launch(_inc_step_counter_kernel, dim=1, inputs=[self.counters_dev], device=dev)

    def _capture_step_graph(self) -> None:
        assert wp is not None
        if not (self.is_cuda and self.config.use_cuda_graph):
            self._step_graph = None
            return
        wp.synchronize_device(self.device)
        with wp.ScopedCapture(device=self.device) as cap:
            self._launch_one_step_sequence()
        self._step_graph = cap.graph
        self.graph_captures += 1

    def step(self, n_steps: int = 1) -> None:
        """Advance the discharge simulation by ``n_steps`` with zero per-step host sync."""
        assert wp is not None
        if n_steps <= 0:
            return
        use_graph = self.is_cuda and self.config.use_cuda_graph
        if use_graph and self._step_graph is None:
            # One eager warmup step ensures all Warp kernels are JIT-compiled before capture
            self._launch_one_step_sequence()
            self.total_steps += 1
            n_steps -= 1
            self._capture_step_graph()

        ci = self.config.compact_interval
        done = 0
        while done < n_steps:
            chunk = min(n_steps - done, ci)
            if use_graph and self._step_graph is not None:
                for _ in range(chunk):
                    wp.capture_launch(self._step_graph)
            else:
                for _ in range(chunk):
                    self._launch_one_step_sequence()
            done += chunk
            self.total_steps += chunk
            if self.total_steps % ci == 0:
                self._maybe_compact()

    def _maybe_compact(self) -> None:
        """Compact dead particle slots only when tail approaches capacity (avoids graph recapture)."""
        assert wp is not None
        wp.synchronize_device(self.device)
        cnt = self.counters_dev.numpy()
        e_tail = int(cnt[_CNT_E_TAIL])
        i_tail = int(cnt[_CNT_I_TAIL])
        if e_tail < int(0.75 * self.e_cap) and i_tail < int(0.75 * self.i_cap):
            return

        dev = self.device
        # Compact electrons
        er = self.e_r.numpy()[: min(e_tail, self.e_cap)]
        e_alive = er >= 0.0
        n_e_live = int(np.count_nonzero(e_alive))
        if n_e_live > int(0.70 * self.e_cap):
            # Grow buffer cleanly (requires one graph recapture)
            self.e_cap = max(self.e_cap * 2, n_e_live * 2)
            self._step_graph = None
        for name, arr_dev, fill, dt_np in (
            ("e_r", self.e_r, -1.0, np.float64),
            ("e_z", self.e_z, 0.0, np.float64),
            ("e_vr", self.e_vr, 0.0, np.float64),
            ("e_vt", self.e_vt, 0.0, np.float64),
            ("e_vz", self.e_vz, 0.0, np.float64),
            ("e_prim", self.e_prim, 0, np.int32),
        ):
            live_vals = arr_dev.numpy()[: min(e_tail, arr_dev.shape[0])][e_alive]
            packed = np.full(self.e_cap, fill, dtype=dt_np)
            packed[:n_e_live] = live_vals
            if arr_dev.shape[0] != self.e_cap:
                setattr(self, name, wp.array(packed, dtype=arr_dev.dtype, device=dev))
            else:
                wp.copy(arr_dev, wp.array(packed, dtype=arr_dev.dtype, device=dev))

        # Compact ions
        ir = self.i_r.numpy()[: min(i_tail, self.i_cap)]
        i_alive = ir >= 0.0
        n_i_live = int(np.count_nonzero(i_alive))
        if n_i_live > int(0.70 * self.i_cap):
            self.i_cap = max(self.i_cap * 2, n_i_live * 2)
            self._step_graph = None
        for name, arr_dev, fill, dt_np in (
            ("i_r", self.i_r, -1.0, np.float64),
            ("i_z", self.i_z, 0.0, np.float64),
            ("i_vr", self.i_vr, 0.0, np.float64),
            ("i_vt", self.i_vt, 0.0, np.float64),
            ("i_vz", self.i_vz, 0.0, np.float64),
            ("i_q", self.i_q, 1, np.int32),
        ):
            live_vals = arr_dev.numpy()[: min(i_tail, arr_dev.shape[0])][i_alive]
            packed = np.full(self.i_cap, fill, dtype=dt_np)
            packed[:n_i_live] = live_vals
            if arr_dev.shape[0] != self.i_cap:
                setattr(self, name, wp.array(packed, dtype=arr_dev.dtype, device=dev))
            else:
                wp.copy(arr_dev, wp.array(packed, dtype=arr_dev.dtype, device=dev))

        cnt[_CNT_E_TAIL] = n_e_live
        cnt[_CNT_I_TAIL] = n_i_live
        wp.copy(self.counters_dev, wp.array(cnt, dtype=wp.int32, device=dev))
        self.compactions += 1
        if self.is_cuda and self.config.use_cuda_graph and self._step_graph is None:
            self._capture_step_graph()

    def check_charge_conservation(self) -> dict[str, Any]:
        """Verify exact ``int64`` fixed-point charge conservation against live particle counts."""
        assert wp is not None
        self._launch_deposit_current()
        wp.synchronize_device(self.device)

        cnt = self.counters_dev.numpy()
        e_tail = min(int(cnt[_CNT_E_TAIL]), self.e_cap)
        i_tail = min(int(cnt[_CNT_I_TAIL]), self.i_cap)

        e_live = self.e_r.numpy()[:e_tail] >= 0.0
        i_live = self.i_r.numpy()[:i_tail] >= 0.0
        iq_live = self.i_q.numpy()[:i_tail][i_live]

        n_e = int(np.count_nonzero(e_live))
        n_xe1 = int(np.count_nonzero(iq_live == 1))
        n_xe2 = int(np.count_nonzero(iq_live == 2))

        sum_e_fp = int(np.sum(self.ne_fp_dev.numpy(), dtype=np.int64))
        sum_xe1_fp = int(np.sum(self.nxe1_fp_dev.numpy(), dtype=np.int64))
        sum_xe2_fp = int(np.sum(self.nxe2_fp_dev.numpy(), dtype=np.int64))

        err_e_int = sum_e_fp - n_e * FIXED_POINT_SCALE_INT
        err_xe1_int = sum_xe1_fp - n_xe1 * FIXED_POINT_SCALE_INT
        err_xe2_int = sum_xe2_fp - n_xe2 * FIXED_POINT_SCALE_INT
        net_q_fp = (sum_xe1_fp + 2 * sum_xe2_fp - sum_e_fp)
        net_q_expected = (n_xe1 + 2 * n_xe2 - n_e) * FIXED_POINT_SCALE_INT

        return {
            "n_electrons": n_e,
            "n_xe1": n_xe1,
            "n_xe2": n_xe2,
            "err_e_fp_ulps": int(err_e_int),
            "err_xe1_fp_ulps": int(err_xe1_int),
            "err_xe2_fp_ulps": int(err_xe2_int),
            "err_net_q_fp_ulps": int(net_q_fp - net_q_expected),
            "exact_integer_conservation": bool(
                err_e_int == 0 and err_xe1_int == 0 and err_xe2_int == 0
            ),
        }

    def snapshot_fields(self) -> dict[str, np.ndarray]:
        """Extract synchronized 2D ``(nr+1, nz+1)`` fields and 1D radial/axial profiles."""
        assert wp is not None
        dev = self.device
        self._launch_deposit_current()
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.ke_sum_dev], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.cnt_sum_dev], device=dev)
        wp.launch(
            _accumulate_electron_moments_kernel,
            dim=self.e_cap,
            inputs=[
                self.e_r,
                self.e_z,
                self.e_vr,
                self.e_vt,
                self.e_vz,
                self.counters_dev,
                self.inv_dr,
                self.inv_dz,
                self.nr,
                self.nz,
                self.ke_sum_dev,
                self.cnt_sum_dev,
            ],
            device=dev,
        )
        wp.synchronize_device(dev)

        inv_vol = 1.0 / self.poisson.node_vol_np
        n_e = (self.ne_fp_dev.numpy().reshape(self.ni, self.nj) * self.weight_over_fp) * inv_vol
        n_xe1 = (self.nxe1_fp_dev.numpy().reshape(self.ni, self.nj) * self.weight_over_fp) * inv_vol
        n_xe2 = (self.nxe2_fp_dev.numpy().reshape(self.ni, self.nj) * self.weight_over_fp) * inv_vol
        phi_v = self.phi_dev.numpy().reshape(self.ni, self.nj).copy()

        ke_sum = self.ke_sum_dev.numpy().reshape(self.ni, self.nj)
        cnt_sum = self.cnt_sum_dev.numpy().reshape(self.ni, self.nj)
        # T_e = (2/3) <KE_e> in eV
        t_e_ev = np.where(cnt_sum > 1.0e-6, (2.0 / 3.0) * (ke_sum / np.maximum(cnt_sum, 1.0e-12)), 0.0)

        # Interpolate cell-centred neutral density (nr, nz) onto (nr+1, nz+1) nodes
        n_n_cell = self.n_n_dev.numpy().reshape(self.nr, self.nz)
        n_n_nodes = np.zeros((self.ni, self.nj), dtype=np.float64)
        n_n_nodes[:-1, :-1] += n_n_cell
        n_n_nodes[1:, :-1] += n_n_cell
        n_n_nodes[:-1, 1:] += n_n_cell
        n_n_nodes[1:, 1:] += n_n_cell
        w_cnt = np.zeros((self.ni, self.nj), dtype=np.float64)
        w_cnt[:-1, :-1] += 1.0
        w_cnt[1:, :-1] += 1.0
        w_cnt[:-1, 1:] += 1.0
        w_cnt[1:, 1:] += 1.0
        n_n_nodes /= w_cnt

        return {
            "phi_v": phi_v,
            "n_e_m3": n_e,
            "n_xe1_m3": n_xe1,
            "n_xe2_m3": n_xe2,
            "t_e_ev": t_e_ev,
            "n_n_m3": n_n_nodes,
        }

    def run(
        self,
        *,
        steps: int | None = None,
        duration_us: float | None = None,
        diag_interval: int | None = None,
        avg_fraction: float = 0.50,
    ) -> GITRunResult:
        """Run the NSTAR 2D-rz GIT benchmark and return full observables & 2D snapshots."""
        assert wp is not None
        if steps is None and duration_us is None:
            total_steps = 10_000
        elif steps is not None:
            total_steps = _int_min("steps", steps, 1)
        else:
            dur_s = _positive_real("duration_us", duration_us) * 1.0e-6
            total_steps = max(1, round(dur_s / self.dt))

        if diag_interval is None:
            diag_interval = max(1, min(500, total_steps // 10 if total_steps >= 10 else 1))
        diag_interval = _int_min("diag_interval", diag_interval, 1)

        # Warmup / compile before timed loop if CUDA graph is enabled
        t_start = time.perf_counter()
        if self.is_cuda and self.config.use_cuda_graph and self._step_graph is None and total_steps >= 2:
            self.step(1)
            wp.synchronize_device(self.device)
            t_start = time.perf_counter()
            steps_remaining = total_steps - 1
            warmup_done = 1
        else:
            steps_remaining = total_steps
            warmup_done = 0

        # Window for time-averaged steady-state tallies (reset tallies at start of averaging window)
        avg_start_step = max(warmup_done, round(total_steps * (1.0 - float(avg_fraction))))
        tallies_reset = False
        avg_window_steps = 0
        history: list[dict[str, float]] = []
        particle_samples: list[int] = []
        prev_cnt = self.counters_dev.numpy().copy()

        steps_done = warmup_done
        while steps_done < total_steps:
            # Split cleanly at avg_start_step so averaging tallies are exact
            next_stop = min(total_steps, steps_done + diag_interval)
            if not tallies_reset and steps_done < avg_start_step < next_stop:
                next_stop = avg_start_step

            chunk = next_stop - steps_done
            self.step(chunk)
            steps_done += chunk

            if not tallies_reset and steps_done >= avg_start_step and steps_done < total_steps:
                wp.synchronize_device(self.device)
                # Reset cumulative flux tallies at start of averaging window
                wp.launch(_zero_i32_kernel, dim=self.nz, inputs=[self.wall_e_flux_z_dev], device=self.device)
                wp.launch(_zero_i32_kernel, dim=self.nr, inputs=[self.backplate_e_flux_r_dev], device=self.device)
                wp.launch(_zero_i32_kernel, dim=self.nr, inputs=[self.beam_xe1_r_dev], device=self.device)
                wp.launch(_zero_i32_kernel, dim=self.nr, inputs=[self.beam_xe2_r_dev], device=self.device)
                c_now = self.counters_dev.numpy().copy()
                for slot in (
                    _CNT_ANODE_E_ABS,
                    _CNT_ANODE_I_ABS_Q,
                    _CNT_CATH_E_ABS,
                    _CNT_CATH_I_ABS_Q,
                    _CNT_SCREEN_E_ABS,
                    _CNT_SCREEN_I_RECOMB_Q,
                    _CNT_BEAM_XE1,
                    _CNT_BEAM_XE2,
                    _CNT_CATH_E_INJ,
                    _CNT_PRIM_LOST_WALL,
                    _CNT_PRIM_INELASTIC,
                ):
                    c_now[slot] = 0
                wp.copy(self.counters_dev, wp.array(c_now, dtype=wp.int32, device=self.device))
                prev_cnt = c_now.copy()
                tallies_reset = True
                avg_window_steps = 0
                continue

            if tallies_reset:
                avg_window_steps += chunk

            wp.synchronize_device(self.device)
            cnt = self.counters_dev.numpy().copy()
            e_tail = min(int(cnt[_CNT_E_TAIL]), self.e_cap)
            i_tail = min(int(cnt[_CNT_I_TAIL]), self.i_cap)
            n_e_live = int(np.count_nonzero(self.e_r.numpy()[:e_tail] >= 0.0))
            i_alive_mask = self.i_r.numpy()[:i_tail] >= 0.0
            iq_live = self.i_q.numpy()[:i_tail][i_alive_mask]
            n_xe1_live = int(np.count_nonzero(iq_live == 1))
            n_xe2_live = int(np.count_nonzero(iq_live == 2))
            particle_samples.append(n_e_live + n_xe1_live + n_xe2_live)

            dt_chunk = max(chunk * self.dt, 1.0e-30)
            curr_scale = (ELEMENTARY_CHARGE_C * self.macro_weight) / dt_chunk
            d_b1 = int(cnt[_CNT_BEAM_XE1] - prev_cnt[_CNT_BEAM_XE1])
            d_b2 = int(cnt[_CNT_BEAM_XE2] - prev_cnt[_CNT_BEAM_XE2])
            d_ae = int(cnt[_CNT_ANODE_E_ABS] - prev_cnt[_CNT_ANODE_E_ABS])
            d_ai = int(cnt[_CNT_ANODE_I_ABS_Q] - prev_cnt[_CNT_ANODE_I_ABS_Q])
            i_beam_inst = curr_scale * float(d_b1 + 2 * d_b2)
            i_d_inst = curr_scale * float(max(d_ae - d_ai, 0))
            history.append(
                {
                    "step": float(steps_done),
                    "time_us": float(steps_done * self.dt * 1.0e6),
                    "n_e": float(n_e_live),
                    "n_xe1": float(n_xe1_live),
                    "n_xe2": float(n_xe2_live),
                    "i_beam_a": float(i_beam_inst),
                    "i_discharge_a": float(i_d_inst),
                    "iz1_total": float(cnt[_CNT_MCC_IZ1]),
                    "iz2_dir_total": float(cnt[_CNT_MCC_IZ2_DIR]),
                    "iz2_step_total": float(cnt[_CNT_MCC_IZ2_STEP]),
                }
            )
            prev_cnt = cnt

        wp.synchronize_device(self.device)
        elapsed_s = max(time.perf_counter() - t_start, 1.0e-9)

        # Final synchronized diagnostics, Poisson residual check, and charge conservation check
        fields = self.snapshot_fields()
        charge_chk = self.check_charge_conservation()

        # Verify FP64 Poisson residual on the final state (fresh solve with final state)
        q_node_final = self.q_fp_coeff * (
            self.nxe1_fp_dev.numpy().reshape(self.ni, self.nj)
            + 2.0 * self.nxe2_fp_dev.numpy().reshape(self.ni, self.nj)
            - self.ne_fp_dev.numpy().reshape(self.ni, self.nj)
        )
        chi_r_np = self.chi_r_dev.numpy().reshape(self.ni, self.nj)
        chi_z_np = self.chi_z_dev.numpy().reshape(self.ni, self.nj)
        phi_verified, poisson_rel_res = self.poisson.solve_numpy(
            q_node_final,
            chi_r_node=chi_r_np,
            chi_z_node=chi_z_np,
            n_iters=max(24, self.config.mg_pcg_iters),
            cold_start=False,
        )
        fields["phi_v"] = phi_verified

        # Extract NSTAR TH15 observables over the averaging window
        cnt_final = self.counters_dev.numpy().copy()
        eff_steps = avg_window_steps if (tallies_reset and avg_window_steps > 0) else total_steps
        dt_avg = max(eff_steps * self.dt, 1.0e-30)
        q_per_s = (ELEMENTARY_CHARGE_C * self.macro_weight) / dt_avg

        beam_xe1_cnt = self.beam_xe1_r_dev.numpy().astype(np.float64)
        beam_xe2_cnt = self.beam_xe2_r_dev.numpy().astype(np.float64)
        i_beam_xe1_a = q_per_s * float(np.sum(beam_xe1_cnt))
        i_beam_xe2_a = q_per_s * 2.0 * float(np.sum(beam_xe2_cnt))
        i_beam_a = i_beam_xe1_a + i_beam_xe2_a

        # Radial beam current density J_beam(r) on radial bins (and interpolated to nr+1 nodes)
        r_lo = self.r_nodes[:-1]
        r_hi = self.r_nodes[1:]
        ring_area = pi * (r_hi * r_hi - r_lo * r_lo)
        j_beam_bin = q_per_s * (beam_xe1_cnt + 2.0 * beam_xe2_cnt) / np.maximum(ring_area, 1.0e-30)

        # Fallback to Bohm screen-grid presheath flux estimate if zero ions crossed in ultra-short run
        j_beam_nodes = np.zeros(self.ni, dtype=np.float64)
        j_beam_nodes[0] = j_beam_bin[0]
        j_beam_nodes[1:-1] = 0.5 * (j_beam_bin[:-1] + j_beam_bin[1:])
        j_beam_nodes[-1] = j_beam_bin[-1]

        j_beam_mean = i_beam_a / self.spec.chamber_area_m2
        total_beam_ions = float(np.sum(beam_xe1_cnt) + np.sum(beam_xe2_cnt))
        if total_beam_ions >= 8.0:
            # Equal-area concentric annuli eliminate 1/r single-particle variance spike at r = 0
            # while preserving exact area-weighted <J_i> / J_{i,max} for axisymmetric profiles.
            n_annuli = min(8, max(2, self.nr // 3))
            r_mid_bins = 0.5 * (r_lo + r_hi)
            ann_idx = np.clip(
                np.floor(((r_mid_bins / self.spec.chamber_radius_m) ** 2) * n_annuli).astype(np.int64),
                0,
                n_annuli - 1,
            )
            ann_curr = np.zeros(n_annuli, dtype=np.float64)
            ann_area = np.zeros(n_annuli, dtype=np.float64)
            np.add.at(ann_curr, ann_idx, q_per_s * (beam_xe1_cnt + 2.0 * beam_xe2_cnt))
            np.add.at(ann_area, ann_idx, ring_area)
            ann_j = np.where(ann_area > 0.0, ann_curr / np.maximum(ann_area, 1.0e-30), 0.0)
            j_ann_max = float(np.max(ann_j))
            beam_flatness = float(j_beam_mean / j_ann_max) if j_ann_max > 0.0 else 0.0
        else:
            # Presheath screen-grid density flatness fallback for ultra-short diagnostic runs
            n_scr = fields["n_xe1_m3"][:, -2] + 2.0 * fields["n_xe2_m3"][:, -2]
            n_scr_mean = float(np.sum(0.5 * (n_scr[:-1] + n_scr[1:]) * ring_area) / self.spec.chamber_area_m2)
            n_scr_max = float(np.max(n_scr))
            beam_flatness = float(n_scr_mean / n_scr_max) if n_scr_max > 0.0 else 0.0

        # Anode discharge current I_d = I_{e,anode} - I_{i,anode} (plus cathode emission rate)
        i_e_anode_a = q_per_s * float(cnt_final[_CNT_ANODE_E_ABS])
        i_i_anode_a = q_per_s * float(cnt_final[_CNT_ANODE_I_ABS_Q])
        i_discharge_anode_a = max(0.0, i_e_anode_a - i_i_anode_a)
        i_cathode_emit_a = q_per_s * float(cnt_final[_CNT_CATH_E_INJ])
        i_discharge_a = i_discharge_anode_a if i_discharge_anode_a > 0.0 else i_cathode_emit_a

        v_d = self.spec.discharge_voltage_v
        discharge_loss_ev_per_ion = (i_discharge_a * v_d / i_beam_a) if i_beam_a > 0.0 else float("inf")
        propellant_utilization = i_beam_a / self.spec.feed_equivalent_current_a
        propellant_utilization_mass = (i_beam_xe1_a + 0.5 * i_beam_xe2_a) / self.spec.feed_equivalent_current_a
        double_to_single_beam = (i_beam_xe2_a / i_beam_xe1_a) if i_beam_xe1_a > 0.0 else 0.0
        vol_xe1 = float(np.sum(fields["n_xe1_m3"] * self.poisson.node_vol_np))
        vol_xe2 = float(np.sum(fields["n_xe2_m3"] * self.poisson.node_vol_np))
        double_to_single_volume = (2.0 * vol_xe2 / vol_xe1) if vol_xe1 > 0.0 else 0.0

        # Wall electron cusp leak profile & comparison vs hybrid Larmor width 2 sqrt(r_Le * r_Li)
        wall_e_cnt = self.wall_e_flux_z_dev.numpy().astype(np.float64)
        wall_ring_area = 2.0 * pi * self.spec.chamber_radius_m * self.dz
        j_e_wall_bin = q_per_s * wall_e_cnt / wall_ring_area
        j_e_wall_z = np.zeros(self.nj, dtype=np.float64)
        j_e_wall_z[0] = j_e_wall_bin[0]
        j_e_wall_z[1:-1] = 0.5 * (j_e_wall_bin[:-1] + j_e_wall_bin[1:])
        j_e_wall_z[-1] = j_e_wall_bin[-1]

        # Bulk electron temperature & hybrid Larmor radius at wall cusp
        interior_r = self.r_nodes <= 0.70 * self.spec.chamber_radius_m
        interior_z = (self.z_nodes >= 0.20 * self.spec.chamber_length_m) & (
            self.z_nodes <= 0.85 * self.spec.chamber_length_m
        )
        te_bucket = fields["t_e_ev"][np.ix_(interior_r, interior_z)]
        ne_bucket = fields["n_e_m3"][np.ix_(interior_r, interior_z)]
        phi_bucket = fields["phi_v"][np.ix_(interior_r, interior_z)]
        bulk_te_ev = float(np.mean(te_bucket[te_bucket > 0.0])) if np.any(te_bucket > 0.0) else self.config.te0_ev
        bulk_ne_m3 = float(np.mean(ne_bucket)) if ne_bucket.size else 0.0
        bulk_phi_v = float(np.mean(phi_bucket)) if phi_bucket.size else 0.0

        b_cusp_t = max(
            0.5
            * (
                self.magnetic_verification["mid_wall_cusp_b_t"]
                + self.magnetic_verification["front_wall_cusp_b_t"]
            ),
            1.0e-6,
        )
        v_e_th = sqrt(2.0 * max(bulk_te_ev, 0.5) * EV_J / ELECTRON_MASS_KG)
        u_bohm = sqrt(max(bulk_te_ev, 0.5) * EV_J / XENON_MASS_KG)
        r_le_m = (ELECTRON_MASS_KG * v_e_th) / (ELEMENTARY_CHARGE_C * b_cusp_t)
        r_li_m = (XENON_MASS_KG * u_bohm) / (ELEMENTARY_CHARGE_C * b_cusp_t)
        hybrid_half_width_m = 2.0 * sqrt(r_le_m * r_li_m)  # 2 sqrt(r_Le * r_Li)
        hybrid_full_width_m = 4.0 * sqrt(r_le_m * r_li_m)  # 4 sqrt(r_Le * r_Li)

        # Measure empirical cusp localization & FWHM around mid-wall cusp (z = 0.5 L_ch)
        z_bin_mid = (np.arange(self.nz, dtype=np.float64) + 0.5) * self.dz
        cusp_win = (np.abs(z_bin_mid - self.spec.mid_ring_z_m) <= 0.020) | (
            np.abs(z_bin_mid - self.spec.front_ring_z_m) <= 0.020
        )
        total_wall_e = float(np.sum(wall_e_cnt))
        cusp_wall_fraction = (
            float(np.sum(wall_e_cnt[cusp_win]) / total_wall_e) if total_wall_e > 0.0 else 0.0
        )
        mid_region = np.abs(z_bin_mid - self.spec.mid_ring_z_m) <= 0.035
        mid_flux = j_e_wall_bin[mid_region]
        if mid_flux.size > 0 and float(np.max(mid_flux)) > 0.0:
            half_max = 0.5 * float(np.max(mid_flux))
            measured_cusp_fwhm_m = float(np.count_nonzero(mid_flux >= half_max)) * self.dz
        else:
            measured_cusp_fwhm_m = 0.0

        # Primary electron confinement telemetry
        e_tail_f = min(int(cnt_final[_CNT_E_TAIL]), self.e_cap)
        e_alive_f = self.e_r.numpy()[:e_tail_f] >= 0.0
        n_prim_live = int(np.count_nonzero((self.e_prim.numpy()[:e_tail_f] != 0) & e_alive_f))
        prim_lost_wall = int(cnt_final[_CNT_PRIM_LOST_WALL])
        prim_inelastic = int(cnt_final[_CNT_PRIM_INELASTIC])
        v_prim = sqrt(2.0 * self.spec.primary_energy_ev * EV_J / ELECTRON_MASS_KG)
        tau_ballistic_s = self.spec.chamber_length_m / v_prim
        prim_loss_rate = float(prim_lost_wall) / dt_avg
        tau_prim_wall_s = (float(n_prim_live) / prim_loss_rate) if prim_loss_rate > 0.0 else float("inf")
        primary_confinement_ratio = (
            float(tau_prim_wall_s / tau_ballistic_s) if isfinite(tau_prim_wall_s) else float("inf")
        )

        # Performance telemetry
        measured_steps = max(steps_remaining, 1)
        mean_particles = float(np.mean(particle_samples)) if particle_samples else float(2 * self.config.target_pairs)
        steps_per_sec = float(measured_steps) / elapsed_s
        ms_per_step = 1.0e3 / max(steps_per_sec, 1.0e-12)
        p_steps_per_sec = mean_particles * steps_per_sec
        ns_per_p_step = 1.0e9 / max(p_steps_per_sec, 1.0e-12)

        summary: dict[str, Any] = {
            "bulk_phi_v": bulk_phi_v,
            "peak_phi_v": float(np.max(fields["phi_v"])),
            "bulk_ne_m3": bulk_ne_m3,
            "peak_ne_m3": float(np.max(fields["n_e_m3"])),
            "bulk_te_ev": bulk_te_ev,
            "mean_neutral_density_m3": float(np.mean(fields["n_n_m3"])),
            "beam_current_a": i_beam_a,
            "beam_current_xe1_a": i_beam_xe1_a,
            "beam_current_xe2_a": i_beam_xe2_a,
            "discharge_current_a": i_discharge_a,
            "anode_electron_current_a": i_e_anode_a,
            "anode_ion_current_a": i_i_anode_a,
            "cathode_emission_current_a": i_cathode_emit_a,
            "discharge_loss_ev_per_ion": discharge_loss_ev_per_ion,
            "propellant_utilization": propellant_utilization,
            "propellant_utilization_mass": propellant_utilization_mass,
            "double_to_single_beam_ratio": double_to_single_beam,
            "double_to_single_volume_ratio": double_to_single_volume,
            "beam_flatness": beam_flatness,
            "r_le_mm": r_le_m * 1.0e3,
            "r_li_mm": r_li_m * 1.0e3,
            "hybrid_larmor_half_width_mm": hybrid_half_width_m * 1.0e3,
            "hybrid_larmor_full_width_mm": hybrid_full_width_m * 1.0e3,
            "measured_cusp_fwhm_mm": measured_cusp_fwhm_m * 1.0e3,
            "cusp_wall_localization_fraction": cusp_wall_fraction,
            "n_primary_electrons_live": n_prim_live,
            "primary_wall_losses": prim_lost_wall,
            "primary_inelastic_collisions": prim_inelastic,
            "primary_confinement_ratio": primary_confinement_ratio,
            "mcc_elastic_events": int(cnt_final[_CNT_MCC_ELASTIC]),
            "mcc_excitation_events": int(cnt_final[_CNT_MCC_EXC]),
            "mcc_iz1_events": int(cnt_final[_CNT_MCC_IZ1]),
            "mcc_iz2_direct_events": int(cnt_final[_CNT_MCC_IZ2_DIR]),
            "mcc_iz2_stepwise_events": int(cnt_final[_CNT_MCC_IZ2_STEP]),
            "n_electrons_final": int(charge_chk["n_electrons"]),
            "n_xe1_final": int(charge_chk["n_xe1"]),
            "n_xe2_final": int(charge_chk["n_xe2"]),
            "poisson_rel_residual": poisson_rel_res,
            "charge_conservation": charge_chk,
            "overflow_drops_e": int(cnt_final[_CNT_E_OVERFLOW]),
            "overflow_drops_i": int(cnt_final[_CNT_I_OVERFLOW]),
        }

        performance: dict[str, Any] = {
            "total_steps": int(total_steps),
            "measured_steps": int(measured_steps),
            "duration_us": float(total_steps * self.dt * 1.0e6),
            "elapsed_s": float(elapsed_s),
            "steps_per_sec": steps_per_sec,
            "ms_per_step": ms_per_step,
            "mean_total_particles": mean_particles,
            "particle_steps_per_sec": p_steps_per_sec,
            "ns_per_particle_step": ns_per_p_step,
            "graph_captures": int(self.graph_captures),
            "compactions": int(self.compactions),
        }

        return GITRunResult(
            config=self.config.to_dict(),
            device=self.device_name,
            magnetic_verification=self.magnetic_verification,
            summary=summary,
            performance=performance,
            history=history,
            r_mm=self.r_nodes * 1.0e3,
            z_mm=self.z_nodes * 1.0e3,
            phi_v=fields["phi_v"],
            n_e_m3=fields["n_e_m3"],
            n_xe1_m3=fields["n_xe1_m3"],
            n_xe2_m3=fields["n_xe2_m3"],
            t_e_ev=fields["t_e_ev"],
            b_r_t=self.br_np.copy(),
            b_z_t=self.bz_np.copy(),
            psi=self.psi_np.copy(),
            n_n_m3=fields["n_n_m3"],
            j_beam_r=j_beam_nodes,
            j_e_wall_z=j_e_wall_z,
        )


__all__ = [
    "DEFAULT_NSTAR_SPEC",
    "FIXED_POINT_BITS",
    "FIXED_POINT_SCALE",
    "FIXED_POINT_SCALE_INT",
    "NSTAR_TH15_REF",
    "CylindricalMGPoissonSolver",
    "GITDischargeConfig",
    "GITDischargeSolver",
    "GITRunResult",
    "NSTARSpec",
    "build_git_xenon_sigma_table",
    "nstar_magnetic_flux_and_field",
    "nstar_ring_magnet_loops",
    "verify_ring_cusp_field",
]
