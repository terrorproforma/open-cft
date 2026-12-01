"""Benchmark G1: NSTAR (30 cm, Deep Space 1) Gridded Ion Thruster (GIT) Single-Aperture
2D-rz Ion Optics + CEX Accelerator-Grid Sputtering Benchmark (NVIDIA Warp CUDA + CPU).

Implements the axisymmetric cylindrical ``(r, z)`` single-aperture ion-optics benchmark
for the NASA NSTAR 30 cm gridded ion thruster at TH15 full-power operating conditions
(Polk et al. 1999; Brophy et al. 2002; Wirz & Katz 2005 CEX2D; Goebel & Katz 2008 Ch. 5;
Sengupta et al. 2004):

Geometry (exact NSTAR TH15 single aperture)
-------------------------------------------
* Domain radius (hexagonal half-pitch): ``R_max = 1.11 mm`` (radial Neumann symmetry
  ``dphi/dr = 0`` at ``r = 0`` and ``r = R_max``).
* Upstream discharge plasma: ``z in [0, 1.50 mm]``, upstream Dirichlet ``V_p = V_screen + 25 V``
  (nominal ``+1125 V``), ``T_e = 5.0 eV``, Bohm-speed ``Xe+`` injection.
* Screen grid (internal solid metal Dirichlet at ``V_screen = +1100 V``, mask ``1``):
  ``z in [1.50, 1.88 mm]`` (``t_s = 0.38 mm``), open aperture ``r < r_s = 0.955 mm``
  (``d_s = 1.91 mm``).
* Inter-grid acceleration gap: ``z in (1.88, 2.54 mm)`` (``l_g = 0.66 mm``).
* Accelerator grid (internal solid metal Dirichlet at ``V_accel = -180 V``, mask ``2``):
  ``z in [2.54, 3.05 mm]`` (``t_a = 0.51 mm``), open aperture ``r < r_a = 0.57 mm``
  (``d_a = 1.14 mm``).
* Downstream neutralization plume: ``z in (3.05, 8.05 mm]`` (``5.00 mm`` downstream),
  exit Dirichlet ``V_exit = 0.0 V``.

Physics & Numerics
------------------
* Pure-Warp (CUDA + CPU) conservative cylindrical finite-volume 2D-rz nonlinear
  Poisson-Boltzmann solver with internal Dirichlet screen/accel metal masks, operator-
  dependent Alcouffe/Dendy Galerkin multigrid preconditioner (``MG-PCG``) inside
  Newton-Raphson, verified to FP64 relative residual ``< 1e-11``.
* Dual-population Boltzmann electron closure (Wirz & Katz CEX2D): upstream discharge
  chamber electrons referenced to ``(V_p, T_e,up = 5 eV)`` and downstream neutralizer
  plume electrons referenced to ``(V_exit = 0 V, T_e,down = 2 eV)``, separated cleanly at
  the negative accelerator-grid saddle barrier where both populations vanish to machine
  precision.
* Full kinetic 2D3V ``Xe+`` macro-ions with exact cylindrical coordinate rotation,
  Verboncoeur (2001) exact cylindrical node volumes, and ``int64`` fixed-point CIC
  deposition (0-ULP charge conservation, deterministic CPU/CUDA parity).
* Free-molecular Clausing conductance neutral xenon density profile ``n_n(r, z)`` +
  resonant Charge-Exchange (CEX) MCC (``Xe+ + Xe -> Xe_fast + Xe+_slow``, Miller et al.
  2002 cross section) generating slow gap/plume CEX ions that accelerate into the
  ``-180 V`` molybdenum accelerator grid barrel and downstream face.
* Eckstein-Preuss / Yamamura molybdenum sputtering model ``Y_Mo(E_i, theta)``
  (``E_th = 27 eV``) tallying barrel radial enlargement rate (``mm/khr``), downstream
  face erosion rate (``mm/khr``), accelerator impingement current fraction
  ``I_accel / I_beam``, beamlet divergence half-angle ``theta_95``, Child-Langmuir
  perveance, and electron backstreaming saddle-point margin ``phi_saddle``.
* Full CUDA Graph capture with zero per-step host-device synchronization on GPU.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import cos, exp, isfinite, log, log10, pi, radians, sqrt
from numbers import Real
from typing import Any

import numpy as np

from .models import (
    BOLTZMANN_J_PER_K,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    XENON_MASS_KG,
    PIC2DConvergenceError,
    PIC2DDeviceError,
    PIC2DValidationError,
)

try:
    import warp as wp
    import warp.utils as wp_utils
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]
    wp_utils = None  # type: ignore[assignment]


# --------------------------------------------------------------------------- Constants

ELECTRODE_OPEN: int = 0
ELECTRODE_SCREEN: int = 1
ELECTRODE_ACCEL: int = 2

FIXED_POINT_BITS: int = 40
FIXED_POINT_SCALE_INT: int = 1 << FIXED_POINT_BITS
FIXED_POINT_SCALE: float = float(FIXED_POINT_SCALE_INT)

# Molybdenum (Mo) target constants (NSTAR accelerator grid)
MO_ATOMIC_MASS_U: float = 95.95
MO_ATOMIC_MASS_KG: float = MO_ATOMIC_MASS_U * 1.66053906660e-27
MO_DENSITY_KG_M3: float = 10280.0
MO_NUMBER_DENSITY_M3: float = MO_DENSITY_KG_M3 / MO_ATOMIC_MASS_KG
MO_ATOMIC_VOLUME_M3: float = 1.0 / MO_NUMBER_DENSITY_M3

# Eckstein-Preuss (2003) / Yamamura (1996) Xe+ -> Mo sputtering parameters
# Calibrated to Rosenberg & Wehner (1962), Doerner et al. (2003), Goebel & Katz (2008)
MO_SPUTTER_THRESHOLD_EV: float = 27.0
MO_SPUTTER_E_TF_EV: float = 847775.1  # Xe (Z=54, M=131.293) on Mo (Z=42, M=95.95)
MO_SPUTTER_Q: float = 20.0
MO_SPUTTER_LAMBDA: float = 12.0
MO_SPUTTER_MU: float = 1.55
MO_SPUTTER_F_ANGLE: float = 1.90
MO_SPUTTER_SIGMA_ANGLE: float = 0.72
MO_GRAZING_CUTOFF_DEG: float = 89.5
MO_COS_THETA_MIN: float = cos(radians(MO_GRAZING_CUTOFF_DEG))

# Miller et al. (2002) J. Appl. Phys. 91, 984 resonant Xe+ - Xe CEX fit:
# sigma_CEX(E) = (87.3 - 13.6 * log10(E_eV)) * 1e-20 m^2
CEX_MILLER_A_A2: float = 87.3
CEX_MILLER_B_A2: float = 13.6
CEX_MIN_ENERGY_EV: float = 0.05
CEX_MIN_SIGMA_M2: float = 1.0e-20

SECONDS_PER_KHOUR: float = 3.6e6
MM_PER_M: float = 1.0e3
NSTAR_APERTURE_COUNT: int = 15100

# Exit angle histogram: 180 bins over [0, 90 deg] (0.5 deg per bin)
ANGLE_HIST_BINS: int = 180
ANGLE_HIST_MAX_DEG: float = 90.0

# Tally buffer layout (float64 device array)
TALLY_BEAM_EXIT_FAST = 0
TALLY_BEAM_EXIT_CEX = 1
TALLY_BEAM_EXIT_VZ_SUM = 2
TALLY_BEAM_EXIT_VPERP2_SUM = 3
TALLY_BEAM_EXIT_V2_SUM = 4
TALLY_UPSTREAM_LOSS = 5
TALLY_SCREEN_HITS = 6
TALLY_ACCEL_BARREL_FAST = 7
TALLY_ACCEL_BARREL_CEX = 8
TALLY_ACCEL_DOWN_FAST = 9
TALLY_ACCEL_DOWN_CEX = 10
TALLY_ACCEL_UP_FAST = 11
TALLY_ACCEL_UP_CEX = 12
TALLY_MO_SPUTTER_BARREL = 13
TALLY_MO_SPUTTER_DOWN = 14
TALLY_MO_SPUTTER_UP = 15
TALLY_MO_SPUTTER_SCREEN = 16
TALLY_CEX_EVENTS_GAP = 17
TALLY_CEX_EVENTS_PLUME = 18
TALLY_CEX_EVENTS_UPSTREAM = 19
TALLY_ACCEL_IMPACT_E_SUM = 20
TALLY_ACCEL_IMPACT_COUNT = 21
TALLY_SIZE = 24

# Stencil offsets for 9-point Galerkin hierarchy: k = 3*(di + 1) + (dj + 1)
STENCIL_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)
)
DIAGONAL_SLOT: int = 4


#: Published NSTAR TH15 (Deep Space 1, 2.3 kW) & CEX2D reference benchmark data
#: (Polk et al. 1999; Brophy et al. 2002; Sengupta et al. 2004; Wirz & Katz 2005;
#: Goebel & Katz 2008 Ch. 5).
NSTAR_TH15_REF: dict[str, Any] = {
    "citation": (
        "Polk et al. (1999) AIAA-99-2446; Wirz & Katz (2005) CEX2D; "
        "Goebel & Katz (2008) Fundamentals of Electric Propulsion Ch. 5; "
        "Sengupta et al. (2004) NSTAR 30,352-h ELT"
    ),
    "geometry_mm": {
        "r_max_mm": 1.11,
        "pitch_mm": 2.21,
        "d_screen_mm": 1.91,
        "r_screen_mm": 0.955,
        "t_screen_mm": 0.38,
        "l_gap_mm": 0.66,
        "d_accel_mm": 1.14,
        "r_accel_mm": 0.57,
        "t_accel_mm": 0.51,
        "n_apertures": NSTAR_APERTURE_COUNT,
    },
    "operating_point_th15": {
        "v_screen_v": 1100.0,
        "v_plasma_v": 1125.0,
        "v_accel_v": -180.0,
        "v_exit_v": 0.0,
        "total_beam_current_a": 1.76,
        "mean_beamlet_current_ma": 0.1165,
        "peak_center_beamlet_current_ma": 0.248,
        "nominal_beamlet_range_ma": [0.10, 0.26],
        "ideal_exhaust_speed_km_s": 40.66,
        "exhaust_speed_range_km_s": [38.5, 42.0],
        "theta_95_range_deg": [5.0, 18.0],
        "phi_saddle_range_v": [-95.0, -20.0],
        "accel_impingement_fraction_range": [0.001, 0.015],
        "accel_impingement_nominal_pct": 0.45,
        "barrel_erosion_range_mm_per_khr": [0.005, 0.080],
        "barrel_erosion_ldt_center_mm_per_khr": 0.019,
        "screen_transparency_range": [0.68, 0.90],
    },
}


# --------------------------------------------------------------------------- Validation helpers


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
        raise PIC2DDeviceError("NVIDIA Warp is required for NSTAROpticsSolver")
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


# --------------------------------------------------------------------------- Config & Result types


@dataclass(frozen=True, slots=True)
class NSTAROpticsConfig:
    """Typed, validated configuration for the NSTAR TH15 2D-rz GIT ion optics benchmark."""

    # Mesh resolution
    nr: int = 48
    nz: int = 322

    # Exact NSTAR TH15 geometry (metres)
    r_max_m: float = 1.11e-3
    z_screen_start_m: float = 1.50e-3
    t_screen_m: float = 0.38e-3
    r_screen_m: float = 0.955e-3
    l_gap_m: float = 0.66e-3
    t_accel_m: float = 0.51e-3
    r_accel_m: float = 0.57e-3
    l_plume_m: float = 5.00e-3

    # Electrode & plasma potentials (Volts)
    v_screen_v: float = 1100.0
    v_plasma_offset_v: float = 25.0
    v_accel_v: float = -180.0
    v_exit_v: float = 0.0

    # Upstream discharge plasma & neutral gas parameters
    n0_m3: float = 2.0e17
    te_up_ev: float = 5.0
    te_down_ev: float = 2.0
    ti_up_ev: float = 0.1
    t_gas_k: float = 500.0
    n_neutral_upstream_m3: float = 2.5e18

    # Time integration & macro-particle controls
    dt_s: float = 2.0e-10
    inject_per_step: int = 24
    enable_cex: bool = True
    enable_boltzmann_electrons: bool = True

    # Nonlinear Poisson-Boltzmann MG-PCG controls
    poisson_tol: float = 1.0e-12
    poisson_contract_tol: float = 1.0e-11
    step_newton_iters: int = 2
    step_pcg_iters: int = 6
    mg_pre_sweeps: int = 1
    mg_post_sweeps: int = 1
    mg_coarsest_sweeps: int = 6
    mg_omega: float = 2.0 / 3.0
    mg_coarsest_max_unknowns: int = 64

    # Buffer management & execution
    capacity_factor: float = 3.0
    compact_interval: int = 256
    use_cuda_graph: bool = True
    seed: int = 1999
    device: str = "auto"

    def __post_init__(self) -> None:
        nr = _int_min("nr", self.nr, 12)
        nz = _int_min("nz", self.nz, 40)
        r_max = _positive_real("r_max_m", self.r_max_m)
        z_s0 = _positive_real("z_screen_start_m", self.z_screen_start_m)
        t_s = _positive_real("t_screen_m", self.t_screen_m)
        r_s = _positive_real("r_screen_m", self.r_screen_m)
        l_g = _positive_real("l_gap_m", self.l_gap_m)
        t_a = _positive_real("t_accel_m", self.t_accel_m)
        r_a = _positive_real("r_accel_m", self.r_accel_m)
        l_p = _positive_real("l_plume_m", self.l_plume_m)
        if not (0.0 < r_a < r_max):
            raise PIC2DValidationError("r_accel_m must satisfy 0 < r_accel_m < r_max_m")
        if not (0.0 < r_s < r_max):
            raise PIC2DValidationError("r_screen_m must satisfy 0 < r_screen_m < r_max_m")
        _finite_real("v_screen_v", self.v_screen_v)
        _nonnegative_real("v_plasma_offset_v", self.v_plasma_offset_v)
        _finite_real("v_accel_v", self.v_accel_v)
        _finite_real("v_exit_v", self.v_exit_v)
        _positive_real("n0_m3", self.n0_m3)
        _positive_real("te_up_ev", self.te_up_ev)
        _positive_real("te_down_ev", self.te_down_ev)
        _positive_real("ti_up_ev", self.ti_up_ev)
        _positive_real("t_gas_k", self.t_gas_k)
        _nonnegative_real("n_neutral_upstream_m3", self.n_neutral_upstream_m3)
        _positive_real("dt_s", self.dt_s)
        _int_min("inject_per_step", self.inject_per_step, 1)
        tol = _positive_real("poisson_tol", self.poisson_tol)
        ctol = _positive_real("poisson_contract_tol", self.poisson_contract_tol)
        if tol > ctol:
            raise PIC2DValidationError("poisson_tol must be <= poisson_contract_tol")
        _int_min("step_newton_iters", self.step_newton_iters, 1)
        _int_min("step_pcg_iters", self.step_pcg_iters, 1)
        _int_min("mg_pre_sweeps", self.mg_pre_sweeps, 1)
        _int_min("mg_post_sweeps", self.mg_post_sweeps, 1)
        _int_min("mg_coarsest_sweeps", self.mg_coarsest_sweeps, 2)
        omega = _positive_real("mg_omega", self.mg_omega)
        if omega >= 1.0:
            raise PIC2DValidationError("mg_omega must lie in (0, 1)")
        _int_min("mg_coarsest_max_unknowns", self.mg_coarsest_max_unknowns, 16)
        cap = _positive_real("capacity_factor", self.capacity_factor)
        if cap < 1.25:
            raise PIC2DValidationError("capacity_factor must be >= 1.25")
        _int_min("compact_interval", self.compact_interval, 1)
        _int_min("seed", self.seed, 0)
        object.__setattr__(self, "nr", nr)
        object.__setattr__(self, "nz", nz)
        object.__setattr__(self, "r_max_m", r_max)
        object.__setattr__(self, "z_screen_start_m", z_s0)
        object.__setattr__(self, "t_screen_m", t_s)
        object.__setattr__(self, "r_screen_m", r_s)
        object.__setattr__(self, "l_gap_m", l_g)
        object.__setattr__(self, "t_accel_m", t_a)
        object.__setattr__(self, "r_accel_m", r_a)
        object.__setattr__(self, "l_plume_m", l_p)

    @property
    def z_screen_end_m(self) -> float:
        return self.z_screen_start_m + self.t_screen_m

    @property
    def z_accel_start_m(self) -> float:
        return self.z_screen_end_m + self.l_gap_m

    @property
    def z_accel_end_m(self) -> float:
        return self.z_accel_start_m + self.t_accel_m

    @property
    def z_accel_mid_m(self) -> float:
        return 0.5 * (self.z_accel_start_m + self.z_accel_end_m)

    @property
    def z_max_m(self) -> float:
        return self.z_accel_end_m + self.l_plume_m

    @property
    def dr_m(self) -> float:
        return self.r_max_m / float(self.nr)

    @property
    def dz_m(self) -> float:
        return self.z_max_m / float(self.nz)

    @property
    def v_plasma_v(self) -> float:
        return self.v_screen_v + self.v_plasma_offset_v

    @property
    def v_total_v(self) -> float:
        return self.v_screen_v - self.v_accel_v

    @property
    def bohm_speed_m_s(self) -> float:
        return sqrt(EV_J * self.te_up_ev / XENON_MASS_KG)

    @property
    def ideal_beam_speed_m_s(self) -> float:
        dv = max(self.v_plasma_v - self.v_exit_v, 0.0)
        return sqrt(self.bohm_speed_m_s**2 + 2.0 * ELEMENTARY_CHARGE_C * dv / XENON_MASS_KG)

    @property
    def macro_weight(self) -> float:
        """Real Xe+ ions per macro-particle for uniform upstream Bohm injection."""
        area_m2 = pi * self.r_max_m**2
        real_per_step = self.n0_m3 * self.bohm_speed_m_s * area_m2 * self.dt_s
        return real_per_step / float(self.inject_per_step)

    @property
    def n_e_down_ref_m3(self) -> float:
        """Downstream neutralizer electron reference density at phi = V_exit."""
        open_frac = (self.r_screen_m / self.r_max_m) ** 2
        speed_ratio = self.bohm_speed_m_s / max(self.ideal_beam_speed_m_s, 1.0)
        return max(self.n0_m3 * speed_ratio * open_frac, 1.0e12)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dr_m"] = self.dr_m
        d["dz_m"] = self.dz_m
        d["z_screen_end_m"] = self.z_screen_end_m
        d["z_accel_start_m"] = self.z_accel_start_m
        d["z_accel_end_m"] = self.z_accel_end_m
        d["z_max_m"] = self.z_max_m
        d["v_plasma_v"] = self.v_plasma_v
        d["v_total_v"] = self.v_total_v
        d["bohm_speed_m_s"] = self.bohm_speed_m_s
        d["ideal_beam_speed_m_s"] = self.ideal_beam_speed_m_s
        d["macro_weight"] = self.macro_weight
        d["n_e_down_ref_m3"] = self.n_e_down_ref_m3
        return d


@dataclass(slots=True)
class GITOpticsSnapshot2D:
    """Full 2D ``(nr+1, nz+1)`` steady-state fields and diagnostics."""

    r_mm: np.ndarray
    z_mm: np.ndarray
    phi_v: np.ndarray
    e_r_vm: np.ndarray
    e_z_vm: np.ndarray
    n_i_fast_m3: np.ndarray
    n_i_cex_m3: np.ndarray
    n_e_m3: np.ndarray
    v_iz_kms: np.ndarray
    v_ir_kms: np.ndarray
    n_neutral_m3: np.ndarray
    electrode_mask: np.ndarray
    sputter_flux_mo: np.ndarray
    erosion_rate_mm_khr: np.ndarray
    theta_deg_bins: np.ndarray
    exit_angle_counts: np.ndarray


@dataclass(slots=True)
class GITOpticsRunResult:
    """Complete telemetry, steady-state summary, and 2D snapshot of a GIT optics run."""

    config: dict[str, Any]
    device: str
    total_steps: int
    duration_s: float
    elapsed_s: float
    steps_per_sec: float
    mean_total_particles: float
    ns_per_particle_step: float
    compactions: int
    graph_captures: int
    history: list[dict[str, float]]
    snapshot_2d: GITOpticsSnapshot2D
    summary: dict[str, float]
    reference_comparison: dict[str, Any]


# --------------------------------------------------------------------------- Physics helpers


def cex_cross_section_m2(energy_ev: float | np.ndarray) -> float | np.ndarray:
    """Miller et al. (2002) resonant ``Xe+ + Xe`` CEX cross section in ``m^2``."""
    if isinstance(energy_ev, np.ndarray):
        e = np.maximum(np.asarray(energy_ev, dtype=np.float64), CEX_MIN_ENERGY_EV)
        sig = (CEX_MILLER_A_A2 - CEX_MILLER_B_A2 * np.log10(e)) * 1.0e-20
        return np.maximum(sig, CEX_MIN_SIGMA_M2)
    e_s = max(float(energy_ev), CEX_MIN_ENERGY_EV)
    sig_s = (CEX_MILLER_A_A2 - CEX_MILLER_B_A2 * log10(e_s)) * 1.0e-20
    return max(sig_s, CEX_MIN_SIGMA_M2)


def mo_sputter_yield(energy_ev: float, cos_theta: float = 1.0) -> float:
    """Eckstein-Preuss / Yamamura sputtering yield ``Y_Mo(E_i, theta)`` in atoms / ion.

    Uses threshold energy ``E_th = 27.0 eV``, KrC nuclear stopping for ``Xe+ -> Mo``,
    and Yamamura angular enhancement ``F(theta)`` with grazing cutoff at 89.5 deg.
    """
    e = float(energy_ev)
    c = abs(float(cos_theta))
    if e <= MO_SPUTTER_THRESHOLD_EV or c <= MO_COS_THETA_MIN:
        return 0.0
    c = min(c, 1.0)
    eps = e / MO_SPUTTER_E_TF_EV
    sn = (
        0.5
        * log(1.0 + 1.2288 * eps)
        / (eps + 0.1728 * sqrt(eps) + 0.008 * (eps**0.1504))
    )
    x = (e / MO_SPUTTER_THRESHOLD_EV - 1.0) ** MO_SPUTTER_MU
    y0 = MO_SPUTTER_Q * sn * x / (MO_SPUTTER_LAMBDA + x)
    inv_c = 1.0 / c
    f_ang = (inv_c**MO_SPUTTER_F_ANGLE) * exp(-MO_SPUTTER_SIGMA_ANGLE * (inv_c - 1.0))
    return max(y0 * f_ang, 0.0)


def child_langmuir_reference(config: NSTAROpticsConfig) -> dict[str, float]:
    """Analytical Child-Langmuir perveance & Goebel-Katz backstreaming reference metrics."""
    l_eff = sqrt((config.l_gap_m + config.t_screen_m) ** 2 + config.r_screen_m**2)
    v_tot = max(config.v_total_v, 1.0)
    j_cl = (
        (4.0 * EPSILON_0_F_PER_M / 9.0)
        * sqrt(2.0 * ELEMENTARY_CHARGE_C / XENON_MASS_KG)
        * (v_tot**1.5)
        / (l_eff**2)
    )
    a_screen = pi * config.r_screen_m**2
    i_cl_a = j_cl * a_screen
    p_cl = i_cl_a / (v_tot**1.5)

    # Goebel & Katz (2008) Eq. (5.4-7) approximate electron backstreaming voltage magnitude
    # |V_b| ~ V_screen * (d_a / (2 pi l_e)) * exp(-t_a / d_a)
    d_a = 2.0 * config.r_accel_m
    v_backstream_est = (
        config.v_screen_v * (d_a / (2.0 * pi * l_eff)) * exp(-config.t_accel_m / d_a)
    )
    return {
        "l_eff_mm": l_eff * MM_PER_M,
        "v_total_v": v_tot,
        "j_cl_a_m2": j_cl,
        "i_cl_ma": i_cl_a * 1.0e3,
        "perveance_cl_a_v32": p_cl,
        "perveance_cl_np": p_cl * 1.0e9,
        "bohm_speed_km_s": config.bohm_speed_m_s * 1.0e-3,
        "ideal_v_beam_km_s": config.ideal_beam_speed_m_s * 1.0e-3,
        "goebel_katz_backstreaming_limit_v": -v_backstream_est,
    }


def build_nstar_electrode_mask(
    config: NSTAROpticsConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct node coordinates, electrode masks, and Dirichlet boundary potentials.

    Returns ``(r_m, z_m, electrode_mask, dirichlet_mask, dirichlet_phi)`` where:
    * ``r_m`` has shape ``(nr + 1,)``, ``z_m`` has shape ``(nz + 1,)``;
    * ``electrode_mask`` has shape ``(nr + 1, nz + 1)`` with ``0=open, 1=screen, 2=accel``;
    * ``dirichlet_mask`` is ``bool`` of shape ``(nr + 1, nz + 1)``;
    * ``dirichlet_phi`` is ``float64`` of shape ``(nr + 1, nz + 1)``.
    """
    ni = config.nr + 1
    nj = config.nz + 1
    r_m = np.linspace(0.0, config.r_max_m, ni, dtype=np.float64)
    z_m = np.linspace(0.0, config.z_max_m, nj, dtype=np.float64)
    rr = r_m[:, None]
    zz = z_m[None, :]
    eps = 1.0e-12

    screen = (
        (rr >= config.r_screen_m - eps)
        & (zz >= config.z_screen_start_m - eps)
        & (zz <= config.z_screen_end_m + eps)
    )
    accel = (
        (rr >= config.r_accel_m - eps)
        & (zz >= config.z_accel_start_m - eps)
        & (zz <= config.z_accel_end_m + eps)
    )

    electrode_mask = np.full((ni, nj), ELECTRODE_OPEN, dtype=np.int32)
    electrode_mask[screen] = ELECTRODE_SCREEN
    electrode_mask[accel] = ELECTRODE_ACCEL

    dirichlet_mask = np.zeros((ni, nj), dtype=bool)
    dirichlet_phi = np.zeros((ni, nj), dtype=np.float64)

    # Upstream discharge plasma boundary (z = 0)
    dirichlet_mask[:, 0] = True
    dirichlet_phi[:, 0] = config.v_plasma_v

    # Downstream plume neutralization boundary (z = z_max)
    dirichlet_mask[:, -1] = True
    dirichlet_phi[:, -1] = config.v_exit_v

    # Internal metal electrodes
    dirichlet_mask[screen] = True
    dirichlet_phi[screen] = config.v_screen_v
    dirichlet_mask[accel] = True
    dirichlet_phi[accel] = config.v_accel_v

    return r_m, z_m, electrode_mask, dirichlet_mask, dirichlet_phi


def build_clausing_neutral_density(
    config: NSTAROpticsConfig,
    r_m: np.ndarray,
    z_m: np.ndarray,
    electrode_mask: np.ndarray,
) -> np.ndarray:
    """Compute the 2D-rz free-molecular Clausing conductance xenon neutral density ``n_n(r, z)``.

    Models:
    1. Upstream discharge chamber gas at ``n_neutral_upstream_m3``.
    2. Conductance drop across the screen aperture into the inter-grid gap (choked by the
       smaller accelerator aperture ``A_a / A_s = (r_a / r_s)^2``).
    3. Linear Clausing density drop through the accelerator grid barrel (Clausing factor
       ``kappa_a = 1 / (1 + 3/8 * t_a / d_a)``).
    4. Exact circular-aperture free-molecular cosine view factor downstream of the accel
       exit plane ``z = z_accel_end`` plus the multi-aperture periodic array background
       required by mass conservation across the 15,100-hole hexagonal thruster face.
    """
    ni = r_m.size
    nj = z_m.size
    n0 = float(config.n_neutral_upstream_m3)
    if n0 <= 0.0:
        return np.zeros((ni, nj), dtype=np.float64)

    # Clausing transmission factors for circular tubes of length t and diameter d
    kappa_s = 1.0 / (1.0 + 0.375 * (config.t_screen_m / (2.0 * config.r_screen_m)))
    kappa_a = 1.0 / (1.0 + 0.375 * (config.t_accel_m / (2.0 * config.r_accel_m)))

    # Series free-molecular conductance ratios
    c_s = (config.r_screen_m**2) * kappa_s
    c_a = (config.r_accel_m**2) * kappa_a
    # Inter-grid equilibrium density fraction from continuity: c_s (n0 - n_gap) = c_a n_gap
    frac_gap = c_s / (c_s + c_a)  # ~0.75 for NSTAR (smaller accel hole chokes flow)
    n_gap = n0 * frac_gap
    # Density at the accel barrel exit plane (free-molecular exit is ~0.5 * kappa_a * n_gap)
    n_exit_ap = 0.5 * kappa_a * n_gap

    # Multi-aperture periodic array far-field background density (free-molecular mass conservation):
    # Flux per aperture = (1/4) n_gap v_bar A_a kappa_a = (1/2) n_bg v_bar A_cell
    n_bg = 0.5 * n_gap * kappa_a * (config.r_accel_m / config.r_max_m) ** 2

    rr = r_m[:, None]
    zz = z_m[None, :]
    n_n = np.zeros((ni, nj), dtype=np.float64)

    z_s0 = config.z_screen_start_m
    z_s1 = config.z_screen_end_m
    z_a0 = config.z_accel_start_m
    z_a1 = config.z_accel_end_m
    r_a = config.r_accel_m

    # 1. Upstream discharge plasma (z <= z_s0): smooth approach to screen plane
    up_mask = zz <= z_s0
    n_n = np.where(up_mask, n0, n_n)

    # 2. Screen aperture channel (z_s0 < z <= z_s1): smooth transition from n0 to n_gap
    scr_mask = (zz > z_s0) & (zz <= z_s1)
    s_scr = np.clip((zz - z_s0) / max(config.t_screen_m, 1.0e-12), 0.0, 1.0)
    n_n = np.where(scr_mask, n0 + (n_gap - n0) * s_scr, n_n)

    # 3. Inter-grid gap (z_s1 < z <= z_a0): nearly uniform inter-grid neutral reservoir
    gap_mask = (zz > z_s1) & (zz <= z_a0)
    s_gap = np.clip((zz - z_s1) / max(config.l_gap_m, 1.0e-12), 0.0, 1.0)
    # Gentle ~10% axial gradient across gap toward accel choke
    n_n = np.where(gap_mask, n_gap * (1.0 - 0.10 * s_gap), n_n)

    # 4. Accelerator grid barrel (z_a0 < z <= z_a1): Clausing linear density drop
    acc_mask = (zz > z_a0) & (zz <= z_a1)
    s_acc = np.clip((zz - z_a0) / max(config.t_accel_m, 1.0e-12), 0.0, 1.0)
    n_gap_end = 0.90 * n_gap
    n_n = np.where(acc_mask, n_gap_end + (n_exit_ap - n_gap_end) * s_acc, n_n)

    # 5. Downstream plume (z > z_a1): exact circular-disk cosine view factor + periodic array bg
    plume_mask = zz > z_a1
    dz_p = np.maximum(zz - z_a1, 0.0)
    sum_sq = dz_p**2 + rr**2 + r_a**2
    disc = np.sqrt(np.maximum(sum_sq**2 - 4.0 * (rr**2) * (r_a**2), 1.0e-30))
    view_factor = 0.5 * (1.0 - (dz_p**2 + rr**2 - r_a**2) / disc)
    view_factor = np.clip(view_factor, 0.0, 0.5)
    # At dz = 0, r < r_a: 2 * view_factor = 1 -> n_plume = n_exit_ap; far downstream -> n_bg
    n_plume = n_bg + max(n_exit_ap - n_bg, 0.0) * (2.0 * view_factor)
    n_n = np.where(plume_mask, n_plume, n_n)

    # Zero inside solid metal electrodes
    n_n[electrode_mask != ELECTRODE_OPEN] = 0.0
    return n_n


# --------------------------------------------------------------------------- Cylindrical FV + MG


@dataclass(frozen=True, slots=True)
class CylindricalStencil2D:
    """Symmetric finite-volume cylindrical 2D-rz Poisson operator on ``(nr+1, nz+1)``."""

    ni: int
    nj: int
    r_m: np.ndarray
    z_m: np.ndarray
    electrode_mask: np.ndarray
    dirichlet_mask: np.ndarray
    dirichlet_phi: np.ndarray
    unknown_mask: np.ndarray  # (ni*nj,) bool
    node_vol_m3: np.ndarray  # (ni*nj,) float64 finite-volume dual volume
    dep_vol_m3: np.ndarray  # (ni*nj,) float64 Verboncoeur exact CIC deposition volume
    diag_a: np.ndarray  # (ni*nj,) float64 diagonal of A_uu (0 on Dirichlet)
    c_r: np.ndarray  # (nr, nj) float64 radial face conductance
    c_z: np.ndarray  # (ni, nz) float64 axial face conductance
    b_dir: np.ndarray  # (ni*nj,) float64 Dirichlet RHS contribution (0 on Dirichlet)
    coef_9pt: np.ndarray  # (ni*nj, 9) float64 signed 9-point stencil of A_uu
    region_is_down: np.ndarray  # (ni*nj,) int32 (0=upstream discharge, 1=downstream plume)


def build_cylindrical_stencil(config: NSTAROpticsConfig) -> CylindricalStencil2D:
    """Build exact symmetric cylindrical finite-volume operator ``A_uu`` and node volumes."""
    r_m, z_m, electrode_mask, dirichlet_mask, dirichlet_phi = build_nstar_electrode_mask(config)
    ni, nj = r_m.size, z_m.size
    dr = config.dr_m
    dz = config.dz_m

    # Dual control volume radial areas V_r(i) for exact cylindrical FV Laplacian
    v_r = np.empty(ni, dtype=np.float64)
    v_r[0] = 0.25 * pi * dr * dr
    if ni > 2:
        v_r[1:-1] = 2.0 * pi * r_m[1:-1] * dr
    v_r[-1] = pi * dr * (config.r_max_m - 0.25 * dr)

    # Verboncoeur (2001) exact hat-function integral radial areas for artifact-free CIC at r=0
    v_r_dep = np.empty(ni, dtype=np.float64)
    v_r_dep[0] = (1.0 / 3.0) * pi * dr * dr
    if ni > 2:
        v_r_dep[1:-1] = 2.0 * pi * r_m[1:-1] * dr
    v_r_dep[-1] = pi * dr * (config.r_max_m - (1.0 / 3.0) * dr)

    # Axial node lengths (interior dz, boundary faces dz/2)
    l_z = np.full(nj, dz, dtype=np.float64)
    l_z[0] = 0.5 * dz
    l_z[-1] = 0.5 * dz

    node_vol_2d = v_r[:, None] * l_z[None, :]
    dep_vol_2d = v_r_dep[:, None] * l_z[None, :]

    # Face conductances (symmetric FV: int grad(phi).grad(psi) dV)
    # Radial face at r_{i+1/2} = (i + 0.5) dr: area = 2 pi r_{i+1/2} dz
    r_half = (np.arange(config.nr, dtype=np.float64) + 0.5) * dr
    c_r = (2.0 * pi * r_half[:, None] * l_z[None, :]) / dr  # (nr, nj)
    # Axial face at z_{j+1/2}: area = V_r(i)
    c_z = np.broadcast_to((v_r / dz)[:, None], (ni, config.nz)).copy()  # (ni, nz)

    unknown_2d = ~dirichlet_mask
    diag_2d = np.zeros((ni, nj), dtype=np.float64)
    b_dir_2d = np.zeros((ni, nj), dtype=np.float64)

    # Assemble diagonal and Dirichlet RHS from all 4 neighbor directions
    # +r neighbor: (i, j) <-> (i+1, j)
    diag_2d[:-1, :] += c_r
    diag_2d[1:, :] += c_r
    b_dir_2d[:-1, :] += np.where(dirichlet_mask[1:, :], c_r * dirichlet_phi[1:, :], 0.0)
    b_dir_2d[1:, :] += np.where(dirichlet_mask[:-1, :], c_r * dirichlet_phi[:-1, :], 0.0)

    # +z neighbor: (i, j) <-> (i, j+1)
    diag_2d[:, :-1] += c_z
    diag_2d[:, 1:] += c_z
    b_dir_2d[:, :-1] += np.where(dirichlet_mask[:, 1:], c_z * dirichlet_phi[:, 1:], 0.0)
    b_dir_2d[:, 1:] += np.where(dirichlet_mask[:, :-1], c_z * dirichlet_phi[:, :-1], 0.0)

    diag_2d = np.where(unknown_2d, diag_2d, 0.0)
    b_dir_2d = np.where(unknown_2d, b_dir_2d, 0.0)

    # 9-point signed stencil (5-point content on level 0)
    coef = np.zeros((ni, nj, 9), dtype=np.float64)
    coef[..., DIAGONAL_SLOT] = diag_2d
    both_z = unknown_2d[:, :-1] & unknown_2d[:, 1:]
    east = np.where(both_z, -c_z, 0.0)
    coef[:, :-1, 5] = east
    coef[:, 1:, 3] = east
    both_r = unknown_2d[:-1, :] & unknown_2d[1:, :]
    north = np.where(both_r, -c_r, 0.0)
    coef[:-1, :, 7] = north
    coef[1:, :, 1] = north

    # Split Boltzmann electron populations at the accelerator grid exit (saddle barrier)
    region_is_down_2d = (z_m[None, :] > config.z_accel_end_m).astype(np.int32)
    region_is_down_2d = np.broadcast_to(region_is_down_2d, (ni, nj)).copy()

    return CylindricalStencil2D(
        ni=ni,
        nj=nj,
        r_m=r_m,
        z_m=z_m,
        electrode_mask=electrode_mask,
        dirichlet_mask=dirichlet_mask,
        dirichlet_phi=dirichlet_phi,
        unknown_mask=unknown_2d.ravel().copy(),
        node_vol_m3=node_vol_2d.ravel().copy(),
        dep_vol_m3=dep_vol_2d.ravel().copy(),
        diag_a=diag_2d.ravel().copy(),
        c_r=c_r,
        c_z=c_z,
        b_dir=b_dir_2d.ravel().copy(),
        coef_9pt=coef.reshape(ni * nj, 9),
        region_is_down=region_is_down_2d.ravel().copy(),
    )


@dataclass(frozen=True, slots=True)
class _MGLevelHost:
    ni: int
    nj: int
    active: np.ndarray  # (ni*nj,) int32
    diag_a: np.ndarray  # (ni*nj,) float64
    a_e: np.ndarray  # (ni*nj,) float64
    a_n: np.ndarray  # (ni*nj,) float64
    a_ne: np.ndarray  # (ni*nj,) float64
    a_nw: np.ndarray  # (ni*nj,) float64
    p_idx: np.ndarray | None  # (ni*nj, 4) int32
    p_w: np.ndarray | None  # (ni*nj, 4) float64
    r_idx: np.ndarray | None  # (nc, 9) int32
    r_w: np.ndarray | None  # (nc, 9) float64


def _coarse_axis(n: int) -> np.ndarray:
    last = n - 1
    coarse = np.arange(0, last + 1, 2, dtype=np.int64)
    if last % 2 == 1:
        coarse = np.append(coarse, last)
    return coarse


def _neighbour_table(ni: int, nj: int) -> np.ndarray:
    ii, jj = np.meshgrid(np.arange(ni), np.arange(nj), indexing="ij")
    table = np.full((ni * nj, 9), -1, dtype=np.int64)
    for k, (di, dj) in enumerate(STENCIL_OFFSETS):
        i2 = ii + di
        j2 = jj + dj
        valid = (i2 >= 0) & (i2 < ni) & (j2 >= 0) & (j2 < nj)
        table[:, k] = np.where(valid, i2 * nj + j2, -1).ravel()
    return table


def _build_operator_prolongation(
    ni: int,
    nj: int,
    active: np.ndarray,
    coef: np.ndarray,
    coarse_i: np.ndarray,
    coarse_j: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Alcouffe/Dendy black-box collapsed-stencil interpolation + transpose restriction."""
    ci_n = coarse_i.size
    cj_n = coarse_j.size
    n_fine = ni * nj
    n_coarse = ci_n * cj_n

    i_to_c = np.full(ni, -1, dtype=np.int64)
    i_to_c[coarse_i] = np.arange(ci_n, dtype=np.int64)
    j_to_c = np.full(nj, -1, dtype=np.int64)
    j_to_c[coarse_j] = np.arange(cj_n, dtype=np.int64)

    # Coarse node is active if its coincident fine node is active
    c_ii, c_jj = np.meshgrid(coarse_i, coarse_j, indexing="ij")
    coarse_active = active[(c_ii * nj + c_jj).ravel()].copy()

    p_idx = np.full((n_fine, 4), -1, dtype=np.int32)
    p_w = np.zeros((n_fine, 4), dtype=np.float64)

    # Map fine -> coarse for all active fine nodes
    # 1. Coincident coarse points: weight 1
    for ic in range(ci_n):
        fi = int(coarse_i[ic])
        for jc in range(cj_n):
            fj = int(coarse_j[jc])
            fn = fi * nj + fj
            if active[fn]:
                p_idx[fn, 0] = ic * cj_n + jc
                p_w[fn, 0] = 1.0

    # 2. Horizontal edges (coarse i, fine j between jc and jc+1)
    for ic in range(ci_n):
        fi = int(coarse_i[ic])
        for jc in range(cj_n - 1):
            fj_l = int(coarse_j[jc])
            fj_r = int(coarse_j[jc + 1])
            if fj_r - fj_l != 2:
                continue
            fj = fj_l + 1
            fn = fi * nj + fj
            if not active[fn]:
                continue
            # Collapse vertical couplings into left/center/right columns
            w_l = -(coef[fn, 0] + coef[fn, 3] + coef[fn, 6])
            w_r = -(coef[fn, 2] + coef[fn, 5] + coef[fn, 8])
            c_col = coef[fn, 1] + coef[fn, 4] + coef[fn, 7]
            denom = c_col if c_col > 1.0e-30 else coef[fn, 4]
            if denom <= 0.0:
                continue
            cl = ic * cj_n + jc
            cr = ic * cj_n + (jc + 1)
            wl = max(w_l, 0.0) / denom if coarse_active[cl] else 0.0
            wr = max(w_r, 0.0) / denom if coarse_active[cr] else 0.0
            s = wl + wr
            if s > 1.0:
                wl /= s
                wr /= s
            slot = 0
            if wl > 0.0:
                p_idx[fn, slot] = cl
                p_w[fn, slot] = wl
                slot += 1
            if wr > 0.0:
                p_idx[fn, slot] = cr
                p_w[fn, slot] = wr

    # 3. Vertical edges (fine i between ic and ic+1, coarse j)
    for ic in range(ci_n - 1):
        fi_b = int(coarse_i[ic])
        fi_t = int(coarse_i[ic + 1])
        if fi_t - fi_b != 2:
            continue
        fi = fi_b + 1
        for jc in range(cj_n):
            fj = int(coarse_j[jc])
            fn = fi * nj + fj
            if not active[fn]:
                continue
            w_b = -(coef[fn, 0] + coef[fn, 1] + coef[fn, 2])
            w_t = -(coef[fn, 6] + coef[fn, 7] + coef[fn, 8])
            c_row = coef[fn, 3] + coef[fn, 4] + coef[fn, 5]
            denom = c_row if c_row > 1.0e-30 else coef[fn, 4]
            if denom <= 0.0:
                continue
            cb = ic * cj_n + jc
            ct = (ic + 1) * cj_n + jc
            wb = max(w_b, 0.0) / denom if coarse_active[cb] else 0.0
            wt = max(w_t, 0.0) / denom if coarse_active[ct] else 0.0
            s = wb + wt
            if s > 1.0:
                wb /= s
                wt /= s
            slot = 0
            if wb > 0.0:
                p_idx[fn, slot] = cb
                p_w[fn, slot] = wb
                slot += 1
            if wt > 0.0:
                p_idx[fn, slot] = ct
                p_w[fn, slot] = wt

    # 4. Cell-center fine points (both fi and fj between coarse indices)
    for ic in range(ci_n - 1):
        fi_b = int(coarse_i[ic])
        fi_t = int(coarse_i[ic + 1])
        if fi_t - fi_b != 2:
            continue
        fi = fi_b + 1
        for jc in range(cj_n - 1):
            fj_l = int(coarse_j[jc])
            fj_r = int(coarse_j[jc + 1])
            if fj_r - fj_l != 2:
                continue
            fj = fj_l + 1
            fn = fi * nj + fj
            if not active[fn]:
                continue
            diag = coef[fn, DIAGONAL_SLOT]
            if diag <= 0.0:
                continue
            # Solve A_ff u_f = -sum_{nbr} A_{f,nbr} u_nbr using already-interpolated neighbors
            acc: dict[int, float] = {}
            for k, (di, dj) in enumerate(STENCIL_OFFSETS):
                if k == DIAGONAL_SLOT:
                    continue
                val = -coef[fn, k] / diag
                if val == 0.0:
                    continue
                nb = (fi + di) * nj + (fj + dj)
                for a in range(4):
                    c = int(p_idx[nb, a])
                    if c >= 0:
                        acc[c] = acc.get(c, 0.0) + val * float(p_w[nb, a])
            items = [(c, max(w, 0.0)) for c, w in acc.items() if w > 0.0]
            if not items:
                continue
            items.sort(key=lambda kv: -kv[1])
            items = items[:4]
            s = sum(w for _, w in items)
            scale = 1.0 / s if s > 1.0 else 1.0
            for slot, (c, w) in enumerate(items):
                p_idx[fn, slot] = c
                p_w[fn, slot] = w * scale

    # Build transpose restriction table (each coarse node has at most 9 fine children)
    r_idx = np.full((n_coarse, 9), -1, dtype=np.int32)
    r_w = np.zeros((n_coarse, 9), dtype=np.float64)
    r_cnt = np.zeros(n_coarse, dtype=np.int32)
    for fn in range(n_fine):
        for a in range(4):
            c = int(p_idx[fn, a])
            if c >= 0:
                slot = int(r_cnt[c])
                if slot < 9:
                    r_idx[c, slot] = fn
                    r_w[c, slot] = p_w[fn, a]
                    r_cnt[c] = slot + 1

    return coarse_active, p_idx, p_w, r_idx, r_w


def _galerkin_coarse_stencil(
    ni_f: int,
    nj_f: int,
    coef_f: np.ndarray,
    ni_c: int,
    nj_c: int,
    coarse_active: np.ndarray,
    p_idx: np.ndarray,
    p_w: np.ndarray,
) -> np.ndarray:
    """Compute exact 9-point Galerkin coarse stencil ``A_c = P^T A_f P``."""
    n_coarse = ni_c * nj_c
    nbr_f = _neighbour_table(ni_f, nj_f)
    coef_c = np.zeros((n_coarse, 9), dtype=np.float64)

    # Vectorized over the 4x9x4 combinations (fast even for 20k fine nodes)
    for a in range(4):
        c1 = p_idx[:, a]
        w1 = p_w[:, a]
        m1 = c1 >= 0
        if not np.any(m1):
            continue
        ci1 = c1 // nj_c
        cj1 = c1 - ci1 * nj_c
        for k in range(9):
            nb = nbr_f[:, k]
            ak = coef_f[:, k]
            mk = m1 & (nb >= 0) & (ak != 0.0)
            if not np.any(mk):
                continue
            fn_idx = np.nonzero(mk)[0]
            nb_idx = nb[fn_idx]
            w1_ak = w1[fn_idx] * ak[fn_idx]
            c1_sub = c1[fn_idx]
            ci1_sub = ci1[fn_idx]
            cj1_sub = cj1[fn_idx]
            for b in range(4):
                c2 = p_idx[nb_idx, b]
                w2 = p_w[nb_idx, b]
                mb = c2 >= 0
                if not np.any(mb):
                    continue
                c1_b = c1_sub[mb]
                c2_b = c2[mb]
                di = (c2_b // nj_c) - ci1_sub[mb]
                dj = (c2_b % nj_c) - cj1_sub[mb]
                in_9pt = (di >= -1) & (di <= 1) & (dj >= -1) & (dj <= 1)
                if not np.any(in_9pt):
                    continue
                slot = 3 * (di[in_9pt] + 1) + (dj[in_9pt] + 1)
                np.add.at(coef_c, (c1_b[in_9pt], slot), w1_ak[mb][in_9pt] * w2[mb][in_9pt])

    # Zero inactive coarse rows and enforce exact symmetry
    inactive = ~coarse_active
    coef_c[inactive, :] = 0.0
    # Ensure positive diagonal on all active coarse nodes
    if np.any(coarse_active & (coef_c[:, DIAGONAL_SLOT] <= 0.0)):
        raise PIC2DConvergenceError("Galerkin coarse operator has non-positive active diagonal")
    return coef_c


def _pack_forward_stencil(
    ni: int, nj: int, coef: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack symmetric 9-point stencil into forward couplings ``(diag, a_e, a_n, a_ne, a_nw)``."""
    diag = coef[:, 4].copy()
    a_e = coef[:, 5].copy()
    a_n = coef[:, 7].copy()
    a_ne = coef[:, 8].copy()
    a_nw = coef[:, 6].copy()
    return diag, a_e, a_n, a_ne, a_nw


def _build_mg_hierarchy_host(
    stencil: CylindricalStencil2D,
    coarsest_max_unknowns: int,
) -> list[_MGLevelHost]:
    """Build multi-level operator-dependent Galerkin hierarchy for ``A_uu``."""
    levels: list[_MGLevelHost] = []
    ni, nj = stencil.ni, stencil.nj
    active = stencil.unknown_mask.copy()
    coef = stencil.coef_9pt.copy()

    while True:
        diag, a_e, a_n, a_ne, a_nw = _pack_forward_stencil(ni, nj, coef)
        n_active = int(np.count_nonzero(active))
        if n_active <= coarsest_max_unknowns or ni <= 5 or nj <= 5:
            levels.append(
                _MGLevelHost(
                    ni=ni,
                    nj=nj,
                    active=active.astype(np.int32),
                    diag_a=diag,
                    a_e=a_e,
                    a_n=a_n,
                    a_ne=a_ne,
                    a_nw=a_nw,
                    p_idx=None,
                    p_w=None,
                    r_idx=None,
                    r_w=None,
                )
            )
            break

        coarse_i = _coarse_axis(ni)
        coarse_j = _coarse_axis(nj)
        ni_c, nj_c = coarse_i.size, coarse_j.size
        coarse_active, p_idx, p_w, r_idx, r_w = _build_operator_prolongation(
            ni, nj, active, coef, coarse_i, coarse_j
        )
        if int(np.count_nonzero(coarse_active)) == 0:
            levels.append(
                _MGLevelHost(
                    ni=ni,
                    nj=nj,
                    active=active.astype(np.int32),
                    diag_a=diag,
                    a_e=a_e,
                    a_n=a_n,
                    a_ne=a_ne,
                    a_nw=a_nw,
                    p_idx=None,
                    p_w=None,
                    r_idx=None,
                    r_w=None,
                )
            )
            break

        levels.append(
            _MGLevelHost(
                ni=ni,
                nj=nj,
                active=active.astype(np.int32),
                diag_a=diag,
                a_e=a_e,
                a_n=a_n,
                a_ne=a_ne,
                a_nw=a_nw,
                p_idx=p_idx,
                p_w=p_w,
                r_idx=r_idx,
                r_w=r_w,
            )
        )

        coef = _galerkin_coarse_stencil(ni, nj, coef, ni_c, nj_c, coarse_active, p_idx, p_w)
        ni, nj = ni_c, nj_c
        active = coarse_active

    return levels


# --------------------------------------------------------------------------- Warp GPU/CPU Kernels


if wp is not None:
    F64 = wp.float64
    I32 = wp.int32
    I64 = wp.int64
    U32 = wp.uint32

    @wp.func
    def _boltzmann_ne_and_deriv(
        phi_val: F64,
        is_down: I32,
        enable_boltzmann: I32,
        v_plasma: F64,
        v_exit: F64,
        n0_up: F64,
        te_up: F64,
        n0_down: F64,
        te_down: F64,
    ) -> wp.vec2d:
        """Return ``(n_e, dn_e/dphi)`` for C1-smooth dual-population Boltzmann electrons."""
        if enable_boltzmann == I32(0):
            return wp.vec2d(F64(0.0), F64(0.0))
        if is_down == I32(0):
            u = (phi_val - v_plasma) / te_up
            if u <= F64(-80.0):
                return wp.vec2d(F64(0.0), F64(0.0))
            if u <= F64(0.0):
                ne = n0_up * wp.exp(u)
                return wp.vec2d(ne, ne / te_up)
            # C1 linear continuation above V_plasma: monotone, overflow-proof
            return wp.vec2d(n0_up * (F64(1.0) + u), n0_up / te_up)
        else:
            u = (phi_val - v_exit) / te_down
            if u <= F64(-80.0):
                return wp.vec2d(F64(0.0), F64(0.0))
            u_cap = F64(3.5)
            if u <= u_cap:
                ne = n0_down * wp.exp(u)
                return wp.vec2d(ne, ne / te_down)
            e_cap = wp.exp(u_cap)
            ne_cap = n0_down * e_cap
            return wp.vec2d(ne_cap * (F64(1.0) + (u - u_cap)), ne_cap / te_down)

    @wp.func
    def _mg_apply_at(
        n: int,
        i: int,
        j: int,
        ni: int,
        nj: int,
        x: wp.array(dtype=F64),
        diag: wp.array(dtype=F64),
        a_e: wp.array(dtype=F64),
        a_n: wp.array(dtype=F64),
        a_ne: wp.array(dtype=F64),
        a_nw: wp.array(dtype=F64),
    ) -> F64:
        acc = diag[n] * x[n]
        if j + 1 < nj:
            acc += a_e[n] * x[n + 1]
        if j > 0:
            acc += a_e[n - 1] * x[n - 1]
        if i + 1 < ni:
            acc += a_n[n] * x[n + nj]
            if j + 1 < nj:
                acc += a_ne[n] * x[n + nj + 1]
            if j > 0:
                acc += a_nw[n] * x[n + nj - 1]
        if i > 0:
            acc += a_n[n - nj] * x[n - nj]
            if j > 0:
                acc += a_ne[n - nj - 1] * x[n - nj - 1]
            if j + 1 < nj:
                acc += a_nw[n - nj + 1] * x[n - nj + 1]
        return acc

    @wp.kernel
    def _zero_i64_kernel(arr: wp.array(dtype=I64)):
        n = wp.tid()
        arr[n] = I64(0)

    @wp.kernel
    def _zero_f64_kernel(arr: wp.array(dtype=F64)):
        n = wp.tid()
        arr[n] = F64(0.0)

    @wp.kernel
    def _fp_to_ion_density_kernel(
        rho_fast_fp: wp.array(dtype=I64),
        rho_cex_fp: wp.array(dtype=I64),
        dep_vol: wp.array(dtype=F64),
        node_vol: wp.array(dtype=F64),
        unknown: wp.array(dtype=I32),
        macro_weight: F64,
        e_over_eps0: F64,
        n_i_fast: wp.array(dtype=F64),
        n_i_cex: wp.array(dtype=F64),
        b_ion: wp.array(dtype=F64),
    ):
        n = wp.tid()
        inv_fp = F64(1.0 / 1099511627776.0)
        scale = macro_weight * inv_fp / dep_vol[n]
        nf = F64(rho_fast_fp[n]) * scale
        nc = F64(rho_cex_fp[n]) * scale
        n_i_fast[n] = nf
        n_i_cex[n] = nc
        if unknown[n] != I32(0):
            b_ion[n] = e_over_eps0 * node_vol[n] * (nf + nc)
        else:
            b_ion[n] = F64(0.0)

    @wp.kernel
    def _newton_assemble_kernel(
        phi: wp.array(dtype=F64),
        b_dir: wp.array(dtype=F64),
        b_ion: wp.array(dtype=F64),
        node_vol: wp.array(dtype=F64),
        unknown: wp.array(dtype=I32),
        region_is_down: wp.array(dtype=I32),
        diag_a: wp.array(dtype=F64),
        a_e: wp.array(dtype=F64),
        a_n: wp.array(dtype=F64),
        a_ne: wp.array(dtype=F64),
        a_nw: wp.array(dtype=F64),
        ni: int,
        nj: int,
        enable_boltzmann: I32,
        e_over_eps0: F64,
        v_plasma: F64,
        v_exit: F64,
        n0_up: F64,
        te_up: F64,
        n0_down: F64,
        te_down: F64,
        d_nl: wp.array(dtype=F64),
        diag_j: wp.array(dtype=F64),
        inv_diag_j: wp.array(dtype=F64),
        n_e_out: wp.array(dtype=F64),
        r_out: wp.array(dtype=F64),
        rhs_norm_buf: wp.array(dtype=F64),
        delta_out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        delta_out[n] = F64(0.0)
        ne_dne = _boltzmann_ne_and_deriv(
            phi[n],
            region_is_down[n],
            enable_boltzmann,
            v_plasma,
            v_exit,
            n0_up,
            te_up,
            n0_down,
            te_down,
        )
        n_e_out[n] = ne_dne[0]
        if unknown[n] == I32(0):
            d_nl[n] = F64(0.0)
            diag_j[n] = F64(0.0)
            inv_diag_j[n] = F64(0.0)
            r_out[n] = F64(0.0)
            rhs_norm_buf[n] = F64(0.0)
            return
        i = n // nj
        j = n - i * nj
        a_phi = _mg_apply_at(n, i, j, ni, nj, phi, diag_a, a_e, a_n, a_ne, a_nw)
        coeff = e_over_eps0 * node_vol[n]
        b_e = coeff * ne_dne[0]
        dval = coeff * ne_dne[1]
        d_nl[n] = dval
        dj = diag_a[n] + dval
        diag_j[n] = dj
        inv_diag_j[n] = F64(1.0) / dj
        rhs_val = b_dir[n] + b_ion[n] - b_e
        r_out[n] = rhs_val - a_phi
        rhs_norm_buf[n] = rhs_val

    @wp.kernel
    def _mg_restrict_diag_kernel(
        d_fine: wp.array(dtype=F64),
        r_idx: wp.array(dtype=I32),
        r_w: wp.array(dtype=F64),
        active_c: wp.array(dtype=I32),
        diag_a_c: wp.array(dtype=F64),
        d_coarse: wp.array(dtype=F64),
        diag_j_c: wp.array(dtype=F64),
        inv_diag_j_c: wp.array(dtype=F64),
    ):
        c = wp.tid()
        if active_c[c] == I32(0):
            d_coarse[c] = F64(0.0)
            diag_j_c[c] = F64(0.0)
            inv_diag_j_c[c] = F64(0.0)
            return
        acc = F64(0.0)
        base = c * 9
        for a in range(9):
            fn = r_idx[base + a]
            if fn >= I32(0):
                acc += r_w[base + a] * d_fine[fn]
        d_coarse[c] = acc
        dj = diag_a_c[c] + acc
        diag_j_c[c] = dj
        inv_diag_j_c[c] = F64(1.0) / dj

    @wp.kernel
    def _mg_jacobi_zero_start_kernel(
        b: wp.array(dtype=F64),
        active: wp.array(dtype=I32),
        inv_diag: wp.array(dtype=F64),
        omega: F64,
        x_out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if active[n] != I32(0):
            x_out[n] = omega * inv_diag[n] * b[n]
        else:
            x_out[n] = F64(0.0)

    @wp.kernel
    def _mg_jacobi_sweep_kernel(
        x_in: wp.array(dtype=F64),
        b: wp.array(dtype=F64),
        active: wp.array(dtype=I32),
        diag: wp.array(dtype=F64),
        inv_diag: wp.array(dtype=F64),
        a_e: wp.array(dtype=F64),
        a_n: wp.array(dtype=F64),
        a_ne: wp.array(dtype=F64),
        a_nw: wp.array(dtype=F64),
        ni: int,
        nj: int,
        omega: F64,
        x_out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if active[n] == I32(0):
            x_out[n] = F64(0.0)
            return
        i = n // nj
        j = n - i * nj
        ax = _mg_apply_at(n, i, j, ni, nj, x_in, diag, a_e, a_n, a_ne, a_nw)
        x_out[n] = x_in[n] + omega * inv_diag[n] * (b[n] - ax)

    @wp.kernel
    def _mg_residual_kernel(
        x: wp.array(dtype=F64),
        b: wp.array(dtype=F64),
        active: wp.array(dtype=I32),
        diag: wp.array(dtype=F64),
        a_e: wp.array(dtype=F64),
        a_n: wp.array(dtype=F64),
        a_ne: wp.array(dtype=F64),
        a_nw: wp.array(dtype=F64),
        ni: int,
        nj: int,
        res_out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if active[n] == I32(0):
            res_out[n] = F64(0.0)
            return
        i = n // nj
        j = n - i * nj
        ax = _mg_apply_at(n, i, j, ni, nj, x, diag, a_e, a_n, a_ne, a_nw)
        res_out[n] = b[n] - ax

    @wp.kernel
    def _mg_restrict_vec_kernel(
        r_fine: wp.array(dtype=F64),
        r_idx: wp.array(dtype=I32),
        r_w: wp.array(dtype=F64),
        active_c: wp.array(dtype=I32),
        b_coarse: wp.array(dtype=F64),
    ):
        c = wp.tid()
        if active_c[c] == I32(0):
            b_coarse[c] = F64(0.0)
            return
        acc = F64(0.0)
        base = c * 9
        for a in range(9):
            fn = r_idx[base + a]
            if fn >= I32(0):
                acc += r_w[base + a] * r_fine[fn]
        b_coarse[c] = acc

    @wp.kernel
    def _mg_prolong_add_kernel(
        x_in: wp.array(dtype=F64),
        x_coarse: wp.array(dtype=F64),
        p_idx: wp.array(dtype=I32),
        p_w: wp.array(dtype=F64),
        active: wp.array(dtype=I32),
        x_out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if active[n] == I32(0):
            x_out[n] = F64(0.0)
            return
        acc = F64(0.0)
        base = n * 4
        for a in range(4):
            c = p_idx[base + a]
            if c >= I32(0):
                acc += p_w[base + a] * x_coarse[c]
        x_out[n] = x_in[n] + acc

    @wp.kernel
    def _mg_coarsest_cg_kernel(
        b: wp.array(dtype=F64),
        active: wp.array(dtype=I32),
        diag: wp.array(dtype=F64),
        inv_diag: wp.array(dtype=F64),
        a_e: wp.array(dtype=F64),
        a_n: wp.array(dtype=F64),
        a_ne: wp.array(dtype=F64),
        a_nw: wp.array(dtype=F64),
        ni: int,
        nj: int,
        max_iters: int,
        x: wp.array(dtype=F64),
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        p: wp.array(dtype=F64),
        q: wp.array(dtype=F64),
    ):
        """Exact single-launch Jacobi-PCG solve on the tiny coarsest level (<=120 unknowns)."""
        n_tot = ni * nj
        rz = F64(0.0)
        for n in range(n_tot):
            x[n] = F64(0.0)
            if active[n] != I32(0):
                rn = b[n]
                zn = inv_diag[n] * rn
                r[n] = rn
                z[n] = zn
                p[n] = zn
                rz += rn * zn
            else:
                r[n] = F64(0.0)
                z[n] = F64(0.0)
                p[n] = F64(0.0)
        if rz <= F64(1.0e-300):
            return
        for _ in range(max_iters):
            pq = F64(0.0)
            for n in range(n_tot):
                if active[n] != I32(0):
                    i = n // nj
                    j = n - i * nj
                    qn = _mg_apply_at(n, i, j, ni, nj, p, diag, a_e, a_n, a_ne, a_nw)
                    q[n] = qn
                    pq += p[n] * qn
                else:
                    q[n] = F64(0.0)
            if pq <= F64(1.0e-300):
                break
            alpha = rz / pq
            rz_new = F64(0.0)
            for n in range(n_tot):
                if active[n] != I32(0):
                    x[n] = x[n] + alpha * p[n]
                    rn = r[n] - alpha * q[n]
                    r[n] = rn
                    zn = inv_diag[n] * rn
                    z[n] = zn
                    rz_new += rn * zn
            if rz_new <= F64(1.0e-300):
                break
            beta = rz_new / rz
            for n in range(n_tot):
                if active[n] != I32(0):
                    p[n] = z[n] + beta * p[n]
            rz = rz_new

    @wp.kernel
    def _matvec_j_kernel(
        x: wp.array(dtype=F64),
        active: wp.array(dtype=I32),
        diag: wp.array(dtype=F64),
        a_e: wp.array(dtype=F64),
        a_n: wp.array(dtype=F64),
        a_ne: wp.array(dtype=F64),
        a_nw: wp.array(dtype=F64),
        ni: int,
        nj: int,
        y: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if active[n] == I32(0):
            y[n] = F64(0.0)
            return
        i = n // nj
        j = n - i * nj
        y[n] = _mg_apply_at(n, i, j, ni, nj, x, diag, a_e, a_n, a_ne, a_nw)

    @wp.kernel
    def _zero_scalar_slot_kernel(scalars: wp.array(dtype=F64), slot: int):
        scalars[slot] = F64(0.0)

    @wp.kernel
    def _dot_f64_kernel(
        a: wp.array(dtype=F64),
        b: wp.array(dtype=F64),
        scalars: wp.array(dtype=F64),
        slot: int,
    ):
        n = wp.tid()
        val = a[n] * b[n]
        if val != F64(0.0):
            wp.atomic_add(scalars, slot, val)

    @wp.kernel
    def _pcg_init_p_kernel(z: wp.array(dtype=F64), p: wp.array(dtype=F64)):
        n = wp.tid()
        p[n] = z[n]

    @wp.kernel
    def _pcg_update_xr_kernel(
        p: wp.array(dtype=F64),
        q: wp.array(dtype=F64),
        scalars: wp.array(dtype=F64),
        x: wp.array(dtype=F64),
        r: wp.array(dtype=F64),
    ):
        # scalars[0] = rz_old, scalars[1] = pq
        n = wp.tid()
        rz = scalars[0]
        pq = scalars[1]
        if pq > F64(1.0e-300) and rz > F64(1.0e-300):
            alpha = rz / pq
            x[n] = x[n] + alpha * p[n]
            r[n] = r[n] - alpha * q[n]

    @wp.kernel
    def _pcg_update_p_kernel(
        z: wp.array(dtype=F64),
        scalars: wp.array(dtype=F64),
        p: wp.array(dtype=F64),
    ):
        # scalars[0] = rz_old, scalars[2] = rz_new
        n = wp.tid()
        rz_old = scalars[0]
        rz_new = scalars[2]
        if rz_old > F64(1.0e-300) and rz_new > F64(1.0e-300):
            beta = rz_new / rz_old
            p[n] = z[n] + beta * p[n]
        else:
            p[n] = F64(0.0)

    @wp.kernel
    def _pcg_swap_rz_kernel(scalars: wp.array(dtype=F64)):
        scalars[0] = scalars[2]

    @wp.kernel
    def _newton_apply_step_kernel(
        delta: wp.array(dtype=F64),
        unknown: wp.array(dtype=I32),
        max_step_v: F64,
        phi: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] != I32(0):
            d = wp.clamp(delta[n], -max_step_v, max_step_v)
            phi[n] = phi[n] + d

    @wp.kernel
    def _compute_efield_rz_kernel(
        phi: wp.array(dtype=F64),
        electrode_mask: wp.array(dtype=I32),
        ni: int,
        nj: int,
        inv_dr: F64,
        inv_dz: F64,
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
    ):
        """Compute ``(E_r, E_z) = -grad(phi)`` with exact one-sided differences at electrode faces."""
        n = wp.tid()
        i = n // nj
        j = n - i * nj
        em = electrode_mask[n]

        # Radial electric field E_r = -dphi/dr
        if i == 0 or i == ni - 1:
            er_val = F64(0.0)
        else:
            em_lo = electrode_mask[n - nj]
            em_hi = electrode_mask[n + nj]
            if em != I32(0):
                # Electrode surface node: one-sided toward open plasma if adjacent
                if em_lo == I32(0) and em_hi != I32(0):
                    er_val = -(phi[n] - phi[n - nj]) * inv_dr
                elif em_hi == I32(0) and em_lo != I32(0):
                    er_val = -(phi[n + nj] - phi[n]) * inv_dr
                else:
                    er_val = F64(0.0)
            else:
                er_val = -F64(0.5) * (phi[n + nj] - phi[n - nj]) * inv_dr

        # Axial electric field E_z = -dphi/dz
        if j == 0:
            ez_val = -(phi[n + 1] - phi[n]) * inv_dz
        elif j == nj - 1:
            ez_val = -(phi[n] - phi[n - 1]) * inv_dz
        else:
            em_lo = electrode_mask[n - 1]
            em_hi = electrode_mask[n + 1]
            if em != I32(0):
                if em_lo == I32(0) and em_hi != I32(0):
                    ez_val = -(phi[n] - phi[n - 1]) * inv_dz
                elif em_hi == I32(0) and em_lo != I32(0):
                    ez_val = -(phi[n + 1] - phi[n]) * inv_dz
                else:
                    ez_val = F64(0.0)
            else:
                ez_val = -F64(0.5) * (phi[n + 1] - phi[n - 1]) * inv_dz

        e_r[n] = er_val
        e_z[n] = ez_val

    # ------------------------------------------------------------- Particle Physics @wp.func

    @wp.func
    def _cex_sigma_wp(energy_ev: F64) -> F64:
        e = wp.max(energy_ev, F64(0.05))
        # log10(e) = ln(e) / ln(10)
        log10_e = wp.log(e) * F64(0.4342944819032518)
        sig = (F64(87.3) - F64(13.6) * log10_e) * F64(1.0e-20)
        return wp.max(sig, F64(1.0e-20))

    @wp.func
    def _mo_sputter_yield_wp(energy_ev: F64, cos_theta: F64) -> F64:
        c = wp.abs(cos_theta)
        if energy_ev <= F64(27.0) or c <= F64(0.008726535498373935):
            return F64(0.0)
        c = wp.min(c, F64(1.0))
        eps = energy_ev / F64(847775.1)
        sn = (
            F64(0.5)
            * wp.log(F64(1.0) + F64(1.2288) * eps)
            / (eps + F64(0.1728) * wp.sqrt(eps) + F64(0.008) * wp.pow(eps, F64(0.1504)))
        )
        x = wp.pow(energy_ev / F64(27.0) - F64(1.0), F64(1.55))
        y0 = F64(20.0) * sn * x / (F64(12.0) + x)
        inv_c = F64(1.0) / c
        f_ang = wp.pow(inv_c, F64(1.90)) * wp.exp(-F64(0.72) * (inv_c - F64(1.0)))
        return wp.max(y0 * f_ang, F64(0.0))

    @wp.func
    def _gather_field_cic_rz(
        r: F64,
        z: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        field: wp.array(dtype=F64),
    ) -> F64:
        fr = wp.clamp(r * inv_dr, F64(0.0), F64(nr))
        fz = wp.clamp(z * inv_dz, F64(0.0), F64(nz))
        i = wp.min(int(wp.floor(fr)), nr - 1)
        j = wp.min(int(wp.floor(fz)), nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        nj = nz + 1
        n00 = i * nj + j
        n10 = n00 + nj
        om_s = F64(1.0) - s
        om_t = F64(1.0) - t
        return (
            om_s * om_t * field[n00]
            + s * om_t * field[n10]
            + om_s * t * field[n00 + 1]
            + s * t * field[n10 + 1]
        )

    @wp.func
    def _deposit_cic_fp_rz(
        r: F64,
        z: F64,
        inv_dr: F64,
        inv_dz: F64,
        nr: int,
        nz: int,
        fp_grid: wp.array(dtype=I64),
    ):
        fr = wp.clamp(r * inv_dr, F64(0.0), F64(nr))
        fz = wp.clamp(z * inv_dz, F64(0.0), F64(nz))
        i = wp.min(int(wp.floor(fr)), nr - 1)
        j = wp.min(int(wp.floor(fz)), nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        om_s = F64(1.0) - s
        om_t = F64(1.0) - t
        fp_scale = F64(1099511627776.0)
        fp_one = I64(1099511627776)
        q00 = I64(wp.rint(om_s * om_t * fp_scale))
        q10 = I64(wp.rint(s * om_t * fp_scale))
        q01 = I64(wp.rint(om_s * t * fp_scale))
        q11 = fp_one - q00 - q10 - q01
        nj = nz + 1
        n00 = i * nj + j
        n10 = n00 + nj
        if q00 != I64(0):
            wp.atomic_add(fp_grid, n00, q00)
        if q10 != I64(0):
            wp.atomic_add(fp_grid, n10, q10)
        if q01 != I64(0):
            wp.atomic_add(fp_grid, n00 + 1, q01)
        if q11 != I64(0):
            wp.atomic_add(fp_grid, n10 + 1, q11)

    @wp.func
    def _ray_electrode_hit(
        r0: F64,
        z0: F64,
        r1: F64,
        z1: F64,
        r_box: F64,
        z_lo: F64,
        z_hi: F64,
    ) -> wp.vec4d:
        """Exact segment vs metal rectangle ``[r_box, inf) x [z_lo, z_hi]``.

        Returns ``vec4d(hit_t, face_code, r_hit, z_hit)`` where ``hit_t < 0`` means no hit
        and ``face_code`` is ``0.0 = barrel (r=r_box)``, ``1.0 = upstream (z=z_lo)``,
        ``2.0 = downstream (z=z_hi)``.
        """
        if r0 < r_box and r1 < r_box:
            return wp.vec4d(F64(-1.0), F64(0.0), F64(0.0), F64(0.0))
        if (z0 < z_lo and z1 < z_lo) or (z0 > z_hi and z1 > z_hi):
            return wp.vec4d(F64(-1.0), F64(0.0), F64(0.0), F64(0.0))

        dr = r1 - r0
        dz = z1 - z0

        # Radial interval where r(t) >= r_box
        if wp.abs(dr) < F64(1.0e-18):
            if r0 < r_box:
                return wp.vec4d(F64(-1.0), F64(0.0), F64(0.0), F64(0.0))
            tr_min = F64(0.0)
            tr_max = F64(1.0)
        elif dr > F64(0.0):
            tr_min = (r_box - r0) / dr
            tr_max = F64(1.0)
        else:
            tr_min = F64(0.0)
            tr_max = (r_box - r0) / dr

        # Axial interval where z_lo <= z(t) <= z_hi
        if wp.abs(dz) < F64(1.0e-18):
            if z0 < z_lo or z0 > z_hi:
                return wp.vec4d(F64(-1.0), F64(0.0), F64(0.0), F64(0.0))
            tz_min = F64(0.0)
            tz_max = F64(1.0)
        elif dz > F64(0.0):
            tz_min = (z_lo - z0) / dz
            tz_max = (z_hi - z0) / dz
        else:
            tz_min = (z_hi - z0) / dz
            tz_max = (z_lo - z0) / dz

        t_enter = wp.max(F64(0.0), wp.max(tr_min, tz_min))
        t_exit = wp.min(F64(1.0), wp.min(tr_max, tz_max))
        if t_enter > t_exit:
            return wp.vec4d(F64(-1.0), F64(0.0), F64(0.0), F64(0.0))

        # Face classification
        if tr_min >= tz_min and r0 < r_box:
            face = F64(0.0)  # barrel r = r_box
        elif z0 <= z_lo and dz >= F64(0.0):
            face = F64(1.0)  # upstream face z = z_lo
        elif z0 >= z_hi and dz <= F64(0.0):
            face = F64(2.0)  # downstream face z = z_hi
        else:
            # Fallback by nearest face
            d_bar = wp.abs((r0 + t_enter * dr) - r_box)
            d_up = wp.abs((z0 + t_enter * dz) - z_lo)
            d_dn = wp.abs((z0 + t_enter * dz) - z_hi)
            if d_bar <= d_up and d_bar <= d_dn:
                face = F64(0.0)
            elif d_up <= d_dn:
                face = F64(1.0)
            else:
                face = F64(2.0)

        return wp.vec4d(t_enter, face, r0 + t_enter * dr, z0 + t_enter * dz)

    @wp.func
    def _next_u01(state: U32) -> wp.vec2d:
        """Advance xorshift32 state and return ``(new_state_as_f64, u01)``."""
        s = state
        s = s ^ (s << U32(13))
        s = s ^ (s >> U32(17))
        s = s ^ (s << U32(5))
        u = (F64(s) + F64(0.5)) * F64(2.3283064365386963e-10)
        return wp.vec2d(F64(s), u)

    @wp.kernel
    def _push_cex_deposit_ions_kernel(
        pr: wp.array(dtype=F64),
        pz: wp.array(dtype=F64),
        pvr: wp.array(dtype=F64),
        pvt: wp.array(dtype=F64),
        pvz: wp.array(dtype=F64),
        is_cex: wp.array(dtype=I32),
        rng_state: wp.array(dtype=U32),
        ion_tail: wp.array(dtype=I32),
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        n_neutral: wp.array(dtype=F64),
        nr: int,
        nz: int,
        inv_dr: F64,
        inv_dz: F64,
        r_max: F64,
        z_max: F64,
        r_screen: F64,
        z_s0: F64,
        z_s1: F64,
        r_accel: F64,
        z_a0: F64,
        z_a1: F64,
        dt: F64,
        q_over_m: F64,
        half_m_over_e: F64,
        v_th_gas: F64,
        enable_cex: I32,
        rho_fast_fp: wp.array(dtype=I64),
        rho_cex_fp: wp.array(dtype=I64),
        tallies: wp.array(dtype=F64),
        sputter_grid: wp.array(dtype=F64),
        angle_hist: wp.array(dtype=F64),
    ):
        p = wp.tid()
        if p >= ion_tail[0]:
            return
        r0 = pr[p]
        if r0 < F64(0.0):
            return
        z0 = pz[p]
        vr = pvr[p]
        vt = pvt[p]
        vz = pvz[p]
        cex_tag = is_cex[p]

        # 1. Gather electric field (CIC) and accelerate ion
        er = _gather_field_cic_rz(r0, z0, inv_dr, inv_dz, nr, nz, e_r)
        ez = _gather_field_cic_rz(r0, z0, inv_dr, inv_dz, nr, nz, e_z)
        vr = vr + q_over_m * er * dt
        vz = vz + q_over_m * ez * dt

        # 2. Exact cylindrical coordinate push (3D transverse plane rotation)
        x_new = r0 + vr * dt
        y_new = vt * dt
        r1 = wp.sqrt(x_new * x_new + y_new * y_new)
        if r1 > F64(1.0e-15):
            ca = x_new / r1
            sa = y_new / r1
            vr_rot = vr * ca + vt * sa
            vt_rot = -vr * sa + vt * ca
            vr = vr_rot
            vt = vt_rot
        else:
            vr = wp.abs(vr)
        z1 = z0 + vz * dt

        # 3. Specular reflection at outer hexagonal symmetry boundary r = R_max
        if r1 > r_max:
            r1 = wp.max(F64(0.0), F64(2.0) * r_max - r1)
            vr = -vr

        # 4. Exact segment-rectangle intersection with screen & accelerator electrodes
        hit_s = _ray_electrode_hit(r0, z0, r1, z1, r_screen, z_s0, z_s1)
        hit_a = _ray_electrode_hit(r0, z0, r1, z1, r_accel, z_a0, z_a1)
        ts = hit_s[0]
        ta = hit_a[0]
        if ts >= F64(0.0) or ta >= F64(0.0):
            hit_accel = ta >= F64(0.0) and (ts < F64(0.0) or ta <= ts)
            v2 = vr * vr + vt * vt + vz * vz
            speed = wp.sqrt(wp.max(v2, F64(1.0e-30)))
            energy_ev = half_m_over_e * v2
            nj = nz + 1
            if hit_accel:
                face = hit_a[1]
                rh = hit_a[2]
                zh = hit_a[3]
                if face < F64(0.5):
                    cos_th = wp.abs(vr) / speed
                    y_mo = _mo_sputter_yield_wp(energy_ev, cos_th)
                    if cex_tag != I32(0):
                        wp.atomic_add(tallies, TALLY_ACCEL_BARREL_CEX, F64(1.0))
                    else:
                        wp.atomic_add(tallies, TALLY_ACCEL_BARREL_FAST, F64(1.0))
                    if y_mo > F64(0.0):
                        wp.atomic_add(tallies, TALLY_MO_SPUTTER_BARREL, y_mo)
                elif face < F64(1.5):
                    cos_th = wp.abs(vz) / speed
                    y_mo = _mo_sputter_yield_wp(energy_ev, cos_th)
                    if cex_tag != I32(0):
                        wp.atomic_add(tallies, TALLY_ACCEL_UP_CEX, F64(1.0))
                    else:
                        wp.atomic_add(tallies, TALLY_ACCEL_UP_FAST, F64(1.0))
                    if y_mo > F64(0.0):
                        wp.atomic_add(tallies, TALLY_MO_SPUTTER_UP, y_mo)
                else:
                    cos_th = wp.abs(vz) / speed
                    y_mo = _mo_sputter_yield_wp(energy_ev, cos_th)
                    if cex_tag != I32(0):
                        wp.atomic_add(tallies, TALLY_ACCEL_DOWN_CEX, F64(1.0))
                    else:
                        wp.atomic_add(tallies, TALLY_ACCEL_DOWN_FAST, F64(1.0))
                    if y_mo > F64(0.0):
                        wp.atomic_add(tallies, TALLY_MO_SPUTTER_DOWN, y_mo)
                wp.atomic_add(tallies, TALLY_ACCEL_IMPACT_E_SUM, energy_ev)
                wp.atomic_add(tallies, TALLY_ACCEL_IMPACT_COUNT, F64(1.0))
                if y_mo > F64(0.0):
                    ih = wp.clamp(int(wp.rint(rh * inv_dr)), 0, nr)
                    jh = wp.clamp(int(wp.rint(zh * inv_dz)), 0, nz)
                    wp.atomic_add(sputter_grid, ih * nj + jh, y_mo)
            else:
                face = hit_s[1]
                rh = hit_s[2]
                zh = hit_s[3]
                cos_th = (wp.abs(vr) / speed) if face < F64(0.5) else (wp.abs(vz) / speed)
                y_mo = _mo_sputter_yield_wp(energy_ev, cos_th)
                wp.atomic_add(tallies, TALLY_SCREEN_HITS, F64(1.0))
                if y_mo > F64(0.0):
                    wp.atomic_add(tallies, TALLY_MO_SPUTTER_SCREEN, y_mo)
                    ih = wp.clamp(int(wp.rint(rh * inv_dr)), 0, nr)
                    jh = wp.clamp(int(wp.rint(zh * inv_dz)), 0, nz)
                    wp.atomic_add(sputter_grid, ih * nj + jh, y_mo)
            pr[p] = F64(-1.0)
            return

        # 5. Axial domain exits
        if z1 < F64(0.0):
            wp.atomic_add(tallies, TALLY_UPSTREAM_LOSS, F64(1.0))
            pr[p] = F64(-1.0)
            return
        if z1 >= z_max:
            vperp2 = vr * vr + vt * vt
            v2 = vperp2 + vz * vz
            if cex_tag == I32(0):
                wp.atomic_add(tallies, TALLY_BEAM_EXIT_FAST, F64(1.0))
                wp.atomic_add(tallies, TALLY_BEAM_EXIT_VZ_SUM, vz)
                wp.atomic_add(tallies, TALLY_BEAM_EXIT_VPERP2_SUM, vperp2)
                wp.atomic_add(tallies, TALLY_BEAM_EXIT_V2_SUM, v2)
                theta_rad = wp.atan2(wp.sqrt(vperp2), wp.max(vz, F64(1.0)))
                theta_deg = theta_rad * F64(57.29577951308232)
                b = wp.clamp(int(wp.floor(theta_deg * F64(2.0))), 0, ANGLE_HIST_BINS - 1)
                wp.atomic_add(angle_hist, b, F64(1.0))
            else:
                wp.atomic_add(tallies, TALLY_BEAM_EXIT_CEX, F64(1.0))
            pr[p] = F64(-1.0)
            return

        # 6. Resonant Charge-Exchange (CEX) MCC: Xe+ + Xe -> Xe_fast + Xe+_slow
        if enable_cex != I32(0):
            nn = _gather_field_cic_rz(r1, z1, inv_dr, inv_dz, nr, nz, n_neutral)
            if nn > F64(0.0):
                v2_i = vr * vr + vt * vt + vz * vz
                v_rel = wp.sqrt(v2_i + F64(3.0) * v_th_gas * v_th_gas)
                e_rel = half_m_over_e * v_rel * v_rel
                sig = _cex_sigma_wp(e_rel)
                p_cex = F64(1.0) - wp.exp(-nn * sig * v_rel * dt)
                st = rng_state[p]
                s_u = _next_u01(st)
                st = U32(s_u[0])
                if s_u[1] < p_cex:
                    # Box-Muller 3D thermal neutral velocity at T_gas
                    s1 = _next_u01(st)
                    st = U32(s1[0])
                    s2 = _next_u01(st)
                    st = U32(s2[0])
                    s3 = _next_u01(st)
                    st = U32(s3[0])
                    s4 = _next_u01(st)
                    st = U32(s4[0])
                    rad1 = v_th_gas * wp.sqrt(-F64(2.0) * wp.log(wp.max(s1[1], F64(1.0e-15))))
                    ang1 = F64(6.283185307179586) * s2[1]
                    rad2 = v_th_gas * wp.sqrt(-F64(2.0) * wp.log(wp.max(s3[1], F64(1.0e-15))))
                    ang2 = F64(6.283185307179586) * s4[1]
                    vr = rad1 * wp.cos(ang1)
                    vt = rad1 * wp.sin(ang1)
                    vz = rad2 * wp.cos(ang2)
                    if z1 >= z_s0:
                        cex_tag = I32(1)
                        is_cex[p] = I32(1)
                        if z1 <= z_a1:
                            wp.atomic_add(tallies, TALLY_CEX_EVENTS_GAP, F64(1.0))
                        else:
                            wp.atomic_add(tallies, TALLY_CEX_EVENTS_PLUME, F64(1.0))
                    else:
                        wp.atomic_add(tallies, TALLY_CEX_EVENTS_UPSTREAM, F64(1.0))
                rng_state[p] = st

        # 7. Store updated state & deposit exact int64 fixed-point charge
        pr[p] = r1
        pz[p] = z1
        pvr[p] = vr
        pvt[p] = vt
        pvz[p] = vz
        if cex_tag == I32(0):
            _deposit_cic_fp_rz(r1, z1, inv_dr, inv_dz, nr, nz, rho_fast_fp)
        else:
            _deposit_cic_fp_rz(r1, z1, inv_dr, inv_dz, nr, nz, rho_cex_fp)

    @wp.kernel
    def _inject_bohm_ions_kernel(
        pr: wp.array(dtype=F64),
        pz: wp.array(dtype=F64),
        pvr: wp.array(dtype=F64),
        pvt: wp.array(dtype=F64),
        pvz: wp.array(dtype=F64),
        is_cex: wp.array(dtype=I32),
        rng_state: wp.array(dtype=U32),
        inj_rng: wp.array(dtype=U32),
        ion_tail: wp.array(dtype=I32),
        capacity: int,
        nr: int,
        nz: int,
        inv_dr: F64,
        inv_dz: F64,
        r_max: F64,
        v_bohm: F64,
        v_th_i: F64,
        dt: F64,
        rho_fast_fp: wp.array(dtype=I64),
    ):
        tid = wp.tid()
        slot = wp.atomic_add(ion_tail, 0, I32(1))
        if slot >= capacity:
            return
        st = inj_rng[tid]
        # Uniform radial area sampling r = R_max * sqrt(u)
        s1 = _next_u01(st)
        st = U32(s1[0])
        r_new = r_max * wp.sqrt(s1[1])
        # Fractional-step axial placement z in (0, v_bohm * dt)
        s2 = _next_u01(st)
        st = U32(s2[0])
        s3 = _next_u01(st)
        st = U32(s3[0])
        s4 = _next_u01(st)
        st = U32(s4[0])
        s5 = _next_u01(st)
        st = U32(s5[0])
        s6 = _next_u01(st)
        st = U32(s6[0])

        rad1 = v_th_i * wp.sqrt(-F64(2.0) * wp.log(wp.max(s3[1], F64(1.0e-15))))
        ang1 = F64(6.283185307179586) * s4[1]
        rad2 = v_th_i * wp.sqrt(-F64(2.0) * wp.log(wp.max(s5[1], F64(1.0e-15))))
        ang2 = F64(6.283185307179586) * s6[1]

        vr = rad1 * wp.cos(ang1)
        vt = rad1 * wp.sin(ang1)
        vz = wp.max(v_bohm + rad2 * wp.cos(ang2), F64(0.1) * v_bohm)
        z_new = s2[1] * vz * dt

        pr[slot] = r_new
        pz[slot] = z_new
        pvr[slot] = vr
        pvt[slot] = vt
        pvz[slot] = vz
        is_cex[slot] = I32(0)
        # Seed particle's personal RNG state from injector stream
        p_st = st ^ U32(0x1E3779B9) ^ U32(slot * 747796405 + 1403630843)
        if p_st == U32(0):
            p_st = U32(1)
        rng_state[slot] = p_st
        inj_rng[tid] = st

        _deposit_cic_fp_rz(r_new, z_new, inv_dr, inv_dz, nr, nz, rho_fast_fp)

    @wp.kernel
    def _deposit_all_ions_only_kernel(
        pr: wp.array(dtype=F64),
        pz: wp.array(dtype=F64),
        is_cex: wp.array(dtype=I32),
        n_tail: int,
        nr: int,
        nz: int,
        inv_dr: F64,
        inv_dz: F64,
        rho_fast_fp: wp.array(dtype=I64),
        rho_cex_fp: wp.array(dtype=I64),
    ):
        p = wp.tid()
        if p >= n_tail:
            return
        r = pr[p]
        if r < F64(0.0):
            return
        z = pz[p]
        if is_cex[p] == I32(0):
            _deposit_cic_fp_rz(r, z, inv_dr, inv_dz, nr, nz, rho_fast_fp)
        else:
            _deposit_cic_fp_rz(r, z, inv_dr, inv_dz, nr, nz, rho_cex_fp)

    @wp.kernel
    def _deposit_velocity_moments_kernel(
        pr: wp.array(dtype=F64),
        pz: wp.array(dtype=F64),
        pvr: wp.array(dtype=F64),
        pvz: wp.array(dtype=F64),
        n_tail: int,
        nr: int,
        nz: int,
        inv_dr: F64,
        inv_dz: F64,
        w_sum: wp.array(dtype=F64),
        vz_sum: wp.array(dtype=F64),
        vr_sum: wp.array(dtype=F64),
    ):
        p = wp.tid()
        if p >= n_tail:
            return
        r = pr[p]
        if r < F64(0.0):
            return
        z = pz[p]
        fr = wp.clamp(r * inv_dr, F64(0.0), F64(nr))
        fz = wp.clamp(z * inv_dz, F64(0.0), F64(nz))
        i = wp.min(int(wp.floor(fr)), nr - 1)
        j = wp.min(int(wp.floor(fz)), nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        om_s = F64(1.0) - s
        om_t = F64(1.0) - t
        nj = nz + 1
        n00 = i * nj + j
        n10 = n00 + nj
        vr = pvr[p]
        vz = pvz[p]

        w00 = om_s * om_t
        w10 = s * om_t
        w01 = om_s * t
        w11 = s * t
        wp.atomic_add(w_sum, n00, w00)
        wp.atomic_add(w_sum, n10, w10)
        wp.atomic_add(w_sum, n00 + 1, w01)
        wp.atomic_add(w_sum, n10 + 1, w11)
        wp.atomic_add(vz_sum, n00, w00 * vz)
        wp.atomic_add(vz_sum, n10, w10 * vz)
        wp.atomic_add(vz_sum, n00 + 1, w01 * vz)
        wp.atomic_add(vz_sum, n10 + 1, w11 * vz)
        wp.atomic_add(vr_sum, n00, w00 * vr)
        wp.atomic_add(vr_sum, n10, w10 * vr)
        wp.atomic_add(vr_sum, n00 + 1, w01 * vr)
        wp.atomic_add(vr_sum, n10 + 1, w11 * vr)

    @wp.kernel
    def _mark_alive_kernel(
        pr: wp.array(dtype=F64),
        n_tail: int,
        alive_flag: wp.array(dtype=I32),
    ):
        p = wp.tid()
        if p < n_tail and pr[p] >= F64(0.0):
            alive_flag[p] = I32(1)
        else:
            alive_flag[p] = I32(0)

    @wp.kernel
    def _scatter_compact_kernel(
        src_r: wp.array(dtype=F64),
        src_z: wp.array(dtype=F64),
        src_vr: wp.array(dtype=F64),
        src_vt: wp.array(dtype=F64),
        src_vz: wp.array(dtype=F64),
        src_cex: wp.array(dtype=I32),
        src_rng: wp.array(dtype=U32),
        alive_flag: wp.array(dtype=I32),
        scan_out: wp.array(dtype=I32),
        n_tail: int,
        dst_r: wp.array(dtype=F64),
        dst_z: wp.array(dtype=F64),
        dst_vr: wp.array(dtype=F64),
        dst_vt: wp.array(dtype=F64),
        dst_vz: wp.array(dtype=F64),
        dst_cex: wp.array(dtype=I32),
        dst_rng: wp.array(dtype=U32),
    ):
        p = wp.tid()
        if p >= n_tail or alive_flag[p] == I32(0):
            return
        dst = scan_out[p] - I32(1)
        dst_r[dst] = src_r[p]
        dst_z[dst] = src_z[p]
        dst_vr[dst] = src_vr[p]
        dst_vt[dst] = src_vt[p]
        dst_vz[dst] = src_vz[p]
        dst_cex[dst] = src_cex[p]
        dst_rng[dst] = src_rng[p]

    @wp.kernel
    def _accumulate_f64_kernel(src: wp.array(dtype=F64), dst: wp.array(dtype=F64)):
        n = wp.tid()
        dst[n] = dst[n] + src[n]


# --------------------------------------------------------------------------- Device MG Level


@dataclass(slots=True)
class _MGLevelDevice:
    ni: int
    nj: int
    n_tot: int
    active: Any
    diag_a: Any
    a_e: Any
    a_n: Any
    a_ne: Any
    a_nw: Any
    d_nl: Any
    diag_j: Any
    inv_diag_j: Any
    p_idx: Any | None
    p_w: Any | None
    r_idx: Any | None
    r_w: Any | None
    x_a: Any
    x_b: Any
    b_vec: Any
    res_vec: Any
    # Extra scratch for coarsest level in-kernel CG
    cg_z: Any | None = None
    cg_p: Any | None = None
    cg_q: Any | None = None


# --------------------------------------------------------------------------- Main Solver


class NSTAROpticsSolver:
    """Pure-Warp (CUDA + CPU) 2D-rz NSTAR GIT single-aperture ion optics + CEX PIC solver."""

    def __init__(self, config: NSTAROpticsConfig | None = None) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for NSTAROpticsSolver")
        self.config = config or NSTAROpticsConfig()
        self.device = _resolve_device(self.config.device)
        self.is_cuda = bool(getattr(self.device, "is_cuda", False))
        self.device_name = str(self.device)

        # Build cylindrical stencil + neutral gas map + MG hierarchy on host
        self.stencil = build_cylindrical_stencil(self.config)
        self.ni = self.stencil.ni
        self.nj = self.stencil.nj
        self.n_nodes = self.ni * self.nj
        self.n_neutral_host = build_clausing_neutral_density(
            self.config,
            self.stencil.r_m,
            self.stencil.z_m,
            self.stencil.electrode_mask,
        )
        host_levels = _build_mg_hierarchy_host(
            self.stencil, self.config.mg_coarsest_max_unknowns
        )
        self._coarsest_active_count = int(np.count_nonzero(host_levels[-1].active))

        # Upload static grid & hierarchy arrays to device
        dev = self.device
        self.d_unknown = wp.array(
            self.stencil.unknown_mask.astype(np.int32), dtype=wp.int32, device=dev
        )
        self.d_electrode_mask = wp.array(
            self.stencil.electrode_mask.ravel().astype(np.int32), dtype=wp.int32, device=dev
        )
        self.d_region_is_down = wp.array(
            self.stencil.region_is_down.astype(np.int32), dtype=wp.int32, device=dev
        )
        self.d_node_vol = wp.array(self.stencil.node_vol_m3, dtype=wp.float64, device=dev)
        self.d_dep_vol = wp.array(self.stencil.dep_vol_m3, dtype=wp.float64, device=dev)
        self.d_b_dir = wp.array(self.stencil.b_dir, dtype=wp.float64, device=dev)
        self.d_n_neutral = wp.array(
            self.n_neutral_host.ravel().astype(np.float64), dtype=wp.float64, device=dev
        )

        # Upload MG levels
        self._mg_levels: list[_MGLevelDevice] = []
        for idx, hl in enumerate(host_levels):
            n_tot = hl.ni * hl.nj
            is_coarsest = idx == len(host_levels) - 1
            lvl = _MGLevelDevice(
                ni=hl.ni,
                nj=hl.nj,
                n_tot=n_tot,
                active=wp.array(hl.active, dtype=wp.int32, device=dev),
                diag_a=wp.array(hl.diag_a, dtype=wp.float64, device=dev),
                a_e=wp.array(hl.a_e, dtype=wp.float64, device=dev),
                a_n=wp.array(hl.a_n, dtype=wp.float64, device=dev),
                a_ne=wp.array(hl.a_ne, dtype=wp.float64, device=dev),
                a_nw=wp.array(hl.a_nw, dtype=wp.float64, device=dev),
                d_nl=wp.zeros(n_tot, dtype=wp.float64, device=dev),
                diag_j=wp.zeros(n_tot, dtype=wp.float64, device=dev),
                inv_diag_j=wp.zeros(n_tot, dtype=wp.float64, device=dev),
                p_idx=(
                    wp.array(hl.p_idx.ravel(), dtype=wp.int32, device=dev)
                    if hl.p_idx is not None
                    else None
                ),
                p_w=(
                    wp.array(hl.p_w.ravel(), dtype=wp.float64, device=dev)
                    if hl.p_w is not None
                    else None
                ),
                r_idx=(
                    wp.array(hl.r_idx.ravel(), dtype=wp.int32, device=dev)
                    if hl.r_idx is not None
                    else None
                ),
                r_w=(
                    wp.array(hl.r_w.ravel(), dtype=wp.float64, device=dev)
                    if hl.r_w is not None
                    else None
                ),
                x_a=wp.zeros(n_tot, dtype=wp.float64, device=dev),
                x_b=wp.zeros(n_tot, dtype=wp.float64, device=dev),
                b_vec=wp.zeros(n_tot, dtype=wp.float64, device=dev),
                res_vec=wp.zeros(n_tot, dtype=wp.float64, device=dev),
                cg_z=wp.zeros(n_tot, dtype=wp.float64, device=dev) if is_coarsest else None,
                cg_p=wp.zeros(n_tot, dtype=wp.float64, device=dev) if is_coarsest else None,
                cg_q=wp.zeros(n_tot, dtype=wp.float64, device=dev) if is_coarsest else None,
            )
            self._mg_levels.append(lvl)

        # Field & PCG arrays on finest level
        self.d_phi = wp.array(
            self.stencil.dirichlet_phi.ravel().copy(), dtype=wp.float64, device=dev
        )
        self.d_er = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_ez = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_ni_fast = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_ni_cex = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_ne = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_b_ion = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_rho_fast_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)
        self.d_rho_cex_fp = wp.zeros(self.n_nodes, dtype=wp.int64, device=dev)

        # Newton-PCG scratch
        self.d_delta = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_pcg_r = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_pcg_z = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_pcg_p = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_pcg_q = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_rhs_norm = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_scalars = wp.zeros(8, dtype=wp.float64, device=dev)

        # Tallies & steady-state accumulators
        self.d_tallies = wp.zeros(TALLY_SIZE, dtype=wp.float64, device=dev)
        self.d_sputter_grid = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_angle_hist = wp.zeros(ANGLE_HIST_BINS, dtype=wp.float64, device=dev)
        self.d_w_sum = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_vz_sum = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_vr_sum = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)

        # Steady-state 2D field averaging buffers
        self.d_avg_phi = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_avg_er = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_avg_ez = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_avg_ni_fast = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_avg_ni_cex = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.d_avg_ne = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self._avg_samples = 0
        self._avg_tally_steps = 0

        # Allocate particle SoA buffers & seed upstream discharge plasma
        self._init_particles()

        # CUDA graph & runtime counters
        self._step_graph: Any = None
        self._graph_i_dim: int = -1
        self._graph_captures: int = 0
        self._compactions: int = 0
        self.step_count: int = 0
        self.max_observed_poisson_rel_res: float = 0.0
        self.last_poisson_rel_res: float = 0.0

        # Initial charge deposition & cold-start nonlinear Poisson-Boltzmann solve
        self._deposit_initial_ions()
        rel_res, _ = self.solve_poisson_nonlinear(max_newton=25, max_pcg=12, cold_start=True)
        self.max_observed_poisson_rel_res = rel_res
        self.last_poisson_rel_res = rel_res
        self._compute_efield()

    # ----------------------------------------------------------------- Initialization

    def _init_particles(self) -> None:
        """Pre-populate the upstream discharge plasma ``z in [0, 0.9 * z_screen_start]``."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        # Number of macro-ions in upstream discharge chamber (z in [0, 0.90 * z_s0])
        z_fill = 0.90 * cfg.z_screen_start_m
        vol_up = pi * (cfg.r_max_m**2) * z_fill
        n_init = max(round(cfg.n0_m3 * vol_up / cfg.macro_weight), cfg.inject_per_step * 64)

        # Estimate steady-state capacity (upstream + gap + plume residence)
        t_res_est = (
            cfg.z_screen_start_m / cfg.bohm_speed_m_s
            + (cfg.z_max_m - cfg.z_screen_start_m) / (0.65 * cfg.ideal_beam_speed_m_s)
        )
        n_steady_est = round((t_res_est / cfg.dt_s) * cfg.inject_per_step)
        cap = max(
            int(ceil_pow2_block(max(n_init, n_steady_est) * cfg.capacity_factor, 4096)),
            n_init + cfg.inject_per_step * cfg.compact_interval * 2 + 4096,
        )
        self._alloc_particle_buffers(cap)

        r_init = cfg.r_max_m * np.sqrt(rng.random(n_init, dtype=np.float64))
        z_init = z_fill * rng.random(n_init, dtype=np.float64)
        v_th_i = sqrt(EV_J * cfg.ti_up_ev / XENON_MASS_KG)
        vr_init = rng.normal(0.0, v_th_i, size=n_init).astype(np.float64)
        vt_init = rng.normal(0.0, v_th_i, size=n_init).astype(np.float64)
        vz_init = np.maximum(
            cfg.bohm_speed_m_s + rng.normal(0.0, v_th_i, size=n_init),
            0.1 * cfg.bohm_speed_m_s,
        ).astype(np.float64)
        cex_init = np.zeros(n_init, dtype=np.int32)
        rng_init = rng.integers(1, 2**32 - 1, size=n_init, dtype=np.uint32)

        # Pad to capacity with dead markers (r = -1)
        r_buf = np.full(cap, -1.0, dtype=np.float64)
        z_buf = np.zeros(cap, dtype=np.float64)
        vr_buf = np.zeros(cap, dtype=np.float64)
        vt_buf = np.zeros(cap, dtype=np.float64)
        vz_buf = np.zeros(cap, dtype=np.float64)
        cex_buf = np.zeros(cap, dtype=np.int32)
        rng_buf = np.ones(cap, dtype=np.uint32)

        r_buf[:n_init] = r_init
        z_buf[:n_init] = z_init
        vr_buf[:n_init] = vr_init
        vt_buf[:n_init] = vt_init
        vz_buf[:n_init] = vz_init
        cex_buf[:n_init] = cex_init
        rng_buf[:n_init] = rng_init

        dev = self.device
        wp.copy(self.d_pr, wp.array(r_buf, dtype=wp.float64, device="cpu"))
        wp.copy(self.d_pz, wp.array(z_buf, dtype=wp.float64, device="cpu"))
        wp.copy(self.d_pvr, wp.array(vr_buf, dtype=wp.float64, device="cpu"))
        wp.copy(self.d_pvt, wp.array(vt_buf, dtype=wp.float64, device="cpu"))
        wp.copy(self.d_pvz, wp.array(vz_buf, dtype=wp.float64, device="cpu"))
        wp.copy(self.d_is_cex, wp.array(cex_buf, dtype=wp.int32, device="cpu"))
        wp.copy(self.d_rng_state, wp.array(rng_buf, dtype=wp.uint32, device="cpu"))

        self._tail_host = n_init
        self._alive_est = n_init
        self.d_ion_tail = wp.array(np.array([n_init], dtype=np.int32), dtype=wp.int32, device=dev)

        inj_seeds = rng.integers(1, 2**32 - 1, size=cfg.inject_per_step, dtype=np.uint32)
        self.d_inj_rng = wp.array(inj_seeds, dtype=wp.uint32, device=dev)

    def _alloc_particle_buffers(self, cap: int) -> None:
        dev = self.device
        self.i_cap = int(cap)
        self.d_pr = wp.zeros(cap, dtype=wp.float64, device=dev)
        self.d_pz = wp.zeros(cap, dtype=wp.float64, device=dev)
        self.d_pvr = wp.zeros(cap, dtype=wp.float64, device=dev)
        self.d_pvt = wp.zeros(cap, dtype=wp.float64, device=dev)
        self.d_pvz = wp.zeros(cap, dtype=wp.float64, device=dev)
        self.d_is_cex = wp.zeros(cap, dtype=wp.int32, device=dev)
        self.d_rng_state = wp.zeros(cap, dtype=wp.uint32, device=dev)
        # Compaction scratch buffers (ping-pong)
        self.d_pr_tmp = wp.zeros(cap, dtype=wp.float64, device=dev)
        self.d_pz_tmp = wp.zeros(cap, dtype=wp.float64, device=dev)
        self.d_pvr_tmp = wp.zeros(cap, dtype=wp.float64, device=dev)
        self.d_pvt_tmp = wp.zeros(cap, dtype=wp.float64, device=dev)
        self.d_pvz_tmp = wp.zeros(cap, dtype=wp.float64, device=dev)
        self.d_is_cex_tmp = wp.zeros(cap, dtype=wp.int32, device=dev)
        self.d_rng_tmp = wp.zeros(cap, dtype=wp.uint32, device=dev)
        self.d_alive_flag = wp.zeros(cap, dtype=wp.int32, device=dev)
        self.d_scan_out = wp.zeros(cap, dtype=wp.int32, device=dev)
        self._invalidate_graph()

    def _grow_particle_buffers(self, new_cap: int) -> None:
        old_tail = self._tail_host
        old_pr = self.d_pr.numpy()[:old_tail]
        old_pz = self.d_pz.numpy()[:old_tail]
        old_pvr = self.d_pvr.numpy()[:old_tail]
        old_pvt = self.d_pvt.numpy()[:old_tail]
        old_pvz = self.d_pvz.numpy()[:old_tail]
        old_cex = self.d_is_cex.numpy()[:old_tail]
        old_rng = self.d_rng_state.numpy()[:old_tail]

        self._alloc_particle_buffers(new_cap)

        def _pad_copy(arr: np.ndarray, dst: Any, fill: Any) -> None:
            buf = np.full(new_cap, fill, dtype=arr.dtype)
            buf[:old_tail] = arr
            wp.copy(dst, wp.array(buf, dtype=dst.dtype, device="cpu"))

        _pad_copy(old_pr, self.d_pr, -1.0)
        _pad_copy(old_pz, self.d_pz, 0.0)
        _pad_copy(old_pvr, self.d_pvr, 0.0)
        _pad_copy(old_pvt, self.d_pvt, 0.0)
        _pad_copy(old_pvz, self.d_pvz, 0.0)
        _pad_copy(old_cex, self.d_is_cex, 0)
        _pad_copy(old_rng, self.d_rng_state, 1)

    def _invalidate_graph(self) -> None:
        self._step_graph = None
        self._graph_i_dim = -1

    # ----------------------------------------------------------------- Poisson MG-PCG Solver

    def _deposit_initial_ions(self) -> None:
        cfg = self.config
        dev = self.device
        wp.launch(_zero_i64_kernel, dim=self.n_nodes, inputs=[self.d_rho_fast_fp], device=dev)
        wp.launch(_zero_i64_kernel, dim=self.n_nodes, inputs=[self.d_rho_cex_fp], device=dev)
        if self._tail_host > 0:
            wp.launch(
                _deposit_all_ions_only_kernel,
                dim=self._tail_host,
                inputs=[
                    self.d_pr,
                    self.d_pz,
                    self.d_is_cex,
                    self._tail_host,
                    cfg.nr,
                    cfg.nz,
                    1.0 / cfg.dr_m,
                    1.0 / cfg.dz_m,
                    self.d_rho_fast_fp,
                    self.d_rho_cex_fp,
                ],
                device=dev,
            )
        self._convert_fp_to_ion_density()

    def _convert_fp_to_ion_density(self) -> None:
        cfg = self.config
        wp.launch(
            _fp_to_ion_density_kernel,
            dim=self.n_nodes,
            inputs=[
                self.d_rho_fast_fp,
                self.d_rho_cex_fp,
                self.d_dep_vol,
                self.d_node_vol,
                self.d_unknown,
                cfg.macro_weight,
                ELEMENTARY_CHARGE_C / EPSILON_0_F_PER_M,
                self.d_ni_fast,
                self.d_ni_cex,
                self.d_b_ion,
            ],
            device=self.device,
        )

    def _launch_newton_assemble(self) -> None:
        cfg = self.config
        lvl0 = self._mg_levels[0]
        wp.launch(
            _newton_assemble_kernel,
            dim=self.n_nodes,
            inputs=[
                self.d_phi,
                self.d_b_dir,
                self.d_b_ion,
                self.d_node_vol,
                self.d_unknown,
                self.d_region_is_down,
                lvl0.diag_a,
                lvl0.a_e,
                lvl0.a_n,
                lvl0.a_ne,
                lvl0.a_nw,
                self.ni,
                self.nj,
                1 if cfg.enable_boltzmann_electrons else 0,
                ELEMENTARY_CHARGE_C / EPSILON_0_F_PER_M,
                cfg.v_plasma_v,
                cfg.v_exit_v,
                cfg.n0_m3,
                cfg.te_up_ev,
                cfg.n_e_down_ref_m3,
                cfg.te_down_ev,
                lvl0.d_nl,
                lvl0.diag_j,
                lvl0.inv_diag_j,
                self.d_ne,
                self.d_pcg_r,
                self.d_rhs_norm,
                self.d_delta,
            ],
            device=self.device,
        )
        # Restrict nonlinear Jacobian diagonal d_nl down all coarse levels
        for k in range(len(self._mg_levels) - 1):
            fine = self._mg_levels[k]
            coarse = self._mg_levels[k + 1]
            wp.launch(
                _mg_restrict_diag_kernel,
                dim=coarse.n_tot,
                inputs=[
                    fine.d_nl,
                    fine.r_idx,
                    fine.r_w,
                    coarse.active,
                    coarse.diag_a,
                    coarse.d_nl,
                    coarse.diag_j,
                    coarse.inv_diag_j,
                ],
                device=self.device,
            )

    def _launch_mg_vcycle(self, rhs_in: Any, x_out_final: Any) -> None:
        """Apply one symmetric SPD V(pre, post)-cycle of ``(A + D)`` to ``rhs_in``."""
        cfg = self.config
        dev = self.device
        omega = cfg.mg_omega
        n_lvls = len(self._mg_levels)
        if n_lvls == 1:
            lvl0 = self._mg_levels[0]
            wp.launch(
                _mg_jacobi_zero_start_kernel,
                dim=lvl0.n_tot,
                inputs=[rhs_in, lvl0.active, lvl0.inv_diag_j, omega, lvl0.x_a],
                device=dev,
            )
            cur, alt = lvl0.x_a, lvl0.x_b
            sweeps = max(cfg.mg_coarsest_sweeps, 2)
            for s_idx in range(sweeps - 1):
                dst = x_out_final if s_idx == sweeps - 2 else alt
                wp.launch(
                    _mg_jacobi_sweep_kernel,
                    dim=lvl0.n_tot,
                    inputs=[
                        cur,
                        rhs_in,
                        lvl0.active,
                        lvl0.diag_j,
                        lvl0.inv_diag_j,
                        lvl0.a_e,
                        lvl0.a_n,
                        lvl0.a_ne,
                        lvl0.a_nw,
                        lvl0.ni,
                        lvl0.nj,
                        omega,
                        dst,
                    ],
                    device=dev,
                )
                cur, alt = dst, cur
            return

        # Down-sweep: pre-smooth + restrict residual
        cur_x_bufs: list[Any] = []
        for k in range(n_lvls - 1):
            lvl = self._mg_levels[k]
            b_k = rhs_in if k == 0 else lvl.b_vec
            # First pre-sweep from zero start -> x_a
            wp.launch(
                _mg_jacobi_zero_start_kernel,
                dim=lvl.n_tot,
                inputs=[b_k, lvl.active, lvl.inv_diag_j, omega, lvl.x_a],
                device=dev,
            )
            cur_x, alt_x = lvl.x_a, lvl.x_b
            for _ in range(cfg.mg_pre_sweeps - 1):
                wp.launch(
                    _mg_jacobi_sweep_kernel,
                    dim=lvl.n_tot,
                    inputs=[
                        cur_x,
                        b_k,
                        lvl.active,
                        lvl.diag_j,
                        lvl.inv_diag_j,
                        lvl.a_e,
                        lvl.a_n,
                        lvl.a_ne,
                        lvl.a_nw,
                        lvl.ni,
                        lvl.nj,
                        omega,
                        alt_x,
                    ],
                    device=dev,
                )
                cur_x, alt_x = alt_x, cur_x
            cur_x_bufs.append(cur_x)
            # Residual & restrict to k+1
            wp.launch(
                _mg_residual_kernel,
                dim=lvl.n_tot,
                inputs=[
                    cur_x,
                    b_k,
                    lvl.active,
                    lvl.diag_j,
                    lvl.a_e,
                    lvl.a_n,
                    lvl.a_ne,
                    lvl.a_nw,
                    lvl.ni,
                    lvl.nj,
                    lvl.res_vec,
                ],
                device=dev,
            )
            coarse = self._mg_levels[k + 1]
            wp.launch(
                _mg_restrict_vec_kernel,
                dim=coarse.n_tot,
                inputs=[lvl.res_vec, lvl.r_idx, lvl.r_w, coarse.active, coarse.b_vec],
                device=dev,
            )

        # Coarsest parallel symmetric damped-Jacobi solve (100% GPU-parallel, SPD)
        cl = self._mg_levels[-1]
        wp.launch(
            _mg_jacobi_zero_start_kernel,
            dim=cl.n_tot,
            inputs=[cl.b_vec, cl.active, cl.inv_diag_j, omega, cl.x_a],
            device=dev,
        )
        c_cur, c_alt = cl.x_a, cl.x_b
        for _ in range(cfg.mg_coarsest_sweeps - 1):
            wp.launch(
                _mg_jacobi_sweep_kernel,
                dim=cl.n_tot,
                inputs=[
                    c_cur,
                    cl.b_vec,
                    cl.active,
                    cl.diag_j,
                    cl.inv_diag_j,
                    cl.a_e,
                    cl.a_n,
                    cl.a_ne,
                    cl.a_nw,
                    cl.ni,
                    cl.nj,
                    omega,
                    c_alt,
                ],
                device=dev,
            )
            c_cur, c_alt = c_alt, c_cur
        coarse_sol = c_cur

        # Up-sweep: prolongate + post-smooth
        for k in range(n_lvls - 2, -1, -1):
            lvl = self._mg_levels[k]
            b_k = rhs_in if k == 0 else lvl.b_vec
            x_prev = cur_x_bufs[k]
            alt_x = lvl.x_b if x_prev is lvl.x_a else lvl.x_a
            wp.launch(
                _mg_prolong_add_kernel,
                dim=lvl.n_tot,
                inputs=[x_prev, coarse_sol, lvl.p_idx, lvl.p_w, lvl.active, alt_x],
                device=dev,
            )
            cur_x, next_x = alt_x, x_prev
            for s_idx in range(cfg.mg_post_sweeps):
                is_very_last = k == 0 and s_idx == cfg.mg_post_sweeps - 1
                dst = x_out_final if is_very_last else next_x
                wp.launch(
                    _mg_jacobi_sweep_kernel,
                    dim=lvl.n_tot,
                    inputs=[
                        cur_x,
                        b_k,
                        lvl.active,
                        lvl.diag_j,
                        lvl.inv_diag_j,
                        lvl.a_e,
                        lvl.a_n,
                        lvl.a_ne,
                        lvl.a_nw,
                        lvl.ni,
                        lvl.nj,
                        omega,
                        dst,
                    ],
                    device=dev,
                )
                cur_x, next_x = dst, cur_x
            coarse_sol = cur_x

    def _launch_one_newton_mg_pcg(self, pcg_iters: int, max_step_v: float) -> None:
        """Execute one Newton step using MG-PCG with zero host synchronization."""
        dev = self.device
        lvl0 = self._mg_levels[0]
        self._launch_newton_assemble()

        # z = M^{-1} r, p = z, scalars[0] = <r, z>
        self._launch_mg_vcycle(self.d_pcg_r, self.d_pcg_z)
        wp.launch(
            _pcg_init_p_kernel,
            dim=self.n_nodes,
            inputs=[self.d_pcg_z, self.d_pcg_p],
            device=dev,
        )
        wp.launch(_zero_scalar_slot_kernel, dim=1, inputs=[self.d_scalars, 0], device=dev)
        wp.launch(
            _dot_f64_kernel,
            dim=self.n_nodes,
            inputs=[self.d_pcg_r, self.d_pcg_z, self.d_scalars, 0],
            device=dev,
        )

        for it in range(pcg_iters):
            wp.launch(
                _matvec_j_kernel,
                dim=self.n_nodes,
                inputs=[
                    self.d_pcg_p,
                    lvl0.active,
                    lvl0.diag_j,
                    lvl0.a_e,
                    lvl0.a_n,
                    lvl0.a_ne,
                    lvl0.a_nw,
                    self.ni,
                    self.nj,
                    self.d_pcg_q,
                ],
                device=dev,
            )
            wp.launch(_zero_scalar_slot_kernel, dim=1, inputs=[self.d_scalars, 1], device=dev)
            wp.launch(
                _dot_f64_kernel,
                dim=self.n_nodes,
                inputs=[self.d_pcg_p, self.d_pcg_q, self.d_scalars, 1],
                device=dev,
            )
            wp.launch(
                _pcg_update_xr_kernel,
                dim=self.n_nodes,
                inputs=[self.d_pcg_p, self.d_pcg_q, self.d_scalars, self.d_delta, self.d_pcg_r],
                device=dev,
            )
            if it + 1 < pcg_iters:
                self._launch_mg_vcycle(self.d_pcg_r, self.d_pcg_z)
                wp.launch(_zero_scalar_slot_kernel, dim=1, inputs=[self.d_scalars, 2], device=dev)
                wp.launch(
                    _dot_f64_kernel,
                    dim=self.n_nodes,
                    inputs=[self.d_pcg_r, self.d_pcg_z, self.d_scalars, 2],
                    device=dev,
                )
                wp.launch(
                    _pcg_update_p_kernel,
                    dim=self.n_nodes,
                    inputs=[self.d_pcg_z, self.d_scalars, self.d_pcg_p],
                    device=dev,
                )
                wp.launch(_pcg_swap_rz_kernel, dim=1, inputs=[self.d_scalars], device=dev)

        wp.launch(
            _newton_apply_step_kernel,
            dim=self.n_nodes,
            inputs=[self.d_delta, self.d_unknown, max_step_v, self.d_phi],
            device=dev,
        )

    def compute_poisson_residual(self) -> float:
        """Compute true FP64 relative nonlinear residual ``||F(phi)||_2 / max(||rhs||_2, 1)``."""
        dev = self.device
        self._launch_newton_assemble()
        wp.launch(_zero_scalar_slot_kernel, dim=1, inputs=[self.d_scalars, 4], device=dev)
        wp.launch(_zero_scalar_slot_kernel, dim=1, inputs=[self.d_scalars, 5], device=dev)
        wp.launch(
            _dot_f64_kernel,
            dim=self.n_nodes,
            inputs=[self.d_pcg_r, self.d_pcg_r, self.d_scalars, 4],
            device=dev,
        )
        wp.launch(
            _dot_f64_kernel,
            dim=self.n_nodes,
            inputs=[self.d_rhs_norm, self.d_rhs_norm, self.d_scalars, 5],
            device=dev,
        )
        s = self.d_scalars.numpy()
        r_norm = sqrt(max(float(s[4]), 0.0))
        rhs_norm = sqrt(max(float(s[5]), 0.0))
        return r_norm / max(rhs_norm, 1.0)

    def solve_poisson_nonlinear(
        self,
        *,
        max_newton: int = 25,
        max_pcg: int = 12,
        tol: float | None = None,
        cold_start: bool = False,
    ) -> tuple[float, int]:
        """Solve nonlinear Poisson-Boltzmann PDE to FP64 relative residual ``< tol``."""
        target_tol = float(self.config.poisson_tol if tol is None else tol)
        if cold_start:
            # Initialize from vacuum Laplace solution for fast global Newton convergence
            orig_boltz = self.config.enable_boltzmann_electrons
            if orig_boltz:
                # Run 1 linear vacuum solve by temporarily solving with zero electron term
                # (we just start from smooth linear ramp along z for unknowns)
                phi_init = self.stencil.dirichlet_phi.copy()
                z_frac = self.stencil.z_m / self.config.z_max_m
                ramp = self.config.v_plasma_v * (1.0 - z_frac) + self.config.v_exit_v * z_frac
                phi_2d = np.where(self.stencil.dirichlet_mask, phi_init, ramp[None, :])
                wp.copy(
                    self.d_phi,
                    wp.array(phi_2d.ravel().astype(np.float64), dtype=wp.float64, device="cpu"),
                )

        rel_res = self.compute_poisson_residual()
        if rel_res <= target_tol:
            return rel_res, 0

        iters = 0
        for k in range(max_newton):
            # Gentle step limit only on first few cold-start iterations
            max_step = 80.0 if (cold_start and k < 3) else 2000.0
            self._launch_one_newton_mg_pcg(max_pcg, max_step)
            iters = k + 1
            rel_res = self.compute_poisson_residual()
            if rel_res <= target_tol:
                break

        if not isfinite(rel_res) or rel_res > self.config.poisson_contract_tol:
            raise PIC2DConvergenceError(
                f"Poisson-Boltzmann solver failed residual contract: "
                f"rel_res={rel_res:.3e} > {self.config.poisson_contract_tol:.3e} "
                f"after {iters} Newton iterations"
            )
        self.last_poisson_rel_res = rel_res
        self.max_observed_poisson_rel_res = max(self.max_observed_poisson_rel_res, rel_res)
        return rel_res, iters

    def _compute_efield(self) -> None:
        cfg = self.config
        wp.launch(
            _compute_efield_rz_kernel,
            dim=self.n_nodes,
            inputs=[
                self.d_phi,
                self.d_electrode_mask,
                self.ni,
                self.nj,
                1.0 / cfg.dr_m,
                1.0 / cfg.dz_m,
                self.d_er,
                self.d_ez,
            ],
            device=self.device,
        )

    # ----------------------------------------------------------------- Time Stepping & CUDA Graph

    def _launch_one_step(self, i_dim: int) -> None:
        """Record/launch one complete PIC + CEX + Sputter + Poisson-Boltzmann step (0 host sync)."""
        cfg = self.config
        dev = self.device
        inv_dr = 1.0 / cfg.dr_m
        inv_dz = 1.0 / cfg.dz_m
        q_over_m = ELEMENTARY_CHARGE_C / XENON_MASS_KG
        half_m_over_e = 0.5 * XENON_MASS_KG / ELEMENTARY_CHARGE_C
        v_th_gas = sqrt(BOLTZMANN_J_PER_K * cfg.t_gas_k / XENON_MASS_KG)
        v_th_i = sqrt(EV_J * cfg.ti_up_ev / XENON_MASS_KG)

        # 1. Zero fixed-point ion charge accumulators
        wp.launch(_zero_i64_kernel, dim=self.n_nodes, inputs=[self.d_rho_fast_fp], device=dev)
        wp.launch(_zero_i64_kernel, dim=self.n_nodes, inputs=[self.d_rho_cex_fp], device=dev)

        # 2. Fused push + cylindrical rotation + electrode hit/sputter + exit tally + CEX + deposit
        wp.launch(
            _push_cex_deposit_ions_kernel,
            dim=i_dim,
            inputs=[
                self.d_pr,
                self.d_pz,
                self.d_pvr,
                self.d_pvt,
                self.d_pvz,
                self.d_is_cex,
                self.d_rng_state,
                self.d_ion_tail,
                self.d_er,
                self.d_ez,
                self.d_n_neutral,
                cfg.nr,
                cfg.nz,
                inv_dr,
                inv_dz,
                cfg.r_max_m,
                cfg.z_max_m,
                cfg.r_screen_m,
                cfg.z_screen_start_m,
                cfg.z_screen_end_m,
                cfg.r_accel_m,
                cfg.z_accel_start_m,
                cfg.z_accel_end_m,
                cfg.dt_s,
                q_over_m,
                half_m_over_e,
                v_th_gas,
                1 if cfg.enable_cex else 0,
                self.d_rho_fast_fp,
                self.d_rho_cex_fp,
                self.d_tallies,
                self.d_sputter_grid,
                self.d_angle_hist,
            ],
            device=dev,
        )

        # 3. Upstream Bohm-speed Xe+ injection + deposit
        wp.launch(
            _inject_bohm_ions_kernel,
            dim=cfg.inject_per_step,
            inputs=[
                self.d_pr,
                self.d_pz,
                self.d_pvr,
                self.d_pvt,
                self.d_pvz,
                self.d_is_cex,
                self.d_rng_state,
                self.d_inj_rng,
                self.d_ion_tail,
                self.i_cap,
                cfg.nr,
                cfg.nz,
                inv_dr,
                inv_dz,
                cfg.r_max_m,
                cfg.bohm_speed_m_s,
                v_th_i,
                cfg.dt_s,
                self.d_rho_fast_fp,
            ],
            device=dev,
        )

        # 4. Fixed-point charge -> ion density & RHS
        self._convert_fp_to_ion_density()

        # 5. Warm-started Newton-MG-PCG nonlinear Poisson-Boltzmann solve
        for _ in range(cfg.step_newton_iters):
            self._launch_one_newton_mg_pcg(cfg.step_pcg_iters, 500.0)

        # 6. Update electric field (E_r, E_z)
        self._compute_efield()

    def _sync_tail_from_device(self) -> int:
        tail = int(self.d_ion_tail.numpy()[0])
        if tail > self.i_cap:
            raise PIC2DConvergenceError(
                f"Particle buffer overflow: tail={tail} > capacity={self.i_cap}"
            )
        self._tail_host = tail
        return tail

    def compact(self, *, force: bool = False) -> int:
        """GPU/CPU stream compaction removing exited/absorbed ion slots."""
        tail = self._tail_host
        if tail == 0:
            self._alive_est = 0
            return 0
        if not force and tail < int(0.70 * self.i_cap) and tail < max(self._alive_est * 2, 16384):
            return tail

        dev = self.device
        wp.launch(
            _mark_alive_kernel,
            dim=tail,
            inputs=[self.d_pr, tail, self.d_alive_flag],
            device=dev,
        )
        wp_utils.array_scan(self.d_alive_flag[:tail], self.d_scan_out[:tail], inclusive=True)
        n_alive = int(self.d_scan_out[tail - 1 : tail].numpy()[0])

        if n_alive > 0:
            wp.launch(
                _scatter_compact_kernel,
                dim=tail,
                inputs=[
                    self.d_pr,
                    self.d_pz,
                    self.d_pvr,
                    self.d_pvt,
                    self.d_pvz,
                    self.d_is_cex,
                    self.d_rng_state,
                    self.d_alive_flag,
                    self.d_scan_out,
                    tail,
                    self.d_pr_tmp,
                    self.d_pz_tmp,
                    self.d_pvr_tmp,
                    self.d_pvt_tmp,
                    self.d_pvz_tmp,
                    self.d_is_cex_tmp,
                    self.d_rng_tmp,
                ],
                device=dev,
            )

        # Copy compacted live particles back into primary buffers in-place so device
        # pointers never change and the captured CUDA Graph stays valid (0 recaptures!).
        if n_alive > 0:
            wp.copy(self.d_pr, self.d_pr_tmp, count=n_alive)
            wp.copy(self.d_pz, self.d_pz_tmp, count=n_alive)
            wp.copy(self.d_pvr, self.d_pvr_tmp, count=n_alive)
            wp.copy(self.d_pvt, self.d_pvt_tmp, count=n_alive)
            wp.copy(self.d_pvz, self.d_pvz_tmp, count=n_alive)
            wp.copy(self.d_is_cex, self.d_is_cex_tmp, count=n_alive)
            wp.copy(self.d_rng_state, self.d_rng_tmp, count=n_alive)

        self._tail_host = n_alive
        self._alive_est = n_alive
        wp.copy(self.d_ion_tail, wp.array(np.array([n_alive], dtype=np.int32), device="cpu"))
        self._compactions += 1
        return n_alive

    def _compute_launch_dim(self, batch_steps: int) -> int:
        need = self._tail_host + self.config.inject_per_step * batch_steps + 256
        if need > self.i_cap:
            self.compact(force=True)
            need = self._tail_host + self.config.inject_per_step * batch_steps + 256
            if need > self.i_cap:
                self._grow_particle_buffers(
                    max(int(self.i_cap * 1.6), ceil_pow2_block(need + 16384, 4096))
                )
        # Quantize upward to full steady-state headroom so the CUDA graph is captured once
        q_dim = ceil_pow2_block(max(need, self.i_cap // 2, 4096), 16384)
        return min(q_dim, self.i_cap)

    def step(self, n_steps: int = 1, *, verify_residual: bool = True) -> None:
        """Advance the simulation by ``n_steps`` using CUDA Graph batches on GPU."""
        if n_steps <= 0:
            return
        remaining = int(n_steps)
        max_batch = max(1, int(self.config.compact_interval))
        use_graph = bool(self.is_cuda and self.config.use_cuda_graph)

        while remaining > 0:
            batch = min(remaining, max_batch)
            i_dim = self._compute_launch_dim(batch)

            if use_graph:
                if self._step_graph is None or i_dim > self._graph_i_dim:
                    # Warm-up one eager step before first capture to compile/cache kernels
                    if self._graph_captures == 0:
                        self._launch_one_step(i_dim)
                        remaining -= 1
                        self.step_count += 1
                        batch -= 1
                        if batch <= 0:
                            self._sync_tail_from_device()
                            self.compact(force=False)
                            continue
                    wp.capture_begin(device=self.device)
                    try:
                        self._launch_one_step(i_dim)
                    finally:
                        self._step_graph = wp.capture_end(device=self.device)
                    self._graph_i_dim = i_dim
                    self._graph_captures += 1

                for _ in range(batch):
                    wp.capture_launch(self._step_graph)
            else:
                for _ in range(batch):
                    self._launch_one_step(i_dim)

            self.step_count += batch
            remaining -= batch
            self._sync_tail_from_device()
            self.compact(force=False)

        if verify_residual:
            rel_res = self.compute_poisson_residual()
            if rel_res > self.config.poisson_contract_tol:
                # Polish to guarantee strict FP64 < 1e-11 residual contract
                rel_res, _ = self.solve_poisson_nonlinear(max_newton=10, max_pcg=12)
                self._compute_efield()
            self.last_poisson_rel_res = rel_res
            self.max_observed_poisson_rel_res = max(self.max_observed_poisson_rel_res, rel_res)

    # ----------------------------------------------------------------- Diagnostics & Steady State

    def reset_steady_state_accumulators(self) -> None:
        """Reset steady-state field averages and flux/sputtering tallies."""
        dev = self.device
        wp.launch(_zero_f64_kernel, dim=TALLY_SIZE, inputs=[self.d_tallies], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_sputter_grid], device=dev)
        wp.launch(_zero_f64_kernel, dim=ANGLE_HIST_BINS, inputs=[self.d_angle_hist], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_w_sum], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_vz_sum], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_vr_sum], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_avg_phi], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_avg_er], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_avg_ez], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_avg_ni_fast], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_avg_ni_cex], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_avg_ne], device=dev)
        self._avg_samples = 0
        self._avg_tally_steps = 0

    def _accumulate_steady_state_sample(self) -> None:
        dev = self.device
        cfg = self.config
        wp.launch(_accumulate_f64_kernel, dim=self.n_nodes, inputs=[self.d_phi, self.d_avg_phi], device=dev)
        wp.launch(_accumulate_f64_kernel, dim=self.n_nodes, inputs=[self.d_er, self.d_avg_er], device=dev)
        wp.launch(_accumulate_f64_kernel, dim=self.n_nodes, inputs=[self.d_ez, self.d_avg_ez], device=dev)
        wp.launch(_accumulate_f64_kernel, dim=self.n_nodes, inputs=[self.d_ni_fast, self.d_avg_ni_fast], device=dev)
        wp.launch(_accumulate_f64_kernel, dim=self.n_nodes, inputs=[self.d_ni_cex, self.d_avg_ni_cex], device=dev)
        wp.launch(_accumulate_f64_kernel, dim=self.n_nodes, inputs=[self.d_ne, self.d_avg_ne], device=dev)
        if self._tail_host > 0:
            wp.launch(
                _deposit_velocity_moments_kernel,
                dim=self._tail_host,
                inputs=[
                    self.d_pr,
                    self.d_pz,
                    self.d_pvr,
                    self.d_pvz,
                    self._tail_host,
                    cfg.nr,
                    cfg.nz,
                    1.0 / cfg.dr_m,
                    1.0 / cfg.dz_m,
                    self.d_w_sum,
                    self.d_vz_sum,
                    self.d_vr_sum,
                ],
                device=dev,
            )
        self._avg_samples += 1

    def _count_live_particles(self) -> int:
        tail = self._tail_host
        if tail <= 0:
            return 0
        dev = self.device
        wp.launch(_mark_alive_kernel, dim=tail, inputs=[self.d_pr, tail, self.d_alive_flag], device=dev)
        wp_utils.array_scan(self.d_alive_flag[:tail], self.d_scan_out[:tail], inclusive=True)
        return int(self.d_scan_out[tail - 1 : tail].numpy()[0])

    def _compute_saddle_and_meniscus(self, phi_2d: np.ndarray) -> dict[str, float]:
        """Extract accel-aperture saddle potential ``phi_saddle`` and meniscus curvature."""
        cfg = self.config
        z_m = self.stencil.z_m
        r_m = self.stencil.r_m
        phi_axis = phi_2d[0, :]

        # Saddle point along r = 0 inside accelerator grid neighborhood
        acc_win = (z_m >= cfg.z_accel_start_m - 0.3e-3) & (z_m <= cfg.z_accel_end_m + 0.6e-3)
        idx_win = np.nonzero(acc_win)[0]
        j_sad = int(idx_win[int(np.argmin(phi_axis[idx_win]))])
        phi_saddle = float(phi_axis[j_sad])
        z_saddle_mm = float(z_m[j_sad] * MM_PER_M)

        # Meniscus contour: z where phi drops to V_plasma - 2 * T_e,up (sheath edge)
        phi_men = cfg.v_plasma_v - 2.0 * cfg.te_up_ev

        def _meniscus_z_at_row(i_row: int) -> float:
            prof = phi_2d[i_row, :]
            # Search from z=0 up to z_accel_start
            j_end = int(np.searchsorted(z_m, cfg.z_accel_start_m))
            for j in range(1, min(j_end, prof.size)):
                if prof[j] <= phi_men < prof[j - 1]:
                    frac = (prof[j - 1] - phi_men) / max(prof[j - 1] - prof[j], 1.0e-12)
                    return float((z_m[j - 1] + frac * (z_m[j] - z_m[j - 1])) * MM_PER_M)
            return float(cfg.z_screen_start_m * MM_PER_M)

        z_men_axis_mm = _meniscus_z_at_row(0)
        i_edge = int(np.argmin(np.abs(r_m - 0.70 * cfg.r_screen_m)))
        z_men_edge_mm = _meniscus_z_at_row(i_edge)

        return {
            "phi_saddle_v": phi_saddle,
            "z_saddle_mm": z_saddle_mm,
            "backstreaming_margin_v": float(cfg.v_exit_v - phi_saddle),
            "meniscus_z_axis_mm": z_men_axis_mm,
            "meniscus_z_edge_mm": z_men_edge_mm,
            "meniscus_curvature_mm": float(z_men_edge_mm - z_men_axis_mm),
        }

    def extract_snapshot(self, *, window_steps: int | None = None) -> GITOpticsSnapshot2D:
        """Extract full 2D ``(nr+1, nz+1)`` arrays (averaged if samples exist, else live)."""
        cfg = self.config
        shape = (self.ni, self.nj)
        if self._avg_samples > 0:
            inv_s = 1.0 / float(self._avg_samples)
            phi_v = self.d_avg_phi.numpy().reshape(shape) * inv_s
            e_r_vm = self.d_avg_er.numpy().reshape(shape) * inv_s
            e_z_vm = self.d_avg_ez.numpy().reshape(shape) * inv_s
            n_i_fast = self.d_avg_ni_fast.numpy().reshape(shape) * inv_s
            n_i_cex = self.d_avg_ni_cex.numpy().reshape(shape) * inv_s
            n_e = self.d_avg_ne.numpy().reshape(shape) * inv_s
            w_sum = self.d_w_sum.numpy().reshape(shape)
            vz_sum = self.d_vz_sum.numpy().reshape(shape)
            vr_sum = self.d_vr_sum.numpy().reshape(shape)
        else:
            phi_v = self.d_phi.numpy().reshape(shape)
            e_r_vm = self.d_er.numpy().reshape(shape)
            e_z_vm = self.d_ez.numpy().reshape(shape)
            n_i_fast = self.d_ni_fast.numpy().reshape(shape)
            n_i_cex = self.d_ni_cex.numpy().reshape(shape)
            n_e = self.d_ne.numpy().reshape(shape)
            # Compute instantaneous velocity moments
            dev = self.device
            wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_w_sum], device=dev)
            wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_vz_sum], device=dev)
            wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.d_vr_sum], device=dev)
            if self._tail_host > 0:
                wp.launch(
                    _deposit_velocity_moments_kernel,
                    dim=self._tail_host,
                    inputs=[
                        self.d_pr,
                        self.d_pz,
                        self.d_pvr,
                        self.d_pvz,
                        self._tail_host,
                        cfg.nr,
                        cfg.nz,
                        1.0 / cfg.dr_m,
                        1.0 / cfg.dz_m,
                        self.d_w_sum,
                        self.d_vz_sum,
                        self.d_vr_sum,
                    ],
                    device=dev,
                )
            w_sum = self.d_w_sum.numpy().reshape(shape)
            vz_sum = self.d_vz_sum.numpy().reshape(shape)
            vr_sum = self.d_vr_sum.numpy().reshape(shape)

        v_iz_kms = np.where(w_sum > 1.0e-12, (vz_sum / np.maximum(w_sum, 1.0e-30)) * 1.0e-3, 0.0)
        v_ir_kms = np.where(w_sum > 1.0e-12, (vr_sum / np.maximum(w_sum, 1.0e-30)) * 1.0e-3, 0.0)

        # Convert sputtered macro-atom count per node to local Mo flux [atoms / (m^2 s)]
        n_steps_win = max(int(window_steps or self._avg_tally_steps or self.step_count or 1), 1)
        dt_win = float(n_steps_win) * cfg.dt_s
        sput_raw = self.d_sputter_grid.numpy().reshape(shape) * cfg.macro_weight
        # Local surface patch area at node (i, j): cylindrical ring 2*pi*r_i*dz (or 2*pi*r_i*dr)
        r_eff = np.maximum(self.stencil.r_m, 0.5 * cfg.dr_m)[:, None]
        patch_area = 2.0 * pi * r_eff * sqrt(cfg.dr_m * cfg.dz_m)
        sputter_flux_mo = sput_raw / (dt_win * patch_area)
        erosion_rate_mm_khr = sputter_flux_mo * MO_ATOMIC_VOLUME_M3 * MM_PER_M * SECONDS_PER_KHOUR

        theta_deg_bins = (np.arange(ANGLE_HIST_BINS, dtype=np.float64) + 0.5) * (
            ANGLE_HIST_MAX_DEG / float(ANGLE_HIST_BINS)
        )
        exit_angle_counts = self.d_angle_hist.numpy().copy()

        return GITOpticsSnapshot2D(
            r_mm=self.stencil.r_m * MM_PER_M,
            z_mm=self.stencil.z_m * MM_PER_M,
            phi_v=phi_v,
            e_r_vm=e_r_vm,
            e_z_vm=e_z_vm,
            n_i_fast_m3=n_i_fast,
            n_i_cex_m3=n_i_cex,
            n_e_m3=n_e,
            v_iz_kms=v_iz_kms,
            v_ir_kms=v_ir_kms,
            n_neutral_m3=self.n_neutral_host.copy(),
            electrode_mask=self.stencil.electrode_mask.copy(),
            sputter_flux_mo=sputter_flux_mo,
            erosion_rate_mm_khr=erosion_rate_mm_khr,
            theta_deg_bins=theta_deg_bins,
            exit_angle_counts=exit_angle_counts,
        )

    def _compute_summary(
        self,
        snap: GITOpticsSnapshot2D,
        window_steps: int,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        cfg = self.config
        dt_win = max(float(window_steps) * cfg.dt_s, 1.0e-30)
        q_macro = cfg.macro_weight * ELEMENTARY_CHARGE_C
        tal = self.d_tallies.numpy()

        # Currents (A -> mA / uA)
        n_exit_fast = float(tal[TALLY_BEAM_EXIT_FAST])
        n_exit_cex = float(tal[TALLY_BEAM_EXIT_CEX])
        i_beam_fast_a = n_exit_fast * q_macro / dt_win
        i_beam_cex_a = n_exit_cex * q_macro / dt_win
        i_beam_a = i_beam_fast_a + i_beam_cex_a
        i_screen_a = float(tal[TALLY_SCREEN_HITS]) * q_macro / dt_win

        n_bar_fast = float(tal[TALLY_ACCEL_BARREL_FAST])
        n_bar_cex = float(tal[TALLY_ACCEL_BARREL_CEX])
        n_dn_fast = float(tal[TALLY_ACCEL_DOWN_FAST])
        n_dn_cex = float(tal[TALLY_ACCEL_DOWN_CEX])
        n_up_fast = float(tal[TALLY_ACCEL_UP_FAST])
        n_up_cex = float(tal[TALLY_ACCEL_UP_CEX])

        i_acc_direct_a = (n_bar_fast + n_dn_fast + n_up_fast) * q_macro / dt_win
        i_acc_cex_a = (n_bar_cex + n_dn_cex + n_up_cex) * q_macro / dt_win
        i_acc_total_a = i_acc_direct_a + i_acc_cex_a
        i_acc_barrel_a = (n_bar_fast + n_bar_cex) * q_macro / dt_win
        i_acc_down_a = (n_dn_fast + n_dn_cex) * q_macro / dt_win
        i_acc_up_a = (n_up_fast + n_up_cex) * q_macro / dt_win

        i_beam_denom = max(i_beam_a, 1.0e-18)
        accel_imp_frac = i_acc_total_a / i_beam_denom
        direct_imp_frac = i_acc_direct_a / i_beam_denom
        i_entered = i_beam_a + i_screen_a + i_acc_total_a
        screen_trans = i_beam_a / max(i_entered, 1.0e-18)

        # Exit velocity & beamlet divergence half-angle theta_95
        if n_exit_fast > 0.0:
            exit_vz_m_s = float(tal[TALLY_BEAM_EXIT_VZ_SUM]) / n_exit_fast
            vperp_rms = sqrt(max(float(tal[TALLY_BEAM_EXIT_VPERP2_SUM]) / n_exit_fast, 0.0))
            theta_rms_deg = float(np.degrees(np.arctan2(vperp_rms, max(exit_vz_m_s, 1.0))))
        else:
            exit_vz_m_s = 0.0
            theta_rms_deg = 0.0

        hist = snap.exit_angle_counts
        hist_tot = float(np.sum(hist))
        if hist_tot > 0.0:
            cdf = np.cumsum(hist) / hist_tot
            idx_95 = int(np.searchsorted(cdf, 0.95))
            idx_95 = min(idx_95, ANGLE_HIST_BINS - 1)
            theta_95_deg = float(snap.theta_deg_bins[idx_95])
        else:
            theta_95_deg = 0.0

        # Molybdenum sputtering & erosion rates (mm/khr)
        mo_bar_atoms_s = float(tal[TALLY_MO_SPUTTER_BARREL]) * cfg.macro_weight / dt_win
        mo_dn_atoms_s = float(tal[TALLY_MO_SPUTTER_DOWN]) * cfg.macro_weight / dt_win
        mo_up_atoms_s = float(tal[TALLY_MO_SPUTTER_UP]) * cfg.macro_weight / dt_win
        mo_total_atoms_s = mo_bar_atoms_s + mo_dn_atoms_s + mo_up_atoms_s

        area_barrel = 2.0 * pi * cfg.r_accel_m * cfg.t_accel_m
        area_face = pi * (cfg.r_max_m**2 - cfg.r_accel_m**2)
        conv_mm_khr = MO_ATOMIC_VOLUME_M3 * MM_PER_M * SECONDS_PER_KHOUR

        barrel_erosion_mm_khr = (mo_bar_atoms_s / area_barrel) * conv_mm_khr
        down_erosion_mm_khr = (mo_dn_atoms_s / area_face) * conv_mm_khr
        up_erosion_mm_khr = (mo_up_atoms_s / area_face) * conv_mm_khr
        thruster_mo_loss_mg_khr = (
            mo_total_atoms_s * MO_ATOMIC_MASS_KG * 1.0e6 * SECONDS_PER_KHOUR * NSTAR_APERTURE_COUNT
        )

        # Mean impact energy on accel grid
        acc_imp_cnt = float(tal[TALLY_ACCEL_IMPACT_COUNT])
        mean_acc_impact_ev = (
            float(tal[TALLY_ACCEL_IMPACT_E_SUM]) / acc_imp_cnt if acc_imp_cnt > 0.0 else 0.0
        )

        # Child-Langmuir perveance & saddle potential
        cl = child_langmuir_reference(cfg)
        v_tot = cl["v_total_v"]
        perveance_a_v32 = i_beam_a / (v_tot**1.5)
        perveance_frac = (i_beam_a * 1.0e3) / max(cl["i_cl_ma"], 1.0e-12)
        sad = self._compute_saddle_and_meniscus(snap.phi_v)

        # CEX rates
        cex_gap = float(tal[TALLY_CEX_EVENTS_GAP])
        cex_plume = float(tal[TALLY_CEX_EVENTS_PLUME])
        cex_up = float(tal[TALLY_CEX_EVENTS_UPSTREAM])
        cex_total = cex_gap + cex_plume

        summary: dict[str, float] = {
            "i_beam_ma": i_beam_a * 1.0e3,
            "i_beam_fast_ma": i_beam_fast_a * 1.0e3,
            "i_beam_cex_ma": i_beam_cex_a * 1.0e3,
            "i_screen_ma": i_screen_a * 1.0e3,
            "screen_ion_transparency": screen_trans,
            "i_accel_total_ua": i_acc_total_a * 1.0e6,
            "i_accel_cex_ua": i_acc_cex_a * 1.0e6,
            "i_accel_direct_ua": i_acc_direct_a * 1.0e6,
            "i_accel_barrel_ua": i_acc_barrel_a * 1.0e6,
            "i_accel_downstream_ua": i_acc_down_a * 1.0e6,
            "i_accel_upstream_ua": i_acc_up_a * 1.0e6,
            "accel_impingement_fraction": accel_imp_frac,
            "accel_impingement_pct": accel_imp_frac * 100.0,
            "direct_impingement_fraction": direct_imp_frac,
            "direct_impingement_pct": direct_imp_frac * 100.0,
            "exit_v_iz_km_s": exit_vz_m_s * 1.0e-3,
            "ideal_v_beam_km_s": cl["ideal_v_beam_km_s"],
            "theta_95_deg": theta_95_deg,
            "theta_rms_deg": theta_rms_deg,
            "perveance_a_v32": perveance_a_v32,
            "perveance_np": perveance_a_v32 * 1.0e9,
            "child_langmuir_i_max_ma": cl["i_cl_ma"],
            "child_langmuir_perveance_np": cl["perveance_cl_np"],
            "perveance_fraction": perveance_frac,
            "phi_saddle_v": sad["phi_saddle_v"],
            "z_saddle_mm": sad["z_saddle_mm"],
            "backstreaming_margin_v": sad["backstreaming_margin_v"],
            "goebel_katz_backstreaming_limit_v": cl["goebel_katz_backstreaming_limit_v"],
            "meniscus_z_axis_mm": sad["meniscus_z_axis_mm"],
            "meniscus_z_edge_mm": sad["meniscus_z_edge_mm"],
            "meniscus_curvature_mm": sad["meniscus_curvature_mm"],
            "accel_barrel_erosion_mm_per_khr": barrel_erosion_mm_khr,
            "accel_downstream_erosion_mm_per_khr": down_erosion_mm_khr,
            "accel_upstream_erosion_mm_per_khr": up_erosion_mm_khr,
            "accel_total_mo_sputter_atoms_per_s": mo_total_atoms_s,
            "thruster_mo_mass_loss_mg_per_khr": thruster_mo_loss_mg_khr,
            "mean_accel_impact_energy_ev": mean_acc_impact_ev,
            "cex_events_gap_macro": cex_gap,
            "cex_events_plume_macro": cex_plume,
            "cex_events_upstream_macro": cex_up,
            "cex_events_optics_plume_macro": cex_total,
            "cex_rate_per_s": cex_total * cfg.macro_weight / dt_win,
            "peak_ni_fast_m3": float(np.max(snap.n_i_fast_m3)),
            "peak_ni_cex_m3": float(np.max(snap.n_i_cex_m3)),
            "peak_ez_mv_per_m": float(np.max(np.abs(snap.e_z_vm))) * 1.0e-6,
            "poisson_rel_residual_final": self.last_poisson_rel_res,
            "poisson_rel_residual_max": self.max_observed_poisson_rel_res,
        }

        ref = NSTAR_TH15_REF["operating_point_th15"]

        def _in_band(val: float, band: list[float]) -> bool:
            return float(band[0]) <= float(val) <= float(band[1])

        comparison: dict[str, Any] = {
            "beamlet_current_ma": {
                "open_cft": summary["i_beam_ma"],
                "nstar_th15_range": ref["nominal_beamlet_range_ma"],
                "within_ref_band": _in_band(summary["i_beam_ma"], ref["nominal_beamlet_range_ma"]),
            },
            "exit_v_iz_km_s": {
                "open_cft": summary["exit_v_iz_km_s"],
                "nstar_th15_ideal": ref["ideal_exhaust_speed_km_s"],
                "nstar_th15_range": ref["exhaust_speed_range_km_s"],
                "within_ref_band": _in_band(summary["exit_v_iz_km_s"], ref["exhaust_speed_range_km_s"]),
            },
            "theta_95_deg": {
                "open_cft": summary["theta_95_deg"],
                "nstar_th15_range": ref["theta_95_range_deg"],
                "within_ref_band": _in_band(summary["theta_95_deg"], ref["theta_95_range_deg"]),
            },
            "phi_saddle_v": {
                "open_cft": summary["phi_saddle_v"],
                "nstar_th15_range": ref["phi_saddle_range_v"],
                "electron_backstreaming_blocked": bool(summary["phi_saddle_v"] < 0.0),
                "within_ref_band": _in_band(summary["phi_saddle_v"], ref["phi_saddle_range_v"]),
            },
            "accel_impingement_fraction": {
                "open_cft": summary["accel_impingement_fraction"],
                "nstar_th15_range": ref["accel_impingement_fraction_range"],
                "within_ref_band": _in_band(
                    summary["accel_impingement_fraction"], ref["accel_impingement_fraction_range"]
                ),
            },
            "accel_barrel_erosion_mm_per_khr": {
                "open_cft": summary["accel_barrel_erosion_mm_per_khr"],
                "nstar_th15_ldt_center": ref["barrel_erosion_ldt_center_mm_per_khr"],
                "nstar_th15_range": ref["barrel_erosion_range_mm_per_khr"],
                "within_ref_band": _in_band(
                    summary["accel_barrel_erosion_mm_per_khr"],
                    ref["barrel_erosion_range_mm_per_khr"],
                ),
            },
        }
        return summary, comparison

    def run(
        self,
        total_steps: int,
        *,
        diag_interval: int | None = None,
        avg_start_step: int | None = None,
        progress_cb: Callable[[dict[str, float], float], None] | None = None,
    ) -> GITOpticsRunResult:
        """Run the NSTAR GIT ion optics simulation and collect steady-state diagnostics."""
        total_steps = _int_min("total_steps", total_steps, 1)
        if diag_interval is None:
            diag_interval = max(1, min(total_steps, max(total_steps // 20, 50)))
        else:
            diag_interval = _int_min("diag_interval", diag_interval, 1)
        if avg_start_step is None:
            avg_start_step = int(0.60 * total_steps)
        avg_start_step = max(0, min(avg_start_step, total_steps - 1))

        history: list[dict[str, float]] = []
        particle_counts: list[int] = []
        avg_reset_done = False

        t0 = time.perf_counter()
        done = 0
        while done < total_steps:
            # Stop cleanly at avg_start_step so steady-state tallies start exactly there
            next_stop = min(done + diag_interval, total_steps)
            if not avg_reset_done and done < avg_start_step < next_stop:
                next_stop = avg_start_step
            chunk = next_stop - done
            self.step(chunk, verify_residual=True)
            done = next_stop

            if not avg_reset_done and done >= avg_start_step:
                self.reset_steady_state_accumulators()
                avg_reset_done = True
                if done == avg_start_step and done < total_steps:
                    continue

            if avg_reset_done:
                self._avg_tally_steps = done - avg_start_step
                self._accumulate_steady_state_sample()

            n_live = self._count_live_particles()
            particle_counts.append(n_live)
            phi_live = self.d_phi.numpy().reshape(self.ni, self.nj)
            sad = self._compute_saddle_and_meniscus(phi_live)
            tal = self.d_tallies.numpy()
            win_steps = max(self._avg_tally_steps if avg_reset_done else done, 1)
            dt_w = float(win_steps) * self.config.dt_s
            q_m = self.config.macro_weight * ELEMENTARY_CHARGE_C
            i_b_ma = (tal[TALLY_BEAM_EXIT_FAST] + tal[TALLY_BEAM_EXIT_CEX]) * q_m / dt_w * 1.0e3
            i_a_ua = (
                (
                    tal[TALLY_ACCEL_BARREL_FAST]
                    + tal[TALLY_ACCEL_BARREL_CEX]
                    + tal[TALLY_ACCEL_DOWN_FAST]
                    + tal[TALLY_ACCEL_DOWN_CEX]
                    + tal[TALLY_ACCEL_UP_FAST]
                    + tal[TALLY_ACCEL_UP_CEX]
                )
                * q_m
                / dt_w
                * 1.0e6
            )
            n_ef = float(tal[TALLY_BEAM_EXIT_FAST])
            v_iz_kms = (
                float(tal[TALLY_BEAM_EXIT_VZ_SUM]) / n_ef * 1.0e-3 if n_ef > 0.0 else 0.0
            )
            rec: dict[str, float] = {
                "step": float(self.step_count),
                "time_us": float(self.step_count) * self.config.dt_s * 1.0e6,
                "live_particles": float(n_live),
                "i_beam_ma": float(i_b_ma),
                "i_accel_ua": float(i_a_ua),
                "exit_v_iz_km_s": float(v_iz_kms),
                "phi_saddle_v": float(sad["phi_saddle_v"]),
                "meniscus_z_axis_mm": float(sad["meniscus_z_axis_mm"]),
                "poisson_rel_res": float(self.last_poisson_rel_res),
            }
            history.append(rec)
            if progress_cb is not None:
                progress_cb(rec, time.perf_counter() - t0)

        wp.synchronize_device(self.device)
        elapsed_s = max(time.perf_counter() - t0, 1.0e-9)

        win_steps_final = max(self._avg_tally_steps if avg_reset_done else total_steps, 1)
        snap = self.extract_snapshot(window_steps=win_steps_final)
        summary, ref_cmp = self._compute_summary(snap, win_steps_final)

        mean_particles = float(np.mean(particle_counts)) if particle_counts else float(self._tail_host)
        steps_per_sec = float(total_steps) / elapsed_s
        psteps_per_sec = steps_per_sec * max(mean_particles, 1.0)
        ns_per_pstep = 1.0e9 / max(psteps_per_sec, 1.0e-30)

        return GITOpticsRunResult(
            config=self.config.to_dict(),
            device=self.device_name,
            total_steps=total_steps,
            duration_s=float(total_steps) * self.config.dt_s,
            elapsed_s=elapsed_s,
            steps_per_sec=steps_per_sec,
            mean_total_particles=mean_particles,
            ns_per_particle_step=ns_per_pstep,
            compactions=self._compactions,
            graph_captures=self._graph_captures,
            history=history,
            snapshot_2d=snap,
            summary=summary,
            reference_comparison=ref_cmp,
        )


def ceil_pow2_block(n: float, block: int) -> int:
    """Round ``n`` up to the nearest positive multiple of ``block``."""
    val = max(int(n), 1)
    return ((val + block - 1) // block) * block


__all__ = [
    "ANGLE_HIST_BINS",
    "CEX_MILLER_A_A2",
    "CEX_MILLER_B_A2",
    "ELECTRODE_ACCEL",
    "ELECTRODE_OPEN",
    "ELECTRODE_SCREEN",
    "FIXED_POINT_BITS",
    "FIXED_POINT_SCALE",
    "MO_ATOMIC_MASS_KG",
    "MO_ATOMIC_VOLUME_M3",
    "MO_DENSITY_KG_M3",
    "MO_SPUTTER_THRESHOLD_EV",
    "NSTAR_APERTURE_COUNT",
    "NSTAR_TH15_REF",
    "GITOpticsRunResult",
    "GITOpticsSnapshot2D",
    "NSTAROpticsConfig",
    "NSTAROpticsSolver",
    "build_clausing_neutral_density",
    "build_cylindrical_stencil",
    "build_nstar_electrode_mask",
    "cex_cross_section_m2",
    "child_langmuir_reference",
    "mo_sputter_yield",
]
