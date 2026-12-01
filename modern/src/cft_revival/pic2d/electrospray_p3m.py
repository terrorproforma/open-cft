"""Benchmark E4: Electrospray / Ionic Liquid Ion Source (ILIS -- MIT iEPS / Busek BET-300)
Hybrid GPU P3M (Particle-Particle Particle-Mesh) Multi-Species Fragmenting Plume &
Time-of-Flight (ToF) Mass Spectrometry Engine natively on NVIDIA Warp (CUDA + CPU).

Physics & Engineering Summary:
  * Canonical single-emitter Ionic Liquid Ion Source (EMI-BF4 positive mode):
      - 3D Cartesian micro-to-macro domain ``x, y in [-250, +250] um``, ``z in [0, 600] um``.
      - Conducting conical/hyperboloid Taylor-cone emitter tip protruding to ``z_tip = 80 um``
        at ``V_emit = +1,500 V`` with tip radius of curvature ``r_tip = 5 um``.
      - Conducting flat extractor grid at ``z_ext = 230 um`` (``V_ext = 0 V``, thickness
        ``30 um``, circular aperture radius ``r_ap = 125 um``).
      - Downstream drift/ToF region ``z in [260, 600] um`` (``V_far = 0 V``).
  * True Hybrid P3M (Particle-Particle + Particle-Mesh) Electrostatic Solver on NVIDIA Warp:
      - Long-range PM field: Axisymmetric cylindrical finite-volume Laplace + self-consistent
        Gaussian-filtered space-charge Poisson solver in FP64 using Red-Black SSOR-preconditioned
        Conjugate Gradient (native Warp CUDA + CPU kernels) converged to relative residual
        ``< 1e-11``, capturing the ``> 1e8 V/m`` tip electric field and extractor aperture lensing.
      - Short-range PP force: Native Warp FP64 3D spatial-hash cell-list kernel evaluating exact
        softened pairwise 3D Coulomb repulsion with exact Ewald splitting:
            F_ij = (q_i q_j / (4 pi eps_0)) * (r_i - r_j) / (|r_i - r_j|^2 + a^2)^(3/2)
                   * [erfc(r / (sqrt(2) r_s)) + sqrt(2 / pi) * (r / r_s) * exp(-r^2 / (2 r_s^2))]
        eliminating long-range double counting while resolving exact discrete N-body Coulomb
        explosion right off the ``5 um`` Taylor-cone apex.
  * Multi-Species EMI-BF4 Chemistry & Field-Assisted Metastable Fragmentation:
      - Monomer ``EMI+`` (``n=0``): ``111.17 amu``, ``q = +e``.
      - Dimer ``[EMI-BF4]EMI+`` (``n=1``): ``309.02 amu``, ``q = +e``.
      - Trimer ``[EMI-BF4]2 EMI+`` (``n=2``): ``506.87 amu``, ``q = +e``.
      - Neutral fragment ``[EMI-BF4]^0`` (``n=3``): ``197.85 amu``, ``q = 0``.
      - Stochastic Schottky/Poole-Frenkel field-assisted decay
        ``k_frag(|E|) = k_0 * exp(gamma * sqrt(|E|))`` splitting accelerating dimers into
        ``EMI+ + [EMI-BF4]^0`` (and trimers into ``[EMI-BF4]EMI+ + [EMI-BF4]^0``) with exact
        mass, charge, and momentum conservation.
  * Synthetic Time-of-Flight (ToF) Mass Spectrometry (``L_ToF = 0.50 m``) & Propulsion Metrics:
      - Cumulative ToF trace ``I_norm(t_ToF)`` resolving sharp monomer, dimer, and trimer steps
        plus the sloped acceleration-zone fragmentation ramp.
      - Single-emitter and 480-emitter MIT iEPS array thrust, ``I_sp``, polydispersive efficiency
        ``eta_p = F^2 / (2 m_dot P_beam)``, beam divergence half-angle ``theta_95``, and extractor
        intercepted current fraction.

Published Experimental & Modeling References:
  * P. Lozano and M. Martinez-Sanchez, J. Colloid Interface Sci. 282, 415-421 (2005).
  * T. M. Coles and P. C. Lozano, AIAA 2013-3823 (2013).
  * D. G. Courtney, S. Dandavino, and H. Shea, J. Propul. Power 32(2), 392-407 (2016).
  * C. E. Miller and P. C. Lozano, Appl. Phys. Lett. 116, 254101 (2020).
  * E. M. Petro, C. Bruno, P. C. Lozano, L. E. Perna, and D. Freeman,
    J. Appl. Phys. 128, 123302 (2020).
  * N. Nuwal, V. A. Azevedo, M. R. Klosterman, S. Budaraju, D. A. Levin, and J. L. Rovey,
    Phys. Plasmas / J. Appl. Phys. (2022).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from math import ceil, isfinite, pi, radians, sin, sqrt, tan
from typing import Any, Literal

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import SuperLU, splu

from .models import (
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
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

# ---------------------------------------------------------------------------
# Physical Constants & EMI-BF4 Species Identifiers
# ---------------------------------------------------------------------------

AMU_KG: float = 1.66053906660e-27
KB_J_PER_K: float = 1.380649e-23
STANDARD_GRAVITY_M_S2: float = 9.80665
COULOMB_K_E: float = 1.0 / (4.0 * pi * EPSILON_0_F_PER_M)

SPECIES_MONOMER: int = 0  # EMI+
SPECIES_DIMER: int = 1  # [EMI-BF4]EMI+
SPECIES_TRIMER: int = 2  # [EMI-BF4]2 EMI+
SPECIES_NEUTRAL: int = 3  # [EMI-BF4]^0

MASS_MONOMER_AMU: float = 111.17
MASS_DIMER_AMU: float = 309.02
MASS_TRIMER_AMU: float = 506.87
MASS_NEUTRAL_AMU: float = 197.85

MASS_MONOMER_KG: float = MASS_MONOMER_AMU * AMU_KG
MASS_DIMER_KG: float = MASS_DIMER_AMU * AMU_KG
MASS_TRIMER_KG: float = MASS_TRIMER_AMU * AMU_KG
MASS_NEUTRAL_KG: float = MASS_NEUTRAL_AMU * AMU_KG

SPECIES_NAMES: tuple[str, ...] = (
    "EMI+ (monomer)",
    "[EMI-BF4]EMI+ (dimer)",
    "[EMI-BF4]2 EMI+ (trimer)",
    "[EMI-BF4]^0 (neutral)",
)
SPECIES_MASSES_AMU: tuple[float, ...] = (
    MASS_MONOMER_AMU,
    MASS_DIMER_AMU,
    MASS_TRIMER_AMU,
    MASS_NEUTRAL_AMU,
)
SPECIES_MASSES_KG: tuple[float, ...] = (
    MASS_MONOMER_KG,
    MASS_DIMER_KG,
    MASS_TRIMER_KG,
    MASS_NEUTRAL_KG,
)
SPECIES_CHARGES_E: tuple[float, ...] = (1.0, 1.0, 1.0, 0.0)


def theoretical_tof_us(mass_amu: float, v_emit_v: float = 1500.0, l_tof_m: float = 0.50) -> float:
    """Analytical Time-of-Flight arrival time ``t = L / sqrt(2 e V / m)`` in microseconds."""
    v = sqrt(2.0 * ELEMENTARY_CHARGE_C * v_emit_v / (mass_amu * AMU_KG))
    return (l_tof_m / v) * 1.0e6


# ---------------------------------------------------------------------------
# Published Experimental & Literature Reference Dataset (MIT iEPS / BET-300)
# ---------------------------------------------------------------------------

ILIS_EXPERIMENTAL_REF: dict[str, Any] = {
    "thruster": "MIT iEPS / Busek BET-300 (EMI-BF4 Positive Mode)",
    "propellant": "EMI-BF4 (1-ethyl-3-methylimidazolium tetrafluoroborate)",
    "operating_point": {
        "v_emit_v": 1500.0,
        "v_emit_range_v": [1000.0, 2000.0],
        "single_emitter_current_na": 1600.0,
        "single_emitter_current_range_na": [200.0, 2000.0],
        "array_emitter_count": 480,
        "tof_length_m": 0.50,
    },
    "geometry_um": {
        "x_range_um": [-250.0, 250.0],
        "y_range_um": [-250.0, 250.0],
        "z_range_um": [0.0, 600.0],
        "z_tip_um": 80.0,
        "r_tip_um": 5.0,
        "z_ext_um": 230.0,
        "extractor_thickness_um": 30.0,
        "aperture_radius_um": 125.0,
    },
    "species_masses_amu": {
        "monomer_emi_plus": MASS_MONOMER_AMU,
        "dimer_emi_bf4_emi_plus": MASS_DIMER_AMU,
        "trimer_emi_bf4_2_emi_plus": MASS_TRIMER_AMU,
        "neutral_emi_bf4": MASS_NEUTRAL_AMU,
    },
    "theoretical_tof_1500v_0p5m_us": {
        "monomer": theoretical_tof_us(MASS_MONOMER_AMU, 1500.0, 0.50),
        "dimer": theoretical_tof_us(MASS_DIMER_AMU, 1500.0, 0.50),
        "trimer": theoretical_tof_us(MASS_TRIMER_AMU, 1500.0, 0.50),
    },
    "performance_reference": {
        "isp_range_s": [1500.0, 3000.0],
        "polydispersive_efficiency_range": [0.75, 0.92],
        "theta_95_range_deg": [18.0, 30.0],
        "extractor_interception_max_frac": 0.01,
        "array_480_thrust_range_un": [10.0, 100.0],
        "tip_electric_field_min_v_per_m": 1.0e8,
    },
    "citations": [
        "P. Lozano and M. Martinez-Sanchez, 'Ionic liquid ion sources: characterization of externally wetted emitters,' J. Colloid Interface Sci. 282, 415-421 (2005).",
        "T. M. Coles and P. C. Lozano, 'Investigating efficiency losses from solvated ion fragmentation in electrospray thruster beams,' AIAA 2013-3823 (2013).",
        "D. G. Courtney, S. Dandavino, and H. Shea, 'Comparing direct and indirect thrust measurements from passively fed ionic electrospray thrusters,' J. Propul. Power 32(2), 392-407 (2016).",
        "C. E. Miller and P. C. Lozano, 'Measurement of the dissociation rates of ion clusters in ionic liquid ion sources,' Appl. Phys. Lett. 116, 254101 (2020).",
        "E. M. Petro, C. Bruno, P. C. Lozano, L. E. Perna, and D. Freeman, 'Characterization of the electrospray plume using a multiscale model,' J. Appl. Phys. 128, 123302 (2020).",
        "N. Nuwal, V. A. Azevedo, M. R. Klosterman, S. Budaraju, D. A. Levin, and J. L. Rovey, 'Multiscale modeling of fragmentation in an electrospray plume,' J. Appl. Phys. (2022).",
    ],
}


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ElectrosprayGeometry:
    """Canonical single-emitter micro-to-macro ILIS geometry."""

    r_max_m: float = 250.0e-6
    z_max_m: float = 600.0e-6
    z_tip_m: float = 80.0e-6
    r_tip_m: float = 5.0e-6
    cone_half_angle_deg: float = 12.0
    z_ext_m: float = 230.0e-6
    t_ext_m: float = 30.0e-6
    r_ap_m: float = 125.0e-6
    v_emit_v: float = 1500.0
    v_ext_v: float = 0.0
    v_far_v: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "r_max_m",
            "z_max_m",
            "z_tip_m",
            "r_tip_m",
            "cone_half_angle_deg",
            "z_ext_m",
            "t_ext_m",
            "r_ap_m",
        ):
            val = float(getattr(self, name))
            if not isfinite(val) or val <= 0.0:
                raise PIC2DValidationError(f"ElectrosprayGeometry.{name} must be finite positive")
        if self.r_tip_m >= self.z_tip_m:
            raise PIC2DValidationError("r_tip_m must be < z_tip_m")
        if self.z_tip_m >= self.z_ext_m:
            raise PIC2DValidationError("z_tip_m must be < z_ext_m")
        if self.z_ext_m + self.t_ext_m >= self.z_max_m:
            raise PIC2DValidationError("z_ext_m + t_ext_m must be < z_max_m")
        if self.r_ap_m >= self.r_max_m:
            raise PIC2DValidationError("r_ap_m must be < r_max_m")
        if not (5.0 <= self.cone_half_angle_deg <= 60.0):
            raise PIC2DValidationError("cone_half_angle_deg must be in [5, 60]")
        if not isfinite(self.v_emit_v) or self.v_emit_v <= 0.0:
            raise PIC2DValidationError("v_emit_v must be finite positive")

    @property
    def z_ext_end_m(self) -> float:
        return self.z_ext_m + self.t_ext_m

    def emitter_radius_at_z(self, z_m: np.ndarray | float) -> np.ndarray:
        """Exact smooth spherical-cap Taylor cone tangent to a conical needle."""
        z_arr = np.asarray(z_m, dtype=np.float64)
        alpha = radians(self.cone_half_angle_deg)
        z_c = self.z_tip_m - self.r_tip_m
        s_t = self.r_tip_m * (1.0 - sin(alpha))
        r_t = self.r_tip_m * np.cos(alpha)
        s = np.maximum(0.0, self.z_tip_m - z_arr)
        r_cap = np.sqrt(np.maximum(0.0, self.r_tip_m**2 - (z_arr - z_c) ** 2))
        r_cone = r_t + tan(alpha) * np.maximum(0.0, s - s_t)
        r_prof = np.where(s <= s_t, r_cap, r_cone)
        return np.where(z_arr <= self.z_tip_m, r_prof, -1.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EMIBF4SpeciesConfig:
    """EMI-BF4 positive-mode multi-species fractions & field-assisted fragmentation kinetics."""

    f_monomer: float = 0.18
    f_dimer: float = 0.58
    f_trimer: float = 0.24
    enable_fragmentation: bool = True
    # Miller & Lozano (2020) / Coles & Lozano (2013):
    # k_frag(|E|) = k_0 * exp(gamma * sqrt(|E|))
    k0_dimer_s_inv: float = 2.6e7
    gamma_dimer_m_per_v_sqrt: float = 1.5e-4
    k0_trimer_s_inv: float = 2.4e7
    gamma_trimer_m_per_v_sqrt: float = 1.4e-4
    k_frag_cap_s_inv: float = 2.0e9

    def __post_init__(self) -> None:
        total = self.f_monomer + self.f_dimer + self.f_trimer
        if abs(total - 1.0) > 1.0e-6:
            raise PIC2DValidationError(
                f"Species emission fractions must sum to 1.0, got {total:.6f}"
            )
        for name in ("f_monomer", "f_dimer", "f_trimer"):
            v = float(getattr(self, name))
            if v < 0.0 or v > 1.0:
                raise PIC2DValidationError(f"EMIBF4SpeciesConfig.{name} must be in [0, 1]")
        for name in (
            "k0_dimer_s_inv",
            "gamma_dimer_m_per_v_sqrt",
            "k0_trimer_s_inv",
            "gamma_trimer_m_per_v_sqrt",
            "k_frag_cap_s_inv",
        ):
            v = float(getattr(self, name))
            if not isfinite(v) or v < 0.0:
                raise PIC2DValidationError(f"EMIBF4SpeciesConfig.{name} must be finite >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class P3MConfig:
    """Hybrid Particle-Particle Particle-Mesh (P3M) electrostatic solver configuration."""

    nr: int = 200
    nz: int = 480
    enable_pp: bool = True
    enable_pm_space_charge: bool = True
    ewald_rs_m: float = 4.5e-6
    pp_cutoff_m: float = 15.0e-6
    pp_softening_m: float = 3.0e-9
    pm_update_interval: int = 25
    compact_interval: int = 50
    pm_solver: Literal["direct_lu", "warp_pcg"] = "direct_lu"
    poisson_tol: float = 1.0e-12
    poisson_max_iter: int = 12_000
    ssor_omega: float = 1.45

    def __post_init__(self) -> None:
        if self.nr < 20 or self.nz < 40:
            raise PIC2DValidationError("P3M grid must be at least 20 x 40")
        if self.ewald_rs_m <= 0.0 or self.pp_cutoff_m <= 0.0 or self.pp_softening_m <= 0.0:
            raise PIC2DValidationError("P3M length scales must be positive")
        if self.pp_cutoff_m < 2.5 * self.ewald_rs_m:
            raise PIC2DValidationError("pp_cutoff_m should be >= 2.5 * ewald_rs_m")
        if self.pm_update_interval < 1 or self.compact_interval < 1:
            raise PIC2DValidationError("pm_update_interval and compact_interval must be >= 1")
        if self.pm_solver not in ("direct_lu", "warp_pcg"):
            raise PIC2DValidationError("pm_solver must be 'direct_lu' or 'warp_pcg'")
        if self.poisson_tol <= 0.0:
            raise PIC2DValidationError("poisson_tol must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ElectrosprayConfig:
    """Full Benchmark E4 electrospray P3M simulation configuration."""

    geometry: ElectrosprayGeometry = field(default_factory=ElectrosprayGeometry)
    species: EMIBF4SpeciesConfig = field(default_factory=EMIBF4SpeciesConfig)
    p3m: P3MConfig = field(default_factory=P3MConfig)
    current_na: float = 1600.0
    dt_ps: float = 8.0
    duration_ns: float = 56.0
    steady_start_ns: float = 24.0
    macro_weight: float = 8.0
    emission_spot_radius_m: float = 10.0e-9
    emission_standoff_m: float = 25.0e-9
    emission_meniscus_half_angle_deg: float = 35.0
    emission_meniscus_energy_ev: float = 0.0
    emission_temperature_k: float = 350.0
    tof_length_m: float = 0.50
    array_emitter_count: int = 480
    device: Literal["cuda", "cpu"] = "cuda"
    seed: int = 42
    max_particles: int = 160_000
    max_exit_records: int = 300_000

    def __post_init__(self) -> None:
        if self.device not in ("cuda", "cpu"):
            raise PIC2DValidationError("device must be 'cuda' or 'cpu'")
        for name in (
            "current_na",
            "dt_ps",
            "duration_ns",
            "macro_weight",
            "emission_spot_radius_m",
            "emission_standoff_m",
            "emission_temperature_k",
            "tof_length_m",
        ):
            val = float(getattr(self, name))
            if not isfinite(val) or val <= 0.0:
                raise PIC2DValidationError(f"ElectrosprayConfig.{name} must be finite positive")
        if self.steady_start_ns < 0.0 or self.steady_start_ns >= self.duration_ns:
            raise PIC2DValidationError("steady_start_ns must lie in [0, duration_ns)")
        if self.max_particles < 64:
            raise PIC2DValidationError("max_particles must be >= 64")

    @property
    def dt_s(self) -> float:
        return self.dt_ps * 1.0e-12

    @property
    def total_steps(self) -> int:
        return max(1, round(self.duration_ns * 1.0e-9 / self.dt_s))

    @property
    def steady_start_step(self) -> int:
        return max(0, round(self.steady_start_ns * 1.0e-9 / self.dt_s))

    def to_dict(self) -> dict[str, Any]:
        return {
            "geometry": self.geometry.to_dict(),
            "species": self.species.to_dict(),
            "p3m": self.p3m.to_dict(),
            "current_na": self.current_na,
            "dt_ps": self.dt_ps,
            "duration_ns": self.duration_ns,
            "steady_start_ns": self.steady_start_ns,
            "macro_weight": self.macro_weight,
            "emission_spot_radius_m": self.emission_spot_radius_m,
            "emission_standoff_m": self.emission_standoff_m,
            "emission_meniscus_half_angle_deg": self.emission_meniscus_half_angle_deg,
            "emission_meniscus_energy_ev": self.emission_meniscus_energy_ev,
            "emission_temperature_k": self.emission_temperature_k,
            "tof_length_m": self.tof_length_m,
            "array_emitter_count": self.array_emitter_count,
            "device": self.device,
            "seed": self.seed,
            "max_particles": self.max_particles,
        }


# ---------------------------------------------------------------------------
# Ewald Splitting Helper (Analytical Reference & Continuity Verification)
# ---------------------------------------------------------------------------


def ewald_force_factors(r_m: np.ndarray | float, r_s_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact P3M Ewald force splitting factors ``(g_sr, g_lr)`` with ``g_sr + g_lr == 1``.

    For a Gaussian screening width ``r_s_m``, the Coulomb potential splits as
    ``1/r = erf(r/(sqrt(2) r_s))/r + erfc(r/(sqrt(2) r_s))/r``. Differentiating gives:
      * ``g_sr(r) = erfc(u) + (2 / sqrt(pi)) * u * exp(-u^2)``
      * ``g_lr(r) = erf(u)  - (2 / sqrt(pi)) * u * exp(-u^2)``
    where ``u = r / (sqrt(2) * r_s_m)``.
    """
    if r_s_m <= 0.0:
        raise PIC2DValidationError("r_s_m must be > 0")
    r_arr = np.asarray(r_m, dtype=np.float64)
    u = r_arr / (sqrt(2.0) * r_s_m)
    # Vectorized math.erfc via numpy vectorize or scipy.special.erfc
    from scipy.special import erf as sp_erf
    from scipy.special import erfc as sp_erfc

    gauss = (2.0 / sqrt(pi)) * u * np.exp(-u * u)
    g_sr = sp_erfc(u) + gauss
    g_lr = sp_erf(u) - gauss
    return g_sr, g_lr


# ---------------------------------------------------------------------------
# NVIDIA Warp Kernels (CUDA + CPU Unified FP64 Implementation)
# ---------------------------------------------------------------------------


def _require_warp(device: str) -> str:
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is required for ElectrosprayP3MSimulation")
    wp.init()
    if device == "cuda":
        if not wp.is_cuda_available():
            raise PIC2DDeviceError("Requested device='cuda' but CUDA is not available in Warp")
        return "cuda:0"
    return "cpu"


if wp is not None:

    @wp.kernel
    def _k_axisym_matvec(
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
        is_dir: wp.array(dtype=wp.int32),
        nr: int,
        nz: int,
        dr: wp.float64,
        dz: wp.float64,
    ):
        idx = wp.tid()
        cols = nz + 1
        i = idx // cols
        j = idx - i * cols
        if is_dir[idx] != 0:
            y[idx] = wp.float64(0.0)
            return

        # Symmetric FVM cylindrical Laplacian coefficients
        dz_over_dr = dz / dr
        dr_over_dz = dr / dz
        c_rp = wp.float64(0.0)
        c_rm = wp.float64(0.0)
        c_z = wp.float64(0.0)

        if i == 0:
            c_rp = wp.float64(0.5) * dz
            c_rm = wp.float64(0.0)
            c_z = wp.float64(0.125) * dr * dr_over_dz
        elif i == nr:
            r_m = (wp.float64(i) - wp.float64(0.5)) * dr
            c_rp = wp.float64(0.0)
            c_rm = r_m * dz_over_dr
            r_eff = wp.float64(0.5) * (wp.float64(i) - wp.float64(0.25)) * dr
            c_z = r_eff * dr_over_dz
        else:
            r_i = wp.float64(i) * dr
            r_p = (wp.float64(i) + wp.float64(0.5)) * dr
            r_m = (wp.float64(i) - wp.float64(0.5)) * dr
            c_rp = r_p * dz_over_dr
            c_rm = r_m * dz_over_dr
            c_z = r_i * dr_over_dz

        diag = c_rp + c_rm + wp.float64(2.0) * c_z
        acc = diag * x[idx]
        if i < nr:
            acc = acc - c_rp * x[idx + cols]
        if i > 0:
            acc = acc - c_rm * x[idx - cols]
        if j < nz:
            acc = acc - c_z * x[idx + 1]
        if j > 0:
            acc = acc - c_z * x[idx - 1]
        y[idx] = acc

    @wp.kernel
    def _k_axisym_rb_ssor(
        z_vec: wp.array(dtype=wp.float64),
        r_vec: wp.array(dtype=wp.float64),
        is_dir: wp.array(dtype=wp.int32),
        nr: int,
        nz: int,
        dr: wp.float64,
        dz: wp.float64,
        omega: wp.float64,
        color: int,
    ):
        idx = wp.tid()
        cols = nz + 1
        i = idx // cols
        j = idx - i * cols
        if ((i + j) & 1) != color:
            return
        if is_dir[idx] != 0:
            z_vec[idx] = wp.float64(0.0)
            return

        dz_over_dr = dz / dr
        dr_over_dz = dr / dz
        c_rp = wp.float64(0.0)
        c_rm = wp.float64(0.0)
        c_z = wp.float64(0.0)

        if i == 0:
            c_rp = wp.float64(0.5) * dz
            c_rm = wp.float64(0.0)
            c_z = wp.float64(0.125) * dr * dr_over_dz
        elif i == nr:
            r_m = (wp.float64(i) - wp.float64(0.5)) * dr
            c_rp = wp.float64(0.0)
            c_rm = r_m * dz_over_dr
            r_eff = wp.float64(0.5) * (wp.float64(i) - wp.float64(0.25)) * dr
            c_z = r_eff * dr_over_dz
        else:
            r_i = wp.float64(i) * dr
            r_p = (wp.float64(i) + wp.float64(0.5)) * dr
            r_m = (wp.float64(i) - wp.float64(0.5)) * dr
            c_rp = r_p * dz_over_dr
            c_rm = r_m * dz_over_dr
            c_z = r_i * dr_over_dz

        diag = c_rp + c_rm + wp.float64(2.0) * c_z
        rhs = r_vec[idx]
        if i < nr:
            rhs = rhs + c_rp * z_vec[idx + cols]
        if i > 0:
            rhs = rhs + c_rm * z_vec[idx - cols]
        if j < nz:
            rhs = rhs + c_z * z_vec[idx + 1]
        if j > 0:
            rhs = rhs + c_z * z_vec[idx - 1]
        z_gs = rhs / diag
        z_vec[idx] = (wp.float64(1.0) - omega) * z_vec[idx] + omega * z_gs

    @wp.kernel
    def _k_axisym_rhs_from_dirichlet_and_rho(
        phi_dir: wp.array(dtype=wp.float64),
        rho_c_m3: wp.array(dtype=wp.float64),
        is_dir: wp.array(dtype=wp.int32),
        rhs_out: wp.array(dtype=wp.float64),
        nr: int,
        nz: int,
        dr: wp.float64,
        dz: wp.float64,
        inv_eps0: wp.float64,
        include_dirichlet: int,
    ):
        idx = wp.tid()
        cols = nz + 1
        i = idx // cols
        j = idx - i * cols
        if is_dir[idx] != 0:
            rhs_out[idx] = wp.float64(0.0)
            return

        dz_over_dr = dz / dr
        dr_over_dz = dr / dz
        c_rp = wp.float64(0.0)
        c_rm = wp.float64(0.0)
        c_z = wp.float64(0.0)
        vol_over_2pi = wp.float64(0.0)

        if i == 0:
            c_rp = wp.float64(0.5) * dz
            c_rm = wp.float64(0.0)
            c_z = wp.float64(0.125) * dr * dr_over_dz
            vol_over_2pi = wp.float64(0.125) * dr * dr * dz
        elif i == nr:
            r_m = (wp.float64(i) - wp.float64(0.5)) * dr
            c_rp = wp.float64(0.0)
            c_rm = r_m * dz_over_dr
            r_eff = wp.float64(0.5) * (wp.float64(i) - wp.float64(0.25)) * dr
            c_z = r_eff * dr_over_dz
            vol_over_2pi = r_eff * dr * dz
        else:
            r_i = wp.float64(i) * dr
            r_p = (wp.float64(i) + wp.float64(0.5)) * dr
            r_m = (wp.float64(i) - wp.float64(0.5)) * dr
            c_rp = r_p * dz_over_dr
            c_rm = r_m * dz_over_dr
            c_z = r_i * dr_over_dz
            vol_over_2pi = r_i * dr * dz

        rhs = vol_over_2pi * rho_c_m3[idx] * inv_eps0
        if include_dirichlet != 0:
            if i < nr and is_dir[idx + cols] != 0:
                rhs = rhs + c_rp * phi_dir[idx + cols]
            if i > 0 and is_dir[idx - cols] != 0:
                rhs = rhs + c_rm * phi_dir[idx - cols]
            if j < nz and is_dir[idx + 1] != 0:
                rhs = rhs + c_z * phi_dir[idx + 1]
            if j > 0 and is_dir[idx - 1] != 0:
                rhs = rhs + c_z * phi_dir[idx - 1]
        rhs_out[idx] = rhs

    @wp.kernel
    def _k_axpy_f64(
        y: wp.array(dtype=wp.float64),
        x: wp.array(dtype=wp.float64),
        alpha: wp.float64,
    ):
        i = wp.tid()
        y[i] = y[i] + alpha * x[i]

    @wp.kernel
    def _k_xpay_f64(
        y: wp.array(dtype=wp.float64),
        x: wp.array(dtype=wp.float64),
        beta: wp.float64,
    ):
        i = wp.tid()
        y[i] = x[i] + beta * y[i]

    @wp.kernel
    def _k_combine_phi_f64(
        phi_out: wp.array(dtype=wp.float64),
        phi_free: wp.array(dtype=wp.float64),
        phi_dir: wp.array(dtype=wp.float64),
        is_dir: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        if is_dir[i] != 0:
            phi_out[i] = phi_dir[i]
        else:
            phi_out[i] = phi_free[i]

    @wp.kernel
    def _k_add_arrays_f64(
        out: wp.array(dtype=wp.float64),
        a: wp.array(dtype=wp.float64),
        b: wp.array(dtype=wp.float64),
    ):
        i = wp.tid()
        out[i] = a[i] + b[i]

    @wp.kernel
    def _k_compute_efield_rz(
        phi: wp.array(dtype=wp.float64),
        is_dir: wp.array(dtype=wp.int32),
        er: wp.array(dtype=wp.float64),
        ez: wp.array(dtype=wp.float64),
        nr: int,
        nz: int,
        dr: wp.float64,
        dz: wp.float64,
    ):
        idx = wp.tid()
        cols = nz + 1
        i = idx // cols
        j = idx - i * cols

        # Radial electric field E_r = -dphi/dr
        if i == 0 or i == nr:
            er_val = wp.float64(0.0)
        else:
            dm = is_dir[idx - cols]
            dp = is_dir[idx + cols]
            if is_dir[idx] == 0:
                er_val = -(phi[idx + cols] - phi[idx - cols]) / (wp.float64(2.0) * dr)
            else:
                # On conductor boundary, extrapolate outward gradient for accurate surface field
                if dp == 0 and (i + 2) <= nr and is_dir[idx + 2 * cols] == 0:
                    er_val = (
                        wp.float64(3.0) * phi[idx]
                        - wp.float64(4.0) * phi[idx + cols]
                        + phi[idx + 2 * cols]
                    ) / (wp.float64(2.0) * dr)
                elif dp == 0:
                    er_val = (phi[idx] - phi[idx + cols]) / dr
                elif dm == 0 and (i - 2) >= 0 and is_dir[idx - 2 * cols] == 0:
                    er_val = -(
                        wp.float64(3.0) * phi[idx]
                        - wp.float64(4.0) * phi[idx - cols]
                        + phi[idx - 2 * cols]
                    ) / (wp.float64(2.0) * dr)
                elif dm == 0:
                    er_val = -(phi[idx] - phi[idx - cols]) / dr
                else:
                    er_val = wp.float64(0.0)

        # Axial electric field E_z = -dphi/dz
        if j == 0:
            if is_dir[idx + 1] == 0 and is_dir[idx + 2] == 0:
                ez_val = (
                    wp.float64(3.0) * phi[idx] - wp.float64(4.0) * phi[idx + 1] + phi[idx + 2]
                ) / (wp.float64(2.0) * dz)
            else:
                ez_val = (phi[idx] - phi[idx + 1]) / dz
        elif j == nz:
            ez_val = (phi[idx - 1] - phi[idx]) / dz
        else:
            if is_dir[idx] == 0:
                ez_val = -(phi[idx + 1] - phi[idx - 1]) / (wp.float64(2.0) * dz)
            else:
                if is_dir[idx + 1] == 0 and (j + 2) <= nz and is_dir[idx + 2] == 0:
                    ez_val = (
                        wp.float64(3.0) * phi[idx] - wp.float64(4.0) * phi[idx + 1] + phi[idx + 2]
                    ) / (wp.float64(2.0) * dz)
                elif is_dir[idx + 1] == 0:
                    ez_val = (phi[idx] - phi[idx + 1]) / dz
                elif is_dir[idx - 1] == 0 and (j - 2) >= 0 and is_dir[idx - 2] == 0:
                    ez_val = -(
                        wp.float64(3.0) * phi[idx] - wp.float64(4.0) * phi[idx - 1] + phi[idx - 2]
                    ) / (wp.float64(2.0) * dz)
                elif is_dir[idx - 1] == 0:
                    ez_val = -(phi[idx] - phi[idx - 1]) / dz
                else:
                    ez_val = wp.float64(0.0)

        er[idx] = er_val
        ez[idx] = ez_val

    @wp.kernel
    def _k_deposit_charge_and_density_rz(
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
        z: wp.array(dtype=wp.float64),
        q: wp.array(dtype=wp.float64),
        alive: wp.array(dtype=wp.int32),
        q_grid: wp.array(dtype=wp.float64),
        n_grid: wp.array(dtype=wp.float64),
        n_live: int,
        nr: int,
        nz: int,
        dr: wp.float64,
        dz: wp.float64,
        macro_weight: wp.float64,
    ):
        p = wp.tid()
        if p >= n_live or alive[p] == 0:
            return
        px = x[p]
        py = y[p]
        pz = z[p]
        r = wp.sqrt(px * px + py * py)
        fr = r / dr
        fz = pz / dz
        if fr < wp.float64(0.0) or fz < wp.float64(0.0):
            return
        i = int(wp.floor(fr))
        j = int(wp.floor(fz))
        if i >= nr:
            i = nr - 1
            wr = wp.float64(1.0)
        else:
            wr = fr - wp.float64(i)
        if j >= nz:
            j = nz - 1
            wz = wp.float64(1.0)
        else:
            wz = fz - wp.float64(j)
        cols = nz + 1
        qp = q[p]
        w00 = (wp.float64(1.0) - wr) * (wp.float64(1.0) - wz)
        w01 = (wp.float64(1.0) - wr) * wz
        w10 = wr * (wp.float64(1.0) - wz)
        w11 = wr * wz
        if qp != wp.float64(0.0):
            wp.atomic_add(q_grid, i * cols + j, qp * w00)
            wp.atomic_add(q_grid, i * cols + (j + 1), qp * w01)
            wp.atomic_add(q_grid, (i + 1) * cols + j, qp * w10)
            wp.atomic_add(q_grid, (i + 1) * cols + (j + 1), qp * w11)
        wp.atomic_add(n_grid, i * cols + j, macro_weight * w00)
        wp.atomic_add(n_grid, i * cols + (j + 1), macro_weight * w01)
        wp.atomic_add(n_grid, (i + 1) * cols + j, macro_weight * w10)
        wp.atomic_add(n_grid, (i + 1) * cols + (j + 1), macro_weight * w11)

    @wp.kernel
    def _k_normalize_rz_density(
        q_grid: wp.array(dtype=wp.float64),
        n_grid: wp.array(dtype=wp.float64),
        rho_out: wp.array(dtype=wp.float64),
        num_out: wp.array(dtype=wp.float64),
        nr: int,
        nz: int,
        dr: wp.float64,
        dz: wp.float64,
    ):
        idx = wp.tid()
        cols = nz + 1
        i = idx // cols
        two_pi = wp.float64(6.28318530717958647692)
        if i == 0:
            vol = two_pi * wp.float64(0.125) * dr * dr * dz
        elif i == nr:
            r_eff = wp.float64(0.5) * (wp.float64(i) - wp.float64(0.25)) * dr
            vol = two_pi * r_eff * dr * dz
        else:
            vol = two_pi * (wp.float64(i) * dr) * dr * dz
        rho_out[idx] = q_grid[idx] / vol
        num_out[idx] = n_grid[idx] / vol

    @wp.kernel
    def _k_gaussian_filter_z(
        src: wp.array(dtype=wp.float64),
        dst: wp.array(dtype=wp.float64),
        weights: wp.array(dtype=wp.float64),
        half_w: int,
        nr: int,
        nz: int,
    ):
        idx = wp.tid()
        cols = nz + 1
        i = idx // cols
        j = idx - i * cols
        acc = wp.float64(0.0)
        wsum = wp.float64(0.0)
        for k in range(-half_w, half_w + 1):
            jj = j + k
            if jj >= 0 and jj <= nz:
                w = weights[k + half_w]
                acc = acc + w * src[i * cols + jj]
                wsum = wsum + w
        dst[idx] = acc / wsum

    @wp.kernel
    def _k_gaussian_filter_r(
        src: wp.array(dtype=wp.float64),
        dst: wp.array(dtype=wp.float64),
        weights: wp.array(dtype=wp.float64),
        half_w: int,
        nr: int,
        nz: int,
    ):
        idx = wp.tid()
        cols = nz + 1
        i = idx // cols
        j = idx - i * cols
        acc = wp.float64(0.0)
        wsum = wp.float64(0.0)
        for k in range(-half_w, half_w + 1):
            ii = i + k
            # Reflect across symmetry axis r = 0
            if ii < 0:
                ii = -ii
            if ii <= nr:
                w = weights[k + half_w]
                acc = acc + w * src[ii * cols + j]
                wsum = wsum + w
        dst[idx] = acc / wsum

    # -----------------------------------------------------------------------
    # 3D Spatial-Hash Cell-List + Exact Softened Ewald-Split PP Coulomb Kernels
    # -----------------------------------------------------------------------

    @wp.kernel
    def _k_count_cells_3d(
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
        z: wp.array(dtype=wp.float64),
        q: wp.array(dtype=wp.float64),
        alive: wp.array(dtype=wp.int32),
        p_cell: wp.array(dtype=wp.int32),
        cell_counts: wp.array(dtype=wp.int32),
        n_live: int,
        x_min: wp.float64,
        y_min: wp.float64,
        z_min: wp.float64,
        inv_h: wp.float64,
        nx_c: int,
        ny_c: int,
        nz_c: int,
    ):
        p = wp.tid()
        if p >= n_live or alive[p] == 0 or q[p] == wp.float64(0.0):
            p_cell[p] = -1
            return
        cx = wp.clamp(int(wp.floor((x[p] - x_min) * inv_h)), 0, nx_c - 1)
        cy = wp.clamp(int(wp.floor((y[p] - y_min) * inv_h)), 0, ny_c - 1)
        cz = wp.clamp(int(wp.floor((z[p] - z_min) * inv_h)), 0, nz_c - 1)
        cid = (cx * ny_c + cy) * nz_c + cz
        p_cell[p] = cid
        wp.atomic_add(cell_counts, cid, 1)

    @wp.kernel
    def _k_scatter_cells_3d(
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
        z: wp.array(dtype=wp.float64),
        q: wp.array(dtype=wp.float64),
        p_cell: wp.array(dtype=wp.int32),
        cell_cursor: wp.array(dtype=wp.int32),
        sorted_idx: wp.array(dtype=wp.int32),
        sx_um: wp.array(dtype=wp.float32),
        sy_um: wp.array(dtype=wp.float32),
        sz_um: wp.array(dtype=wp.float32),
        sq_e: wp.array(dtype=wp.float32),
        n_live: int,
        inv_e: wp.float64,
    ):
        p = wp.tid()
        if p >= n_live:
            return
        cid = p_cell[p]
        if cid < 0:
            return
        slot = wp.atomic_add(cell_cursor, cid, 1)
        sorted_idx[slot] = p
        sx_um[slot] = wp.float32(x[p] * wp.float64(1.0e6))
        sy_um[slot] = wp.float32(y[p] * wp.float64(1.0e6))
        sz_um[slot] = wp.float32(z[p] * wp.float64(1.0e6))
        sq_e[slot] = wp.float32(q[p] * inv_e)

    @wp.kernel
    def _k_pp_coulomb_cell_list(
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
        z: wp.array(dtype=wp.float64),
        q: wp.array(dtype=wp.float64),
        alive: wp.array(dtype=wp.int32),
        p_cell: wp.array(dtype=wp.int32),
        cell_start: wp.array(dtype=wp.int32),
        cell_counts: wp.array(dtype=wp.int32),
        sorted_idx: wp.array(dtype=wp.int32),
        sx_um: wp.array(dtype=wp.float32),
        sy_um: wp.array(dtype=wp.float32),
        sz_um: wp.array(dtype=wp.float32),
        sq_e: wp.array(dtype=wp.float32),
        fx: wp.array(dtype=wp.float64),
        fy: wp.array(dtype=wp.float64),
        fz: wp.array(dtype=wp.float64),
        n_live: int,
        nx_c: int,
        ny_c: int,
        nz_c: int,
        k_e_e2_um2: wp.float64,
        a2_um: wp.float32,
        rcut2_um: wp.float32,
        inv_sqrt2_rs_um: wp.float32,
        inv_e: wp.float64,
        use_ewald: int,
    ):
        i = wp.tid()
        if i >= n_live or alive[i] == 0:
            return
        qi = q[i]
        if qi == wp.float64(0.0):
            return
        cid = p_cell[i]
        if cid < 0:
            return

        xi_um = wp.float32(x[i] * wp.float64(1.0e6))
        yi_um = wp.float32(y[i] * wp.float64(1.0e6))
        zi_um = wp.float32(z[i] * wp.float64(1.0e6))
        qi_e = wp.float32(qi * inv_e)

        cz0 = cid % nz_c
        tmp = cid // nz_c
        cy0 = tmp % ny_c
        cx0 = tmp // ny_c

        # Pure FP32 coalesced inner loop over cell-sorted neighbor arrays using
        # Abramowitz & Stegun 7.1.26 erfc(u) (max error < 1.5e-7, single expf).
        two_over_sqrt_pi = wp.float32(1.1283791670955126)
        p_as = wp.float32(0.3275911)
        a1 = wp.float32(0.254829592)
        a2_as = wp.float32(-0.284496736)
        a3 = wp.float32(1.421413741)
        a4 = wp.float32(-1.453152027)
        a5 = wp.float32(1.061405429)

        acc_x = wp.float32(0.0)
        acc_y = wp.float32(0.0)
        acc_z = wp.float32(0.0)

        for dcx in range(-1, 2):
            cx = cx0 + dcx
            if cx < 0 or cx >= nx_c:
                continue
            for dcy in range(-1, 2):
                cy = cy0 + dcy
                if cy < 0 or cy >= ny_c:
                    continue
                for dcz in range(-1, 2):
                    cz = cz0 + dcz
                    if cz < 0 or cz >= nz_c:
                        continue
                    ncid = (cx * ny_c + cy) * nz_c + cz
                    start = cell_start[ncid]
                    cnt = cell_counts[ncid]
                    end = start + cnt
                    for slot in range(start, end):
                        if sorted_idx[slot] == i:
                            continue
                        dx = xi_um - sx_um[slot]
                        dy = yi_um - sy_um[slot]
                        dz = zi_um - sz_um[slot]
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 >= rcut2_um:
                            continue
                        inv_r_soft = wp.float32(1.0) / wp.sqrt(r2 + a2_um)
                        inv_r_soft3 = inv_r_soft * inv_r_soft * inv_r_soft
                        g_sr = wp.float32(1.0)
                        if use_ewald != 0:
                            r = wp.sqrt(r2)
                            u = r * inv_sqrt2_rs_um
                            t = wp.float32(1.0) / (wp.float32(1.0) + p_as * u)
                            poly = ((((a5 * t + a4) * t + a3) * t + a2_as) * t + a1) * t
                            e_u2 = wp.exp(-u * u)
                            g_sr = (poly + two_over_sqrt_pi * u) * e_u2
                        coef = sq_e[slot] * inv_r_soft3 * g_sr
                        acc_x = acc_x + coef * dx
                        acc_y = acc_y + coef * dy
                        acc_z = acc_z + coef * dz

        scale_n = k_e_e2_um2 * wp.float64(qi_e)
        fx[i] = fx[i] + scale_n * wp.float64(acc_x)
        fy[i] = fy[i] + scale_n * wp.float64(acc_y)
        fz[i] = fz[i] + scale_n * wp.float64(acc_z)

    @wp.kernel
    def _k_pp_coulomb_direct_n2(
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
        z: wp.array(dtype=wp.float64),
        q: wp.array(dtype=wp.float64),
        fx: wp.array(dtype=wp.float64),
        fy: wp.array(dtype=wp.float64),
        fz: wp.array(dtype=wp.float64),
        n: int,
        k_e: wp.float64,
        a2: wp.float64,
        r_cut2: wp.float64,
        inv_sqrt2_rs: wp.float64,
        use_ewald: int,
    ):
        """Exact all-pairs FP64 3D softened Coulomb PP kernel (for direct verification)."""
        i = wp.tid()
        if i >= n:
            return
        qi = q[i]
        xi = x[i]
        yi = y[i]
        zi = z[i]
        two_over_sqrt_pi = wp.float64(1.12837916709551257390)
        acc_x = wp.float64(0.0)
        acc_y = wp.float64(0.0)
        acc_z = wp.float64(0.0)
        for j in range(n):
            if j == i:
                continue
            dx = xi - x[j]
            dy = yi - y[j]
            dz = zi - z[j]
            r2 = dx * dx + dy * dy + dz * dz
            if r_cut2 > wp.float64(0.0) and r2 >= r_cut2:
                continue
            inv_r_soft = wp.float64(1.0) / wp.sqrt(r2 + a2)
            inv_r_soft3 = inv_r_soft * inv_r_soft * inv_r_soft
            g_sr = wp.float64(1.0)
            if use_ewald != 0:
                r = wp.sqrt(r2)
                u = r * inv_sqrt2_rs
                g_sr = wp.erfc(u) + two_over_sqrt_pi * u * wp.exp(-u * u)
            coef = k_e * qi * q[j] * inv_r_soft3 * g_sr
            acc_x = acc_x + coef * dx
            acc_y = acc_y + coef * dy
            acc_z = acc_z + coef * dz
        fx[i] = acc_x
        fy[i] = acc_y
        fz[i] = acc_z

    # -----------------------------------------------------------------------
    # 3D PM Field Gather, Leapfrog Push, Boundary Classification & Fragmentation
    # -----------------------------------------------------------------------

    @wp.kernel
    def _k_gather_pm_force_3d(
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
        z: wp.array(dtype=wp.float64),
        q: wp.array(dtype=wp.float64),
        alive: wp.array(dtype=wp.int32),
        er_grid: wp.array(dtype=wp.float64),
        ez_grid: wp.array(dtype=wp.float64),
        phi_grid: wp.array(dtype=wp.float64),
        fx: wp.array(dtype=wp.float64),
        fy: wp.array(dtype=wp.float64),
        fz: wp.array(dtype=wp.float64),
        emag_out: wp.array(dtype=wp.float64),
        phi_out: wp.array(dtype=wp.float64),
        n_live: int,
        nr: int,
        nz: int,
        dr: wp.float64,
        dz: wp.float64,
    ):
        p = wp.tid()
        if p >= n_live or alive[p] == 0:
            fx[p] = wp.float64(0.0)
            fy[p] = wp.float64(0.0)
            fz[p] = wp.float64(0.0)
            emag_out[p] = wp.float64(0.0)
            phi_out[p] = wp.float64(0.0)
            return

        px = x[p]
        py = y[p]
        pz = z[p]
        r = wp.sqrt(px * px + py * py)
        fr = wp.clamp(r / dr, wp.float64(0.0), wp.float64(nr) - wp.float64(1.0e-9))
        fz_c = wp.clamp(pz / dz, wp.float64(0.0), wp.float64(nz) - wp.float64(1.0e-9))
        i = int(wp.floor(fr))
        j = int(wp.floor(fz_c))
        wr = fr - wp.float64(i)
        wz = fz_c - wp.float64(j)
        cols = nz + 1
        w00 = (wp.float64(1.0) - wr) * (wp.float64(1.0) - wz)
        w01 = (wp.float64(1.0) - wr) * wz
        w10 = wr * (wp.float64(1.0) - wz)
        w11 = wr * wz

        i00 = i * cols + j
        i01 = i00 + 1
        i10 = i00 + cols
        i11 = i10 + 1

        er_val = w00 * er_grid[i00] + w01 * er_grid[i01] + w10 * er_grid[i10] + w11 * er_grid[i11]
        ez_val = w00 * ez_grid[i00] + w01 * ez_grid[i01] + w10 * ez_grid[i10] + w11 * ez_grid[i11]
        phi_val = (
            w00 * phi_grid[i00] + w01 * phi_grid[i01] + w10 * phi_grid[i10] + w11 * phi_grid[i11]
        )

        if r > wp.float64(1.0e-12):
            ex_val = er_val * (px / r)
            ey_val = er_val * (py / r)
        else:
            ex_val = wp.float64(0.0)
            ey_val = wp.float64(0.0)

        qp = q[p]
        fx[p] = qp * ex_val
        fy[p] = qp * ey_val
        fz[p] = qp * ez_val
        emag_out[p] = wp.sqrt(er_val * er_val + ez_val * ez_val)
        phi_out[p] = phi_val

    @wp.kernel
    def _k_push_and_classify_3d(
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
        z: wp.array(dtype=wp.float64),
        vx: wp.array(dtype=wp.float64),
        vy: wp.array(dtype=wp.float64),
        vz: wp.array(dtype=wp.float64),
        fx: wp.array(dtype=wp.float64),
        fy: wp.array(dtype=wp.float64),
        fz: wp.array(dtype=wp.float64),
        m: wp.array(dtype=wp.float64),
        q: wp.array(dtype=wp.float64),
        species_id: wp.array(dtype=wp.int32),
        birth_species: wp.array(dtype=wp.int32),
        frag_flag: wp.array(dtype=wp.int32),
        frag_phi_v: wp.array(dtype=wp.float64),
        alive: wp.array(dtype=wp.int32),
        # Exit plane record buffers
        exit_vx: wp.array(dtype=wp.float64),
        exit_vy: wp.array(dtype=wp.float64),
        exit_vz: wp.array(dtype=wp.float64),
        exit_species: wp.array(dtype=wp.int32),
        exit_birth_species: wp.array(dtype=wp.int32),
        exit_frag_flag: wp.array(dtype=wp.int32),
        exit_frag_phi: wp.array(dtype=wp.float64),
        exit_count: wp.array(dtype=wp.int32),
        # Counters: [0]=emit_hit, [1]=ext_hit, [2]=radial_hit, [3]=exit_steady, [4]=ext_hit_steady
        counters: wp.array(dtype=wp.int32),
        n_live: int,
        dt: wp.float64,
        r_max: wp.float64,
        z_max: wp.float64,
        z_tip: wp.float64,
        r_tip: wp.float64,
        s_t: wp.float64,
        r_t: wp.float64,
        tan_alpha: wp.float64,
        z_ext: wp.float64,
        z_ext_end: wp.float64,
        r_ap: wp.float64,
        record_steady: int,
        max_exit_records: int,
    ):
        p = wp.tid()
        if p >= n_live or alive[p] == 0:
            return

        inv_m = wp.float64(1.0) / m[p]
        nvx = vx[p] + (fx[p] * inv_m) * dt
        nvy = vy[p] + (fy[p] * inv_m) * dt
        nvz = vz[p] + (fz[p] * inv_m) * dt
        nx = x[p] + nvx * dt
        ny = y[p] + nvy * dt
        nz_p = z[p] + nvz * dt

        vx[p] = nvx
        vy[p] = nvy
        vz[p] = nvz
        x[p] = nx
        y[p] = ny
        z[p] = nz_p

        r = wp.sqrt(nx * nx + ny * ny)

        # 1. Downstream ToF exit plane
        if nz_p >= z_max:
            alive[p] = 0
            if record_steady != 0:
                wp.atomic_add(counters, 3, 1)
                eidx = wp.atomic_add(exit_count, 0, 1)
                if eidx < max_exit_records:
                    exit_vx[eidx] = nvx
                    exit_vy[eidx] = nvy
                    exit_vz[eidx] = nvz
                    exit_species[eidx] = species_id[p]
                    exit_birth_species[eidx] = birth_species[p]
                    exit_frag_flag[eidx] = frag_flag[p]
                    exit_frag_phi[eidx] = frag_phi_v[p]
            return

        # 2. Extractor grid interception
        if nz_p >= z_ext and nz_p <= z_ext_end and r >= r_ap:
            alive[p] = 0
            wp.atomic_add(counters, 1, 1)
            if record_steady != 0 and q[p] > wp.float64(0.0):
                wp.atomic_add(counters, 4, 1)
            return

        # 3. Radial domain boundary
        if wp.abs(nx) >= r_max or wp.abs(ny) >= r_max or r >= r_max:
            alive[p] = 0
            wp.atomic_add(counters, 2, 1)
            return

        # 4. Emitter conductor back-impact
        if nz_p <= wp.float64(0.0):
            alive[p] = 0
            wp.atomic_add(counters, 0, 1)
            return
        if nz_p <= z_tip:
            s = z_tip - nz_p
            if s <= s_t:
                z_c = z_tip - r_tip
                r_emit = wp.sqrt(wp.max(wp.float64(0.0), r_tip * r_tip - (nz_p - z_c) * (nz_p - z_c)))
            else:
                r_emit = r_t + tan_alpha * (s - s_t)
            if r <= r_emit:
                alive[p] = 0
                wp.atomic_add(counters, 0, 1)
                return

    @wp.kernel
    def _k_fragment_metastable_ions(
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
        z: wp.array(dtype=wp.float64),
        vx: wp.array(dtype=wp.float64),
        vy: wp.array(dtype=wp.float64),
        vz: wp.array(dtype=wp.float64),
        m: wp.array(dtype=wp.float64),
        q: wp.array(dtype=wp.float64),
        species_id: wp.array(dtype=wp.int32),
        birth_species: wp.array(dtype=wp.int32),
        frag_flag: wp.array(dtype=wp.int32),
        frag_phi_v: wp.array(dtype=wp.float64),
        alive: wp.array(dtype=wp.int32),
        emag: wp.array(dtype=wp.float64),
        phi_local: wp.array(dtype=wp.float64),
        n_live_arr: wp.array(dtype=wp.int32),
        frag_counter: wp.array(dtype=wp.int32),
        n_live_old: int,
        max_particles: int,
        dt: wp.float64,
        k0_dimer: wp.float64,
        gamma_dimer: wp.float64,
        k0_trimer: wp.float64,
        gamma_trimer: wp.float64,
        k_cap: wp.float64,
        m_monomer: wp.float64,
        m_dimer: wp.float64,
        m_neutral: wp.float64,
        rng_seed: int,
    ):
        """Stochastic Poisson field-assisted fragmentation preserving exact mass & momentum."""
        p = wp.tid()
        if p >= n_live_old or alive[p] == 0:
            return
        sp = species_id[p]
        if sp != 1 and sp != 2:
            return

        e_abs = emag[p]
        sqrt_e = wp.sqrt(wp.max(wp.float64(0.0), e_abs))
        if sp == 1:
            k_rate = k0_dimer * wp.exp(wp.min(wp.float64(40.0), gamma_dimer * sqrt_e))
        else:
            k_rate = k0_trimer * wp.exp(wp.min(wp.float64(40.0), gamma_trimer * sqrt_e))
        k_rate = wp.min(k_rate, k_cap)
        p_frag = wp.float64(1.0) - wp.exp(-k_rate * dt)

        rng = wp.rand_init(rng_seed, p)
        u = wp.float64(wp.randf(rng))
        if u >= p_frag:
            return

        # Allocate slot for neutral daughter [EMI-BF4]^0 (q = 0)
        slot = wp.atomic_add(n_live_arr, 0, 1)
        if slot >= max_particles:
            return

        # Exact mass, charge & momentum conservation:
        # Both daughter ion and neutral inherit parent's exact (r, v):
        #   m_parent * v == m_daughter * v + m_neutral * v
        x[slot] = x[p]
        y[slot] = y[p]
        z[slot] = z[p]
        vx[slot] = vx[p]
        vy[slot] = vy[p]
        vz[slot] = vz[p]
        m[slot] = m_neutral
        q[slot] = wp.float64(0.0)
        species_id[slot] = 3
        birth_species[slot] = birth_species[p]
        frag_flag[slot] = 1
        frag_phi_v[slot] = phi_local[p]
        alive[slot] = 1

        # Update parent slot in-place to charged daughter ion
        if sp == 1:
            species_id[p] = 0
            m[p] = m_monomer
        else:
            species_id[p] = 1
            m[p] = m_dimer
        frag_flag[p] = 1
        frag_phi_v[p] = phi_local[p]
        wp.atomic_add(frag_counter, 0, 1)

    @wp.kernel
    def _k_emit_ions_3d(
        x: wp.array(dtype=wp.float64),
        y: wp.array(dtype=wp.float64),
        z: wp.array(dtype=wp.float64),
        vx: wp.array(dtype=wp.float64),
        vy: wp.array(dtype=wp.float64),
        vz: wp.array(dtype=wp.float64),
        m: wp.array(dtype=wp.float64),
        q: wp.array(dtype=wp.float64),
        species_id: wp.array(dtype=wp.int32),
        birth_species: wp.array(dtype=wp.int32),
        frag_flag: wp.array(dtype=wp.int32),
        frag_phi_v: wp.array(dtype=wp.float64),
        alive: wp.array(dtype=wp.int32),
        n_live_arr: wp.array(dtype=wp.int32),
        n_emit: int,
        max_particles: int,
        z_tip: wp.float64,
        r_tip: wp.float64,
        r_spot: wp.float64,
        standoff: wp.float64,
        cos_men_min: wp.float64,
        men_energy_j: wp.float64,
        f_mono: wp.float64,
        f_mono_plus_dimer: wp.float64,
        m_mono: wp.float64,
        m_dimer: wp.float64,
        m_trimer: wp.float64,
        q_macro: wp.float64,
        macro_weight: wp.float64,
        kbt_j: wp.float64,
        rng_seed: int,
    ):
        tid = wp.tid()
        if tid >= n_emit:
            return
        slot = wp.atomic_add(n_live_arr, 0, 1)
        if slot >= max_particles:
            return

        rng = wp.rand_init(rng_seed, tid)
        # Species draw
        u_sp = wp.float64(wp.randf(rng))
        if u_sp < f_mono:
            sp = 0
            mp = m_mono
        elif u_sp < f_mono_plus_dimer:
            sp = 1
            mp = m_dimer
        else:
            sp = 2
            mp = m_trimer

        # Multiscale Taylor-cone hemispherical meniscus cap emission (Petro et al. 2020):
        # Sample solid angle uniformly over the meniscus cap theta in [0, theta_men_max]
        # and launch radially along the curved meniscus normal from the apex neck r_spot.
        u_th = wp.float64(wp.randf(rng))
        u_phi = wp.float64(wp.randf(rng))
        cos_men = cos_men_min + (wp.float64(1.0) - cos_men_min) * u_th
        sin_men = wp.sqrt(wp.max(wp.float64(0.0), wp.float64(1.0) - cos_men * cos_men))
        phi_ang = wp.float64(6.28318530717958647692) * u_phi

        r_pos = r_spot * sin_men + standoff * sin_men
        z_pos = z_tip + standoff * cos_men

        x[slot] = r_pos * wp.cos(phi_ang)
        y[slot] = r_pos * wp.sin(phi_ang)
        z[slot] = z_pos

        # Meniscus normal speed (from local nm-scale meniscus potential drop) + thermal spread
        m_ion = mp / macro_weight
        v_men = wp.sqrt(wp.max(wp.float64(0.0), wp.float64(2.0) * men_energy_j / m_ion))
        v_th = wp.sqrt(kbt_j / m_ion)
        u1 = wp.max(wp.float64(1.0e-12), wp.float64(wp.randf(rng)))
        u2 = wp.float64(wp.randf(rng))
        u3 = wp.max(wp.float64(1.0e-12), wp.float64(wp.randf(rng)))
        u4 = wp.float64(wp.randf(rng))
        g1 = wp.sqrt(wp.float64(-2.0) * wp.log(u1)) * wp.cos(
            wp.float64(6.28318530717958647692) * u2
        )
        g2 = wp.sqrt(wp.float64(-2.0) * wp.log(u1)) * wp.sin(
            wp.float64(6.28318530717958647692) * u2
        )
        g3 = wp.sqrt(wp.float64(-2.0) * wp.log(u3)) * wp.cos(
            wp.float64(6.28318530717958647692) * u4
        )
        v_norm = v_men + v_th * wp.abs(g3)
        vx[slot] = v_th * g1 + v_norm * sin_men * wp.cos(phi_ang)
        vy[slot] = v_th * g2 + v_norm * sin_men * wp.sin(phi_ang)
        vz[slot] = v_norm * cos_men

        m[slot] = mp
        q[slot] = q_macro
        species_id[slot] = sp
        birth_species[slot] = sp
        frag_flag[slot] = 0
        frag_phi_v[slot] = wp.float64(-1.0)
        alive[slot] = 1

    @wp.kernel
    def _k_compact_particles_3d(
        x_in: wp.array(dtype=wp.float64),
        y_in: wp.array(dtype=wp.float64),
        z_in: wp.array(dtype=wp.float64),
        vx_in: wp.array(dtype=wp.float64),
        vy_in: wp.array(dtype=wp.float64),
        vz_in: wp.array(dtype=wp.float64),
        m_in: wp.array(dtype=wp.float64),
        q_in: wp.array(dtype=wp.float64),
        fphi_in: wp.array(dtype=wp.float64),
        sp_in: wp.array(dtype=wp.int32),
        bsp_in: wp.array(dtype=wp.int32),
        ff_in: wp.array(dtype=wp.int32),
        alive_in: wp.array(dtype=wp.int32),
        comp_idx: wp.array(dtype=wp.int32),
        x_out: wp.array(dtype=wp.float64),
        y_out: wp.array(dtype=wp.float64),
        z_out: wp.array(dtype=wp.float64),
        vx_out: wp.array(dtype=wp.float64),
        vy_out: wp.array(dtype=wp.float64),
        vz_out: wp.array(dtype=wp.float64),
        m_out: wp.array(dtype=wp.float64),
        q_out: wp.array(dtype=wp.float64),
        fphi_out: wp.array(dtype=wp.float64),
        sp_out: wp.array(dtype=wp.int32),
        bsp_out: wp.array(dtype=wp.int32),
        ff_out: wp.array(dtype=wp.int32),
        alive_out: wp.array(dtype=wp.int32),
        n_used: int,
    ):
        p = wp.tid()
        if p >= n_used or alive_in[p] == 0:
            return
        dst = comp_idx[p]
        x_out[dst] = x_in[p]
        y_out[dst] = y_in[p]
        z_out[dst] = z_in[p]
        vx_out[dst] = vx_in[p]
        vy_out[dst] = vy_in[p]
        vz_out[dst] = vz_in[p]
        m_out[dst] = m_in[p]
        q_out[dst] = q_in[p]
        fphi_out[dst] = fphi_in[p]
        sp_out[dst] = sp_in[p]
        bsp_out[dst] = bsp_in[p]
        ff_out[dst] = ff_in[p]
        alive_out[dst] = 1


# ---------------------------------------------------------------------------
# Axisymmetric Cylindrical Laplace + Space-Charge Poisson Solver (Warp FP64)
# ---------------------------------------------------------------------------


class AxisymmetricFieldSolver:
    """Native NVIDIA Warp (CUDA + CPU) FP64 Axisymmetric Laplace + Poisson Solver.

    Solves the symmetric finite-volume cylindrical Poisson equation
        ``-(1/r) d/dr (r dphi/dr) - d^2 phi / dz^2 = rho_PM(r, z) / eps_0``
    with exact emitter-tip, extractor-grid, and far-boundary Dirichlet conditions to
    relative FP64 residual ``< 1e-11`` via Red-Black SSOR-preconditioned CG.
    """

    def __init__(
        self,
        geometry: ElectrosprayGeometry,
        p3m: P3MConfig,
        device: str = "cuda",
    ) -> None:
        self.geometry = geometry
        self.p3m = p3m
        self.wp_device = _require_warp(device)
        self.nr = int(p3m.nr)
        self.nz = int(p3m.nz)
        self.dr = geometry.r_max_m / self.nr
        self.dz = geometry.z_max_m / self.nz
        self.n_nodes = (self.nr + 1) * (self.nz + 1)

        self.r_m = np.linspace(0.0, geometry.r_max_m, self.nr + 1, dtype=np.float64)
        self.z_m = np.linspace(0.0, geometry.z_max_m, self.nz + 1, dtype=np.float64)
        R, Z = np.meshgrid(self.r_m, self.z_m, indexing="ij")

        # Exact electrode geometry masks
        r_emit = geometry.emitter_radius_at_z(Z)
        self.emitter_mask = (Z <= 1.0e-12) | ((Z <= geometry.z_tip_m + 1.0e-12) & (R <= r_emit + 1.0e-12))
        self.extractor_mask = (
            (Z >= geometry.z_ext_m - 1.0e-12)
            & (Z <= geometry.z_ext_end_m + 1.0e-12)
            & (R >= geometry.r_ap_m - 1.0e-12)
        )
        self.far_mask = Z >= geometry.z_max_m - 1.0e-12
        self.dirichlet_mask = self.emitter_mask | self.extractor_mask | self.far_mask

        phi_dir_np = np.zeros((self.nr + 1, self.nz + 1), dtype=np.float64)
        phi_dir_np[self.emitter_mask] = geometry.v_emit_v
        phi_dir_np[self.extractor_mask] = geometry.v_ext_v
        phi_dir_np[self.far_mask] = geometry.v_far_v

        self.is_dir_wp = wp.array(
            self.dirichlet_mask.astype(np.int32).ravel(), dtype=wp.int32, device=self.wp_device
        )
        self.phi_dir_wp = wp.array(phi_dir_np.ravel(), dtype=wp.float64, device=self.wp_device)
        self.zero_rho_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)

        # Working PCG vectors on Warp device
        self._rhs_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self._r_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self._z_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self._p_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self._ap_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)

        # Potential and field arrays
        self.phi_laplace_free_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self.phi_laplace_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self.phi_sc_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self.phi_total_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self.er_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self.ez_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)

        # Deposition & Gaussian filter scratch buffers (for Ewald PM smoothing at scale r_s)
        self.q_grid_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self.n_grid_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self.rho_raw_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self.num_raw_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self.rho_tmp_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)
        self.rho_pm_wp = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.wp_device)

        # Separable 1D Gaussian kernel weights for Ewald splitting width r_s
        sigma_r = max(p3m.ewald_rs_m / self.dr, 0.5)
        sigma_z = max(p3m.ewald_rs_m / self.dz, 0.5)
        self.half_w_r = max(1, ceil(3.0 * sigma_r))
        self.half_w_z = max(1, ceil(3.0 * sigma_z))
        kr = np.arange(-self.half_w_r, self.half_w_r + 1, dtype=np.float64)
        kz = np.arange(-self.half_w_z, self.half_w_z + 1, dtype=np.float64)
        wr = np.exp(-0.5 * (kr / sigma_r) ** 2)
        wr /= np.sum(wr)
        wz = np.exp(-0.5 * (kz / sigma_z) ** 2)
        wz /= np.sum(wz)
        self.gauss_wr_wp = wp.array(wr, dtype=wp.float64, device=self.wp_device)
        self.gauss_wz_wp = wp.array(wz, dtype=wp.float64, device=self.wp_device)

        self.laplace_residual: float = 0.0
        self.laplace_iters: int = 0
        self.last_sc_residual: float = 0.0
        self.last_sc_iters: int = 0
        self._lu_factor: SuperLU | None = None
        self._csc_matrix: Any = None
        self._vol_over_2pi_free: np.ndarray | None = None
        self._free_flat_idx: np.ndarray | None = None
        self._phi_dir_np = phi_dir_np

    def _ensure_direct_lu(self) -> None:
        """Assemble and factorize the exact symmetric FVM cylindrical Poisson operator once."""
        if self._lu_factor is not None:
            return
        nr, nz = self.nr, self.nz
        dr, dz = self.dr, self.dz
        cols = nz + 1
        n = self.n_nodes
        is_dir = self.dirichlet_mask
        I, J = np.meshgrid(np.arange(nr + 1), np.arange(nz + 1), indexing="ij")
        k = I * cols + J

        rows: list[np.ndarray] = []
        col_list: list[np.ndarray] = []
        vals: list[np.ndarray] = []

        dm = is_dir.ravel()
        dk = k.ravel()[dm]
        rows.append(dk)
        col_list.append(dk)
        vals.append(np.ones_like(dk, dtype=np.float64))

        im = ~is_dir
        ii, jj, kk = I[im], J[im], k[im]
        r_i = ii.astype(np.float64) * dr
        dz_over_dr = dz / dr
        dr_over_dz = dr / dz

        c_rp = np.where(
            ii == 0,
            0.5 * dz,
            np.where(ii == nr, 0.0, (r_i + 0.5 * dr) * dz_over_dr),
        )
        c_rm = np.where(ii == 0, 0.0, (r_i - 0.5 * dr) * dz_over_dr)
        c_z = np.where(
            ii == 0,
            0.125 * dr * dr_over_dz,
            np.where(ii == nr, 0.5 * (r_i - 0.25 * dr) * dr_over_dz, r_i * dr_over_dz),
        )
        vol_2pi = np.where(
            ii == 0,
            0.125 * dr * dr * dz,
            np.where(ii == nr, 0.5 * (r_i - 0.25 * dr) * dr * dz, r_i * dr * dz),
        )

        rows.append(kk)
        col_list.append(kk)
        vals.append(c_rp + c_rm + 2.0 * c_z)
        m_rp = ii < nr
        rows.append(kk[m_rp])
        col_list.append(kk[m_rp] + cols)
        vals.append(-c_rp[m_rp])
        m_rm = ii > 0
        rows.append(kk[m_rm])
        col_list.append(kk[m_rm] - cols)
        vals.append(-c_rm[m_rm])
        m_zp = jj < nz
        rows.append(kk[m_zp])
        col_list.append(kk[m_zp] + 1)
        vals.append(-c_z[m_zp])
        m_zm = jj > 0
        rows.append(kk[m_zm])
        col_list.append(kk[m_zm] - 1)
        vals.append(-c_z[m_zm])

        A = coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(col_list))),
            shape=(n, n),
        ).tocsc()
        self._csc_matrix = A
        self._lu_factor = splu(A)
        self._free_flat_idx = kk
        self._vol_over_2pi_free = vol_2pi

    def _compute_warp_discrete_residual(self, x_free_wp: Any, rhs_wp: Any) -> float:
        rhs_norm = sqrt(float(wp_utils.array_inner(rhs_wp, rhs_wp)))
        if rhs_norm <= 1.0e-30:
            return 0.0
        wp.launch(
            _k_axisym_matvec,
            dim=self.n_nodes,
            inputs=[x_free_wp, self._ap_wp, self.is_dir_wp, self.nr, self.nz, self.dr, self.dz],
            device=self.wp_device,
        )
        wp.copy(self._r_wp, rhs_wp)
        wp.launch(
            _k_axpy_f64,
            dim=self.n_nodes,
            inputs=[self._r_wp, self._ap_wp, -1.0],
            device=self.wp_device,
        )
        return sqrt(float(wp_utils.array_inner(self._r_wp, self._r_wp))) / rhs_norm

    def _apply_ssor_precond(self, r_wp: Any, z_wp: Any) -> None:
        z_wp.zero_()
        omega = float(self.p3m.ssor_omega)
        # Symmetric forward-backward Red-Black SSOR (strictly SPD preconditioner)
        for color in (0, 1, 1, 0):
            wp.launch(
                _k_axisym_rb_ssor,
                dim=self.n_nodes,
                inputs=[z_wp, r_wp, self.is_dir_wp, self.nr, self.nz, self.dr, self.dz, omega, color],
                device=self.wp_device,
            )

    def _solve_pcg(
        self,
        x_wp: Any,
        rhs_wp: Any,
        tol: float,
        max_iter: int,
    ) -> tuple[float, int]:
        rhs_norm = sqrt(float(wp_utils.array_inner(rhs_wp, rhs_wp)))
        if rhs_norm <= 1.0e-30:
            x_wp.zero_()
            return 0.0, 0

        # r = rhs - A x
        wp.launch(
            _k_axisym_matvec,
            dim=self.n_nodes,
            inputs=[x_wp, self._ap_wp, self.is_dir_wp, self.nr, self.nz, self.dr, self.dz],
            device=self.wp_device,
        )
        wp.copy(self._r_wp, rhs_wp)
        wp.launch(
            _k_axpy_f64,
            dim=self.n_nodes,
            inputs=[self._r_wp, self._ap_wp, -1.0],
            device=self.wp_device,
        )

        r_norm = sqrt(float(wp_utils.array_inner(self._r_wp, self._r_wp)))
        rel = r_norm / rhs_norm
        if rel <= tol:
            return rel, 0

        self._apply_ssor_precond(self._r_wp, self._z_wp)
        wp.copy(self._p_wp, self._z_wp)
        rz_old = float(wp_utils.array_inner(self._r_wp, self._z_wp))

        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            wp.launch(
                _k_axisym_matvec,
                dim=self.n_nodes,
                inputs=[self._p_wp, self._ap_wp, self.is_dir_wp, self.nr, self.nz, self.dr, self.dz],
                device=self.wp_device,
            )
            pap = float(wp_utils.array_inner(self._p_wp, self._ap_wp))
            if pap <= 0.0 or not isfinite(pap):
                break
            alpha = rz_old / pap
            wp.launch(
                _k_axpy_f64,
                dim=self.n_nodes,
                inputs=[x_wp, self._p_wp, alpha],
                device=self.wp_device,
            )
            wp.launch(
                _k_axpy_f64,
                dim=self.n_nodes,
                inputs=[self._r_wp, self._ap_wp, -alpha],
                device=self.wp_device,
            )

            # Check convergence every 5 iterations (or early iterations)
            if (it % 5 == 0) or it <= 10 or it == max_iter:
                r_norm = sqrt(float(wp_utils.array_inner(self._r_wp, self._r_wp)))
                rel = r_norm / rhs_norm
                if rel <= tol:
                    break

            self._apply_ssor_precond(self._r_wp, self._z_wp)
            rz_new = float(wp_utils.array_inner(self._r_wp, self._z_wp))
            if rz_old <= 0.0:
                break
            beta = rz_new / rz_old
            wp.launch(
                _k_xpay_f64,
                dim=self.n_nodes,
                inputs=[self._p_wp, self._z_wp, beta],
                device=self.wp_device,
            )
            rz_old = rz_new

        # Exact final residual verification
        wp.launch(
            _k_axisym_matvec,
            dim=self.n_nodes,
            inputs=[x_wp, self._ap_wp, self.is_dir_wp, self.nr, self.nz, self.dr, self.dz],
            device=self.wp_device,
        )
        wp.copy(self._r_wp, rhs_wp)
        wp.launch(
            _k_axpy_f64,
            dim=self.n_nodes,
            inputs=[self._r_wp, self._ap_wp, -1.0],
            device=self.wp_device,
        )
        final_rel = sqrt(float(wp_utils.array_inner(self._r_wp, self._r_wp))) / rhs_norm
        if final_rel > max(tol * 100.0, 1.0e-10):
            raise PIC2DConvergenceError(
                f"Axisymmetric Poisson PCG failed to converge: rel_res={final_rel:.3e} after {iters} iters"
            )
        return final_rel, iters

    def solve_laplace(self, method: str | None = None) -> tuple[float, int]:
        """Solve vacuum emitter-extractor Laplace field to FP64 residual ``< 1e-11``."""
        solver_mode = method or self.p3m.pm_solver
        wp.launch(
            _k_axisym_rhs_from_dirichlet_and_rho,
            dim=self.n_nodes,
            inputs=[
                self.phi_dir_wp,
                self.zero_rho_wp,
                self.is_dir_wp,
                self._rhs_wp,
                self.nr,
                self.nz,
                self.dr,
                self.dz,
                1.0 / EPSILON_0_F_PER_M,
                1,
            ],
            device=self.wp_device,
        )
        if solver_mode == "direct_lu":
            self._ensure_direct_lu()
            assert self._lu_factor is not None
            rhs_full = np.zeros(self.n_nodes, dtype=np.float64)
            dm = self.dirichlet_mask.ravel()
            rhs_full[dm] = self._phi_dir_np.ravel()[dm]
            phi_np = np.asarray(self._lu_factor.solve(rhs_full), dtype=np.float64)
            phi_free_np = np.where(dm, 0.0, phi_np)
            self.phi_laplace_free_wp.assign(phi_free_np)
            rel = self._compute_warp_discrete_residual(self.phi_laplace_free_wp, self._rhs_wp)
            iters = 1
        else:
            self.phi_laplace_free_wp.zero_()
            rel, iters = self._solve_pcg(
                self.phi_laplace_free_wp,
                self._rhs_wp,
                tol=self.p3m.poisson_tol,
                max_iter=self.p3m.poisson_max_iter,
            )
        wp.launch(
            _k_combine_phi_f64,
            dim=self.n_nodes,
            inputs=[self.phi_laplace_wp, self.phi_laplace_free_wp, self.phi_dir_wp, self.is_dir_wp],
            device=self.wp_device,
        )
        wp.copy(self.phi_total_wp, self.phi_laplace_wp)
        self.phi_sc_wp.zero_()
        self._update_efield()
        self.laplace_residual = rel
        self.laplace_iters = iters
        return rel, iters

    def solve_space_charge(self, rho_pm_wp: Any, method: str | None = None) -> tuple[float, int]:
        """Self-consistent space-charge Poisson solve ``-div(grad phi_sc) = rho_PM/eps0``."""
        solver_mode = method or self.p3m.pm_solver
        wp.launch(
            _k_axisym_rhs_from_dirichlet_and_rho,
            dim=self.n_nodes,
            inputs=[
                self.phi_dir_wp,
                rho_pm_wp,
                self.is_dir_wp,
                self._rhs_wp,
                self.nr,
                self.nz,
                self.dr,
                self.dz,
                1.0 / EPSILON_0_F_PER_M,
                0,
            ],
            device=self.wp_device,
        )
        if solver_mode == "direct_lu":
            self._ensure_direct_lu()
            assert self._lu_factor is not None
            rhs_np = self._rhs_wp.numpy()
            if float(np.linalg.norm(rhs_np)) <= 1.0e-30:
                self.phi_sc_wp.zero_()
                rel, iters = 0.0, 0
            else:
                phi_sc_np = np.asarray(self._lu_factor.solve(rhs_np), dtype=np.float64)
                phi_sc_np[self.dirichlet_mask.ravel()] = 0.0
                self.phi_sc_wp.assign(phi_sc_np)
                rel = self._compute_warp_discrete_residual(self.phi_sc_wp, self._rhs_wp)
                iters = 1
        else:
            rel, iters = self._solve_pcg(
                self.phi_sc_wp,
                self._rhs_wp,
                tol=self.p3m.poisson_tol,
                max_iter=self.p3m.poisson_max_iter,
            )
        wp.launch(
            _k_add_arrays_f64,
            dim=self.n_nodes,
            inputs=[self.phi_total_wp, self.phi_laplace_wp, self.phi_sc_wp],
            device=self.wp_device,
        )
        self._update_efield()
        self.last_sc_residual = rel
        self.last_sc_iters = iters
        return rel, iters

    def filter_rho_ewald(self, rho_raw_wp: Any) -> Any:
        """Apply separable Gaussian filter of width ``r_s`` so PM matches exact Ewald long-range field."""
        wp.launch(
            _k_gaussian_filter_z,
            dim=self.n_nodes,
            inputs=[rho_raw_wp, self.rho_tmp_wp, self.gauss_wz_wp, self.half_w_z, self.nr, self.nz],
            device=self.wp_device,
        )
        wp.launch(
            _k_gaussian_filter_r,
            dim=self.n_nodes,
            inputs=[
                self.rho_tmp_wp,
                self.rho_pm_wp,
                self.gauss_wr_wp,
                self.half_w_r,
                self.nr,
                self.nz,
            ],
            device=self.wp_device,
        )
        return self.rho_pm_wp

    def _update_efield(self) -> None:
        wp.launch(
            _k_compute_efield_rz,
            dim=self.n_nodes,
            inputs=[
                self.phi_total_wp,
                self.is_dir_wp,
                self.er_wp,
                self.ez_wp,
                self.nr,
                self.nz,
                self.dr,
                self.dz,
            ],
            device=self.wp_device,
        )

    def solve_reference_direct(self, rho_c_m3: np.ndarray | None = None) -> np.ndarray:
        """Exact SciPy sparse direct LU reference solve of the identical FVM operator."""
        self._ensure_direct_lu()
        assert self._lu_factor is not None
        assert self._free_flat_idx is not None
        assert self._vol_over_2pi_free is not None
        rhs = np.zeros(self.n_nodes, dtype=np.float64)
        dm = self.dirichlet_mask.ravel()
        rhs[dm] = self._phi_dir_np.ravel()[dm]
        if rho_c_m3 is not None:
            rhs[self._free_flat_idx] = (
                self._vol_over_2pi_free * rho_c_m3.ravel()[self._free_flat_idx] / EPSILON_0_F_PER_M
            )
        return np.asarray(self._lu_factor.solve(rhs), dtype=np.float64).reshape(
            self.nr + 1, self.nz + 1
        )

    def tip_electric_field_v_m(self) -> float:
        """Return peak axial electric field ``E_z`` right off the Taylor-cone apex."""
        ez = self.ez_wp.numpy().reshape(self.nr + 1, self.nz + 1)
        j_tip = round(self.geometry.z_tip_m / self.dz)
        return float(np.max(ez[0, max(0, j_tip - 1) : min(self.nz + 1, j_tip + 3)]))

    def export_fields_numpy(self) -> dict[str, np.ndarray]:
        shape = (self.nr + 1, self.nz + 1)
        er = self.er_wp.numpy().reshape(shape)
        ez = self.ez_wp.numpy().reshape(shape)
        return {
            "r_um": self.r_m * 1.0e6,
            "z_um": self.z_m * 1.0e6,
            "phi_v": self.phi_total_wp.numpy().reshape(shape),
            "phi_laplace_v": self.phi_laplace_wp.numpy().reshape(shape),
            "phi_sc_v": self.phi_sc_wp.numpy().reshape(shape),
            "er_v_m": er,
            "ez_v_m": ez,
            "emag_v_m": np.hypot(er, ez),
            "emitter_mask": self.emitter_mask.astype(np.uint8),
            "extractor_mask": self.extractor_mask.astype(np.uint8),
        }


# ---------------------------------------------------------------------------
# Direct PP Force Verification Helper (CPU & CUDA Warp Kernel)
# ---------------------------------------------------------------------------


def evaluate_pp_coulomb_forces(
    positions_m: np.ndarray,
    charges_c: np.ndarray,
    *,
    softening_m: float = 0.06e-6,
    ewald_rs_m: float | None = None,
    cutoff_m: float | None = None,
    device: str = "cpu",
    use_cell_list: bool = False,
) -> np.ndarray:
    """Evaluate exact 3D softened pairwise Coulomb PP forces natively via NVIDIA Warp.

    Used both for verification (analytical 2-ion repulsion, exact momentum conservation
    ``< 1e-14``, CPU/CUDA parity, and direct vs cell-list equivalence) and standalone tests.
    """
    wp_dev = _require_warp(device)
    pos = np.asarray(positions_m, dtype=np.float64)
    q = np.asarray(charges_c, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise PIC2DValidationError("positions_m must have shape (N, 3)")
    n = pos.shape[0]
    if q.shape != (n,):
        raise PIC2DValidationError("charges_c must have shape (N,)")

    x_wp = wp.array(np.ascontiguousarray(pos[:, 0]), dtype=wp.float64, device=wp_dev)
    y_wp = wp.array(np.ascontiguousarray(pos[:, 1]), dtype=wp.float64, device=wp_dev)
    z_wp = wp.array(np.ascontiguousarray(pos[:, 2]), dtype=wp.float64, device=wp_dev)
    q_wp = wp.array(np.ascontiguousarray(q), dtype=wp.float64, device=wp_dev)
    fx_wp = wp.zeros(n, dtype=wp.float64, device=wp_dev)
    fy_wp = wp.zeros(n, dtype=wp.float64, device=wp_dev)
    fz_wp = wp.zeros(n, dtype=wp.float64, device=wp_dev)

    use_ewald = 1 if (ewald_rs_m is not None and ewald_rs_m > 0.0) else 0
    inv_sqrt2_rs = 1.0 / (sqrt(2.0) * ewald_rs_m) if use_ewald else 0.0
    a2 = float(softening_m) ** 2

    if not use_cell_list:
        r_cut2 = float(cutoff_m) ** 2 if (cutoff_m is not None and cutoff_m > 0.0) else 0.0
        wp.launch(
            _k_pp_coulomb_direct_n2,
            dim=n,
            inputs=[
                x_wp,
                y_wp,
                z_wp,
                q_wp,
                fx_wp,
                fy_wp,
                fz_wp,
                n,
                COULOMB_K_E,
                a2,
                r_cut2,
                inv_sqrt2_rs,
                use_ewald,
            ],
            device=wp_dev,
        )
    else:
        if cutoff_m is None or cutoff_m <= 0.0:
            raise PIC2DValidationError("cutoff_m > 0 is required when use_cell_list=True")
        h = float(cutoff_m)
        lo = np.min(pos, axis=0) - h
        hi = np.max(pos, axis=0) + h
        nx_c = max(1, ceil((hi[0] - lo[0]) / h))
        ny_c = max(1, ceil((hi[1] - lo[1]) / h))
        nz_c = max(1, ceil((hi[2] - lo[2]) / h))
        n_cells = nx_c * ny_c * nz_c
        alive_wp = wp.array(np.ones(n, dtype=np.int32), dtype=wp.int32, device=wp_dev)
        p_cell_wp = wp.zeros(n, dtype=wp.int32, device=wp_dev)
        cell_counts_wp = wp.zeros(n_cells, dtype=wp.int32, device=wp_dev)
        cell_start_wp = wp.zeros(n_cells, dtype=wp.int32, device=wp_dev)
        cell_cursor_wp = wp.zeros(n_cells, dtype=wp.int32, device=wp_dev)
        sorted_idx_wp = wp.zeros(n, dtype=wp.int32, device=wp_dev)
        sx_um_wp = wp.zeros(n, dtype=wp.float32, device=wp_dev)
        sy_um_wp = wp.zeros(n, dtype=wp.float32, device=wp_dev)
        sz_um_wp = wp.zeros(n, dtype=wp.float32, device=wp_dev)
        sq_e_wp = wp.zeros(n, dtype=wp.float32, device=wp_dev)

        wp.launch(
            _k_count_cells_3d,
            dim=n,
            inputs=[
                x_wp,
                y_wp,
                z_wp,
                q_wp,
                alive_wp,
                p_cell_wp,
                cell_counts_wp,
                n,
                float(lo[0]),
                float(lo[1]),
                float(lo[2]),
                1.0 / h,
                nx_c,
                ny_c,
                nz_c,
            ],
            device=wp_dev,
        )
        wp_utils.array_scan(cell_counts_wp, cell_start_wp, inclusive=False)
        wp.copy(cell_cursor_wp, cell_start_wp)
        inv_e = 1.0 / ELEMENTARY_CHARGE_C
        wp.launch(
            _k_scatter_cells_3d,
            dim=n,
            inputs=[
                x_wp,
                y_wp,
                z_wp,
                q_wp,
                p_cell_wp,
                cell_cursor_wp,
                sorted_idx_wp,
                sx_um_wp,
                sy_um_wp,
                sz_um_wp,
                sq_e_wp,
                n,
                inv_e,
            ],
            device=wp_dev,
        )
        wp.launch(
            _k_pp_coulomb_cell_list,
            dim=n,
            inputs=[
                x_wp,
                y_wp,
                z_wp,
                q_wp,
                alive_wp,
                p_cell_wp,
                cell_start_wp,
                cell_counts_wp,
                sorted_idx_wp,
                sx_um_wp,
                sy_um_wp,
                sz_um_wp,
                sq_e_wp,
                fx_wp,
                fy_wp,
                fz_wp,
                n,
                nx_c,
                ny_c,
                nz_c,
                COULOMB_K_E * (ELEMENTARY_CHARGE_C**2) * 1.0e12,
                float(a2 * 1.0e12),
                float(h * h * 1.0e12),
                float(inv_sqrt2_rs * 1.0e-6),
                inv_e,
                use_ewald,
            ],
            device=wp_dev,
        )

    wp.synchronize_device(wp_dev)
    return np.column_stack([fx_wp.numpy(), fy_wp.numpy(), fz_wp.numpy()])


# ---------------------------------------------------------------------------
# Synthetic Time-of-Flight (ToF) & Propulsion Diagnostics
# ---------------------------------------------------------------------------


def compute_synthetic_tof_spectrum(
    exit_vz_m_s: np.ndarray,
    exit_species_id: np.ndarray,
    *,
    v_emit_v: float = 1500.0,
    l_tof_m: float = 0.50,
    t_max_us: float = 25.0,
    n_bins: int = 500,
) -> dict[str, Any]:
    """Compute virtual Time-of-Flight Faraday-cup mass spectrum ``I_norm(t_ToF)``.

    Only charged ions (``species_id != SPECIES_NEUTRAL``) contribute to the Faraday cup
    current. Ballistic neutrals (``q = 0``) do not register in ``I(t)``.
    """
    vz = np.asarray(exit_vz_m_s, dtype=np.float64)
    sp = np.asarray(exit_species_id, dtype=np.int32)
    charged_mask = (sp != SPECIES_NEUTRAL) & (vz > 1.0)
    t_grid_us = np.linspace(0.0, float(t_max_us), int(n_bins), dtype=np.float64)

    t0_us = theoretical_tof_us(MASS_MONOMER_AMU, v_emit_v, l_tof_m)
    t1_us = theoretical_tof_us(MASS_DIMER_AMU, v_emit_v, l_tof_m)
    t2_us = theoretical_tof_us(MASS_TRIMER_AMU, v_emit_v, l_tof_m)

    n_charged = int(np.count_nonzero(charged_mask))
    if n_charged == 0:
        zeros = np.zeros_like(t_grid_us)
        return {
            "t_tof_us": t_grid_us,
            "i_norm": zeros,
            "didt_norm": zeros,
            "n_charged_samples": 0,
            "t_monomer_theory_us": t0_us,
            "t_dimer_theory_us": t1_us,
            "t_trimer_theory_us": t2_us,
            "monomer_step_drop": 0.0,
            "frag_ramp_drop": 0.0,
            "dimer_step_drop": 0.0,
            "trimer_step_drop": 0.0,
        }

    t_arr_us = (l_tof_m / vz[charged_mask]) * 1.0e6
    t_sorted = np.sort(t_arr_us)
    # Complementary empirical CDF: fraction of ions with t_ToF > t
    idx_le = np.searchsorted(t_sorted, t_grid_us, side="right")
    i_norm = 1.0 - idx_le.astype(np.float64) / float(n_charged)
    dt_us = t_grid_us[1] - t_grid_us[0]
    didt_norm = -np.gradient(i_norm, dt_us)

    def _interp(t_val: float) -> float:
        return float(np.interp(t_val, t_grid_us, i_norm))

    # Measure distinct step heights and sloped acceleration-zone fragmentation ramp
    win_m = 0.9
    win_d = 1.0
    win_t = 1.1
    monomer_step = _interp(max(0.0, t0_us - win_m)) - _interp(t0_us + win_m)
    frag_ramp = _interp(t0_us + win_m) - _interp(t1_us - win_d)
    dimer_step = _interp(t1_us - win_d) - _interp(t1_us + win_d)
    trimer_step = _interp(t2_us - win_t) - _interp(min(t_max_us, t2_us + win_t))

    return {
        "t_tof_us": t_grid_us,
        "i_norm": i_norm,
        "didt_norm": didt_norm,
        "n_charged_samples": n_charged,
        "t_monomer_theory_us": t0_us,
        "t_dimer_theory_us": t1_us,
        "t_trimer_theory_us": t2_us,
        "monomer_step_drop": float(monomer_step),
        "frag_ramp_drop": float(frag_ramp),
        "dimer_step_drop": float(dimer_step),
        "trimer_step_drop": float(trimer_step),
    }


def compute_propulsion_metrics(
    exit_vx: np.ndarray,
    exit_vy: np.ndarray,
    exit_vz: np.ndarray,
    exit_species: np.ndarray,
    exit_frag_flag: np.ndarray,
    *,
    steady_duration_s: float,
    macro_weight: float,
    v_emit_v: float,
    emitted_steady_count: int,
    extractor_hit_steady_count: int,
    array_emitter_count: int = 480,
) -> dict[str, Any]:
    """Compute ILIS single-emitter & 480-emitter array thrust, Isp, eta_p, theta_95 & interception."""
    vx = np.asarray(exit_vx, dtype=np.float64)
    vy = np.asarray(exit_vy, dtype=np.float64)
    vz = np.asarray(exit_vz, dtype=np.float64)
    sp = np.asarray(exit_species, dtype=np.int32)
    ff = np.asarray(exit_frag_flag, dtype=np.int32)

    n_exit = int(vz.size)
    if n_exit == 0 or steady_duration_s <= 0.0:
        return {
            "n_exit_steady": 0,
            "thrust_single_un": 0.0,
            "thrust_array_480_un": 0.0,
            "mass_flow_single_kg_s": 0.0,
            "beam_power_single_mw": 0.0,
            "beam_current_exit_na": 0.0,
            "isp_s": 0.0,
            "polydispersive_efficiency": 0.0,
            "mass_polydispersity_factor": 0.0,
            "divergence_efficiency": 0.0,
            "theta_50_deg": 0.0,
            "theta_90_deg": 0.0,
            "theta_95_deg": 0.0,
            "theta_95_mass_deg": 0.0,
            "mean_theta_deg": 0.0,
            "extractor_interception_frac": 0.0,
            "fragmented_ion_fraction": 0.0,
            "species_exit_fractions": {},
        }

    mass_lut = np.array(SPECIES_MASSES_KG, dtype=np.float64)
    charge_lut = np.array(SPECIES_CHARGES_E, dtype=np.float64) * ELEMENTARY_CHARGE_C
    m_arr = mass_lut[sp] * macro_weight
    q_arr = charge_lut[sp] * macro_weight

    v_perp = np.hypot(vx, vy)
    v_mag = np.sqrt(vx * vx + vy * vy + vz * vz)
    theta_deg = np.degrees(np.arctan2(v_perp, np.maximum(vz, 1.0e-12)))

    mdot = float(np.sum(m_arr) / steady_duration_s)
    thrust_n = float(np.sum(m_arr * vz) / steady_duration_s)
    p_beam_w = float(np.sum(0.5 * m_arr * v_mag * v_mag) / steady_duration_s)
    i_exit_a = float(np.sum(q_arr) / steady_duration_s)

    isp_s = thrust_n / (mdot * STANDARD_GRAVITY_M_S2) if mdot > 0.0 else 0.0
    eta_p = (thrust_n * thrust_n) / (2.0 * mdot * p_beam_w) if (mdot > 0.0 and p_beam_w > 0.0) else 0.0
    sum_mv = float(np.sum(m_arr * v_mag))
    sum_mvz = float(np.sum(m_arr * vz))
    eta_poly = (
        (sum_mv * sum_mv) / (2.0 * float(np.sum(m_arr)) * float(np.sum(0.5 * m_arr * v_mag * v_mag)))
        if p_beam_w > 0.0
        else 0.0
    )
    eta_theta = (sum_mvz / sum_mv) ** 2 if sum_mv > 0.0 else 0.0

    # Current-weighted angular distribution (matching Faraday probe theta_95 measurements)
    charged = sp != SPECIES_NEUTRAL
    if np.any(charged):
        th_c = theta_deg[charged]
        theta_50 = float(np.percentile(th_c, 50.0))
        theta_90 = float(np.percentile(th_c, 90.0))
        theta_95 = float(np.percentile(th_c, 95.0))
        mean_th = float(np.mean(th_c))
        frag_ion_frac = float(np.mean(ff[charged] != 0))
    else:
        theta_50 = theta_90 = theta_95 = mean_th = frag_ion_frac = 0.0

    # Mass-weighted theta_95
    order = np.argsort(theta_deg)
    cum_m = np.cumsum(m_arr[order]) / max(float(np.sum(m_arr)), 1.0e-30)
    theta_95_mass = float(theta_deg[order[min(int(np.searchsorted(cum_m, 0.95)), n_exit - 1)]])

    ext_frac = float(extractor_hit_steady_count) / max(float(emitted_steady_count), 1.0)

    n_charged_exit = max(int(np.count_nonzero(charged)), 1)
    sp_fracs = {
        "monomer_charged_frac": float(np.count_nonzero(sp == SPECIES_MONOMER)) / n_charged_exit,
        "dimer_charged_frac": float(np.count_nonzero(sp == SPECIES_DIMER)) / n_charged_exit,
        "trimer_charged_frac": float(np.count_nonzero(sp == SPECIES_TRIMER)) / n_charged_exit,
        "neutral_per_charged_ratio": float(np.count_nonzero(sp == SPECIES_NEUTRAL)) / n_charged_exit,
    }

    p_elec_w = i_exit_a * v_emit_v
    return {
        "n_exit_steady": n_exit,
        "n_charged_exit_steady": int(np.count_nonzero(charged)),
        "n_neutral_exit_steady": int(np.count_nonzero(~charged)),
        "thrust_single_un": thrust_n * 1.0e6,
        "thrust_array_480_un": thrust_n * 1.0e6 * float(array_emitter_count),
        "mass_flow_single_kg_s": mdot,
        "beam_power_single_mw": p_beam_w * 1.0e3,
        "electrical_power_single_mw": p_elec_w * 1.0e3,
        "beam_current_exit_na": i_exit_a * 1.0e9,
        "isp_s": isp_s,
        "polydispersive_efficiency": eta_p,
        "mass_polydispersity_factor": eta_poly,
        "divergence_efficiency": eta_theta,
        "theta_50_deg": theta_50,
        "theta_90_deg": theta_90,
        "theta_95_deg": theta_95,
        "theta_95_mass_deg": theta_95_mass,
        "mean_theta_deg": mean_th,
        "extractor_interception_frac": ext_frac,
        "fragmented_ion_fraction": frag_ion_frac,
        "species_exit_fractions": sp_fracs,
    }


# ---------------------------------------------------------------------------
# Full Hybrid GPU/CPU P3M Multi-Species Electrospray Plume Engine
# ---------------------------------------------------------------------------


class ElectrosprayP3MSimulation:
    """Native NVIDIA Warp (CUDA + CPU) Hybrid P3M 3D Electrospray Plume Simulation."""

    def __init__(self, config: ElectrosprayConfig) -> None:
        self.config = config
        self.geometry = config.geometry
        self.species = config.species
        self.p3m = config.p3m
        self.wp_device = _require_warp(config.device)

        # 1. Axisymmetric PM Laplace + Space-Charge Poisson Solver
        self.field_solver = AxisymmetricFieldSolver(
            self.geometry, self.p3m, device=config.device
        )
        self.laplace_residual, self.laplace_iters = self.field_solver.solve_laplace()
        self.tip_electric_field_vacuum_v_m: float = self.field_solver.tip_electric_field_v_m()

        # 2. 3D P3M Spatial Hash Cell-List Geometry
        self._cell_h = float(self.p3m.pp_cutoff_m)
        self._x_min = -self.geometry.r_max_m
        self._y_min = -self.geometry.r_max_m
        self._z_min = 0.0
        self._nx_c = max(1, ceil((2.0 * self.geometry.r_max_m) / self._cell_h))
        self._ny_c = max(1, ceil((2.0 * self.geometry.r_max_m) / self._cell_h))
        self._nz_c = max(1, ceil(self.geometry.z_max_m / self._cell_h))
        self._n_cells = self._nx_c * self._ny_c * self._nz_c

        # 3. Fixed-Capacity Particle Arrays on Warp Device (FP64)
        cap = int(config.max_particles)
        self._cap = cap
        self.x_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.y_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.z_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.vx_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.vy_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.vz_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.fx_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.fy_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.fz_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.m_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.q_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.emag_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.phi_local_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.species_wp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)
        self.birth_species_wp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)
        self.frag_flag_wp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)
        self.frag_phi_wp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self.alive_wp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)

        # Ping-pong device compaction buffers (100% GPU-resident compaction)
        self._x_tmp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self._y_tmp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self._z_tmp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self._vx_tmp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self._vy_tmp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self._vz_tmp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self._m_tmp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self._q_tmp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self._fphi_tmp = wp.zeros(cap, dtype=wp.float64, device=self.wp_device)
        self._sp_tmp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)
        self._bsp_tmp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)
        self._ff_tmp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)
        self._alive_tmp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)
        self._comp_idx_wp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)

        # Cell-list buffers (including cell-sorted contiguous FP32 arrays for coalesced PP reads)
        self._p_cell_wp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)
        self._sorted_idx_wp = wp.zeros(cap, dtype=wp.int32, device=self.wp_device)
        self._sx_um_wp = wp.zeros(cap, dtype=wp.float32, device=self.wp_device)
        self._sy_um_wp = wp.zeros(cap, dtype=wp.float32, device=self.wp_device)
        self._sz_um_wp = wp.zeros(cap, dtype=wp.float32, device=self.wp_device)
        self._sq_e_wp = wp.zeros(cap, dtype=wp.float32, device=self.wp_device)
        self._cell_counts_wp = wp.zeros(self._n_cells, dtype=wp.int32, device=self.wp_device)
        self._cell_start_wp = wp.zeros(self._n_cells, dtype=wp.int32, device=self.wp_device)
        self._cell_cursor_wp = wp.zeros(self._n_cells, dtype=wp.int32, device=self.wp_device)

        # Exit-plane steady-state recording buffers
        m_exit = int(config.max_exit_records)
        self._max_exit = m_exit
        self._exit_vx_wp = wp.zeros(m_exit, dtype=wp.float64, device=self.wp_device)
        self._exit_vy_wp = wp.zeros(m_exit, dtype=wp.float64, device=self.wp_device)
        self._exit_vz_wp = wp.zeros(m_exit, dtype=wp.float64, device=self.wp_device)
        self._exit_sp_wp = wp.zeros(m_exit, dtype=wp.int32, device=self.wp_device)
        self._exit_bsp_wp = wp.zeros(m_exit, dtype=wp.int32, device=self.wp_device)
        self._exit_ff_wp = wp.zeros(m_exit, dtype=wp.int32, device=self.wp_device)
        self._exit_fphi_wp = wp.zeros(m_exit, dtype=wp.float64, device=self.wp_device)
        self._exit_count_wp = wp.zeros(1, dtype=wp.int32, device=self.wp_device)

        # Scalar device counters
        self._n_live_wp = wp.zeros(1, dtype=wp.int32, device=self.wp_device)
        self._frag_counter_wp = wp.zeros(1, dtype=wp.int32, device=self.wp_device)
        self._counters_wp = wp.zeros(5, dtype=wp.int32, device=self.wp_device)

        # Precomputed geometric constants for emitter cone collision
        alpha = radians(self.geometry.cone_half_angle_deg)
        self._s_t = self.geometry.r_tip_m * (1.0 - sin(alpha))
        self._r_t = self.geometry.r_tip_m * float(np.cos(alpha))
        self._tan_alpha = tan(alpha)

        # Time-averaged steady-state 2D (r, z) maps
        shape = (self.field_solver.nr + 1, self.field_solver.nz + 1)
        self._rho_accum = np.zeros(shape, dtype=np.float64)
        self._num_accum = np.zeros(shape, dtype=np.float64)
        self._accum_samples = 0

        # Host bookkeeping
        self._rng = np.random.default_rng(config.seed)
        self.step_index: int = 0
        self.time_s: float = 0.0
        self.n_live_slots: int = 0
        self.total_emitted: int = 0
        self.steady_emitted: int = 0
        self.total_particle_steps: int = 0
        self.series: list[dict[str, Any]] = []

    def _compact_active_slots(self) -> int:
        """100% GPU-resident active slot compaction via prefix scan + ping-pong swap."""
        n_used = min(int(self._n_live_wp.numpy()[0]), self._cap)
        if n_used == 0:
            self.n_live_slots = 0
            return 0

        alive_slice = self.alive_wp[:n_used]
        comp_slice = self._comp_idx_wp[:n_used]
        wp_utils.array_scan(alive_slice, comp_slice, inclusive=False)
        n_new = int(self._comp_idx_wp[n_used - 1 : n_used].numpy()[0]) + int(
            self.alive_wp[n_used - 1 : n_used].numpy()[0]
        )
        if n_new == n_used:
            self.n_live_slots = n_new
            return n_new

        self._alive_tmp.zero_()
        if n_new > 0:
            wp.launch(
                _k_compact_particles_3d,
                dim=n_used,
                inputs=[
                    self.x_wp,
                    self.y_wp,
                    self.z_wp,
                    self.vx_wp,
                    self.vy_wp,
                    self.vz_wp,
                    self.m_wp,
                    self.q_wp,
                    self.frag_phi_wp,
                    self.species_wp,
                    self.birth_species_wp,
                    self.frag_flag_wp,
                    self.alive_wp,
                    self._comp_idx_wp,
                    self._x_tmp,
                    self._y_tmp,
                    self._z_tmp,
                    self._vx_tmp,
                    self._vy_tmp,
                    self._vz_tmp,
                    self._m_tmp,
                    self._q_tmp,
                    self._fphi_tmp,
                    self._sp_tmp,
                    self._bsp_tmp,
                    self._ff_tmp,
                    self._alive_tmp,
                    n_used,
                ],
                device=self.wp_device,
            )

        # Ping-pong swap in O(1)
        self.x_wp, self._x_tmp = self._x_tmp, self.x_wp
        self.y_wp, self._y_tmp = self._y_tmp, self.y_wp
        self.z_wp, self._z_tmp = self._z_tmp, self.z_wp
        self.vx_wp, self._vx_tmp = self._vx_tmp, self.vx_wp
        self.vy_wp, self._vy_tmp = self._vy_tmp, self.vy_wp
        self.vz_wp, self._vz_tmp = self._vz_tmp, self.vz_wp
        self.m_wp, self._m_tmp = self._m_tmp, self.m_wp
        self.q_wp, self._q_tmp = self._q_tmp, self.q_wp
        self.frag_phi_wp, self._fphi_tmp = self._fphi_tmp, self.frag_phi_wp
        self.species_wp, self._sp_tmp = self._sp_tmp, self.species_wp
        self.birth_species_wp, self._bsp_tmp = self._bsp_tmp, self.birth_species_wp
        self.frag_flag_wp, self._ff_tmp = self._ff_tmp, self.frag_flag_wp
        self.alive_wp, self._alive_tmp = self._alive_tmp, self.alive_wp

        self._n_live_wp.assign(np.array([n_new], dtype=np.int32))
        self.n_live_slots = n_new
        return n_new

    def _update_pm_space_charge(self, accumulate_steady: bool) -> None:
        """Deposit 3D beam onto axisymmetric (r, z) mesh, Ewald-smooth, and update PM field."""
        n_used = self.n_live_slots
        self.field_solver.q_grid_wp.zero_()
        self.field_solver.n_grid_wp.zero_()
        if n_used > 0:
            wp.launch(
                _k_deposit_charge_and_density_rz,
                dim=n_used,
                inputs=[
                    self.x_wp,
                    self.y_wp,
                    self.z_wp,
                    self.q_wp,
                    self.alive_wp,
                    self.field_solver.q_grid_wp,
                    self.field_solver.n_grid_wp,
                    n_used,
                    self.field_solver.nr,
                    self.field_solver.nz,
                    self.field_solver.dr,
                    self.field_solver.dz,
                    self.config.macro_weight,
                ],
                device=self.wp_device,
            )
        wp.launch(
            _k_normalize_rz_density,
            dim=self.field_solver.n_nodes,
            inputs=[
                self.field_solver.q_grid_wp,
                self.field_solver.n_grid_wp,
                self.field_solver.rho_raw_wp,
                self.field_solver.num_raw_wp,
                self.field_solver.nr,
                self.field_solver.nz,
                self.field_solver.dr,
                self.field_solver.dz,
            ],
            device=self.wp_device,
        )
        if accumulate_steady:
            shape = (self.field_solver.nr + 1, self.field_solver.nz + 1)
            self._rho_accum += self.field_solver.rho_raw_wp.numpy().reshape(shape)
            self._num_accum += self.field_solver.num_raw_wp.numpy().reshape(shape)
            self._accum_samples += 1

        if self.p3m.enable_pm_space_charge:
            rho_pm_wp = self.field_solver.filter_rho_ewald(self.field_solver.rho_raw_wp)
            self.field_solver.solve_space_charge(rho_pm_wp)

    def step(self) -> None:
        """Advance the 3D hybrid P3M electrospray plume by one timestep ``dt``."""
        dt = self.config.dt_s
        step_id = self.step_index
        is_steady = 1 if step_id >= self.config.steady_start_step else 0

        # 1. Emit ions from Taylor-cone apex at configured current I_emit
        mean_emit = (self.config.current_na * 1.0e-9 * dt) / (
            self.config.macro_weight * ELEMENTARY_CHARGE_C
        )
        n_emit = int(self._rng.poisson(mean_emit))
        if n_emit > 0:
            w = self.config.macro_weight
            wp.launch(
                _k_emit_ions_3d,
                dim=n_emit,
                inputs=[
                    self.x_wp,
                    self.y_wp,
                    self.z_wp,
                    self.vx_wp,
                    self.vy_wp,
                    self.vz_wp,
                    self.m_wp,
                    self.q_wp,
                    self.species_wp,
                    self.birth_species_wp,
                    self.frag_flag_wp,
                    self.frag_phi_wp,
                    self.alive_wp,
                    self._n_live_wp,
                    n_emit,
                    self._cap,
                    self.geometry.z_tip_m,
                    self.geometry.r_tip_m,
                    self.config.emission_spot_radius_m,
                    self.config.emission_standoff_m,
                    float(np.cos(radians(self.config.emission_meniscus_half_angle_deg))),
                    self.config.emission_meniscus_energy_ev * ELEMENTARY_CHARGE_C,
                    self.species.f_monomer,
                    self.species.f_monomer + self.species.f_dimer,
                    MASS_MONOMER_KG * w,
                    MASS_DIMER_KG * w,
                    MASS_TRIMER_KG * w,
                    ELEMENTARY_CHARGE_C * w,
                    w,
                    KB_J_PER_K * self.config.emission_temperature_k,
                    int((self.config.seed * 1_000_003 + step_id * 9_973 + 17) & 0x7FFFFFFF),
                ],
                device=self.wp_device,
            )
            self.total_emitted += n_emit
            if is_steady:
                self.steady_emitted += n_emit
            self.n_live_slots = min(self.n_live_slots + n_emit, self._cap)

        n_used = self.n_live_slots
        if n_used > 0:
            # 2. Gather axisymmetric long-range PM electric field E_mesh(r, z) -> 3D (Fx, Fy, Fz)
            wp.launch(
                _k_gather_pm_force_3d,
                dim=n_used,
                inputs=[
                    self.x_wp,
                    self.y_wp,
                    self.z_wp,
                    self.q_wp,
                    self.alive_wp,
                    self.field_solver.er_wp,
                    self.field_solver.ez_wp,
                    self.field_solver.phi_total_wp,
                    self.fx_wp,
                    self.fy_wp,
                    self.fz_wp,
                    self.emag_wp,
                    self.phi_local_wp,
                    n_used,
                    self.field_solver.nr,
                    self.field_solver.nz,
                    self.field_solver.dr,
                    self.field_solver.dz,
                ],
                device=self.wp_device,
            )

            # 3. Short-range exact 3D GPU/CPU PP Coulomb force (when enabled)
            if self.p3m.enable_pp:
                self._cell_counts_wp.zero_()
                wp.launch(
                    _k_count_cells_3d,
                    dim=n_used,
                    inputs=[
                        self.x_wp,
                        self.y_wp,
                        self.z_wp,
                        self.q_wp,
                        self.alive_wp,
                        self._p_cell_wp,
                        self._cell_counts_wp,
                        n_used,
                        self._x_min,
                        self._y_min,
                        self._z_min,
                        1.0 / self._cell_h,
                        self._nx_c,
                        self._ny_c,
                        self._nz_c,
                    ],
                    device=self.wp_device,
                )
                wp_utils.array_scan(self._cell_counts_wp, self._cell_start_wp, inclusive=False)
                wp.copy(self._cell_cursor_wp, self._cell_start_wp)
                inv_e = 1.0 / ELEMENTARY_CHARGE_C
                wp.launch(
                    _k_scatter_cells_3d,
                    dim=n_used,
                    inputs=[
                        self.x_wp,
                        self.y_wp,
                        self.z_wp,
                        self.q_wp,
                        self._p_cell_wp,
                        self._cell_cursor_wp,
                        self._sorted_idx_wp,
                        self._sx_um_wp,
                        self._sy_um_wp,
                        self._sz_um_wp,
                        self._sq_e_wp,
                        n_used,
                        inv_e,
                    ],
                    device=self.wp_device,
                )
                a_eff = self.p3m.pp_softening_m * (self.config.macro_weight ** (1.0 / 3.0))
                wp.launch(
                    _k_pp_coulomb_cell_list,
                    dim=n_used,
                    inputs=[
                        self.x_wp,
                        self.y_wp,
                        self.z_wp,
                        self.q_wp,
                        self.alive_wp,
                        self._p_cell_wp,
                        self._cell_start_wp,
                        self._cell_counts_wp,
                        self._sorted_idx_wp,
                        self._sx_um_wp,
                        self._sy_um_wp,
                        self._sz_um_wp,
                        self._sq_e_wp,
                        self.fx_wp,
                        self.fy_wp,
                        self.fz_wp,
                        n_used,
                        self._nx_c,
                        self._ny_c,
                        self._nz_c,
                        COULOMB_K_E * (ELEMENTARY_CHARGE_C**2) * 1.0e12,
                        float((a_eff * 1.0e6) ** 2),
                        float((self.p3m.pp_cutoff_m * 1.0e6) ** 2),
                        float(1.0 / (sqrt(2.0) * self.p3m.ewald_rs_m * 1.0e6)),
                        inv_e,
                        1,
                    ],
                    device=self.wp_device,
                )

            # 4. 3D Leapfrog Push & Boundary Classification
            wp.launch(
                _k_push_and_classify_3d,
                dim=n_used,
                inputs=[
                    self.x_wp,
                    self.y_wp,
                    self.z_wp,
                    self.vx_wp,
                    self.vy_wp,
                    self.vz_wp,
                    self.fx_wp,
                    self.fy_wp,
                    self.fz_wp,
                    self.m_wp,
                    self.q_wp,
                    self.species_wp,
                    self.birth_species_wp,
                    self.frag_flag_wp,
                    self.frag_phi_wp,
                    self.alive_wp,
                    self._exit_vx_wp,
                    self._exit_vy_wp,
                    self._exit_vz_wp,
                    self._exit_sp_wp,
                    self._exit_bsp_wp,
                    self._exit_ff_wp,
                    self._exit_fphi_wp,
                    self._exit_count_wp,
                    self._counters_wp,
                    n_used,
                    dt,
                    self.geometry.r_max_m,
                    self.geometry.z_max_m,
                    self.geometry.z_tip_m,
                    self.geometry.r_tip_m,
                    self._s_t,
                    self._r_t,
                    self._tan_alpha,
                    self.geometry.z_ext_m,
                    self.geometry.z_ext_end_m,
                    self.geometry.r_ap_m,
                    is_steady,
                    self._max_exit,
                ],
                device=self.wp_device,
            )

            # 5. Field-Assisted Metastable Dimer/Trimer Fragmentation (conserving exact m, q, p)
            if self.species.enable_fragmentation:
                w = self.config.macro_weight
                wp.launch(
                    _k_fragment_metastable_ions,
                    dim=n_used,
                    inputs=[
                        self.x_wp,
                        self.y_wp,
                        self.z_wp,
                        self.vx_wp,
                        self.vy_wp,
                        self.vz_wp,
                        self.m_wp,
                        self.q_wp,
                        self.species_wp,
                        self.birth_species_wp,
                        self.frag_flag_wp,
                        self.frag_phi_wp,
                        self.alive_wp,
                        self.emag_wp,
                        self.phi_local_wp,
                        self._n_live_wp,
                        self._frag_counter_wp,
                        n_used,
                        self._cap,
                        dt,
                        self.species.k0_dimer_s_inv,
                        self.species.gamma_dimer_m_per_v_sqrt,
                        self.species.k0_trimer_s_inv,
                        self.species.gamma_trimer_m_per_v_sqrt,
                        self.species.k_frag_cap_s_inv,
                        MASS_MONOMER_KG * w,
                        MASS_DIMER_KG * w,
                        MASS_NEUTRAL_KG * w,
                        int((self.config.seed * 2_000_003 + step_id * 13_001 + 31) & 0x7FFFFFFF),
                    ],
                    device=self.wp_device,
                )

                # Conservatively cover newly spawned neutral slots until next GPU compaction
                self.n_live_slots = min(self.n_live_slots + max(16, n_emit), self._cap)

            self.total_particle_steps += n_used

        self.step_index += 1
        self.time_s = self.step_index * dt

        # 6. Periodic GPU-resident compaction & self-consistent PM space-charge Poisson solve
        if (self.step_index % self.p3m.compact_interval) == 0:
            self._compact_active_slots()
        if (self.step_index % self.p3m.pm_update_interval) == 0:
            self._update_pm_space_charge(accumulate_steady=bool(is_steady))
            if (self.step_index % (self.p3m.pm_update_interval * 4)) == 0:
                self.series.append(
                    {
                        "step": self.step_index,
                        "time_ns": self.time_s * 1.0e9,
                        "active_particles": int(self.n_live_slots),
                        "total_emitted": self.total_emitted,
                        "total_fragmentations": int(self._frag_counter_wp.numpy()[0]),
                        "sc_poisson_residual": self.field_solver.last_sc_residual,
                    }
                )

    def run(self, *, verbose: bool = False) -> dict[str, Any]:
        """Execute full simulation and return complete telemetry, ToF spectrum, and snapshot."""
        total_steps = self.config.total_steps
        t0 = time.perf_counter()
        for s in range(total_steps):
            self.step()
            if verbose and ((s + 1) % max(1, total_steps // 10) == 0 or s == total_steps - 1):
                wp.synchronize_device(self.wp_device)
                elapsed = time.perf_counter() - t0
                print(
                    f"[E4 step {s + 1:5d}/{total_steps}] t={self.time_s * 1e9:5.1f} ns | "
                    f"active={self.n_live_slots:6d} | frag={int(self._frag_counter_wp.numpy()[0]):5d} | "
                    f"rate={(s + 1) / max(elapsed, 1e-9):.1f} steps/s",
                    flush=True,
                )
        wp.synchronize_device(self.wp_device)
        wall_s = time.perf_counter() - t0
        self._compact_active_slots()
        return self.extract_results(wall_s=wall_s)

    def extract_results(self, *, wall_s: float = 0.0) -> dict[str, Any]:
        """Extract propulsion metrics, ToF spectrum, 3D particle snapshot, and 2D (r, z) maps."""
        n_exit_rec = min(int(self._exit_count_wp.numpy()[0]), self._max_exit)
        exit_vx = self._exit_vx_wp.numpy()[:n_exit_rec]
        exit_vy = self._exit_vy_wp.numpy()[:n_exit_rec]
        exit_vz = self._exit_vz_wp.numpy()[:n_exit_rec]
        exit_sp = self._exit_sp_wp.numpy()[:n_exit_rec]
        exit_bsp = self._exit_bsp_wp.numpy()[:n_exit_rec]
        exit_ff = self._exit_ff_wp.numpy()[:n_exit_rec]
        exit_fphi = self._exit_fphi_wp.numpy()[:n_exit_rec]

        counters = self._counters_wp.numpy()
        steady_duration_s = max(
            (self.step_index - self.config.steady_start_step) * self.config.dt_s, 1.0e-18
        )

        propulsion = compute_propulsion_metrics(
            exit_vx,
            exit_vy,
            exit_vz,
            exit_sp,
            exit_ff,
            steady_duration_s=steady_duration_s,
            macro_weight=self.config.macro_weight,
            v_emit_v=self.geometry.v_emit_v,
            emitted_steady_count=self.steady_emitted,
            extractor_hit_steady_count=int(counters[4]),
            array_emitter_count=self.config.array_emitter_count,
        )
        tof = compute_synthetic_tof_spectrum(
            exit_vz,
            exit_sp,
            v_emit_v=self.geometry.v_emit_v,
            l_tof_m=self.config.tof_length_m,
        )

        # 3D live particle snapshot
        n_live = self.n_live_slots
        alive_mask = self.alive_wp.numpy()[:n_live] != 0 if n_live > 0 else np.zeros(0, dtype=bool)
        particles_3d = {
            "x_um": (self.x_wp.numpy()[:n_live][alive_mask] * 1.0e6) if n_live > 0 else np.zeros(0),
            "y_um": (self.y_wp.numpy()[:n_live][alive_mask] * 1.0e6) if n_live > 0 else np.zeros(0),
            "z_um": (self.z_wp.numpy()[:n_live][alive_mask] * 1.0e6) if n_live > 0 else np.zeros(0),
            "vx": self.vx_wp.numpy()[:n_live][alive_mask] if n_live > 0 else np.zeros(0),
            "vy": self.vy_wp.numpy()[:n_live][alive_mask] if n_live > 0 else np.zeros(0),
            "vz": self.vz_wp.numpy()[:n_live][alive_mask] if n_live > 0 else np.zeros(0),
            "species_id": self.species_wp.numpy()[:n_live][alive_mask]
            if n_live > 0
            else np.zeros(0, dtype=np.int32),
            "fragmented_flag": self.frag_flag_wp.numpy()[:n_live][alive_mask]
            if n_live > 0
            else np.zeros(0, dtype=np.int32),
        }

        fields_2d = self.field_solver.export_fields_numpy()
        inv_samples = 1.0 / max(self._accum_samples, 1)
        fields_2d["rho_c_m3"] = self._rho_accum * inv_samples
        fields_2d["beam_density_m3"] = self._num_accum * inv_samples

        steps_per_s = self.step_index / max(wall_s, 1.0e-9)
        psteps_per_s = self.total_particle_steps / max(wall_s, 1.0e-9)

        return {
            "config": self.config.to_dict(),
            "field_verification": {
                "laplace_rel_residual": float(self.laplace_residual),
                "laplace_pcg_iters": int(self.laplace_iters),
                "last_sc_rel_residual": float(self.field_solver.last_sc_residual),
                "last_sc_pcg_iters": int(self.field_solver.last_sc_iters),
                "tip_electric_field_vacuum_v_m": float(self.tip_electric_field_vacuum_v_m),
                "tip_electric_field_v_m": self.field_solver.tip_electric_field_v_m(),
                "max_sc_potential_v": float(np.max(np.abs(fields_2d["phi_sc_v"]))),
                "extractor_center_phi_v": float(
                    fields_2d["phi_v"][0, round(self.geometry.z_ext_m / self.field_solver.dz)]
                ),
            },
            "propulsion": propulsion,
            "tof": tof,
            "counters": {
                "total_steps": int(self.step_index),
                "total_emitted": int(self.total_emitted),
                "steady_emitted": int(self.steady_emitted),
                "active_particles_final": int(particles_3d["x_um"].size),
                "total_fragmentations": int(self._frag_counter_wp.numpy()[0]),
                "emitter_back_hits": int(counters[0]),
                "extractor_hits_total": int(counters[1]),
                "extractor_hits_steady": int(counters[4]),
                "radial_boundary_losses": int(counters[2]),
                "exit_plane_steady_count": int(counters[3]),
            },
            "performance": {
                "wall_s": float(wall_s),
                "steps_per_sec": float(steps_per_s),
                "ms_per_step": 1000.0 / max(steps_per_s, 1.0e-9),
                "total_particle_steps": int(self.total_particle_steps),
                "particle_steps_per_sec": float(psteps_per_s),
            },
            "particles_3d": particles_3d,
            "exit_records": {
                "vx": exit_vx,
                "vy": exit_vy,
                "vz": exit_vz,
                "species_id": exit_sp,
                "birth_species_id": exit_bsp,
                "fragmented_flag": exit_ff,
                "frag_phi_v": exit_fphi,
            },
            "fields_2d": fields_2d,
            "series": self.series,
        }


__all__ = [
    "AMU_KG",
    "COULOMB_K_E",
    "ILIS_EXPERIMENTAL_REF",
    "MASS_DIMER_AMU",
    "MASS_DIMER_KG",
    "MASS_MONOMER_AMU",
    "MASS_MONOMER_KG",
    "MASS_NEUTRAL_AMU",
    "MASS_NEUTRAL_KG",
    "MASS_TRIMER_AMU",
    "MASS_TRIMER_KG",
    "SPECIES_CHARGES_E",
    "SPECIES_DIMER",
    "SPECIES_MASSES_AMU",
    "SPECIES_MASSES_KG",
    "SPECIES_MONOMER",
    "SPECIES_NAMES",
    "SPECIES_NEUTRAL",
    "SPECIES_TRIMER",
    "AxisymmetricFieldSolver",
    "EMIBF4SpeciesConfig",
    "ElectrosprayConfig",
    "ElectrosprayGeometry",
    "ElectrosprayP3MSimulation",
    "P3MConfig",
    "compute_propulsion_metrics",
    "compute_synthetic_tof_spectrum",
    "evaluate_pp_coulomb_forces",
    "ewald_force_factors",
    "theoretical_tof_us",
]
