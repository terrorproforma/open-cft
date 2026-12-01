"""Tier 3.7: Coupled ceramic-channel wall thermal & surface evolution module.

Implements physically grounded wall surface physics for Hall / HEMPT / Cusp-Field
Thruster (CFT) dielectric and conductive channels (``Al2O3``, ``BN``, ``Graphite``):

1. **Exact Axisymmetric View-Factor Sputter Redeposition**
   (``compute_cylindrical_view_factors``, ``evaluate_sputter_redeposition``):
   Computes the axisymmetric diffuse (cosine-lobe) view-factor matrix ``F_{i->j}``
   and end escape fractions ``F_{i->anode}``, ``F_{i->exit}`` for arbitrary
   straight, converging, diverging, and bore+cone axisymmetric channels:

   * Convex channels (straight cylinders, purely converging or diverging cones,
     bore + converging nozzles) are evaluated via exact closed-form coaxial-disk
     exchange-area differences (Modest / Siegel-Howell), guaranteeing reciprocity
     ``A_i F_{i->j} == A_j F_{j->i}`` and enclosure conservation
     ``sum_j F_{i->j} + F_{i->exit} + F_{i->anode} == 1`` to machine precision
     (``< 1e-14``).
   * Non-convex channels (e.g., straight bore + diverging exit cone with a
     re-entrant knee) combine exact analytic azimuthal integration with
     exact ray-visibility clipping across re-entrant vertices and quadratically
     convergent symmetric Newton-Sinkhorn enclosure balancing, achieving the
     same ``< 1e-12`` reciprocity and conservation invariants.
   * Net erosion is evaluated with sticking-weighted redeposition (supporting
     both exact multi-bounce diffuse radiosity for ``0 <= s_stick <= 1`` and
     single-flight redeposition), preserving exact mass conservation:
     ``sum(net_eroded_mass) == exit_escape_mass + anode_escape_mass``.

2. **Surface Roughness Evolution & Modulated SEE / Sputtering**
   (``evolve_surface_roughness``, ``roughness_see_suppression``,
   ``roughness_sputter_moderation``):
   Tracks per-segment RMS surface roughness ``R_a(s, t)`` relaxing with ion
   fluence toward a steady-state sputter-roughened ceramic texture:

   * Micro-cavity electron trapping SEE suppression ``f_see(R_a) in (0.55, 1.0]``
     based on the 2-D micro-trench open-sky escape factor (Pivi et al. 2008;
     Furman & Pivi 2002; Huerta et al. 2018), recovering exact clean-wall SEE
     at ``R_a = 0``.
   * Oblique-incidence sputtering roughness moderation ``f_sput(R_a, theta_inc)``
     capturing valley re-impingement and grazing-angle geometric shadowing
     (Kuestner et al. 1998), recovering exact Yamamura sputtering at ``R_a = 0``.

3. **1-D Axial Wall Thermal Solver & Neutral Thermal Accommodation**
   (``compute_plasma_wall_heat_flux``, ``solve_wall_temperature_steady``,
   ``step_wall_temperature_transient``, ``knudsen_accommodation_coefficient``,
   ``reflected_neutral_temperature_k``):
   Finite-volume axial heat conduction (with optional temperature-dependent
   ceramic conductivity ``k(T)``) + Stefan-Boltzmann radiative cooling +
   plasma heat flux deposition (ion kinetic + surface recombination + primary
   electron thermal - SEE cooling), solved via exact tridiagonal Newton-Raphson
   to machine-precision energy balance:
   ``sum(q_plasma * dA) == sum(q_rad * dA) + q_cond_ends`` (``< 1e-12 W``).
   Couples wall temperature ``T_w(s)`` to temperature-dependent Knudsen energy
   accommodation ``alpha_E(T_w)`` and reflected neutral temperature
   ``T_neutral_reflected = alpha_E * T_w + (1 - alpha_E) * T_in``.

4. **Coupled Engine & Multi-Hour Lifetime Diagnostics**
   (``WallSurfaceConfig``, ``WallSurfaceEvolution``):
   Couples roughness evolution, SEE/sputter modulation, view-factor
   redeposition, wall temperature, neutral accommodation, and 1-mm ceramic
   wall breakthrough lifetime extrapolation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, pi
from numbers import Real
from typing import Any, Literal

import numpy as np

from .cut_cell import CutCellGeometry
from .models import (
    EV_J,
    ChannelGeometry,
    PIC2DConvergenceError,
    PIC2DValidationError,
)
from .see import (
    HOBBS_WESSON_CRITICAL_YIELD_XE,
    SEEConfig,
    SEEMaterial,
    low_energy_elastic_yield,
    vaughan_yield,
)
from .see import (
    MATERIALS as SEE_MATERIALS,
)
from .sputtering import (
    MM_PER_M,
    SECONDS_PER_HOUR,
    SECONDS_PER_KHOUR,
    SPUTTER_MATERIALS,
    SputterMaterial,
    sputter_yield_m3_per_ion,
)

# Stefan-Boltzmann constant [W / (m^2 K^4)] (CODATA 2018 exact)
STEFAN_BOLTZMANN_W_M2_K4: float = 5.670374419e-8

# Xenon first ionization potential [eV] (NIST)
XENON_IONIZATION_EV: float = 12.1298

# Allowed thermal boundary condition modes
ANODE_BC_MODES = ("dirichlet", "robin", "adiabatic")
EXIT_BC_MODES = ("adiabatic", "dirichlet", "robin", "radiative")

AnodeBCMode = Literal["dirichlet", "robin", "adiabatic"]
ExitBCMode = Literal["adiabatic", "dirichlet", "robin", "radiative"]


# -- validation helpers -------------------------------------------------------------------------


def _validate_finite(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    out = float(value)
    if not isfinite(out):
        raise PIC2DValidationError(f"{name} must be finite")
    return out


def _validate_positive(name: str, value: object) -> float:
    out = _validate_finite(name, value)
    if out <= 0.0:
        raise PIC2DValidationError(f"{name} must be finite and positive")
    return out


def _validate_nonnegative(name: str, value: object) -> float:
    out = _validate_finite(name, value)
    if out < 0.0:
        raise PIC2DValidationError(f"{name} must be finite and non-negative")
    return out


def _validate_unit_interval(name: str, value: object) -> float:
    out = _validate_finite(name, value)
    if not (0.0 <= out <= 1.0):
        raise PIC2DValidationError(f"{name} must lie in [0, 1]")
    return out


def _validate_positive_int(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    out = int(value)
    if out < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return out


def _as_1d_profile(
    name: str,
    value: np.ndarray | list[float] | float,
    n: int,
    *,
    nonnegative: bool = False,
    positive: bool = False,
) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        out = np.full(n, float(arr), dtype=np.float64)
    elif arr.ndim == 1 and arr.size == n:
        out = arr.copy()
    else:
        raise PIC2DValidationError(f"{name} must be a scalar or 1-D array of length {n}")
    if not np.all(np.isfinite(out)):
        raise PIC2DValidationError(f"{name} must contain only finite values")
    if positive and np.any(out <= 0.0):
        raise PIC2DValidationError(f"{name} must be strictly positive")
    if nonnegative and np.any(out < 0.0):
        raise PIC2DValidationError(f"{name} must be non-negative")
    return out


# -- material library (aligned with sputtering.py & see.py + Graphite) --------------------------


_GRAPHITE_SPUTTER = SputterMaterial(
    name="Graphite",
    density_kg_m3=1800.0,
    threshold_ev=40.0,
    # Calibrated to POCO/pyrolytic graphite under Xe+ impact (Williams et al. 2003;
    # Doerner et al. 2003; Eckstein-Preuss 2003): Y_vol(300 eV, 0 deg) ~ 0.0060 mm^3/C.
    yield_scale_m3_per_ion=1.805e-30,
    e_ref_ev=300.0,
    p_e=1.20,
    e_peak_ev=5000.0,
    q_e=1.20,
    f_angle=2.1,
    sigma_angle=0.88,
    source=(
        "POCO/isotropic graphite under Xe+ impact calibrated to Williams et al. 2003 / "
        "Eckstein-Preuss 2003: rho = 1800 kg/m^3, E_th = 40 eV, "
        "Y_vol(300 eV, 0 deg) ~ 0.0060 mm^3/C"
    ),
)

_GRAPHITE_SEE = SEEMaterial(
    name="Graphite",
    delta_max=1.00,
    energy_max_ev=300.0,
    energy_threshold_ev=15.0,
    k_rise=0.56,
    k_fall=0.25,
    smoothness=0.8,
    elastic_fraction=0.05,
    inelastic_fraction=0.10,
    low_energy_elastic_peak=0.25,
    low_energy_elastic_peak_ev=8.0,
    low_energy_elastic_threshold_ev=0.0,
    low_energy_elastic_decay_ev=12.0,
    source=(
        "POCO/isotropic graphite low-SEE wall preset (Bruining / Kollath / Goebel & Katz "
        "Hall-thruster graphite guard-ring literature): delta_max ~ 1.0 at 300 eV"
    ),
)


@dataclass(frozen=True, slots=True)
class WallSurfaceMaterial:
    """Coupled sputter, SEE, roughness, thermal, and accommodation properties of a wall material."""

    name: str
    sputter: SputterMaterial
    see: SEEMaterial
    # Thermal properties
    thermal_conductivity_w_m_k: float
    k_ref_temp_k: float
    k_temp_exponent: float
    specific_heat_j_kg_k: float
    emissivity: float
    # Sputter redeposition
    sticking_coefficient: float
    # Surface roughness evolution & SEE/sputter modulation
    initial_roughness_m: float
    saturated_roughness_m: float
    roughness_fluence_m2: float
    texture_wavelength_m: float
    see_suppression_floor: float
    see_cavity_factor: float
    sputter_reimp_floor: float
    sputter_normal_factor: float
    sputter_shade_floor: float
    sputter_shade_factor: float
    # Neutral thermal accommodation (Knudsen)
    accommodation_asymptote: float
    accommodation_trap_temp_k: float
    # Surface ion recombination heating (E_ionize - work_function)
    recombination_energy_ev: float
    source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PIC2DValidationError("wall material name must be a non-empty string")
        if not isinstance(self.sputter, SputterMaterial):
            raise PIC2DValidationError("sputter must be a SputterMaterial")
        if not isinstance(self.see, SEEMaterial):
            raise PIC2DValidationError("see must be an SEEMaterial")
        for attr in (
            "thermal_conductivity_w_m_k",
            "k_ref_temp_k",
            "specific_heat_j_kg_k",
            "roughness_fluence_m2",
            "texture_wavelength_m",
            "see_cavity_factor",
            "sputter_normal_factor",
            "sputter_shade_factor",
            "accommodation_trap_temp_k",
        ):
            _validate_positive(f"wall material {self.name}.{attr}", getattr(self, attr))
        for attr in (
            "k_temp_exponent",
            "initial_roughness_m",
            "saturated_roughness_m",
            "recombination_energy_ev",
        ):
            _validate_nonnegative(f"wall material {self.name}.{attr}", getattr(self, attr))
        _validate_unit_interval(f"wall material {self.name}.emissivity", self.emissivity)
        if self.emissivity <= 0.0:
            raise PIC2DValidationError(f"wall material {self.name}.emissivity must be positive")
        _validate_unit_interval(
            f"wall material {self.name}.sticking_coefficient", self.sticking_coefficient
        )
        _validate_unit_interval(
            f"wall material {self.name}.see_suppression_floor", self.see_suppression_floor
        )
        if not (0.55 < self.see_suppression_floor < 1.0):
            raise PIC2DValidationError(
                f"wall material {self.name}.see_suppression_floor must lie in (0.55, 1.0)"
            )
        for attr in ("sputter_reimp_floor", "sputter_shade_floor", "accommodation_asymptote"):
            val = _validate_unit_interval(f"wall material {self.name}.{attr}", getattr(self, attr))
            if not (0.0 < val < 1.0):
                raise PIC2DValidationError(
                    f"wall material {self.name}.{attr} must lie in (0, 1)"
                )

    @property
    def density_kg_m3(self) -> float:
        return self.sputter.density_kg_m3

    def conductivity_at(self, temp_k: np.ndarray | float, *, temp_dependent: bool = True) -> np.ndarray:
        """Thermal conductivity ``k(T)`` in ``W / (m K)``."""

        t = np.asarray(temp_k, dtype=np.float64)
        if not temp_dependent or self.k_temp_exponent == 0.0:
            return np.full_like(t, self.thermal_conductivity_w_m_k, dtype=np.float64)
        t_safe = np.clip(t, 150.0, 3000.0)
        return self.thermal_conductivity_w_m_k * np.power(
            self.k_ref_temp_k / t_safe, self.k_temp_exponent
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "density_kg_m3": self.density_kg_m3,
            "sputter": self.sputter.to_dict(),
            "see": self.see.to_dict(),
            "thermal_conductivity_w_m_k": self.thermal_conductivity_w_m_k,
            "k_ref_temp_k": self.k_ref_temp_k,
            "k_temp_exponent": self.k_temp_exponent,
            "specific_heat_j_kg_k": self.specific_heat_j_kg_k,
            "emissivity": self.emissivity,
            "sticking_coefficient": self.sticking_coefficient,
            "initial_roughness_m": self.initial_roughness_m,
            "saturated_roughness_m": self.saturated_roughness_m,
            "roughness_fluence_m2": self.roughness_fluence_m2,
            "texture_wavelength_m": self.texture_wavelength_m,
            "see_suppression_floor": self.see_suppression_floor,
            "see_cavity_factor": self.see_cavity_factor,
            "sputter_reimp_floor": self.sputter_reimp_floor,
            "sputter_normal_factor": self.sputter_normal_factor,
            "sputter_shade_floor": self.sputter_shade_floor,
            "sputter_shade_factor": self.sputter_shade_factor,
            "accommodation_asymptote": self.accommodation_asymptote,
            "accommodation_trap_temp_k": self.accommodation_trap_temp_k,
            "recombination_energy_ev": self.recombination_energy_ev,
            "source": self.source,
        }


WALL_SURFACE_MATERIALS: dict[str, WallSurfaceMaterial] = {
    "Al2O3": WallSurfaceMaterial(
        name="Al2O3",
        sputter=SPUTTER_MATERIALS["Al2O3"],
        see=SEE_MATERIALS["Al2O3"],
        # Sintered 99.5% alumina: k ~ 20 W/(m K) at 500 K, declining ~ T^-0.85 to ~10 W/(m K) at 1000 K
        thermal_conductivity_w_m_k=20.0,
        k_ref_temp_k=500.0,
        k_temp_exponent=0.85,
        specific_heat_j_kg_k=950.0,
        emissivity=0.70,
        sticking_coefficient=0.80,
        initial_roughness_m=0.25e-6,
        saturated_roughness_m=1.80e-6,
        roughness_fluence_m2=5.0e22,
        texture_wavelength_m=2.0e-6,
        see_suppression_floor=0.62,
        see_cavity_factor=1.00,
        sputter_reimp_floor=0.85,
        sputter_normal_factor=0.25,
        sputter_shade_floor=0.45,
        sputter_shade_factor=0.55,
        accommodation_asymptote=0.55,
        accommodation_trap_temp_k=450.0,
        recombination_energy_ev=XENON_IONIZATION_EV - 4.5,
        source=(
            "99.5% sintered Al2O3 (Brandt 2016 CFT ceramic): sputtering aligned with "
            "SPUTTER_MATERIALS['Al2O3'], SEE with SEE_MATERIALS['Al2O3'], thermal properties "
            "per Touloukian/NIST alumina 300-1100 K, roughness trapping per Pivi 2008 / Huerta 2018"
        ),
    ),
    "BN": WallSurfaceMaterial(
        name="BN",
        sputter=SPUTTER_MATERIALS["BN"],
        see=SEE_MATERIALS["BN"],
        # Hot-pressed h-BN (HBC/HP grade): k ~ 25 W/(m K) at 500 K, modest T^-0.25 decline
        thermal_conductivity_w_m_k=25.0,
        k_ref_temp_k=500.0,
        k_temp_exponent=0.25,
        specific_heat_j_kg_k=1250.0,
        emissivity=0.80,
        sticking_coefficient=0.75,
        initial_roughness_m=0.40e-6,
        saturated_roughness_m=2.50e-6,
        roughness_fluence_m2=3.0e22,
        texture_wavelength_m=2.0e-6,
        see_suppression_floor=0.60,
        see_cavity_factor=1.05,
        sputter_reimp_floor=0.84,
        sputter_normal_factor=0.28,
        sputter_shade_floor=0.42,
        sputter_shade_factor=0.60,
        accommodation_asymptote=0.58,
        accommodation_trap_temp_k=480.0,
        recombination_energy_ev=XENON_IONIZATION_EV - 4.5,
        source=(
            "Hot-pressed Boron Nitride (HBC/HP grade): sputtering aligned with "
            "SPUTTER_MATERIALS['BN'], SEE with SEE_MATERIALS['BN'], thermal properties "
            "per Saint-Gobain/Touloukian h-BN 300-1100 K, roughness trapping per Huerta 2018"
        ),
    ),
    "Graphite": WallSurfaceMaterial(
        name="Graphite",
        sputter=_GRAPHITE_SPUTTER,
        see=_GRAPHITE_SEE,
        # POCO / isotropic graphite: k ~ 85 W/(m K) at 500 K, mild T^-0.35 decline
        thermal_conductivity_w_m_k=85.0,
        k_ref_temp_k=500.0,
        k_temp_exponent=0.35,
        specific_heat_j_kg_k=1100.0,
        emissivity=0.85,
        sticking_coefficient=0.90,
        initial_roughness_m=0.30e-6,
        saturated_roughness_m=1.50e-6,
        roughness_fluence_m2=8.0e22,
        texture_wavelength_m=2.0e-6,
        see_suppression_floor=0.65,
        see_cavity_factor=0.95,
        sputter_reimp_floor=0.86,
        sputter_normal_factor=0.22,
        sputter_shade_floor=0.48,
        sputter_shade_factor=0.50,
        accommodation_asymptote=0.62,
        accommodation_trap_temp_k=420.0,
        recombination_energy_ev=XENON_IONIZATION_EV - 4.6,
        source=(
            "POCO/isotropic graphite (Hall/HEMPT magnetically shielded channel wall): "
            "low-sputter Xe+ yield per Williams/Doerner 2003, low SEE, high k and emissivity"
        ),
    ),
}

_WALL_MATERIAL_LOOKUP: dict[str, WallSurfaceMaterial] = {
    key.lower(): mat for key, mat in WALL_SURFACE_MATERIALS.items()
}


def resolve_wall_surface_material(name: str | WallSurfaceMaterial) -> WallSurfaceMaterial:
    """Case-insensitive lookup of a built-in ``WallSurfaceMaterial`` (or pass-through)."""

    if isinstance(name, WallSurfaceMaterial):
        return name
    if not isinstance(name, str):
        raise PIC2DValidationError(
            f"wall material must be a string or WallSurfaceMaterial, not {type(name).__name__}"
        )
    key = name.strip().lower()
    if key not in _WALL_MATERIAL_LOOKUP:
        raise PIC2DValidationError(
            f"unknown wall surface material {name!r}; expected one of "
            f"{sorted(WALL_SURFACE_MATERIALS)}"
        )
    return _WALL_MATERIAL_LOOKUP[key]


# -- 1. Exact axisymmetric view-factor matrix & sputter redeposition -----------------------------


def _coaxial_disk_exchange_area(
    r1: np.ndarray | float,
    r2: np.ndarray | float,
    h: np.ndarray | float,
) -> np.ndarray:
    """Exact exchange area ``A_1 F_{1->2} = A_2 F_{2->1}`` between coaxial parallel disks.

    Uses the rationalized cancellation-free form::

        G(r1, r2, h) = 2 pi r1^2 r2^2 / (X + sqrt((r1^2 - r2^2)^2 + 2 h^2 (r1^2 + r2^2) + h^4))

    where ``X = r1^2 + r2^2 + h^2``, accurate to machine precision for all ``h >= 0``.
    """

    r1_sq = np.asarray(r1, dtype=np.float64) ** 2
    r2_sq = np.asarray(r2, dtype=np.float64) ** 2
    h_sq = np.asarray(h, dtype=np.float64) ** 2
    x = r1_sq + r2_sq + h_sq
    disc = np.sqrt((r1_sq - r2_sq) ** 2 + 2.0 * h_sq * (r1_sq + r2_sq) + h_sq * h_sq)
    return (2.0 * pi * r1_sq * r2_sq) / (x + disc)


def _analytic_azimuthal_integrals(
    a: np.ndarray,
    b: np.ndarray,
    delta2: np.ndarray,
    c_lim: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact antiderivatives ``I_m = int_{phi_0}^{pi} (a - b cos(phi))^{-m} dphi`` for ``m=0,1,2``.

    Here ``phi_0 = arccos(clip(c_lim, -1, 1))`` and ``delta2 = a^2 - b^2 > 0``.
    """

    c_clamped = np.clip(c_lim, -1.0, 1.0)
    phi0 = np.arccos(c_clamped)
    sin_phi0 = np.sqrt(np.maximum(1.0 - c_clamped * c_clamped, 0.0))
    delta = np.sqrt(np.maximum(delta2, 1.0e-300))

    sin_half = np.sqrt(np.maximum(0.5 * (1.0 - c_clamped), 0.0))
    cos_half = np.sqrt(np.maximum(0.5 * (1.0 + c_clamped), 0.0))
    psi0 = 2.0 * np.arctan2(
        np.sqrt(a + b) * sin_half,
        np.sqrt(np.maximum(a - b, 0.0)) * cos_half,
    )
    dpsi = pi - psi0

    i0 = pi - phi0
    i1 = dpsi / delta
    d0 = np.maximum(a - b * c_clamped, 1.0e-300)
    i2 = (a * dpsi) / (delta * delta2) - (b * sin_phi0) / (delta2 * d0)
    return i0, i1, i2


def _symmetric_enclosure_balance(
    exchange: np.ndarray,
    areas: np.ndarray,
    *,
    tol: float = 1.0e-14,
    max_iter: int = 25,
) -> np.ndarray:
    """Balance symmetric exchange matrix ``E`` to exact row sums ``E @ 1 == areas``.

    Solves ``d * (E @ d) = areas`` by exact Newton-Raphson with positivity
    backtracking so that ``E_bal = diag(d) @ E @ diag(d)`` preserves exact
    symmetry, non-negativity, zero diagonal entries on flat end disks, and
    satisfies ``sum_b E_bal[a, b] == areas[a]`` to ``< 1e-14``.
    """

    m = areas.size
    e_sym = 0.5 * (exchange + exchange.T)
    d = np.ones(m, dtype=np.float64)

    for _ in range(max_iter):
        ed = e_sym @ d
        res = d * ed - areas
        if float(np.max(np.abs(res / areas))) <= tol:
            break
        jac = np.diag(ed) + d[:, None] * e_sym
        try:
            step = np.linalg.solve(jac, -res)
        except np.linalg.LinAlgError:
            # Fallback to multiplicative Sinkhorn step if ill-conditioned
            d = np.sqrt(d * (areas / np.maximum(ed, 1.0e-300)))
            continue
        alpha = 1.0
        while alpha > 1.0e-8 and np.any(d + alpha * step <= 0.0):
            alpha *= 0.5
        d = d + alpha * step

    e_bal = (d[:, None] * e_sym) * d[None, :]
    e_bal = 0.5 * (e_bal + e_bal.T)
    return np.maximum(e_bal, 0.0)


@dataclass(frozen=True, slots=True)
class CylindricalViewFactors:
    """Axisymmetric diffuse view-factor matrix and enclosure metrics for a channel."""

    z_nodes_m: np.ndarray
    r_nodes_m: np.ndarray
    wall_area_m2: np.ndarray
    anode_area_m2: float
    exit_area_m2: float
    wall_to_wall: np.ndarray
    wall_to_anode: np.ndarray
    wall_to_exit: np.ndarray
    anode_to_exit: float
    exit_to_anode: float
    is_convex: bool
    max_conservation_error: float
    max_reciprocity_error: float

    @property
    def n_segments(self) -> int:
        return int(self.wall_area_m2.size)

    @property
    def segment_z_mid_m(self) -> np.ndarray:
        return 0.5 * (self.z_nodes_m[:-1] + self.z_nodes_m[1:])

    @property
    def segment_r_mid_m(self) -> np.ndarray:
        return 0.5 * (self.r_nodes_m[:-1] + self.r_nodes_m[1:])

    @property
    def segment_slant_length_m(self) -> np.ndarray:
        return np.hypot(np.diff(self.r_nodes_m), np.diff(self.z_nodes_m))

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_segments": self.n_segments,
            "total_wall_area_m2": float(np.sum(self.wall_area_m2)),
            "anode_area_m2": self.anode_area_m2,
            "exit_area_m2": self.exit_area_m2,
            "anode_to_exit": self.anode_to_exit,
            "exit_to_anode": self.exit_to_anode,
            "mean_wall_reintercept_fraction": float(np.mean(np.sum(self.wall_to_wall, axis=1))),
            "is_convex": self.is_convex,
            "max_conservation_error": self.max_conservation_error,
            "max_reciprocity_error": self.max_reciprocity_error,
        }


def compute_cylindrical_view_factors(
    z_nodes_m: np.ndarray | list[float],
    r_nodes_m: np.ndarray | list[float],
    *,
    quadrature_order: int = 12,
) -> CylindricalViewFactors:
    """Compute exact axisymmetric cosine-lobe view factors for a piecewise-linear channel.

    Parameters
    ----------
    z_nodes_m:
        Strictly increasing axial coordinates ``[z_0, z_1, ..., z_N]`` in meters
        (length ``N + 1``, ``N >= 1``). ``z_0`` is the anode plane; ``z_N`` is
        the channel exit plane.
    r_nodes_m:
        Strictly positive wall radii ``[r_0, r_1, ..., r_N]`` in meters at each
        axial node (length ``N + 1``).
    quadrature_order:
        Gauss-Legendre order used ONLY on pairs separated by a re-entrant knee
        in non-convex channels (e.g., straight bore + diverging exit cone).
        Convex channels (straight, converging, diverging) use exact closed-form
        coaxial-disk algebra independent of ``quadrature_order``.
    """

    z = np.asarray(z_nodes_m, dtype=np.float64)
    r = np.asarray(r_nodes_m, dtype=np.float64)
    if z.ndim != 1 or r.ndim != 1 or z.size != r.size or z.size < 2:
        raise PIC2DValidationError(
            "z_nodes_m and r_nodes_m must be 1-D arrays of equal length >= 2"
        )
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(r))):
        raise PIC2DValidationError("z_nodes_m and r_nodes_m must be finite")
    if np.any(np.diff(z) <= 0.0):
        raise PIC2DValidationError("z_nodes_m must be strictly increasing")
    if np.any(r <= 0.0):
        raise PIC2DValidationError("r_nodes_m must be strictly positive")
    n_q = _validate_positive_int("quadrature_order", quadrature_order, minimum=2)

    n = z.size - 1
    dz = np.diff(z)
    dr = np.diff(r)
    slopes = dr / dz
    wall_area = pi * (r[:-1] + r[1:]) * np.hypot(dr, dz)
    disk_area = pi * (r * r)

    # Exact coaxial-disk exchange matrix G[a, b] = A_{D_a} F_{D_a -> D_b}
    g_mat = _coaxial_disk_exchange_area(r[:, None], r[None, :], np.abs(z[:, None] - z[None, :]))

    # An axisymmetric channel interior is convex iff R(z) is concave (slopes non-increasing).
    slope_scale = max(1.0, float(np.max(np.abs(slopes))))
    reentrant = [k for k in range(1, n) if slopes[k] > slopes[k - 1] + 1.0e-12 * slope_scale]
    is_convex = len(reentrant) == 0

    if is_convex:
        # Exact closed-form coaxial-disk difference algebra (zero quadrature error).
        e_ww = np.zeros((n, n), dtype=np.float64)
        idx = np.arange(n)
        e_ww[idx, idx] = wall_area - disk_area[:-1] - disk_area[1:] + 2.0 * g_mat[idx, idx + 1]
        for i in range(n):
            j_slice = slice(i + 1, n)
            vals = (
                g_mat[i + 1, j_slice]
                - g_mat[i, j_slice]
                - g_mat[i + 1, i + 2 : n + 1]
                + g_mat[i, i + 2 : n + 1]
            )
            vals = np.maximum(vals, 0.0)
            e_ww[i, j_slice] = vals
            e_ww[j_slice, i] = vals
        e_ww[idx, idx] = np.maximum(e_ww[idx, idx], 0.0)

        e_an = np.maximum(g_mat[:-1, 0] - g_mat[1:, 0], 0.0)
        e_ex = np.maximum(g_mat[1:, n] - g_mat[:-1, n], 0.0)
        e_ae = float(g_mat[0, n])
    else:
        # Non-convex channel: exact closed-form on every locally convex pair, exact analytic
        # azimuthal visibility integral + Gauss-Legendre on pairs straddling re-entrant knees,
        # followed by exact symmetric Newton-Sinkhorn enclosure balancing.
        e_full = np.zeros((n + 2, n + 2), dtype=np.float64)
        idx = np.arange(n)
        e_full[idx, idx] = np.maximum(
            wall_area - disk_area[:-1] - disk_area[1:] + 2.0 * g_mat[idx, idx + 1],
            0.0,
        )

        xi, wi = np.polynomial.legendre.leggauss(n_q)
        u_q = 0.5 * (xi + 1.0)
        w_q = 0.5 * wi

        def _has_reentrant(idx_lo: int, idx_hi: int) -> bool:
            return any(idx_lo < k < idx_hi for k in reentrant)

        for i in range(n):
            z1 = z[i] + dz[i] * u_q
            r1 = r[i] + dr[i] * u_q
            w1 = dz[i] * w_q
            wr1 = w1 * r1

            for j in range(i + 1, n):
                if not _has_reentrant(i, j + 1):
                    val = float(
                        max(
                            g_mat[i + 1, j]
                            - g_mat[i, j]
                            - g_mat[i + 1, j + 1]
                            + g_mat[i, j + 1],
                            0.0,
                        )
                    )
                else:
                    z2 = z[j] + dz[j] * u_q
                    r2 = r[j] + dr[j] * u_q
                    w2 = dz[j] * w_q
                    wr2 = w2 * r2

                    r1_2d = r1[:, None]
                    r2_2d = r2[None, :]
                    dz_2d = z2[None, :] - z1[:, None]
                    p1 = r1_2d + slopes[i] * dz_2d
                    p2 = r2_2d - slopes[j] * dz_2d
                    c_max = np.minimum(p1 / r2_2d, p2 / r1_2d)
                    for k in reentrant:
                        if i < k < j + 1:
                            tk = (z[k] - z1[:, None]) / dz_2d
                            ck = (
                                r[k] * r[k]
                                - (1.0 - tk) ** 2 * (r1_2d * r1_2d)
                                - (tk * tk) * (r2_2d * r2_2d)
                            ) / (2.0 * tk * (1.0 - tk) * r1_2d * r2_2d)
                            c_max = np.minimum(c_max, ck)
                    visible = c_max > -1.0 + 1.0e-15
                    a = r1_2d * r1_2d + r2_2d * r2_2d + dz_2d * dz_2d
                    b = 2.0 * r1_2d * r2_2d
                    delta2 = (
                        (r1_2d * r1_2d - r2_2d * r2_2d) ** 2
                        + 2.0 * (dz_2d * dz_2d) * (r1_2d * r1_2d + r2_2d * r2_2d)
                        + dz_2d**4
                    )
                    i0, i1, i2 = _analytic_azimuthal_integrals(a, b, delta2, c_max)
                    alpha1 = p1 - a / (2.0 * r1_2d)
                    alpha2 = p2 - a / (2.0 * r2_2d)
                    beta1 = 1.0 / (2.0 * r1_2d)
                    beta2 = 1.0 / (2.0 * r2_2d)
                    c0 = alpha1 * alpha2
                    c1 = alpha1 * beta2 + alpha2 * beta1
                    c2 = beta1 * beta2
                    kern = np.where(
                        visible,
                        np.maximum((2.0 / pi) * (c0 * i2 + c1 * i1 + c2 * i0), 0.0),
                        0.0,
                    )
                    val = 2.0 * pi * float(np.sum(wr1[:, None] * wr2[None, :] * kern))
                e_full[i, j] = val
                e_full[j, i] = val

            # Wall-to-anode (node 0)
            if not _has_reentrant(0, i + 1):
                val_an = float(max(g_mat[i, 0] - g_mat[i + 1, 0], 0.0))
            else:
                rho = r[0] * np.sqrt(u_q)
                w_rho = 0.5 * (r[0] * r[0]) * w_q
                r1_2d = r1[:, None]
                rho_2d = rho[None, :]
                dz_2d = z[0] - z1[:, None]
                p1 = r1_2d + slopes[i] * dz_2d
                c_max = p1 / rho_2d
                for k in reentrant:
                    if 0 < k < i + 1:
                        tk = (z[k] - z1[:, None]) / dz_2d
                        ck = (
                            r[k] * r[k]
                            - (1.0 - tk) ** 2 * (r1_2d * r1_2d)
                            - (tk * tk) * (rho_2d * rho_2d)
                        ) / (2.0 * tk * (1.0 - tk) * r1_2d * rho_2d)
                        c_max = np.minimum(c_max, ck)
                visible = c_max > -1.0 + 1.0e-15
                a = r1_2d * r1_2d + rho_2d * rho_2d + dz_2d * dz_2d
                b = 2.0 * r1_2d * rho_2d
                delta2 = (
                    (r1_2d * r1_2d - rho_2d * rho_2d) ** 2
                    + 2.0 * (dz_2d * dz_2d) * (r1_2d * r1_2d + rho_2d * rho_2d)
                    + dz_2d**4
                )
                _, i1, i2 = _analytic_azimuthal_integrals(a, b, delta2, c_max)
                alpha1 = p1 - a / (2.0 * r1_2d)
                beta1 = 1.0 / (2.0 * r1_2d)
                kern = np.where(
                    visible,
                    np.maximum((2.0 / pi) * np.abs(dz_2d) * (alpha1 * i2 + beta1 * i1), 0.0),
                    0.0,
                )
                val_an = 2.0 * pi * float(np.sum(wr1[:, None] * w_rho[None, :] * kern))
            e_full[i, n] = val_an
            e_full[n, i] = val_an

            # Wall-to-exit (node n)
            if not _has_reentrant(i, n):
                val_ex = float(max(g_mat[i + 1, n] - g_mat[i, n], 0.0))
            else:
                rho = r[n] * np.sqrt(u_q)
                w_rho = 0.5 * (r[n] * r[n]) * w_q
                r1_2d = r1[:, None]
                rho_2d = rho[None, :]
                dz_2d = z[n] - z1[:, None]
                p1 = r1_2d + slopes[i] * dz_2d
                c_max = p1 / rho_2d
                for k in reentrant:
                    if i < k < n:
                        tk = (z[k] - z1[:, None]) / dz_2d
                        ck = (
                            r[k] * r[k]
                            - (1.0 - tk) ** 2 * (r1_2d * r1_2d)
                            - (tk * tk) * (rho_2d * rho_2d)
                        ) / (2.0 * tk * (1.0 - tk) * r1_2d * rho_2d)
                        c_max = np.minimum(c_max, ck)
                visible = c_max > -1.0 + 1.0e-15
                a = r1_2d * r1_2d + rho_2d * rho_2d + dz_2d * dz_2d
                b = 2.0 * r1_2d * rho_2d
                delta2 = (
                    (r1_2d * r1_2d - rho_2d * rho_2d) ** 2
                    + 2.0 * (dz_2d * dz_2d) * (r1_2d * r1_2d + rho_2d * rho_2d)
                    + dz_2d**4
                )
                _, i1, i2 = _analytic_azimuthal_integrals(a, b, delta2, c_max)
                alpha1 = p1 - a / (2.0 * r1_2d)
                beta1 = 1.0 / (2.0 * r1_2d)
                kern = np.where(
                    visible,
                    np.maximum((2.0 / pi) * np.abs(dz_2d) * (alpha1 * i2 + beta1 * i1), 0.0),
                    0.0,
                )
                val_ex = 2.0 * pi * float(np.sum(wr1[:, None] * w_rho[None, :] * kern))
            e_full[i, n + 1] = val_ex
            e_full[n + 1, i] = val_ex

        # Anode-to-exit disk-disk exchange
        rho1 = r[0] * np.sqrt(u_q)
        w_rho1 = 0.5 * (r[0] * r[0]) * w_q
        rho2 = r[n] * np.sqrt(u_q)
        w_rho2 = 0.5 * (r[n] * r[n]) * w_q
        r1_2d = rho1[:, None]
        r2_2d = rho2[None, :]
        h_tot = float(z[n] - z[0])
        c_max = np.ones((n_q, n_q), dtype=np.float64)
        for k in reentrant:
            tk = float((z[k] - z[0]) / h_tot)
            ck = (
                r[k] * r[k]
                - (1.0 - tk) ** 2 * (r1_2d * r1_2d)
                - (tk * tk) * (r2_2d * r2_2d)
            ) / (2.0 * tk * (1.0 - tk) * r1_2d * r2_2d)
            c_max = np.minimum(c_max, ck)
        visible = c_max > -1.0 + 1.0e-15
        a = r1_2d * r1_2d + r2_2d * r2_2d + h_tot * h_tot
        b = 2.0 * r1_2d * r2_2d
        delta2 = (
            (r1_2d * r1_2d - r2_2d * r2_2d) ** 2
            + 2.0 * (h_tot * h_tot) * (r1_2d * r1_2d + r2_2d * r2_2d)
            + h_tot**4
        )
        _, _, i2 = _analytic_azimuthal_integrals(a, b, delta2, c_max)
        kern = np.where(visible, np.maximum((2.0 / pi) * (h_tot * h_tot) * i2, 0.0), 0.0)
        val_ae = 2.0 * pi * float(np.sum(w_rho1[:, None] * w_rho2[None, :] * kern))
        e_full[n, n + 1] = val_ae
        e_full[n + 1, n] = val_ae

        areas_all = np.concatenate([wall_area, [disk_area[0], disk_area[n]]])
        e_bal = _symmetric_enclosure_balance(e_full, areas_all)
        e_ww = e_bal[:n, :n]
        e_an = e_bal[:n, n]
        e_ex = e_bal[:n, n + 1]
        e_ae = float(e_bal[n, n + 1])

    f_ww = e_ww / wall_area[:, None]
    f_an = e_an / wall_area
    f_ex = e_ex / wall_area
    anode_area = float(disk_area[0])
    exit_area = float(disk_area[n])
    f_an_ex = e_ae / anode_area
    f_ex_an = e_ae / exit_area

    row_sums = np.sum(f_ww, axis=1) + f_an + f_ex
    anode_sum = float(np.sum(e_an) + e_ae) / anode_area
    exit_sum = float(np.sum(e_ex) + e_ae) / exit_area
    max_cons_err = float(
        max(
            float(np.max(np.abs(row_sums - 1.0))),
            abs(anode_sum - 1.0),
            abs(exit_sum - 1.0),
        )
    )
    recip_diff = np.abs(wall_area[:, None] * f_ww - wall_area[None, :] * f_ww.T)
    max_recip_err = float(np.max(recip_diff)) if recip_diff.size else 0.0

    return CylindricalViewFactors(
        z_nodes_m=z.copy(),
        r_nodes_m=r.copy(),
        wall_area_m2=wall_area,
        anode_area_m2=anode_area,
        exit_area_m2=exit_area,
        wall_to_wall=f_ww,
        wall_to_anode=f_an,
        wall_to_exit=f_ex,
        anode_to_exit=float(f_an_ex),
        exit_to_anode=float(f_ex_an),
        is_convex=is_convex,
        max_conservation_error=max_cons_err,
        max_reciprocity_error=max_recip_err,
    )


def view_factors_from_channel_geometry(
    geometry: ChannelGeometry,
    nz: int,
    *,
    quadrature_order: int = 12,
) -> CylindricalViewFactors:
    """Build exact view factors on ``nz`` uniform axial bins of a ``ChannelGeometry``."""

    if not isinstance(geometry, ChannelGeometry):
        raise PIC2DValidationError("geometry must be a ChannelGeometry instance")
    n_bins = _validate_positive_int("nz", nz, minimum=1)
    z_nodes = np.linspace(geometry.z_min_m, geometry.z_max_m, n_bins + 1, dtype=np.float64)
    # Continuous channel radius up to the exit plane (ignoring any plume jump at z == z_max_m)
    if geometry.cone_start_z_m >= geometry.z_max_m:
        r_nodes = np.full_like(z_nodes, geometry.bore_radius_m, dtype=np.float64)
    else:
        slope = (geometry.exit_radius_m - geometry.bore_radius_m) / (
            geometry.z_max_m - geometry.cone_start_z_m
        )
        r_nodes = geometry.bore_radius_m + slope * np.clip(
            z_nodes - geometry.cone_start_z_m,
            0.0,
            geometry.z_max_m - geometry.cone_start_z_m,
        )
    return compute_cylindrical_view_factors(z_nodes, r_nodes, quadrature_order=quadrature_order)


def view_factors_from_cut_cell(
    cut_geom: CutCellGeometry,
    *,
    quadrature_order: int = 12,
) -> CylindricalViewFactors:
    """Build exact view factors directly from ``CutCellGeometry`` channel wall segments."""

    if not isinstance(cut_geom, CutCellGeometry):
        raise PIC2DValidationError("cut_geom must be a CutCellGeometry instance")
    geom = cut_geom.grid.geometry
    n_chan = (
        round(geom.channel_length_m / cut_geom.grid.dz_m)
        if geom.has_plume
        else cut_geom.grid.axial_cells
    )
    z_nodes = np.concatenate(
        [cut_geom.wall_segment_z0[:n_chan], [cut_geom.wall_segment_z1[n_chan - 1]]]
    )
    r_nodes = np.concatenate(
        [cut_geom.wall_segment_r0[:n_chan], [cut_geom.wall_segment_r1[n_chan - 1]]]
    )
    return compute_cylindrical_view_factors(z_nodes, r_nodes, quadrature_order=quadrature_order)


@dataclass(frozen=True, slots=True)
class SputterRedepositionResult:
    """Result of axisymmetric view-factor sputter redeposition evaluation."""

    gross_erosion_m_s: np.ndarray
    redeposited_flux_m_s: np.ndarray
    net_erosion_m_s: np.ndarray
    radiosity_vol_m3_s: np.ndarray
    gross_vol_m3_s: np.ndarray
    redeposited_vol_m3_s: np.ndarray
    net_vol_m3_s: np.ndarray
    exit_escape_vol_m3_s: float
    anode_escape_vol_m3_s: float
    gross_mass_kg_s: float | None
    net_mass_kg_s: float | None
    exit_escape_mass_kg_s: float | None
    anode_escape_mass_kg_s: float | None
    redeposition_fraction: float
    local_redeposition_fraction: np.ndarray
    mass_balance_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_gross_vol_m3_s": float(np.sum(self.gross_vol_m3_s)),
            "total_redeposited_vol_m3_s": float(np.sum(self.redeposited_vol_m3_s)),
            "total_net_vol_m3_s": float(np.sum(self.net_vol_m3_s)),
            "exit_escape_vol_m3_s": self.exit_escape_vol_m3_s,
            "anode_escape_vol_m3_s": self.anode_escape_vol_m3_s,
            "gross_mass_kg_s": self.gross_mass_kg_s,
            "net_mass_kg_s": self.net_mass_kg_s,
            "exit_escape_mass_kg_s": self.exit_escape_mass_kg_s,
            "anode_escape_mass_kg_s": self.anode_escape_mass_kg_s,
            "redeposition_fraction": self.redeposition_fraction,
            "mass_balance_error": self.mass_balance_error,
        }


def evaluate_sputter_redeposition(
    gross_erosion_m_s: np.ndarray | list[float] | float,
    view_factors: CylindricalViewFactors,
    sticking_coefficient: np.ndarray | list[float] | float = 1.0,
    *,
    density_kg_m3: float | None = None,
    multi_bounce: bool = True,
) -> SputterRedepositionResult:
    """Evaluate sticking-weighted sputter redeposition and net erosion along the channel.

    Parameters
    ----------
    gross_erosion_m_s:
        Gross Yamamura erosion velocity ``Gamma_sput`` in ``m / s`` per wall segment
        (equivalently volumetric sputter flux in ``m^3 / (m^2 s)``).
    view_factors:
        Precomputed ``CylindricalViewFactors`` for the same ``N`` segments.
    sticking_coefficient:
        Scalar or length-``N`` sticking probability ``s_stick in [0, 1]``.
    density_kg_m3:
        Optional wall mass density for reporting mass rates in ``kg / s``.
    multi_bounce:
        If ``True`` (default), non-sticking sputtered atoms reflect diffusely
        according to the radiosity balance
        ``(I - diag(1 - s) F^T) V_out = V_gross``, guaranteeing exact mass
        conservation ``sum(V_net) == V_exit + V_anode`` for all ``s in [0, 1]``.
        When ``s == 1.0``, single-bounce and multi-bounce are algebraically
        identical: ``V_redep_i = sum_k F_{k->i} V_gross_k``.
    """

    if not isinstance(view_factors, CylindricalViewFactors):
        raise PIC2DValidationError("view_factors must be a CylindricalViewFactors instance")
    n = view_factors.n_segments
    gross = _as_1d_profile("gross_erosion_m_s", gross_erosion_m_s, n, nonnegative=True)
    stick = _as_1d_profile("sticking_coefficient", sticking_coefficient, n, nonnegative=True)
    if np.any(stick > 1.0):
        raise PIC2DValidationError("sticking_coefficient entries must lie in [0, 1]")
    if density_kg_m3 is not None:
        density = _validate_positive("density_kg_m3", density_kg_m3)
    else:
        density = None

    area = view_factors.wall_area_m2
    f_ww = view_factors.wall_to_wall
    gross_vol = gross * area

    if multi_bounce and np.any(stick < 1.0):
        # Diffuse radiosity: V_out = V_gross + (1 - s) * (F^T @ V_out)
        mat = np.eye(n, dtype=np.float64) - ((1.0 - stick)[:, None] * f_ww.T)
        radiosity_vol = np.linalg.solve(mat, gross_vol)
        radiosity_vol = np.maximum(radiosity_vol, 0.0)
    else:
        radiosity_vol = gross_vol.copy()

    incident_vol = f_ww.T @ radiosity_vol
    redep_vol = stick * incident_vol
    net_vol = gross_vol - redep_vol

    redep_flux = redep_vol / area
    net_flux = net_vol / area

    exit_vol = float(np.dot(view_factors.wall_to_exit, radiosity_vol))
    anode_vol = float(np.dot(view_factors.wall_to_anode, radiosity_vol))

    total_gross = float(np.sum(gross_vol))
    total_redep = float(np.sum(redep_vol))
    total_net = float(np.sum(net_vol))
    redep_frac = total_redep / total_gross if total_gross > 0.0 else 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        local_redep_frac = np.where(gross > 0.0, redep_flux / gross, 0.0)

    if multi_bounce or np.all(stick == 1.0):
        bal_diff = abs(total_net - (exit_vol + anode_vol))
        mass_bal_err = bal_diff / max(total_gross, 1.0e-300) if total_gross > 0.0 else 0.0
    else:
        # In single-bounce with s < 1, reflected fraction (1-s)*incident_vol is tracked separately.
        untracked = float(np.sum((1.0 - stick) * incident_vol))
        bal_diff = abs(total_net - (exit_vol + anode_vol + untracked))
        mass_bal_err = bal_diff / max(total_gross, 1.0e-300) if total_gross > 0.0 else 0.0

    gross_mass = total_gross * density if density is not None else None
    net_mass = total_net * density if density is not None else None
    exit_mass = exit_vol * density if density is not None else None
    anode_mass = anode_vol * density if density is not None else None

    return SputterRedepositionResult(
        gross_erosion_m_s=gross,
        redeposited_flux_m_s=redep_flux,
        net_erosion_m_s=net_flux,
        radiosity_vol_m3_s=radiosity_vol,
        gross_vol_m3_s=gross_vol,
        redeposited_vol_m3_s=redep_vol,
        net_vol_m3_s=net_vol,
        exit_escape_vol_m3_s=exit_vol,
        anode_escape_vol_m3_s=anode_vol,
        gross_mass_kg_s=gross_mass,
        net_mass_kg_s=net_mass,
        exit_escape_mass_kg_s=exit_mass,
        anode_escape_mass_kg_s=anode_mass,
        redeposition_fraction=float(redep_frac),
        local_redeposition_fraction=local_redep_frac,
        mass_balance_error=float(mass_bal_err),
    )


# -- 2. Surface roughness evolution & SEE / sputtering modulation -------------------------------


def evolve_surface_roughness(
    roughness_m: np.ndarray | float,
    ion_fluence_increment_m2: np.ndarray | float,
    *,
    material: str | WallSurfaceMaterial = "Al2O3",
    saturated_roughness_m: float | None = None,
    roughness_fluence_m2: float | None = None,
) -> np.ndarray | float:
    """Advance RMS wall roughness ``R_a(s, t)`` under ion fluence ``Delta Phi`` [ions / m^2].

    Integrates ``dR_a / dPhi = (R_{a,sat} - R_a) / Phi_0`` analytically::

        R_a(t + dt) = R_{a,sat} + (R_a(t) - R_{a,sat}) * exp(-Delta_Phi / Phi_0)
    """

    mat = resolve_wall_surface_material(material)
    r_sat = (
        mat.saturated_roughness_m
        if saturated_roughness_m is None
        else _validate_nonnegative("saturated_roughness_m", saturated_roughness_m)
    )
    phi0 = (
        mat.roughness_fluence_m2
        if roughness_fluence_m2 is None
        else _validate_positive("roughness_fluence_m2", roughness_fluence_m2)
    )
    is_scalar = (
        not isinstance(roughness_m, np.ndarray)
        and not isinstance(ion_fluence_increment_m2, np.ndarray)
        and np.ndim(roughness_m) == 0
        and np.ndim(ion_fluence_increment_m2) == 0
    )
    ra_arr, dphi_arr = np.broadcast_arrays(
        np.asarray(roughness_m, dtype=np.float64),
        np.asarray(ion_fluence_increment_m2, dtype=np.float64),
    )
    if not (np.all(np.isfinite(ra_arr)) and np.all(np.isfinite(dphi_arr))):
        raise PIC2DValidationError("roughness_m and ion_fluence_increment_m2 must be finite")
    if np.any(ra_arr < 0.0):
        raise PIC2DValidationError("roughness_m must be non-negative")
    if np.any(dphi_arr < 0.0):
        raise PIC2DValidationError("ion_fluence_increment_m2 must be non-negative")

    decay = np.exp(-dphi_arr / phi0)
    updated = r_sat + (ra_arr - r_sat) * decay
    updated = np.maximum(updated, 0.0)
    if is_scalar:
        return float(updated)
    return updated


def roughness_see_suppression(
    roughness_m: np.ndarray | float,
    *,
    material: str | WallSurfaceMaterial = "Al2O3",
    texture_wavelength_m: float | None = None,
    suppression_floor: float | None = None,
    cavity_factor: float | None = None,
) -> np.ndarray | float:
    """Roughness-induced micro-cavity SEE suppression factor ``f_see(R_a) in (0.55, 1.0]``.

    Uses the 2-D Hottel micro-trench open-sky escape factor (Pivi et al. 2008;
    Furman & Pivi 2002; Huerta et al. 2018)::

        x = c_cav * (R_a / lambda_tex)
        f_see(R_a) = f_min + (1 - f_min) * (sqrt(1 + x^2) - x)

    Guarantees ``f_see(0) == 1.0``, strict monotonic decrease for all ``R_a >= 0``,
    and ``f_min < f_see(R_a) <= 1.0`` with ``f_min > 0.55``.
    """

    mat = resolve_wall_surface_material(material)
    lam = (
        mat.texture_wavelength_m
        if texture_wavelength_m is None
        else _validate_positive("texture_wavelength_m", texture_wavelength_m)
    )
    f_min = (
        mat.see_suppression_floor
        if suppression_floor is None
        else _validate_unit_interval("suppression_floor", suppression_floor)
    )
    if not (0.55 < f_min < 1.0):
        raise PIC2DValidationError("suppression_floor must lie in (0.55, 1.0)")
    c_cav = (
        mat.see_cavity_factor
        if cavity_factor is None
        else _validate_positive("cavity_factor", cavity_factor)
    )

    is_scalar = not isinstance(roughness_m, np.ndarray) and np.ndim(roughness_m) == 0
    ra = np.asarray(roughness_m, dtype=np.float64)
    if not np.all(np.isfinite(ra)) or np.any(ra < 0.0):
        raise PIC2DValidationError("roughness_m must be finite and non-negative")

    x = c_cav * (ra / lam)
    # Rationalized form 1 / (sqrt(1 + x^2) + x) avoids cancellation at large x.
    escape = 1.0 / (np.sqrt(1.0 + x * x) + x)
    f_see = f_min + (1.0 - f_min) * escape
    if is_scalar:
        return float(f_see)
    return f_see


def roughness_sputter_moderation(
    roughness_m: np.ndarray | float,
    incidence_angle_rad: np.ndarray | float,
    *,
    material: str | WallSurfaceMaterial = "Al2O3",
    texture_wavelength_m: float | None = None,
    reimp_floor: float | None = None,
    normal_factor: float | None = None,
    shade_floor: float | None = None,
    shade_factor: float | None = None,
) -> np.ndarray | float:
    """Roughness moderation factor ``f_sput(R_a, theta_inc) in (0, 1]`` for sputtering.

    Combines valley re-impingement and grazing-incidence geometric shadowing
    (Kuestner et al. 1998):

    * ``f_sput(0, theta_inc) == 1.0`` identically for all incidence angles
      (exact smooth Yamamura limit).
    * Monotonically decreases with roughness ``R_a`` and with incidence angle
      ``theta_inc in [0, pi/2]``, moderating the smooth Yamamura oblique peak.
    """

    mat = resolve_wall_surface_material(material)
    lam = (
        mat.texture_wavelength_m
        if texture_wavelength_m is None
        else _validate_positive("texture_wavelength_m", texture_wavelength_m)
    )
    f_reimp_min = (
        mat.sputter_reimp_floor
        if reimp_floor is None
        else _validate_unit_interval("reimp_floor", reimp_floor)
    )
    c_n = (
        mat.sputter_normal_factor
        if normal_factor is None
        else _validate_positive("normal_factor", normal_factor)
    )
    f_shade_min = (
        mat.sputter_shade_floor
        if shade_floor is None
        else _validate_unit_interval("shade_floor", shade_floor)
    )
    c_shade = (
        mat.sputter_shade_factor
        if shade_factor is None
        else _validate_positive("shade_factor", shade_factor)
    )

    is_scalar = (
        not isinstance(roughness_m, np.ndarray)
        and not isinstance(incidence_angle_rad, np.ndarray)
        and np.ndim(roughness_m) == 0
        and np.ndim(incidence_angle_rad) == 0
    )
    ra_arr, theta_arr = np.broadcast_arrays(
        np.asarray(roughness_m, dtype=np.float64),
        np.asarray(incidence_angle_rad, dtype=np.float64),
    )
    if not (np.all(np.isfinite(ra_arr)) and np.all(np.isfinite(theta_arr))):
        raise PIC2DValidationError("roughness_m and incidence_angle_rad must be finite")
    if np.any(ra_arr < 0.0):
        raise PIC2DValidationError("roughness_m must be non-negative")
    if np.any((theta_arr < 0.0) | (theta_arr > 0.5 * pi + 1.0e-12)):
        raise PIC2DValidationError("incidence_angle_rad must lie in [0, pi/2]")

    ar = ra_arr / lam
    xn = c_n * ar
    f_reimp = f_reimp_min + (1.0 - f_reimp_min) / (np.sqrt(1.0 + xn * xn) + xn)

    sin_t = np.sin(np.clip(theta_arr, 0.0, 0.5 * pi))
    sin2 = sin_t * sin_t
    f_shade = f_shade_min + (1.0 - f_shade_min) * np.exp(
        -c_shade * ar * sin2 * (1.0 + 2.0 * sin2)
    )
    out = f_reimp * f_shade
    if is_scalar:
        return float(out)
    return out


def modulated_see_yield(
    energy_ev: np.ndarray | float,
    incidence_angle_rad: np.ndarray | float = 0.0,
    roughness_m: np.ndarray | float = 0.0,
    *,
    material: str | WallSurfaceMaterial = "Al2O3",
    see_config: SEEConfig | None = None,
) -> np.ndarray | float:
    """Roughness-modulated total SEE yield ``f_see(R_a) * delta_clean(E, theta)``.

    At ``roughness_m == 0.0``, recovers clean-wall Vaughan / Furman-Pivi SEE
    yield identically.
    """

    mat = resolve_wall_surface_material(material)
    is_scalar = (
        not isinstance(energy_ev, np.ndarray)
        and not isinstance(incidence_angle_rad, np.ndarray)
        and not isinstance(roughness_m, np.ndarray)
        and np.ndim(energy_ev) == 0
        and np.ndim(incidence_angle_rad) == 0
        and np.ndim(roughness_m) == 0
    )
    if see_config is not None:
        clean = np.asarray(see_config.yield_at(energy_ev, incidence_angle_rad), dtype=np.float64)
    else:
        sm = mat.see
        base = vaughan_yield(
            energy_ev,
            incidence_angle_rad,
            delta_max=sm.delta_max,
            energy_max_ev=sm.energy_max_ev,
            energy_threshold_ev=sm.energy_threshold_ev,
            smoothness=sm.smoothness,
            k_rise=sm.k_rise,
            k_fall=sm.k_fall,
        )
        bump = low_energy_elastic_yield(
            energy_ev,
            peak=sm.low_energy_elastic_peak,
            peak_ev=sm.low_energy_elastic_peak_ev,
            threshold_ev=sm.low_energy_elastic_threshold_ev,
            decay_ev=sm.low_energy_elastic_decay_ev,
        )
        clean = base + bump

    f_see = roughness_see_suppression(roughness_m, material=mat)
    out = np.asarray(clean, dtype=np.float64) * np.asarray(f_see, dtype=np.float64)
    if is_scalar:
        return float(out)
    return out


def modulated_sputter_yield_m3_per_ion(
    energy_ev: np.ndarray | float,
    cos_theta: np.ndarray | float,
    roughness_m: np.ndarray | float = 0.0,
    *,
    material: str | WallSurfaceMaterial = "Al2O3",
    yield_multiplier: float = 1.0,
) -> np.ndarray | float:
    """Roughness-modulated volumetric sputter yield ``f_sput(R_a, theta) * Y(E, theta)``."""

    mat = resolve_wall_surface_material(material)
    is_scalar = (
        not isinstance(energy_ev, np.ndarray)
        and not isinstance(cos_theta, np.ndarray)
        and not isinstance(roughness_m, np.ndarray)
        and np.ndim(energy_ev) == 0
        and np.ndim(cos_theta) == 0
        and np.ndim(roughness_m) == 0
    )
    y_clean = sputter_yield_m3_per_ion(
        energy_ev, cos_theta, mat.sputter, yield_multiplier=yield_multiplier
    )
    c_clamped = np.clip(np.asarray(cos_theta, dtype=np.float64), 0.0, 1.0)
    theta = np.arccos(c_clamped)
    f_sput = roughness_sputter_moderation(roughness_m, theta, material=mat)
    out = np.asarray(y_clean, dtype=np.float64) * np.asarray(f_sput, dtype=np.float64)
    if is_scalar:
        return float(out)
    return out


# -- 3. Wall thermal solver & neutral thermal accommodation -------------------------------------


def knudsen_accommodation_coefficient(
    wall_temp_k: np.ndarray | float,
    *,
    material: str | WallSurfaceMaterial = "Al2O3",
    asymptote: float | None = None,
    trap_temp_k: float | None = None,
) -> np.ndarray | float:
    """Temperature-dependent Knudsen energy accommodation coefficient ``alpha_E(T_w) in (0, 1)``.

    Uses the Goodman-Wachman trapping-well form::

        alpha_E(T_w) = alpha_inf + (1 - alpha_inf) * (1 - exp(-T_trap / T_w))
                     = 1 - (1 - alpha_inf) * exp(-T_trap / T_w)

    Monotonically decreases from ``1.0`` (cryogenic trapping limit) toward the
    clean-surface Baule asymptote ``alpha_inf`` at high wall temperatures.
    """

    mat = resolve_wall_surface_material(material)
    alpha_inf = (
        mat.accommodation_asymptote
        if asymptote is None
        else _validate_unit_interval("asymptote", asymptote)
    )
    if not (0.0 < alpha_inf < 1.0):
        raise PIC2DValidationError("asymptote must lie in (0, 1)")
    t_trap = (
        mat.accommodation_trap_temp_k
        if trap_temp_k is None
        else _validate_positive("trap_temp_k", trap_temp_k)
    )

    is_scalar = not isinstance(wall_temp_k, np.ndarray) and np.ndim(wall_temp_k) == 0
    tw = np.asarray(wall_temp_k, dtype=np.float64)
    if not np.all(np.isfinite(tw)) or np.any(tw <= 0.0):
        raise PIC2DValidationError("wall_temp_k must be finite and strictly positive")

    alpha = 1.0 - (1.0 - alpha_inf) * np.exp(-t_trap / tw)
    if is_scalar:
        return float(alpha)
    return alpha


def reflected_neutral_temperature_k(
    wall_temp_k: np.ndarray | float,
    incident_temp_k: np.ndarray | float,
    *,
    material: str | WallSurfaceMaterial = "Al2O3",
    accommodation: np.ndarray | float | None = None,
) -> np.ndarray | float:
    """Reflected neutral temperature ``T_reflected = alpha_E * T_w + (1 - alpha_E) * T_in``."""

    is_scalar = (
        not isinstance(wall_temp_k, np.ndarray)
        and not isinstance(incident_temp_k, np.ndarray)
        and (
            accommodation is None
            or (not isinstance(accommodation, np.ndarray) and np.ndim(accommodation) == 0)
        )
        and np.ndim(wall_temp_k) == 0
        and np.ndim(incident_temp_k) == 0
    )
    tw = np.asarray(wall_temp_k, dtype=np.float64)
    t_in = np.asarray(incident_temp_k, dtype=np.float64)
    if not (np.all(np.isfinite(tw)) and np.all(np.isfinite(t_in))):
        raise PIC2DValidationError("wall_temp_k and incident_temp_k must be finite")
    if np.any(tw <= 0.0) or np.any(t_in <= 0.0):
        raise PIC2DValidationError("wall_temp_k and incident_temp_k must be strictly positive")

    if accommodation is None:
        alpha = np.asarray(knudsen_accommodation_coefficient(tw, material=material), dtype=np.float64)
    else:
        alpha = np.asarray(accommodation, dtype=np.float64)
        if not np.all(np.isfinite(alpha)) or np.any((alpha < 0.0) | (alpha > 1.0)):
            raise PIC2DValidationError("accommodation must be finite and lie in [0, 1]")

    t_ref = alpha * tw + (1.0 - alpha) * t_in
    if is_scalar:
        return float(t_ref)
    return t_ref


def compute_plasma_wall_heat_flux(
    ion_flux_m2_s: np.ndarray | float,
    ion_impact_energy_ev: np.ndarray | float,
    electron_temperature_ev: np.ndarray | float,
    *,
    see_yield_eff: np.ndarray | float = 0.0,
    see_emission_temperature_ev: float = 2.0,
    recombination_energy_ev: float = XENON_IONIZATION_EV - 4.5,
    electron_flux_m2_s: np.ndarray | float | None = None,
    space_charge_limit_yield: float = HOBBS_WESSON_CRITICAL_YIELD_XE,
) -> dict[str, np.ndarray]:
    """Compute plasma wall heat flux decomposition in ``W / m^2``.

    Terms:
    * ``q_ion_kin_w_m2 = Gamma_i * E_{i,imp} * e``
    * ``q_recomb_w_m2  = Gamma_i * E_recomb * e``
    * ``q_electron_w_m2 = Gamma_e * (2 T_e) * e``
      (for a floating dielectric wall with ``electron_flux_m2_s is None``,
      current balance gives ``Gamma_e = Gamma_i / (1 - delta_eff)`` with
      ``delta_eff`` capped at ``space_charge_limit_yield``)
    * ``q_see_cooling_w_m2 = delta_eff * Gamma_e * (2 T_see) * e``
    * ``q_plasma_w_m2 = q_ion_kin + q_recomb + q_electron - q_see_cooling``
    """

    t_see = _validate_nonnegative("see_emission_temperature_ev", see_emission_temperature_ev)
    e_rec = _validate_nonnegative("recombination_energy_ev", recombination_energy_ev)
    scl = _validate_unit_interval("space_charge_limit_yield", space_charge_limit_yield)
    if scl >= 1.0:
        raise PIC2DValidationError("space_charge_limit_yield must be strictly < 1.0")

    gamma_i, e_ion, te_ev, delta = np.broadcast_arrays(
        np.asarray(ion_flux_m2_s, dtype=np.float64),
        np.asarray(ion_impact_energy_ev, dtype=np.float64),
        np.asarray(electron_temperature_ev, dtype=np.float64),
        np.asarray(see_yield_eff, dtype=np.float64),
    )
    if not (
        np.all(np.isfinite(gamma_i))
        and np.all(np.isfinite(e_ion))
        and np.all(np.isfinite(te_ev))
        and np.all(np.isfinite(delta))
    ):
        raise PIC2DValidationError("plasma heat flux inputs must be finite")
    if np.any(gamma_i < 0.0) or np.any(e_ion < 0.0) or np.any(te_ev < 0.0) or np.any(delta < 0.0):
        raise PIC2DValidationError("plasma heat flux inputs must be non-negative")

    delta_eff = np.minimum(delta, scl)
    if electron_flux_m2_s is None:
        gamma_e = gamma_i / np.maximum(1.0 - delta_eff, 1.0 - scl)
    else:
        gamma_e = np.broadcast_to(
            np.asarray(electron_flux_m2_s, dtype=np.float64), gamma_i.shape
        ).copy()
        if not np.all(np.isfinite(gamma_e)) or np.any(gamma_e < 0.0):
            raise PIC2DValidationError("electron_flux_m2_s must be finite and non-negative")

    q_ion = gamma_i * e_ion * EV_J
    q_rec = gamma_i * e_rec * EV_J
    q_el = gamma_e * (2.0 * te_ev) * EV_J
    q_see = delta_eff * gamma_e * (2.0 * t_see) * EV_J
    q_net = q_ion + q_rec + q_el - q_see

    return {
        "q_ion_kin_w_m2": q_ion,
        "q_recomb_w_m2": q_rec,
        "q_electron_w_m2": q_el,
        "q_see_cooling_w_m2": q_see,
        "q_plasma_w_m2": q_net,
        "electron_flux_m2_s": gamma_e,
        "effective_see_yield": delta_eff,
    }


def _solve_tridiagonal(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Solve a tridiagonal linear system ``A x = rhs`` via Thomas algorithm."""

    n = diag.size
    if n == 1:
        return np.array([rhs[0] / diag[0]], dtype=np.float64)

    c_prime = np.empty(n - 1, dtype=np.float64)
    d_prime = np.empty(n, dtype=np.float64)

    inv_b = 1.0 / diag[0]
    c_prime[0] = upper[0] * inv_b
    d_prime[0] = rhs[0] * inv_b

    for i in range(1, n - 1):
        denom = diag[i] - lower[i - 1] * c_prime[i - 1]
        inv_d = 1.0 / denom
        c_prime[i] = upper[i] * inv_d
        d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) * inv_d

    denom_last = diag[n - 1] - lower[n - 2] * c_prime[n - 2]
    d_prime[n - 1] = (rhs[n - 1] - lower[n - 2] * d_prime[n - 2]) * (1.0 / denom_last)

    x = np.empty(n, dtype=np.float64)
    x[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


@dataclass(frozen=True, slots=True)
class WallThermalSolution:
    """Result of a steady or transient 1-D axial ceramic wall thermal solve."""

    wall_temp_k: np.ndarray
    q_plasma_w_m2: np.ndarray
    q_rad_w_m2: np.ndarray
    wall_area_m2: np.ndarray
    total_plasma_power_w: float
    total_rad_power_w: float
    q_cond_anode_w: float
    q_cond_exit_w: float
    q_cond_ends_w: float
    stored_power_w: float
    energy_balance_residual_w: float
    accommodation_coeff: np.ndarray
    iterations: int
    converged: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_wall_temp_k": float(np.min(self.wall_temp_k)),
            "max_wall_temp_k": float(np.max(self.wall_temp_k)),
            "mean_wall_temp_k": float(np.mean(self.wall_temp_k)),
            "total_plasma_power_w": self.total_plasma_power_w,
            "total_rad_power_w": self.total_rad_power_w,
            "q_cond_anode_w": self.q_cond_anode_w,
            "q_cond_exit_w": self.q_cond_exit_w,
            "q_cond_ends_w": self.q_cond_ends_w,
            "stored_power_w": self.stored_power_w,
            "energy_balance_residual_w": self.energy_balance_residual_w,
            "mean_accommodation_coeff": float(np.mean(self.accommodation_coeff)),
            "iterations": self.iterations,
            "converged": self.converged,
        }


def _conductivity_and_deriv(
    mat: WallSurfaceMaterial,
    temp_k: np.ndarray,
    *,
    temp_dependent: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if not temp_dependent or mat.k_temp_exponent == 0.0:
        k = np.full_like(temp_k, mat.thermal_conductivity_w_m_k, dtype=np.float64)
        dk = np.zeros_like(temp_k, dtype=np.float64)
        return k, dk
    t_min, t_max = 150.0, 3000.0
    t_clamped = np.clip(temp_k, t_min, t_max)
    k = mat.thermal_conductivity_w_m_k * np.power(
        mat.k_ref_temp_k / t_clamped, mat.k_temp_exponent
    )
    in_range = (temp_k > t_min) & (temp_k < t_max)
    dk = np.where(in_range, -mat.k_temp_exponent * k / t_clamped, 0.0)
    return k, dk


def _end_flux_and_deriv(
    temp_k: float,
    k_val: float,
    dk_val: float,
    ds_half: float,
    a_cond: float,
    bc_mode: str,
    t_bound: float,
    h_contact: float,
    emissivity: float,
    t_amb: float,
) -> tuple[float, float]:
    """Outward heat loss ``Q_end`` [W] and ``dQ_end / dT`` at a tube end face."""

    if bc_mode == "adiabatic":
        return 0.0, 0.0
    if bc_mode == "dirichlet":
        geom = a_cond / ds_half
        q = geom * k_val * (temp_k - t_bound)
        dq = geom * (k_val + dk_val * (temp_k - t_bound))
        return float(q), float(dq)
    if bc_mode == "robin":
        r_cond = ds_half / (k_val * a_cond)
        r_cont = 1.0 / (h_contact * a_cond)
        k_tot = 1.0 / (r_cond + r_cont)
        dk_tot = (k_tot * k_tot) * (ds_half / (k_val * k_val * a_cond)) * dk_val
        q = k_tot * (temp_k - t_bound)
        dq = k_tot + dk_tot * (temp_k - t_bound)
        return float(q), float(dq)
    if bc_mode == "radiative":
        coeff = emissivity * STEFAN_BOLTZMANN_W_M2_K4 * a_cond
        q = coeff * (temp_k**4 - t_amb**4)
        dq = 4.0 * coeff * (temp_k**3)
        return float(q), float(dq)
    raise PIC2DValidationError(f"unsupported thermal boundary condition {bc_mode!r}")


def _solve_wall_thermal_core(
    z_nodes_m: np.ndarray,
    r_nodes_m: np.ndarray,
    q_plasma_w_m2: np.ndarray,
    *,
    material: WallSurfaceMaterial,
    wall_thickness_m: float,
    ambient_temp_k: float,
    anode_bc: AnodeBCMode,
    anode_temp_k: float,
    anode_contact_h_w_m2_k: float,
    exit_bc: ExitBCMode,
    exit_temp_k: float,
    exit_contact_h_w_m2_k: float,
    use_outer_radiation_area: bool,
    use_temperature_dependent_k: bool,
    initial_guess_k: np.ndarray,
    dt_s: float | None = None,
    t_prev_k: np.ndarray | None = None,
    tol_w: float = 1.0e-12,
    max_iter: int = 80,
) -> WallThermalSolution:
    """Shared tridiagonal Newton-Raphson core for steady and Backward-Euler transient solves."""

    n = z_nodes_m.size - 1
    dz = np.diff(z_nodes_m)
    dr = np.diff(r_nodes_m)
    ds = np.hypot(dr, dz)
    r_mid = 0.5 * (r_nodes_m[:-1] + r_nodes_m[1:])
    w = wall_thickness_m

    wall_area = pi * (r_nodes_m[:-1] + r_nodes_m[1:]) * ds
    if use_outer_radiation_area:
        rad_area = pi * ((r_nodes_m[:-1] + w) + (r_nodes_m[1:] + w)) * ds
    else:
        rad_area = wall_area.copy()
    rad_coeff_power = material.emissivity * STEFAN_BOLTZMANN_W_M2_K4 * rad_area

    # Axial conduction cross-section at every node k = 0..n
    a_cond_nodes = pi * w * (2.0 * r_nodes_m + w)
    g_int = (
        a_cond_nodes[1:n] / (0.5 * (ds[:-1] + ds[1:]))
        if n > 1
        else np.zeros(0, dtype=np.float64)
    )

    # Control-volume thermal capacity C_i = rho * c_p * V_i [J / K]
    vol_wall = pi * w * (2.0 * r_mid + w) * ds
    cap = material.density_kg_m3 * material.specific_heat_j_kg_k * vol_wall
    inv_dt = 0.0 if dt_s is None else (1.0 / dt_s)
    t_old = initial_guess_k if t_prev_k is None else t_prev_k

    p_plasma = q_plasma_w_m2 * wall_area
    t_amb4 = ambient_temp_k**4
    scale_w = max(1.0, float(np.sum(np.abs(p_plasma))))

    def _assemble(temp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        k_val, dk_val = _conductivity_and_deriv(
            material, temp, temp_dependent=use_temperature_dependent_k
        )
        # Residual R_i = C_i (T_i - T_old_i)/dt + P_rad_i + sum_faces(Q_out) - P_plasma_i = 0
        p_rad = rad_coeff_power * (temp**4 - t_amb4)
        dp_rad = 4.0 * rad_coeff_power * (temp**3)

        res = p_rad - p_plasma
        diag = dp_rad.copy()
        if dt_s is not None:
            res = res + (cap * inv_dt) * (temp - t_old)
            diag = diag + cap * inv_dt

        lower = np.zeros(max(n - 1, 0), dtype=np.float64)
        upper = np.zeros(max(n - 1, 0), dtype=np.float64)

        if n > 1:
            ka = k_val[:-1]
            kb = k_val[1:]
            dka = dk_val[:-1]
            dkb = dk_val[1:]
            k_eff = (2.0 * ka * kb) / (ka + kb)
            dt_face = temp[:-1] - temp[1:]
            q_face = g_int * k_eff * dt_face

            dk_da = 0.5 * (k_eff / ka) ** 2 * dka
            dk_db = 0.5 * (k_eff / kb) ** 2 * dkb
            dq_da = g_int * (k_eff + dk_da * dt_face)
            dq_db = g_int * (-k_eff + dk_db * dt_face)

            res[:-1] += q_face
            res[1:] -= q_face
            diag[:-1] += dq_da
            diag[1:] -= dq_db
            upper[:] = dq_db
            lower[:] = -dq_da

        q_an, dq_an = _end_flux_and_deriv(
            float(temp[0]),
            float(k_val[0]),
            float(dk_val[0]),
            0.5 * float(ds[0]),
            float(a_cond_nodes[0]),
            anode_bc,
            anode_temp_k,
            anode_contact_h_w_m2_k,
            material.emissivity,
            ambient_temp_k,
        )
        res[0] += q_an
        diag[0] += dq_an

        q_ex, dq_ex = _end_flux_and_deriv(
            float(temp[n - 1]),
            float(k_val[n - 1]),
            float(dk_val[n - 1]),
            0.5 * float(ds[n - 1]),
            float(a_cond_nodes[n]),
            exit_bc,
            exit_temp_k,
            exit_contact_h_w_m2_k,
            material.emissivity,
            ambient_temp_k,
        )
        res[n - 1] += q_ex
        diag[n - 1] += dq_ex
        return res, lower, diag, upper, q_an, q_ex

    temp = np.maximum(initial_guess_k.copy(), 50.0)
    converged = False
    iters = 0
    q_an_out = 0.0
    q_ex_out = 0.0

    for it in range(1, max_iter + 1):
        iters = it
        res, lower, diag, upper, q_an_out, q_ex_out = _assemble(temp)
        max_res = float(np.max(np.abs(res)))
        if max_res <= tol_w * scale_w:
            converged = True
            break
        step = _solve_tridiagonal(lower, diag, upper, -res)
        if not np.all(np.isfinite(step)):
            raise PIC2DConvergenceError("non-finite Newton step in wall thermal solver")

        # Positivity + merit backtracking line search
        alpha = 1.0
        t_floor = 1.0
        while alpha > 1.0e-10 and np.any(temp + alpha * step <= t_floor):
            alpha *= 0.5
        cur_norm = float(np.linalg.norm(res))
        accepted = False
        for _ in range(25):
            cand = temp + alpha * step
            cand_res, _, _, _, _, _ = _assemble(cand)
            cand_norm = float(np.linalg.norm(cand_res))
            if cand_norm < (1.0 - 1.0e-4 * alpha) * cur_norm or cand_norm <= tol_w * scale_w:
                temp = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            temp = np.maximum(temp + alpha * step, t_floor)

    if not converged:
        res, _, _, _, q_an_out, q_ex_out = _assemble(temp)
        if float(np.max(np.abs(res))) <= tol_w * scale_w:
            converged = True
        else:
            raise PIC2DConvergenceError(
                f"wall thermal solver failed to converge in {max_iter} iterations "
                f"(max residual {float(np.max(np.abs(res))):.3e} W)"
            )

    p_rad_final = rad_coeff_power * (temp**4 - t_amb4)
    q_rad_w_m2 = p_rad_final / wall_area
    total_plasma_w = float(np.sum(p_plasma))
    total_rad_w = float(np.sum(p_rad_final))
    q_cond_ends = float(q_an_out + q_ex_out)
    stored_w = 0.0 if dt_s is None else float(np.sum((cap * inv_dt) * (temp - t_old)))
    energy_residual = abs(total_plasma_w - (total_rad_w + q_cond_ends + stored_w))
    alpha_e = np.asarray(knudsen_accommodation_coefficient(temp, material=material), dtype=np.float64)

    return WallThermalSolution(
        wall_temp_k=temp,
        q_plasma_w_m2=q_plasma_w_m2.copy(),
        q_rad_w_m2=q_rad_w_m2,
        wall_area_m2=wall_area,
        total_plasma_power_w=total_plasma_w,
        total_rad_power_w=total_rad_w,
        q_cond_anode_w=float(q_an_out),
        q_cond_exit_w=float(q_ex_out),
        q_cond_ends_w=q_cond_ends,
        stored_power_w=stored_w,
        energy_balance_residual_w=float(energy_residual),
        accommodation_coeff=alpha_e,
        iterations=iters,
        converged=converged,
    )


def solve_wall_temperature_steady(
    z_nodes_m: np.ndarray | list[float],
    r_nodes_m: np.ndarray | list[float],
    q_plasma_w_m2: np.ndarray | list[float] | float,
    *,
    material: str | WallSurfaceMaterial = "Al2O3",
    wall_thickness_m: float = 1.0e-3,
    ambient_temp_k: float = 300.0,
    anode_bc: AnodeBCMode = "dirichlet",
    anode_temp_k: float = 450.0,
    anode_contact_h_w_m2_k: float = 5000.0,
    exit_bc: ExitBCMode = "adiabatic",
    exit_temp_k: float = 450.0,
    exit_contact_h_w_m2_k: float = 5000.0,
    use_outer_radiation_area: bool = True,
    use_temperature_dependent_k: bool = True,
    initial_guess_k: np.ndarray | list[float] | float | None = None,
    tol_w: float = 1.0e-12,
    max_iter: int = 80,
) -> WallThermalSolution:
    """Solve steady-state 1-D axial wall temperature ``T_w(s)``."""

    z = np.asarray(z_nodes_m, dtype=np.float64)
    r = np.asarray(r_nodes_m, dtype=np.float64)
    if z.ndim != 1 or r.ndim != 1 or z.size != r.size or z.size < 2:
        raise PIC2DValidationError("z_nodes_m and r_nodes_m must be 1-D arrays of equal length >= 2")
    if np.any(np.diff(z) <= 0.0) or np.any(r <= 0.0):
        raise PIC2DValidationError("z_nodes_m must increase strictly and r_nodes_m must be positive")
    if anode_bc not in ANODE_BC_MODES:
        raise PIC2DValidationError(f"anode_bc must be one of {ANODE_BC_MODES}")
    if exit_bc not in EXIT_BC_MODES:
        raise PIC2DValidationError(f"exit_bc must be one of {EXIT_BC_MODES}")

    mat = resolve_wall_surface_material(material)
    w = _validate_positive("wall_thickness_m", wall_thickness_m)
    t_amb = _validate_positive("ambient_temp_k", ambient_temp_k)
    t_an = _validate_positive("anode_temp_k", anode_temp_k)
    h_an = _validate_positive("anode_contact_h_w_m2_k", anode_contact_h_w_m2_k)
    t_ex = _validate_positive("exit_temp_k", exit_temp_k)
    h_ex = _validate_positive("exit_contact_h_w_m2_k", exit_contact_h_w_m2_k)

    n = z.size - 1
    q_p = _as_1d_profile("q_plasma_w_m2", q_plasma_w_m2, n)
    if initial_guess_k is None:
        # Physics-informed initial guess from local radiative equilibrium blended with anode temp
        q_pos = np.maximum(q_p, 0.0)
        t_rad_est = np.power(
            t_amb**4 + q_pos / (mat.emissivity * STEFAN_BOLTZMANN_W_M2_K4), 0.25
        )
        guess = np.clip(0.5 * (t_rad_est + t_an), 200.0, 2500.0)
    else:
        guess = _as_1d_profile("initial_guess_k", initial_guess_k, n, positive=True)

    return _solve_wall_thermal_core(
        z,
        r,
        q_p,
        material=mat,
        wall_thickness_m=w,
        ambient_temp_k=t_amb,
        anode_bc=anode_bc,
        anode_temp_k=t_an,
        anode_contact_h_w_m2_k=h_an,
        exit_bc=exit_bc,
        exit_temp_k=t_ex,
        exit_contact_h_w_m2_k=h_ex,
        use_outer_radiation_area=use_outer_radiation_area,
        use_temperature_dependent_k=use_temperature_dependent_k,
        initial_guess_k=guess,
        dt_s=None,
        t_prev_k=None,
        tol_w=tol_w,
        max_iter=max_iter,
    )


def step_wall_temperature_transient(
    z_nodes_m: np.ndarray | list[float],
    r_nodes_m: np.ndarray | list[float],
    wall_temp_k: np.ndarray | list[float],
    q_plasma_w_m2: np.ndarray | list[float] | float,
    dt_s: float,
    *,
    material: str | WallSurfaceMaterial = "Al2O3",
    wall_thickness_m: float = 1.0e-3,
    ambient_temp_k: float = 300.0,
    anode_bc: AnodeBCMode = "dirichlet",
    anode_temp_k: float = 450.0,
    anode_contact_h_w_m2_k: float = 5000.0,
    exit_bc: ExitBCMode = "adiabatic",
    exit_temp_k: float = 450.0,
    exit_contact_h_w_m2_k: float = 5000.0,
    use_outer_radiation_area: bool = True,
    use_temperature_dependent_k: bool = True,
    tol_w: float = 1.0e-12,
    max_iter: int = 80,
) -> WallThermalSolution:
    """Advance 1-D wall temperature ``T_w(s, t) -> T_w(s, t + dt)`` via Backward Euler."""

    z = np.asarray(z_nodes_m, dtype=np.float64)
    r = np.asarray(r_nodes_m, dtype=np.float64)
    if z.ndim != 1 or r.ndim != 1 or z.size != r.size or z.size < 2:
        raise PIC2DValidationError("z_nodes_m and r_nodes_m must be 1-D arrays of equal length >= 2")
    if np.any(np.diff(z) <= 0.0) or np.any(r <= 0.0):
        raise PIC2DValidationError("z_nodes_m must increase strictly and r_nodes_m must be positive")
    if anode_bc not in ANODE_BC_MODES:
        raise PIC2DValidationError(f"anode_bc must be one of {ANODE_BC_MODES}")
    if exit_bc not in EXIT_BC_MODES:
        raise PIC2DValidationError(f"exit_bc must be one of {EXIT_BC_MODES}")

    dt = _validate_positive("dt_s", dt_s)
    mat = resolve_wall_surface_material(material)
    w = _validate_positive("wall_thickness_m", wall_thickness_m)
    t_amb = _validate_positive("ambient_temp_k", ambient_temp_k)
    t_an = _validate_positive("anode_temp_k", anode_temp_k)
    h_an = _validate_positive("anode_contact_h_w_m2_k", anode_contact_h_w_m2_k)
    t_ex = _validate_positive("exit_temp_k", exit_temp_k)
    h_ex = _validate_positive("exit_contact_h_w_m2_k", exit_contact_h_w_m2_k)

    n = z.size - 1
    t_prev = _as_1d_profile("wall_temp_k", wall_temp_k, n, positive=True)
    q_p = _as_1d_profile("q_plasma_w_m2", q_plasma_w_m2, n)

    return _solve_wall_thermal_core(
        z,
        r,
        q_p,
        material=mat,
        wall_thickness_m=w,
        ambient_temp_k=t_amb,
        anode_bc=anode_bc,
        anode_temp_k=t_an,
        anode_contact_h_w_m2_k=h_an,
        exit_bc=exit_bc,
        exit_temp_k=t_ex,
        exit_contact_h_w_m2_k=h_ex,
        use_outer_radiation_area=use_outer_radiation_area,
        use_temperature_dependent_k=use_temperature_dependent_k,
        initial_guess_k=t_prev,
        dt_s=dt,
        t_prev_k=t_prev,
        tol_w=tol_w,
        max_iter=max_iter,
    )


# -- 4. Coupled wall surface evolution configuration & engine -----------------------------------


@dataclass(frozen=True, slots=True)
class WallSurfaceConfig:
    """Configuration for the coupled ceramic-channel wall thermal & surface evolution engine."""

    material: str = "Al2O3"
    wall_thickness_m: float = 1.0e-3
    sticking_coefficient: float | None = None
    multi_bounce_redeposition: bool = True
    initial_roughness_m: float | None = None
    enable_roughness_see: bool = True
    enable_roughness_sputtering: bool = True
    ambient_temp_k: float = 300.0
    initial_wall_temp_k: float = 450.0
    anode_bc: AnodeBCMode = "dirichlet"
    anode_temp_k: float = 450.0
    anode_contact_h_w_m2_k: float = 5000.0
    exit_bc: ExitBCMode = "adiabatic"
    exit_temp_k: float = 450.0
    exit_contact_h_w_m2_k: float = 5000.0
    use_outer_radiation_area: bool = True
    use_temperature_dependent_k: bool = True
    neutral_inlet_temp_k: float = 350.0
    see_emission_temperature_ev: float = 2.0
    yield_multiplier: float = 1.0
    quadrature_order: int = 12

    def __post_init__(self) -> None:
        resolve_wall_surface_material(self.material)
        _validate_positive("wall_thickness_m", self.wall_thickness_m)
        if self.sticking_coefficient is not None:
            _validate_unit_interval("sticking_coefficient", self.sticking_coefficient)
        if self.initial_roughness_m is not None:
            _validate_nonnegative("initial_roughness_m", self.initial_roughness_m)
        for flag in (
            "multi_bounce_redeposition",
            "enable_roughness_see",
            "enable_roughness_sputtering",
            "use_outer_radiation_area",
            "use_temperature_dependent_k",
        ):
            if not isinstance(getattr(self, flag), bool):
                raise PIC2DValidationError(f"wall_surface.{flag} must be a bool")
        for attr in (
            "ambient_temp_k",
            "initial_wall_temp_k",
            "anode_temp_k",
            "anode_contact_h_w_m2_k",
            "exit_temp_k",
            "exit_contact_h_w_m2_k",
            "neutral_inlet_temp_k",
        ):
            _validate_positive(f"wall_surface.{attr}", getattr(self, attr))
        _validate_nonnegative(
            "wall_surface.see_emission_temperature_ev", self.see_emission_temperature_ev
        )
        _validate_nonnegative("wall_surface.yield_multiplier", self.yield_multiplier)
        if self.anode_bc not in ANODE_BC_MODES:
            raise PIC2DValidationError(f"wall_surface.anode_bc must be one of {ANODE_BC_MODES}")
        if self.exit_bc not in EXIT_BC_MODES:
            raise PIC2DValidationError(f"wall_surface.exit_bc must be one of {EXIT_BC_MODES}")
        _validate_positive_int("wall_surface.quadrature_order", self.quadrature_order, minimum=2)

    def resolved_material(self) -> WallSurfaceMaterial:
        return resolve_wall_surface_material(self.material)

    @property
    def effective_sticking_coefficient(self) -> float:
        mat = self.resolved_material()
        return (
            mat.sticking_coefficient
            if self.sticking_coefficient is None
            else float(self.sticking_coefficient)
        )

    @property
    def effective_initial_roughness_m(self) -> float:
        mat = self.resolved_material()
        return (
            mat.initial_roughness_m
            if self.initial_roughness_m is None
            else float(self.initial_roughness_m)
        )

    def to_dict(self) -> dict[str, Any]:
        mat = self.resolved_material()
        return {
            "material": mat.name,
            "wall_thickness_m": float(self.wall_thickness_m),
            "sticking_coefficient": self.effective_sticking_coefficient,
            "multi_bounce_redeposition": self.multi_bounce_redeposition,
            "initial_roughness_m": self.effective_initial_roughness_m,
            "enable_roughness_see": self.enable_roughness_see,
            "enable_roughness_sputtering": self.enable_roughness_sputtering,
            "ambient_temp_k": float(self.ambient_temp_k),
            "initial_wall_temp_k": float(self.initial_wall_temp_k),
            "anode_bc": self.anode_bc,
            "anode_temp_k": float(self.anode_temp_k),
            "anode_contact_h_w_m2_k": float(self.anode_contact_h_w_m2_k),
            "exit_bc": self.exit_bc,
            "exit_temp_k": float(self.exit_temp_k),
            "exit_contact_h_w_m2_k": float(self.exit_contact_h_w_m2_k),
            "use_outer_radiation_area": self.use_outer_radiation_area,
            "use_temperature_dependent_k": self.use_temperature_dependent_k,
            "neutral_inlet_temp_k": float(self.neutral_inlet_temp_k),
            "see_emission_temperature_ev": float(self.see_emission_temperature_ev),
            "yield_multiplier": float(self.yield_multiplier),
            "quadrature_order": int(self.quadrature_order),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WallSurfaceConfig:
        if not isinstance(data, Mapping):
            raise PIC2DValidationError("WallSurfaceConfig.from_dict expects a mapping")
        return cls(
            material=data.get("material", "Al2O3"),
            wall_thickness_m=data.get("wall_thickness_m", 1.0e-3),
            sticking_coefficient=data.get("sticking_coefficient", None),
            multi_bounce_redeposition=data.get("multi_bounce_redeposition", True),
            initial_roughness_m=data.get("initial_roughness_m", None),
            enable_roughness_see=data.get("enable_roughness_see", True),
            enable_roughness_sputtering=data.get("enable_roughness_sputtering", True),
            ambient_temp_k=data.get("ambient_temp_k", 300.0),
            initial_wall_temp_k=data.get("initial_wall_temp_k", 450.0),
            anode_bc=data.get("anode_bc", "dirichlet"),
            anode_temp_k=data.get("anode_temp_k", 450.0),
            anode_contact_h_w_m2_k=data.get("anode_contact_h_w_m2_k", 5000.0),
            exit_bc=data.get("exit_bc", "adiabatic"),
            exit_temp_k=data.get("exit_temp_k", 450.0),
            exit_contact_h_w_m2_k=data.get("exit_contact_h_w_m2_k", 5000.0),
            use_outer_radiation_area=data.get("use_outer_radiation_area", True),
            use_temperature_dependent_k=data.get("use_temperature_dependent_k", True),
            neutral_inlet_temp_k=data.get("neutral_inlet_temp_k", 350.0),
            see_emission_temperature_ev=data.get("see_emission_temperature_ev", 2.0),
            yield_multiplier=data.get("yield_multiplier", 1.0),
            quadrature_order=data.get("quadrature_order", 12),
        )


def _lifetime_hr_from_rate(peak_erosion_m_s: float, wall_thickness_m: float) -> float:
    if peak_erosion_m_s <= 0.0:
        return float("inf")
    return float((wall_thickness_m / peak_erosion_m_s) / SECONDS_PER_HOUR)


class WallSurfaceEvolution:
    """Coupled ceramic-channel wall thermal, roughness, SEE, and sputter-redeposition engine."""

    def __init__(
        self,
        z_nodes_m: np.ndarray | list[float],
        r_nodes_m: np.ndarray | list[float],
        config: WallSurfaceConfig | None = None,
        *,
        view_factors: CylindricalViewFactors | None = None,
    ) -> None:
        self.config = WallSurfaceConfig() if config is None else config
        if not isinstance(self.config, WallSurfaceConfig):
            raise PIC2DValidationError("config must be a WallSurfaceConfig instance")
        self.material = self.config.resolved_material()
        if view_factors is not None:
            if not isinstance(view_factors, CylindricalViewFactors):
                raise PIC2DValidationError("view_factors must be a CylindricalViewFactors instance")
            self.view_factors = view_factors
        else:
            self.view_factors = compute_cylindrical_view_factors(
                z_nodes_m, r_nodes_m, quadrature_order=self.config.quadrature_order
            )
        self.n_segments = self.view_factors.n_segments
        self.reset()

    @classmethod
    def from_channel_geometry(
        cls,
        geometry: ChannelGeometry,
        nz: int,
        config: WallSurfaceConfig | None = None,
    ) -> WallSurfaceEvolution:
        cfg = WallSurfaceConfig() if config is None else config
        vf = view_factors_from_channel_geometry(
            geometry, nz, quadrature_order=cfg.quadrature_order
        )
        return cls(vf.z_nodes_m, vf.r_nodes_m, cfg, view_factors=vf)

    @classmethod
    def from_cut_cell(
        cls,
        cut_geom: CutCellGeometry,
        config: WallSurfaceConfig | None = None,
    ) -> WallSurfaceEvolution:
        cfg = WallSurfaceConfig() if config is None else config
        vf = view_factors_from_cut_cell(cut_geom, quadrature_order=cfg.quadrature_order)
        return cls(vf.z_nodes_m, vf.r_nodes_m, cfg, view_factors=vf)

    def reset(self) -> None:
        """Reset mutable surface/thermal state to initial configuration."""

        n = self.n_segments
        self.roughness_m = np.full(n, self.config.effective_initial_roughness_m, dtype=np.float64)
        self.cumulative_ion_fluence_m2 = np.zeros(n, dtype=np.float64)
        self.wall_temp_k = np.full(n, self.config.initial_wall_temp_k, dtype=np.float64)
        self.cumulative_gross_erosion_m = np.zeros(n, dtype=np.float64)
        self.cumulative_net_erosion_m = np.zeros(n, dtype=np.float64)
        self.elapsed_time_s = 0.0
        self.last_redeposition: SputterRedepositionResult | None = None
        self.last_thermal: WallThermalSolution | None = None

    @property
    def aspect_ratio_profile(self) -> np.ndarray:
        """Dimensionless micro-cavity aspect ratio ``R_a(s) / lambda_tex``."""

        return self.roughness_m / self.material.texture_wavelength_m

    def see_suppression_profile(self) -> np.ndarray:
        """Current per-segment SEE suppression multiplier ``f_see(s) in (0.55, 1.0]``."""

        if not self.config.enable_roughness_see:
            return np.ones(self.n_segments, dtype=np.float64)
        return np.asarray(
            roughness_see_suppression(self.roughness_m, material=self.material), dtype=np.float64
        )

    def sputter_moderation_profile(
        self, incidence_angle_rad: np.ndarray | list[float] | float = 0.0
    ) -> np.ndarray:
        """Current per-segment sputtering roughness moderation ``f_sput(s, theta_inc)``."""

        if not self.config.enable_roughness_sputtering:
            return np.ones(self.n_segments, dtype=np.float64)
        theta = _as_1d_profile("incidence_angle_rad", incidence_angle_rad, self.n_segments)
        return np.asarray(
            roughness_sputter_moderation(self.roughness_m, theta, material=self.material),
            dtype=np.float64,
        )

    def accommodation_profile(self) -> np.ndarray:
        """Current per-segment Knudsen neutral thermal accommodation ``alpha_E(T_w(s))``."""

        return np.asarray(
            knudsen_accommodation_coefficient(self.wall_temp_k, material=self.material),
            dtype=np.float64,
        )

    def reflected_neutral_temp_profile(
        self, incident_temp_k: np.ndarray | list[float] | float | None = None
    ) -> np.ndarray:
        """Per-segment reflected neutral temperature ``T_neutral_reflected(s)`` in Kelvin."""

        t_in = (
            self.config.neutral_inlet_temp_k
            if incident_temp_k is None
            else incident_temp_k
        )
        t_in_arr = _as_1d_profile("incident_temp_k", t_in, self.n_segments, positive=True)
        return np.asarray(
            reflected_neutral_temperature_k(
                self.wall_temp_k,
                t_in_arr,
                material=self.material,
                accommodation=self.accommodation_profile(),
            ),
            dtype=np.float64,
        )

    def _clean_see_flux_yield(self, electron_temperature_ev: np.ndarray) -> np.ndarray:
        """Fast flux-weighted Maxwellian SEE yield ``<delta_clean>(T_e)`` via Gauss-Laguerre."""

        # <delta> = int_0^inf delta(u * T_e) * u * exp(-u) du
        # 24-point Gauss-Laguerre on u exp(-u) with factor u gives <1e-4 accuracy in microseconds.
        u_nodes, w_nodes = np.polynomial.laguerre.laggauss(24)
        e_grid = electron_temperature_ev[:, None] * u_nodes[None, :]
        sm = self.material.see
        base = vaughan_yield(
            e_grid,
            0.0,
            delta_max=sm.delta_max,
            energy_max_ev=sm.energy_max_ev,
            energy_threshold_ev=sm.energy_threshold_ev,
            smoothness=sm.smoothness,
            k_rise=sm.k_rise,
            k_fall=sm.k_fall,
        )
        bump = low_energy_elastic_yield(
            e_grid,
            peak=sm.low_energy_elastic_peak,
            peak_ev=sm.low_energy_elastic_peak_ev,
            threshold_ev=sm.low_energy_elastic_threshold_ev,
            decay_ev=sm.low_energy_elastic_decay_ev,
        )
        return np.sum((base + bump) * (u_nodes * w_nodes)[None, :], axis=1)

    def step(
        self,
        dt_s: float,
        *,
        ion_flux_m2_s: np.ndarray | list[float] | float = 0.0,
        ion_impact_energy_ev: np.ndarray | list[float] | float = 0.0,
        incidence_angle_rad: np.ndarray | list[float] | float = 0.0,
        electron_temperature_ev: np.ndarray | list[float] | float | None = None,
        q_plasma_w_m2: np.ndarray | list[float] | float | None = None,
        gross_erosion_m_s: np.ndarray | list[float] | float | None = None,
        steady_thermal: bool = False,
        neutral_inlet_temp_k: np.ndarray | list[float] | float | None = None,
    ) -> dict[str, Any]:
        """Advance coupled roughness, sputter redeposition, and wall temperature by ``dt_s``."""

        dt = _validate_positive("dt_s", dt_s)
        n = self.n_segments
        gamma_i = _as_1d_profile("ion_flux_m2_s", ion_flux_m2_s, n, nonnegative=True)
        e_ion = _as_1d_profile("ion_impact_energy_ev", ion_impact_energy_ev, n, nonnegative=True)
        theta = _as_1d_profile("incidence_angle_rad", incidence_angle_rad, n, nonnegative=True)

        # 1. Advance roughness with ion fluence
        dphi = gamma_i * dt
        self.cumulative_ion_fluence_m2 += dphi
        self.roughness_m = np.asarray(
            evolve_surface_roughness(self.roughness_m, dphi, material=self.material),
            dtype=np.float64,
        )
        f_see = self.see_suppression_profile()
        f_sput = self.sputter_moderation_profile(theta)

        # 2. Gross & net sputter erosion via axisymmetric view factors
        if gross_erosion_m_s is not None:
            gross_smooth = _as_1d_profile(
                "gross_erosion_m_s", gross_erosion_m_s, n, nonnegative=True
            )
            gross_eff = gross_smooth * f_sput
        else:
            cos_theta = np.cos(np.clip(theta, 0.0, 0.5 * pi))
            y_smooth = np.asarray(
                sputter_yield_m3_per_ion(
                    e_ion,
                    cos_theta,
                    self.material.sputter,
                    yield_multiplier=self.config.yield_multiplier,
                ),
                dtype=np.float64,
            )
            gross_smooth = gamma_i * y_smooth
            gross_eff = gross_smooth * f_sput

        redep = evaluate_sputter_redeposition(
            gross_eff,
            self.view_factors,
            self.config.effective_sticking_coefficient,
            density_kg_m3=self.material.density_kg_m3,
            multi_bounce=self.config.multi_bounce_redeposition,
        )
        self.last_redeposition = redep

        # 3. Plasma heat flux deposition and wall temperature solve
        if q_plasma_w_m2 is not None:
            q_p = _as_1d_profile("q_plasma_w_m2", q_plasma_w_m2, n)
            heat_breakdown: dict[str, np.ndarray] | None = None
        else:
            te_arr = (
                np.zeros(n, dtype=np.float64)
                if electron_temperature_ev is None
                else _as_1d_profile(
                    "electron_temperature_ev", electron_temperature_ev, n, nonnegative=True
                )
            )
            clean_see = (
                self._clean_see_flux_yield(te_arr)
                if np.any(te_arr > 0.0)
                else np.zeros(n, dtype=np.float64)
            )
            see_eff = clean_see * f_see
            heat_breakdown = compute_plasma_wall_heat_flux(
                gamma_i,
                e_ion,
                te_arr,
                see_yield_eff=see_eff,
                see_emission_temperature_ev=self.config.see_emission_temperature_ev,
                recombination_energy_ev=self.material.recombination_energy_ev,
            )
            q_p = heat_breakdown["q_plasma_w_m2"]

        if steady_thermal:
            thermal = solve_wall_temperature_steady(
                self.view_factors.z_nodes_m,
                self.view_factors.r_nodes_m,
                q_p,
                material=self.material,
                wall_thickness_m=self.config.wall_thickness_m,
                ambient_temp_k=self.config.ambient_temp_k,
                anode_bc=self.config.anode_bc,
                anode_temp_k=self.config.anode_temp_k,
                anode_contact_h_w_m2_k=self.config.anode_contact_h_w_m2_k,
                exit_bc=self.config.exit_bc,
                exit_temp_k=self.config.exit_temp_k,
                exit_contact_h_w_m2_k=self.config.exit_contact_h_w_m2_k,
                use_outer_radiation_area=self.config.use_outer_radiation_area,
                use_temperature_dependent_k=self.config.use_temperature_dependent_k,
                initial_guess_k=self.wall_temp_k,
            )
        else:
            thermal = step_wall_temperature_transient(
                self.view_factors.z_nodes_m,
                self.view_factors.r_nodes_m,
                self.wall_temp_k,
                q_p,
                dt,
                material=self.material,
                wall_thickness_m=self.config.wall_thickness_m,
                ambient_temp_k=self.config.ambient_temp_k,
                anode_bc=self.config.anode_bc,
                anode_temp_k=self.config.anode_temp_k,
                anode_contact_h_w_m2_k=self.config.anode_contact_h_w_m2_k,
                exit_bc=self.config.exit_bc,
                exit_temp_k=self.config.exit_temp_k,
                exit_contact_h_w_m2_k=self.config.exit_contact_h_w_m2_k,
                use_outer_radiation_area=self.config.use_outer_radiation_area,
                use_temperature_dependent_k=self.config.use_temperature_dependent_k,
            )
        self.wall_temp_k = thermal.wall_temp_k.copy()
        self.last_thermal = thermal

        # 4. Accumulate erosion & compute neutral reflection temperature
        self.cumulative_gross_erosion_m += gross_smooth * dt
        self.cumulative_net_erosion_m += redep.net_erosion_m_s * dt
        self.elapsed_time_s += dt

        t_ref = self.reflected_neutral_temp_profile(neutral_inlet_temp_k)
        scale_mm_khr = MM_PER_M * SECONDS_PER_KHOUR
        gross_mm_khr = gross_smooth * scale_mm_khr
        gross_mod_mm_khr = gross_eff * scale_mm_khr
        net_mm_khr = redep.net_erosion_m_s * scale_mm_khr

        peak_gross_m_s = float(np.max(gross_smooth))
        peak_net_m_s = float(np.max(redep.net_erosion_m_s))
        gross_life_hr = _lifetime_hr_from_rate(peak_gross_m_s, self.config.wall_thickness_m)
        net_life_hr = _lifetime_hr_from_rate(peak_net_m_s, self.config.wall_thickness_m)
        if isfinite(gross_life_hr) and isfinite(net_life_hr) and gross_life_hr > 0.0:
            life_ext = (net_life_hr - gross_life_hr) / gross_life_hr
        else:
            life_ext = 0.0

        out: dict[str, Any] = {
            "elapsed_time_s": self.elapsed_time_s,
            "material": self.material.name,
            "z_mid_m": self.view_factors.segment_z_mid_m,
            "r_mid_m": self.view_factors.segment_r_mid_m,
            "wall_area_m2": self.view_factors.wall_area_m2,
            "gross_erosion_m_s": gross_smooth,
            "gross_modulated_erosion_m_s": gross_eff,
            "redeposited_flux_m_s": redep.redeposited_flux_m_s,
            "net_erosion_m_s": redep.net_erosion_m_s,
            "gross_erosion_mm_khr": gross_mm_khr,
            "gross_modulated_erosion_mm_khr": gross_mod_mm_khr,
            "net_erosion_mm_khr": net_mm_khr,
            "peak_gross_erosion_mm_khr": float(np.max(gross_mm_khr)),
            "peak_net_erosion_mm_khr": float(np.max(net_mm_khr)),
            "redeposition_fraction": redep.redeposition_fraction,
            "local_redeposition_fraction": redep.local_redeposition_fraction,
            "mass_balance_error": redep.mass_balance_error,
            "roughness_m": self.roughness_m.copy(),
            "aspect_ratio": self.aspect_ratio_profile,
            "see_suppression": f_see,
            "sputter_moderation": f_sput,
            "wall_temp_k": self.wall_temp_k.copy(),
            "q_plasma_w_m2": thermal.q_plasma_w_m2,
            "q_rad_w_m2": thermal.q_rad_w_m2,
            "thermal_energy_balance_residual_w": thermal.energy_balance_residual_w,
            "accommodation_coeff": thermal.accommodation_coeff,
            "reflected_neutral_temp_k": t_ref,
            "gross_lifetime_hr": gross_life_hr,
            "net_lifetime_hr": net_life_hr,
            "lifetime_extension_fraction": float(life_ext),
            "redeposition": redep,
            "thermal": thermal,
        }
        if heat_breakdown is not None:
            out["heat_flux_breakdown"] = heat_breakdown
        return out

    def extrapolate_lifetime(
        self,
        *,
        ion_flux_m2_s: np.ndarray | list[float] | float = 0.0,
        ion_impact_energy_ev: np.ndarray | list[float] | float = 0.0,
        incidence_angle_rad: np.ndarray | list[float] | float = 0.0,
        electron_temperature_ev: np.ndarray | list[float] | float | None = None,
        q_plasma_w_m2: np.ndarray | list[float] | float | None = None,
        gross_erosion_m_s: np.ndarray | list[float] | float | None = None,
        horizon_hr: float = 1000.0,
        n_substeps: int = 10,
        neutral_inlet_temp_k: np.ndarray | list[float] | float | None = None,
    ) -> dict[str, Any]:
        """Run a coupled multi-hour surface evolution & wall-breakthrough lifetime extrapolation.

        Does not mutate this instance's state; evaluates on a fresh working copy
        over ``horizon_hr`` split into ``n_substeps`` coupled steps with steady
        wall thermal equilibrium at each substep.
        """

        horizon = _validate_positive("horizon_hr", horizon_hr)
        steps = _validate_positive_int("n_substeps", n_substeps, minimum=1)
        dt_sub = (horizon * SECONDS_PER_HOUR) / float(steps)

        worker = WallSurfaceEvolution(
            self.view_factors.z_nodes_m,
            self.view_factors.r_nodes_m,
            self.config,
            view_factors=self.view_factors,
        )
        worker.roughness_m = self.roughness_m.copy()
        worker.cumulative_ion_fluence_m2 = self.cumulative_ion_fluence_m2.copy()
        worker.wall_temp_k = self.wall_temp_k.copy()

        last: dict[str, Any] = {}
        for _ in range(steps):
            last = worker.step(
                dt_sub,
                ion_flux_m2_s=ion_flux_m2_s,
                ion_impact_energy_ev=ion_impact_energy_ev,
                incidence_angle_rad=incidence_angle_rad,
                electron_temperature_ev=electron_temperature_ev,
                q_plasma_w_m2=q_plasma_w_m2,
                gross_erosion_m_s=gross_erosion_m_s,
                steady_thermal=True,
                neutral_inlet_temp_k=neutral_inlet_temp_k,
            )

        total_s = horizon * SECONDS_PER_HOUR
        avg_gross_m_s = worker.cumulative_gross_erosion_m / total_s
        avg_net_m_s = worker.cumulative_net_erosion_m / total_s
        scale_mm_khr = MM_PER_M * SECONDS_PER_KHOUR

        peak_gross_m_s = float(np.max(avg_gross_m_s))
        peak_net_m_s = float(np.max(avg_net_m_s))
        gross_life_hr = _lifetime_hr_from_rate(peak_gross_m_s, self.config.wall_thickness_m)
        net_life_hr = _lifetime_hr_from_rate(peak_net_m_s, self.config.wall_thickness_m)
        if isfinite(gross_life_hr) and isfinite(net_life_hr) and gross_life_hr > 0.0:
            life_ext = (net_life_hr - gross_life_hr) / gross_life_hr
        else:
            life_ext = 0.0

        return {
            "horizon_hr": horizon,
            "material": self.material.name,
            "wall_thickness_m": self.config.wall_thickness_m,
            "z_mid_m": self.view_factors.segment_z_mid_m,
            "r_mid_m": self.view_factors.segment_r_mid_m,
            "gross_erosion_mm_khr": avg_gross_m_s * scale_mm_khr,
            "net_erosion_mm_khr": avg_net_m_s * scale_mm_khr,
            "final_gross_erosion_mm_khr": last["gross_erosion_mm_khr"],
            "final_net_erosion_mm_khr": last["net_erosion_mm_khr"],
            "peak_gross_erosion_mm_khr": peak_gross_m_s * scale_mm_khr,
            "peak_net_erosion_mm_khr": peak_net_m_s * scale_mm_khr,
            "redeposition_fraction": last["redeposition_fraction"],
            "local_redeposition_fraction": last["local_redeposition_fraction"],
            "wall_temp_k": worker.wall_temp_k.copy(),
            "roughness_m": worker.roughness_m.copy(),
            "see_suppression_profile": last["see_suppression"],
            "sputter_moderation_profile": last["sputter_moderation"],
            "accommodation_coeff": last["accommodation_coeff"],
            "reflected_neutral_temp_k": last["reflected_neutral_temp_k"],
            "gross_lifetime_hr": gross_life_hr,
            "net_lifetime_hr": net_life_hr,
            "lifetime_extension_fraction": float(life_ext),
            "mass_balance_error": last["mass_balance_error"],
            "thermal_energy_balance_residual_w": last["thermal_energy_balance_residual_w"],
        }

    def diagnostics(self) -> dict[str, Any]:
        """Return a JSON-friendly diagnostic summary of the current wall surface state."""

        return {
            "config": self.config.to_dict(),
            "view_factors": self.view_factors.to_dict(),
            "elapsed_time_s": self.elapsed_time_s,
            "min_roughness_m": float(np.min(self.roughness_m)),
            "max_roughness_m": float(np.max(self.roughness_m)),
            "min_see_suppression": float(np.min(self.see_suppression_profile())),
            "max_see_suppression": float(np.max(self.see_suppression_profile())),
            "min_wall_temp_k": float(np.min(self.wall_temp_k)),
            "max_wall_temp_k": float(np.max(self.wall_temp_k)),
            "mean_accommodation_coeff": float(np.mean(self.accommodation_profile())),
            "peak_cumulative_gross_erosion_m": float(np.max(self.cumulative_gross_erosion_m)),
            "peak_cumulative_net_erosion_m": float(np.max(self.cumulative_net_erosion_m)),
            "last_redeposition": (
                None if self.last_redeposition is None else self.last_redeposition.to_dict()
            ),
            "last_thermal": (
                None if self.last_thermal is None else self.last_thermal.to_dict()
            ),
        }


__all__ = [
    "ANODE_BC_MODES",
    "EXIT_BC_MODES",
    "STEFAN_BOLTZMANN_W_M2_K4",
    "WALL_SURFACE_MATERIALS",
    "XENON_IONIZATION_EV",
    "CylindricalViewFactors",
    "SputterRedepositionResult",
    "WallSurfaceConfig",
    "WallSurfaceEvolution",
    "WallSurfaceMaterial",
    "WallThermalSolution",
    "compute_cylindrical_view_factors",
    "compute_plasma_wall_heat_flux",
    "evaluate_sputter_redeposition",
    "evolve_surface_roughness",
    "knudsen_accommodation_coefficient",
    "modulated_see_yield",
    "modulated_sputter_yield_m3_per_ion",
    "reflected_neutral_temperature_k",
    "resolve_wall_surface_material",
    "roughness_see_suppression",
    "roughness_sputter_moderation",
    "solve_wall_temperature_steady",
    "step_wall_temperature_transient",
    "view_factors_from_channel_geometry",
    "view_factors_from_cut_cell",
]
