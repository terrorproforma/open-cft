"""Self-consistent external hollow-cathode plume & near-exit potential bridge coupler.

Replaces a flat Dirichlet ``0 V`` plume box with a physically grounded external
hollow-cathode neutralizer model coupling the cathode orifice ``(r_c, z_c)`` to
the thruster near-exit plume across the fringing cusp magnetic field:

1. **Self-consistent cathode-to-plume potential bridge**:

   .. math::

       V_c(t) = V_{\\mathrm{keeper}} + V_{\\mathrm{sheath,orifice}}(I_e)
                + I_e R_{\\mathrm{plume}}(n_e, T_e, B_{\\mathrm{plume}})

   where the cross-field plume resistance ``R_plume`` integrates magnetized
   classical (Spitzer electron-ion + electron-neutral) plus Bohm anomalous
   cross-field resistivity across a diverging plume flux tube from the cathode
   orifice ``(r_c, z_c)`` to the thruster exit plume.

2. **Space-charge-limited (Child-Langmuir / double-layer) & thermionic emission**:

   - ``"current_regulated"`` mode: tracks neutralizer current balance
     ``I_e -> I_beam + I_leak`` via the physical capacitive RC plume charge-
     balance ODE ``C_plume * dV_c/dt = I_beam + I_leak - I_e(V_c)`` with
     characteristic time ``tau_c = C_plume * R_plume``, integrated with an
     unconditionally L-stable, 2nd-order TR-BDF2 scheme (solved via a globally
     convergent depressed cubic in ``u = I_e^(1/3)``) to prevent unphysical
     instantaneous potential jumps during 50--200 kHz breathing oscillations.
   - ``"fixed_emitter"`` mode: couples Richardson-Dushman thermionic emission
     (with optional Schottky field-lowering) to the bipolar Child-Langmuir
     orifice plasma double layer, naturally capturing both space-charge-limited
     and emission-starved spacecraft charging regimes.

3. **Spatially resolved plume boundary potential & electron injection**:

   - ``plume_boundary_potential(r, z)`` returns a smooth, regularized Boltzmann
     radial/axial potential profile ``phi_bc(r, z, t)`` (with optional localized
     cathode-orifice potential well) bounded between the far-field reference and
     ``V_plume_exit_V``.
   - ``sample_injected_electrons(...)`` generates Maxwellian electrons at
     ``cathode_electron_temp_ev`` shifted by the orifice double-layer drift
     energy ``E_drift = e * V_double_layer`` directed toward the exit plume.

4. **PIC2D & live-runner adapters**:

   - ``step_coupling(...)``, ``telemetry_dict()``, ``to_dict()``, ``from_dict()``,
     ``macro_electrons_per_step(...)``, ``extract_pic2d_plume_inputs(...)``, and
     ``CathodePlumeConfig.from_cathode_and_geometry(...)`` plug cleanly into
     ``PIC2DSimulation`` and ``brandt2016_live_runner.py`` without modifying
     legacy solver modules.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import atan2, degrees, exp, isfinite, log, pi, radians, sqrt, tan
from numbers import Real
from typing import Any, Literal

import numpy as np

from .models import (
    BOLTZMANN_J_PER_K,
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    XENON_MASS_KG,
    Grid2D,
    PIC2DValidationError,
    ParticleArrays,
)

CathodeMode = Literal["current_regulated", "fixed_emitter"]

RICHARDSON_UNIVERSAL_A_M2_K2: float = 1.20173e6
CHILD_LANGMUIR_K0: float = (
    (4.0 / 9.0)
    * EPSILON_0_F_PER_M
    * sqrt(2.0 * ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG)
)
_TRBDF2_GAMMA: float = 2.0 - sqrt(2.0)
_TRBDF2_A1: float = 1.0 / (_TRBDF2_GAMMA * (2.0 - _TRBDF2_GAMMA))
_TRBDF2_A0: float = ((1.0 - _TRBDF2_GAMMA) ** 2) / (
    _TRBDF2_GAMMA * (2.0 - _TRBDF2_GAMMA)
)
_TRBDF2_B2: float = (1.0 - _TRBDF2_GAMMA) / (2.0 - _TRBDF2_GAMMA)

_ALLOWED_MODES: tuple[str, ...] = ("current_regulated", "fixed_emitter")


def _finite(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(
            f"{name} must be a real scalar, not {type(value).__name__}"
        )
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


def _boolean(name: str, value: object) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise PIC2DValidationError(
            f"{name} must be a boolean, not {type(value).__name__}"
        )
    return bool(value)


def _clamp(value: float, lower: float, upper: float) -> float:
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


def coulomb_logarithm(n_e_m3: float, t_e_ev: float) -> float:
    """NRL Plasma Formulary electron-ion Coulomb logarithm ``ln(Lambda)``."""
    n_e = _positive("n_e_m3", n_e_m3)
    t_e = _positive("t_e_ev", t_e_ev)
    n_e_cm3 = n_e * 1.0e-6
    if t_e < 10.0:
        ln_lam = 23.0 - log(sqrt(n_e_cm3) * (t_e ** -1.5))
    else:
        ln_lam = 24.0 - log(sqrt(n_e_cm3) / t_e)
    return _clamp(ln_lam, 5.0, 25.0)


def plume_cross_field_transport(
    n_e_m3: float,
    t_e_ev: float,
    b_plume_t: float,
    *,
    neutral_density_m3: float = 5.0e18,
    en_cross_section_m2: float = 3.0e-19,
    bohm_alpha: float = 1.0 / 16.0,
    cross_field_fraction: float = 1.0,
    coulomb_log: float | None = None,
) -> dict[str, float]:
    """Compute magnetized classical + Bohm cross-field electron transport.

    Returns cyclotron frequency, Spitzer electron-ion and electron-neutral
    collision frequencies, Bohm anomalous collision frequency, effective Hall
    parameter, parallel and cross-field mobilities/conductivities, and
    effective bridge resistivity ``eta_eff_ohm_m``.
    """
    n_e = _positive("n_e_m3", n_e_m3)
    t_e = _positive("t_e_ev", t_e_ev)
    b_mag = abs(_finite("b_plume_t", b_plume_t))
    n_n = _nonnegative("neutral_density_m3", neutral_density_m3)
    sigma_en = _nonnegative("en_cross_section_m2", en_cross_section_m2)
    alpha_b = _nonnegative("bohm_alpha", bohm_alpha)
    f_perp = _finite("cross_field_fraction", cross_field_fraction)
    if not 0.0 <= f_perp <= 1.0:
        raise PIC2DValidationError("cross_field_fraction must lie within [0, 1]")
    ln_lam = (
        coulomb_logarithm(n_e, t_e)
        if coulomb_log is None
        else _positive("coulomb_log", coulomb_log)
    )

    omega_ce = ELEMENTARY_CHARGE_C * b_mag / ELECTRON_MASS_KG
    # Goebel & Katz / NRL Spitzer electron-ion momentum-transfer frequency (s^-1)
    nu_ei = 2.9e-12 * n_e * ln_lam / (t_e ** 1.5)
    # Mean electron thermal speed sqrt(8 e T_e / (pi m_e))
    v_th_mean = sqrt(8.0 * EV_J * t_e / (pi * ELECTRON_MASS_KG))
    nu_en = n_n * sigma_en * v_th_mean
    nu_classical = max(nu_ei + nu_en, 1.0)
    nu_bohm = alpha_b * omega_ce
    nu_eff = nu_classical + nu_bohm

    hall_param = omega_ce / nu_eff
    mu_parallel = ELEMENTARY_CHARGE_C / (ELECTRON_MASS_KG * nu_classical)
    # Magnetized cross-field mobility: strictly monotonically decreasing with |B|
    # for every alpha_b >= 0 since d/dx[(1+ax)/((1+ax)^2 + x^2)] < 0 for x > 0.
    mu_perp = (
        ELEMENTARY_CHARGE_C
        * nu_eff
        / (ELECTRON_MASS_KG * (nu_eff * nu_eff + omega_ce * omega_ce))
    )

    sigma_parallel = ELEMENTARY_CHARGE_C * n_e * mu_parallel
    sigma_perp = ELEMENTARY_CHARGE_C * n_e * mu_perp
    eta_parallel = 1.0 / sigma_parallel
    eta_perp = 1.0 / sigma_perp
    eta_eff = (1.0 - f_perp) * eta_parallel + f_perp * eta_perp

    return {
        "omega_ce_rad_s": omega_ce,
        "nu_ei_hz": nu_ei,
        "nu_en_hz": nu_en,
        "nu_classical_hz": nu_classical,
        "nu_bohm_hz": nu_bohm,
        "nu_eff_hz": nu_eff,
        "hall_parameter": hall_param,
        "mu_parallel_m2_vs": mu_parallel,
        "mu_perp_m2_vs": mu_perp,
        "sigma_parallel_s_m": sigma_parallel,
        "sigma_perp_s_m": sigma_perp,
        "eta_parallel_ohm_m": eta_parallel,
        "eta_perp_ohm_m": eta_perp,
        "eta_eff_ohm_m": eta_eff,
        "coulomb_log": ln_lam,
    }


def richardson_dushman_current_a(
    temperature_k: float,
    work_function_ev: float,
    area_m2: float,
    *,
    richardson_constant_a_m2_k2: float = 2.9e5,
    electric_field_v_per_m: float = 0.0,
    include_schottky: bool = True,
) -> float:
    """Thermionic Richardson-Dushman emission current (A) with optional Schottky lowering."""
    t_w = _positive("temperature_k", temperature_k)
    phi_w = _positive("work_function_ev", work_function_ev)
    area = _positive("area_m2", area_m2)
    a_r = _positive("richardson_constant_a_m2_k2", richardson_constant_a_m2_k2)
    e_field = _nonnegative("electric_field_v_per_m", electric_field_v_per_m)

    phi_eff = phi_w
    if include_schottky and e_field > 0.0:
        # Schottky lowering in eV: sqrt(e * E / (4 * pi * eps_0))
        delta_phi_ev = sqrt(
            ELEMENTARY_CHARGE_C * e_field / (4.0 * pi * EPSILON_0_F_PER_M)
        )
        phi_eff = max(phi_w - delta_phi_ev, 0.2)

    exponent = -(phi_eff * EV_J) / (BOLTZMANN_J_PER_K * t_w)
    if exponent < -700.0:
        return 0.0
    j_rd = a_r * (t_w * t_w) * exp(exponent)
    return area * j_rd


def child_langmuir_perveance(
    orifice_area_m2: float,
    gap_m: float,
    *,
    bipolar_factor: float = 1.86,
) -> float:
    """Bipolar Child-Langmuir double-layer perveance ``G_CL`` in ``A / V^(3/2)``."""
    area = _positive("orifice_area_m2", orifice_area_m2)
    gap = _positive("gap_m", gap_m)
    gamma = _positive("bipolar_factor", bipolar_factor)
    return gamma * area * CHILD_LANGMUIR_K0 / (gap * gap)


def solve_depressed_cubic_nonneg(a_coeff: float, b_coeff: float, rhs: float) -> float:
    """Solve ``a_coeff * u^3 + b_coeff * u^2 = rhs`` for the unique root ``u >= 0``.

    For ``a_coeff > 0``, ``b_coeff >= 0``, and ``rhs > 0``, the polynomial
    ``P(u) = a u^3 + b u^2 - rhs`` is strictly increasing and strictly convex
    on ``[0, inf)`` with ``P(0) < 0 <= P(u_0)`` for
    ``u_0 = min((rhs/a)^(1/3), (rhs/b)^(1/2))``. Newton-Raphson from ``u_0``
    is globally, monotonically, quadratically convergent to machine precision.
    """
    a = _positive("a_coeff", a_coeff)
    b = _nonnegative("b_coeff", b_coeff)
    d = _finite("rhs", rhs)
    if d <= 0.0:
        return 0.0
    if b == 0.0:
        return (d / a) ** (1.0 / 3.0)

    u = min((d / a) ** (1.0 / 3.0), sqrt(d / b))
    for _ in range(32):
        f_val = (a * u + b) * (u * u) - d
        if abs(f_val) <= 1.0e-15 * max(d, 1.0):
            break
        df_val = (3.0 * a * u + 2.0 * b) * u
        if df_val <= 0.0:
            break
        step = f_val / df_val
        u_next = u - step
        if u_next <= 0.0:
            u_next = 0.5 * u
        if abs(u_next - u) <= 1.0e-15 * max(u_next, 1.0):
            u = u_next
            break
        u = u_next
    return max(u, 0.0)


@dataclass(frozen=True)
class CathodePlumeConfig:
    """Configuration for the self-consistent hollow-cathode plume bridge coupler.

    Defaults correspond to a micro-CFT (Brandt 2016 / P2 CFT side-external
    LaB6 hollow cathode), while scaling naturally to multi-ampere Hall thrusters.
    """

    enabled: bool = True
    mode: CathodeMode = "current_regulated"

    # Keeper & orifice sheath / double-layer parameters
    v_keeper_v: float = 10.0
    orifice_sheath_base_v: float = 2.0
    cathode_electron_temp_ev: float = 2.0
    orifice_radius_m: float = 5.0e-4
    orifice_density_ratio: float = 100.0
    double_layer_debye_mult: float = 5.0
    double_layer_gap_m: float | None = None
    bipolar_cl_factor: float = 1.86

    # Cathode & exit plume geometry (axisymmetric r-z)
    cathode_r_m: float = 0.00435
    cathode_z_m: float = 0.0155
    exit_r_m: float = 0.0015
    exit_z_m: float = 0.014
    beam_center_r_m: float = 0.0
    plume_channel_radius_m: float | None = None
    plume_divergence_deg: float = 20.0

    # Magnetized plume cross-field transport
    bohm_alpha: float = 1.0 / 16.0
    cross_field_fraction: float = 1.0
    neutral_density_plume_m3: float = 5.0e18
    en_cross_section_m2: float = 3.0e-19
    coulomb_log: float | None = None

    # Plume capacitive RC relaxation (tau_c = C_plume * R_plume)
    plume_capacitance_f: float = 2.0e-9

    # Fixed-emitter / orifice-temperature thermionic parameters (LaB6 defaults)
    emitter_temperature_k: float = 1750.0
    work_function_ev: float = 2.66
    richardson_constant_a_m2_k2: float = 2.9e5
    emitter_area_m2: float = 1.5e-5
    include_schottky: bool = True

    # Reference potentials & bounds
    cathode_reference_v: float = 0.0
    far_field_potential_v: float = 0.0
    v_coupling_min_v: float = 0.0
    v_coupling_max_v: float = 200.0

    # Breathing-mode phase lag diagnostics
    reference_breathing_freq_hz: float = 1.0e5
    history_window: int = 512
    ion_mass_kg: float = XENON_MASS_KG

    def __post_init__(self) -> None:
        enabled = _boolean("enabled", self.enabled)
        if self.mode not in _ALLOWED_MODES:
            raise PIC2DValidationError(
                f"mode must be one of {_ALLOWED_MODES}, got {self.mode!r}"
            )
        v_keeper_v = _nonnegative("v_keeper_v", self.v_keeper_v)
        orifice_sheath_base_v = _nonnegative(
            "orifice_sheath_base_v", self.orifice_sheath_base_v
        )
        cathode_electron_temp_ev = _positive(
            "cathode_electron_temp_ev", self.cathode_electron_temp_ev
        )
        orifice_radius_m = _positive("orifice_radius_m", self.orifice_radius_m)
        orifice_density_ratio = _positive(
            "orifice_density_ratio", self.orifice_density_ratio
        )
        double_layer_debye_mult = _positive(
            "double_layer_debye_mult", self.double_layer_debye_mult
        )
        dl_gap = (
            None
            if self.double_layer_gap_m is None
            else _positive("double_layer_gap_m", self.double_layer_gap_m)
        )
        bipolar_cl_factor = _positive("bipolar_cl_factor", self.bipolar_cl_factor)

        cathode_r_m = _nonnegative("cathode_r_m", self.cathode_r_m)
        cathode_z_m = _finite("cathode_z_m", self.cathode_z_m)
        exit_r_m = _positive("exit_r_m", self.exit_r_m)
        exit_z_m = _finite("exit_z_m", self.exit_z_m)
        beam_center_r_m = _nonnegative("beam_center_r_m", self.beam_center_r_m)
        plume_channel_radius_m = (
            None
            if self.plume_channel_radius_m is None
            else _positive("plume_channel_radius_m", self.plume_channel_radius_m)
        )
        plume_divergence_deg = _finite(
            "plume_divergence_deg", self.plume_divergence_deg
        )
        if not 0.0 <= plume_divergence_deg < 85.0:
            raise PIC2DValidationError("plume_divergence_deg must lie within [0, 85)")

        bohm_alpha = _nonnegative("bohm_alpha", self.bohm_alpha)
        cross_field_fraction = _finite(
            "cross_field_fraction", self.cross_field_fraction
        )
        if not 0.0 <= cross_field_fraction <= 1.0:
            raise PIC2DValidationError("cross_field_fraction must lie within [0, 1]")
        neutral_density_plume_m3 = _nonnegative(
            "neutral_density_plume_m3", self.neutral_density_plume_m3
        )
        en_cross_section_m2 = _nonnegative(
            "en_cross_section_m2", self.en_cross_section_m2
        )
        coulomb_log_val = (
            None
            if self.coulomb_log is None
            else _positive("coulomb_log", self.coulomb_log)
        )

        plume_capacitance_f = _nonnegative(
            "plume_capacitance_f", self.plume_capacitance_f
        )

        emitter_temperature_k = _positive(
            "emitter_temperature_k", self.emitter_temperature_k
        )
        work_function_ev = _positive("work_function_ev", self.work_function_ev)
        richardson_constant = _positive(
            "richardson_constant_a_m2_k2", self.richardson_constant_a_m2_k2
        )
        emitter_area_m2 = _positive("emitter_area_m2", self.emitter_area_m2)
        include_schottky = _boolean("include_schottky", self.include_schottky)

        cathode_reference_v = _finite("cathode_reference_v", self.cathode_reference_v)
        far_field_potential_v = _finite(
            "far_field_potential_v", self.far_field_potential_v
        )
        v_coupling_min_v = _finite("v_coupling_min_v", self.v_coupling_min_v)
        v_coupling_max_v = _finite("v_coupling_max_v", self.v_coupling_max_v)
        if v_coupling_min_v > v_coupling_max_v:
            raise PIC2DValidationError(
                f"v_coupling_min_v ({v_coupling_min_v}) must be <= v_coupling_max_v ({v_coupling_max_v})"
            )

        reference_breathing_freq_hz = _positive(
            "reference_breathing_freq_hz", self.reference_breathing_freq_hz
        )
        history_window = _integer("history_window", self.history_window, minimum=16)
        ion_mass_kg = _positive("ion_mass_kg", self.ion_mass_kg)

        for name, val in (
            ("enabled", enabled),
            ("v_keeper_v", v_keeper_v),
            ("orifice_sheath_base_v", orifice_sheath_base_v),
            ("cathode_electron_temp_ev", cathode_electron_temp_ev),
            ("orifice_radius_m", orifice_radius_m),
            ("orifice_density_ratio", orifice_density_ratio),
            ("double_layer_debye_mult", double_layer_debye_mult),
            ("double_layer_gap_m", dl_gap),
            ("bipolar_cl_factor", bipolar_cl_factor),
            ("cathode_r_m", cathode_r_m),
            ("cathode_z_m", cathode_z_m),
            ("exit_r_m", exit_r_m),
            ("exit_z_m", exit_z_m),
            ("beam_center_r_m", beam_center_r_m),
            ("plume_channel_radius_m", plume_channel_radius_m),
            ("plume_divergence_deg", plume_divergence_deg),
            ("bohm_alpha", bohm_alpha),
            ("cross_field_fraction", cross_field_fraction),
            ("neutral_density_plume_m3", neutral_density_plume_m3),
            ("en_cross_section_m2", en_cross_section_m2),
            ("coulomb_log", coulomb_log_val),
            ("plume_capacitance_f", plume_capacitance_f),
            ("emitter_temperature_k", emitter_temperature_k),
            ("work_function_ev", work_function_ev),
            ("richardson_constant_a_m2_k2", richardson_constant),
            ("emitter_area_m2", emitter_area_m2),
            ("include_schottky", include_schottky),
            ("cathode_reference_v", cathode_reference_v),
            ("far_field_potential_v", far_field_potential_v),
            ("v_coupling_min_v", v_coupling_min_v),
            ("v_coupling_max_v", v_coupling_max_v),
            ("reference_breathing_freq_hz", reference_breathing_freq_hz),
            ("history_window", history_window),
            ("ion_mass_kg", ion_mass_kg),
        ):
            object.__setattr__(self, name, val)

    @property
    def orifice_area_m2(self) -> float:
        """Circular orifice exit area ``pi * r_orifice^2`` (m^2)."""
        return pi * self.orifice_radius_m * self.orifice_radius_m

    @property
    def bridge_vector_rz_m(self) -> tuple[float, float]:
        """Vector ``(dr, dz)`` from exit beam center to cathode orifice (m)."""
        return (
            self.cathode_r_m - self.beam_center_r_m,
            self.cathode_z_m - self.exit_z_m,
        )

    @property
    def bridge_length_m(self) -> float:
        """Effective bridge distance ``L_bridge`` from cathode orifice to exit plume (m)."""
        dr, dz = self.bridge_vector_rz_m
        return max(sqrt(dr * dr + dz * dz), self.orifice_radius_m)

    @property
    def effective_plume_channel_radius_m(self) -> float:
        """Root radius ``r_0`` of the diverging cathode-to-exit plume bridge (m)."""
        if self.plume_channel_radius_m is not None:
            return self.plume_channel_radius_m
        return max(self.exit_r_m, self.orifice_radius_m)

    @property
    def bridge_geometry_factor_per_m(self) -> float:
        """Exact conical flux-tube geometric resistance factor ``integral_0^L ds / A(s)``.

        For ``r(s) = r_0 + s * tan(theta)``:
        ``integral_0^L ds / (pi * r(s)^2) = L / (pi * r_0 * (r_0 + L * tan(theta)))``,
        which is strictly monotonically increasing with ``L`` for every ``theta >= 0``.
        """
        r0 = self.effective_plume_channel_radius_m
        length = self.bridge_length_m
        r1 = r0 + length * tan(radians(self.plume_divergence_deg))
        return length / (pi * r0 * r1)

    @classmethod
    def from_cathode_and_geometry(
        cls,
        cathode_cfg: Any,
        geometry: Any,
        **overrides: Any,
    ) -> CathodePlumeConfig:
        """Build a ``CathodePlumeConfig`` directly from ``CathodeConfig`` & ``ChannelGeometry``."""
        r_c = 0.5 * (float(cathode_cfg.r_inner_m) + float(cathode_cfg.r_outer_m))
        z_c = 0.5 * (float(cathode_cfg.z_start_m) + float(cathode_cfg.z_end_m))
        t_ec = float(cathode_cfg.electron_temperature_ev)
        exit_r = float(geometry.exit_radius_m)
        exit_z = float(geometry.z_max_m)
        kwargs: dict[str, Any] = {
            "cathode_r_m": r_c,
            "cathode_z_m": z_c,
            "exit_r_m": exit_r,
            "exit_z_m": exit_z,
            "cathode_electron_temp_ev": t_ec,
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "v_keeper_v": self.v_keeper_v,
            "orifice_sheath_base_v": self.orifice_sheath_base_v,
            "cathode_electron_temp_ev": self.cathode_electron_temp_ev,
            "orifice_radius_m": self.orifice_radius_m,
            "orifice_density_ratio": self.orifice_density_ratio,
            "double_layer_debye_mult": self.double_layer_debye_mult,
            "double_layer_gap_m": self.double_layer_gap_m,
            "bipolar_cl_factor": self.bipolar_cl_factor,
            "cathode_r_m": self.cathode_r_m,
            "cathode_z_m": self.cathode_z_m,
            "exit_r_m": self.exit_r_m,
            "exit_z_m": self.exit_z_m,
            "beam_center_r_m": self.beam_center_r_m,
            "plume_channel_radius_m": self.plume_channel_radius_m,
            "plume_divergence_deg": self.plume_divergence_deg,
            "bohm_alpha": self.bohm_alpha,
            "cross_field_fraction": self.cross_field_fraction,
            "neutral_density_plume_m3": self.neutral_density_plume_m3,
            "en_cross_section_m2": self.en_cross_section_m2,
            "coulomb_log": self.coulomb_log,
            "plume_capacitance_f": self.plume_capacitance_f,
            "emitter_temperature_k": self.emitter_temperature_k,
            "work_function_ev": self.work_function_ev,
            "richardson_constant_a_m2_k2": self.richardson_constant_a_m2_k2,
            "emitter_area_m2": self.emitter_area_m2,
            "include_schottky": self.include_schottky,
            "cathode_reference_v": self.cathode_reference_v,
            "far_field_potential_v": self.far_field_potential_v,
            "v_coupling_min_v": self.v_coupling_min_v,
            "v_coupling_max_v": self.v_coupling_max_v,
            "reference_breathing_freq_hz": self.reference_breathing_freq_hz,
            "history_window": self.history_window,
            "ion_mass_kg": self.ion_mass_kg,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CathodePlumeConfig:
        """Deserialize configuration from a mapping, rejecting unknown keys."""
        if not isinstance(data, Mapping):
            raise PIC2DValidationError(
                f"CathodePlumeConfig data must be a mapping, not {type(data).__name__}"
            )
        defaults = cls().to_dict()
        unknown = set(data.keys()) - set(defaults.keys())
        if unknown:
            raise PIC2DValidationError(
                f"Unknown CathodePlumeConfig field(s): {sorted(unknown)}"
            )
        merged = {k: data.get(k, v) for k, v in defaults.items()}
        return cls(**merged)


def double_layer_gap_m(
    config: CathodePlumeConfig,
    n_e_m3: float,
    t_e_ev: float | None = None,
) -> float:
    """Orifice plasma double-layer thickness ``d_DL`` (m)."""
    if config.double_layer_gap_m is not None:
        return config.double_layer_gap_m
    n_e = _positive("n_e_m3", n_e_m3)
    t_ec = (
        config.cathode_electron_temp_ev
        if t_e_ev is None
        else _positive("t_e_ev", t_e_ev)
    )
    n_orifice = n_e * config.orifice_density_ratio
    lambda_d = sqrt(EPSILON_0_F_PER_M * t_ec / (ELEMENTARY_CHARGE_C * n_orifice))
    return max(config.double_layer_debye_mult * lambda_d, 1.0e-7)


def plume_bridge_resistance_ohm(
    config: CathodePlumeConfig,
    n_e_m3: float,
    t_e_ev: float,
    b_plume_t: float,
    *,
    b_vec_rz_t: tuple[float, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute magnetized cathode-to-exit plume bridge resistance ``R_plume`` (ohm).

    If ``b_vec_rz_t = (B_r, B_z)`` is provided, ``|B|`` and the cross-field
    projection ``sin^2(theta_B)`` relative to the cathode-to-exit bridge vector
    are evaluated directly from the vector field; otherwise scalar ``b_plume_t``
    and ``config.cross_field_fraction`` are used.
    """
    if b_vec_rz_t is not None:
        br = _finite("b_r_t", b_vec_rz_t[0])
        bz = _finite("b_z_t", b_vec_rz_t[1])
        b_mag = sqrt(br * br + bz * bz)
        dr, dz = config.bridge_vector_rz_m
        l_raw = sqrt(dr * dr + dz * dz)
        if b_mag > 0.0 and l_raw > 0.0:
            cos_th = _clamp((dr * br + dz * bz) / (l_raw * b_mag), -1.0, 1.0)
            f_perp = 1.0 - cos_th * cos_th
        else:
            f_perp = config.cross_field_fraction
    else:
        b_mag = abs(_finite("b_plume_t", b_plume_t))
        f_perp = config.cross_field_fraction

    transport = plume_cross_field_transport(
        n_e_m3=n_e_m3,
        t_e_ev=t_e_ev,
        b_plume_t=b_mag,
        neutral_density_m3=config.neutral_density_plume_m3,
        en_cross_section_m2=config.en_cross_section_m2,
        bohm_alpha=config.bohm_alpha,
        cross_field_fraction=f_perp,
        coulomb_log=config.coulomb_log,
    )
    geom_factor = config.bridge_geometry_factor_per_m
    r_plume = transport["eta_eff_ohm_m"] * geom_factor
    transport["bridge_geometry_factor_per_m"] = geom_factor
    transport["cross_field_fraction_eff"] = f_perp
    transport["b_plume_t"] = b_mag
    return r_plume, transport


@dataclass
class CathodePlumeState:
    """Instantaneous dynamical state of the hollow-cathode plume bridge coupler."""

    v_coupling_v: float
    v_plume_exit_v: float
    i_cathode_a: float
    i_beam_a: float
    i_leak_a: float
    r_plume_ohm: float
    v_sheath_orifice_v: float
    v_double_layer_v: float
    n_e_m3: float
    t_e_ev: float
    b_plume_t: float
    time_s: float = 0.0
    steps: int = 0
    breathing_phase_lag_deg: float = 0.0
    history_time_s: list[float] = field(default_factory=list)
    history_i_beam_a: list[float] = field(default_factory=list)
    history_v_coupling_v: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.v_coupling_v = _finite("v_coupling_v", self.v_coupling_v)
        self.v_plume_exit_v = _finite("v_plume_exit_v", self.v_plume_exit_v)
        self.i_cathode_a = _nonnegative("i_cathode_a", self.i_cathode_a)
        self.i_beam_a = _nonnegative("i_beam_a", self.i_beam_a)
        self.i_leak_a = _finite("i_leak_a", self.i_leak_a)
        self.r_plume_ohm = _positive("r_plume_ohm", self.r_plume_ohm)
        self.v_sheath_orifice_v = _nonnegative(
            "v_sheath_orifice_v", self.v_sheath_orifice_v
        )
        self.v_double_layer_v = _nonnegative("v_double_layer_v", self.v_double_layer_v)
        self.n_e_m3 = _positive("n_e_m3", self.n_e_m3)
        self.t_e_ev = _positive("t_e_ev", self.t_e_ev)
        self.b_plume_t = _nonnegative("b_plume_t", self.b_plume_t)
        self.time_s = _nonnegative("time_s", self.time_s)
        self.steps = _integer("steps", self.steps, minimum=0)
        self.breathing_phase_lag_deg = _finite(
            "breathing_phase_lag_deg", self.breathing_phase_lag_deg
        )
        self.history_time_s = [float(v) for v in self.history_time_s]
        self.history_i_beam_a = [float(v) for v in self.history_i_beam_a]
        self.history_v_coupling_v = [float(v) for v in self.history_v_coupling_v]
        if not (
            len(self.history_time_s)
            == len(self.history_i_beam_a)
            == len(self.history_v_coupling_v)
        ):
            raise PIC2DValidationError(
                "history_time_s, history_i_beam_a, and history_v_coupling_v must have identical lengths"
            )

    def copy(self) -> CathodePlumeState:
        """Return an independent copy of this state."""
        return CathodePlumeState(
            v_coupling_v=self.v_coupling_v,
            v_plume_exit_v=self.v_plume_exit_v,
            i_cathode_a=self.i_cathode_a,
            i_beam_a=self.i_beam_a,
            i_leak_a=self.i_leak_a,
            r_plume_ohm=self.r_plume_ohm,
            v_sheath_orifice_v=self.v_sheath_orifice_v,
            v_double_layer_v=self.v_double_layer_v,
            n_e_m3=self.n_e_m3,
            t_e_ev=self.t_e_ev,
            b_plume_t=self.b_plume_t,
            time_s=self.time_s,
            steps=self.steps,
            breathing_phase_lag_deg=self.breathing_phase_lag_deg,
            history_time_s=list(self.history_time_s),
            history_i_beam_a=list(self.history_i_beam_a),
            history_v_coupling_v=list(self.history_v_coupling_v),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize dynamical state to a JSON-compatible dictionary."""
        return {
            "v_coupling_v": self.v_coupling_v,
            "v_plume_exit_v": self.v_plume_exit_v,
            "i_cathode_a": self.i_cathode_a,
            "i_beam_a": self.i_beam_a,
            "i_leak_a": self.i_leak_a,
            "r_plume_ohm": self.r_plume_ohm,
            "v_sheath_orifice_v": self.v_sheath_orifice_v,
            "v_double_layer_v": self.v_double_layer_v,
            "n_e_m3": self.n_e_m3,
            "t_e_ev": self.t_e_ev,
            "b_plume_t": self.b_plume_t,
            "time_s": self.time_s,
            "steps": self.steps,
            "breathing_phase_lag_deg": self.breathing_phase_lag_deg,
            "history_time_s": list(self.history_time_s),
            "history_i_beam_a": list(self.history_i_beam_a),
            "history_v_coupling_v": list(self.history_v_coupling_v),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CathodePlumeState:
        """Deserialize dynamical state from a mapping."""
        if not isinstance(data, Mapping):
            raise PIC2DValidationError(
                f"CathodePlumeState data must be a mapping, not {type(data).__name__}"
            )
        required = {
            "v_coupling_v",
            "v_plume_exit_v",
            "i_cathode_a",
            "i_beam_a",
            "i_leak_a",
            "r_plume_ohm",
            "v_sheath_orifice_v",
            "v_double_layer_v",
            "n_e_m3",
            "t_e_ev",
            "b_plume_t",
        }
        optional = {
            "time_s",
            "steps",
            "breathing_phase_lag_deg",
            "history_time_s",
            "history_i_beam_a",
            "history_v_coupling_v",
        }
        missing = required - set(data.keys())
        if missing:
            raise PIC2DValidationError(
                f"Missing CathodePlumeState field(s): {sorted(missing)}"
            )
        unknown = set(data.keys()) - (required | optional)
        if unknown:
            raise PIC2DValidationError(
                f"Unknown CathodePlumeState field(s): {sorted(unknown)}"
            )
        return cls(
            v_coupling_v=data["v_coupling_v"],
            v_plume_exit_v=data["v_plume_exit_v"],
            i_cathode_a=data["i_cathode_a"],
            i_beam_a=data["i_beam_a"],
            i_leak_a=data["i_leak_a"],
            r_plume_ohm=data["r_plume_ohm"],
            v_sheath_orifice_v=data["v_sheath_orifice_v"],
            v_double_layer_v=data["v_double_layer_v"],
            n_e_m3=data["n_e_m3"],
            t_e_ev=data["t_e_ev"],
            b_plume_t=data["b_plume_t"],
            time_s=data.get("time_s", 0.0),
            steps=data.get("steps", 0),
            breathing_phase_lag_deg=data.get("breathing_phase_lag_deg", 0.0),
            history_time_s=data.get("history_time_s", []),
            history_i_beam_a=data.get("history_i_beam_a", []),
            history_v_coupling_v=data.get("history_v_coupling_v", []),
        )


@dataclass(frozen=True)
class CathodePlumeStepResult:
    """Telemetry and physical diagnostics produced by one coupling step."""

    V_coupling_V: float
    V_plume_exit_V: float
    R_plume_ohm: float
    I_beam_A: float
    I_cathode_A: float
    net_spacecraft_current_A: float
    beam_utilization: float
    breathing_phase_lag_deg: float

    # Detailed bridge breakdown & transport diagnostics
    V_keeper_V: float
    V_sheath_orifice_V: float
    V_double_layer_V: float
    V_plume_drop_V: float
    E_drift_eV: float
    I_leak_A: float
    I_richardson_A: float
    I_child_langmuir_A: float
    tau_rc_s: float
    tau_eff_s: float
    omega_ce_rad_s: float
    nu_eff_hz: float
    hall_parameter: float
    sigma_perp_s_m: float
    mu_perp_m2_vs: float
    emission_limited: bool
    time_s: float
    steps: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize step telemetry to a flat JSON-compatible dictionary."""
        return {
            "V_coupling_V": self.V_coupling_V,
            "V_plume_exit_V": self.V_plume_exit_V,
            "R_plume_ohm": self.R_plume_ohm,
            "I_beam_A": self.I_beam_A,
            "I_cathode_A": self.I_cathode_A,
            "net_spacecraft_current_A": self.net_spacecraft_current_A,
            "beam_utilization": self.beam_utilization,
            "breathing_phase_lag_deg": self.breathing_phase_lag_deg,
            "V_keeper_V": self.V_keeper_V,
            "V_sheath_orifice_V": self.V_sheath_orifice_V,
            "V_double_layer_V": self.V_double_layer_V,
            "V_plume_drop_V": self.V_plume_drop_V,
            "E_drift_eV": self.E_drift_eV,
            "I_leak_A": self.I_leak_A,
            "I_richardson_A": self.I_richardson_A,
            "I_child_langmuir_A": self.I_child_langmuir_A,
            "tau_rc_s": self.tau_rc_s,
            "tau_eff_s": self.tau_eff_s,
            "omega_ce_rad_s": self.omega_ce_rad_s,
            "nu_eff_hz": self.nu_eff_hz,
            "hall_parameter": self.hall_parameter,
            "sigma_perp_s_m": self.sigma_perp_s_m,
            "mu_perp_m2_vs": self.mu_perp_m2_vs,
            "emission_limited": self.emission_limited,
            "time_s": self.time_s,
            "steps": self.steps,
        }


def _estimate_breathing_phase_lag_deg(
    times: list[float],
    i_beam: list[float],
    v_coupling: list[float],
    *,
    tau_eff_s: float,
    reference_freq_hz: float,
) -> float:
    """Estimate breathing-mode phase lag (deg) of ``V_coupling`` behind ``I_beam``.

    When at least one full modulation cycle is present in the rolling history
    window, computes the exact quadrature phase lag over an integer number of
    upward zero-crossings:

        phi = atan2(-<dx/dt * y> / omega, <x * y>)

    where ``x = I_beam - mean(I_beam)`` and ``y = V_coupling - mean(V_coupling)``.
    For steady (DC) or short histories, returns the analytical small-signal RC
    phase lag ``atan(2 * pi * f_ref * tau_eff)``.
    """
    analytic_deg = degrees(atan2(2.0 * pi * reference_freq_hz * tau_eff_s, 1.0))
    n = len(times)
    if n < 16:
        return analytic_deg

    t_arr = np.asarray(times, dtype=np.float64)
    x_raw = np.asarray(i_beam, dtype=np.float64)
    y_raw = np.asarray(v_coupling, dtype=np.float64)

    x_mean = float(np.mean(x_raw))
    x_ac = x_raw - x_mean
    x_std = float(np.std(x_ac))
    if x_std <= 1.0e-3 * max(abs(x_mean), 1.0e-6):
        return analytic_deg

    y_ac = y_raw - float(np.mean(y_raw))
    y_std = float(np.std(y_ac))
    if y_std <= 1.0e-9:
        return 0.0

    # Locate upward zero-crossings of x_ac to integrate over exact integer cycles
    up_idx = np.flatnonzero((x_ac[:-1] <= 0.0) & (x_ac[1:] > 0.0))
    if up_idx.size < 2:
        return analytic_deg

    i0 = int(up_idx[0])
    i1 = int(up_idx[-1])
    if i1 - i0 < 8:
        return analytic_deg

    t_seg = t_arr[i0 : i1 + 1]
    x_seg = x_raw[i0 : i1 + 1] - float(np.mean(x_raw[i0 : i1 + 1]))
    y_seg = y_raw[i0 : i1 + 1] - float(np.mean(y_raw[i0 : i1 + 1]))

    dt_span = float(t_seg[-1] - t_seg[0])
    if dt_span <= 0.0:
        return analytic_deg

    # Centered derivative dx/dt on interior points (handles uniform or non-uniform dt)
    dt_mid = t_seg[2:] - t_seg[:-2]
    if np.any(dt_mid <= 0.0):
        return analytic_deg
    dx_dt = (x_seg[2:] - x_seg[:-2]) / dt_mid
    x_mid = x_seg[1:-1]
    y_mid = y_seg[1:-1]

    # Weight by local interval width for non-uniform dt invariance
    w = 0.5 * dt_mid
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return analytic_deg

    x2 = float(np.sum(w * x_mid * x_mid) / w_sum)
    dx2 = float(np.sum(w * dx_dt * dx_dt) / w_sum)
    if x2 <= 0.0 or dx2 <= 0.0:
        return analytic_deg

    omega_est = sqrt(dx2 / x2)
    in_phase = float(np.sum(w * x_mid * y_mid) / w_sum)
    quadrature = float(-np.sum(w * dx_dt * y_mid) / (w_sum * omega_est))
    if not (isfinite(in_phase) and isfinite(quadrature)):
        return analytic_deg
    if hypot_val := sqrt(in_phase * in_phase + quadrature * quadrature):
        if hypot_val <= 1.0e-18:
            return analytic_deg
        return degrees(atan2(quadrature, in_phase))
    return analytic_deg


class CathodePlumeCoupler:
    """Self-consistent external hollow-cathode plume & near-exit potential coupler."""

    def __init__(
        self,
        config: CathodePlumeConfig,
        *,
        initial_state: CathodePlumeState | None = None,
        initial_beam_current_a: float = 0.02,
        initial_n_e_m3: float = 1.0e17,
        initial_t_e_ev: float = 2.5,
        initial_b_plume_t: float = 0.002,
        initial_leak_current_a: float = 0.0,
    ) -> None:
        if not isinstance(config, CathodePlumeConfig):
            raise PIC2DValidationError(
                f"config must be a CathodePlumeConfig, not {type(config).__name__}"
            )
        self._config = config
        if initial_state is not None:
            if not isinstance(initial_state, CathodePlumeState):
                raise PIC2DValidationError(
                    "initial_state must be a CathodePlumeState, "
                    f"not {type(initial_state).__name__}"
                )
            self._state = initial_state.copy()
        else:
            self._state = self.equilibrium_state(
                config,
                i_beam_a=initial_beam_current_a,
                n_e_m3=initial_n_e_m3,
                t_e_ev=initial_t_e_ev,
                b_plume_t=initial_b_plume_t,
                i_leak_a=initial_leak_current_a,
            )
        self._last_result: CathodePlumeStepResult = self._build_result_from_state(
            self._state, i_discharge_a=None, b_vec_rz_t=None
        )

    @property
    def config(self) -> CathodePlumeConfig:
        """Immutable coupler configuration."""
        return self._config

    @property
    def state(self) -> CathodePlumeState:
        """Snapshot copy of the current dynamical state."""
        return self._state.copy()

    @property
    def last_result(self) -> CathodePlumeStepResult:
        """Telemetry snapshot from the most recent step (or initial state)."""
        return self._last_result

    @staticmethod
    def _bridge_voltage_components(
        config: CathodePlumeConfig,
        i_cathode_a: float,
        r_plume_ohm: float,
        g_cl: float,
    ) -> tuple[float, float, float]:
        """Return ``(v_coupling, v_sheath_orifice, v_double_layer)`` for current ``i_cathode_a``."""
        i_e = max(i_cathode_a, 0.0)
        v_dl = (i_e / g_cl) ** (2.0 / 3.0) if i_e > 0.0 else 0.0
        v_sheath = config.orifice_sheath_base_v + v_dl
        v_c = config.v_keeper_v + v_sheath + i_e * r_plume_ohm
        return v_c, v_sheath, v_dl

    @staticmethod
    def _invert_bridge_current(
        config: CathodePlumeConfig,
        v_coupling_v: float,
        r_plume_ohm: float,
        g_cl: float,
    ) -> float:
        """Exact inverse of ``V_bridge(I_e) = V_coupling`` for ``I_e >= 0``."""
        v_base = config.v_keeper_v + config.orifice_sheath_base_v
        rhs = v_coupling_v - v_base
        if rhs <= 0.0:
            return 0.0
        k_dl = g_cl ** (-2.0 / 3.0)
        u = solve_depressed_cubic_nonneg(r_plume_ohm, k_dl, rhs)
        return u * u * u

    @staticmethod
    def _thermionic_limit_for_voltage(
        config: CathodePlumeConfig,
        v_coupling_v: float,
        r_plume_ohm: float,
        d_dl_m: float,
        i_guess_a: float,
    ) -> tuple[float, float]:
        """Self-consistent Richardson-Dushman limit ``(I_RD, V_DL_eff)`` at ``v_coupling_v``."""
        v_base = config.v_keeper_v + config.orifice_sheath_base_v
        i_cur = max(i_guess_a, 0.0)
        v_dl = max(v_coupling_v - v_base - i_cur * r_plume_ohm, 0.0)
        i_rd = 0.0
        for _ in range(16):
            e_dl = v_dl / d_dl_m
            i_rd = richardson_dushman_current_a(
                temperature_k=config.emitter_temperature_k,
                work_function_ev=config.work_function_ev,
                area_m2=config.emitter_area_m2,
                richardson_constant_a_m2_k2=config.richardson_constant_a_m2_k2,
                electric_field_v_per_m=e_dl,
                include_schottky=config.include_schottky,
            )
            v_dl_next = max(v_coupling_v - v_base - i_rd * r_plume_ohm, 0.0)
            if abs(v_dl_next - v_dl) <= 1.0e-14 * max(v_dl_next, 1.0):
                v_dl = v_dl_next
                break
            v_dl = v_dl_next
        i_rd = richardson_dushman_current_a(
            temperature_k=config.emitter_temperature_k,
            work_function_ev=config.work_function_ev,
            area_m2=config.emitter_area_m2,
            richardson_constant_a_m2_k2=config.richardson_constant_a_m2_k2,
            electric_field_v_per_m=v_dl / d_dl_m,
            include_schottky=config.include_schottky,
        )
        return i_rd, v_dl

    @classmethod
    def equilibrium_state(
        cls,
        config: CathodePlumeConfig,
        *,
        i_beam_a: float = 0.02,
        n_e_m3: float = 1.0e17,
        t_e_ev: float = 2.5,
        b_plume_t: float = 0.002,
        i_leak_a: float = 0.0,
        b_vec_rz_t: tuple[float, float] | None = None,
    ) -> CathodePlumeState:
        """Compute exact steady-state equilibrium for given beam and plume conditions."""
        if not isinstance(config, CathodePlumeConfig):
            raise PIC2DValidationError(
                f"config must be a CathodePlumeConfig, not {type(config).__name__}"
            )
        i_beam = _nonnegative("i_beam_a", i_beam_a)
        i_leak = _finite("i_leak_a", i_leak_a)
        n_e = _positive("n_e_m3", n_e_m3)
        t_e = _positive("t_e_ev", t_e_ev)
        b_mag = abs(_finite("b_plume_t", b_plume_t))
        if b_vec_rz_t is not None:
            b_mag = sqrt(
                _finite("b_r_t", b_vec_rz_t[0]) ** 2
                + _finite("b_z_t", b_vec_rz_t[1]) ** 2
            )

        r_plume, _ = plume_bridge_resistance_ohm(
            config, n_e, t_e, b_mag, b_vec_rz_t=b_vec_rz_t
        )
        d_dl = double_layer_gap_m(config, n_e)
        g_cl = child_langmuir_perveance(
            config.orifice_area_m2, d_dl, bipolar_factor=config.bipolar_cl_factor
        )

        i_target = max(i_beam + i_leak, 0.0)
        v_c_raw, v_sheath, v_dl = cls._bridge_voltage_components(
            config, i_target, r_plume, g_cl
        )
        i_cathode = i_target

        if config.mode == "fixed_emitter":
            i_rd, _ = cls._thermionic_limit_for_voltage(
                config, v_c_raw, r_plume, d_dl, i_target
            )
            if i_cathode > i_rd:
                # Emission-starved steady state floats up to v_coupling_max_v
                v_c_clamped = config.v_coupling_max_v
                i_rd_max, v_dl_max = cls._thermionic_limit_for_voltage(
                    config, v_c_clamped, r_plume, d_dl, i_rd
                )
                i_cathode = i_rd_max
                v_c = v_c_clamped
                v_dl = v_dl_max
                v_sheath = config.orifice_sheath_base_v + v_dl
            else:
                v_c = _clamp(v_c_raw, config.v_coupling_min_v, config.v_coupling_max_v)
                if v_c != v_c_raw:
                    i_cathode = min(
                        cls._invert_bridge_current(config, v_c, r_plume, g_cl), i_rd
                    )
                    _, v_sheath, v_dl = cls._bridge_voltage_components(
                        config, i_cathode, r_plume, g_cl
                    )
        else:
            v_c = _clamp(v_c_raw, config.v_coupling_min_v, config.v_coupling_max_v)
            if v_c != v_c_raw:
                i_cathode = cls._invert_bridge_current(config, v_c, r_plume, g_cl)
                _, v_sheath, v_dl = cls._bridge_voltage_components(
                    config, i_cathode, r_plume, g_cl
                )

        # Differential resistance for analytical breathing-mode phase lag
        r_diff = r_plume
        if i_cathode > 0.0:
            r_diff += (2.0 / 3.0) * (g_cl ** (-2.0 / 3.0)) * (i_cathode ** (-1.0 / 3.0))
        tau_eff = config.plume_capacitance_f * r_diff
        phase_lag_deg = degrees(
            atan2(2.0 * pi * config.reference_breathing_freq_hz * tau_eff, 1.0)
        )

        return CathodePlumeState(
            v_coupling_v=v_c,
            v_plume_exit_v=config.cathode_reference_v + v_c,
            i_cathode_a=i_cathode,
            i_beam_a=i_beam,
            i_leak_a=i_leak,
            r_plume_ohm=r_plume,
            v_sheath_orifice_v=v_sheath,
            v_double_layer_v=v_dl,
            n_e_m3=n_e,
            t_e_ev=t_e,
            b_plume_t=b_mag,
            time_s=0.0,
            steps=0,
            breathing_phase_lag_deg=phase_lag_deg,
            history_time_s=[],
            history_i_beam_a=[],
            history_v_coupling_v=[],
        )

    def _build_result_from_state(
        self,
        st: CathodePlumeState,
        *,
        i_discharge_a: float | None,
        b_vec_rz_t: tuple[float, float] | None,
    ) -> CathodePlumeStepResult:
        cfg = self._config
        r_plume, tr = plume_bridge_resistance_ohm(
            cfg, st.n_e_m3, st.t_e_ev, st.b_plume_t, b_vec_rz_t=b_vec_rz_t
        )
        d_dl = double_layer_gap_m(cfg, st.n_e_m3)
        g_cl = child_langmuir_perveance(
            cfg.orifice_area_m2, d_dl, bipolar_factor=cfg.bipolar_cl_factor
        )
        i_cl = g_cl * (max(st.v_double_layer_v, 0.0) ** 1.5)
        i_rd = richardson_dushman_current_a(
            temperature_k=cfg.emitter_temperature_k,
            work_function_ev=cfg.work_function_ev,
            area_m2=cfg.emitter_area_m2,
            richardson_constant_a_m2_k2=cfg.richardson_constant_a_m2_k2,
            electric_field_v_per_m=max(st.v_double_layer_v, 0.0) / d_dl,
            include_schottky=cfg.include_schottky,
        )
        emission_limited = bool(
            cfg.mode == "fixed_emitter" and st.i_cathode_a >= 0.999999 * i_rd and i_cl > i_rd
        )

        i_net = st.i_beam_a + st.i_leak_a - st.i_cathode_a
        if i_discharge_a is not None:
            i_d = _nonnegative("i_discharge_a", i_discharge_a)
            beam_util = _clamp(st.i_beam_a / i_d, 0.0, 1.0) if i_d > 0.0 else 0.0
        else:
            denom = max(st.i_cathode_a, st.i_beam_a + max(st.i_leak_a, 0.0))
            beam_util = _clamp(st.i_beam_a / denom, 0.0, 1.0) if denom > 0.0 else 0.0

        r_diff = r_plume
        if st.i_cathode_a > 0.0 and not emission_limited:
            r_diff += (2.0 / 3.0) * (g_cl ** (-2.0 / 3.0)) * (st.i_cathode_a ** (-1.0 / 3.0))
        tau_rc = cfg.plume_capacitance_f * r_plume
        tau_eff = cfg.plume_capacitance_f * r_diff

        return CathodePlumeStepResult(
            V_coupling_V=st.v_coupling_v,
            V_plume_exit_V=st.v_plume_exit_v,
            R_plume_ohm=st.r_plume_ohm,
            I_beam_A=st.i_beam_a,
            I_cathode_A=st.i_cathode_a,
            net_spacecraft_current_A=i_net,
            beam_utilization=beam_util,
            breathing_phase_lag_deg=st.breathing_phase_lag_deg,
            V_keeper_V=cfg.v_keeper_v,
            V_sheath_orifice_V=st.v_sheath_orifice_v,
            V_double_layer_V=st.v_double_layer_v,
            V_plume_drop_V=st.i_cathode_a * st.r_plume_ohm,
            E_drift_eV=st.v_double_layer_v,
            I_leak_A=st.i_leak_a,
            I_richardson_A=i_rd,
            I_child_langmuir_A=i_cl,
            tau_rc_s=tau_rc,
            tau_eff_s=tau_eff,
            omega_ce_rad_s=tr["omega_ce_rad_s"],
            nu_eff_hz=tr["nu_eff_hz"],
            hall_parameter=tr["hall_parameter"],
            sigma_perp_s_m=tr["sigma_perp_s_m"],
            mu_perp_m2_vs=tr["mu_perp_m2_vs"],
            emission_limited=emission_limited,
            time_s=st.time_s,
            steps=st.steps,
        )

    def _advance_substep_rc_bridge(
        self,
        h_s: float,
        v_c_prev: float,
        i_target_prev: float,
        i_target_curr: float,
        r_plume: float,
        g_cl: float,
        d_dl: float,
        *,
        enforce_thermionic_cap: bool,
    ) -> tuple[float, float, float, float]:
        """Advance one TR-BDF2 substep of ``C_plume * dV_c/dt = I_target - I_e(V_c)``.

        Returns ``(v_c_new, i_cathode_new, v_sheath_new, v_dl_new)``.
        """
        cfg = self._config
        c_plume = cfg.plume_capacitance_f
        v_base = cfg.v_keeper_v + cfg.orifice_sheath_base_v
        k_dl = g_cl ** (-2.0 / 3.0)

        if c_plume <= 0.0:
            i_e = max(i_target_curr, 0.0)
            v_c_raw, v_sheath, v_dl = self._bridge_voltage_components(
                cfg, i_e, r_plume, g_cl
            )
            if enforce_thermionic_cap:
                i_rd, _ = self._thermionic_limit_for_voltage(
                    cfg, v_c_raw, r_plume, d_dl, i_e
                )
                if i_e > i_rd:
                    v_c = cfg.v_coupling_max_v
                    i_e, v_dl = self._thermionic_limit_for_voltage(
                        cfg, v_c, r_plume, d_dl, i_rd
                    )
                    v_sheath = cfg.orifice_sheath_base_v + v_dl
                    return v_c, i_e, v_sheath, v_dl
            v_c = _clamp(v_c_raw, cfg.v_coupling_min_v, cfg.v_coupling_max_v)
            if v_c != v_c_raw:
                i_e = self._invert_bridge_current(cfg, v_c, r_plume, g_cl)
                _, v_sheath, v_dl = self._bridge_voltage_components(
                    cfg, i_e, r_plume, g_cl
                )
            return v_c, i_e, v_sheath, v_dl

        # For very stiff steps (h > 2 * tau_rc), implicit backward Euler is strictly
        # monotone and L-stable with zero overshoot; for resolved steps (h <= 2 * tau_rc),
        # 2-stage TR-BDF2 is both 2nd-order accurate and strictly monotone.
        if h_s > 2.0 * c_plume * r_plume:
            alpha_be = h_s / c_plume
            rhs_be = v_c_prev + alpha_be * i_target_curr
            u_be = solve_depressed_cubic_nonneg(r_plume + alpha_be, k_dl, rhs_be - v_base)
            i_be = u_be * u_be * u_be
            if enforce_thermionic_cap:
                v_trial = (
                    self._bridge_voltage_components(cfg, i_be, r_plume, g_cl)[0]
                    if i_be > 0.0
                    else rhs_be
                )
                i_rd_be, _ = self._thermionic_limit_for_voltage(
                    cfg, v_trial, r_plume, d_dl, i_be
                )
                if i_be > i_rd_be:
                    v_c_new = _clamp(
                        rhs_be - alpha_be * i_rd_be,
                        cfg.v_coupling_min_v,
                        cfg.v_coupling_max_v,
                    )
                    i_cathode, v_dl = self._thermionic_limit_for_voltage(
                        cfg, v_c_new, r_plume, d_dl, i_rd_be
                    )
                    v_sheath = cfg.orifice_sheath_base_v + v_dl
                    return v_c_new, i_cathode, v_sheath, v_dl
            if i_be > 0.0:
                v_c_raw, v_sheath, v_dl = self._bridge_voltage_components(
                    cfg, i_be, r_plume, g_cl
                )
                v_c_new = _clamp(v_c_raw, cfg.v_coupling_min_v, cfg.v_coupling_max_v)
                if v_c_new != v_c_raw:
                    i_be = self._invert_bridge_current(cfg, v_c_new, r_plume, g_cl)
                    _, v_sheath, v_dl = self._bridge_voltage_components(
                        cfg, i_be, r_plume, g_cl
                    )
            else:
                v_c_new = _clamp(rhs_be, cfg.v_coupling_min_v, cfg.v_coupling_max_v)
                v_dl = 0.0
                v_sheath = cfg.orifice_sheath_base_v
            return v_c_new, i_be, v_sheath, v_dl

        # Instantaneous bridge current at start of substep under current plasma state
        i_e_start = self._invert_bridge_current(cfg, v_c_prev, r_plume, g_cl)
        if enforce_thermionic_cap:
            i_rd_start, _ = self._thermionic_limit_for_voltage(
                cfg, v_c_prev, r_plume, d_dl, i_e_start
            )
            i_e_start = min(i_e_start, i_rd_start)

        alpha = 0.5 * _TRBDF2_GAMMA * h_s / c_plume
        i_target_mid = (
            i_target_prev + _TRBDF2_GAMMA * (i_target_curr - i_target_prev)
        )

        # Stage 1 (Trapezoidal over gamma * h):
        rhs1 = v_c_prev + alpha * (i_target_prev - i_e_start + i_target_mid)
        u1 = solve_depressed_cubic_nonneg(r_plume + alpha, k_dl, rhs1 - v_base)
        i_e1 = u1 * u1 * u1
        if enforce_thermionic_cap:
            v1_trial = (
                self._bridge_voltage_components(cfg, i_e1, r_plume, g_cl)[0]
                if i_e1 > 0.0
                else rhs1
            )
            i_rd1, _ = self._thermionic_limit_for_voltage(
                cfg, v1_trial, r_plume, d_dl, i_e1
            )
            if i_e1 > i_rd1:
                i_e1 = i_rd1
                v1 = _clamp(
                    v_c_prev + alpha * (i_target_prev - i_e_start + i_target_mid - i_e1),
                    cfg.v_coupling_min_v,
                    cfg.v_coupling_max_v,
                )
            else:
                v1 = _clamp(v1_trial, cfg.v_coupling_min_v, cfg.v_coupling_max_v)
        else:
            v1_raw = (
                self._bridge_voltage_components(cfg, i_e1, r_plume, g_cl)[0]
                if i_e1 > 0.0
                else rhs1
            )
            v1 = _clamp(v1_raw, cfg.v_coupling_min_v, cfg.v_coupling_max_v)

        # Stage 2 (BDF2 over (1 - gamma) * h):
        v_pred = _TRBDF2_A1 * v1 - _TRBDF2_A0 * v_c_prev
        rhs2 = v_pred + _TRBDF2_B2 * (h_s / c_plume) * i_target_curr
        alpha2 = _TRBDF2_B2 * h_s / c_plume
        u2 = solve_depressed_cubic_nonneg(r_plume + alpha2, k_dl, rhs2 - v_base)
        i_e2 = u2 * u2 * u2

        if enforce_thermionic_cap:
            v2_trial = (
                self._bridge_voltage_components(cfg, i_e2, r_plume, g_cl)[0]
                if i_e2 > 0.0
                else rhs2
            )
            i_rd2, _ = self._thermionic_limit_for_voltage(
                cfg, v2_trial, r_plume, d_dl, i_e2
            )
            if i_e2 > i_rd2:
                v_c_new = _clamp(
                    rhs2 - alpha2 * i_rd2,
                    cfg.v_coupling_min_v,
                    cfg.v_coupling_max_v,
                )
                i_cathode, v_dl = self._thermionic_limit_for_voltage(
                    cfg, v_c_new, r_plume, d_dl, i_rd2
                )
                v_sheath = cfg.orifice_sheath_base_v + v_dl
                return v_c_new, i_cathode, v_sheath, v_dl

        if i_e2 > 0.0:
            v_c_raw, v_sheath, v_dl = self._bridge_voltage_components(
                cfg, i_e2, r_plume, g_cl
            )
            v_c_new = _clamp(v_c_raw, cfg.v_coupling_min_v, cfg.v_coupling_max_v)
            if v_c_new != v_c_raw:
                i_e2 = self._invert_bridge_current(cfg, v_c_new, r_plume, g_cl)
                _, v_sheath, v_dl = self._bridge_voltage_components(
                    cfg, i_e2, r_plume, g_cl
                )
        else:
            v_c_new = _clamp(rhs2, cfg.v_coupling_min_v, cfg.v_coupling_max_v)
            v_dl = 0.0
            v_sheath = cfg.orifice_sheath_base_v

        return v_c_new, i_e2, v_sheath, v_dl

    def step_coupling(
        self,
        dt_s: float,
        *,
        i_beam_a: float,
        n_e_m3: float,
        t_e_ev: float,
        b_plume_t: float,
        phi_plume_v: float | None = None,
        i_leak_a: float = 0.0,
        i_discharge_a: float | None = None,
        b_vec_rz_t: tuple[float, float] | None = None,
        substeps: int = 1,
    ) -> CathodePlumeStepResult:
        """Advance the coupled cathode-plume bridge by ``dt_s``.

        Parameters
        ----------
        dt_s:
            Positive time step (seconds).
        i_beam_a:
            Instantaneous ion beam current leaving the exit plume (amperes).
        n_e_m3:
            Near-exit plume electron density ``n_e`` (m^-3).
        t_e_ev:
            Near-exit plume electron temperature ``T_e`` (eV).
        b_plume_t:
            Fringing magnetic field magnitude ``B_plume`` (tesla). Ignored in
            favor of ``|b_vec_rz_t|`` when ``b_vec_rz_t`` is provided.
        phi_plume_v:
            Optional instantaneous plasma potential at the plume boundary (V).
            In ``"fixed_emitter"`` mode, drives orifice double-layer extraction
            toward ``phi_plume_v - cathode_reference_v`` with RC relaxation.
            When ``None``, the plume potential floats self-consistently via the
            capacitive current balance ODE in both modes.
        i_leak_a:
            Optional non-beam leakage / channel-return current (amperes).
        i_discharge_a:
            Optional total anode discharge current (amperes) for computing
            ``beam_utilization = I_beam / I_discharge``.
        b_vec_rz_t:
            Optional 2-tuple ``(B_r, B_z)`` in tesla for exact cross-field angle
            projection along the cathode-to-exit bridge.
        substeps:
            Number of uniform internal sub-steps (default ``1``).
        """
        dt = _positive("dt_s", dt_s)
        i_beam = _nonnegative("i_beam_a", i_beam_a)
        n_e = _positive("n_e_m3", n_e_m3)
        t_e = _positive("t_e_ev", t_e_ev)
        b_mag = abs(_finite("b_plume_t", b_plume_t))
        i_leak = _finite("i_leak_a", i_leak_a)
        n_sub = _integer("substeps", substeps, minimum=1)
        phi_ext = None if phi_plume_v is None else _finite("phi_plume_v", phi_plume_v)
        if b_vec_rz_t is not None:
            b_mag = sqrt(
                _finite("b_r_t", b_vec_rz_t[0]) ** 2
                + _finite("b_z_t", b_vec_rz_t[1]) ** 2
            )

        cfg = self._config
        r_plume, _ = plume_bridge_resistance_ohm(
            cfg, n_e, t_e, b_mag, b_vec_rz_t=b_vec_rz_t
        )
        d_dl = double_layer_gap_m(cfg, n_e)
        g_cl = child_langmuir_perveance(
            cfg.orifice_area_m2, d_dl, bipolar_factor=cfg.bipolar_cl_factor
        )

        st_prev = self._state
        v_c = st_prev.v_coupling_v
        i_target_curr = max(i_beam + i_leak, 0.0)
        i_target_prev = (
            max(st_prev.i_beam_a + st_prev.i_leak_a, 0.0)
            if st_prev.steps > 0
            else i_target_curr
        )

        if cfg.mode == "fixed_emitter" and phi_ext is not None:
            # Externally prescribed plume boundary potential drives emitter with RC relaxation
            v_target = _clamp(
                phi_ext - cfg.cathode_reference_v,
                cfg.v_coupling_min_v,
                cfg.v_coupling_max_v,
            )
            tau_rc = cfg.plume_capacitance_f * r_plume
            if tau_rc > 0.0:
                decay = exp(-dt / tau_rc) if (dt / tau_rc) < 700.0 else 0.0
                v_c = v_target + (v_c - v_target) * decay
            else:
                v_c = v_target
            i_bridge = self._invert_bridge_current(cfg, v_c, r_plume, g_cl)
            i_rd, v_dl_rd = self._thermionic_limit_for_voltage(
                cfg, v_c, r_plume, d_dl, i_bridge
            )
            if i_bridge > i_rd:
                i_cathode = i_rd
                v_dl = v_dl_rd
                v_sheath = cfg.orifice_sheath_base_v + v_dl
            else:
                i_cathode = i_bridge
                _, v_sheath, v_dl = self._bridge_voltage_components(
                    cfg, i_cathode, r_plume, g_cl
                )
        else:
            enforce_rd = cfg.mode == "fixed_emitter"
            h = dt / n_sub
            i_cathode = st_prev.i_cathode_a
            v_sheath = st_prev.v_sheath_orifice_v
            v_dl = st_prev.v_double_layer_v
            for k in range(n_sub):
                f0 = k / n_sub
                f1 = (k + 1) / n_sub
                it0 = i_target_prev + f0 * (i_target_curr - i_target_prev)
                it1 = i_target_prev + f1 * (i_target_curr - i_target_prev)
                v_c, i_cathode, v_sheath, v_dl = self._advance_substep_rc_bridge(
                    h,
                    v_c,
                    it0,
                    it1,
                    r_plume,
                    g_cl,
                    d_dl,
                    enforce_thermionic_cap=enforce_rd,
                )

        new_time_s = st_prev.time_s + dt
        new_steps = st_prev.steps + 1

        # Update rolling history window for empirical breathing-mode phase lag
        hist_t = list(st_prev.history_time_s)
        hist_ib = list(st_prev.history_i_beam_a)
        hist_vc = list(st_prev.history_v_coupling_v)
        hist_t.append(new_time_s)
        hist_ib.append(i_beam)
        hist_vc.append(v_c)
        max_len = cfg.history_window
        if len(hist_t) > max_len:
            trim = len(hist_t) - max_len
            hist_t = hist_t[trim:]
            hist_ib = hist_ib[trim:]
            hist_vc = hist_vc[trim:]

        r_diff = r_plume
        if i_cathode > 0.0:
            r_diff += (2.0 / 3.0) * (g_cl ** (-2.0 / 3.0)) * (i_cathode ** (-1.0 / 3.0))
        tau_eff = cfg.plume_capacitance_f * r_diff
        phase_lag_deg = _estimate_breathing_phase_lag_deg(
            hist_t,
            hist_ib,
            hist_vc,
            tau_eff_s=tau_eff,
            reference_freq_hz=cfg.reference_breathing_freq_hz,
        )

        self._state = CathodePlumeState(
            v_coupling_v=v_c,
            v_plume_exit_v=cfg.cathode_reference_v + v_c,
            i_cathode_a=i_cathode,
            i_beam_a=i_beam,
            i_leak_a=i_leak,
            r_plume_ohm=r_plume,
            v_sheath_orifice_v=v_sheath,
            v_double_layer_v=v_dl,
            n_e_m3=n_e,
            t_e_ev=t_e,
            b_plume_t=b_mag,
            time_s=new_time_s,
            steps=new_steps,
            breathing_phase_lag_deg=phase_lag_deg,
            history_time_s=hist_t,
            history_i_beam_a=hist_ib,
            history_v_coupling_v=hist_vc,
        )
        self._last_result = self._build_result_from_state(
            self._state, i_discharge_a=i_discharge_a, b_vec_rz_t=b_vec_rz_t
        )
        return self._last_result

    def plume_boundary_potential(
        self,
        r_m: np.ndarray | float,
        z_m: np.ndarray | float | None = None,
        *,
        include_cathode_well: bool = True,
    ) -> np.ndarray:
        """Spatially resolved plume boundary potential ``phi_bc(r, z, t)`` (volts).

        Uses an exact regularized isothermal Boltzmann plume profile decaying
        from ``V_plume_exit_V`` at the exit beam core ``(beam_center_r_m, exit_z_m)``
        toward ``far_field_potential_v`` at large radial/axial distances, with an
        optional smooth localized potential depression around the cathode keeper
        orifice ``(cathode_r_m, cathode_z_m)``.
        """
        cfg = self._config
        st = self._state
        r_arr = np.asarray(r_m, dtype=np.float64)
        z_arr = (
            np.full_like(r_arr, cfg.exit_z_m, dtype=np.float64)
            if z_m is None
            else np.asarray(z_m, dtype=np.float64)
        )
        r_b, z_b = np.broadcast_arrays(r_arr, z_arr)

        phi_core = st.v_plume_exit_v
        phi_far = cfg.far_field_potential_v
        t_e = max(st.t_e_ev, 1.0e-3)
        delta_v = phi_core - phi_far

        if delta_v <= 0.0:
            return np.full(r_b.shape, phi_core, dtype=np.float64)

        dz_down = np.maximum(z_b - cfg.exit_z_m, 0.0)
        tan_th = tan(radians(cfg.plume_divergence_deg))
        w_z = cfg.exit_r_m + dz_down * tan_th
        axial_factor = (cfg.exit_r_m / w_z) ** 2
        dr_beam = r_b - cfg.beam_center_r_m
        radial_factor = np.exp(-0.5 * (dr_beam / w_z) ** 2)
        n_norm = axial_factor * radial_factor

        # Smooth Boltzmann floor so phi -> phi_far as n_norm -> 0 and phi == phi_core at n_norm == 1
        arg = min(delta_v / t_e, 700.0)
        n_floor = exp(-arg)
        n_reg = n_floor + (1.0 - n_floor) * n_norm
        phi = phi_core + t_e * np.log(np.maximum(n_reg, 1.0e-300))

        if include_cathode_well:
            phi_keeper = cfg.cathode_reference_v + cfg.v_keeper_v
            sigma_c = max(
                min(2.0 * cfg.orifice_radius_m, 0.25 * cfg.bridge_length_m),
                1.0e-5,
            )
            dist2_c = (r_b - cfg.cathode_r_m) ** 2 + (z_b - cfg.cathode_z_m) ** 2
            well_weight = np.exp(-0.5 * dist2_c / (sigma_c * sigma_c))
            # Pull potential smoothly toward keeper potential only where plume exceeds keeper
            phi = phi - well_weight * np.maximum(phi - phi_keeper, 0.0)

        return np.clip(phi, min(phi_far, phi_core), max(phi_far, phi_core))

    def injection_distribution_params(self) -> dict[str, Any]:
        """Parameters of the shifted-Maxwellian cathode electron injection distribution.

        Electrons leave the cathode orifice with isotropic thermal temperature
        ``cathode_electron_temp_ev`` plus directed drift energy
        ``E_drift = e * V_double_layer`` aimed from ``(r_c, z_c)`` toward the
        exit plume core ``(beam_center_r_m, exit_z_m)``.
        """
        cfg = self._config
        st = self._state
        v_dl = max(st.v_double_layer_v, 0.0)
        t_ec = cfg.cathode_electron_temp_ev
        v_th = sqrt(EV_J * t_ec / ELECTRON_MASS_KG)
        v_drift = sqrt(2.0 * EV_J * v_dl / ELECTRON_MASS_KG)

        # Unit vector from cathode orifice toward exit plume beam core
        dr = cfg.beam_center_r_m - cfg.cathode_r_m
        dz = cfg.exit_z_m - cfg.cathode_z_m
        norm = sqrt(dr * dr + dz * dz)
        if norm > 0.0:
            u_r, u_z = dr / norm, dz / norm
        else:
            u_r, u_z = 0.0, -1.0

        return {
            "i_cathode_a": st.i_cathode_a,
            "cathode_electron_temp_ev": t_ec,
            "v_double_layer_v": v_dl,
            "e_drift_ev": v_dl,
            "e_drift_j": EV_J * v_dl,
            "v_thermal_m_per_s": v_th,
            "v_drift_m_per_s": v_drift,
            "drift_direction_rz": (u_r, u_z),
            "mean_kinetic_energy_ev": 1.5 * t_ec + v_dl,
        }

    def sample_injected_electrons(
        self,
        count: int,
        *,
        rng: np.random.Generator | None = None,
        annulus_bounds: tuple[float, float, float, float] | None = None,
    ) -> ParticleArrays:
        """Sample ``count`` cathode electrons with Maxwellian + double-layer drift energy.

        Parameters
        ----------
        count:
            Number of macro-electrons to sample (``>= 0``).
        rng:
            Optional NumPy ``Generator`` (defaults to ``np.random.default_rng()``).
        annulus_bounds:
            Optional ``(r_inner_m, r_outer_m, z_start_m, z_end_m)`` matching
            ``CathodeConfig``; when ``None``, samples uniformly in annular volume
            within ``orifice_radius_m`` of ``(cathode_r_m, cathode_z_m)``.
        """
        n = _integer("count", count, minimum=0)
        if n == 0:
            return ParticleArrays.empty()

        gen = np.random.default_rng() if rng is None else rng
        cfg = self._config
        params = self.injection_distribution_params()
        v_th = float(params["v_thermal_m_per_s"])
        v_drift = float(params["v_drift_m_per_s"])
        u_r, u_z = params["drift_direction_rz"]

        if annulus_bounds is not None:
            r_in, r_out, z_start, z_end = (float(x) for x in annulus_bounds)
            if not (0.0 <= r_in < r_out and z_start < z_end):
                raise PIC2DValidationError(
                    "annulus_bounds must satisfy 0 <= r_inner < r_outer and z_start < z_end"
                )
        else:
            r_in = max(cfg.cathode_r_m - cfg.orifice_radius_m, 0.0)
            r_out = cfg.cathode_r_m + cfg.orifice_radius_m
            z_start = cfg.cathode_z_m - cfg.orifice_radius_m
            z_end = cfg.cathode_z_m + cfg.orifice_radius_m

        u_pos = gen.random((2, n))
        r = np.sqrt(r_in * r_in + u_pos[0] * (r_out * r_out - r_in * r_in))
        z = z_start + u_pos[1] * (z_end - z_start)

        vr = gen.normal(loc=v_drift * u_r, scale=v_th, size=n)
        vt = gen.normal(loc=0.0, scale=v_th, size=n)
        vz = gen.normal(loc=v_drift * u_z, scale=v_th, size=n)
        return ParticleArrays(r, z, vr, vt, vz)

    def macro_electrons_per_step(self, dt_s: float, macro_weight: float) -> float:
        """Macro-electron emission rate per PIC step for ``backend.set_emission_rate``."""
        dt = _positive("dt_s", dt_s)
        weight = _positive("macro_weight", macro_weight)
        return self._state.i_cathode_a * dt / (ELEMENTARY_CHARGE_C * weight)

    def extract_pic2d_plume_inputs(
        self,
        grid: Grid2D,
        diag: Mapping[str, np.ndarray],
        *,
        b_r_t: np.ndarray | None = None,
        b_z_t: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Extract near-exit plume ``(n_e, T_e, phi_plume, B_plume)`` from PIC2D arrays.

        Averages over the bridge region spanning ``[exit_z_m, max(cathode_z_m, exit_z_m + dz)]``
        and ``r <= max(cathode_r_m, exit_r_m)`` so ``brandt2016_live_runner.py`` or
        ``PIC2DSimulation`` can pass live PIC diagnostics straight into ``step_coupling``.
        """
        cfg = self._config
        n_e_map = np.asarray(diag["n_e_per_m3"], dtype=np.float64)
        t_e_map = np.asarray(diag["t_e_ev"], dtype=np.float64)
        phi_map = np.asarray(diag["phi_v"], dtype=np.float64)

        r_nodes = grid.r_m[:, None]
        z_nodes = grid.z_m[None, :]
        z_hi = max(cfg.cathode_z_m + cfg.orifice_radius_m, cfg.exit_z_m + 2.0 * grid.dz_m)
        r_hi = max(cfg.cathode_r_m + cfg.orifice_radius_m, cfg.exit_r_m)
        bridge_mask = (
            (z_nodes >= cfg.exit_z_m)
            & (z_nodes <= z_hi)
            & (r_nodes <= r_hi)
            & np.isfinite(n_e_map)
        )
        if not np.any(bridge_mask):
            bridge_mask = np.isfinite(n_e_map)

        ne_vals = np.maximum(n_e_map[bridge_mask], 0.0)
        te_vals = np.maximum(t_e_map[bridge_mask], 0.0)
        phi_vals = phi_map[bridge_mask]

        ne_mean = float(np.mean(ne_vals))
        ne_eff = max(ne_mean, 1.0e12)
        ne_sum = float(np.sum(ne_vals))
        if ne_sum > 0.0:
            te_eff = max(float(np.sum(ne_vals * te_vals) / ne_sum), 0.1)
            phi_eff = float(np.sum(ne_vals * phi_vals) / ne_sum)
        else:
            te_eff = max(float(np.mean(te_vals)), cfg.cathode_electron_temp_ev)
            phi_eff = float(np.mean(phi_vals))

        out: dict[str, Any] = {
            "n_e_m3": ne_eff,
            "t_e_ev": te_eff,
            "phi_plume_v": phi_eff,
        }
        if b_r_t is not None and b_z_t is not None:
            br_arr = np.asarray(b_r_t, dtype=np.float64)
            bz_arr = np.asarray(b_z_t, dtype=np.float64)
            br_mean = float(np.mean(br_arr[bridge_mask]))
            bz_mean = float(np.mean(bz_arr[bridge_mask]))
            out["b_plume_t"] = sqrt(br_mean * br_mean + bz_mean * bz_mean)
            out["b_vec_rz_t"] = (br_mean, bz_mean)
        else:
            out["b_plume_t"] = self._state.b_plume_t
            out["b_vec_rz_t"] = None
        return out

    def telemetry_dict(self) -> dict[str, Any]:
        """Return flat telemetry dictionary suitable for live JSONL logging."""
        return self._last_result.to_dict()

    def summary(self) -> dict[str, Any]:
        """Return a structured JSON-serializable summary for checkpointing & dashboards."""
        return {
            "enabled": self._config.enabled,
            "mode": self._config.mode,
            "telemetry": self._last_result.to_dict(),
            "injection": self.injection_distribution_params(),
            "config": self._config.to_dict(),
            "state": self._state.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize full coupler (configuration and dynamical state) to a dict."""
        return {
            "schema_version": 1,
            "config": self._config.to_dict(),
            "state": self._state.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CathodePlumeCoupler:
        """Reconstruct a ``CathodePlumeCoupler`` with exact state from ``to_dict()``."""
        if not isinstance(data, Mapping):
            raise PIC2DValidationError(
                f"CathodePlumeCoupler data must be a mapping, not {type(data).__name__}"
            )
        if "config" not in data or "state" not in data:
            raise PIC2DValidationError(
                "CathodePlumeCoupler serialized mapping requires 'config' and 'state'"
            )
        schema = data.get("schema_version", 1)
        if schema != 1:
            raise PIC2DValidationError(
                f"Unsupported CathodePlumeCoupler schema_version: {schema!r}"
            )
        cfg = CathodePlumeConfig.from_dict(data["config"])
        st = CathodePlumeState.from_dict(data["state"])
        return cls(cfg, initial_state=st)


__all__ = [
    "CHILD_LANGMUIR_K0",
    "RICHARDSON_UNIVERSAL_A_M2_K2",
    "CathodeMode",
    "CathodePlumeConfig",
    "CathodePlumeCoupler",
    "CathodePlumeState",
    "CathodePlumeStepResult",
    "child_langmuir_perveance",
    "coulomb_logarithm",
    "double_layer_gap_m",
    "plume_bridge_resistance_ohm",
    "plume_cross_field_transport",
    "richardson_dushman_current_a",
    "solve_depressed_cubic_nonneg",
]
