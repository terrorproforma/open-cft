"""1 m far-field collisionless + CEX plume ray-trace post-processor (R6 / audit §4.j).

Propagates exit-plane or far-plane Xe+ ion samples (or binned angular/energy flux) along
straight collisionless trajectories to a hemispherical detector surface at radius ``R_det``
(default ``1.0 m``) centered on the channel exit ``(r = 0, z = z_exit_m)``, computing exact
resonant charge-exchange (CEX) optical depth along each ray using the repository's hash-bound
Miller et al. (2002) Xe+ - Xe CEX cross-section loaded via :mod:`cft_revival.pic2d.ion_mcc`.

Each ray of flux weight ``w`` [ions/s] and optical depth ``tau = sigma_CEX(E) int_0^L n_g ds``
splits strictly conservatively into:

1. **Primary fast ions** arriving at ``R_det``: ``w * exp(-tau)`` (carries both ion current and
   axial momentum);
2. **Fast CEX neutrals** arriving at ``R_det``: ``w * (1 - exp(-tau))`` (uncharged, carries the
   exchanged ion's exact axial momentum / thrust along the original ray);
3. **Slow CEX ions** born along the plume at differential rate ``w * exp(-tau(s)) d tau(s)``
   (recorded as a radial-distance production profile for low-energy IEDF wings and back-flow
   estimation; integrates to ``w * (1 - exp(-tau))`` to machine precision).

References
----------
* J. S. Miller, S. H. Pullins, D. J. Levandier, Y. Chiu, and R. A. Dressler, "Xenon charge
  exchange cross sections for electrostatic thruster models", *J. Appl. Phys.* 91, 984-991
  (2002), doi:10.1063/1.1426246 (bound in ``spec/pic2d/xenon-ion-neutral-cross-sections-v1.json``).
* J. Duras et al., "Ion angular distribution simulation of the Highly Efficient Multistage
  Plasma Thruster", *J. Plasma Phys.* 83, 595830107 (2017), doi:10.1017/S0022377817000125.
* I. D. Boyd, "Review of Hall Thruster Plume Modeling", *J. Spacecr. Rockets* 38, 381-387
  (2001), doi:10.2514/2.3695.
* I. D. Boyd and R. A. Dressler, "Far field modeling of the plasma plume of a Hall thruster",
  *J. Appl. Phys.* 92, 1764-1774 (2002), doi:10.1063/1.1492014.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, pi, sqrt
from numbers import Real
from typing import Any, Literal

import numpy as np

from .cross_sections_xe import (
    XE_ION_NEUTRAL_SET_V1_FILE,
    XE_ION_NEUTRAL_SET_V1_PAYLOAD_SHA256,
    spec_path,
)
from .ion_mcc import IonNeutralCrossSections
from .models import (
    BOLTZMANN_J_PER_K,
    ELEMENTARY_CHARGE_C,
    EV_J,
    XENON_MASS_KG,
    ChannelGeometry,
    ParticleArrays,
    PIC2DValidationError,
)
from .simulation import THETA_BINS, plume_neutral_shape

DEFAULT_DETECTOR_RADIUS_M = 1.0
DEFAULT_NEUTRAL_TEMPERATURE_K = 300.0
DEFAULT_PATH_STEPS = 64
DEFAULT_SLOW_CEX_BINS = 32
DEFAULT_CHUNK_RAYS = 4096
CONSERVATION_RTOL = 1.0e-12

# Exact 4-point Gauss-Legendre quadrature on [0, 1] (integrates degree <= 7 polynomials exactly)
_GL4_A = sqrt((3.0 - 2.0 * sqrt(6.0 / 5.0)) / 7.0)
_GL4_B = sqrt((3.0 + 2.0 * sqrt(6.0 / 5.0)) / 7.0)
_GL4_W_A = (18.0 + sqrt(30.0)) / 36.0
_GL4_W_B = (18.0 - sqrt(30.0)) / 36.0
_GL4_NODES = np.array([0.5 * (1.0 - _GL4_B), 0.5 * (1.0 - _GL4_A), 0.5 * (1.0 + _GL4_A), 0.5 * (1.0 + _GL4_B)], dtype=np.float64)
_GL4_WEIGHTS = np.array([0.5 * _GL4_W_B, 0.5 * _GL4_W_A, 0.5 * _GL4_W_A, 0.5 * _GL4_W_B], dtype=np.float64)

NeutralDensityFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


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


def _positive_int(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    out = int(value)
    if out < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return out


def _vector(name: str, values: object, *, nonnegative: bool = False) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise PIC2DValidationError(f"{name} must be a 1-D array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise PIC2DValidationError(f"{name} must contain only finite values")
    if nonnegative and np.any(arr < 0.0):
        raise PIC2DValidationError(f"{name} must be non-negative")
    return arr


# -------------------------------------------------------------------------------------------------
# Single-source-of-truth Miller (2002) CEX cross-section & neutral density helpers
# -------------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_default_ion_neutral_cross_sections() -> IonNeutralCrossSections:
    """Load and hash-verify the repository's bound Miller (2002) Xe+ - Xe cross-section set."""

    cross_sections = IonNeutralCrossSections.from_file(spec_path(XE_ION_NEUTRAL_SET_V1_FILE))
    if cross_sections.payload_sha256 != XE_ION_NEUTRAL_SET_V1_PAYLOAD_SHA256:
        raise PIC2DValidationError(
            f"{XE_ION_NEUTRAL_SET_V1_FILE}: payload sha256 {cross_sections.payload_sha256} "
            f"differs from the pinned {XE_ION_NEUTRAL_SET_V1_PAYLOAD_SHA256}"
        )
    return cross_sections


def cex_cross_section_m2(
    energy_ev: np.ndarray | float,
    *,
    cross_sections: IonNeutralCrossSections | None = None,
) -> np.ndarray:
    """Evaluate Xe+ - Xe resonant CEX cross section [m^2] from ``ion_mcc.IonNeutralCrossSections``."""

    e = np.asarray(energy_ev, dtype=np.float64)
    if not np.isfinite(e).all():
        raise PIC2DValidationError("energy_ev must be finite")
    if np.any(e < 0.0):
        raise PIC2DValidationError("energy_ev must be non-negative")
    ion_xs = load_default_ion_neutral_cross_sections() if cross_sections is None else cross_sections
    if not isinstance(ion_xs, IonNeutralCrossSections):
        raise PIC2DValidationError("cross_sections must be an IonNeutralCrossSections instance")
    cex_process = ion_xs.processes[0]
    if cex_process.identifier != "cex":
        raise PIC2DValidationError(f"expected first ion process to be 'cex', got {cex_process.identifier!r}")
    return cex_process.at(e)


def background_neutral_density_m3(
    p_bg_pa: float,
    neutral_temperature_k: float = DEFAULT_NEUTRAL_TEMPERATURE_K,
) -> float:
    """Ideal-gas background chamber neutral number density ``n_bg = p_bg / (k_B T_g)`` [m^-3]."""

    p = _nonnegative_scalar("p_bg_pa", p_bg_pa)
    temp = _positive_scalar("neutral_temperature_k", neutral_temperature_k)
    return p / (BOLTZMANN_J_PER_K * temp)


def effusion_plume_neutral_density(
    geometry: ChannelGeometry,
    channel_neutral_density_m3: float,
    *,
    p_bg_pa: float = 0.0,
    neutral_temperature_k: float = DEFAULT_NEUTRAL_TEMPERATURE_K,
) -> NeutralDensityFn:
    """Build ``n_g(r, z)`` combining the PIC2D cosine-effusion plume model with tank background gas.

    Uses :func:`cft_revival.pic2d.simulation.plume_neutral_shape` (free-molecular Knudsen cosine
    effusion from the exit aperture, capped at ``0.5 * n_g,channel`` at the aperture) plus
    ``p_bg_pa / (k_B T_g)``.
    """

    if not isinstance(geometry, ChannelGeometry):
        raise PIC2DValidationError("geometry must be a ChannelGeometry instance")
    n_chan = _nonnegative_scalar("channel_neutral_density_m3", channel_neutral_density_m3)
    n_bg = background_neutral_density_m3(p_bg_pa, neutral_temperature_k)

    # Ensure effusion cone is evaluated downstream even if geometry has no simulation plume box
    geom_for_plume = geometry
    if not geometry.has_plume:
        geom_for_plume = ChannelGeometry(
            bore_radius_m=geometry.bore_radius_m,
            z_min_m=geometry.z_min_m,
            z_max_m=geometry.z_max_m,
            cone_start_z_m=geometry.cone_start_z_m,
            exit_radius_m=geometry.exit_radius_m,
            plume_radius_m=geometry.exit_radius_m + 1.0,
            plume_length_m=1.0,
        )

    def _density(r_m: np.ndarray, z_m: np.ndarray) -> np.ndarray:
        return n_chan * plume_neutral_shape(geom_for_plume, r_m, z_m) + n_bg

    return _density


def _build_neutral_density_evaluator(
    neutral_density_m3: NeutralDensityFn | float | None,
    p_bg_pa: float,
    neutral_temperature_k: float,
) -> tuple[NeutralDensityFn, float, str]:
    n_bg = background_neutral_density_m3(p_bg_pa, neutral_temperature_k)
    if neutral_density_m3 is None:
        def _const_bg(r_m: np.ndarray, z_m: np.ndarray) -> np.ndarray:
            del z_m
            return np.full_like(r_m, n_bg, dtype=np.float64)

        return _const_bg, n_bg, "background_pressure_only"

    if isinstance(neutral_density_m3, Real) and not isinstance(neutral_density_m3, (bool, np.bool_)):
        n_const = _nonnegative_scalar("neutral_density_m3", neutral_density_m3)
        total = n_const + n_bg

        def _const_total(r_m: np.ndarray, z_m: np.ndarray) -> np.ndarray:
            del z_m
            return np.full_like(r_m, total, dtype=np.float64)

        return _const_total, n_bg, "constant_density_plus_background"

    if not callable(neutral_density_m3):
        raise PIC2DValidationError(
            "neutral_density_m3 must be a callable (r_m, z_m) -> n_g_m3, a non-negative scalar, or None"
        )

    def _checked(r_m: np.ndarray, z_m: np.ndarray) -> np.ndarray:
        vals = np.asarray(neutral_density_m3(r_m, z_m), dtype=np.float64)
        vals = np.broadcast_to(vals, r_m.shape)
        if not np.isfinite(vals).all():
            raise PIC2DValidationError("neutral_density_m3 callable returned nonfinite values")
        if np.any(vals < 0.0):
            raise PIC2DValidationError("neutral_density_m3 callable returned negative values")
        return vals + n_bg

    return _checked, n_bg, "callable_profile_plus_background"


# -------------------------------------------------------------------------------------------------
# Divergence half-angle helpers
# -------------------------------------------------------------------------------------------------

def _ray_weighted_quantiles_deg(
    angles_deg: np.ndarray,
    weights: np.ndarray,
    quantiles: tuple[float, ...],
) -> tuple[float, ...]:
    """Weighted cumulative-flux half-angles from continuous ray arrival angles [deg]."""

    pos = weights > 0.0
    if not np.any(pos):
        return tuple(0.0 for _ in quantiles)
    ang = angles_deg[pos]
    w = weights[pos]
    order = np.argsort(ang, kind="mergesort")
    ang_s = ang[order]
    w_s = w[order]
    total = float(np.sum(w_s))
    if total <= 0.0:
        return tuple(0.0 for _ in quantiles)
    # Midpoint cumulative fraction for unbiased continuous quantile interpolation; collapses
    # identically to ang_s[0] when all rays share one angle.
    cdf = (np.cumsum(w_s) - 0.5 * w_s) / total
    return tuple(float(np.interp(q, cdf, ang_s, left=float(ang_s[0]), right=float(ang_s[-1]))) for q in quantiles)


def _binned_cos_quantiles_deg(
    theta_edges_deg: np.ndarray,
    bin_currents_a: np.ndarray,
    quantiles: tuple[float, ...],
) -> tuple[float, ...]:
    """Half-angles assuming uniform current per solid angle inside each angular bin."""

    total = float(np.sum(bin_currents_a))
    if total <= 0.0:
        return tuple(0.0 for _ in quantiles)
    cos_edges = np.cos(np.radians(theta_edges_deg))
    cum = np.concatenate(([0.0], np.cumsum(bin_currents_a)))
    results: list[float] = []
    for q in quantiles:
        target = q * total
        idx = int(np.searchsorted(cum, target, side="right")) - 1
        idx = min(max(idx, 0), bin_currents_a.size - 1)
        bin_i = float(bin_currents_a[idx])
        if bin_i <= 0.0:
            results.append(float(theta_edges_deg[idx]))
            continue
        frac = min(max((target - float(cum[idx])) / bin_i, 0.0), 1.0)
        cos_q = float(cos_edges[idx]) - frac * (float(cos_edges[idx]) - float(cos_edges[idx + 1]))
        results.append(float(np.degrees(np.arccos(min(max(cos_q, -1.0), 1.0)))))
    return tuple(results)


# -------------------------------------------------------------------------------------------------
# Result dataclass
# -------------------------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class FarFieldPlumeResult:
    """1 m far-field collisionless + CEX plume ray-trace result (§4.j)."""

    mode: Literal["rays", "binned"]
    detector_radius_m: float
    z_exit_m: float
    ray_count: int
    theta_edges_deg: np.ndarray
    theta_centers_deg: np.ndarray
    bin_solid_angle_sr: np.ndarray
    bin_area_m2: np.ndarray
    angular_ion_current_a: np.ndarray
    angular_ion_current_per_sr_a: np.ndarray
    angular_ion_current_density_a_per_m2: np.ndarray
    angular_fast_neutral_equiv_current_a: np.ndarray
    angular_fast_neutral_equiv_current_per_sr_a: np.ndarray
    angular_total_beam_equiv_current_per_sr_a: np.ndarray
    divergence_half_angle_50_deg: float
    divergence_half_angle_90_deg: float
    divergence_half_angle_95_deg: float
    total_beam_divergence_half_angle_50_deg: float
    total_beam_divergence_half_angle_90_deg: float
    total_beam_divergence_half_angle_95_deg: float
    injected_ion_current_a: float
    primary_ion_current_a: float
    forward_primary_ion_current_a: float
    fast_neutral_equivalent_current_a: float
    backward_injected_current_a: float
    cex_attenuation_fraction: float
    injected_thrust_n: float
    primary_ion_thrust_n: float
    fast_neutral_thrust_n: float
    total_beam_thrust_n: float
    slow_cex_distance_edges_m: np.ndarray
    slow_cex_production_rate_per_s: np.ndarray
    slow_cex_total_rate_per_s: float
    slow_cex_mean_birth_distance_m: float
    slow_cex_near_plume_fraction: float
    slow_cex_high_angle_fraction: float
    flux_conservation_abs_error_a: float
    flux_conservation_rel_error: float
    slow_cex_conservation_rel_error: float
    thrust_conservation_rel_error: float
    conservation_ok: bool
    background_density_m3: float
    neutral_model_kind: str
    cross_section_payload_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "detector_radius_m": self.detector_radius_m,
            "z_exit_m": self.z_exit_m,
            "ray_count": self.ray_count,
            "theta_bins": int(self.theta_centers_deg.size),
            "divergence_half_angle_50_deg": self.divergence_half_angle_50_deg,
            "divergence_half_angle_90_deg": self.divergence_half_angle_90_deg,
            "divergence_half_angle_95_deg": self.divergence_half_angle_95_deg,
            "total_beam_divergence_half_angle_50_deg": self.total_beam_divergence_half_angle_50_deg,
            "total_beam_divergence_half_angle_90_deg": self.total_beam_divergence_half_angle_90_deg,
            "total_beam_divergence_half_angle_95_deg": self.total_beam_divergence_half_angle_95_deg,
            "injected_ion_current_a": self.injected_ion_current_a,
            "primary_ion_current_a": self.primary_ion_current_a,
            "forward_primary_ion_current_a": self.forward_primary_ion_current_a,
            "fast_neutral_equivalent_current_a": self.fast_neutral_equivalent_current_a,
            "backward_injected_current_a": self.backward_injected_current_a,
            "cex_attenuation_fraction": self.cex_attenuation_fraction,
            "injected_thrust_n": self.injected_thrust_n,
            "primary_ion_thrust_n": self.primary_ion_thrust_n,
            "fast_neutral_thrust_n": self.fast_neutral_thrust_n,
            "total_beam_thrust_n": self.total_beam_thrust_n,
            "slow_cex_total_rate_per_s": self.slow_cex_total_rate_per_s,
            "slow_cex_mean_birth_distance_m": self.slow_cex_mean_birth_distance_m,
            "slow_cex_near_plume_fraction": self.slow_cex_near_plume_fraction,
            "slow_cex_high_angle_fraction": self.slow_cex_high_angle_fraction,
            "flux_conservation_abs_error_a": self.flux_conservation_abs_error_a,
            "flux_conservation_rel_error": self.flux_conservation_rel_error,
            "slow_cex_conservation_rel_error": self.slow_cex_conservation_rel_error,
            "thrust_conservation_rel_error": self.thrust_conservation_rel_error,
            "conservation_ok": self.conservation_ok,
            "background_density_m3": self.background_density_m3,
            "neutral_model_kind": self.neutral_model_kind,
            "cross_section_payload_sha256": self.cross_section_payload_sha256,
        }


# -------------------------------------------------------------------------------------------------
# Core ray-trace propagator
# -------------------------------------------------------------------------------------------------

def _propagate_rays(
    *,
    mode: Literal["rays", "binned"],
    r_m: np.ndarray,
    z_m: np.ndarray,
    vr_m_per_s: np.ndarray,
    vt_m_per_s: np.ndarray,
    vz_m_per_s: np.ndarray,
    rates_per_s: np.ndarray,
    neutral_density_m3: NeutralDensityFn | float | None,
    p_bg_pa: float,
    neutral_temperature_k: float,
    detector_radius_m: float,
    z_exit_m: float,
    theta_bins: int,
    n_path_steps: int,
    ion_mass_kg: float,
    cross_sections: IonNeutralCrossSections | None,
    slow_cex_bins: int,
    path_stretch_power: float = 2.0,
) -> FarFieldPlumeResult:
    r_det = _positive_scalar("detector_radius_m", detector_radius_m)
    z_exit = _finite_scalar("z_exit_m", z_exit_m)
    n_tbins = _positive_int("theta_bins", theta_bins, 1)
    n_steps = _positive_int("n_path_steps", n_path_steps, 1)
    n_sbins = _positive_int("slow_cex_bins", slow_cex_bins, 1)
    mass = _positive_scalar("ion_mass_kg", ion_mass_kg)
    stretch = _positive_scalar("path_stretch_power", path_stretch_power)

    ion_xs = load_default_ion_neutral_cross_sections() if cross_sections is None else cross_sections
    if not isinstance(ion_xs, IonNeutralCrossSections):
        raise PIC2DValidationError("cross_sections must be an IonNeutralCrossSections instance")
    density_fn, n_bg, neutral_kind = _build_neutral_density_evaluator(
        neutral_density_m3, p_bg_pa, neutral_temperature_k
    )

    # Validate ray geometry & kinematics
    n_rays = int(r_m.size)
    theta_edges_deg = np.linspace(0.0, 90.0, n_tbins + 1, dtype=np.float64)
    theta_centers_deg = 0.5 * (theta_edges_deg[:-1] + theta_edges_deg[1:])
    theta_edges_rad = np.radians(theta_edges_deg)
    solid_angle_sr = 2.0 * pi * (np.cos(theta_edges_rad[:-1]) - np.cos(theta_edges_rad[1:]))
    bin_area_m2 = (r_det * r_det) * solid_angle_sr
    slow_edges_m = np.linspace(0.0, r_det, n_sbins + 1, dtype=np.float64)

    if n_rays == 0:
        zeros_t = np.zeros(n_tbins, dtype=np.float64)
        zeros_s = np.zeros(n_sbins, dtype=np.float64)
        return FarFieldPlumeResult(
            mode=mode,
            detector_radius_m=r_det,
            z_exit_m=z_exit,
            ray_count=0,
            theta_edges_deg=theta_edges_deg,
            theta_centers_deg=theta_centers_deg,
            bin_solid_angle_sr=solid_angle_sr,
            bin_area_m2=bin_area_m2,
            angular_ion_current_a=zeros_t,
            angular_ion_current_per_sr_a=zeros_t.copy(),
            angular_ion_current_density_a_per_m2=zeros_t.copy(),
            angular_fast_neutral_equiv_current_a=zeros_t.copy(),
            angular_fast_neutral_equiv_current_per_sr_a=zeros_t.copy(),
            angular_total_beam_equiv_current_per_sr_a=zeros_t.copy(),
            divergence_half_angle_50_deg=0.0,
            divergence_half_angle_90_deg=0.0,
            divergence_half_angle_95_deg=0.0,
            total_beam_divergence_half_angle_50_deg=0.0,
            total_beam_divergence_half_angle_90_deg=0.0,
            total_beam_divergence_half_angle_95_deg=0.0,
            injected_ion_current_a=0.0,
            primary_ion_current_a=0.0,
            forward_primary_ion_current_a=0.0,
            fast_neutral_equivalent_current_a=0.0,
            backward_injected_current_a=0.0,
            cex_attenuation_fraction=0.0,
            injected_thrust_n=0.0,
            primary_ion_thrust_n=0.0,
            fast_neutral_thrust_n=0.0,
            total_beam_thrust_n=0.0,
            slow_cex_distance_edges_m=slow_edges_m,
            slow_cex_production_rate_per_s=zeros_s,
            slow_cex_total_rate_per_s=0.0,
            slow_cex_mean_birth_distance_m=0.0,
            slow_cex_near_plume_fraction=0.0,
            slow_cex_high_angle_fraction=0.0,
            flux_conservation_abs_error_a=0.0,
            flux_conservation_rel_error=0.0,
            slow_cex_conservation_rel_error=0.0,
            thrust_conservation_rel_error=0.0,
            conservation_ok=True,
            background_density_m3=n_bg,
            neutral_model_kind=neutral_kind,
            cross_section_payload_sha256=ion_xs.payload_sha256,
        )

    dz0 = z_m - z_exit
    rho0_sq = r_m * r_m + dz0 * dz0
    if np.any(rho0_sq >= r_det * r_det):
        raise PIC2DValidationError(
            "all ray starting positions must lie strictly inside the detector hemisphere radius R_det"
        )
    speed2 = vr_m_per_s * vr_m_per_s + vt_m_per_s * vt_m_per_s + vz_m_per_s * vz_m_per_s
    if np.any(speed2 <= 0.0):
        raise PIC2DValidationError("all rays must have strictly positive speed")

    speed = np.sqrt(speed2)
    ux = vr_m_per_s / speed
    uy = vt_m_per_s / speed
    uz = vz_m_per_s / speed

    # Exact ray-sphere intersection: ||x0 + s u||^2 = R_det^2, x0 = (r0, 0, z0 - z_exit)
    x0_dot_u = r_m * ux + dz0 * uz
    disc = x0_dot_u * x0_dot_u + (r_det * r_det - rho0_sq)
    s_hit = -x0_dot_u + np.sqrt(np.maximum(disc, 0.0))

    # Arrival coordinates on detector sphere
    x_hit = r_m + s_hit * ux
    y_hit = s_hit * uy
    r_hit = np.hypot(x_hit, y_hit)
    dz_hit = dz0 + s_hit * uz
    theta_hit_deg = np.degrees(np.arctan2(r_hit, dz_hit))
    forward_mask = dz_hit >= 0.0

    # Kinetic energy and CEX cross section per ray (repository Miller 2002 single source of truth)
    energy_ev = 0.5 * mass * speed2 / EV_J
    sigma_cex = cex_cross_section_m2(energy_ev, cross_sections=ion_xs)

    # Stretched subinterval partition of [0, 1] for accurate integration of both steep 1/rho^2 plumes
    # and uniform background gas (constant n_g integrated to machine precision by GL4).
    u_edges = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64) ** stretch
    du = np.diff(u_edges)                                           # (n_steps,)
    u_quad = u_edges[:-1, None] + du[:, None] * _GL4_NODES[None, :]  # (n_steps, 4)
    w_quad = du[:, None] * _GL4_WEIGHTS[None, :]                     # (n_steps, 4)
    u_mid = 0.5 * (u_edges[:-1] + u_edges[1:])                       # (n_steps,)

    tau_total = np.zeros(n_rays, dtype=np.float64)
    slow_cex_hist = np.zeros(n_sbins, dtype=np.float64)
    slow_cex_total_rate = 0.0
    slow_cex_weighted_dist = 0.0
    slow_cex_near_rate = 0.0
    slow_cex_high_angle_rate = 0.0
    near_plume_cutoff = 0.1 * r_det

    # Chunked evaluation to keep peak memory small even for 10^5+ rays
    for start in range(0, n_rays, DEFAULT_CHUNK_RAYS):
        stop = min(start + DEFAULT_CHUNK_RAYS, n_rays)
        r0_c = r_m[start:stop, None, None]
        z0_c = z_m[start:stop, None, None]
        ux_c = ux[start:stop, None, None]
        uy_c = uy[start:stop, None, None]
        uz_c = uz[start:stop, None, None]
        sh_c = s_hit[start:stop, None, None]
        sig_c = sigma_cex[start:stop]
        rate_c = rates_per_s[start:stop]
        ang_c = theta_hit_deg[start:stop]

        s_q = sh_c * u_quad[None, :, :]                             # (chunk, n_steps, 4)
        rq = np.hypot(r0_c + s_q * ux_c, s_q * uy_c)
        zq = z0_c + s_q * uz_c
        ng_q = density_fn(rq, zq)
        # Path-length integral over each subinterval: int_{s_m}^{s_{m+1}} n_g ds
        col_dens_step = s_hit[start:stop, None] * np.sum(ng_q * w_quad[None, :, :], axis=2)  # (chunk, n_steps)
        delta_tau = sig_c[:, None] * col_dens_step

        # Exact cumulative optical depth before each subinterval
        tau_cum = np.cumsum(delta_tau, axis=1)
        tau_prev = np.empty_like(tau_cum)
        tau_prev[:, 0] = 0.0
        if n_steps > 1:
            tau_prev[:, 1:] = tau_cum[:, :-1]
        tau_total[start:stop] = tau_cum[:, -1]

        # Exact differential slow CEX ion birth rate per subinterval:
        # w * exp(-tau_prev) * (1 - exp(-delta_tau)) = w * exp(-tau_prev) * (-expm1(-delta_tau))
        df_step = np.exp(-tau_prev) * (-np.expm1(-delta_tau))
        birth_rate = rate_c[:, None] * df_step                      # (chunk, n_steps)

        # Midpoint spherical distance from exit center for each subinterval
        s_mid = s_hit[start:stop, None] * u_mid[None, :]
        r_mid = np.hypot(r_m[start:stop, None] + s_mid * ux[start:stop, None], s_mid * uy[start:stop, None])
        dz_mid = dz0[start:stop, None] + s_mid * uz[start:stop, None]
        rho_mid = np.hypot(r_mid, dz_mid)

        bin_idx = np.clip((rho_mid / r_det * n_sbins).astype(np.int64), 0, n_sbins - 1)
        np.add.at(slow_cex_hist, bin_idx.ravel(), birth_rate.ravel())

        chunk_slow = float(np.sum(birth_rate))
        slow_cex_total_rate += chunk_slow
        slow_cex_weighted_dist += float(np.sum(birth_rate * rho_mid))
        slow_cex_near_rate += float(np.sum(birth_rate[rho_mid <= near_plume_cutoff]))
        high_ang_mask = ang_c >= 45.0
        if np.any(high_ang_mask):
            slow_cex_high_angle_rate += float(np.sum(birth_rate[high_ang_mask]))

    # Exact split of each ray into primary ions and fast CEX neutrals
    survival = np.exp(-tau_total)
    attenuated = -np.expm1(-tau_total)
    primary_rate = rates_per_s * survival
    fast_neutral_rate = rates_per_s * attenuated

    # Bin forward-hemisphere arrivals into 0..90 deg angular bins
    ang_ion_a = np.zeros(n_tbins, dtype=np.float64)
    ang_fn_a = np.zeros(n_tbins, dtype=np.float64)
    if np.any(forward_mask):
        t_idx = np.clip((theta_hit_deg[forward_mask] * (n_tbins / 90.0)).astype(np.int64), 0, n_tbins - 1)
        np.add.at(ang_ion_a, t_idx, primary_rate[forward_mask] * ELEMENTARY_CHARGE_C)
        np.add.at(ang_fn_a, t_idx, fast_neutral_rate[forward_mask] * ELEMENTARY_CHARGE_C)

    ang_ion_per_sr = ang_ion_a / solid_angle_sr
    ang_ion_j = ang_ion_a / bin_area_m2
    ang_fn_per_sr = ang_fn_a / solid_angle_sr
    ang_total_per_sr = (ang_ion_a + ang_fn_a) / solid_angle_sr

    # Divergence half-angles (50%, 90%, 95%) on forward hemisphere
    if mode == "binned":
        d50, d90, d95 = _binned_cos_quantiles_deg(theta_edges_deg, ang_ion_a, (0.50, 0.90, 0.95))
        t50, t90, t95 = _binned_cos_quantiles_deg(theta_edges_deg, ang_ion_a + ang_fn_a, (0.50, 0.90, 0.95))
    else:
        d50, d90, d95 = _ray_weighted_quantiles_deg(
            theta_hit_deg[forward_mask], primary_rate[forward_mask], (0.50, 0.90, 0.95)
        )
        t50, t90, t95 = _ray_weighted_quantiles_deg(
            theta_hit_deg[forward_mask], rates_per_s[forward_mask], (0.50, 0.90, 0.95)
        )

    # Integral currents and CEX attenuation fraction
    injected_current_a = float(np.sum(rates_per_s)) * ELEMENTARY_CHARGE_C
    primary_current_a = float(np.sum(primary_rate)) * ELEMENTARY_CHARGE_C
    forward_primary_current_a = float(np.sum(ang_ion_a))
    fast_neutral_current_a = float(np.sum(fast_neutral_rate)) * ELEMENTARY_CHARGE_C
    backward_injected_a = float(np.sum(rates_per_s[~forward_mask])) * ELEMENTARY_CHARGE_C
    cex_fraction = fast_neutral_current_a / injected_current_a if injected_current_a > 0.0 else 0.0

    # Axial momentum / thrust ledger (fast neutrals carry the exchanged ions' exact axial momentum)
    pz_per_ray = mass * vz_m_per_s
    injected_thrust_n = float(np.sum(rates_per_s * pz_per_ray))
    primary_thrust_n = float(np.sum(primary_rate * pz_per_ray))
    fast_neutral_thrust_n = float(np.sum(fast_neutral_rate * pz_per_ray))
    total_beam_thrust_n = primary_thrust_n + fast_neutral_thrust_n

    # Slow CEX profile summaries
    mean_birth_dist = slow_cex_weighted_dist / slow_cex_total_rate if slow_cex_total_rate > 0.0 else 0.0
    near_frac = slow_cex_near_rate / slow_cex_total_rate if slow_cex_total_rate > 0.0 else 0.0
    high_ang_frac = slow_cex_high_angle_rate / slow_cex_total_rate if slow_cex_total_rate > 0.0 else 0.0

    # Conservation checks
    flux_abs_err = abs((primary_current_a + fast_neutral_current_a) - injected_current_a)
    flux_rel_err = flux_abs_err / injected_current_a if injected_current_a > 0.0 else 0.0
    slow_cex_rel_err = (
        abs(slow_cex_total_rate * ELEMENTARY_CHARGE_C - fast_neutral_current_a) / injected_current_a
        if injected_current_a > 0.0 else 0.0
    )
    thrust_abs_err = abs(total_beam_thrust_n - injected_thrust_n)
    thrust_rel_err = thrust_abs_err / abs(injected_thrust_n) if abs(injected_thrust_n) > 0.0 else 0.0
    conservation_ok = bool(
        flux_rel_err <= CONSERVATION_RTOL
        and slow_cex_rel_err <= CONSERVATION_RTOL
        and thrust_rel_err <= CONSERVATION_RTOL
    )

    return FarFieldPlumeResult(
        mode=mode,
        detector_radius_m=r_det,
        z_exit_m=z_exit,
        ray_count=n_rays,
        theta_edges_deg=theta_edges_deg,
        theta_centers_deg=theta_centers_deg,
        bin_solid_angle_sr=solid_angle_sr,
        bin_area_m2=bin_area_m2,
        angular_ion_current_a=ang_ion_a,
        angular_ion_current_per_sr_a=ang_ion_per_sr,
        angular_ion_current_density_a_per_m2=ang_ion_j,
        angular_fast_neutral_equiv_current_a=ang_fn_a,
        angular_fast_neutral_equiv_current_per_sr_a=ang_fn_per_sr,
        angular_total_beam_equiv_current_per_sr_a=ang_total_per_sr,
        divergence_half_angle_50_deg=d50,
        divergence_half_angle_90_deg=d90,
        divergence_half_angle_95_deg=d95,
        total_beam_divergence_half_angle_50_deg=t50,
        total_beam_divergence_half_angle_90_deg=t90,
        total_beam_divergence_half_angle_95_deg=t95,
        injected_ion_current_a=injected_current_a,
        primary_ion_current_a=primary_current_a,
        forward_primary_ion_current_a=forward_primary_current_a,
        fast_neutral_equivalent_current_a=fast_neutral_current_a,
        backward_injected_current_a=backward_injected_a,
        cex_attenuation_fraction=cex_fraction,
        injected_thrust_n=injected_thrust_n,
        primary_ion_thrust_n=primary_thrust_n,
        fast_neutral_thrust_n=fast_neutral_thrust_n,
        total_beam_thrust_n=total_beam_thrust_n,
        slow_cex_distance_edges_m=slow_edges_m,
        slow_cex_production_rate_per_s=slow_cex_hist,
        slow_cex_total_rate_per_s=slow_cex_total_rate,
        slow_cex_mean_birth_distance_m=mean_birth_dist,
        slow_cex_near_plume_fraction=near_frac,
        slow_cex_high_angle_fraction=high_ang_frac,
        flux_conservation_abs_error_a=flux_abs_err,
        flux_conservation_rel_error=flux_rel_err,
        slow_cex_conservation_rel_error=slow_cex_rel_err,
        thrust_conservation_rel_error=thrust_rel_err,
        conservation_ok=conservation_ok,
        background_density_m3=n_bg,
        neutral_model_kind=neutral_kind,
        cross_section_payload_sha256=ion_xs.payload_sha256,
    )


# -------------------------------------------------------------------------------------------------
# Public entry points
# -------------------------------------------------------------------------------------------------

def trace_plume_rays(
    r_m: np.ndarray,
    z_m: np.ndarray,
    vr_m_per_s: np.ndarray,
    vt_m_per_s: np.ndarray,
    vz_m_per_s: np.ndarray,
    weights: np.ndarray | float,
    *,
    neutral_density_m3: NeutralDensityFn | float | None = None,
    p_bg_pa: float = 0.0,
    neutral_temperature_k: float = DEFAULT_NEUTRAL_TEMPERATURE_K,
    detector_radius_m: float = DEFAULT_DETECTOR_RADIUS_M,
    z_exit_m: float = 0.0,
    theta_bins: int = THETA_BINS,
    n_path_steps: int = DEFAULT_PATH_STEPS,
    window_s: float = 1.0,
    ion_mass_kg: float = XENON_MASS_KG,
    cross_sections: IonNeutralCrossSections | None = None,
    slow_cex_bins: int = DEFAULT_SLOW_CEX_BINS,
) -> FarFieldPlumeResult:
    """Trace macro-ion rays ``(r, z, vr, vt, vz, weight)`` to a hemispherical detector at ``R_det``.

    Parameters
    ----------
    r_m, z_m:
        Starting cylindrical positions [m] inside ``R_det`` of the exit center ``(0, z_exit_m)``.
    vr_m_per_s, vt_m_per_s, vz_m_per_s:
        Ion cylindrical velocity components [m/s].
    weights:
        Per-ray ion rate [ions/s] when ``window_s == 1.0``, or represented ion count over
        ``window_s`` [s] (so the flux rate is ``weights / window_s``).  Accepts a 1-D array or a
        non-negative scalar.
    neutral_density_m3:
        Optional plume neutral density profile: a callable ``(r_m, z_m) -> n_g_m3`` [m^-3], a
        constant density [m^-3], or ``None`` (background pressure only).  Added to the tank
        background density ``p_bg_pa / (k_B T_g)``.
    p_bg_pa:
        Constant vacuum-tank background pressure [Pa] (>= 0).
    detector_radius_m:
        Detector hemisphere radius ``R_det`` [m] (default ``1.0``).
    z_exit_m:
        Axial coordinate of the channel exit plane [m] (center of the detector hemisphere).
    """

    r = _vector("r_m", r_m, nonnegative=True)
    z = _vector("z_m", z_m)
    vr = _vector("vr_m_per_s", vr_m_per_s)
    vt = _vector("vt_m_per_s", vt_m_per_s)
    vz = _vector("vz_m_per_s", vz_m_per_s)
    lengths = {r.size, z.size, vr.size, vt.size, vz.size}
    if len(lengths) != 1:
        raise PIC2DValidationError("ray position and velocity arrays must have equal length")

    dt_w = _positive_scalar("window_s", window_s)
    if isinstance(weights, Real) and not isinstance(weights, (bool, np.bool_)):
        w_val = _nonnegative_scalar("weights", weights)
        w_arr = np.full(r.size, w_val, dtype=np.float64)
    else:
        w_arr = _vector("weights", weights, nonnegative=True)
        if w_arr.size != r.size:
            raise PIC2DValidationError(f"weights length ({w_arr.size}) must match ray count ({r.size})")

    rates = w_arr / dt_w
    return _propagate_rays(
        mode="rays",
        r_m=r,
        z_m=z,
        vr_m_per_s=vr,
        vt_m_per_s=vt,
        vz_m_per_s=vz,
        rates_per_s=rates,
        neutral_density_m3=neutral_density_m3,
        p_bg_pa=p_bg_pa,
        neutral_temperature_k=neutral_temperature_k,
        detector_radius_m=detector_radius_m,
        z_exit_m=z_exit_m,
        theta_bins=theta_bins,
        n_path_steps=n_path_steps,
        ion_mass_kg=ion_mass_kg,
        cross_sections=cross_sections,
        slow_cex_bins=slow_cex_bins,
    )


def trace_plume_particles(
    particles: ParticleArrays,
    macro_weight: float,
    window_s: float,
    **kwargs: Any,
) -> FarFieldPlumeResult:
    """Convenience wrapper accepting a PIC2D :class:`ParticleArrays` ion sample."""

    if not isinstance(particles, ParticleArrays):
        raise PIC2DValidationError("particles must be a ParticleArrays instance")
    particles.validate()
    w = _positive_scalar("macro_weight", macro_weight)
    return trace_plume_rays(
        particles.r_m,
        particles.z_m,
        particles.vr_m_per_s,
        particles.vt_m_per_s,
        particles.vz_m_per_s,
        w,
        window_s=window_s,
        **kwargs,
    )


def trace_plume_binned(
    flux_per_theta_energy_per_s: np.ndarray,
    theta_centers_deg: np.ndarray,
    energy_centers_ev: np.ndarray,
    *,
    neutral_density_m3: NeutralDensityFn | float | None = None,
    p_bg_pa: float = 0.0,
    neutral_temperature_k: float = DEFAULT_NEUTRAL_TEMPERATURE_K,
    detector_radius_m: float = DEFAULT_DETECTOR_RADIUS_M,
    z_exit_m: float = 0.0,
    start_radius_m: float = 0.0,
    start_z_m: float | None = None,
    theta_bins: int = THETA_BINS,
    n_path_steps: int = DEFAULT_PATH_STEPS,
    ion_mass_kg: float = XENON_MASS_KG,
    cross_sections: IonNeutralCrossSections | None = None,
    slow_cex_bins: int = DEFAULT_SLOW_CEX_BINS,
) -> FarFieldPlumeResult:
    """Propagate a binned ``(theta_bin, energy_bin)`` ion particle-flux table [ions/s] to ``R_det``."""

    matrix = np.asarray(flux_per_theta_energy_per_s, dtype=np.float64)
    if matrix.ndim != 2:
        raise PIC2DValidationError(
            f"flux_per_theta_energy_per_s must be 2-D (n_theta, n_energy), got shape {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise PIC2DValidationError("flux_per_theta_energy_per_s must be finite")
    if np.any(matrix < 0.0):
        raise PIC2DValidationError("flux_per_theta_energy_per_s must be non-negative")

    thetas = _vector("theta_centers_deg", theta_centers_deg)
    energies = _vector("energy_centers_ev", energy_centers_ev, nonnegative=True)
    if np.any((thetas < 0.0) | (thetas > 180.0)):
        raise PIC2DValidationError("theta_centers_deg must lie in [0, 180]")
    if matrix.shape != (thetas.size, energies.size):
        raise PIC2DValidationError(
            f"flux matrix shape {matrix.shape} does not match ({thetas.size}, {energies.size})"
        )

    r0 = _nonnegative_scalar("start_radius_m", start_radius_m)
    z_exit = _finite_scalar("z_exit_m", z_exit_m)
    z0 = z_exit if start_z_m is None else _finite_scalar("start_z_m", start_z_m)
    mass = _positive_scalar("ion_mass_kg", ion_mass_kg)

    it, ie = np.nonzero(matrix > 0.0)
    if it.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return _propagate_rays(
            mode="binned",
            r_m=empty,
            z_m=empty,
            vr_m_per_s=empty,
            vt_m_per_s=empty,
            vz_m_per_s=empty,
            rates_per_s=empty,
            neutral_density_m3=neutral_density_m3,
            p_bg_pa=p_bg_pa,
            neutral_temperature_k=neutral_temperature_k,
            detector_radius_m=detector_radius_m,
            z_exit_m=z_exit,
            theta_bins=theta_bins,
            n_path_steps=n_path_steps,
            ion_mass_kg=mass,
            cross_sections=cross_sections,
            slow_cex_bins=slow_cex_bins,
        )

    e_sel = energies[ie]
    if np.any(e_sel <= 0.0):
        raise PIC2DValidationError("populated energy bins must have strictly positive energy_centers_ev")
    th_rad = np.radians(thetas[it])
    speed = np.sqrt(2.0 * e_sel * EV_J / mass)
    vr = speed * np.sin(th_rad)
    vt = np.zeros_like(speed)
    vz = speed * np.cos(th_rad)
    rates = matrix[it, ie]
    r_arr = np.full(it.size, r0, dtype=np.float64)
    z_arr = np.full(it.size, z0, dtype=np.float64)

    return _propagate_rays(
        mode="binned",
        r_m=r_arr,
        z_m=z_arr,
        vr_m_per_s=vr,
        vt_m_per_s=vt,
        vz_m_per_s=vz,
        rates_per_s=rates,
        neutral_density_m3=neutral_density_m3,
        p_bg_pa=p_bg_pa,
        neutral_temperature_k=neutral_temperature_k,
        detector_radius_m=detector_radius_m,
        z_exit_m=z_exit,
        theta_bins=theta_bins,
        n_path_steps=n_path_steps,
        ion_mass_kg=mass,
        cross_sections=cross_sections,
        slow_cex_bins=slow_cex_bins,
    )


def trace_plume_from_diagnostics(
    maps: Mapping[str, np.ndarray],
    *,
    macro_weight: float,
    neutral_density_m3: NeutralDensityFn | float | None = None,
    p_bg_pa: float = 0.0,
    neutral_temperature_k: float = DEFAULT_NEUTRAL_TEMPERATURE_K,
    detector_radius_m: float = DEFAULT_DETECTOR_RADIUS_M,
    z_exit_m: float = 0.0,
    start_z_m: float | None = None,
    n_path_steps: int = DEFAULT_PATH_STEPS,
    ion_mass_kg: float = XENON_MASS_KG,
    cross_sections: IonNeutralCrossSections | None = None,
    slow_cex_bins: int = DEFAULT_SLOW_CEX_BINS,
) -> FarFieldPlumeResult:
    """Propagate ``Simulation.diagnostic_arrays()`` far-field histograms to ``R_det``.

    Consumes ``plume_ion_counts_per_theta``, ``plume_theta_edges_deg``, ``iedf_ion_counts``,
    ``iedf_edges_ev``, and ``window_s`` directly from ``Simulation.diagnostic_arrays()`` under
    the declared separable-IEDF closure ``flux(theta, E) = flux(theta) * P(E)``.
    """

    required = (
        "plume_ion_counts_per_theta",
        "plume_theta_edges_deg",
        "iedf_ion_counts",
        "iedf_edges_ev",
        "window_s",
    )
    missing = [k for k in required if k not in maps]
    if missing:
        raise PIC2DValidationError(f"diagnostic maps missing required plume keys: {missing}")

    w = _positive_scalar("macro_weight", macro_weight)
    window_arr = np.asarray(maps["window_s"], dtype=np.float64).reshape(-1)
    if window_arr.size != 1:
        raise PIC2DValidationError("window_s must be a single scalar value")
    window_s = _positive_scalar("window_s", float(window_arr[0]))

    theta_counts = _vector("plume_ion_counts_per_theta", maps["plume_ion_counts_per_theta"], nonnegative=True)
    theta_edges = _vector("plume_theta_edges_deg", maps["plume_theta_edges_deg"])
    iedf_counts = _vector("iedf_ion_counts", maps["iedf_ion_counts"], nonnegative=True)
    iedf_edges = _vector("iedf_edges_ev", maps["iedf_edges_ev"], nonnegative=True)

    if theta_edges.size != theta_counts.size + 1:
        raise PIC2DValidationError("plume_theta_edges_deg length must equal plume_ion_counts_per_theta + 1")
    if iedf_edges.size != iedf_counts.size + 1:
        raise PIC2DValidationError("iedf_edges_ev length must equal iedf_ion_counts + 1")

    theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    energy_centers = 0.5 * (iedf_edges[:-1] + iedf_edges[1:])
    iedf_total = float(np.sum(iedf_counts))
    if iedf_total > 0.0:
        energy_prob = iedf_counts / iedf_total
    else:
        energy_prob = np.zeros_like(iedf_counts)

    flux_theta = theta_counts * (w / window_s)
    flux_matrix = flux_theta[:, None] * energy_prob[None, :]
    return trace_plume_binned(
        flux_matrix,
        theta_centers,
        energy_centers,
        neutral_density_m3=neutral_density_m3,
        p_bg_pa=p_bg_pa,
        neutral_temperature_k=neutral_temperature_k,
        detector_radius_m=detector_radius_m,
        z_exit_m=z_exit_m,
        start_z_m=start_z_m,
        theta_bins=theta_counts.size,
        n_path_steps=n_path_steps,
        ion_mass_kg=ion_mass_kg,
        cross_sections=cross_sections,
        slow_cex_bins=slow_cex_bins,
    )


__all__ = [
    "CONSERVATION_RTOL",
    "DEFAULT_DETECTOR_RADIUS_M",
    "DEFAULT_NEUTRAL_TEMPERATURE_K",
    "DEFAULT_PATH_STEPS",
    "DEFAULT_SLOW_CEX_BINS",
    "FarFieldPlumeResult",
    "background_neutral_density_m3",
    "cex_cross_section_m2",
    "effusion_plume_neutral_density",
    "load_default_ion_neutral_cross_sections",
    "trace_plume_binned",
    "trace_plume_from_diagnostics",
    "trace_plume_particles",
    "trace_plume_rays",
]
