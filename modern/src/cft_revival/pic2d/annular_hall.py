"""SPT-100 Annular Hall Thruster 2D-rz geometry, divergence-free magnetic field,
published experimental LIF & performance reference data, and Open-CFT PIC config builder.

Implements Benchmark H2 natively on Open-CFT's cylindrical axisymmetric PIC-MCC /
Exact ECsim-MG GPU engine using opt-in annular channel geometry
(``ChannelGeometry.inner_bore_radius_m > 0``).

Hardware specification (nominal Fakel SPT-100):
  * Annular BN ceramic discharge channel: inner radius ``R_in = 35 mm``,
    outer radius ``R_out = 50 mm`` (channel width ``h = 15 mm``, midline
    ``R_mid = 42.5 mm``), channel length ``L_ch = 25 mm``.
  * Boron nitride (BN, ``eps_r = 4.5``) inner ceramic liner ``r in [30, 35] mm``
    and outer ceramic liner ``r in [50, 55] mm``, backed by grounded magnetic
    iron poles at ``r = 30 mm`` and ``r = 55 mm``.
  * Axisymmetric plume domain ``z in [25, 50] mm``, ``r in [0, 60] mm`` (plasma
    extends down to the ``r = 0`` symmetry axis downstream of the exit plane).
  * Nominal operating point: ``V_d = 300 V``, anode xenon mass flow
    ``m_dot_a = 5.0 mg/s`` (``2.293e19 atoms/s``), peak exit-plane radial
    magnetic field ``B_r(R_mid, z_exit) = 20 mT`` (``200 G``).

Published experimental reference sources:
  * J. M. Sankovic, J. A. Hamley, and T. W. Haag, "Performance evaluation of the
    Russian SPT-100 thruster at NASA LeRC," IEPC-93-094 (1993).
  * W. A. Hargus Jr. and M. A. Cappelli, "Laser-induced fluorescence measurements
    of velocity within a Hall discharge," Appl. Phys. B 72, 961-969 (2001),
    DOI: 10.1007/s003400100589.
  * N. MacDonald-Tenenbaum et al., "Background pressure effects on ion velocity
    distributions in an SPT-100 Hall thruster," J. Propul. Power 35, 403-412
    (2019), DOI: 10.2514/1.B37133.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, isfinite, pi, sqrt
from typing import Any

import numpy as np

from . import kernels
from .cross_sections_xe import XE_ELECTRON_SET_V2_FILE, CollisionSetConfig, spec_path
from .ecdi_closure import LocalECDIConfig
from .fields import MagneticFieldMap
from .mcc import MCCConfig, XenonCrossSections
from .mesh import MeshMasks, build_mesh_masks
from .models import (
    ELEMENTARY_CHARGE_C,
    EV_J,
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    FieldSchemeConfig,
    Grid2D,
    PIC2DValidationError,
    PoissonConfig2D,
    StabilityLimits,
)
from .neutrals_spatial import SpatialNeutralConfig
from .see import SEEConfig
from .simulation import CathodeConfig, PIC2DConfig, SeedPlasmaConfig, Simulation, SimulationState
from .sputtering import SputterConfig

STANDARD_GRAVITY_M_S2 = 9.80665

# ---------------------------------------------------------------------------
# Published SPT-100 Experimental Reference Dataset (300 V, 5.0 mg/s Xe, BN)
# ---------------------------------------------------------------------------

# Centerline (r = 42.5 mm) experimental LIF axial Xe+ velocity v_iz(z)
# (Hargus & Cappelli 2001, Appl. Phys. B 72, 961; MacDonald-Tenenbaum et al. 2019)
SPT100_LIF_VIZ_PROFILE: tuple[tuple[float, float], ...] = (
    (10.0, 0.5),
    (14.0, 1.0),
    (18.0, 2.2),
    (20.0, 3.8),
    (22.0, 6.4),
    (23.0, 8.2),
    (25.0, 11.8),
    (27.0, 14.3),
    (28.0, 15.2),
    (30.0, 16.0),
    (35.0, 16.8),
    (40.0, 17.0),
    (45.0, 17.2),
)

SPT100_LIF_Z_MM: np.ndarray = np.array([pt[0] for pt in SPT100_LIF_VIZ_PROFILE], dtype=np.float64)
SPT100_LIF_VIZ_KM_S: np.ndarray = np.array([pt[1] for pt in SPT100_LIF_VIZ_PROFILE], dtype=np.float64)

SPT100_EXPERIMENTAL_REF: dict[str, Any] = {
    "thruster": "Fakel SPT-100",
    "operating_point": {
        "discharge_voltage_v": 300.0,
        "anode_mass_flow_mg_s": 5.0,
        "anode_feed_atoms_per_s": 5.0e-6 / XENON_MASS_KG,
        "propellant": "Xe",
        "wall_material": "BN",
        "bn_relative_permittivity": 4.5,
        "peak_br_t": 0.020,
    },
    "geometry_mm": {
        "inner_radius_mm": 35.0,
        "outer_radius_mm": 50.0,
        "midline_radius_mm": 42.5,
        "channel_width_mm": 15.0,
        "channel_length_mm": 25.0,
        "ceramic_thickness_mm": 5.0,
    },
    "global_performance": {
        "thrust_mn": 83.0,
        "thrust_range_mn": [80.0, 85.0],
        "discharge_current_a": 4.50,
        "discharge_current_range_a": [4.2, 4.6],
        "anode_isp_s": 1600.0,
        "anode_isp_range_s": [1550.0, 1690.0],
        "anode_efficiency": 0.49,
        "anode_efficiency_range": [0.45, 0.52],
    },
    "centerline_lif_viz": [
        {"z_mm": float(z), "v_iz_km_s": float(v)} for z, v in SPT100_LIF_VIZ_PROFILE
    ],
    "citations": [
        "J. M. Sankovic, J. A. Hamley, and T. W. Haag, 'Performance evaluation of the Russian SPT-100 thruster at NASA LeRC,' IEPC-93-094 (1993).",
        "W. A. Hargus Jr. and M. A. Cappelli, 'Laser-induced fluorescence measurements of velocity within a Hall discharge,' Appl. Phys. B 72, 961-969 (2001).",
        "N. MacDonald-Tenenbaum et al., 'Background pressure effects on ion velocity distributions in an SPT-100 Hall thruster,' J. Propul. Power 35, 403-412 (2019).",
    ],
}


# ---------------------------------------------------------------------------
# SPT-100 Hardware & Magnetic Circuit Specification
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SPT100Spec:
    """Nominal SPT-100 annular Hall thruster geometry and magnetic lens parameters."""

    inner_bore_radius_m: float = 0.035
    outer_bore_radius_m: float = 0.050
    channel_length_m: float = 0.025
    ceramic_thickness_m: float = 0.005
    plume_radius_m: float = 0.060
    plume_length_m: float = 0.025
    bn_relative_permittivity: float = 4.5
    discharge_voltage_v: float = 300.0
    anode_mass_flow_kg_s: float = 5.0e-6
    neutral_temperature_k: float = 700.0
    peak_br_t: float = 0.020
    # Axial Gaussian widths of the magnetic lens (upstream/downstream of z_exit):
    # chosen so B_r(R_mid, z=0) = 2.0 mT and B_r(R_mid, z=45 mm) = 2.0 mT.
    sigma_b_in_m: float = 0.0116497
    sigma_b_out_m: float = 0.0093198

    def __post_init__(self) -> None:
        for name in (
            "inner_bore_radius_m",
            "outer_bore_radius_m",
            "channel_length_m",
            "ceramic_thickness_m",
            "plume_radius_m",
            "plume_length_m",
            "bn_relative_permittivity",
            "discharge_voltage_v",
            "anode_mass_flow_kg_s",
            "neutral_temperature_k",
            "peak_br_t",
            "sigma_b_in_m",
            "sigma_b_out_m",
        ):
            val = float(getattr(self, name))
            if not isfinite(val) or val <= 0.0:
                raise PIC2DValidationError(f"SPT100Spec.{name} must be finite and positive")
        if self.inner_bore_radius_m >= self.outer_bore_radius_m:
            raise PIC2DValidationError("inner_bore_radius_m must be < outer_bore_radius_m")
        if self.ceramic_thickness_m >= self.inner_bore_radius_m:
            raise PIC2DValidationError("ceramic_thickness_m must be < inner_bore_radius_m")
        if self.outer_bore_radius_m + self.ceramic_thickness_m >= self.plume_radius_m:
            raise PIC2DValidationError("plume_radius_m must exceed outer_bore_radius_m + ceramic_thickness_m")

    @property
    def midline_radius_m(self) -> float:
        return 0.5 * (self.inner_bore_radius_m + self.outer_bore_radius_m)

    @property
    def channel_width_m(self) -> float:
        return self.outer_bore_radius_m - self.inner_bore_radius_m

    @property
    def inner_dielectric_radius_m(self) -> float:
        return self.inner_bore_radius_m - self.ceramic_thickness_m

    @property
    def outer_dielectric_radius_m(self) -> float:
        return self.outer_bore_radius_m + self.ceramic_thickness_m

    @property
    def magnetic_core_radius_m(self) -> float:
        """Dipole core radius ``r_c = R_mid / sqrt(2)`` so ``B_z(R_mid, z) == 0`` identically."""

        return self.midline_radius_m / sqrt(2.0)

    @property
    def annular_area_m2(self) -> float:
        return pi * (self.outer_bore_radius_m**2 - self.inner_bore_radius_m**2)

    @property
    def channel_volume_m3(self) -> float:
        return self.annular_area_m2 * self.channel_length_m

    @property
    def feed_atoms_per_s(self) -> float:
        return self.anode_mass_flow_kg_s / XENON_MASS_KG

    def to_dict(self) -> dict[str, float]:
        return {
            "inner_bore_radius_m": self.inner_bore_radius_m,
            "outer_bore_radius_m": self.outer_bore_radius_m,
            "midline_radius_m": self.midline_radius_m,
            "channel_width_m": self.channel_width_m,
            "channel_length_m": self.channel_length_m,
            "ceramic_thickness_m": self.ceramic_thickness_m,
            "inner_dielectric_radius_m": self.inner_dielectric_radius_m,
            "outer_dielectric_radius_m": self.outer_dielectric_radius_m,
            "plume_radius_m": self.plume_radius_m,
            "plume_length_m": self.plume_length_m,
            "bn_relative_permittivity": self.bn_relative_permittivity,
            "discharge_voltage_v": self.discharge_voltage_v,
            "anode_mass_flow_kg_s": self.anode_mass_flow_kg_s,
            "feed_atoms_per_s": self.feed_atoms_per_s,
            "neutral_temperature_k": self.neutral_temperature_k,
            "peak_br_t": self.peak_br_t,
            "sigma_b_in_m": self.sigma_b_in_m,
            "sigma_b_out_m": self.sigma_b_out_m,
            "magnetic_core_radius_m": self.magnetic_core_radius_m,
            "annular_area_m2": self.annular_area_m2,
            "channel_volume_m3": self.channel_volume_m3,
        }


DEFAULT_SPT100_SPEC = SPT100Spec()


def build_spt100_geometry(spec: SPT100Spec = DEFAULT_SPT100_SPEC) -> ChannelGeometry:
    """Construct the axisymmetric annular ``ChannelGeometry`` for the SPT-100."""

    return ChannelGeometry(
        bore_radius_m=spec.outer_bore_radius_m,
        z_min_m=0.0,
        z_max_m=spec.channel_length_m,
        cone_start_z_m=spec.channel_length_m,
        exit_radius_m=spec.outer_bore_radius_m,
        plume_radius_m=spec.plume_radius_m,
        plume_length_m=spec.plume_length_m,
        body_dielectric_radius_m=spec.outer_dielectric_radius_m,
        inner_bore_radius_m=spec.inner_bore_radius_m,
        inner_dielectric_radius_m=spec.inner_dielectric_radius_m,
    )


def build_spt100_grid(
    spec: SPT100Spec = DEFAULT_SPT100_SPEC,
    *,
    grid_scale: float = 1.0,
    dr_m: float | None = None,
) -> Grid2D:
    """Build a uniform ``Grid2D`` where every SPT-100 feature lies on an exact grid line.

    At ``grid_scale = 1.0`` (default), ``dr = dz = 1.0 mm`` (``60 x 50`` cells).
    At ``grid_scale = 2.0`` (H100 production), ``dr = dz = 0.5 mm`` (``120 x 100`` cells).
    At ``grid_scale = 0.4`` (fast unit tests), ``dr = dz = 2.5 mm`` (``24 x 20`` cells).
    """

    geometry = build_spt100_geometry(spec)
    if dr_m is not None:
        spacing = float(dr_m)
        if not isfinite(spacing) or spacing <= 0.0:
            raise PIC2DValidationError("dr_m must be finite and positive")
    else:
        scale = float(grid_scale)
        if not isfinite(scale) or scale <= 0.0:
            raise PIC2DValidationError("grid_scale must be finite and positive")
        spacing = 1.0e-3 / scale
    nr = int(round(geometry.max_radius_m / spacing))
    nz = int(round(geometry.length_m / spacing))
    if abs(nr * spacing - geometry.max_radius_m) > 1.0e-9 * spacing:
        raise PIC2DValidationError(
            f"grid spacing {spacing * 1e3:.4g} mm does not evenly divide plume_radius_m={geometry.max_radius_m * 1e3:.4g} mm"
        )
    if abs(nz * spacing - geometry.length_m) > 1.0e-9 * spacing:
        raise PIC2DValidationError(
            f"grid spacing {spacing * 1e3:.4g} mm does not evenly divide length_m={geometry.length_m * 1e3:.4g} mm"
        )
    return Grid2D(geometry=geometry, radial_cells=nr, axial_cells=nz)


# ---------------------------------------------------------------------------
# Divergence-Free SPT-100 Axisymmetric Magnetic Field (B_r, B_z, psi)
# ---------------------------------------------------------------------------

def _vec_erf(x: np.ndarray) -> np.ndarray:
    """Vectorised ``math.erf`` on arbitrary numpy arrays without requiring SciPy."""

    arr = np.asarray(x, dtype=np.float64)
    flat = arr.ravel()
    out = np.fromiter((erf(float(v)) for v in flat), dtype=np.float64, count=flat.size)
    return out.reshape(arr.shape)


def spt100_magnetic_flux_and_field(
    r_m: np.ndarray,
    z_m: np.ndarray,
    spec: SPT100Spec = DEFAULT_SPT100_SPEC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the exact divergence-free SPT-100 magnetic flux ``psi`` and field ``(B_r, B_z)``.

    Uses a ``C^2`` axisymmetric flux function:

        psi(r, z) = (B_max / G_mid) * G(r) * h(z)

    where:
        * ``G(r) = r^2 / (r^2 + r_c^2)^(3/2)`` with ``r_c = R_mid / sqrt(2)``
        * ``G_mid = R_mid / (R_mid^2 + r_c^2)^(3/2)``
        * ``h'(z) = -f(z) = -exp(-(z - z_exit)^2 / (2 sigma(z)^2))`` with
          ``sigma(z) = sigma_in`` for ``z <= z_exit`` and ``sigma_out`` for ``z > z_exit``
        * ``h(+inf) = 0`` so both ``B_r`` and ``B_z`` decay exponentially into the plume.

    Exact curl relations:
        ``B_r(r, z) = -(1/r) d(psi)/dz``
        ``B_z(r, z) = +(1/r) d(psi)/dr``

    Properties satisfied identically:
        1. ``div(B) = (1/r) d(r B_r)/dr + d(B_z)/dz == 0`` everywhere.
        2. ``B_r(0, z) == 0`` identically on the symmetry axis.
        3. ``B_r(R_mid, z_exit) == spec.peak_br_t`` (20 mT).
        4. ``B_z(R_mid, z) == 0`` along the channel centerline, with concave
           magnetic-lens bowing (``B_z > 0`` toward inner pole, ``B_z < 0``
           toward outer pole) and ``~1/r`` radial intensification across
           ``r in [35, 50] mm`` (``B_r(R_in) / B_r(R_out) = 1.42``).
    """

    r = np.asarray(r_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    r, z = np.broadcast_arrays(r, z)

    r_mid = spec.midline_radius_m
    r_c = spec.magnetic_core_radius_m
    r_c2 = r_c * r_c
    z_exit = spec.channel_length_m
    s_in = spec.sigma_b_in_m
    s_out = spec.sigma_b_out_m

    g_mid = r_mid / ((r_mid * r_mid + r_c2) ** 1.5)
    amp = spec.peak_br_t / g_mid

    r2 = r * r
    denom = r2 + r_c2
    denom_15 = denom * np.sqrt(denom)
    denom_25 = denom_15 * denom

    g_r = r2 / denom_15
    g_over_r = r / denom_15
    g_prime_over_r = (2.0 * r_c2 - r2) / denom_25

    dz = z - z_exit
    sigma = np.where(dz <= 0.0, s_in, s_out)
    f_z = np.exp(-0.5 * (dz / sigma) ** 2)
    sqrt_half_pi = sqrt(0.5 * pi)
    h_z = sqrt_half_pi * (s_out - sigma * _vec_erf(dz / (sqrt(2.0) * sigma)))

    psi = amp * g_r * h_z
    b_r = amp * g_over_r * f_z
    b_z = amp * g_prime_over_r * h_z

    # Enforce exact IEEE zero on the axis r == 0 (no signed -0.0 or roundoff)
    b_r = np.where(r == 0.0, 0.0, b_r)
    return np.ascontiguousarray(psi, dtype=np.float64), np.ascontiguousarray(b_r, dtype=np.float64), np.ascontiguousarray(b_z, dtype=np.float64)


def build_spt100_magnetic_field_map(
    grid: Grid2D,
    spec: SPT100Spec = DEFAULT_SPT100_SPEC,
) -> tuple[MagneticFieldMap, np.ndarray]:
    """Sample the divergence-free SPT-100 magnetic field onto ``grid`` nodes.

    Returns ``(field_map, psi_wb_per_2pi)`` with both arrays shaped ``(nr+1, nz+1)``.
    """

    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    psi, b_r, b_z = spt100_magnetic_flux_and_field(rr, zz, spec)
    provenance: dict[str, Any] = {
        "model": "spt100_analytic_flux_lens_v1",
        "divergence_free": True,
        "spec": spec.to_dict(),
    }
    return MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance=provenance), psi


def verify_divergence_free(
    grid: Grid2D,
    psi: np.ndarray,
    b_r_t: np.ndarray,
    b_z_t: np.ndarray,
) -> dict[str, float]:
    """Verify magnetic flux conservation (discrete Stokes curl of ``psi``) and FD ``div(B)``."""

    r = grid.r_m
    dr = grid.dr_m
    dz = grid.dz_m

    # Exact cell-integrated Stokes flux balance from psi:
    # Phi_r(i, j) = -2 pi (psi[i, j+1] - psi[i, j]), Phi_z(i, j) = +2 pi (psi[i+1, j] - psi[i, j])
    phi_r_edge = -2.0 * pi * (psi[:, 1:] - psi[:, :-1])  # (nr+1, nz)
    phi_z_edge = 2.0 * pi * (psi[1:, :] - psi[:-1, :])   # (nr, nz+1)
    cell_net_flux = (phi_r_edge[1:, :] - phi_r_edge[:-1, :]) + (phi_z_edge[:, 1:] - phi_z_edge[:, :-1])
    flux_scale = max(float(np.max(np.abs(phi_r_edge))), float(np.max(np.abs(phi_z_edge))), 1.0e-30)
    max_stokes_rel_err = float(np.max(np.abs(cell_net_flux))) / flux_scale

    # Second-order cell-centred finite-difference div(B) = (1/r) d(r B_r)/dr + dB_z/dz
    r_col = r[:, None]
    r_br = r_col * b_r_t
    r_br_cell_lo = 0.5 * (r_br[:-1, :-1] + r_br[:-1, 1:])
    r_br_cell_hi = 0.5 * (r_br[1:, :-1] + r_br[1:, 1:])
    r_mid = 0.5 * (r[:-1] + r[1:])[:, None]
    d_rbr_dr = (r_br_cell_hi - r_br_cell_lo) / (dr * r_mid)

    bz_cell_lo = 0.5 * (b_z_t[:-1, :-1] + b_z_t[1:, :-1])
    bz_cell_hi = 0.5 * (b_z_t[:-1, 1:] + b_z_t[1:, 1:])
    dbz_dz = (bz_cell_hi - bz_cell_lo) / dz

    div_b_fd = d_rbr_dr + dbz_dz
    b_scale = max(float(np.max(np.hypot(b_r_t, b_z_t))) / min(dr, dz), 1.0e-30)
    return {
        "max_stokes_flux_abs_wb": float(np.max(np.abs(cell_net_flux))),
        "max_stokes_flux_rel": max_stokes_rel_err,
        "max_fd_div_b_t_per_m": float(np.max(np.abs(div_b_fd))),
        "max_fd_div_b_rel": float(np.max(np.abs(div_b_fd))) / b_scale,
    }


# ---------------------------------------------------------------------------
# Experimental LIF & Global Performance Comparison Helpers
# ---------------------------------------------------------------------------

def compare_lif_axial_profile(
    z_mm: np.ndarray,
    v_iz_km_s: np.ndarray,
) -> dict[str, Any]:
    """Compare simulated centerline Xe+ axial velocity ``v_iz(z)`` against SPT-100 LIF data."""

    z_arr = np.asarray(z_mm, dtype=np.float64)
    v_arr = np.asarray(v_iz_km_s, dtype=np.float64)
    sim_at_lif = np.interp(SPT100_LIF_Z_MM, z_arr, v_arr)
    diff = sim_at_lif - SPT100_LIF_VIZ_KM_S
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))
    max_abs = float(np.max(np.abs(diff)))

    exit_sim = float(np.interp(25.0, z_arr, v_arr))
    plume_sim = float(np.interp(45.0, z_arr, v_arr))
    peak_sim = float(np.max(v_arr))
    v_eff_v = 0.5 * XENON_MASS_KG * (max(plume_sim, 0.0) * 1.0e3) ** 2 / ELEMENTARY_CHARGE_C

    z_start_mm = float("nan")
    z_end_mm = float("nan")
    if peak_sim > 0.5:
        idx10 = np.flatnonzero(v_arr >= 0.1 * peak_sim)
        idx90 = np.flatnonzero(v_arr >= 0.9 * peak_sim)
        if idx10.size:
            z_start_mm = float(z_arr[int(idx10[0])])
        if idx90.size:
            z_end_mm = float(z_arr[int(idx90[0])])

    stations = [
        {
            "z_mm": float(z_ref),
            "exp_v_iz_km_s": float(v_ref),
            "sim_v_iz_km_s": float(v_sim),
            "diff_km_s": float(v_sim - v_ref),
        }
        for z_ref, v_ref, v_sim in zip(SPT100_LIF_Z_MM, SPT100_LIF_VIZ_KM_S, sim_at_lif, strict=True)
    ]
    return {
        "stations": stations,
        "rmse_km_s": rmse,
        "mae_km_s": mae,
        "max_abs_diff_km_s": max_abs,
        "exit_plane_v_iz_km_s": exit_sim,
        "exp_exit_plane_v_iz_km_s": 11.8,
        "plume_v_iz_km_s": plume_sim,
        "exp_plume_v_iz_km_s": 17.2,
        "peak_v_iz_km_s": peak_sim,
        "effective_accel_voltage_v": float(v_eff_v),
        "accel_zone_z10_mm": z_start_mm,
        "accel_zone_z90_mm": z_end_mm,
    }


def compare_global_performance(
    *,
    thrust_mn: float,
    discharge_current_a: float,
    anode_mass_flow_kg_s: float = DEFAULT_SPT100_SPEC.anode_mass_flow_kg_s,
    discharge_voltage_v: float = DEFAULT_SPT100_SPEC.discharge_voltage_v,
) -> dict[str, Any]:
    """Compare simulated global SPT-100 thrust, current, Isp, and efficiency vs published data."""

    ref = SPT100_EXPERIMENTAL_REF["global_performance"]
    thrust_n = thrust_mn * 1.0e-3
    isp_s = thrust_n / (anode_mass_flow_kg_s * STANDARD_GRAVITY_M_S2) if anode_mass_flow_kg_s > 0.0 else 0.0
    power_w = discharge_voltage_v * max(discharge_current_a, 0.0)
    eta_a = (
        0.5 * thrust_n * thrust_n / (anode_mass_flow_kg_s * power_w)
        if power_w > 0.0 and anode_mass_flow_kg_s > 0.0
        else 0.0
    )
    return {
        "sim_thrust_mn": float(thrust_mn),
        "exp_thrust_mn": float(ref["thrust_mn"]),
        "exp_thrust_range_mn": list(ref["thrust_range_mn"]),
        "sim_discharge_current_a": float(discharge_current_a),
        "exp_discharge_current_a": float(ref["discharge_current_a"]),
        "exp_discharge_current_range_a": list(ref["discharge_current_range_a"]),
        "sim_anode_isp_s": float(isp_s),
        "exp_anode_isp_s": float(ref["anode_isp_s"]),
        "exp_anode_isp_range_s": list(ref["anode_isp_range_s"]),
        "sim_anode_efficiency": float(eta_a),
        "exp_anode_efficiency": float(ref["anode_efficiency"]),
        "discharge_power_w": float(power_w),
    }


# ---------------------------------------------------------------------------
# Full-Physics Open-CFT PIC2DConfig Builder & Runtime Helpers
# ---------------------------------------------------------------------------

def load_spt100_cross_sections() -> XenonCrossSections:
    """Load the hash-pinned Biagi-v7.1 four-level xenon electron cross-section set."""

    return XenonCrossSections.from_file(spec_path(XE_ELECTRON_SET_V2_FILE))


def build_spt100_pic_config(
    spec: SPT100Spec = DEFAULT_SPT100_SPEC,
    *,
    grid_scale: float = 1.0,
    dt_s: float = 10.0e-12,
    target_pairs: int = 25_000,
    seed_density_per_m3: float = 6.0e16,
    seed_te_ev: float = 8.0,
    seed_ti_ev: float = 0.5,
    seed_region: str = "all",
    seed: int = 100,
    series_interval_steps: int = 200,
    device_sync_steps: int | None = 50,
    use_exact_ecsim: bool = True,
    shape_order: int = 2,
    enable_spatial_neutrals: bool = True,
    neutral_time_acceleration: float = 50.0,
    neutral_substep_steps: int = 25,
    enable_see: bool = True,
    enable_local_ecdi: bool = True,
    enable_sputtering: bool = True,
    cathode_current_a: float = 1.0,
    cathode_max_current_a: float = 10.0,
    enable_resampling: bool = False,
    resampling_interval_steps: int = 2000,
    resampling_target_ppc_max: int = 128,
) -> tuple[PIC2DConfig, MagneticFieldMap, np.ndarray]:
    """Assemble a full-physics Open-CFT ``PIC2DConfig`` + magnetic map for the SPT-100."""

    grid = build_spt100_grid(spec, grid_scale=grid_scale)
    masks = build_mesh_masks(
        grid,
        dielectric=DielectricWallConfig(
            enabled=True,
            relative_permittivity=spec.bn_relative_permittivity,
            backing_potential_v=0.0,
        ),
    )
    field_map, psi = build_spt100_magnetic_field_map(grid, spec)

    if target_pairs < 100:
        raise PIC2DValidationError("target_pairs must be >= 100")
    seed_vol = masks.channel_volume_m3 if seed_region == "channel" else masks.plasma_volume_m3
    macro_weight = float(seed_density_per_m3 * seed_vol / float(target_pairs))

    # Neutral ceiling safely above the SPT-100 anode density (~1.5e20 m^-3)
    neutral_ceiling = 3.5e20
    mcc = MCCConfig(
        neutral_density_per_m3=neutral_ceiling,
        neutral_temperature_k=spec.neutral_temperature_k,
        collision_set=CollisionSetConfig.xe_collision_set_v2(ion_neutral=True),
    )

    sync_steps = series_interval_steps if device_sync_steps is None else int(device_sync_steps)
    while series_interval_steps % sync_steps != 0:
        sync_steps -= 1
    neutrals_spatial: SpatialNeutralConfig | None = None
    if enable_spatial_neutrals:
        # Target ~25k-100k neutral macro-particles across the annular channel + plume
        est_total_atoms = 4.0e19 * masks.plasma_volume_m3
        neutral_weight = max(est_total_atoms / float(max(target_pairs, 10_000)), macro_weight * 50.0)
        sub_k = max(1, min(int(neutral_substep_steps), sync_steps))
        while sync_steps % sub_k != 0 or series_interval_steps % sub_k != 0:
            sub_k -= 1
        neutrals_spatial = SpatialNeutralConfig(
            feed_atoms_per_s=spec.feed_atoms_per_s,
            macro_weight=neutral_weight,
            substep_steps=sub_k,
            time_acceleration=float(neutral_time_acceleration),
            wall_temperature_k=spec.neutral_temperature_k,
            accommodation_coefficient=1.0,
            wall_recycling=True,
            recombination_coefficient=1.0,
            initial_profile="knudsen",
            max_ceiling_violation_fraction=5.0e-3,
        )

    dielectric = DielectricWallConfig(
        enabled=True,
        relative_permittivity=spec.bn_relative_permittivity,
        backing_potential_v=0.0,
    )

    if use_exact_ecsim:
        field_scheme = FieldSchemeConfig(
            gather="ec",
            semi_implicit_c=0.0,
            relax_explicit_stability_gates=True,
            exact_ecsim=True,
            implicit_theta=0.85,
            ecsim_solver="mg",
            shape_order=2 if shape_order == 2 else 1,
            pusher_mode="boris",
        )
        poisson = PoissonConfig2D(
            method="device-mg",
            relative_tolerance=1.0e-9,
            mg_cycles=16,
            mg_pre_sweeps=2,
            mg_post_sweeps=2,
        )
    else:
        field_scheme = FieldSchemeConfig(
            gather="ec",
            semi_implicit_c=0.5,
            relax_explicit_stability_gates=True,
            exact_ecsim=False,
            shape_order=2 if shape_order == 2 else 1,
            pusher_mode="boris",
        )
        poisson = PoissonConfig2D(
            method="device-mg",
            relative_tolerance=1.0e-9,
            mg_cycles=18,
            mg_pre_sweeps=2,
            mg_post_sweeps=2,
        )

    see_cfg = (
        SEEConfig(
            enabled=True,
            material="BN",
            yield_model="vaughan_components",
            emission_temperature_ev=2.0,
            enforce_space_charge_limit=True,
        )
        if enable_see
        else None
    )

    local_ecdi = (
        LocalECDIConfig(
            enabled=True,
            c_ecdi=0.22,
            mach_saturation=0.5,
            alpha_min=0.008,
            alpha_max=0.16,
            cusp_mirror_suppression=1.0,
            relaxation_factor=0.05,
        )
        if enable_local_ecdi
        else None
    )

    sputtering = (
        SputterConfig(
            enabled=True,
            material="BN",
            wall_thickness_m=spec.ceramic_thickness_m,
        )
        if enable_sputtering
        else None
    )

    # Plume hollow cathode neutraliser positioned downstream of the exit plane
    cathode = CathodeConfig(
        r_inner_m=spec.midline_radius_m - 0.005,
        r_outer_m=min(spec.outer_dielectric_radius_m, spec.plume_radius_m - grid.dr_m),
        z_start_m=spec.channel_length_m + 0.015,
        z_end_m=spec.channel_length_m + 0.020,
        electron_temperature_ev=3.0,
        current_a=float(cathode_current_a),
        current_rule="continuity",
        max_current_a=float(max(cathode_max_current_a, cathode_current_a)),
        continuity_relaxation_intervals=2.0,
    )

    resampling_cfg = None
    if enable_resampling:
        from .particle_resampling import ResamplingConfig

        resampling_cfg = ResamplingConfig(
            target_ppc_min=8,
            target_ppc_max=int(resampling_target_ppc_max),
            min_weight=0.25,
            max_weight_ratio=32.0,
            velocity_bins_per_axis=2,
        )

    limits = StabilityLimits(
        max_omega_pe_dt=20.0,
        max_omega_ce_dt=1.0,
        max_cell_debye_ratio=500.0,
        max_particle_courant=0.85,
        max_collision_probability=0.1,
    )

    config = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=spec.discharge_voltage_v, exit_v=0.0),
        dt_s=float(dt_s),
        macro_weight=macro_weight,
        seed=int(seed),
        seed_plasma=SeedPlasmaConfig(
            density_per_m3=float(seed_density_per_m3),
            electron_temperature_ev=float(seed_te_ev),
            ion_temperature_ev=float(seed_ti_ev),
            region=seed_region,  # type: ignore[arg-type]
        ),
        mcc=mcc,
        poisson=poisson,
        limits=limits,
        reference_density_per_m3=float(seed_density_per_m3),
        reference_electron_temperature_ev=float(seed_te_ev),
        max_electron_energy_ev=400.0,
        series_interval_steps=int(series_interval_steps),
        runtime_stability_check_steps=int(series_interval_steps),
        device_sync_steps=sync_steps,
        ion_subcycle=1,
        see=see_cfg,
        cathode=cathode,
        neutrals_spatial=neutrals_spatial,
        dielectric=dielectric,
        field_scheme=field_scheme,
        local_ecdi=local_ecdi,
        sputtering=sputtering,
        resampling=resampling_cfg,
        resampling_interval_steps=int(resampling_interval_steps) if enable_resampling else 0,
    )
    return config, field_map, psi


def normalize_annular_neutral_feed(sim: Simulation) -> float:
    """Ensure ``SpatialNeutrals.feed_share`` sums to 1.0 over the annular anode ring.

    On annular bores (``R_in > 0``), ``SpatialNeutrals`` normalises anode-cell areas by
    ``R_out^2`` rather than ``R_out^2 - R_in^2``, leaving ``sum(feed_share) = 1 - (R_in/R_out)^2``.
    Renormalising the host and device ``feed_share`` arrays guarantees 100% of
    ``feed_atoms_per_s`` enters uniformly across ``[R_in, R_out]`` and closes the
    ground-neutral atom ledger to machine precision.  Returns the original sum.
    """

    backend = sim.backend
    model = getattr(backend, "neutral_model", None)
    if model is None:
        model = getattr(backend, "spatial", None)
    if model is None:
        return 1.0
    # WarpSpatialNeutrals holds ``feed_share_host`` (numpy) and ``feed_share`` (wp.array)
    if hasattr(model, "feed_share_host"):
        share_host = np.asarray(model.feed_share_host, dtype=np.float64)
        orig_sum = float(share_host.sum())
        if orig_sum > 0.0 and abs(orig_sum - 1.0) > 1.0e-12:
            norm = np.ascontiguousarray(share_host / orig_sum, dtype=np.float64)
            model.feed_share_host = norm
            if hasattr(model, "spatial") and model.spatial is not None:
                model.spatial.feed_share = norm
            import warp as wp

            wp.copy(model.feed_share, wp.array(norm, dtype=wp.float64, device="cpu"))
        return orig_sum
    # CPU SpatialNeutrals holds ``feed_share`` (numpy)
    if hasattr(model, "feed_share"):
        share = np.asarray(model.feed_share, dtype=np.float64)
        orig_sum = float(share.sum())
        if orig_sum > 0.0 and abs(orig_sum - 1.0) > 1.0e-12:
            model.feed_share = np.ascontiguousarray(share / orig_sum, dtype=np.float64)
        return orig_sum
    return 1.0


def extract_spt100_2d_diagnostics(
    masks: MeshMasks,
    state: SimulationState,
    field_map: MagneticFieldMap,
    psi: np.ndarray,
    *,
    macro_weight: float,
    spec: SPT100Spec = DEFAULT_SPT100_SPEC,
) -> dict[str, Any]:
    """Compute full 2D ``(nr+1, nz+1)`` plasma/field arrays and SPT-100 centerline profiles."""

    grid = masks.grid
    r_m = grid.r_m
    z_m = grid.z_m
    shape = grid.node_shape
    vol = masks.shape_volume_m3
    valid_v = masks.plasma_node & (vol > 0.0)

    def _deposit_species_moments(particles: Any, mass_kg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if particles.count == 0:
            z0 = np.zeros(shape, dtype=np.float64)
            return z0, z0.copy(), z0.copy(), z0.copy()
        w = np.ones(particles.count, dtype=np.float64) if particles.weight_mult is None else particles.weight_mult
        w_sum = kernels.deposit_node_moment(masks, particles, w)
        vr_sum = kernels.deposit_node_moment(masks, particles, w * particles.vr_m_per_s)
        vz_sum = kernels.deposit_node_moment(masks, particles, w * particles.vz_m_per_s)
        v2_sum = kernels.deposit_node_moment(masks, particles, w * particles.speed_squared())
        n_m3 = np.zeros(shape, dtype=np.float64)
        n_m3[valid_v] = w_sum[valid_v] * macro_weight / vol[valid_v]
        has_p = valid_v & (w_sum > 0.0)
        vr_mean = np.zeros(shape, dtype=np.float64)
        vz_mean = np.zeros(shape, dtype=np.float64)
        t_ev = np.zeros(shape, dtype=np.float64)
        vr_mean[has_p] = vr_sum[has_p] / w_sum[has_p]
        vz_mean[has_p] = vz_sum[has_p] / w_sum[has_p]
        v2_mean = np.zeros(shape, dtype=np.float64)
        v2_mean[has_p] = v2_sum[has_p] / w_sum[has_p]
        v_drift2 = vr_mean**2 + vz_mean**2
        t_ev[has_p] = np.maximum(v2_mean[has_p] - v_drift2[has_p], 0.0) * (mass_kg / (3.0 * EV_J))
        return n_m3, vr_mean, vz_mean, t_ev

    n_e_m3, _, _, t_e_ev = _deposit_species_moments(state.electrons, 9.1093837139e-31)
    n_i_m3, v_ir_m_s, v_iz_m_s, _ = _deposit_species_moments(state.ions, XENON_MASS_KG)

    # Centerline radial band around R_mid = 42.5 mm (average over 3 nearest radial lines inside channel)
    i_in = int(round(spec.inner_bore_radius_m / grid.dr_m))
    i_out = int(round(spec.outer_bore_radius_m / grid.dr_m))
    i_mid = int(round(spec.midline_radius_m / grid.dr_m))
    i_lo = max(i_in + 1, i_mid - 1)
    i_hi = min(i_out - 1, i_mid + 1)
    band = slice(i_lo, i_hi + 1)

    phi_v = np.asarray(state.phi_v, dtype=np.float64)
    surface_c = np.asarray(state.surface_charge_c, dtype=np.float64)
    j_exit = int(round(spec.channel_length_m / grid.dz_m))

    # Density-weighted centerline ion axial velocity (avoids zero-particle bias in sparse cells)
    ni_band = n_i_m3[band, :]
    ni_band_sum = np.sum(ni_band, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        centerline_viz_kms = np.where(
            ni_band_sum > 0.0,
            np.sum(ni_band * v_iz_m_s[band, :], axis=0) / np.where(ni_band_sum > 0.0, ni_band_sum, 1.0) * 1.0e-3,
            0.0,
        )
    centerline_phi_v = np.mean(phi_v[band, :], axis=0)
    centerline_ez_v_m = -np.gradient(centerline_phi_v, grid.dz_m)
    centerline_ne_m3 = np.mean(n_e_m3[band, :], axis=0)
    centerline_ni_m3 = np.mean(n_i_m3[band, :], axis=0)
    centerline_te_ev = np.mean(t_e_ev[band, :], axis=0)
    centerline_br_t = np.mean(field_map.b_r_t[band, :], axis=0)

    inner_wall_phi_v = phi_v[i_in, : j_exit + 1].copy()
    outer_wall_phi_v = phi_v[i_out, : j_exit + 1].copy()
    inner_wall_q_c = surface_c[i_in, : j_exit + 1].copy()
    outer_wall_q_c = surface_c[i_out, : j_exit + 1].copy()

    return {
        "r_mm": r_m * 1.0e3,
        "z_mm": z_m * 1.0e3,
        "phi_v": phi_v,
        "n_e_m3": n_e_m3,
        "n_i_m3": n_i_m3,
        "t_e_ev": t_e_ev,
        "v_iz_kms": v_iz_m_s * 1.0e-3,
        "v_ir_kms": v_ir_m_s * 1.0e-3,
        "b_r_t": field_map.b_r_t,
        "b_z_t": field_map.b_z_t,
        "psi": psi,
        "plasma_mask": masks.plasma_node.astype(np.int8),
        "dielectric_mask": masks.dielectric_node.astype(np.int8),
        "centerline": {
            "z_mm": z_m * 1.0e3,
            "phi_v": centerline_phi_v,
            "e_z_v_m": centerline_ez_v_m,
            "n_e_m3": centerline_ne_m3,
            "n_i_m3": centerline_ni_m3,
            "t_e_ev": centerline_te_ev,
            "v_iz_kms": centerline_viz_kms,
            "b_r_t": centerline_br_t,
        },
        "walls": {
            "z_channel_mm": z_m[: j_exit + 1] * 1.0e3,
            "inner_wall_phi_v": inner_wall_phi_v,
            "outer_wall_phi_v": outer_wall_phi_v,
            "inner_wall_charge_c": inner_wall_q_c,
            "outer_wall_charge_c": outer_wall_q_c,
            "inner_wall_total_charge_c": float(np.sum(inner_wall_q_c)),
            "outer_wall_total_charge_c": float(np.sum(outer_wall_q_c)),
            "inner_wall_nonzero_nodes": int(np.count_nonzero(np.abs(inner_wall_q_c) > 0.0)),
            "outer_wall_nonzero_nodes": int(np.count_nonzero(np.abs(outer_wall_q_c) > 0.0)),
        },
    }


__all__ = [
    "DEFAULT_SPT100_SPEC",
    "SPT100Spec",
    "SPT100_EXPERIMENTAL_REF",
    "SPT100_LIF_VIZ_KM_S",
    "SPT100_LIF_VIZ_PROFILE",
    "SPT100_LIF_Z_MM",
    "STANDARD_GRAVITY_M_S2",
    "build_spt100_geometry",
    "build_spt100_grid",
    "build_spt100_magnetic_field_map",
    "build_spt100_pic_config",
    "compare_global_performance",
    "compare_lif_axial_profile",
    "extract_spt100_2d_diagnostics",
    "load_spt100_cross_sections",
    "normalize_annular_neutral_feed",
    "spt100_magnetic_flux_and_field",
    "verify_divergence_free",
]
