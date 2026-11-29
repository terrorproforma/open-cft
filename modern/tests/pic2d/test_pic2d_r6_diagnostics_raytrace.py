"""Verification suite for R6 physics diagnostics (§4.h, §4.i) and 1 m CEX plume ray-trace (§4.j).

Covers:
* Exact analytic checks for plasma beta (reproducing audit §4.i / §9 reference numbers) and
  magnetic-null masking / finiteness;
* Exact axisymmetric Biot-Savart circular current loop on-axis and off-axis (verified against
  analytic formulas and direct azimuthal quadrature), dense FFT-convolution vs direct-sum parity,
  and Ampere's law for axial current J_z;
* Yamamura-Tawara (1996) / Garnier (1999) sputtering threshold, energy monotonicity, oblique-angle
  peaking, BN vs Al2O3 ordering, Hagstrum / Baragiola ion-SEE bounds, column-mean vs binned
  energy-angle matrix evaluators, and PIC2D DiagnosticAccumulator plug-in compatibility;
* 1 m CEX plume ray-trace single-source-of-truth Miller (2002) cross-sections, exact flux /
  slow-CEX / thrust conservation to machine precision, exact uniform-slab and analytic 1/r^2
  attenuation, pencil and uniform-cone divergence half-angles (50%, 90%, 95%), slow-CEX birth
  profiles, PIC2D ParticleArrays & DiagnosticAccumulator wrappers, and fail-closed validation.
"""

from __future__ import annotations

import json
from math import cos, exp, pi, radians, sin, sqrt

import numpy as np
import pytest

from cft_revival.pic2d.cross_sections_xe import XE_ION_NEUTRAL_SET_V1_PAYLOAD_SHA256
from cft_revival.pic2d.diagnostics_r6 import (
    ION_SEE_BOUNDS,
    MM_PER_M,
    MU_0_H_PER_M,
    SECONDS_PER_KH,
    SPUTTER_MATERIALS,
    _biot_savart_grid_azimuthal,
    _node_cross_section_area_m2,
    biot_savart_ring_field,
    compute_plasma_beta_and_self_b,
    evaluate_wall_erosion_and_ion_see,
    evaluate_wall_erosion_and_ion_see_binned,
    ion_induced_see_yield,
    sputter_angular_factor,
    sputter_yield_atoms_per_ion,
)
from cft_revival.pic2d.ion_mcc import IonNeutralCrossSections
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    BOLTZMANN_J_PER_K,
    ELEMENTARY_CHARGE_C,
    EV_J,
    XENON_MASS_KG,
    ChannelGeometry,
    Grid2D,
    ParticleArrays,
    PIC2DValidationError,
)
from cft_revival.pic2d.plume_raytrace import (
    background_neutral_density_m3,
    cex_cross_section_m2,
    effusion_plume_neutral_density,
    trace_plume_binned,
    trace_plume_from_diagnostics,
    trace_plume_particles,
    trace_plume_rays,
)
from cft_revival.pic2d.simulation import DiagnosticAccumulator

SMALL_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 12.0e-3, 12.0e-3, 2.0e-3)
SMALL_GRID = Grid2D(SMALL_GEOMETRY, radial_cells=10, axial_cells=20)
PLUME_GEOMETRY = ChannelGeometry(
    bore_radius_m=2.0e-3,
    z_min_m=0.0,
    z_max_m=24.0e-3,
    cone_start_z_m=18.0e-3,
    exit_radius_m=3.0e-3,
    plume_radius_m=12.0e-3,
    plume_length_m=24.0e-3,
    body_dielectric_radius_m=4.0e-3,
)
PLUME_GRID = Grid2D(PLUME_GEOMETRY, radial_cells=12, axial_cells=48)


# =================================================================================================
# 1. Plasma beta & axisymmetric Biot-Savart self-magnetic field (§4.i)
# =================================================================================================

@pytest.mark.parametrize(
    ("n_e", "t_e", "b_z", "expected_beta"),
    [
        # Audit §4.i & §9 reference values
        (1.0e19, 10.0, 0.3, 4.4741212e-4),     # audit: 4.5e-4
        (1.0e19, 10.0, 0.1, 4.0267091e-3),     # audit: 4.0e-3
        (1.0e18, 7.0, 0.05, 1.1274785e-3),     # audit: 1.1e-3
    ],
)
def test_plasma_beta_reproduces_audit_reference_values(
    n_e: float, t_e: float, b_z: float, expected_beta: float
) -> None:
    shape = SMALL_GRID.node_shape
    br = np.zeros(shape)
    bz = np.full(shape, b_z)
    ne = np.full(shape, n_e)
    te = np.full(shape, t_e)

    diag = compute_plasma_beta_and_self_b(SMALL_GRID, br, bz, ne, te)
    analytic = (n_e * EV_J * t_e) / (b_z * b_z / (2.0 * MU_0_H_PER_M))
    assert analytic == pytest.approx(expected_beta, rel=1.0e-5)
    assert np.allclose(diag.beta_map, analytic, rtol=1.0e-13, atol=0.0)
    assert diag.max_beta_overall == pytest.approx(analytic, rel=1.0e-13)
    assert diag.max_beta_off_null == pytest.approx(analytic, rel=1.0e-13)
    assert diag.mean_beta_off_null == pytest.approx(analytic, rel=1.0e-13)
    assert diag.null_vicinity_node_count == 0
    assert diag.electrostatic_approximation_valid is True
    # JSON serialization must be strictly finite (no NaN/Inf)
    encoded = json.dumps(diag.to_dict(), allow_nan=False)
    assert "max_beta_off_null" in encoded


def test_plasma_beta_null_vicinity_masking_stays_finite() -> None:
    shape = SMALL_GRID.node_shape
    br = np.zeros(shape)
    bz = np.full(shape, 0.1)
    # Place an exact cusp magnetic null and a sub-threshold node on the axis
    bz[0, 10] = 0.0
    bz[0, 11] = 2.0e-7
    ne = np.full(shape, 1.0e18)
    te = np.full(shape, 5.0)
    min_b = 1.0e-6

    diag = compute_plasma_beta_and_self_b(SMALL_GRID, br, bz, ne, te, min_b_t=min_b)
    assert np.isfinite(diag.beta_map).all()
    assert diag.null_vicinity_node_count == 2
    assert bool(diag.null_vicinity_mask[0, 10]) is True
    assert bool(diag.null_vicinity_mask[0, 11]) is True
    assert bool(diag.null_vicinity_mask[0, 9]) is False

    expected_off_null = (1.0e18 * EV_J * 5.0) / (0.1**2 / (2.0 * MU_0_H_PER_M))
    expected_null_cap = (1.0e18 * EV_J * 5.0) / (min_b**2 / (2.0 * MU_0_H_PER_M))
    assert diag.max_beta_off_null == pytest.approx(expected_off_null, rel=1.0e-13)
    assert diag.max_beta_overall == pytest.approx(expected_null_cap, rel=1.0e-13)
    assert diag.max_beta_overall > diag.max_beta_off_null
    json.dumps(diag.to_dict(), allow_nan=False)


def test_biot_savart_circular_loop_exact_on_axis_and_off_axis_quadrature() -> None:
    # 1. Exact on-axis formula B_z(0, z) = (mu_0 I / 2) R^2 / (R^2 + (z - z0)^2)^(3/2)
    r_loop = 1.0e-3
    z_loop = 6.0e-3
    current_a = 50.0e-3  # 50 mA (audit §9: 3.14e-5 T at r = 1 mm)
    z_obs = np.linspace(0.0, 12.0e-3, 25)
    r_obs = np.zeros_like(z_obs)

    br, bz = biot_savart_ring_field(r_obs, z_obs, r_loop, z_loop, current_a)
    expected_bz = (0.5 * MU_0_H_PER_M * current_a) * (r_loop**2) / ((r_loop**2 + (z_obs - z_loop) ** 2) ** 1.5)
    assert np.allclose(br, 0.0, atol=1.0e-20)
    assert np.allclose(bz, expected_bz, rtol=1.0e-14, atol=0.0)
    # Center of loop: B_z(0, z_loop) = mu_0 I / (2 R)
    idx_center = int(np.argmin(np.abs(z_obs - z_loop)))
    assert bz[idx_center] == pytest.approx(MU_0_H_PER_M * current_a / (2.0 * r_loop), rel=1.0e-14)
    assert bz[idx_center] == pytest.approx(3.14159265e-5, rel=1.0e-6)

    # 2. Off-axis verification against direct 512-point azimuthal Biot-Savart quadrature
    phi = np.linspace(0.0, 2.0 * pi, 512, endpoint=False)
    dphi = 2.0 * pi / phi.size
    for rho_test, z_test in ((0.3e-3, 7.5e-3), (1.7e-3, 4.0e-3), (0.95e-3, 6.2e-3), (1.0e-7, 8.0e-3)):
        br_e, bz_e = biot_savart_ring_field(rho_test, z_test, r_loop, z_loop, current_a)
        # Source element at (R cos phi, R sin phi, z0), dl = R dphi (-sin phi, cos phi, 0)
        # Observation point at (rho, 0, z)
        dx = rho_test - r_loop * np.cos(phi)
        dy = -r_loop * np.sin(phi)
        dz = z_test - z_loop
        dist3 = (dx * dx + dy * dy + dz * dz) ** 1.5
        # dl x R_vec:
        #   x-component (= B_r): (R cos phi) * dz
        #   z-component (= B_z): (-R sin phi) * dy - (R cos phi) * dx = R^2 - R rho cos phi
        br_q = (MU_0_H_PER_M * current_a / (4.0 * pi)) * float(np.sum((r_loop * np.cos(phi) * dz / dist3) * dphi))
        bz_q = (MU_0_H_PER_M * current_a / (4.0 * pi)) * float(
            np.sum(((r_loop * r_loop - r_loop * rho_test * np.cos(phi)) / dist3) * dphi)
        )
        assert float(br_e) == pytest.approx(br_q, rel=1.0e-12, abs=1.0e-18)
        assert float(bz_e) == pytest.approx(bz_q, rel=1.0e-12, abs=1.0e-18)


def test_compute_plasma_beta_and_self_b_single_ring_and_ampere_jz() -> None:
    shape = SMALL_GRID.node_shape
    br = np.zeros(shape)
    bz = np.full(shape, 0.2)
    ne = np.full(shape, 1.0e18)
    te = np.full(shape, 5.0)

    # Single interior azimuthal current ring at i=5 (r = 1.0 mm), j=10 (z = 6.0 mm) with I = 50 mA
    i0, j0 = 5, 10
    i_loop = 50.0e-3
    j_theta = np.zeros(shape)
    j_theta[i0, j0] = i_loop / (SMALL_GRID.dr_m * SMALL_GRID.dz_m)

    # Uniform axial current density J_z -> exact B_theta = mu_0 J_z r / 2
    jz_val = 2.0e3  # A/m^2
    j_z = np.full(shape, jz_val)

    diag = compute_plasma_beta_and_self_b(
        SMALL_GRID, br, bz, ne, te, j_theta_a_per_m2=j_theta, j_z_a_per_m2=j_z
    )
    r_loop = float(SMALL_GRID.r_m[i0])
    expected_bz_center = MU_0_H_PER_M * i_loop / (2.0 * r_loop)
    assert diag.total_azimuthal_current_a == pytest.approx(i_loop, rel=1.0e-14)
    assert diag.b_induced_z_t[0, j0] == pytest.approx(expected_bz_center, rel=1.0e-13)
    assert diag.b_induced_r_t[0, j0] == pytest.approx(0.0, abs=1.0e-18)
    assert np.isfinite(diag.b_induced_mag_t).all()

    # Exact Ampere's law for uniform J_z: B_theta(r, z) = (mu_0 / 2) * J_z * r
    expected_b_theta = 0.5 * MU_0_H_PER_M * jz_val * SMALL_GRID.r_m[:, None]
    assert np.allclose(diag.b_induced_theta_t, expected_b_theta, rtol=1.0e-13, atol=1.0e-20)
    assert diag.max_b_ratio_off_null < 1.0e-3
    assert diag.electrostatic_approximation_valid is True


def test_biot_savart_fft_dense_path_matches_direct_sum_to_roundoff(monkeypatch: pytest.MonkeyPatch) -> None:
    import cft_revival.pic2d.diagnostics_r6 as mod

    rng = np.random.default_rng(1234)
    shape = SMALL_GRID.node_shape
    ring_currents = rng.normal(0.0, 1.0e-3, size=shape)
    ring_currents[0, :] = 0.0
    d_area = _node_cross_section_area_m2(SMALL_GRID)
    core = 0.5 * np.sqrt(d_area / pi)

    # Direct sum (default limit is large enough for SMALL_GRID)
    br_direct, bz_direct = _biot_savart_grid_azimuthal(SMALL_GRID, ring_currents, core_radius_m=core)
    # Force FFT convolution path
    monkeypatch.setattr(mod, "_DIRECT_PAIR_LIMIT", 0)
    br_fft, bz_fft = _biot_savart_grid_azimuthal(SMALL_GRID, ring_currents, core_radius_m=core)

    assert np.allclose(br_fft, br_direct, rtol=1.0e-12, atol=1.0e-16)
    assert np.allclose(bz_fft, bz_direct, rtol=1.0e-12, atol=1.0e-16)


def test_plasma_beta_and_self_b_fail_closed_validation() -> None:
    shape = SMALL_GRID.node_shape
    zeros = np.zeros(shape)
    ones = np.ones(shape)

    with pytest.raises(PIC2DValidationError):
        compute_plasma_beta_and_self_b(SMALL_GRID, zeros, ones, np.full(shape, -1.0), ones)
    with pytest.raises(PIC2DValidationError):
        compute_plasma_beta_and_self_b(SMALL_GRID, zeros, ones, ones, np.full(shape, np.nan))
    with pytest.raises(PIC2DValidationError):
        compute_plasma_beta_and_self_b(SMALL_GRID, zeros, ones, ones, ones, min_b_t=0.0)
    with pytest.raises(PIC2DValidationError):
        compute_plasma_beta_and_self_b(SMALL_GRID, zeros, ones, ones, ones, j_theta_a_per_m2=np.zeros((2, 2)))
    with pytest.raises(PIC2DValidationError):
        compute_plasma_beta_and_self_b(SMALL_GRID, zeros, np.full(shape, np.inf), ones, ones)


# =================================================================================================
# 2. Wall sputtering (Yamamura-Tawara / Garnier) & ion-induced SEE (§4.h)
# =================================================================================================

@pytest.mark.parametrize("material", ["BN", "Al2O3"])
def test_sputter_yield_threshold_monotonicity_and_angular_peaking(material: str) -> None:
    mat = SPUTTER_MATERIALS[material]
    # Strictly zero at and below threshold
    below = np.array([0.0, 1.0, 0.5 * mat.threshold_energy_ev, mat.threshold_energy_ev])
    assert np.all(sputter_yield_atoms_per_ion(below, 0.0, material) == 0.0)
    assert np.all(sputter_yield_atoms_per_ion(below, 60.0, material) == 0.0)

    # Strictly positive and monotonically increasing above threshold across thruster range
    energies = np.array([mat.threshold_energy_ev + 5.0, 100.0, 160.0, 300.0, 500.0, 1000.0, 2000.0])
    yields = sputter_yield_atoms_per_ion(energies, 0.0, material)
    assert np.all(yields > 0.0)
    assert np.all(np.diff(yields) > 0.0)

    # Angular dependence: f(0) == 1, peaks at theta_opt > 1.5, vanishes at 90 deg
    assert float(sputter_angular_factor(0.0, material)) == pytest.approx(1.0, rel=1.0e-14)
    assert float(sputter_angular_factor(90.0, material)) == 0.0
    assert float(sputter_yield_atoms_per_ion(300.0, 90.0, material)) == 0.0
    angles = np.linspace(0.0, 89.0, 179)
    factors = sputter_angular_factor(angles, material)
    peak_idx = int(np.argmax(factors))
    assert angles[peak_idx] == pytest.approx(mat.angular_peak_deg, abs=0.6)
    assert float(factors[peak_idx]) > 1.5
    assert float(factors[peak_idx]) > float(sputter_angular_factor(85.0, material))


def test_sputter_yield_bn_exceeds_al2o3_and_matches_garnier_scale() -> None:
    energies = np.array([100.0, 160.0, 300.0, 500.0, 1000.0])
    y_bn = sputter_yield_atoms_per_ion(energies, 0.0, "BN")
    y_al = sputter_yield_atoms_per_ion(energies, 0.0, "Al2O3")
    # BN has lower threshold and higher sputter yield than Al2O3 (Garnier et al. 1999)
    assert SPUTTER_MATERIALS["BN"].threshold_energy_ev < SPUTTER_MATERIALS["Al2O3"].threshold_energy_ev
    assert np.all(y_bn > y_al)

    # Volumetric yield Y_V [mm^3/C] = Y_at / (n_at * e) * 1e9 at 300 eV normal incidence
    yv_bn_300 = float(y_bn[2]) / (SPUTTER_MATERIALS["BN"].atomic_density_per_m3 * ELEMENTARY_CHARGE_C) * 1.0e9
    yv_al_300 = float(y_al[2]) / (SPUTTER_MATERIALS["Al2O3"].atomic_density_per_m3 * ELEMENTARY_CHARGE_C) * 1.0e9
    assert 0.015 <= yv_bn_300 <= 0.050      # Garnier 1999 BN range (~0.02-0.04 mm^3/C)
    assert 0.005 <= yv_al_300 <= 0.020      # Garnier 1999 Al2O3 range (~2-3x lower than BN)
    assert yv_bn_300 > 2.0 * yv_al_300


@pytest.mark.parametrize("material", ["BN", "Al2O3"])
def test_ion_induced_see_bounds_and_monotonicity(material: str) -> None:
    energies = np.array([0.0, 10.0, 100.0, 300.0, 500.0, 2000.0, 10000.0])
    gammas = ion_induced_see_yield(energies, material)
    assert np.all(gammas >= ION_SEE_BOUNDS[0])
    assert np.all(gammas <= ION_SEE_BOUNDS[1])
    assert float(gammas[0]) >= ION_SEE_BOUNDS[0]  # potential (Auger) emission nonzero at E = 0
    assert np.all(np.diff(gammas) >= 0.0)


def test_wall_erosion_column_mean_and_binned_evaluators() -> None:
    nz = SMALL_GRID.axial_cells
    flux = np.zeros(nz)
    energy = np.zeros(nz)
    angle = np.zeros(nz)
    flux[5] = 1.0e21
    energy[5] = 300.0
    angle[5] = 45.0
    flux[12] = 2.0e21
    energy[12] = 20.0  # below BN threshold -> zero erosion, positive ion-SEE
    angle[12] = 0.0

    diag = evaluate_wall_erosion_and_ion_see(flux, energy, angle, material="BN", grid=SMALL_GRID)
    assert diag.mode == "column_mean"
    assert diag.column_sputter_yield[12] == 0.0
    assert diag.column_erosion_rate_m_per_s[12] == 0.0
    assert diag.column_sputter_yield[5] == pytest.approx(
        float(sputter_yield_atoms_per_ion(300.0, 45.0, "BN")), rel=1.0e-14
    )
    assert diag.peak_erosion_column == 5
    assert diag.peak_erosion_rate_mm_per_kh == pytest.approx(
        diag.peak_erosion_rate_m_per_s * MM_PER_M * SECONDS_PER_KH, rel=1.0e-14
    )
    assert diag.wall_area_m2 is not None
    expected_area = 2.0 * pi * SMALL_GEOMETRY.bore_radius_m * SMALL_GRID.dz_m
    assert np.allclose(diag.wall_area_m2, expected_area, rtol=1.0e-14)
    assert diag.total_sputtered_atoms_per_s == pytest.approx(
        flux[5] * diag.column_sputter_yield[5] * expected_area, rel=1.0e-14
    )
    assert diag.wall_ion_current_a == pytest.approx(float(np.sum(flux)) * ELEMENTARY_CHARGE_C * expected_area, rel=1.0e-14)
    assert diag.ion_see_current_a is not None
    assert ION_SEE_BOUNDS[0] <= diag.ion_see_to_wall_ion_current_ratio <= ION_SEE_BOUNDS[1]
    assert diag.ion_see_to_wall_ion_current_ratio == pytest.approx(
        diag.ion_see_current_a / diag.wall_ion_current_a, rel=1.0e-14
    )

    # Without area/grid: per-column fields and ratio still populated, integrated totals are None
    diag_no_area = evaluate_wall_erosion_and_ion_see(flux, energy, angle, material="BN")
    assert diag_no_area.total_sputtered_atoms_per_s is None
    assert diag_no_area.ion_see_current_a is None
    assert diag_no_area.ion_see_to_wall_ion_current_ratio == pytest.approx(
        diag.ion_see_to_wall_ion_current_ratio, rel=1.0e-14
    )

    # Binned matrix variant reproduces column-mean identically for delta bins
    e_centers = np.array([20.0, 300.0])
    a_centers = np.array([0.0, 45.0])
    flux_mat = np.zeros((nz, 2, 2))
    flux_mat[5, 1, 1] = 1.0e21
    flux_mat[12, 0, 0] = 2.0e21
    binned = evaluate_wall_erosion_and_ion_see_binned(
        flux_mat, e_centers, a_centers, material="BN", grid=SMALL_GRID
    )
    assert np.allclose(binned.column_erosion_rate_m_per_s, diag.column_erosion_rate_m_per_s, rtol=1.0e-14)
    assert binned.total_sputtered_atoms_per_s == pytest.approx(diag.total_sputtered_atoms_per_s, rel=1.0e-14)
    assert binned.ion_see_current_a == pytest.approx(diag.ion_see_current_a, rel=1.0e-14)

    # Macro-counts mode matches flux mode identically
    macro_weight = 1.0e5
    window_s = 1.0e-6
    counts_mat = flux_mat * expected_area * window_s / macro_weight
    binned_counts = evaluate_wall_erosion_and_ion_see_binned(
        counts_mat,
        e_centers,
        a_centers,
        material="BN",
        grid=SMALL_GRID,
        counts_are_macro_counts=True,
        macro_weight=macro_weight,
        window_s=window_s,
    )
    assert np.allclose(binned_counts.column_erosion_rate_m_per_s, binned.column_erosion_rate_m_per_s, rtol=1.0e-14)

    # Jensen's inequality: mean energy 30 eV < E_th=35 eV gives 0 in mean mode, > 0 in binned mode
    mix_e = np.array([10.0, 110.0])  # weights (0.8, 0.2) -> mean energy = 30 eV
    mix_mat = np.zeros((1, 2, 1))
    mix_mat[0, 0, 0] = 0.8e21
    mix_mat[0, 1, 0] = 0.2e21
    mean_only = evaluate_wall_erosion_and_ion_see(np.array([1.0e21]), np.array([30.0]), material="BN")
    binned_mix = evaluate_wall_erosion_and_ion_see_binned(mix_mat, mix_e, np.array([0.0]), material="BN")
    assert mean_only.column_erosion_rate_m_per_s[0] == 0.0
    assert binned_mix.column_erosion_rate_m_per_s[0] > 0.0

    # Provenance & JSON check
    summary = diag.to_dict()
    assert len(summary["sputter_model"]["citations"]) >= 4
    assert "uncertainty" in summary["sputter_model"]["uncertainty_note"].lower()
    json.dumps(summary, allow_nan=False)


def test_wall_erosion_plugs_into_pic2d_diagnostic_arrays_and_fails_closed() -> None:
    masks = build_mesh_masks(SMALL_GRID)
    acc = DiagnosticAccumulator(masks)
    acc.steps = 100
    acc.wall_ions[8] = 50.0
    acc.wall_ion_energy_j[8] = 50.0 * 1.0e5 * 200.0 * EV_J
    maps = acc.to_arrays(electron_weight=1.0e5, dt_s=1.0e-11)

    diag = evaluate_wall_erosion_and_ion_see(
        maps["wall_ion_flux_per_m2_s"],
        maps["wall_ion_mean_energy_ev"],
        material="Al2O3",
        grid=SMALL_GRID,
    )
    assert diag.peak_erosion_column == 8
    assert diag.peak_erosion_rate_mm_per_kh > 0.0
    assert diag.wall_ion_current_a is not None and diag.wall_ion_current_a > 0.0

    # Fail-closed checks
    with pytest.raises(PIC2DValidationError):
        evaluate_wall_erosion_and_ion_see(np.array([1.0]), np.array([100.0]), material="SiC")
    with pytest.raises(PIC2DValidationError):
        evaluate_wall_erosion_and_ion_see(np.array([-1.0]), np.array([100.0]))
    with pytest.raises(PIC2DValidationError):
        evaluate_wall_erosion_and_ion_see(np.array([1.0]), np.array([np.nan]))
    with pytest.raises(PIC2DValidationError):
        evaluate_wall_erosion_and_ion_see(np.array([1.0]), np.array([100.0]), np.array([95.0]))
    with pytest.raises(PIC2DValidationError):
        evaluate_wall_erosion_and_ion_see_binned(
            np.ones((2, 2, 2)), np.array([100.0, 200.0]), np.array([0.0, 30.0]), counts_are_macro_counts=True
        )


# =================================================================================================
# 3. 1 m Far-Field Collisionless + CEX Plume Ray-Trace (§4.j)
# =================================================================================================

def test_raytrace_reuses_repository_miller_2002_cex_cross_section() -> None:
    sigma_300 = float(cex_cross_section_m2(300.0))
    sigma_10 = float(cex_cross_section_m2(10.0))
    # Miller 2002 Eq. 4: (87.3 - 13.6 log10(E)) A^2 -> 53.61 A^2 at 300 eV, 73.70 A^2 at 10 eV
    assert sigma_300 == pytest.approx(5.361e-19, rel=2.0e-3)
    assert sigma_10 == pytest.approx(7.370e-19, rel=2.0e-3)


def test_raytrace_exact_uniform_slab_cex_attenuation_and_conservation() -> None:
    # Single-speed axial beam starting at exit center (r=0, z=0) propagating L = R_det = 1.0 m
    energy_ev = 300.0
    v_ion = sqrt(2.0 * energy_ev * EV_J / XENON_MASS_KG)
    rate_in = 1.0e16  # ions/s (~1.602 mA)
    p_bg_pa = 1.0e-3  # 1 mPa background pressure
    t_bg_k = 300.0
    n_bg = background_neutral_density_m3(p_bg_pa, t_bg_k)
    assert n_bg == pytest.approx(p_bg_pa / (BOLTZMANN_J_PER_K * t_bg_k), rel=1.0e-14)

    # 1. With synthetic constant CEX cross section (exact analytic lambda_CEX)
    sigma_const = 5.0e-19
    xs_synth = IonNeutralCrossSections.synthetic_for_tests(cex_m2=sigma_const)
    r_det = 1.0
    res = trace_plume_rays(
        r_m=np.array([0.0]),
        z_m=np.array([0.0]),
        vr_m_per_s=np.array([0.0]),
        vt_m_per_s=np.array([0.0]),
        vz_m_per_s=np.array([v_ion]),
        weights=np.array([rate_in]),
        p_bg_pa=p_bg_pa,
        neutral_temperature_k=t_bg_k,
        detector_radius_m=r_det,
        cross_sections=xs_synth,
    )
    tau_exact = n_bg * sigma_const * r_det
    expected_atten = 1.0 - exp(-tau_exact)
    assert res.cex_attenuation_fraction == pytest.approx(expected_atten, rel=1.0e-13)
    assert res.primary_ion_current_a == pytest.approx(rate_in * ELEMENTARY_CHARGE_C * exp(-tau_exact), rel=1.0e-13)
    assert res.fast_neutral_equivalent_current_a == pytest.approx(
        rate_in * ELEMENTARY_CHARGE_C * expected_atten, rel=1.0e-13
    )
    # Exact conservation of flux, slow-CEX production, and thrust
    assert res.conservation_ok is True
    assert res.flux_conservation_rel_error < 1.0e-14
    assert res.slow_cex_conservation_rel_error < 1.0e-13
    assert res.thrust_conservation_rel_error < 1.0e-14
    assert res.total_beam_thrust_n == pytest.approx(rate_in * XENON_MASS_KG * v_ion, rel=1.0e-14)
    assert float(np.sum(res.slow_cex_production_rate_per_s)) == pytest.approx(res.slow_cex_total_rate_per_s, rel=1.0e-14)

    # 2. With repository Miller (2002) cross-section & off-exit starting point (z0 = 0.2 m -> L = 0.8 m)
    z0 = 0.2
    res_miller = trace_plume_rays(
        r_m=np.array([0.0]),
        z_m=np.array([z0]),
        vr_m_per_s=np.array([0.0]),
        vt_m_per_s=np.array([0.0]),
        vz_m_per_s=np.array([v_ion]),
        weights=np.array([rate_in]),
        p_bg_pa=p_bg_pa,
        neutral_temperature_k=t_bg_k,
        detector_radius_m=r_det,
        z_exit_m=0.0,
    )
    sigma_300 = float(cex_cross_section_m2(energy_ev))
    tau_miller = n_bg * sigma_300 * (r_det - z0)
    assert res_miller.cex_attenuation_fraction == pytest.approx(1.0 - exp(-tau_miller), rel=1.0e-13)
    assert res_miller.cross_section_payload_sha256 == XE_ION_NEUTRAL_SET_V1_PAYLOAD_SHA256
    assert res_miller.conservation_ok is True


def test_raytrace_inverse_square_plume_analytic_integral_and_near_plume_cex_profile() -> None:
    # Exact analytic optical depth for n_g(r, z) = C / (r^2 + z^2) along axis from z0 to R_det:
    #   int_{z0}^{R_det} C / z^2 dz = C * (1 / z0 - 1 / R_det)
    c_plume = 1.0e15  # m^-1 (gives n_g = 2.5e18 m^-3 at z0 = 20 mm)
    z0 = 0.02
    r_det = 1.0
    sigma_const = 5.0e-19
    xs_synth = IonNeutralCrossSections.synthetic_for_tests(cex_m2=sigma_const)
    v_ion = sqrt(2.0 * 300.0 * EV_J / XENON_MASS_KG)

    def inv_sq_density(r_m: np.ndarray, z_m: np.ndarray) -> np.ndarray:
        return c_plume / (r_m * r_m + z_m * z_m)

    res = trace_plume_rays(
        r_m=np.array([0.0]),
        z_m=np.array([z0]),
        vr_m_per_s=np.array([0.0]),
        vt_m_per_s=np.array([0.0]),
        vz_m_per_s=np.array([v_ion]),
        weights=np.array([1.0e16]),
        neutral_density_m3=inv_sq_density,
        detector_radius_m=r_det,
        z_exit_m=0.0,
        cross_sections=xs_synth,
        n_path_steps=64,
    )
    tau_exact = sigma_const * c_plume * (1.0 / z0 - 1.0 / r_det)
    assert res.cex_attenuation_fraction == pytest.approx(1.0 - exp(-tau_exact), rel=1.0e-6)
    assert res.conservation_ok is True
    # 1/rho^2 plume concentrates slow CEX ion production near the exit
    assert res.slow_cex_near_plume_fraction > 0.75
    assert res.slow_cex_mean_birth_distance_m < 0.15 * r_det


def test_raytrace_divergence_half_angles_for_pencil_and_uniform_cone_beams() -> None:
    v_ion = sqrt(2.0 * 300.0 * EV_J / XENON_MASS_KG)

    # 1. Pencil beam at theta = 15 deg (vacuum)
    theta_deg = 15.0
    res_pencil = trace_plume_rays(
        r_m=np.array([0.0]),
        z_m=np.array([0.0]),
        vr_m_per_s=np.array([v_ion * sin(radians(theta_deg))]),
        vt_m_per_s=np.array([0.0]),
        vz_m_per_s=np.array([v_ion * cos(radians(theta_deg))]),
        weights=np.array([1.0e16]),
        detector_radius_m=1.0,
    )
    assert res_pencil.cex_attenuation_fraction == 0.0
    assert res_pencil.divergence_half_angle_50_deg == pytest.approx(theta_deg, abs=1.0e-12)
    assert res_pencil.divergence_half_angle_90_deg == pytest.approx(theta_deg, abs=1.0e-12)
    assert res_pencil.divergence_half_angle_95_deg == pytest.approx(theta_deg, abs=1.0e-12)

    # 2. Uniform cone beam of half-angle 30 deg: analytic half-angle for enclosed fraction q is
    #    theta_q = arccos(1 - q * (1 - cos(30 deg)))
    cone_deg = 30.0
    expected_50 = float(np.degrees(np.arccos(1.0 - 0.50 * (1.0 - cos(radians(cone_deg))))))
    expected_90 = float(np.degrees(np.arccos(1.0 - 0.90 * (1.0 - cos(radians(cone_deg))))))
    expected_95 = float(np.degrees(np.arccos(1.0 - 0.95 * (1.0 - cos(radians(cone_deg))))))

    # 2a. Binned mode (90 bins of 1 deg, uniform dI/dOmega inside 0..30 deg): exact to machine precision
    edges = np.linspace(0.0, 90.0, 91)
    centers = 0.5 * (edges[:-1] + edges[1:])
    solid_angles = 2.0 * pi * (np.cos(np.radians(edges[:-1])) - np.cos(np.radians(edges[1:])))
    flux_mat = np.zeros((90, 1))
    flux_mat[:30, 0] = 1.0e16 * solid_angles[:30]
    res_binned = trace_plume_binned(flux_mat, centers, np.array([300.0]), detector_radius_m=1.0)
    assert res_binned.divergence_half_angle_50_deg == pytest.approx(expected_50, abs=1.0e-11)
    assert res_binned.divergence_half_angle_90_deg == pytest.approx(expected_90, abs=1.0e-11)
    assert res_binned.divergence_half_angle_95_deg == pytest.approx(expected_95, abs=1.0e-11)
    # Angular current density J(theta) = dI/dA must be flat across the 0..30 deg cone
    assert np.allclose(
        res_binned.angular_ion_current_density_a_per_m2[:30],
        1.0e16 * ELEMENTARY_CHARGE_C,
        rtol=1.0e-13,
    )
    assert np.all(res_binned.angular_ion_current_density_a_per_m2[30:] == 0.0)

    # 2b. Particle-ray mode (2000 stratified rays uniform in cos(theta) over 0..30 deg)
    n_rays = 2000
    u_strat = (np.arange(n_rays) + 0.5) / n_rays
    cos_t = 1.0 - u_strat * (1.0 - cos(radians(cone_deg)))
    sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0))
    res_rays = trace_plume_rays(
        r_m=np.zeros(n_rays),
        z_m=np.zeros(n_rays),
        vr_m_per_s=v_ion * sin_t,
        vt_m_per_s=np.zeros(n_rays),
        vz_m_per_s=v_ion * cos_t,
        weights=np.full(n_rays, 1.0e13),
        detector_radius_m=1.0,
    )
    assert res_rays.divergence_half_angle_50_deg == pytest.approx(expected_50, abs=0.05)
    assert res_rays.divergence_half_angle_90_deg == pytest.approx(expected_90, abs=0.05)
    assert res_rays.divergence_half_angle_95_deg == pytest.approx(expected_95, abs=0.05)


def test_raytrace_pic2d_particle_and_diagnostic_wrappers_with_effusion_plume() -> None:
    v_ion = sqrt(2.0 * 350.0 * EV_J / XENON_MASS_KG)
    z_exit = PLUME_GEOMETRY.z_max_m
    z_far = PLUME_GEOMETRY.domain_z_max_m
    particles = ParticleArrays(
        r_m=np.array([0.5e-3, 1.5e-3, 2.5e-3]),
        z_m=np.array([z_far, z_far, z_far]),
        vr_m_per_s=np.array([0.05 * v_ion, 0.20 * v_ion, 0.45 * v_ion]),
        vt_m_per_s=np.array([0.0, 0.01 * v_ion, -0.02 * v_ion]),
        vz_m_per_s=np.array([0.99 * v_ion, 0.97 * v_ion, 0.89 * v_ion]),
    )
    plume_ng = effusion_plume_neutral_density(
        PLUME_GEOMETRY, channel_neutral_density_m3=3.0e19, p_bg_pa=5.0e-4
    )
    res_p = trace_plume_particles(
        particles,
        macro_weight=1.0e6,
        window_s=1.0e-7,
        neutral_density_m3=plume_ng,
        detector_radius_m=1.0,
        z_exit_m=z_exit,
    )
    assert res_p.conservation_ok is True
    assert 0.0 < res_p.cex_attenuation_fraction < 1.0
    assert res_p.primary_ion_thrust_n > 0.0
    assert res_p.fast_neutral_thrust_n > 0.0
    assert res_p.total_beam_thrust_n == pytest.approx(res_p.injected_thrust_n, rel=1.0e-13)
    json.dumps(res_p.to_dict(), allow_nan=False)

    # DiagnosticAccumulator.to_arrays() plug-in test
    masks = build_mesh_masks(PLUME_GRID)
    acc = DiagnosticAccumulator(masks, iedf_max_ev=500.0)
    acc.steps = 500
    acc.record_exit(
        is_electron=False,
        r_m=np.array([1.0e-3, 5.0e-3, 10.0e-3]),
        z_m=np.array([z_far, z_far, z_far]),
        energy_ev=np.array([320.0, 280.0, 150.0]),
    )
    maps = acc.to_arrays(electron_weight=1.0e5, dt_s=1.0e-11)
    res_d = trace_plume_from_diagnostics(
        maps,
        macro_weight=1.0e5,
        neutral_density_m3=plume_ng,
        detector_radius_m=1.0,
        z_exit_m=z_exit,
        start_z_m=z_far,
    )
    assert res_d.conservation_ok is True
    assert res_d.injected_ion_current_a == pytest.approx(
        3.0 * 1.0e5 * ELEMENTARY_CHARGE_C / (500 * 1.0e-11), rel=1.0e-13
    )
    assert 0.0 < res_d.divergence_half_angle_50_deg <= res_d.divergence_half_angle_90_deg <= res_d.divergence_half_angle_95_deg


def test_raytrace_empty_and_fail_closed_validation() -> None:
    # Empty ray set returns clean zeroed result
    empty = np.zeros(0)
    res_empty = trace_plume_rays(empty, empty, empty, empty, empty, empty)
    assert res_empty.ray_count == 0
    assert res_empty.injected_ion_current_a == 0.0
    assert res_empty.conservation_ok is True

    # Fail-closed validation checks
    with pytest.raises(PIC2DValidationError):
        trace_plume_rays(np.array([np.nan]), np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([1.0e4]), 1.0)
    with pytest.raises(PIC2DValidationError):
        trace_plume_rays(np.array([0.0]), np.array([1.5]), np.array([0.0]), np.array([0.0]), np.array([1.0e4]), 1.0, detector_radius_m=1.0)
    with pytest.raises(PIC2DValidationError):
        trace_plume_rays(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), 1.0)
    with pytest.raises(PIC2DValidationError):
        trace_plume_rays(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([1.0e4]), -1.0)
    with pytest.raises(PIC2DValidationError):
        trace_plume_rays(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([1.0e4]), 1.0, p_bg_pa=-1.0e-4)
    with pytest.raises(PIC2DValidationError):
        trace_plume_rays(
            np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([1.0e4]), 1.0,
            neutral_density_m3=lambda r, z: np.full_like(r, -1.0),
        )
    with pytest.raises(PIC2DValidationError):
        trace_plume_binned(np.array([[-1.0]]), np.array([10.0]), np.array([300.0]))
    with pytest.raises(PIC2DValidationError):
        trace_plume_binned(np.array([[1.0]]), np.array([10.0]), np.array([0.0]))
