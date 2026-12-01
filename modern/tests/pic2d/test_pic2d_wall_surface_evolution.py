"""Unit and physics verification tests for Tier 3.7 Wall Thermal & Surface Evolution."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cft_revival.pic2d.cut_cell import build_cut_cell_geometry
from cft_revival.pic2d.models import ChannelGeometry, Grid2D, PIC2DValidationError
from cft_revival.pic2d.see import MATERIALS as SEE_MATERIALS
from cft_revival.pic2d.see import SEEConfig
from cft_revival.pic2d.sputtering import SPUTTER_MATERIALS, sputter_yield_m3_per_ion
from cft_revival.pic2d.wall_surface_evolution import (
    STEFAN_BOLTZMANN_W_M2_K4,
    WALL_SURFACE_MATERIALS,
    WallSurfaceConfig,
    WallSurfaceEvolution,
    compute_cylindrical_view_factors,
    compute_plasma_wall_heat_flux,
    evaluate_sputter_redeposition,
    evolve_surface_roughness,
    knudsen_accommodation_coefficient,
    modulated_see_yield,
    modulated_sputter_yield_m3_per_ion,
    reflected_neutral_temperature_k,
    resolve_wall_surface_material,
    roughness_see_suppression,
    roughness_sputter_moderation,
    solve_wall_temperature_steady,
    step_wall_temperature_transient,
    view_factors_from_channel_geometry,
    view_factors_from_cut_cell,
)

# -- 1. Material alignment & config serialization -----------------------------------------------


def test_wall_materials_aligned_with_sputtering_and_see():
    assert set(WALL_SURFACE_MATERIALS) == {"Al2O3", "BN", "Graphite"}
    for name in ("Al2O3", "BN"):
        wmat = resolve_wall_surface_material(name.lower())
        assert wmat is WALL_SURFACE_MATERIALS[name]
        assert wmat.sputter is SPUTTER_MATERIALS[name]
        assert wmat.see is SEE_MATERIALS[name]
        assert wmat.density_kg_m3 == SPUTTER_MATERIALS[name].density_kg_m3

    gr = resolve_wall_surface_material("graphite")
    assert gr.name == "Graphite"
    assert gr.density_kg_m3 == pytest.approx(1800.0)
    assert gr.thermal_conductivity_w_m_k > WALL_SURFACE_MATERIALS["Al2O3"].thermal_conductivity_w_m_k
    assert sputter_yield_m3_per_ion(300.0, 1.0, gr.sputter) < sputter_yield_m3_per_ion(
        300.0, 1.0, "Al2O3"
    )

    with pytest.raises(PIC2DValidationError):
        resolve_wall_surface_material("Unobtainium")


def test_wall_surface_config_roundtrip_and_validation():
    cfg = WallSurfaceConfig(
        material="BN",
        wall_thickness_m=1.5e-3,
        sticking_coefficient=0.72,
        initial_roughness_m=0.3e-6,
        anode_bc="robin",
        exit_bc="radiative",
        ambient_temp_k=295.0,
    )
    rebuilt = WallSurfaceConfig.from_dict(cfg.to_dict())
    assert rebuilt == cfg
    assert rebuilt.effective_sticking_coefficient == pytest.approx(0.72)
    assert rebuilt.effective_initial_roughness_m == pytest.approx(0.3e-6)

    with pytest.raises(PIC2DValidationError):
        WallSurfaceConfig(sticking_coefficient=1.2)
    with pytest.raises(PIC2DValidationError):
        WallSurfaceConfig(wall_thickness_m=0.0)
    with pytest.raises(PIC2DValidationError):
        WallSurfaceConfig(anode_bc="invalid")  # type: ignore[arg-type]


# -- 2. Axisymmetric view-factor conservation & reciprocity -------------------------------------


@pytest.mark.parametrize(
    ("label", "r_fn", "expect_convex"),
    [
        ("straight", lambda z: np.full_like(z, 3.0e-3), True),
        ("converging", lambda z: 4.0e-3 - 1.5e-3 * (z / 20.0e-3), True),
        ("diverging", lambda z: 2.0e-3 + 2.0e-3 * (z / 20.0e-3), True),
        (
            "bore_plus_diverging_cone",
            lambda z: np.where(
                z <= 12.0e-3, 2.0e-3, 2.0e-3 + (1.5e-3 / 8.0e-3) * (z - 12.0e-3)
            ),
            False,
        ),
        (
            "hourglass_pinched",
            lambda z: 2.0e-3 + 1.2e-3 * np.abs(z / 10.0e-3 - 1.0),
            False,
        ),
    ],
)
def test_view_factor_conservation_and_reciprocity(label, r_fn, expect_convex):
    z = np.linspace(0.0, 20.0e-3, 21)
    r = r_fn(z)
    vf = compute_cylindrical_view_factors(z, r, quadrature_order=12)

    assert vf.is_convex is expect_convex
    assert vf.wall_to_wall.shape == (20, 20)
    assert np.all(np.isfinite(vf.wall_to_wall))
    assert np.all(vf.wall_to_wall >= 0.0)
    assert np.all(vf.wall_to_anode >= 0.0)
    assert np.all(vf.wall_to_exit >= 0.0)
    assert vf.anode_to_exit >= 0.0
    assert vf.exit_to_anode >= 0.0

    # Exact row-sum conservation: sum_j F_{i->j} + F_{i->exit} + F_{i->anode} == 1.0 to < 1e-12
    row_sum = np.sum(vf.wall_to_wall, axis=1) + vf.wall_to_exit + vf.wall_to_anode
    assert np.max(np.abs(row_sum - 1.0)) < 1.0e-12, f"{label} row conservation failed"
    assert vf.max_conservation_error < 1.0e-12

    # Exact reciprocity: A_i F_{i->j} == A_j F_{j->i} to < 1e-12 (absolute and relative)
    lhs = vf.wall_area_m2[:, None] * vf.wall_to_wall
    rhs = vf.wall_area_m2[None, :] * vf.wall_to_wall.T
    assert np.max(np.abs(lhs - rhs)) < 1.0e-12, f"{label} reciprocity failed"
    assert vf.max_reciprocity_error < 1.0e-12
    assert abs(vf.anode_area_m2 * vf.anode_to_exit - vf.exit_area_m2 * vf.exit_to_anode) < 1.0e-12

    # Axial symmetry check for straight and symmetric hourglass channels
    if label in ("straight", "hourglass_pinched"):
        assert np.allclose(vf.wall_to_anode, vf.wall_to_exit[::-1], rtol=1e-12, atol=1e-13)
        assert np.allclose(vf.wall_to_wall, vf.wall_to_wall[::-1, ::-1], rtol=1e-12, atol=1e-13)


def test_view_factor_analytic_benchmarks_and_cut_cell_alignment():
    # Single straight cylinder of radius R and length L: exact closed-form F_{anode->exit}
    r0, length = 3.0e-3, 6.0e-3
    vf_single = compute_cylindrical_view_factors([0.0, length], [r0, r0])
    # Modest textbook coaxial equal disks: R_hat = R / L, S = 1 + (1 + R_hat^2)/R_hat^2
    r_hat = r0 / length
    s_val = 1.0 + (1.0 + r_hat * r_hat) / (r_hat * r_hat)
    f_disk_exact = 0.5 * (s_val - math.sqrt(s_val * s_val - 4.0))
    assert vf_single.anode_to_exit == pytest.approx(f_disk_exact, rel=1e-14)
    # Thin ring self-view-factor limit F_{i->i} -> L / (2 R) as L / R -> 0
    vf_thin = compute_cylindrical_view_factors([0.0, 1.0e-5], [1.0e-2, 1.0e-2])
    assert vf_thin.wall_to_wall[0, 0] == pytest.approx(1.0e-5 / (2.0 * 1.0e-2), rel=1e-3)

    # Alignment with ChannelGeometry and CutCellGeometry (diverging CFT bore + cone)
    geom = ChannelGeometry(
        bore_radius_m=2.0e-3,
        z_min_m=0.0,
        z_max_m=20.0e-3,
        cone_start_z_m=12.0e-3,
        exit_radius_m=3.5e-3,
    )
    grid = Grid2D(geom, radial_cells=14, axial_cells=20)
    cut_geom = build_cut_cell_geometry(grid)
    vf_cg = view_factors_from_channel_geometry(geom, 20)
    vf_eb = view_factors_from_cut_cell(cut_geom)
    assert np.allclose(vf_eb.wall_area_m2, cut_geom.wall_area_m2, rtol=1e-13)
    assert np.allclose(vf_cg.wall_to_wall, vf_eb.wall_to_wall, rtol=1e-12, atol=1e-13)
    assert vf_eb.max_conservation_error < 1.0e-12
    assert vf_eb.max_reciprocity_error < 1.0e-12


# -- 3. Sputter redeposition & exact mass balance -----------------------------------------------


@pytest.mark.parametrize("sticking", [0.0, 0.4, 0.75, 1.0])
@pytest.mark.parametrize("geom_kind", ["straight", "converging", "diverging", "bore_cone"])
def test_sputter_redeposition_net_le_gross_and_exact_mass_balance(sticking, geom_kind):
    z = np.linspace(0.0, 20.0e-3, 25)
    if geom_kind == "straight":
        r = np.full_like(z, 2.5e-3)
    elif geom_kind == "converging":
        r = 3.5e-3 - 1.5e-3 * (z / 20.0e-3)
    elif geom_kind == "diverging":
        r = 2.0e-3 + 1.5e-3 * (z / 20.0e-3)
    else:
        r = np.where(z <= 12.0e-3, 2.0e-3, 2.0e-3 + (1.5e-3 / 8.0e-3) * (z - 12.0e-3))

    vf = compute_cylindrical_view_factors(z, r)
    z_mid = vf.segment_z_mid_m
    # Realistic CFT cusp-peaked gross erosion near exit (plus a small upstream zone)
    gross = 1.0e-9 * (
        0.15 * np.exp(-(((z_mid - 8.0e-3) / 1.5e-3) ** 2))
        + 1.0 * np.exp(-(((z_mid - 18.0e-3) / 2.0e-3) ** 2))
    )
    rho = WALL_SURFACE_MATERIALS["Al2O3"].density_kg_m3
    res = evaluate_sputter_redeposition(gross, vf, sticking, density_kg_m3=rho, multi_bounce=True)

    # Net erosion <= gross erosion everywhere
    assert np.all(res.net_erosion_m_s <= res.gross_erosion_m_s + 1.0e-22)
    assert np.all(res.redeposited_flux_m_s >= 0.0)

    # Exact mass balance: net eroded mass == sputtered mass escaping through exit + anode
    assert res.net_mass_kg_s is not None
    assert res.exit_escape_mass_kg_s is not None
    assert res.anode_escape_mass_kg_s is not None
    escaped_mass = res.exit_escape_mass_kg_s + res.anode_escape_mass_kg_s
    assert res.net_mass_kg_s == pytest.approx(escaped_mass, rel=1e-12, abs=1e-24)
    assert res.mass_balance_error < 1.0e-12

    if sticking == 0.0:
        assert np.allclose(res.net_erosion_m_s, res.gross_erosion_m_s, rtol=1e-14)
        assert res.redeposition_fraction == 0.0
    elif sticking == 1.0:
        # Must match single-flight formula exactly: redep_vol_i = sum_k F_{k->i} V_gross_k
        redep_single = evaluate_sputter_redeposition(
            gross, vf, 1.0, density_kg_m3=rho, multi_bounce=False
        )
        assert np.allclose(res.net_erosion_m_s, redep_single.net_erosion_m_s, rtol=1e-14)


def test_narrow_cft_channel_realistic_lifetime_extension():
    # Narrow CFT channel (R=2.5 mm, L=20 mm) with exit-cusp erosion peak at z in [16, 20] mm
    z = np.linspace(0.0, 20.0e-3, 41)
    r = np.full_like(z, 2.5e-3)
    vf = compute_cylindrical_view_factors(z, r)
    z_mid = vf.segment_z_mid_m
    # Erosion strongly localized near exit lip (last ~3 mm), where ~55% escapes directly out exit
    gross = np.where(z_mid >= 17.0e-3, 1.0e-9 * ((z_mid - 17.0e-3) / 3.0e-3) ** 2, 0.0)
    res = evaluate_sputter_redeposition(gross, vf, sticking_coefficient=0.75)

    peak_gross = float(np.max(res.gross_erosion_m_s))
    peak_net = float(np.max(res.net_erosion_m_s))
    lifetime_ext = (peak_gross / peak_net) - 1.0
    # Narrow CFT channels typically see ~15-45% net lifetime extension at the exit erosion peak
    assert 0.15 <= lifetime_ext <= 0.45
    # Upstream non-eroding segments receive positive redeposition (net_erosion < 0)
    assert np.all(res.net_erosion_m_s[z_mid < 17.0e-3] < 0.0)


# -- 4. Surface roughness evolution & modulated SEE / sputtering --------------------------------


def test_roughness_evolution_monotonic_and_semigroup_exact():
    ra0 = 0.2e-6
    mat = WALL_SURFACE_MATERIALS["BN"]
    fluences = np.array([0.0, 1.0e22, 3.0e22, 1.0e23, 1.0e24])
    ra_seq = evolve_surface_roughness(ra0, fluences, material=mat)
    assert isinstance(ra_seq, np.ndarray)
    assert ra_seq[0] == pytest.approx(ra0)
    assert np.all(np.diff(ra_seq) > 0.0)
    assert ra_seq[-1] == pytest.approx(mat.saturated_roughness_m, rel=1e-6)

    # Exact exponential semigroup property: two half-steps == one full step
    ra_half = evolve_surface_roughness(ra0, 2.5e22, material=mat)
    ra_two = evolve_surface_roughness(ra_half, 2.5e22, material=mat)
    ra_one = evolve_surface_roughness(ra0, 5.0e22, material=mat)
    assert ra_two == pytest.approx(ra_one, rel=1e-14)


def test_roughness_see_suppression_bounds_monotonicity_and_smooth_limit():
    for mat_name in ("Al2O3", "BN", "Graphite"):
        # Smooth surface: exact identity f_see(0) == 1.0
        assert roughness_see_suppression(0.0, material=mat_name) == 1.0

        # Strictly monotonically decreasing with roughness and bounded strictly in (0.55, 1.0]
        ra_grid = np.array([0.0, 0.1e-6, 0.5e-6, 1.5e-6, 3.0e-6, 10.0e-6, 1.0e-2, 1.0])
        f_vals = roughness_see_suppression(ra_grid, material=mat_name)
        assert isinstance(f_vals, np.ndarray)
        assert f_vals[0] == 1.0
        assert np.all(np.diff(f_vals) < 0.0)
        assert np.all((f_vals > 0.55) & (f_vals <= 1.0))

    # Smooth limit recovers clean-wall Furman-Pivi / Vaughan SEEConfig yield identically
    energies = np.linspace(1.0, 800.0, 80)
    angles = np.linspace(0.0, 1.2, 80)
    for mat_name in ("BN", "Al2O3"):
        see_cfg = SEEConfig(material=mat_name)
        clean = see_cfg.yield_at(energies, angles)
        smooth_mod = modulated_see_yield(energies, angles, 0.0, material=mat_name, see_config=see_cfg)
        assert np.allclose(smooth_mod, clean, rtol=1e-15, atol=1e-15)
        rough_mod = modulated_see_yield(energies, angles, 2.0e-6, material=mat_name)
        assert np.all(rough_mod <= clean)
        assert np.all(rough_mod[clean > 0.0] < clean[clean > 0.0])


def test_roughness_sputter_moderation_smooth_limit_and_grazing_suppression():
    angles = np.radians(np.linspace(0.0, 85.0, 18))
    for mat_name in ("Al2O3", "BN", "Graphite"):
        # Smooth limit: f_sput(0, theta) == 1.0 identically for all incidence angles
        f_smooth = roughness_sputter_moderation(0.0, angles, material=mat_name)
        assert np.all(f_smooth == 1.0)

        # Rough wall: stronger suppression at oblique/grazing angles than at normal incidence
        f_rough = roughness_sputter_moderation(2.0e-6, angles, material=mat_name)
        assert np.all((f_rough > 0.0) & (f_rough < 1.0))
        assert np.all(np.diff(f_rough) < 0.0)

        # Monotonic decrease with roughness at fixed oblique angle (65 deg)
        ra_grid = np.linspace(0.0, 5.0e-6, 15)
        f_vs_ra = roughness_sputter_moderation(ra_grid, math.radians(65.0), material=mat_name)
        assert np.all(np.diff(f_vs_ra) < 0.0)

    # Smooth modulated sputter yield matches clean Yamamura yield identically
    cos_t = np.cos(np.radians([0.0, 30.0, 65.0, 80.0]))
    clean_y = sputter_yield_m3_per_ion(300.0, cos_t, "Al2O3")
    mod_smooth = modulated_sputter_yield_m3_per_ion(300.0, cos_t, 0.0, material="Al2O3")
    assert np.allclose(mod_smooth, clean_y, rtol=1e-15)


# -- 5. Wall thermal solver energy balance & neutral accommodation ------------------------------


@pytest.mark.parametrize(
    ("anode_bc", "exit_bc", "temp_dep_k"),
    [
        ("dirichlet", "adiabatic", True),
        ("dirichlet", "radiative", True),
        ("robin", "adiabatic", True),
        ("robin", "dirichlet", False),
        ("adiabatic", "adiabatic", True),
    ],
)
def test_wall_thermal_steady_energy_balance(anode_bc, exit_bc, temp_dep_k):
    z = np.linspace(0.0, 20.0e-3, 25)
    r = np.where(z <= 12.0e-3, 2.5e-3, 2.5e-3 + (1.0e-3 / 8.0e-3) * (z - 12.0e-3))
    z_mid = 0.5 * (z[:-1] + z[1:])
    # Realistic CFT wall heat load (~15-35 kW/m^2 peaked near exit cusp)
    q_plasma = 1.2e4 + 2.5e4 * np.exp(-(((z_mid - 16.0e-3) / 4.0e-3) ** 2))

    sol = solve_wall_temperature_steady(
        z,
        r,
        q_plasma,
        material="Al2O3",
        wall_thickness_m=1.0e-3,
        ambient_temp_k=300.0,
        anode_bc=anode_bc,
        anode_temp_k=450.0,
        exit_bc=exit_bc,
        exit_temp_k=500.0,
        use_temperature_dependent_k=temp_dep_k,
    )
    assert sol.converged
    # Exact energy conservation: integral(q_plasma dA) == integral(q_rad dA) + q_cond_ends to < 1e-10
    lhs = float(np.sum(sol.q_plasma_w_m2 * sol.wall_area_m2))
    rhs = float(np.sum(sol.q_rad_w_m2 * sol.wall_area_m2)) + sol.q_cond_ends_w
    assert abs(lhs - rhs) < 1.0e-10
    assert sol.energy_balance_residual_w < 1.0e-10
    assert sol.stored_power_w == 0.0
    # Operating ceramic wall temperatures in realistic 300-1100 K window
    assert np.all((sol.wall_temp_k >= 300.0) & (sol.wall_temp_k <= 1100.0))


def test_wall_thermal_analytic_radiative_limit_and_transient_convergence():
    z = np.linspace(0.0, 20.0e-3, 17)
    r = np.full_like(z, 3.0e-3)
    q_uniform = 2.0e4
    mat = WALL_SURFACE_MATERIALS["BN"]
    sol_rad = solve_wall_temperature_steady(
        z,
        r,
        q_uniform,
        material=mat,
        ambient_temp_k=300.0,
        anode_bc="adiabatic",
        exit_bc="adiabatic",
        use_outer_radiation_area=False,
    )
    t_exact = (300.0**4 + q_uniform / (mat.emissivity * STEFAN_BOLTZMANN_W_M2_K4)) ** 0.25
    assert np.allclose(sol_rad.wall_temp_k, t_exact, rtol=1e-12)
    assert sol_rad.q_cond_ends_w == 0.0

    # Transient Backward-Euler exact energy conservation & convergence to steady state
    q_prof = np.linspace(1.0e4, 3.0e4, 16)
    steady = solve_wall_temperature_steady(z, r, q_prof, material="Al2O3")
    t_cur = np.full(16, 450.0)
    for _ in range(40):
        step_sol = step_wall_temperature_transient(
            z, r, t_cur, q_prof, dt_s=30.0, material="Al2O3"
        )
        assert step_sol.energy_balance_residual_w < 1.0e-10
        t_cur = step_sol.wall_temp_k
    assert np.allclose(t_cur, steady.wall_temp_k, rtol=1e-5)


def test_plasma_heat_flux_and_neutral_accommodation_bounds():
    # Higher SEE raises floating-wall electron flux and plasma heat deposition
    h_low_see = compute_plasma_wall_heat_flux(
        ion_flux_m2_s=2.0e21,
        ion_impact_energy_ev=60.0,
        electron_temperature_ev=12.0,
        see_yield_eff=0.45,
    )
    h_high_see = compute_plasma_wall_heat_flux(
        ion_flux_m2_s=2.0e21,
        ion_impact_energy_ev=60.0,
        electron_temperature_ev=12.0,
        see_yield_eff=0.80,
    )
    assert float(h_high_see["q_plasma_w_m2"]) > float(h_low_see["q_plasma_w_m2"]) > 0.0
    assert float(h_high_see["q_see_cooling_w_m2"]) > float(h_low_see["q_see_cooling_w_m2"]) > 0.0

    # Neutral Knudsen accommodation bounds & monotonicity
    temps = np.array([200.0, 300.0, 500.0, 750.0, 1000.0, 1500.0])
    for mat_name in ("Al2O3", "BN", "Graphite"):
        mat = WALL_SURFACE_MATERIALS[mat_name]
        alpha = knudsen_accommodation_coefficient(temps, material=mat)
        assert isinstance(alpha, np.ndarray)
        assert np.all((alpha > mat.accommodation_asymptote) & (alpha < 1.0))
        assert np.all(np.diff(alpha) < 0.0)

        t_in = 350.0
        t_ref = reflected_neutral_temperature_k(temps, t_in, material=mat)
        lo = np.minimum(temps, t_in)
        hi = np.maximum(temps, t_in)
        assert np.all((t_ref >= lo) & (t_ref <= hi))
        # Exact identity when T_in == T_w
        assert reflected_neutral_temperature_k(700.0, 700.0, material=mat) == pytest.approx(700.0)


# -- 6. Coupled WallSurfaceEvolution engine & multi-hour lifetime extrapolation -----------------


def test_coupled_wall_surface_evolution_engine_and_lifetime_extrapolation():
    geom = ChannelGeometry(
        bore_radius_m=2.0e-3,
        z_min_m=0.0,
        z_max_m=20.0e-3,
        cone_start_z_m=12.0e-3,
        exit_radius_m=3.2e-3,
    )
    cfg = WallSurfaceConfig(
        material="Al2O3",
        wall_thickness_m=1.0e-3,
        initial_roughness_m=0.2e-6,
        anode_bc="dirichlet",
        anode_temp_k=450.0,
        exit_bc="adiabatic",
    )
    engine = WallSurfaceEvolution.from_channel_geometry(geom, nz=20, config=cfg)
    z_mid = engine.view_factors.segment_z_mid_m

    # Realistic CFT wall ion flux & impact energy profiles peaking near exit cusp
    ion_flux = 1.0e20 + 4.0e20 * np.exp(-(((z_mid - 16.5e-3) / 3.0e-3) ** 2))
    ion_energy_ev = 30.0 + 180.0 * np.exp(-(((z_mid - 17.5e-3) / 3.0e-3) ** 2))
    te_ev = 6.0 + 12.0 * np.exp(-(((z_mid - 16.0e-3) / 4.0e-3) ** 2))
    theta_rad = np.full(20, math.radians(45.0))

    # Multi-hour extrapolation should not mutate engine state
    ext = engine.extrapolate_lifetime(
        ion_flux_m2_s=ion_flux,
        ion_impact_energy_ev=ion_energy_ev,
        incidence_angle_rad=theta_rad,
        electron_temperature_ev=te_ev,
        horizon_hr=500.0,
        n_substeps=10,
    )
    assert engine.elapsed_time_s == 0.0
    assert np.all(engine.roughness_m == pytest.approx(0.2e-6))

    assert ext["peak_gross_erosion_mm_khr"] > 0.0
    assert ext["peak_net_erosion_mm_khr"] < ext["peak_gross_erosion_mm_khr"]
    assert ext["net_lifetime_hr"] > ext["gross_lifetime_hr"] > 0.0
    assert ext["lifetime_extension_fraction"] > 0.15
    assert 0.0 < ext["redeposition_fraction"] < 1.0
    assert ext["mass_balance_error"] < 1.0e-12
    assert ext["thermal_energy_balance_residual_w"] < 1.0e-10
    assert np.all((ext["see_suppression_profile"] > 0.55) & (ext["see_suppression_profile"] < 1.0))
    assert np.all((ext["wall_temp_k"] >= 350.0) & (ext["wall_temp_k"] <= 1100.0))
    assert np.all(ext["reflected_neutral_temp_k"] > cfg.neutral_inlet_temp_k)

    # Stateful step check + diagnostics snapshot
    step_out = engine.step(
        3600.0,
        ion_flux_m2_s=ion_flux,
        ion_impact_energy_ev=ion_energy_ev,
        incidence_angle_rad=theta_rad,
        electron_temperature_ev=te_ev,
        steady_thermal=False,
    )
    assert engine.elapsed_time_s == pytest.approx(3600.0)
    assert np.all(engine.roughness_m > cfg.effective_initial_roughness_m)
    assert step_out["mass_balance_error"] < 1.0e-12
    assert step_out["thermal_energy_balance_residual_w"] < 1.0e-10
    diag = engine.diagnostics()
    assert diag["view_factors"]["max_conservation_error"] < 1.0e-12
    assert diag["last_redeposition"]["mass_balance_error"] < 1.0e-12
    assert diag["last_thermal"]["energy_balance_residual_w"] < 1.0e-10
