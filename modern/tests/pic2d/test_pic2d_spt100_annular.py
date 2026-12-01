"""Verification suite for Benchmark H2: SPT-100 Annular Hall Thruster (CPU + CUDA).

Covers:
  1. Backward compatibility: ``inner_bore_radius_m == 0.0`` leaves cylindrical CFT
     ``ChannelGeometry.to_dict()``, ``MeshMasks``, and ``PIC2DConfig`` bit-identical.
  2. Annular geometry & ``MeshMasks`` invariants: annular ``plasma_cell``, inner+outer
     BN ``dielectric_cell``, inner+outer ``wall_node``, inner+outer ``backing_node``,
     annular ``anode_node``, plume-only ``axis_node``, and exact ``plasma_volume_m3``.
  3. Analytical annular coaxial two-liner Poisson benchmark: verifies ``direct``, ``pcg``,
     ``device-mg``, and ``dense_reference_solve`` agree to ``< 1e-10``, discrete Gauss
     law closes across anode + exit + inner & outer backing electrodes to ``< 1e-12``,
     and inner/outer logarithmic dielectric potential converges at 2nd order.
  4. Divergence-free SPT-100 magnetic field map: Stokes flux balance ``< 1e-14``,
     2nd-order FD ``div(B)`` convergence, ``B_r(0, z) == 0``, ``B_r(R_mid, z_exit) == 20 mT``,
     ``B_z(R_mid, z) == 0``, and ``1/r`` radial intensification across the channel.
  5. Published experimental SPT-100 LIF & global performance reference dataset helpers.
  6. CPU annular particle confinement, inner/outer wall charging, and neutral feed
     normalization (closing ground-neutral atom conservation to roundoff).
  7. CUDA full-stack SPT-100 verification on NVIDIA Warp: strict particle confinement,
     simultaneous inner + outer BN wall charging, zero NaN/overflow, Gauss law closure
     ``< 1e-12``, ``0`` post-warmup CUDA graph recaptures, and CLI JSON/MD/NPZ export.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from cft_revival.pic2d.annular_hall import (
    DEFAULT_SPT100_SPEC,
    SPT100_EXPERIMENTAL_REF,
    SPT100_LIF_VIZ_KM_S,
    SPT100_LIF_Z_MM,
    build_spt100_geometry,
    build_spt100_grid,
    build_spt100_magnetic_field_map,
    build_spt100_pic_config,
    compare_global_performance,
    compare_lif_axial_profile,
    extract_spt100_2d_diagnostics,
    load_spt100_cross_sections,
    normalize_annular_neutral_feed,
    spt100_magnetic_flux_and_field,
    verify_divergence_free,
)
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    EPSILON_0_F_PER_M,
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    Grid2D,
    PIC2DValidationError,
    PoissonConfig2D,
)
from cft_revival.pic2d.poisson import (
    Poisson2D,
    apply_operator,
    dense_reference_solve,
    induced_backing_charge_c,
    induced_electrode_charge_c,
)
from cft_revival.pic2d.simulation import PIC2DConfig, Simulation


def _warp_cuda_available() -> bool:
    try:
        import warp as wp

        wp.init()
        return bool(wp.is_cuda_available())
    except (ImportError, RuntimeError, OSError):
        return False


# ---------------------------------------------------------------------------
# 1. Backward Compatibility & Validation
# ---------------------------------------------------------------------------

def test_cylindrical_geometry_default_is_bit_identical() -> None:
    geom_default = ChannelGeometry(
        bore_radius_m=2.0e-3,
        z_min_m=0.0,
        z_max_m=24.0e-3,
        cone_start_z_m=18.0e-3,
        exit_radius_m=3.0e-3,
        plume_radius_m=6.0e-3,
        plume_length_m=12.0e-3,
        body_dielectric_radius_m=4.0e-3,
    )
    geom_zero = ChannelGeometry(
        bore_radius_m=2.0e-3,
        z_min_m=0.0,
        z_max_m=24.0e-3,
        cone_start_z_m=18.0e-3,
        exit_radius_m=3.0e-3,
        plume_radius_m=6.0e-3,
        plume_length_m=12.0e-3,
        body_dielectric_radius_m=4.0e-3,
        inner_bore_radius_m=0.0,
        inner_dielectric_radius_m=0.0,
    )
    assert not geom_default.is_annular
    assert geom_default.to_dict() == geom_zero.to_dict()
    assert "inner_bore_radius_m" not in geom_default.to_dict()
    assert "inner_dielectric_radius_m" not in geom_default.to_dict()

    grid_a = Grid2D(geom_default, radial_cells=12, axial_cells=36)
    grid_b = Grid2D(geom_zero, radial_cells=12, axial_cells=36)
    diel = DielectricWallConfig(enabled=True, relative_permittivity=9.8)
    m_a = build_mesh_masks(grid_a, dielectric=diel)
    m_b = build_mesh_masks(grid_b, dielectric=diel)
    assert m_a.to_dict() == m_b.to_dict()
    assert "annular" not in m_a.to_dict()
    assert np.array_equal(m_a.plasma_cell, m_b.plasma_cell)
    assert np.array_equal(m_a.dielectric_cell, m_b.dielectric_cell)
    assert np.array_equal(m_a.backing_node, m_b.backing_node)
    assert np.array_equal(m_a.cond_r, m_b.cond_r)
    assert np.array_equal(m_a.cond_z, m_b.cond_z)


def test_annular_geometry_validation_rejections() -> None:
    # inner_bore_radius_m >= bore_radius_m
    with pytest.raises(PIC2DValidationError):
        ChannelGeometry(0.050, 0.0, 0.025, 0.025, 0.050, inner_bore_radius_m=0.050)
    # inner_dielectric_radius_m > inner_bore_radius_m
    with pytest.raises(PIC2DValidationError):
        ChannelGeometry(0.050, 0.0, 0.025, 0.025, 0.050, inner_bore_radius_m=0.035, inner_dielectric_radius_m=0.040)
    # inner_dielectric_radius_m > 0 without inner_bore_radius_m
    with pytest.raises(PIC2DValidationError):
        ChannelGeometry(0.050, 0.0, 0.025, 0.025, 0.050, inner_bore_radius_m=0.0, inner_dielectric_radius_m=0.010)
    # Grid where inner_bore_radius_m is not on a radial grid line (dr = 2 mm, 35 mm / 2 mm = 17.5)
    geom = build_spt100_geometry()
    with pytest.raises(PIC2DValidationError):
        Grid2D(geom, radial_cells=30, axial_cells=25)


# ---------------------------------------------------------------------------
# 2. Annular MeshMasks Topology & Exact Volume
# ---------------------------------------------------------------------------

def test_spt100_annular_mesh_masks_topology_and_exact_volume() -> None:
    spec = DEFAULT_SPT100_SPEC
    grid = build_spt100_grid(spec, grid_scale=1.0)  # 60 x 50, dr = dz = 1 mm
    diel = DielectricWallConfig(enabled=True, relative_permittivity=spec.bn_relative_permittivity, backing_potential_v=0.0)
    masks = build_mesh_masks(grid, dielectric=diel)

    assert grid.geometry.is_annular
    assert grid.cell_shape == (60, 50)
    assert masks.has_plume and masks.has_dielectric

    # Channel columns: j in [0, 25); plasma cells strictly i in [35, 50)
    assert not masks.plasma_cell[:35, :25].any()
    assert masks.plasma_cell[35:50, :25].all()
    assert not masks.plasma_cell[50:, :25].any()

    # Plume columns: j in [25, 50); plasma extends down to axis i = 0 up to i = 59
    assert masks.plasma_cell[:, 25:].all()

    # Inner BN ceramic: i in [30, 35), outer BN ceramic: i in [50, 55), both for j < 25
    assert not masks.dielectric_cell[:30, :25].any()
    assert masks.dielectric_cell[30:35, :25].all()
    assert not masks.dielectric_cell[35:50, :25].any()
    assert masks.dielectric_cell[50:55, :25].all()
    assert not masks.dielectric_cell[55:, :25].any()
    assert not masks.dielectric_cell[:, 25:].any()

    # Grounded magnetic pole backing along r = 30 mm (i = 30) and r = 55 mm (i = 55), j = 0..25
    assert masks.backing_node[30, :26].all()
    assert masks.backing_node[55, :26].all()
    assert not masks.backing_node[35, :].any()
    assert not masks.backing_node[50, :].any()

    # Annular anode at j = 0 covers strictly i in [35, 50]
    assert not masks.anode_node[:35, 0].any()
    assert masks.anode_node[35:51, 0].all()
    assert not masks.anode_node[51:, 0].any()

    # Wall nodes include both inner (i=35) and outer (i=50) ceramic walls for 1 <= j <= 25
    assert masks.wall_node[35, 1:26].all()
    assert masks.wall_node[50, 1:26].all()
    # Front-face BN dielectric rings (i=31..34 and i=51..54 at j=25) are wall_nodes
    assert masks.wall_node[31:35, 25].all()
    assert masks.wall_node[51:55, 25].all()
    # Grounded center pole iron face (i=0..29 at j=25) and outer pole face (i=56..59 at j=25) are body_conductor_node
    assert masks.body_conductor_node[:30, 25].all()
    assert masks.body_conductor_node[56:60, 25].all()

    # Axis nodes exist ONLY in the plume (j >= 25), NOT inside the solid center pole (j < 25)
    assert not masks.axis_node[0, :25].any()
    assert masks.axis_node[0, 25:].all()

    # Exact channel and total plasma volumes to machine precision
    expected_ch_vol = math.pi * (spec.outer_bore_radius_m**2 - spec.inner_bore_radius_m**2) * spec.channel_length_m
    expected_plume_vol = math.pi * (spec.plume_radius_m**2) * spec.plume_length_m
    assert masks.channel_volume_m3 == pytest.approx(expected_ch_vol, rel=1e-13)
    assert masks.plasma_volume_m3 == pytest.approx(expected_ch_vol + expected_plume_vol, rel=1e-13)
    assert float(masks.shape_volume_m3.sum()) == pytest.approx(masks.plasma_volume_m3, rel=1e-13)
    assert float(masks.geometric_volume_m3.sum()) == pytest.approx(masks.plasma_volume_m3, rel=1e-13)


# ---------------------------------------------------------------------------
# 3. Annular Coaxial Two-Liner Analytical Poisson & Solver Parity
# ---------------------------------------------------------------------------

def test_annular_two_liner_poisson_solvers_gauss_law_and_analytical_capacitance() -> None:
    """Long annular channel with inner & outer BN liners (eps_r = 4.5) and grounded poles.

    Applying uniform surface charges sigma_in on r = R_in and sigma_out on r = R_out such
    that both walls sit at the same potential V_w gives E_r = 0 inside the annular plasma
    [R_in, R_out], and exact logarithmic profiles inside both inner and outer BN liners:
      * inner liner r in [R_bi, R_in]:  phi(r) = V_w * ln(r / R_bi) / ln(R_in / R_bi)
      * outer liner r in [R_out, R_bo]: phi(r) = V_w * ln(R_bo / r) / ln(R_bo / R_out)
    """

    r_bi, r_in, r_out, r_bo = 0.030, 0.035, 0.050, 0.055
    length = 0.150  # long enough (L >> h) so z = L/2 matches 1D radial coaxial exact solution
    eps_r = 4.5
    v_wall = 120.0

    # Surface charges producing exact V_w on both inner and outer liners with E_r = 0 in vacuum gap
    sigma_in = eps_r * EPSILON_0_F_PER_M * v_wall / (r_in * math.log(r_in / r_bi))
    sigma_out = eps_r * EPSILON_0_F_PER_M * v_wall / (r_out * math.log(r_bo / r_out))

    geom = ChannelGeometry(
        bore_radius_m=r_out,
        z_min_m=0.0,
        z_max_m=length,
        cone_start_z_m=length,
        exit_radius_m=r_out,
        plume_radius_m=0.060,
        plume_length_m=0.010,
        body_dielectric_radius_m=r_bo,
        inner_bore_radius_m=r_in,
        inner_dielectric_radius_m=r_bi,
    )
    diel = DielectricWallConfig(enabled=True, relative_permittivity=eps_r, backing_potential_v=0.0)
    pots = BoundaryPotentials(anode_v=0.0, exit_v=0.0)

    errors_in = []
    errors_out = []
    for scale in (1, 2):
        # dr = 2.5 mm / scale, dz = 5.0 mm / scale
        grid = Grid2D(geom, radial_cells=24 * scale, axial_cells=32 * scale)
        masks = build_mesh_masks(grid, dielectric=diel)
        i_in = round(r_in / grid.dr_m)
        i_out = round(r_out / grid.dr_m)
        j_exit = round(length / grid.dz_m)
        j_mid = j_exit // 2

        q = np.zeros(grid.node_shape, dtype=np.float64)
        q[i_in, 1:j_exit] = sigma_in * 2.0 * math.pi * r_in * grid.dz_m
        q[i_out, 1:j_exit] = sigma_out * 2.0 * math.pi * r_out * grid.dz_m

        res_direct = Poisson2D(masks, PoissonConfig2D(method="direct", relative_tolerance=1e-12)).solve(q, pots)
        res_pcg = Poisson2D(masks, PoissonConfig2D(method="pcg", relative_tolerance=1e-12)).solve(q, pots)
        res_mg = Poisson2D(
            masks, PoissonConfig2D(method="device-mg", mg_cycles=32, relative_tolerance=1e-11)
        ).solve(q, pots)

        np.testing.assert_allclose(res_direct.phi_v, res_pcg.phi_v, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(res_direct.phi_v, res_mg.phi_v, rtol=1e-9, atol=1e-8)
        if scale == 1:
            phi_dense = dense_reference_solve(masks, q, pots)
            np.testing.assert_allclose(res_direct.phi_v, phi_dense, rtol=1e-11, atol=1e-11)

        # Exact discrete Gauss law across ALL Dirichlet boundaries (anode + exit + inner & outer backing)
        q_anode, q_exit = induced_electrode_charge_c(masks, res_direct.phi_v)
        q_back = induced_backing_charge_c(masks, res_direct.phi_v)
        q_unk = float(q[masks.unknown_node].sum())
        assert abs(q_unk + q_anode + q_exit + q_back) <= 1e-12 * abs(q_unk)

        # Grounded inner & outer backing nodes remain exactly 0.0 V
        assert np.all(res_direct.phi_v[masks.backing_node] == 0.0)

        err_in = abs(float(res_direct.phi_v[i_in, j_mid]) - v_wall) / v_wall
        err_out = abs(float(res_direct.phi_v[i_out, j_mid]) - v_wall) / v_wall
        errors_in.append(err_in)
        errors_out.append(err_out)

    assert errors_in[0] < 0.01 and errors_out[0] < 0.01
    assert errors_in[1] < errors_in[0] * 0.45
    assert errors_out[1] < errors_out[0] * 0.45


# ---------------------------------------------------------------------------
# 4. Divergence-Free SPT-100 Magnetic Field Map
# ---------------------------------------------------------------------------

def test_spt100_magnetic_field_divergence_free_and_lens_profile() -> None:
    spec = DEFAULT_SPT100_SPEC
    fd_errs = []
    for scale in (1.0, 2.0):
        grid = build_spt100_grid(spec, grid_scale=scale)
        fmap, psi = build_spt100_magnetic_field_map(grid, spec)
        info = verify_divergence_free(grid, psi, fmap.b_r_t, fmap.b_z_t)

        # Exact Stokes flux conservation from psi
        assert info["max_stokes_flux_rel"] < 1.0e-14
        fd_errs.append(info["max_fd_div_b_t_per_m"])

        # Axis regularity: B_r(0, z) == 0 identically
        assert np.all(fmap.b_r_t[0, :] == 0.0)

    # Second-order convergence of discrete cell-centred FD div(B)
    assert fd_errs[1] < fd_errs[0] * 0.30

    # Exact centerline lens values
    r_eval = np.array([0.0, spec.inner_bore_radius_m, spec.midline_radius_m, spec.outer_bore_radius_m])
    _, br_exit, bz_exit = spt100_magnetic_flux_and_field(r_eval, np.full_like(r_eval, spec.channel_length_m), spec)
    assert br_exit[0] == 0.0
    assert br_exit[2] == pytest.approx(0.020, rel=1e-12)
    assert abs(bz_exit[2]) < 1e-15
    # Classic 1/r radial intensification toward inner pole
    assert br_exit[1] > br_exit[2] > br_exit[3]
    assert br_exit[1] / br_exit[3] == pytest.approx(spec.outer_bore_radius_m / spec.inner_bore_radius_m, rel=0.02)
    # Concave magnetic lens: B_z > 0 toward inner pole, B_z < 0 toward outer pole
    assert bz_exit[1] > 0.0 and bz_exit[3] < 0.0

    # Anode and downstream plume decay (~2 mT at z = 0 and z = 45 mm)
    z_axial = np.array([0.0, spec.channel_length_m, 0.045])
    _, br_ax, bz_ax = spt100_magnetic_flux_and_field(np.full_like(z_axial, spec.midline_radius_m), z_axial, spec)
    assert br_ax[0] == pytest.approx(0.002, rel=0.05)
    assert br_ax[1] == pytest.approx(0.020, rel=1e-12)
    assert br_ax[2] == pytest.approx(0.002, rel=0.05)
    assert np.all(np.abs(bz_ax) < 1e-15)


# ---------------------------------------------------------------------------
# 5. Experimental LIF & Global Performance Reference Helpers
# ---------------------------------------------------------------------------

def test_spt100_experimental_reference_and_comparison_helpers() -> None:
    ref = SPT100_EXPERIMENTAL_REF
    assert ref["operating_point"]["discharge_voltage_v"] == pytest.approx(300.0)
    assert ref["operating_point"]["anode_mass_flow_mg_s"] == pytest.approx(5.0)
    assert ref["global_performance"]["thrust_mn"] == pytest.approx(83.0)
    assert ref["global_performance"]["discharge_current_a"] == pytest.approx(4.50)
    assert ref["global_performance"]["anode_isp_s"] == pytest.approx(1600.0)

    # Exact self-comparison gives zero RMSE
    cmp_self = compare_lif_axial_profile(SPT100_LIF_Z_MM, SPT100_LIF_VIZ_KM_S)
    assert cmp_self["rmse_km_s"] == pytest.approx(0.0, abs=1e-12)
    assert cmp_self["exit_plane_v_iz_km_s"] == pytest.approx(11.8)
    assert cmp_self["plume_v_iz_km_s"] == pytest.approx(17.2)

    g_cmp = compare_global_performance(thrust_mn=83.0, discharge_current_a=4.50)
    assert 1600.0 <= g_cmp["sim_anode_isp_s"] <= 1720.0
    assert 0.45 <= g_cmp["sim_anode_efficiency"] <= 0.55


# ---------------------------------------------------------------------------
# 6. CPU Annular Simulation, Neutral Feed Normalization & Wall Charging
# ---------------------------------------------------------------------------

def test_spt100_cpu_annular_confinement_wall_charging_and_neutral_ledger() -> None:
    cfg, fmap, psi = build_spt100_pic_config(
        grid_scale=0.4,  # 24 x 20 mesh (2.5 mm) for fast deterministic CPU verification
        dt_s=20.0e-12,
        target_pairs=1500,
        series_interval_steps=20,
        device_sync_steps=20,
        neutral_substep_steps=10,
        use_exact_ecsim=False,
        shape_order=1,
        enable_see=True,
        enable_local_ecdi=True,
        enable_sputtering=False,
    )
    xs_e = load_spt100_cross_sections()
    sim = Simulation(cfg, fmap, cross_sections=xs_e, backend="cpu")
    orig_sum = normalize_annular_neutral_feed(sim)
    assert orig_sum == pytest.approx(0.51, rel=1e-12)

    state = sim.run(40)
    assert np.isfinite(state.phi_v).all()
    assert state.electrons.count > 0 and state.ions.count > 0

    # Strict particle confinement inside annular plasma_cell
    grid = cfg.grid
    for p in (state.electrons, state.ions):
        i = np.clip(np.floor(p.r_m / grid.dr_m).astype(np.int64), 0, grid.radial_cells - 1)
        j = np.clip(np.floor((p.z_m - grid.geometry.z_min_m) / grid.dz_m).astype(np.int64), 0, grid.axial_cells - 1)
        assert sim.masks.plasma_cell[i, j].all()
        in_ch = p.z_m < (DEFAULT_SPT100_SPEC.channel_length_m - 1e-9)
        assert np.all(p.r_m[in_ch] >= DEFAULT_SPT100_SPEC.inner_bore_radius_m - 1e-9)

    # Neutral atom conservation closes cleanly after feed_share renormalization
    rec = sim.series[-1]
    assert rec.neutral is not None
    assert abs(rec.neutral["interval_ledger_residual_atoms"]) < 1e-9 * max(rec.neutral["atoms_ground"], 1.0)

    # Both inner and outer BN walls collect surface charge
    diag = extract_spt100_2d_diagnostics(sim.masks, state, fmap, psi, macro_weight=cfg.macro_weight)
    assert diag["walls"]["inner_wall_nonzero_nodes"] > 0
    assert diag["walls"]["outer_wall_nonzero_nodes"] > 0

    # Grounded backing nodes stay strictly 0.0 V
    assert np.all(state.phi_v[sim.masks.backing_node] == 0.0)


# ---------------------------------------------------------------------------
# 7. CUDA Full-Stack SPT-100 Verification & CLI Export
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA Warp unavailable")
def test_spt100_cuda_full_stack_confinement_walls_gauss_and_zero_recaptures() -> None:
    cfg, fmap, psi = build_spt100_pic_config(
        grid_scale=1.0,  # 60 x 50 (1.0 mm)
        dt_s=20.0e-12,
        target_pairs=12_000,
        series_interval_steps=100,
        device_sync_steps=50,
        use_exact_ecsim=True,
        shape_order=2,
        enable_spatial_neutrals=True,
        enable_see=True,
        enable_local_ecdi=True,
        enable_sputtering=True,
    )
    xs_e = load_spt100_cross_sections()
    sim = Simulation(cfg, fmap, cross_sections=xs_e, backend="warp-cuda", step_graph=True)
    orig_sum = normalize_annular_neutral_feed(sim)
    assert orig_sum == pytest.approx(0.51, rel=1e-12)

    # Warmup (includes initial buffer sizing and CUDA graph capture)
    sim.run(400)
    captures_warmup = int(sim.backend.graph_captures)
    assert captures_warmup > 0

    # Post-warmup measured steps: verify zero graph recaptures
    state = sim.run(400)
    captures_final = int(sim.backend.graph_captures)
    assert captures_final == captures_warmup, f"unexpected post-warmup graph recaptures: {captures_warmup} -> {captures_final}"

    # Finite fields and live plasma
    assert np.isfinite(state.phi_v).all()
    assert state.electrons.count > 1000 and state.ions.count > 1000

    # Strict annular plasma confinement
    grid = cfg.grid
    for p in (state.electrons, state.ions):
        i = np.clip(np.floor(p.r_m / grid.dr_m).astype(np.int64), 0, grid.radial_cells - 1)
        j = np.clip(np.floor((p.z_m - grid.geometry.z_min_m) / grid.dz_m).astype(np.int64), 0, grid.axial_cells - 1)
        assert sim.masks.plasma_cell[i, j].all()
        in_ch = p.z_m < (DEFAULT_SPT100_SPEC.channel_length_m - 1e-9)
        assert np.all(p.r_m[in_ch] >= DEFAULT_SPT100_SPEC.inner_bore_radius_m - 1e-9)

    # Both inner (r=35mm) and outer (r=50mm) BN dielectric walls charge self-consistently
    diag = extract_spt100_2d_diagnostics(sim.masks, state, fmap, psi, macro_weight=cfg.macro_weight)
    assert diag["walls"]["inner_wall_nonzero_nodes"] >= 10
    assert diag["walls"]["outer_wall_nonzero_nodes"] >= 10
    assert abs(diag["walls"]["inner_wall_total_charge_c"]) > 0.0
    assert abs(diag["walls"]["outer_wall_total_charge_c"]) > 0.0

    # Exact Dirichlet boundaries & discrete Gauss law (< 1e-12)
    assert np.all(state.phi_v[sim.masks.backing_node] == 0.0)
    assert np.allclose(state.phi_v[sim.masks.anode_node], 300.0, rtol=0.0, atol=1e-12)
    assert np.all(state.phi_v[sim.masks.exit_node] == 0.0)
    q_a, q_e = induced_electrode_charge_c(sim.masks, state.phi_v)
    q_b = induced_backing_charge_c(sim.masks, state.phi_v)
    q_u = float(apply_operator(sim.masks, state.phi_v)[sim.masks.unknown_node].sum())
    assert abs(q_u + q_a + q_e + q_b) <= 1e-12 * max(abs(q_a), abs(q_e), abs(q_b), abs(q_u))

    # Neutral atom conservation (< 1e-10 relative)
    rec = sim.series[-1]
    assert rec.neutral is not None
    assert abs(rec.neutral["interval_ledger_residual_atoms"]) < 1e-10 * max(rec.neutral["atoms_ground"], 1.0)


@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA Warp unavailable")
def test_bench_paper_spt100_cli_exports_json_md_and_snapshot(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import bench_paper_spt100 as cli

    out_json = tmp_path / "spt100.json"
    out_md = tmp_path / "spt100.md"
    out_npz = tmp_path / "spt100_snapshot.npz"

    rc = cli.main([
        "--duration-us", "0.016",
        "--dt-ps", "20",
        "--grid-scale", "1.0",
        "--target-pairs", "6000",
        "--series-interval", "100",
        "--device-sync", "50",
        "--device", "cuda",
        "--output-json", str(out_json),
        "--output-md", str(out_md),
        "--output-snapshot", str(out_npz),
        "--quiet",
    ])
    assert rc == 0
    assert out_json.exists() and out_md.exists() and out_npz.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == cli.SCHEMA_VERSION
    assert payload["verification"]["all_finite"] is True
    assert payload["verification"]["gauss_law_rel_residual"] < 1e-12
    assert payload["verification"]["confinement"]["electrons"]["outside_plasma_cells"] == 0
    assert payload["verification"]["confinement"]["ions"]["outside_plasma_cells"] == 0
    assert payload["performance"]["post_warmup_graph_recaptures"] == 0

    md_text = out_md.read_text(encoding="utf-8")
    assert "SPT-100" in md_text and "Hargus & Cappelli" in md_text

    snap = np.load(out_npz)
    expected_keys = {
        "r_mm", "z_mm", "phi_v", "n_e_m3", "n_i_m3", "t_e_ev",
        "v_iz_kms", "v_ir_kms", "b_r_t", "b_z_t", "psi",
        "plasma_mask", "dielectric_mask",
        "centerline_z_mm", "centerline_viz_kms", "lif_z_mm", "lif_viz_kms",
    }
    assert expected_keys.issubset(set(snap.files))
    assert snap["phi_v"].shape == (61, 51)
    assert np.isfinite(snap["phi_v"]).all()


def test_annular_inner_wall_see_normal_plus_r_crossing_and_orientation() -> None:
    """Verify inner BN wall crossings emit outward (+r) into the annular channel."""
    from cft_revival.pic2d.see import (
        FACE_NUDGE,
        NORMAL_MINUS_R,
        NORMAL_PLUS_R,
        thermal_emission_velocities,
        wall_crossing,
    )

    spec = DEFAULT_SPT100_SPEC
    grid = build_spt100_grid(spec, grid_scale=1.0)
    masks = build_mesh_masks(
        grid,
        dielectric=DielectricWallConfig(enabled=True, relative_permittivity=4.5, backing_potential_v=0.0),
    )

    # Particle 0 crosses inner BN wall (r = 35 mm) inward; particle 1 crosses outer BN wall (r = 50 mm) outward.
    r_old = np.array([0.0352, 0.0498], dtype=np.float64)
    z_old = np.array([0.0125, 0.0125], dtype=np.float64)
    r_new = np.array([0.0348, 0.0502], dtype=np.float64)
    z_new = np.array([0.0125, 0.0125], dtype=np.float64)

    r_e, z_e, code = wall_crossing(grid, masks.plasma_cell, r_old, z_old, r_new, z_new)
    assert int(code[0]) == NORMAL_PLUS_R
    assert int(code[1]) == NORMAL_MINUS_R
    assert r_e[0] == pytest.approx(spec.inner_bore_radius_m + FACE_NUDGE * grid.dr_m, rel=1e-12)
    assert r_e[1] == pytest.approx(spec.outer_bore_radius_m - FACE_NUDGE * grid.dr_m, rel=1e-12)
    assert z_e[0] == pytest.approx(0.0125, abs=1e-12)

    u_a = np.array([0.4, 0.4])
    u_b = np.array([0.5, 0.5])
    u_c = np.array([0.25, 0.25])
    vr, _, _ = thermal_emission_velocities(1.0e5, code, u_a, u_b, u_c)
    assert vr[0] > 0.0, "Inner BN wall SEE must emit outward (+r) into the plasma channel"
    assert vr[1] < 0.0, "Outer BN wall SEE must emit inward (-r) into the plasma channel"
    assert vr[0] == pytest.approx(-vr[1], rel=1e-12)
