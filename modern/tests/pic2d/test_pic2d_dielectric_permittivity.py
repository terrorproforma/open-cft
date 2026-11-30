"""Verification tests for opt-in finite-permittivity dielectric wall + grounded backing."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cft_revival.pic2d.fields import uniform_field_map
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    EPSILON_0_F_PER_M,
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    Grid2D,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.poisson import (
    Poisson2D,
    dense_reference_solve,
    induced_backing_charge_c,
    induced_electrode_charge_c,
)
from cft_revival.pic2d.simulation import PIC2DConfig, SeedPlasmaConfig, Simulation


def _warp_cuda_available() -> bool:
    try:
        import warp as wp

        wp.init()
        return wp.is_cuda_available()
    except (ImportError, RuntimeError, OSError):
        return False


def test_dielectric_disabled_keeps_legacy_identity_and_masks() -> None:
    geom = ChannelGeometry(
        bore_radius_m=1.5e-3,
        z_min_m=0.0,
        z_max_m=4.0e-3,
        cone_start_z_m=4.0e-3,
        exit_radius_m=1.5e-3,
        plume_radius_m=4.0e-3,
        plume_length_m=2.0e-3,
        body_dielectric_radius_m=2.5e-3,
    )
    grid = Grid2D(geom, radial_cells=16, axial_cells=24)
    cfg_none = PIC2DConfig(grid=grid, potentials=BoundaryPotentials(300.0, 0.0), dt_s=1e-12, macro_weight=1e4)
    cfg_off = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(300.0, 0.0),
        dt_s=1e-12,
        macro_weight=1e4,
        dielectric=DielectricWallConfig(enabled=False, relative_permittivity=9.8),
    )
    assert cfg_none.to_dict() == cfg_off.to_dict()
    assert "dielectric" not in cfg_off.to_dict()

    m0 = build_mesh_masks(grid)
    m1 = build_mesh_masks(grid, dielectric=DielectricWallConfig(enabled=False))
    assert np.array_equal(m0.unknown_node, m1.unknown_node)
    assert np.array_equal(m0.cond_r, m1.cond_r)
    assert np.array_equal(m0.cond_z, m1.cond_z)
    assert not m1.has_dielectric


def test_coaxial_two_region_analytical_surface_charge_and_gauss_law() -> None:
    """Exact coaxial dielectric liner benchmark:
    Vacuum bore [0, R_w], dielectric [R_w, R_b] with eps_r = 9.8, grounded outer
    backing at R_b, uniform surface charge sigma on r = R_w.
    Far from z=0 and z=L (L >> R_b), phi(r) = (R_w * sigma / (eps_r * eps_0)) * ln(R_b / max(r, R_w)).
    """

    r_w = 1.5e-3
    r_b = 2.5e-3
    length = 20.0e-3
    eps_r = 9.8
    sigma = 1.0e-5  # C/m^2

    geom = ChannelGeometry(
        bore_radius_m=r_w,
        z_min_m=0.0,
        z_max_m=length,
        cone_start_z_m=length,
        exit_radius_m=r_w,
        plume_radius_m=r_b,
        plume_length_m=1.0e-3,
        body_dielectric_radius_m=r_b,
    )
    diel_cfg = DielectricWallConfig(enabled=True, relative_permittivity=eps_r, backing_potential_v=0.0)
    potentials = BoundaryPotentials(anode_v=0.0, exit_v=0.0)

    errors = []
    for scale in (1, 2):
        grid = Grid2D(geom, radial_cells=10 * scale, axial_cells=42 * scale)
        masks = build_mesh_masks(grid, dielectric=diel_cfg)
        assert masks.has_dielectric
        i_w = round(r_w / grid.dr_m)
        j_exit = round(length / grid.dz_m)

        # Place uniform surface charge sigma on the cylindrical wall r = r_w, 0 < z < L
        q_node = np.zeros(grid.node_shape, dtype=np.float64)
        q_node[i_w, 1:j_exit] = sigma * 2.0 * math.pi * r_w * grid.dz_m

        res_direct = Poisson2D(masks, PoissonConfig2D(method="direct", relative_tolerance=1e-12)).solve(q_node, potentials)
        res_pcg = Poisson2D(masks, PoissonConfig2D(method="pcg", relative_tolerance=1e-12)).solve(q_node, potentials)
        np.testing.assert_allclose(res_direct.phi_v, res_pcg.phi_v, rtol=1e-9, atol=1e-9)

        if scale == 1:
            phi_dense = dense_reference_solve(masks, q_node, potentials)
            np.testing.assert_allclose(res_direct.phi_v, phi_dense, rtol=1e-11, atol=1e-11)

        # Discrete Gauss law across ALL Dirichlet electrodes (anode + exit + outer backing)
        q_anode, q_exit = induced_electrode_charge_c(masks, res_direct.phi_v)
        q_back = induced_backing_charge_c(masks, res_direct.phi_v)
        q_total_unknown = float(q_node[masks.unknown_node].sum())
        assert abs(q_total_unknown + q_anode + q_exit + q_back) <= 1e-11 * abs(q_total_unknown)

        # Midplane z = L/2 analytical coaxial solution
        j_mid = j_exit // 2
        phi_exact_wall = (r_w * sigma / (eps_r * EPSILON_0_F_PER_M)) * math.log(r_b / r_w)
        phi_num_wall = float(res_direct.phi_v[i_w, j_mid])
        rel_err = abs(phi_num_wall - phi_exact_wall) / phi_exact_wall
        errors.append(rel_err)

        # Inside the plasma (0 <= r <= r_w), phi is flat to < 0.2%
        phi_axis = float(res_direct.phi_v[0, j_mid])
        assert abs(phi_axis - phi_num_wall) / phi_exact_wall < 2e-3

        # Inside the dielectric (r_w < r < r_b), phi follows ln(r_b / r)
        for i in range(i_w + 1, grid.radial_cells):
            r_i = float(grid.r_m[i])
            exact_i = (r_w * sigma / (eps_r * EPSILON_0_F_PER_M)) * math.log(r_b / r_i)
            assert abs(float(res_direct.phi_v[i, j_mid]) - exact_i) / phi_exact_wall < 0.02

    # 2nd-order convergence on refining dr, dz by 2x
    assert errors[0] < 0.02
    assert errors[1] < errors[0] * 0.4


def test_plume_dielectric_reduces_wall_voltage_and_matches_multigrid() -> None:
    geom = ChannelGeometry(
        bore_radius_m=1.5e-3,
        z_min_m=0.0,
        z_max_m=4.0e-3,
        cone_start_z_m=4.0e-3,
        exit_radius_m=1.5e-3,
        plume_radius_m=4.0e-3,
        plume_length_m=2.0e-3,
        body_dielectric_radius_m=2.5e-3,
    )
    grid = Grid2D(geom, radial_cells=16, axial_cells=24)
    pots = BoundaryPotentials(anode_v=300.0, exit_v=0.0)

    masks_neumann = build_mesh_masks(grid)
    masks_al2o3 = build_mesh_masks(grid, dielectric=DielectricWallConfig(enabled=True, relative_permittivity=9.8))
    masks_bn = build_mesh_masks(grid, dielectric=DielectricWallConfig(enabled=True, relative_permittivity=4.2))

    # Deposit negative wall charge at mid-channel bore wall
    q = np.zeros(grid.node_shape, dtype=np.float64)
    i_w = round(1.5e-3 / grid.dr_m)
    q[i_w, 4:12] = -2.0e-12

    q0 = np.zeros(grid.node_shape, dtype=np.float64)
    phi_neu_0 = Poisson2D(masks_neumann, PoissonConfig2D(method="direct")).solve(q0, pots).phi_v
    phi_bn_0 = Poisson2D(masks_bn, PoissonConfig2D(method="direct")).solve(q0, pots).phi_v
    phi_al_0 = Poisson2D(masks_al2o3, PoissonConfig2D(method="direct")).solve(q0, pots).phi_v

    phi_neu = Poisson2D(masks_neumann, PoissonConfig2D(method="direct")).solve(q, pots).phi_v
    phi_bn = Poisson2D(masks_bn, PoissonConfig2D(method="direct")).solve(q, pots).phi_v
    phi_al = Poisson2D(masks_al2o3, PoissonConfig2D(method="direct")).solve(q, pots).phi_v
    phi_al_mg = Poisson2D(masks_al2o3, PoissonConfig2D(method="device-mg", mg_cycles=20, relative_tolerance=1e-9)).solve(q, pots).phi_v

    # Multigrid matches direct solver on the composite plasma+dielectric mesh
    np.testing.assert_allclose(phi_al_mg, phi_al, rtol=1e-8, atol=1e-7)

    # Higher permittivity + grounded backing increases wall-to-ground capacitance, reducing
    # the surface-charge voltage swing |phi(q) - phi(0)| monotonically: Al2O3 < BN < Neumann.
    dphi_al = abs(float(phi_al[i_w, 8] - phi_al_0[i_w, 8]))
    dphi_bn = abs(float(phi_bn[i_w, 8] - phi_bn_0[i_w, 8]))
    dphi_neu = abs(float(phi_neu[i_w, 8] - phi_neu_0[i_w, 8]))
    assert dphi_al < dphi_bn < dphi_neu


@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA Warp unavailable")
@pytest.mark.parametrize("method", ["device-direct", "pcg", "device-mg"])
def test_dielectric_warp_cuda_parity_with_cpu(method: str) -> None:
    geom = ChannelGeometry(
        bore_radius_m=1.5e-3,
        z_min_m=0.0,
        z_max_m=4.0e-3,
        cone_start_z_m=4.0e-3,
        exit_radius_m=1.5e-3,
        plume_radius_m=4.0e-3,
        plume_length_m=2.0e-3,
        body_dielectric_radius_m=2.5e-3,
    )
    grid = Grid2D(geom, radial_cells=16, axial_cells=24)
    field = uniform_field_map(grid, b_z_t=0.05)
    diel = DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0)
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=1.0e-12,
        macro_weight=5.0e3,
        seed=42,
        seed_plasma=SeedPlasmaConfig(density_per_m3=5.0e15, electron_temperature_ev=5.0, region="channel"),
        poisson=PoissonConfig2D(method=method, relative_tolerance=1e-9, mg_cycles=20),
        limits=StabilityLimits(max_omega_pe_dt=0.5, max_omega_ce_dt=0.5, max_cell_debye_ratio=2.0, max_particle_courant=1.0),
        reference_density_per_m3=5.0e15,
        reference_electron_temperature_ev=5.0,
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        dielectric=diel,
    )
    sim_cpu = Simulation(cfg, field, backend="cpu")
    sim_gpu = Simulation(cfg, field, backend="warp-cuda", step_graph=(method != "pcg"))
    st_cpu = sim_cpu.run(20)
    st_gpu = sim_gpu.run(20)
    np.testing.assert_allclose(st_gpu.phi_v, st_cpu.phi_v, rtol=1e-7, atol=1e-6)
    assert st_gpu.electrons.count == st_cpu.electrons.count
    assert st_gpu.ions.count == st_cpu.ions.count
    # Check backing boundary nodes remain exactly at backing_potential_v = 0.0
    assert np.all(st_gpu.phi_v[sim_gpu.masks.backing_node] == 0.0)
