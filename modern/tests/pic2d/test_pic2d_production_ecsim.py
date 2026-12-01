"""End-to-end CPU + RTX 5090 CUDA verification of Production Full Exact ECsim & CUDA-graphed WarpECsimMG."""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d.fields import uniform_field_map
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    FieldSchemeConfig,
    Grid2D,
    PIC2DValidationError,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.poisson import boundary_potential_array, modified_conductances
from cft_revival.pic2d.simulation import (
    InjectionConfig,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
)
from cft_revival.pic2d.warp_backend import device_available, resolve_device, warp_available
from cft_revival.pic2d.warp_poisson_ecsim_mg import ECsimMGConfig, WarpECsimMG

try:
    import warp as wp
except ImportError:
    wp = None  # type: ignore[assignment]


CFT_GEOM = ChannelGeometry(2.0e-3, 0.0, 12.0e-3, 8.0e-3, 3.0e-3)


def _has_cuda() -> bool:
    return warp_available() and device_available("cuda:0")


def test_field_scheme_config_backward_compat_and_validation() -> None:
    legacy = FieldSchemeConfig("ec", 0.5, True)
    assert legacy.to_dict() == {
        "gather": "ec",
        "semi_implicit_c": 0.5,
        "relax_explicit_stability_gates": True,
    }
    exact = FieldSchemeConfig("ec", 0.0, True, exact_ecsim=True, implicit_theta=0.5, ecsim_solver="mg")
    assert exact.active
    assert exact.to_dict()["exact_ecsim"] is True
    assert exact.to_dict()["implicit_theta"] == 0.5
    assert exact.to_dict()["ecsim_solver"] == "mg"

    with pytest.raises(PIC2DValidationError):
        FieldSchemeConfig("mc", 0.0, True, exact_ecsim=True)
    with pytest.raises(PIC2DValidationError):
        FieldSchemeConfig("ec", 0.0, True, exact_ecsim=True, implicit_theta=0.4)
    with pytest.raises(PIC2DValidationError):
        FieldSchemeConfig("ec", 0.0, True, exact_ecsim=True, ecsim_solver="bad")  # type: ignore[arg-type]


def _make_dense_thruster_config(
    *,
    field_scheme: FieldSchemeConfig,
    poisson_method: str = "pcg",
    dt_s: float = 1.5e-11,
    with_injection: bool = True,
) -> PIC2DConfig:
    grid = Grid2D(CFT_GEOM, 12, 48)
    return PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(150.0, 0.0),
        dt_s=dt_s,
        macro_weight=5.0e6,
        poisson=PoissonConfig2D(method=poisson_method, relative_tolerance=1.0e-10, max_iterations=4000),  # type: ignore[arg-type]
        limits=StabilityLimits(
            max_omega_pe_dt=0.2,
            max_omega_ce_dt=2.0,
            max_cell_debye_ratio=1.0,
            max_particle_courant=1.0,
            max_collision_probability=0.2,
        ),
        seed_plasma=SeedPlasmaConfig(density_per_m3=5.0e17, electron_temperature_ev=3.0, ion_temperature_ev=0.1),
        injection=InjectionConfig(electron_current_a=0.05, electron_temperature_ev=2.0) if with_injection else None,
        dielectric=DielectricWallConfig(enabled=True, relative_permittivity=9.0, backing_potential_v=0.0),
        field_scheme=field_scheme,
        series_interval_steps=5,
        runtime_stability_check_steps=5,
        device_sync_steps=5,
        ion_subcycle=5,
        seed=42,
    )


def test_production_exact_ecsim_cpu_runs_above_explicit_omega_pe_gate() -> None:
    """CPU Simulation with exact_ecsim=True runs smoothly at omega_pe * dt > 0.5 with finite fields."""

    cfg = _make_dense_thruster_config(
        field_scheme=FieldSchemeConfig("ec", 0.0, True, exact_ecsim=True, implicit_theta=0.5, ecsim_solver="mg"),
        dt_s=1.5e-11,  # omega_pe * dt ~ 0.60 > 0.2 explicit limit
    )
    field = uniform_field_map(cfg.grid, b_z_t=0.05)
    sim = Simulation(cfg, field, backend="cpu")
    st = sim.run(10)
    assert st.step == 10
    assert np.isfinite(st.phi_v).all()
    assert st.electrons.count > 0
    assert sim.series[-1].peak_omega_pe_dt > 0.2


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device unavailable")
def test_cuda_graphed_warp_ecsim_mg_device_solve_accuracy() -> None:
    """CUDA-graphed WarpECsimMG.update_operator_device + solve_device matches reference to < 1e-8 V."""

    assert wp is not None
    dev = resolve_device("cuda:0")
    geom = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)
    grid = Grid2D(geom, 24, 192)
    masks = build_mesh_masks(grid)
    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    zeta = (zz - geom.z_min_m) / (geom.domain_z_max_m - geom.z_min_m)
    rn = rr / geom.max_radius_m
    chi = np.where(
        masks.plasma_node,
        50.0 * np.exp(-((zeta - 0.5) / 0.2) ** 2) * (0.2 + 0.8 * np.maximum(0.0, 1.0 - rn**2)),
        0.0,
    )
    cr, cz, _ = modified_conductances(masks, chi)
    rng = np.random.default_rng(7)
    q = np.zeros(grid.node_shape, dtype=np.float64)
    q[masks.unknown_node] = 1.0e-15 * rng.standard_normal(masks.unknown_count)
    pot = BoundaryPotentials(300.0, 0.0)

    mg = WarpECsimMG(
        masks, dev, ECsimMGConfig(relative_tolerance=1.0e-10),
        use_graph=True, device_coarsest=True, coarsest_gs_sweeps=24, block_iterations=4,
    )
    d_cr = wp.array(cr.ravel(), dtype=wp.float64, device=dev)
    d_cz = wp.array(cz.ravel(), dtype=wp.float64, device=dev)
    d_q = wp.array(q.ravel(), dtype=wp.float64, device=dev)
    d_b = wp.array(boundary_potential_array(masks, pot).ravel(), dtype=wp.float64, device=dev)
    d_phi = wp.zeros(q.size, dtype=wp.float64, device=dev)

    mg.update_operator_device(d_cr, d_cz)
    iters, res, tol = mg.solve_device(d_q, d_b, d_phi, warm_start=False)
    assert iters <= 16
    assert res <= tol

    ref = WarpECsimMG(masks, dev, ECsimMGConfig(relative_tolerance=1.0e-10), use_graph=False, device_coarsest=False)
    ref_res = ref.solve(q, cr, cz, potentials=pot)
    phi_gpu = d_phi.numpy().reshape(grid.node_shape)
    assert float(np.max(np.abs(phi_gpu - ref_res.phi_v))) < 1.0e-8


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device unavailable")
def test_cuda_production_exact_ecsim_matches_cpu_and_mass_matrix_mode() -> None:
    """CUDA WarpBackend Full Exact ECsim matches CPU Simulation to roundoff and runs mass-matrix mode cleanly."""

    # Deterministic CPU vs CUDA parity (no stochastic RNG injection)
    cfg_mg = _make_dense_thruster_config(
        field_scheme=FieldSchemeConfig("ec", 0.0, True, exact_ecsim=True, implicit_theta=0.5, ecsim_solver="mg"),
        dt_s=1.5e-11,
        with_injection=False,
    )
    field = uniform_field_map(cfg_mg.grid, b_z_t=0.05)

    st_cpu = Simulation(cfg_mg, field, backend="cpu").run(10)
    st_gpu = Simulation(cfg_mg, field, backend="warp", device="cuda:0").run(10)

    assert st_gpu.step == 10
    assert st_gpu.electrons.count == st_cpu.electrons.count
    assert st_gpu.ions.count == st_cpu.ions.count
    phi_diff = float(np.max(np.abs(st_gpu.phi_v - st_cpu.phi_v)))
    assert phi_diff < 1.0e-5, f"CUDA vs CPU exact ECsim phi max diff = {phi_diff:.3e} V"

    # Also verify exact particle-level matrix-free mass-matrix mode with cathode injection on CUDA
    cfg_mm = _make_dense_thruster_config(
        field_scheme=FieldSchemeConfig("ec", 0.0, True, exact_ecsim=True, implicit_theta=0.5, ecsim_solver="mass-matrix"),
        dt_s=1.5e-11,
        with_injection=True,
    )
    st_mm = Simulation(cfg_mm, field, backend="warp", device="cuda:0").run(5)
    assert st_mm.step == 5
    assert np.isfinite(st_mm.phi_v).all()
    assert st_mm.electrons.count > 0

    # And verify modified-Poisson MG solver parity against legacy WarpPoisson PCG (deterministic)
    cfg_mod_pcg = _make_dense_thruster_config(
        field_scheme=FieldSchemeConfig("ec", 0.5, True, ecsim_solver="pcg"),
        dt_s=1.5e-11,
        with_injection=False,
    )
    cfg_mod_mg = _make_dense_thruster_config(
        field_scheme=FieldSchemeConfig("ec", 0.5, True, ecsim_solver="mg"),
        dt_s=1.5e-11,
        with_injection=False,
    )
    r_pcg = Simulation(cfg_mod_pcg, field, backend="warp", device="cuda:0").run(5)
    r_mg = Simulation(cfg_mod_mg, field, backend="warp", device="cuda:0").run(5)
    assert float(np.max(np.abs(r_mg.phi_v - r_pcg.phi_v))) < 1.0e-6


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device unavailable")
def test_cuda_step_graph_ecsim_mg_matches_uncaptured_and_verifies_residual() -> None:
    """Full-step CUDA-graphed WarpECsimMG matches uncaptured solve to < 1e-6 V and verifies FP64 residual."""

    cfg = _make_dense_thruster_config(
        field_scheme=FieldSchemeConfig("ec", 0.5, True, ecsim_solver="mg"),
        dt_s=1.5e-11,
        with_injection=False,
    )
    field = uniform_field_map(cfg.grid, b_z_t=0.05)

    sim_ref = Simulation(cfg, field, backend="warp", device="cuda:0", step_graph=False)
    st_ref = sim_ref.run(20)

    sim_g = Simulation(cfg, field, backend="warp", device="cuda:0", step_graph=True)
    st_g = sim_g.run(20)

    assert sim_g.backend.step_graph is True
    assert sim_g.backend.step_graph_active is True
    assert sim_g.backend.graph_captures > 0
    assert sim_g.backend.prod_ecsim is not None
    assert sim_g.backend.prod_ecsim.last_verified_tolerance > 0.0
    assert sim_g.backend.prod_ecsim.last_verified_residual <= sim_g.backend.prod_ecsim.last_verified_tolerance
    assert st_g.electrons.count == st_ref.electrons.count
    assert st_g.ions.count == st_ref.ions.count
    phi_diff = float(np.max(np.abs(st_g.phi_v - st_ref.phi_v)))
    assert phi_diff < 1.0e-6, f"step_graph ECsim-MG phi max diff = {phi_diff:.3e} V"


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device unavailable")
def test_cuda_step_graph_all6_combined_with_smem_deposit() -> None:
    """Full-step CUDA-graphed ECsim-MG runs cleanly with all 6 upgrades + native .cu smem deposit + sort."""

    from cft_revival.pic2d.particle_resampling import ResamplingConfig
    from cft_revival.pic2d.simulation import SEEConfig
    from cft_revival.pic2d.warp_mixed_precision import MixedPrecisionConfig

    grid = Grid2D(CFT_GEOM, 12, 48)
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(150.0, 0.0),
        dt_s=1.0e-11,
        macro_weight=5.0e6,
        poisson=PoissonConfig2D(method="pcg", relative_tolerance=1.0e-8, max_iterations=4000),
        limits=StabilityLimits(
            max_omega_pe_dt=0.2,
            max_omega_ce_dt=2.0,
            max_cell_debye_ratio=1.0,
            max_particle_courant=1.0,
            max_collision_probability=0.2,
        ),
        seed_plasma=SeedPlasmaConfig(density_per_m3=5.0e17, electron_temperature_ev=3.0, ion_temperature_ev=0.1),
        injection=InjectionConfig(electron_current_a=0.05, electron_temperature_ev=2.0),
        dielectric=DielectricWallConfig(enabled=True, relative_permittivity=9.0, backing_potential_v=0.0),
        field_scheme=FieldSchemeConfig("ec", 0.5, True, ecsim_solver="mg", shape_order=2, pusher_mode="exact_angle"),
        mixed_precision=MixedPrecisionConfig(enabled=True),
        resampling=ResamplingConfig(target_ppc_min=2, target_ppc_max=32),
        resampling_interval_steps=10,
        see=SEEConfig(enabled=True, material="BN"),
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        device_sync_steps=10,
        ion_subcycle=5,
        seed=42,
    )
    field = uniform_field_map(cfg.grid, b_z_t=0.05)
    sim = Simulation(
        cfg,
        field,
        backend="warp",
        device="cuda:0",
        step_graph=True,
        fast_atomic_append=True,
        particle_sort_interval=5,
        use_cuda_smem_deposit=True,
    )
    st = sim.run(20)
    assert st.step == 20
    assert np.isfinite(st.phi_v).all()
    assert st.electrons.count > 0
    assert sim.backend.step_graph_active is True
    assert sim.backend.graph_captures > 0
    assert sim.backend.prod_ecsim is not None
    assert sim.backend.prod_ecsim.last_verified_residual <= sim.backend.prod_ecsim.last_verified_tolerance


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device unavailable")
def test_cuda_step_graph_full_exact_ecsim_matches_uncaptured() -> None:
    """Full Exact ECsim (exact_ecsim=True) captures inside step_graph=True and matches uncaptured to < 1e-6 V."""

    cfg = _make_dense_thruster_config(
        field_scheme=FieldSchemeConfig("ec", 0.0, True, exact_ecsim=True, implicit_theta=0.5, ecsim_solver="mg"),
        dt_s=1.5e-11,
        with_injection=False,
    )
    field = uniform_field_map(cfg.grid, b_z_t=0.05)

    st_ref = Simulation(cfg, field, backend="warp", device="cuda:0", step_graph=False).run(15)
    sim_g = Simulation(cfg, field, backend="warp", device="cuda:0", step_graph=True)
    st_g = sim_g.run(15)

    assert sim_g.backend.step_graph is True
    assert sim_g.backend.step_graph_active is True
    assert sim_g.backend.graph_captures > 0
    assert sim_g.backend.prod_ecsim is not None
    assert sim_g.backend.prod_ecsim.last_verified_residual <= sim_g.backend.prod_ecsim.last_verified_tolerance
    assert st_g.electrons.count == st_ref.electrons.count
    assert st_g.ions.count == st_ref.ions.count
    phi_diff = float(np.max(np.abs(st_g.phi_v - st_ref.phi_v)))
    assert phi_diff < 1.0e-6, f"step_graph exact ECsim phi max diff = {phi_diff:.3e} V"


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device unavailable")
def test_cuda_floating_dielectric_tsc_see_scl_stability() -> None:
    """Floating ceramic dielectric (eps_r=9.8) + TSC + exact-gather SEE + SCL clamp runs cleanly in step_graph."""

    from cft_revival.pic2d.see import SEEConfig

    grid = Grid2D(CFT_GEOM, 12, 48)
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(250.0, 0.0),
        dt_s=1.0e-11,
        macro_weight=5.0e6,
        poisson=PoissonConfig2D(method="pcg", relative_tolerance=1.0e-8, max_iterations=4000),
        limits=StabilityLimits(0.2, 2.0, 1.0, 1.0, 0.2),
        seed_plasma=SeedPlasmaConfig(density_per_m3=5.0e17, electron_temperature_ev=8.0, ion_temperature_ev=0.1),
        injection=InjectionConfig(electron_current_a=0.05, electron_temperature_ev=2.0),
        dielectric=DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0),
        field_scheme=FieldSchemeConfig("ec", 0.5, True, ecsim_solver="mg", shape_order=2, pusher_mode="exact_angle"),
        see=SEEConfig(enabled=True, material="Al2O3", enforce_space_charge_limit=True),
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        device_sync_steps=10,
        ion_subcycle=5,
        seed=42,
    )
    field = uniform_field_map(cfg.grid, b_z_t=0.05)
    sim = Simulation(
        cfg,
        field,
        backend="warp",
        device="cuda:0",
        step_graph=True,
        fast_atomic_append=True,
        use_cuda_smem_deposit=True,
    )
    st = sim.run(40)
    assert st.step == 40
    assert np.isfinite(st.phi_v).all()
    assert float(np.max(np.abs(st.phi_v))) < 1.0e3
    assert sim.backend.step_graph_active is True
    assert sim.backend.prod_ecsim.last_verified_residual <= sim.backend.prod_ecsim.last_verified_tolerance


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device unavailable")
def test_cuda_dsmc_vhs_neutral_collisions_conserve_momentum_and_energy() -> None:
    """GPU 2D DSMC VHS NTC collisions conserve exact weighted momentum & KE and isotropize an anisotropic Xe gas."""

    from cft_revival.pic2d.neutrals_spatial import SpatialNeutralConfig
    from cft_revival.pic2d.warp_neutrals import (
        dsmc_bin_count_kernel,
        dsmc_bin_scatter_kernel,
        dsmc_vhs_ntc_cell_kernel,
    )

    assert wp is not None
    dev = resolve_device("cuda:0")
    nr, nz = 4, 8
    n_cells = nr * nz
    n_part = 8192
    dr = 5.0e-4
    dz = 5.0e-4
    z_min = 0.0
    rng = np.random.default_rng(123)
    r_np = rng.uniform(0.1 * dr, (nr - 0.1) * dr, size=n_part)
    z_np = rng.uniform(0.1 * dz, (nz - 0.1) * dz, size=n_part)
    # Strongly anisotropic gas: hot axial (vz ~ 600 m/s), cold transverse (vr, vt ~ 100 m/s), unequal weights
    vr_np = rng.normal(0.0, 100.0, size=n_part)
    vt_np = rng.normal(0.0, 100.0, size=n_part)
    vz_np = rng.normal(50.0, 600.0, size=n_part)
    w_np = rng.uniform(0.5e11, 1.5e11, size=n_part)  # high weight -> high density -> many collisions

    p0 = np.array([np.sum(w_np * vr_np), np.sum(w_np * vt_np), np.sum(w_np * vz_np)])
    ke0 = float(np.sum(w_np * (vr_np**2 + vt_np**2 + vz_np**2)))
    var_r0 = float(np.average(vr_np**2, weights=w_np))
    var_z0 = float(np.average((vz_np - np.average(vz_np, weights=w_np)) ** 2, weights=w_np))

    cfg_n = SpatialNeutralConfig(
        feed_atoms_per_s=1.0e17,
        macro_weight=1.0e11,
        substep_steps=50,
        neutral_neutral_collisions=True,
    )
    c_vhs = cfg_n.vhs_collision_coeff()
    vhs_exp = 2.0 * (1.0 - cfg_n.vhs_omega)
    cell_vol = np.full(n_cells, 2.0 * np.pi * (2.0 * dr) * dr * dz, dtype=np.float64)

    d_r = wp.array(r_np, dtype=wp.float64, device=dev)
    d_z = wp.array(z_np, dtype=wp.float64, device=dev)
    d_vr = wp.array(vr_np, dtype=wp.float64, device=dev)
    d_vt = wp.array(vt_np, dtype=wp.float64, device=dev)
    d_vz = wp.array(vz_np, dtype=wp.float64, device=dev)
    d_w = wp.array(w_np, dtype=wp.float64, device=dev)
    d_alive = wp.ones(n_part, dtype=wp.int32, device=dev)
    d_nslots = wp.array(np.array([n_part], dtype=np.int32), dtype=wp.int32, device=dev)
    d_count = wp.zeros(n_cells, dtype=wp.int32, device=dev)
    d_start = wp.zeros(n_cells, dtype=wp.int32, device=dev)
    d_rank = wp.zeros(n_part, dtype=wp.int32, device=dev)
    d_perm = wp.zeros(n_part, dtype=wp.int32, device=dev)
    d_inv_v = wp.array(1.0 / cell_vol, dtype=wp.float64, device=dev)
    d_smax = wp.array(np.full(n_cells, 1.5e11 * c_vhs * (2000.0**vhs_exp), dtype=np.float64), dtype=wp.float64, device=dev)
    d_carry = wp.zeros(n_cells, dtype=wp.float64, device=dev)
    d_seeds = wp.array(np.arange(1, 32, dtype=np.int32) * 9973, dtype=wp.int32, device=dev)
    d_ctr = wp.zeros(1, dtype=wp.int32, device=dev)
    d_col = wp.zeros(1, dtype=wp.int64, device=dev)

    # Capture into a CUDA graph to prove 100% graph-capturability!
    def run_dsmc_step() -> None:
        d_count.zero_()
        wp.launch(dsmc_bin_count_kernel, dim=n_part, inputs=[d_r, d_z, d_alive, d_nslots, dr, dz, z_min, nr, nz, d_count, d_rank], device=dev)
        wp.utils.array_scan(d_count, d_start, inclusive=False)
        wp.launch(dsmc_bin_scatter_kernel, dim=n_part, inputs=[d_r, d_z, d_alive, d_nslots, dr, dz, z_min, nr, nz, d_start, d_rank, d_perm], device=dev)
        wp.launch(
            dsmc_vhs_ntc_cell_kernel,
            dim=n_cells,
            inputs=[d_count, d_start, d_perm, d_inv_v, d_vr, d_vt, d_vz, d_w, d_smax, d_carry, d_seeds, 1, 0, d_ctr, 1.0e-5, c_vhs, vhs_exp, d_col],
            device=dev,
        )

    run_dsmc_step()
    wp.synchronize_device(dev)
    with wp.ScopedCapture(device=dev) as cap:
        run_dsmc_step()
    for _ in range(3):
        wp.capture_launch(cap.graph)
    wp.synchronize_device(dev)

    accepted = int(d_col.numpy()[0])
    assert accepted > 500, f"Expected >500 VHS collisions, got {accepted}"

    vr1, vt1, vz1 = d_vr.numpy(), d_vt.numpy(), d_vz.numpy()
    p1 = np.array([np.sum(w_np * vr1), np.sum(w_np * vt1), np.sum(w_np * vz1)])
    ke1 = float(np.sum(w_np * (vr1**2 + vt1**2 + vz1**2)))
    p_scale = float(np.sum(w_np * np.sqrt(vr_np**2 + vt_np**2 + vz_np**2)))

    assert float(np.linalg.norm(p1 - p0)) / p_scale < 1.0e-13
    assert abs(ke1 - ke0) / ke0 < 1.0e-13

    # Anisotropy must relax toward isotropy (T_r rises, T_z drops)
    var_r1 = float(np.average(vr1**2, weights=w_np))
    var_z1 = float(np.average((vz1 - np.average(vz1, weights=w_np)) ** 2, weights=w_np))
    assert var_r1 > 1.5 * var_r0
    assert var_z1 < 0.85 * var_z0


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device unavailable")
@pytest.mark.parametrize(
    ("nr", "nz", "expected_start_depth"),
    [
        (24, 72, 0),
        (51, 205, 1),
        (102, 410, 2),
    ],
)
def test_cuda_t11_persistent_vcycle_exact_parity(nr: int, nz: int, expected_start_depth: int) -> None:
    """T1.1 single-kernel persistent shared-memory V-cycle matches multi-launch MG to < 1e-12."""

    assert wp is not None
    dev = resolve_device("cuda:0")
    geom = ChannelGeometry(bore_radius_m=0.0155, z_min_m=0.0, z_max_m=0.041, cone_start_z_m=0.041, exit_radius_m=0.0155)
    grid = Grid2D(geom, nr, nz)
    masks = build_mesh_masks(grid)
    mg = WarpECsimMG(masks, dev, ECsimMGConfig(), device_coarsest=True, use_graph=False)
    assert mg._vcycle_plan is not None
    assert mg._vcycle_plan.start_depth == expected_start_depth

    rhs = np.zeros((nr + 1, nz + 1), dtype=np.float64)
    rhs[masks.unknown_node] = 1.0e-10
    res_persistent = mg.solve(rhs, masks.cond_r, masks.cond_z)

    mg._vcycle_plan = None
    res_reference = mg.solve(rhs, masks.cond_r, masks.cond_z)

    denom = max(float(np.max(np.abs(res_reference.phi_v))), 1.0e-30)
    rel_err = float(np.max(np.abs(res_persistent.phi_v - res_reference.phi_v))) / denom
    assert rel_err < 1.0e-12, f"Persistent V-cycle rel_err={rel_err:.3e} on {nr}x{nz}"

