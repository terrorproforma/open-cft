"""CUDA parity & integration tests for TSC (shape_order=2) + Multi-Level MCC
(xe_collision_set_v2) + Local ECDI in the Tier 1.2 Native .cu Super-Kernel.

Verifies:
- WarpSuperParticleBridge.can_accelerate accepts shape_order=2 + xe_collision_set_v2
  + LocalECDIConfig and activates seamlessly inside Simulation(..., step_graph=True)
- Exact FP64 (< 1e-12) and FP32 (< 1e-5) push + 3x3 TSC analytical-gradient E gather
  + 3x3 TSC folded int64 deposition parity vs unfused WarpBackend
- Wall absorption, dielectric surface charging, and SEE wall-hit queue parity
- Multi-level xe_collision_set_v2 (4 excitation levels: 8.315 / 9.447 / 9.917 /
  11.7 eV) and synthetic 12-level MCC statistical rate parity, per-level discrete
  energy subtraction, exact inelastic energy ledger, and Vahedi-Surendra ionization
  birth queue conservation
- Full CUDA graph capture & replay bit-for-bit parity and end-to-end Simulation
  stepping with zero unexpected graph recaptures
"""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest

from cft_revival.pic2d.bspline_tsc import build_plasma_fold_map, deposit_tsc_fixed_kernel
from cft_revival.pic2d.cross_sections_xe import CollisionSetConfig
from cft_revival.pic2d.cuda_super_particle import (
    SUPER_MAX_EXC_LEVELS,
    SUPER_STAT_EXC_LEVELS,
    SUPER_STAT_MCC_ELASTIC,
    SUPER_STAT_MCC_EXCITATION,
    SUPER_STAT_MCC_INELASTIC_J,
    SUPER_STAT_MCC_IONIZATION,
    SUPER_STAT_SURVIVING,
    SuperParticleBuffers,
    SuperParticleConfig,
    get_cuda_super_particle_kernels,
    super_particle_available,
)
from cft_revival.pic2d.ecdi_closure import LocalECDIConfig
from cft_revival.pic2d.fields import MagneticFieldMap
from cft_revival.pic2d.kernels import FIXED_POINT_SCALE
from cft_revival.pic2d.mcc import (
    MCCConfig,
    UniformSigmaTable,
    maximum_collision_frequency,
)
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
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
from cft_revival.pic2d.sensitivity import ANOMALOUS_MODEL_ROTATION, AnomalousCollisionConfig
from cft_revival.pic2d.simulation import (
    IEDF_BINS,
    THETA_BINS,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
)
from cft_revival.pic2d.warp_backend import (
    PARTICLE_BLOCK,
    STATS_BODY_FACE_E,
    STATS_E_COUNTS,
    STATS_E_ENERGY,
    STATS_E_PZ,
    STATS_E_WCOUNTS,
    STATS_MAX_SPEED2,
    STATS_PZ_IMPULSE,
    STATS_SIZE,
    STATS_WORK,
    efield_kernel,
    padded_dim,
    push_kernel,
    wall_int_to_charge_kernel,
)
from cft_revival.pic2d.warp_super_particle_bridge import (
    SuperParticleBridgeConfig,
    WarpSuperParticleBridge,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

HAS_SUPER = super_particle_available()
pytestmark = pytest.mark.skipif(not HAS_SUPER, reason="CUDA + NVRTC/nvcc + Driver API required")


@pytest.fixture(autouse=True)
def _clean_cuda_between_tests():
    """Synchronize and reclaim Warp arrays/graphs between tests."""
    yield
    gc.collect()
    if wp is not None and wp.is_cuda_available():
        wp.synchronize()


def _relaxed_limits() -> StabilityLimits:
    return StabilityLimits(
        max_omega_pe_dt=5.0,
        max_omega_ce_dt=5.0,
        max_cell_debye_ratio=50.0,
        max_particle_courant=2.5,
        max_collision_probability=0.95,
    )


def _make_grid_and_field(geometry_kind: str = "diverging", *, nr: int = 16, nz: int = 48):
    if geometry_kind == "diverging":
        geom = ChannelGeometry(
            bore_radius_m=1.2e-3,
            z_min_m=0.0,
            z_max_m=4.8e-3,
            cone_start_z_m=1.8e-3,
            exit_radius_m=1.6e-3,
        )
    else:
        geom = ChannelGeometry(
            bore_radius_m=1.6e-3,
            z_min_m=0.0,
            z_max_m=4.8e-3,
            cone_start_z_m=4.8e-3,
            exit_radius_m=1.6e-3,
        )
    grid = Grid2D(geom, radial_cells=nr, axial_cells=nz)
    r_frac = (grid.r_m / max(float(grid.r_m[-1]), 1e-12))[:, None]
    z_frac = ((grid.z_m - geom.z_min_m) / max(geom.domain_z_max_m - geom.z_min_m, 1e-12))[None, :]
    b_r = np.broadcast_to(0.03 * r_frac * np.sin(np.pi * z_frac), grid.node_shape).copy()
    b_z = np.broadcast_to(0.05 * (0.7 + 0.3 * np.cos(np.pi * z_frac)), grid.node_shape).copy()
    field = MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance={"source": f"tsc-test-{geometry_kind}"})
    return grid, field


def _make_tsc_simulation(
    *,
    geometry_kind: str = "diverging",
    with_mcc_v2: bool = False,
    with_local_ecdi: bool = False,
    with_bohm: bool = False,
    with_super_particle: bool = False,
    prefer_smem_tile: bool = True,
    neutral_density_per_m3: float = 2.0e21,
    density_per_m3: float = 2.0e17,
    electron_temperature_ev: float = 25.0,
    macro_weight: float = 5.0e5,
    dt_s: float = 2.0e-12,
    seed: int = 42,
    device_sync_steps: int = 10,
    ecsim: bool = False,
) -> Simulation:
    grid, field = _make_grid_and_field(geometry_kind)
    cset = CollisionSetConfig.xe_collision_set_v2(ion_neutral=False) if with_mcc_v2 else None
    xs = cset.load_electron_cross_sections() if cset is not None else None
    mcc_cfg = (
        MCCConfig(
            neutral_density_per_m3=neutral_density_per_m3,
            neutral_temperature_k=400.0,
            energy_step_ev=0.5,
            energy_max_ev=200.0,
            collision_set=cset,
        )
        if with_mcc_v2
        else None
    )
    anomalous_cfg = (
        AnomalousCollisionConfig(alpha=0.10, model=ANOMALOUS_MODEL_ROTATION)
        if with_bohm
        else None
    )
    ecdi_cfg = (
        LocalECDIConfig(enabled=True, c_ecdi=0.15, update_interval_steps=1, relaxation_factor=0.5)
        if with_local_ecdi
        else None
    )
    has_solid_outer = geometry_kind != "straight"
    dielectric_cfg = (
        DielectricWallConfig(enabled=True, relative_permittivity=4.5, backing_potential_v=0.0)
        if has_solid_outer
        else DielectricWallConfig(enabled=False)
    )
    field_scheme = FieldSchemeConfig(
        gather="ec",
        semi_implicit_c=0.5 if ecsim else 0.0,
        relax_explicit_stability_gates=True,
        ecsim_solver="mg" if ecsim else "auto",
        shape_order=2,
        pusher_mode="boris",
    )
    super_cfg = (
        SuperParticleBridgeConfig(
            enabled=True,
            prefer_smem_tile=prefer_smem_tile,
            birth_queue_capacity=8192,
            wall_queue_capacity=8192,
        )
        if with_super_particle
        else None
    )
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=250.0, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=macro_weight,
        seed=seed,
        seed_plasma=SeedPlasmaConfig(
            density_per_m3=density_per_m3,
            electron_temperature_ev=electron_temperature_ev,
            ion_temperature_ev=0.5,
        ),
        mcc=mcc_cfg,
        anomalous=anomalous_cfg,
        local_ecdi=ecdi_cfg,
        dielectric=dielectric_cfg,
        field_scheme=field_scheme,
        super_particle=super_cfg,
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=device_sync_steps,
        series_interval_steps=device_sync_steps,
        runtime_stability_check_steps=device_sync_steps,
        ion_subcycle=5,
    )
    return Simulation(cfg, field, cross_sections=xs, backend="warp", device="cuda:0", step_graph=True)


def _solve_fields_once(backend) -> None:
    """Deposit charges with TSC, solve Poisson, and populate nodal E_r/E_z and local ECDI."""
    grid = backend.masks.grid
    electrons = backend.species["e"]
    ions = backend.species["i"]
    backend._deposit(electrons, 0, backend.acc_e, backend.q_e, backend.electron.charge_c * backend.config.macro_weight, redo=True)
    backend._deposit(ions, 1, backend.acc_i, backend.q_i, backend.ion.charge_c * backend.config.macro_weight, redo=True)
    if backend.prod_ecsim is not None:
        backend.prod_ecsim.solve(
            backend.q_e, backend.q_i, backend.surface, backend.phi,
            update_precond=True,
        )
    else:
        backend.device_direct.solve(backend.q_e, backend.q_i, backend.surface, backend.phi)
    wp.launch(
        efield_kernel,
        dim=backend.node_count,
        inputs=[backend.phi, backend.code_r, backend.code_z, grid.dr_m, grid.dz_m, backend.nz, backend.e_r, backend.e_z],
        device=backend.device,
    )
    if backend.local_ecdi is not None:
        backend.local_ecdi.launch(
            backend.q_e,
            backend._inv_shape_vol_dev,
            backend.e_r,
            backend.e_z,
            backend.b_r,
            backend.b_z,
            backend.plasma_node,
            do_relax=False,
        )
    wp.synchronize_device(backend.device)


def _launch_unfused_warp_tsc_collisionless_step(backend, *, flush_wall_charge: bool = True) -> None:
    """Launch WarpBackend's unfused shape_order=2 push_kernel + deposit_tsc_fixed_kernel."""
    config = backend.config
    grid = backend.masks.grid
    geometry = grid.geometry
    dev = backend.device
    dt = config.dt_s
    electrons = backend.species["e"]
    e_dim = int(electrons.bound)

    wp.launch(
        push_kernel,
        dim=padded_dim(e_dim, PARTICLE_BLOCK),
        block_dim=PARTICLE_BLOCK,
        inputs=[
            electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, electrons.charge_state,
            backend.e_r, backend.e_z, backend.b_r, backend.b_z,
            grid.dr_m, grid.dz_m, geometry.z_min_m, geometry.domain_z_max_m,
            backend.nr, backend.nz, backend.plasma_cell, backend.top_cell, backend.plasma_node, backend.slots, 0,
            backend.electron.charge_c, backend.electron.mass_kg, backend.electron.macro_weight, dt, FIXED_POINT_SCALE,
            wp.int64(-1), backend.acc_wall,
            backend.stats, STATS_E_COUNTS, STATS_E_ENERGY, 0,
            backend.d_wall_e, backend.d_wall_e_energy, backend.d_exit_e,
            1 if backend.has_plume else 0, geometry.z_max_m, geometry.max_radius_m, geometry.exit_radius_m,
            STATS_E_PZ, STATS_BODY_FACE_E, 0, backend.d_side_e, backend.d_theta_i, backend.d_iedf_i,
            IEDF_BINS / backend.iedf_max_ev, THETA_BINS / 90.0,
            backend.see_hit_e, backend.dummy_i64, 0,
            backend.phi, 2 if backend.exact_ecsim_active else (1 if backend.ec_gather_active else 0),
            backend.tsc_fold_map, 2,
            backend.pusher_mode_int, backend.max_sub_omega_ce_dt, backend.max_substeps,
            electrons.weight_mult, 1 if backend.weighted_particles else 0, STATS_E_WCOUNTS,
        ],
        device=dev,
    )
    if flush_wall_charge:
        wp.launch(
            wall_int_to_charge_kernel,
            dim=backend.node_count,
            inputs=[backend.acc_wall, ELEMENTARY_CHARGE_C * config.macro_weight / FIXED_POINT_SCALE, backend.surface],
            device=dev,
        )
    backend.acc_e.zero_()
    wp.launch(
        deposit_tsc_fixed_kernel,
        dim=e_dim,
        inputs=[
            electrons.r, electrons.z, electrons.alive_flags, backend.slots, 0,
            grid.dr_m, grid.dz_m, geometry.z_min_m, backend.nr, backend.nz,
            FIXED_POINT_SCALE, backend.tsc_fold_map, backend.acc_e,
        ],
        device=dev,
    )


def test_tsc_multilevel_ecdi_capability_and_config_validation() -> None:
    """WarpSuperParticleBridge activates natively on shape_order=2 + xe_collision_set_v2 + LocalECDI."""
    sim = _make_tsc_simulation(
        geometry_kind="diverging",
        with_mcc_v2=True,
        with_local_ecdi=True,
        with_bohm=True,
        with_super_particle=True,
        ecsim=True,
    )
    backend = sim.backend
    ok, reason = WarpSuperParticleBridge.can_accelerate(backend)
    assert ok is True
    assert reason == "ok"
    assert backend._super_bridge is not None
    assert backend._super_bridge_fallback_reason == ""
    assert backend._super_bridge.super_config.shape_order == 2
    assert backend._super_bridge.super_config.n_exc == 4
    assert backend._super_bridge.super_config.use_local_alpha is True

    # Config guards reject invalid shape_order and n_exc > SUPER_MAX_EXC_LEVELS
    with pytest.raises(PIC2DValidationError):
        SuperParticleConfig(nr=8, nz=16, dr=1e-4, dz=1e-4, r_max=8e-4, z_min=0.0, z_max=1.6e-3, dt=1e-12, shape_order=3)
    with pytest.raises(PIC2DValidationError):
        SuperParticleConfig(
            nr=8, nz=16, dr=1e-4, dz=1e-4, r_max=8e-4, z_min=0.0, z_max=1.6e-3, dt=1e-12,
            n_exc=SUPER_MAX_EXC_LEVELS + 1,
        )


@pytest.mark.parametrize("geometry_kind", ["straight", "diverging"])
@pytest.mark.parametrize("prefer_smem_tile", [False, True])
def test_tsc_fp64_push_gather_deposit_and_wall_parity(geometry_kind: str, prefer_smem_tile: bool) -> None:
    """FP64 fused TSC push + analytical-grad gather + 3x3 folded deposit + wall/SEE matches WarpBackend to < 1e-12."""
    sim_ref = _make_tsc_simulation(
        geometry_kind=geometry_kind,
        with_mcc_v2=False,
        with_local_ecdi=False,
        with_super_particle=False,
        density_per_m3=2.0e17,
        electron_temperature_ev=25.0,
        seed=515,
    )
    sim_fus = _make_tsc_simulation(
        geometry_kind=geometry_kind,
        with_mcc_v2=False,
        with_local_ecdi=False,
        with_super_particle=False,
        density_per_m3=2.0e17,
        electron_temperature_ev=25.0,
        seed=515,
    )
    b_ref = sim_ref.backend
    b_fus = sim_fus.backend

    # Inject crafted axis-reflection, anode, exit, and outer-wall hitting electrons into both backends
    grid = b_ref.masks.grid
    for b in (b_ref, b_fus):
        e = b.species["e"]
        n_e = int(e.bound)
        assert n_e > 400
        r_h = e.r.numpy()
        z_h = e.z.numpy()
        vr_h = e.vr.numpy()
        vt_h = e.vt.numpy()
        vz_h = e.vz.numpy()
        # Axis reflection
        r_h[:32] = 1.0e-6
        vr_h[:32] = -2.0e6
        vt_h[:32] = 0.0
        # Anode hit
        z_h[32:64] = float(grid.z_m[0]) + 1.0e-6
        vz_h[32:64] = -2.5e6
        # Exit hit
        z_h[64:96] = float(grid.z_m[-1]) - 1.0e-6
        vz_h[64:96] = 2.5e6
        # Dielectric wall hit (near top plasma cell radius along the channel)
        z_wall_mid = 0.25 * float(grid.z_m[-1])
        col_w = int(np.clip(np.floor(z_wall_mid / grid.dz_m), 0, b.nz - 1))
        r_wall_local = float(grid.r_m[int(b.masks.top_plasma_cell[col_w]) + 1])
        r_h[96:144] = r_wall_local - 1.0e-6
        z_h[96:144] = z_wall_mid
        vr_h[96:144] = 2.5e6
        vt_h[96:144] = 0.0
        vz_h[96:144] = 0.0
        wp.copy(e.r, wp.array(r_h, dtype=wp.float64, device=b.device))
        wp.copy(e.z, wp.array(z_h, dtype=wp.float64, device=b.device))
        wp.copy(e.vr, wp.array(vr_h, dtype=wp.float64, device=b.device))
        wp.copy(e.vt, wp.array(vt_h, dtype=wp.float64, device=b.device))
        wp.copy(e.vz, wp.array(vz_h, dtype=wp.float64, device=b.device))
        b.see_active = True  # enable wall_hit_flags recording to verify SEE wall-hit parity
        b.see_hit_e.zero_()

    _solve_fields_once(b_ref)
    _solve_fields_once(b_fus)
    b_ref.stats.zero_()
    b_fus.stats.zero_()

    _launch_unfused_warp_tsc_collisionless_step(b_ref, flush_wall_charge=True)
    wp.synchronize_device(b_ref.device)

    bridge = WarpSuperParticleBridge(
        b_fus,
        SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=prefer_smem_tile),
    )
    bridge.reset_interval(step=0)
    bridge.launch_fused_electron_step(b_fus, fixed_shape=False, fuse_deposit=True, flush_wall_charge=True)
    wp.synchronize_device(b_fus.device)
    bridge_stats = bridge.accumulate_stats_to_backend(b_fus)
    wp.synchronize_device(b_fus.device)

    assert bridge.last_kernel_variant == ("fp64_smem_tile_tsc" if prefer_smem_tile else "fp64_warp_agg_tsc")

    e_ref = b_ref.species["e"]
    e_fus = b_fus.species["e"]
    n_e = int(e_ref.bound)

    alive_ref = e_ref.alive_flags.numpy()[:n_e]
    alive_fus = e_fus.alive_flags.numpy()[:n_e]
    np.testing.assert_array_equal(alive_fus, alive_ref)

    # Exact SEE wall-hit flags & wall telemetry queue parity
    hit_ref = b_ref.see_hit_e.numpy()[:n_e]
    hit_fus = b_fus.see_hit_e.numpy()[:n_e]
    np.testing.assert_array_equal(hit_fus, hit_ref)
    n_wall_hits = int(np.sum(hit_ref))
    assert n_wall_hits >= 48
    assert int(bridge.buffers.wall_queue_count.numpy()[0]) == n_wall_hits
    assert int(bridge.buffers.wall_queue_overflow.numpy()[0]) == 0
    # Verify queued wall-hit PIDs match exact flagged set
    wq_pids = np.sort(bridge.buffers.wall_queue_pid.numpy()[:n_wall_hits])
    expected_pids = np.flatnonzero(hit_ref)
    np.testing.assert_array_equal(wq_pids, expected_pids)

    # Exact < 1e-12 parity on surviving positions & velocities
    surv = alive_ref != 0
    assert int(np.sum(surv)) > 250
    assert np.max(np.abs(e_fus.r.numpy()[:n_e][surv] - e_ref.r.numpy()[:n_e][surv])) < 1e-12
    assert np.max(np.abs(e_fus.z.numpy()[:n_e][surv] - e_ref.z.numpy()[:n_e][surv])) < 1e-12
    v_scale = max(float(np.max(np.abs(e_ref.vr.numpy()[:n_e][surv]))), 1.0)
    assert np.max(np.abs(e_fus.vr.numpy()[:n_e][surv] - e_ref.vr.numpy()[:n_e][surv])) / v_scale < 1e-12
    assert np.max(np.abs(e_fus.vt.numpy()[:n_e][surv] - e_ref.vt.numpy()[:n_e][surv])) / v_scale < 1e-12
    assert np.max(np.abs(e_fus.vz.numpy()[:n_e][surv] - e_ref.vz.numpy()[:n_e][surv])) / v_scale < 1e-12

    # Exact 3x3 folded TSC int64 charge deposition parity (< 1e-12)
    q_ref = b_ref.acc_e.numpy().astype(np.float64) / FIXED_POINT_SCALE
    q_fus = b_fus.acc_e.numpy().astype(np.float64) / FIXED_POINT_SCALE
    assert np.max(np.abs(q_fus - q_ref)) < 1e-12
    # All TSC charge must land exclusively on plasma nodes via fold_map
    non_plasma = ~b_fus.masks.plasma_node.ravel()
    if np.any(non_plasma):
        assert np.all(b_fus.acc_e.numpy()[non_plasma] == 0)

    # Exact dielectric surface charge parity (< 1e-12)
    surf_ref = b_ref.surface.numpy()
    surf_fus = b_fus.surface.numpy()
    surf_scale = max(float(np.max(np.abs(surf_ref))), 1.0e-18)
    assert np.max(np.abs(surf_fus - surf_ref)) / surf_scale < 1e-12

    # Ledger stats parity
    st_ref = b_ref.stats.numpy()
    st_fus = b_fus.stats.numpy()
    for k in range(3):
        assert int(st_fus[STATS_E_COUNTS + k]) == int(st_ref[STATS_E_COUNTS + k])
        assert int(st_fus[STATS_E_WCOUNTS + k]) == int(st_ref[STATS_E_WCOUNTS + k])
        assert st_fus[STATS_E_ENERGY + k] == pytest.approx(st_ref[STATS_E_ENERGY + k], rel=1e-12, abs=1e-24)
    assert st_fus[STATS_WORK] == pytest.approx(st_ref[STATS_WORK], rel=1e-12, abs=1e-24)
    assert st_fus[STATS_MAX_SPEED2] == pytest.approx(st_ref[STATS_MAX_SPEED2], rel=1e-12)
    assert st_fus[STATS_PZ_IMPULSE] == pytest.approx(st_ref[STATS_PZ_IMPULSE], rel=1e-12, abs=1e-30)
    assert bridge_stats["surviving"] == float(np.sum(surv))


@pytest.mark.parametrize("fp32_soa", [False, True])
def test_tsc_fp32_push_gather_deposit_parity(fp32_soa: bool) -> None:
    """FP32 compute (FP64 SoA or native FP32 SoA) with shape_order=2 matches FP64 TSC reference to < 1e-5."""
    grid, field = _make_grid_and_field("diverging", nr=16, nz=48)
    masks = build_mesh_masks(grid)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    fmap_np = build_plasma_fold_map(masks).ravel().astype(np.int32)
    dev = wp.get_device("cuda:0")
    kernels = get_cuda_super_particle_kernels(dev)
    assert kernels is not None

    # Smooth non-trivial electrostatic potential phi(r, z) with symmetric quadratic r^2 + linear/cosine z
    rr = grid.r_m[:, None]
    zz = grid.z_m[None, :]
    phi_2d = 250.0 * (1.0 - zz / float(grid.z_m[-1])) + 20.0 * (rr / float(grid.r_m[-1])) ** 2 + 15.0 * np.sin(
        np.pi * zz / float(grid.z_m[-1])
    )
    phi_np = np.ascontiguousarray(phi_2d.ravel(), dtype=np.float64)
    b_r_np = np.ascontiguousarray(field.b_r_t.ravel(), dtype=np.float64)
    b_z_np = np.ascontiguousarray(field.b_z_t.ravel(), dtype=np.float64)

    rng = np.random.default_rng(2027)
    n_p = 4096
    dt = 2.0e-12
    weight = 1.0e5
    # Place interior particles safely inside the diverging bore
    r_np = rng.uniform(0.10e-3, 1.0e-3, size=n_p)
    z_np = rng.uniform(0.30e-3, float(grid.z_m[-1]) - 0.30e-3, size=n_p)
    vr_np = rng.normal(0.0, 1.5e6, size=n_p)
    vt_np = rng.normal(0.0, 1.5e6, size=n_p)
    vz_np = rng.normal(0.0, 1.5e6, size=n_p)

    # Reference unfused FP64 Warp push_kernel(shape_order=2) + deposit_tsc_fixed_kernel
    r_ref = wp.array(r_np.copy(), dtype=wp.float64, device=dev)
    z_ref = wp.array(z_np.copy(), dtype=wp.float64, device=dev)
    vr_ref = wp.array(vr_np.copy(), dtype=wp.float64, device=dev)
    vt_ref = wp.array(vt_np.copy(), dtype=wp.float64, device=dev)
    vz_ref = wp.array(vz_np.copy(), dtype=wp.float64, device=dev)
    alive_ref = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    qstate_ref = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    wmult_ref = wp.array(np.ones(n_p, dtype=wp.float64), dtype=wp.float64, device=dev)
    zero_f = wp.zeros(node_count, dtype=wp.float64, device=dev)
    phi_d = wp.array(phi_np, dtype=wp.float64, device=dev)
    b_r_d = wp.array(b_r_np, dtype=wp.float64, device=dev)
    b_z_d = wp.array(b_z_np, dtype=wp.float64, device=dev)
    pcell_d = wp.array(masks.plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    tcell_d = wp.array(masks.top_plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    pnode_d = wp.array(masks.plasma_node.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    fmap_d = wp.array(fmap_np, dtype=wp.int32, device=dev)
    slots_d = wp.array(np.array([n_p, 0], dtype=np.int32), dtype=wp.int32, device=dev)
    wall_acc_ref = wp.zeros(node_count, dtype=wp.int64, device=dev)
    charge_acc_ref = wp.zeros(node_count, dtype=wp.int64, device=dev)
    stats_ref = wp.zeros(STATS_SIZE, dtype=wp.float64, device=dev)
    wp.launch(
        push_kernel,
        dim=padded_dim(n_p, PARTICLE_BLOCK),
        block_dim=PARTICLE_BLOCK,
        inputs=[
            r_ref, z_ref, vr_ref, vt_ref, vz_ref, alive_ref, qstate_ref,
            zero_f, zero_f, b_r_d, b_z_d,
            grid.dr_m, grid.dz_m, float(grid.z_m[0]), float(grid.z_m[-1]), nr, nz,
            pcell_d, tcell_d, pnode_d, slots_d, 0,
            -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, weight, dt, FIXED_POINT_SCALE, wp.int64(-1),
            wall_acc_ref, stats_ref, STATS_E_COUNTS, STATS_E_ENERGY, 0,
            wp.zeros(nz, dtype=wp.float64, device=dev), wp.zeros(nz, dtype=wp.float64, device=dev),
            wp.zeros(nr, dtype=wp.float64, device=dev),
            0, float(grid.z_m[-1]), float(grid.r_m[-1]), float(grid.r_m[-1]),
            STATS_E_PZ, STATS_BODY_FACE_E, 0,
            wp.zeros(nz, dtype=wp.float64, device=dev), wp.zeros(90, dtype=wp.float64, device=dev),
            wp.zeros(256, dtype=wp.float64, device=dev), 1.0, 1.0,
            wp.zeros(n_p, dtype=wp.int32, device=dev), wp.zeros(nr * nz, dtype=wp.int64, device=dev), 0,
            phi_d, 1, fmap_d, 2,
            0, 0.25, 1,
            wmult_ref, 0, STATS_E_WCOUNTS,
        ],
        device=dev,
    )
    wp.launch(
        deposit_tsc_fixed_kernel,
        dim=n_p,
        inputs=[
            r_ref, z_ref, alive_ref, slots_d, 0,
            grid.dr_m, grid.dz_m, float(grid.z_m[0]), nr, nz,
            FIXED_POINT_SCALE, fmap_d, charge_acc_ref,
        ],
        device=dev,
    )
    wp.synchronize_device(dev)

    # Fused FP32 TSC super-kernel
    cfg = SuperParticleConfig(
        nr=nr, nz=nz, dr=grid.dr_m, dz=grid.dz_m,
        r_max=float(grid.r_m[-1]), z_min=float(grid.z_m[0]), z_max=float(grid.z_m[-1]), dt=dt,
        weight=weight,
        ec_gather=1,
        shape_order=2,
        relativistic=True,
        fp32_compute=True,
        fuse_deposit=True,
        deposit_ecsim_sigma=True,
        ecsim_mass_coeff=1.0,
    )
    so_dtype = wp.float32 if fp32_soa else wp.float64
    np_dtype = np.float32 if fp32_soa else np.float64
    r_d = wp.array(r_np.astype(np_dtype), dtype=so_dtype, device=dev)
    z_d = wp.array(z_np.astype(np_dtype), dtype=so_dtype, device=dev)
    vr_d = wp.array(vr_np.astype(np_dtype), dtype=so_dtype, device=dev)
    vt_d = wp.array(vt_np.astype(np_dtype), dtype=so_dtype, device=dev)
    vz_d = wp.array(vz_np.astype(np_dtype), dtype=so_dtype, device=dev)
    alive_d = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    next_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)
    rho_e = wp.zeros(node_count, dtype=wp.float64, device=dev)
    sigma_e = wp.zeros(node_count, dtype=wp.float64, device=dev)

    mode = kernels.launch_electron_step(
        cfg,
        r=r_d, z=z_d, vr=vr_d, vt=vt_d, vz=vz_d, alive=alive_d,
        e_r=zero_f, e_z=zero_f, b_r=b_r_d, b_z=b_z_d,
        phi=phi_d, tsc_fold_map=fmap_d,
        dim=n_p, slots=slots_d,
        plasma_cell=pcell_d, plasma_node=pnode_d,
        next_charge_acc=next_acc, rho_e=rho_e, sigma_e=sigma_e,
    )
    wp.synchronize_device(dev)

    assert mode == ("fp32_soa_tsc" if fp32_soa else "fp64_warp_agg_tsc")

    surv = alive_d.numpy() != 0
    np.testing.assert_array_equal(surv, alive_ref.numpy() != 0)
    r_err = np.max(np.abs(r_d.numpy().astype(np.float64)[surv] - r_ref.numpy()[surv])) / float(grid.r_m[-1])
    z_err = np.max(np.abs(z_d.numpy().astype(np.float64)[surv] - z_ref.numpy()[surv])) / float(grid.z_m[-1])
    v_scale = float(np.max(np.abs(vr_ref.numpy()[surv])))
    vr_err = np.max(np.abs(vr_d.numpy().astype(np.float64)[surv] - vr_ref.numpy()[surv])) / v_scale
    vt_err = np.max(np.abs(vt_d.numpy().astype(np.float64)[surv] - vt_ref.numpy()[surv])) / v_scale
    vz_err = np.max(np.abs(vz_d.numpy().astype(np.float64)[surv] - vz_ref.numpy()[surv])) / v_scale

    assert r_err < 1e-5
    assert z_err < 1e-5
    assert vr_err < 1e-5
    assert vt_err < 1e-5
    assert vz_err < 1e-5

    q_ref = charge_acc_ref.numpy().astype(np.float64) / FIXED_POINT_SCALE
    q_cu = next_acc.numpy().astype(np.float64) / FIXED_POINT_SCALE
    assert abs(float(np.sum(q_cu)) - float(np.sum(q_ref))) < 1e-6
    assert np.max(np.abs(q_cu - q_ref)) / max(float(np.max(q_ref)), 1.0) < 1e-5

    # Verify TSC rho_e conservation & positive ECsim sigma_e
    expected_q = -ELEMENTARY_CHARGE_C * weight * float(np.sum(surv))
    assert abs(float(np.sum(rho_e.numpy())) - expected_q) / abs(expected_q) < 1e-12
    assert np.all(sigma_e.numpy() >= 0.0) and float(np.sum(sigma_e.numpy())) > 0.0


def test_multilevel_mcc_xe_v2_rates_energy_loss_and_births_parity() -> None:
    """4-level xe_collision_set_v2 MCC matches analytical per-level rates, discrete energy losses, and births."""
    grid, _ = _make_grid_and_field("straight", nr=16, nz=48)
    masks = build_mesh_masks(grid)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    fmap_np = build_plasma_fold_map(masks).ravel().astype(np.int32)
    dev = wp.get_device("cuda:0")
    kernels = get_cuda_super_particle_kernels(dev)
    assert kernels is not None

    cset = CollisionSetConfig.xe_collision_set_v2(ion_neutral=False)
    xs = cset.load_electron_cross_sections()
    table = UniformSigmaTable.build(xs, energy_step_ev=0.5, energy_max_ev=200.0)
    n_exc = int(table.excitation_count)
    assert n_exc == 4
    exc_thrs = np.asarray(table.excitation_thresholds_ev, dtype=np.float64)
    ion_thr = float(table.thresholds_ev[table.ionization_row])

    n_g0 = 2.5e22
    dt = 1.5e-11
    nu_max = maximum_collision_frequency(table, n_g0) * 1.05

    # Mono-energetic 40 eV electrons (above all 4 excitation thresholds & ionization 12.13 eV)
    rng = np.random.default_rng(2028)
    n_p = 8192
    e0_ev = 40.0
    v0 = math.sqrt(2.0 * e0_ev * EV_J / ELECTRON_MASS_KG)
    r_np = rng.uniform(0.25e-3, float(grid.r_m[-1]) - 0.25e-3, size=n_p)
    z_np = rng.uniform(0.35e-3, float(grid.z_m[-1]) - 0.35e-3, size=n_p)
    cos_t = rng.uniform(-1.0, 1.0, size=n_p)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
    phi_a = rng.uniform(0.0, 2.0 * np.pi, size=n_p)
    vr_np = v0 * sin_t * np.cos(phi_a)
    vt_np = v0 * sin_t * np.sin(phi_a)
    vz_np = v0 * cos_t

    ion_thermal = math.sqrt(1.380649e-23 * 400.0 / XENON_MASS_KG)
    cfg = SuperParticleConfig(
        nr=nr, nz=nz, dr=grid.dr_m, dz=grid.dz_m,
        r_max=float(grid.r_m[-1]), z_min=float(grid.z_m[0]), z_max=float(grid.z_m[-1]), dt=dt,
        bohm_enabled=False,
        mcc_enabled=True,
        nu_max=nu_max,
        n_energy_bins=table.point_count,
        e_min=0.0, dlog_e=table.energy_step_ev, e_max=table.energy_max_ev,
        n_exc=n_exc,
        threshold_exc=float(exc_thrs[0]),
        threshold_ion=ion_thr,
        n_neutral_scalar=n_g0,
        neutral_layout=0,
        ion_thermal=ion_thermal,
        shape_order=2,
        fuse_deposit=True,
        rng_seed=818,
    )

    cap = n_p + 4096
    e_r_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    e_z_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    e_vr_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    e_vt_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    e_vz_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    e_alive_d = wp.zeros(cap, dtype=wp.int32, device=dev)
    wp.copy(e_r_d, wp.array(r_np, dtype=wp.float64, device=dev), count=n_p)
    wp.copy(e_z_d, wp.array(z_np, dtype=wp.float64, device=dev), count=n_p)
    wp.copy(e_vr_d, wp.array(vr_np, dtype=wp.float64, device=dev), count=n_p)
    wp.copy(e_vt_d, wp.array(vt_np, dtype=wp.float64, device=dev), count=n_p)
    wp.copy(e_vz_d, wp.array(vz_np, dtype=wp.float64, device=dev), count=n_p)
    wp.copy(e_alive_d, wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev), count=n_p)

    i_r_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    i_z_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    i_vr_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    i_vt_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    i_vz_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    i_alive_d = wp.zeros(cap, dtype=wp.int32, device=dev)
    slots_d = wp.array(np.array([n_p, 0], dtype=np.int32), dtype=wp.int32, device=dev)

    zero_f = wp.zeros(node_count, dtype=wp.float64, device=dev)
    pcell_d = wp.array(masks.plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    fmap_d = wp.array(fmap_np, dtype=wp.int32, device=dev)
    sigma_d = wp.array(np.ascontiguousarray(table.table_m2.ravel(), dtype=np.float64), dtype=wp.float64, device=dev)
    exc_thr_d = wp.array(exc_thrs, dtype=wp.float64, device=dev)
    next_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)
    buffers = SuperParticleBuffers.allocate(dev, birth_capacity=4096, wall_queue_capacity=512)

    mode = kernels.launch_electron_step(
        cfg,
        r=e_r_d, z=e_z_d, vr=e_vr_d, vt=e_vt_d, vz=e_vz_d, alive=e_alive_d,
        e_r=zero_f, e_z=zero_f, b_r=zero_f, b_z=zero_f,
        phi=zero_f, tsc_fold_map=fmap_d,
        dim=n_p, slots=slots_d, step_index=3,
        plasma_cell=pcell_d,
        sigma_tables=sigma_d,
        exc_thresholds=exc_thr_d,
        next_charge_acc=next_acc,
        buffers=buffers,
        prefer_smem_tile=True,
    )
    kernels.launch_commit_births(
        buffers,
        slots=slots_d, e_capacity=cap, i_capacity=cap,
        e_r=e_r_d, e_z=e_z_d, e_vr=e_vr_d, e_vt=e_vt_d, e_vz=e_vz_d, e_alive=e_alive_d,
        i_r=i_r_d, i_z=i_z_d, i_vr=i_vr_d, i_vt=i_vt_d, i_vz=i_vz_d, i_alive=i_alive_d,
    )
    wp.synchronize_device(dev)

    assert mode == "fp64_smem_tile_tsc"

    st = buffers.stats.numpy()
    n_surv = int(st[SUPER_STAT_SURVIVING])
    assert n_surv > 7500

    # Verify per-level excitation tallies sum EXACTLY to total excitation tally
    lvl_counts = np.array([float(st[SUPER_STAT_EXC_LEVELS + k]) for k in range(n_exc)])
    assert float(np.sum(lvl_counts)) == float(st[SUPER_STAT_MCC_EXCITATION])

    # Analytical rate parity for elastic, each of the 4 excitation levels, and ionization
    sig_40 = table.lookup(np.array([e0_ev]))[:, 0]
    p_null = -math.expm1(-nu_max * dt)

    def _check_rate(obs: float, sigma_m2: float) -> None:
        p_k = p_null * (n_g0 * sigma_m2 * v0) / nu_max
        exp_cnt = n_surv * p_k
        std_cnt = math.sqrt(max(n_surv * p_k * (1.0 - p_k), 1.0))
        assert abs(obs - exp_cnt) < 4.5 * std_cnt

    _check_rate(float(st[SUPER_STAT_MCC_ELASTIC]), float(sig_40[0]))
    for k in range(n_exc):
        _check_rate(float(lvl_counts[k]), float(sig_40[1 + k]))
    _check_rate(float(st[SUPER_STAT_MCC_IONIZATION]), float(sig_40[1 + n_exc]))

    # Exact discrete per-level energy loss check on surviving particles & inelastic energy ledger
    n_ion = int(st[SUPER_STAT_MCC_IONIZATION])
    expected_inel_j = (float(np.dot(lvl_counts, exc_thrs)) + n_ion * ion_thr) * EV_J
    assert float(st[SUPER_STAT_MCC_INELASTIC_J]) == pytest.approx(expected_inel_j, rel=1e-12)

    surv_mask = e_alive_d.numpy()[:n_p] != 0
    v2_after = (
        e_vr_d.numpy()[:n_p][surv_mask] ** 2
        + e_vt_d.numpy()[:n_p][surv_mask] ** 2
        + e_vz_d.numpy()[:n_p][surv_mask] ** 2
    )
    e_after_ev = 0.5 * ELECTRON_MASS_KG * v2_after / EV_J
    for k in range(n_exc):
        # Count particles whose post-collision energy landed at exact e0_ev - exc_thrs[k]
        hits_k = int(np.sum(np.abs(e_after_ev - (e0_ev - exc_thrs[k])) < 1e-8))
        assert hits_k == int(lvl_counts[k])

    # Ionization birth queue & Vahedi-Surendra energy conservation
    assert int(buffers.birth_count.numpy()[0]) == n_ion
    assert int(buffers.birth_overflow.numpy()[0]) == 0
    slots_after = slots_d.numpy()
    assert int(slots_after[0]) == n_p + n_ion
    assert int(slots_after[1]) == n_ion
    sec_v2 = (
        buffers.birth_e_vr.numpy()[:n_ion] ** 2
        + buffers.birth_e_vt.numpy()[:n_ion] ** 2
        + buffers.birth_e_vz.numpy()[:n_ion] ** 2
    )
    sec_ev = 0.5 * ELECTRON_MASS_KG * sec_v2 / EV_J
    assert np.all(sec_ev >= 0.0)
    assert np.all(sec_ev <= (e0_ev - ion_thr) + 1e-6)


def test_arbitrary_12_level_excitation_table_in_cuda_kernel() -> None:
    """Native .cu kernel supports up to SUPER_MAX_EXC_LEVELS=16 excitation levels with exact per-level tallies."""
    grid, _ = _make_grid_and_field("straight", nr=8, nz=16)
    masks = build_mesh_masks(grid)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    fmap_np = build_plasma_fold_map(masks).ravel().astype(np.int32)
    dev = wp.get_device("cuda:0")
    kernels = get_cuda_super_particle_kernels(dev)
    assert kernels is not None

    n_exc = 12
    n_bins = 101
    e_max = 100.0
    step_ev = e_max / (n_bins - 1)
    exc_thrs = np.linspace(5.0, 16.0, n_exc, dtype=np.float64)
    ion_thr = 20.0
    # Synthetic flat cross sections: elastic + 12 excitation levels + ionization
    sigma_mat = np.zeros((2 + n_exc, n_bins), dtype=np.float64)
    sigma_mat[0, :] = 2.0e-20  # elastic
    for k in range(n_exc):
        sigma_mat[1 + k, :] = 1.0e-20 * (1.0 + 0.1 * k)
    sigma_mat[1 + n_exc, :] = 3.0e-20  # ionization

    n_g0 = 2.0e22
    dt = 1.0e-11
    e0_ev = 40.0
    v0 = math.sqrt(2.0 * e0_ev * EV_J / ELECTRON_MASS_KG)
    nu_max = n_g0 * float(np.sum(sigma_mat[:, -1])) * v0 * 1.1

    n_p = 4096
    rng = np.random.default_rng(707)
    r_np = rng.uniform(0.3e-3, float(grid.r_m[-1]) - 0.3e-3, size=n_p)
    z_np = rng.uniform(0.4e-3, float(grid.z_m[-1]) - 0.4e-3, size=n_p)
    vr_np = np.full(n_p, v0, dtype=np.float64)
    vt_np = np.zeros(n_p, dtype=np.float64)
    vz_np = np.zeros(n_p, dtype=np.float64)

    cfg = SuperParticleConfig(
        nr=nr, nz=nz, dr=grid.dr_m, dz=grid.dz_m,
        r_max=float(grid.r_m[-1]), z_min=float(grid.z_m[0]), z_max=float(grid.z_m[-1]), dt=dt,
        mcc_enabled=True, nu_max=nu_max, n_energy_bins=n_bins,
        e_min=0.0, dlog_e=step_ev, e_max=e_max,
        n_exc=n_exc, threshold_exc=float(exc_thrs[0]), threshold_ion=ion_thr,
        n_neutral_scalar=n_g0, neutral_layout=0, shape_order=2, fuse_deposit=False, rng_seed=99,
    )
    buffers = SuperParticleBuffers.allocate(dev, birth_capacity=4096, wall_queue_capacity=256)
    zero_f = wp.zeros(node_count, dtype=wp.float64, device=dev)
    kernels.launch_electron_step(
        cfg,
        r=wp.array(r_np, dtype=wp.float64, device=dev),
        z=wp.array(z_np, dtype=wp.float64, device=dev),
        vr=wp.array(vr_np, dtype=wp.float64, device=dev),
        vt=wp.array(vt_np, dtype=wp.float64, device=dev),
        vz=wp.array(vz_np, dtype=wp.float64, device=dev),
        alive=wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev),
        e_r=zero_f, e_z=zero_f, b_r=zero_f, b_z=zero_f,
        phi=zero_f, tsc_fold_map=wp.array(fmap_np, dtype=wp.int32, device=dev),
        dim=n_p,
        plasma_cell=wp.array(masks.plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev),
        sigma_tables=wp.array(np.ascontiguousarray(sigma_mat.ravel(), dtype=np.float64), dtype=wp.float64, device=dev),
        exc_thresholds=wp.array(exc_thrs, dtype=wp.float64, device=dev),
        buffers=buffers,
    )
    wp.synchronize_device(dev)

    st = buffers.stats.numpy()
    lvl_counts = np.array([float(st[SUPER_STAT_EXC_LEVELS + k]) for k in range(n_exc)])
    assert float(np.sum(lvl_counts)) == float(st[SUPER_STAT_MCC_EXCITATION])
    assert np.all(lvl_counts > 0.0)


def test_tsc_multilevel_cuda_graph_capture_and_end_to_end_simulation() -> None:
    """CUDA graph capture matches eager bit-for-bit and full Simulation runs TSC + xe_v2 + ECDI with zero recaptures."""
    # Part 1: Bit-for-bit eager vs wp.ScopedCapture replay parity on WarpSuperParticleBridge (TSC + xe_v2 + ECDI)
    sim_eager = _make_tsc_simulation(
        geometry_kind="diverging",
        with_mcc_v2=True,
        with_local_ecdi=True,
        with_bohm=True,
        with_super_particle=False,
        neutral_density_per_m3=5.0e21,
        density_per_m3=2.0e17,
        electron_temperature_ev=30.0,
        seed=606,
    )
    sim_graph = _make_tsc_simulation(
        geometry_kind="diverging",
        with_mcc_v2=True,
        with_local_ecdi=True,
        with_bohm=True,
        with_super_particle=False,
        neutral_density_per_m3=5.0e21,
        density_per_m3=2.0e17,
        electron_temperature_ev=30.0,
        seed=606,
    )
    be = sim_eager.backend
    bg = sim_graph.backend
    _solve_fields_once(be)
    _solve_fields_once(bg)

    for b in (be, bg):
        cap = int(b.species["e"].capacity) + 4096
        b.species["e"] = b._grow(b.species["e"], cap)
        b.species["i"] = b._grow(b.species["i"], cap)

    br_e = WarpSuperParticleBridge(be, SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=True))
    br_g = WarpSuperParticleBridge(bg, SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=True))
    br_e.reset_interval(step=0)
    br_g.reset_interval(step=0)

    n_e0 = int(be.slots.numpy()[0])

    # Single-step eager vs wp.ScopedCapture graph replay on WarpSuperParticleBridge:
    # Original particles (:n_e0), exact int64 acc_e/acc_i, slots, and all MCC/Bohm/per-level stats
    # are bit-for-bit identical; newborn particles (n_e0:n_slots) are an exact atomic-queue permutation.
    br_e.launch_fused_electron_step(be, fixed_shape=True, fuse_deposit=True, flush_wall_charge=True)
    wp.synchronize_device(be.device)

    with wp.ScopedCapture(device=bg.device) as capture:
        br_g.launch_fused_electron_step(bg, fixed_shape=True, fuse_deposit=True, flush_wall_charge=True)
    wp.capture_launch(capture.graph)
    wp.synchronize_device(bg.device)

    st_e = br_e.accumulate_stats_to_backend(be)
    st_g = br_g.accumulate_stats_to_backend(bg)
    wp.synchronize_device(be.device)

    np.testing.assert_array_equal(bg.slots.numpy(), be.slots.numpy())
    n_slots = int(be.slots.numpy()[0])
    assert n_slots > n_e0  # births occurred
    np.testing.assert_array_equal(bg.species["e"].r.numpy()[:n_e0], be.species["e"].r.numpy()[:n_e0])
    np.testing.assert_array_equal(bg.species["e"].z.numpy()[:n_e0], be.species["e"].z.numpy()[:n_e0])
    np.testing.assert_array_equal(bg.species["e"].vr.numpy()[:n_e0], be.species["e"].vr.numpy()[:n_e0])
    np.testing.assert_array_equal(bg.species["e"].alive_flags.numpy()[:n_e0], be.species["e"].alive_flags.numpy()[:n_e0])
    np.testing.assert_array_equal(
        np.sort(bg.species["e"].r.numpy()[n_e0:n_slots]),
        np.sort(be.species["e"].r.numpy()[n_e0:n_slots]),
    )
    np.testing.assert_array_equal(bg.acc_e.numpy(), be.acc_e.numpy())
    np.testing.assert_array_equal(bg.acc_i.numpy(), be.acc_i.numpy())
    assert st_g["mcc_excitation"] == st_e["mcc_excitation"]
    assert st_g["mcc_exc_levels"] == st_e["mcc_exc_levels"]
    assert sum(st_g["mcc_exc_levels"]) == st_g["mcc_excitation"]
    assert st_g["mcc_ionization"] == st_e["mcc_ionization"]
    assert st_g["bohm_hits"] == st_e["bohm_hits"]
    assert st_g["mcc_excitation"] > 0.0 and st_g["mcc_ionization"] > 0.0
    # Monotonic device step counter advanced by 1 on both eager and graph replay
    assert int(br_g._rng_step_counter.numpy()[0]) == int(br_e._rng_step_counter.numpy()[0]) == 1

    # Part 2: Full Simulation.run() end-to-end with TSC + xe_collision_set_v2 + LocalECDI + SuperParticleBridge
    sim_full = _make_tsc_simulation(
        geometry_kind="diverging",
        with_mcc_v2=True,
        with_local_ecdi=True,
        with_bohm=True,
        with_super_particle=True,
        neutral_density_per_m3=5.0e21,
        density_per_m3=2.0e17,
        electron_temperature_ev=30.0,
        device_sync_steps=10,
        seed=919,
    )
    b_full = sim_full.backend
    assert b_full._super_bridge is not None

    # Warm-up 10 steps (captures step-graph variants), then run 20 more steps and assert ZERO recaptures!
    sim_full.run(10)
    captures_after_warmup = int(b_full.graph_captures)
    assert captures_after_warmup > 0

    result = sim_full.run(20)
    captures_after_steady = int(b_full.graph_captures)
    assert captures_after_steady == captures_after_warmup

    cum = result.cumulative
    assert cum["excitations"] > 0.0
    assert cum["ionizations"] > 0.0
    lvl_sum = sum(cum.get(f"excitations_level_{k}", 0.0) for k in range(1, 5))
    assert lvl_sum == pytest.approx(cum["excitations"], abs=1e-9)
    assert np.all(np.isfinite(result.phi_v))
    assert b_full._super_bridge.last_kernel_variant == "fp64_smem_tile_tsc"
