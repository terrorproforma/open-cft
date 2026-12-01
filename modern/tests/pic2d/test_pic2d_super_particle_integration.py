"""End-to-end CUDA integration tests for WarpSuperParticleBridge (Tier 1.2).

Instantiates real ``WarpBackend`` instances via
``Simulation(..., backend="warp", device="cuda:0", step_graph=True)`` on compact
``16x48`` grids and verifies:
- ``SuperParticleBridgeConfig`` validation and serialization
- ``WarpSuperParticleBridge.can_accelerate`` support matrix and fallback reasons
- Clean attachment to straight & diverging geometries with Bohm + local ECDI +
  MCC + dielectric walls (plus spatial neutrals MCC)
- Exact FP64 push + dielectric wall + charge-deposit parity (``< 1e-11``) against
  ``WarpBackend``'s standard unfused electron path
- Full ``wp.ScopedCapture`` CUDA graph capture & multi-step replay with Bohm/ECDI
  and MCC ionization births committing cleanly into ``backend.species["e"]`` and
  ``backend.species["i"]`` with zero overflow and exact particle/charge conservation
- Fail-closed overflow detection in ``accumulate_stats_to_backend``
- Micro-benchmark timing of ``WarpSuperParticleBridge.launch_fused_electron_step``
  versus unfused ``WarpBackend`` electron kernels on a real ``WarpBackend``
"""

from __future__ import annotations

import gc
from math import sqrt
import time

import numpy as np
import pytest

from cft_revival.pic2d.cuda_super_particle import super_particle_available
from cft_revival.pic2d.ecdi_closure import LocalECDIConfig
from cft_revival.pic2d.fields import MagneticFieldMap
from cft_revival.pic2d.kernels import FIXED_POINT_SCALE
from cft_revival.pic2d.mcc import MCCConfig, XenonCrossSections
from cft_revival.pic2d.models import (
    BOLTZMANN_J_PER_K,
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    FieldSchemeConfig,
    Grid2D,
    PIC2DValidationError,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.neutrals_spatial import SpatialNeutralConfig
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
    STATS_ANOMALOUS,
    STATS_E_COUNTS,
    STATS_E_ENERGY,
    STATS_E_PZ,
    STATS_E_WCOUNTS,
    STATS_EXC_LEVELS,
    STATS_KE_BORN,
    STATS_MAX_SPEED2,
    STATS_MCC,
    STATS_OVERFLOW,
    STATS_PZ_BORN,
    STATS_PZ_IMPULSE,
    STATS_STEPWISE,
    STATS_SUPERELASTIC,
    STATS_WORK,
    STATS_BODY_FACE_E,
    bohm_kernel,
    deposit_fixed_kernel,
    efield_kernel,
    mcc_kernel,
    padded_dim,
    push_kernel,
    spawn_commit_kernel,
    spawn_kernel,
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
    """Reclaim prior Warp graphs/arrays outside wp.ScopedCapture to avoid CUDA GC capture races."""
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


def _make_grid_and_field(geometry_kind: str = "straight", *, nr: int = 16, nz: int = 48):
    if geometry_kind == "diverging":
        geom = ChannelGeometry(
            bore_radius_m=1.2e-3,
            z_min_m=0.0,
            z_max_m=4.8e-3,
            cone_start_z_m=1.8e-3,
            exit_radius_m=1.6e-3,
        )
    elif geometry_kind == "straight_plume":
        geom = ChannelGeometry(
            bore_radius_m=1.2e-3,
            z_min_m=0.0,
            z_max_m=3.2e-3,
            cone_start_z_m=3.2e-3,
            exit_radius_m=1.2e-3,
            plume_radius_m=2.4e-3,
            plume_length_m=1.6e-3,
            body_dielectric_radius_m=1.8e-3,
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
    field = MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance={"source": f"test-{geometry_kind}"})
    return grid, field


def _make_simulation(
    *,
    geometry_kind: str = "straight",
    with_bohm: bool = False,
    with_local_ecdi: bool = False,
    with_mcc: bool = False,
    with_spatial_neutrals: bool = False,
    with_dielectric: bool = True,
    neutral_density_per_m3: float = 5.0e20,
    density_per_m3: float = 1.5e17,
    electron_temperature_ev: float = 12.0,
    macro_weight: float = 5.0e5,
    dt_s: float = 2.0e-12,
    field_scheme: FieldSchemeConfig | None = None,
    seed: int = 123,
    device_sync_steps: int = 20,
) -> Simulation:
    grid, field = _make_grid_and_field(geometry_kind)
    xs = XenonCrossSections.synthetic_for_tests() if with_mcc else None
    mcc_cfg = (
        MCCConfig(
            neutral_density_per_m3=neutral_density_per_m3,
            neutral_temperature_k=400.0,
            energy_step_ev=0.5,
            energy_max_ev=200.0,
        )
        if with_mcc
        else None
    )
    anomalous_cfg = (
        AnomalousCollisionConfig(alpha=0.12, model=ANOMALOUS_MODEL_ROTATION)
        if with_bohm
        else None
    )
    ecdi_cfg = (
        LocalECDIConfig(enabled=True, c_ecdi=0.15, update_interval_steps=1, relaxation_factor=0.5)
        if with_local_ecdi
        else None
    )
    # Bare straight channel has no solid outer cells, so finite-permittivity dielectric
    # cells exist on diverging and straight_plume geometries (straight still uses the
    # floating dielectric surface-charge wall via acc_wall -> surface).
    has_solid_outer = geometry_kind != "straight"
    dielectric_cfg = (
        DielectricWallConfig(enabled=True, relative_permittivity=4.5, backing_potential_v=0.0)
        if (with_dielectric and has_solid_outer)
        else DielectricWallConfig(enabled=False)
    )
    spatial_cfg = (
        SpatialNeutralConfig(
            feed_atoms_per_s=2.0e17,
            macro_weight=5.0e6,
            substep_steps=10,
            time_acceleration=10.0,
            wall_temperature_k=500.0,
        )
        if with_spatial_neutrals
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
        neutrals_spatial=spatial_cfg,
        anomalous=anomalous_cfg,
        local_ecdi=ecdi_cfg,
        dielectric=dielectric_cfg,
        field_scheme=field_scheme,
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=device_sync_steps,
        series_interval_steps=device_sync_steps,
        runtime_stability_check_steps=device_sync_steps,
        ion_subcycle=5,
    )
    return Simulation(cfg, field, cross_sections=xs, backend="warp", device="cuda:0", step_graph=True)


def _solve_fields_once(backend) -> None:
    """Deposit current charges, solve Poisson, and compute nodal E_r/E_z on device."""
    grid = backend.masks.grid
    electrons = backend.species["e"]
    ions = backend.species["i"]
    backend._deposit(electrons, 0, backend.acc_e, backend.q_e, backend.electron.charge_c * backend.config.macro_weight, redo=True)
    backend._deposit(ions, 1, backend.acc_i, backend.q_i, backend.ion.charge_c * backend.config.macro_weight, redo=True)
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


def _launch_unfused_warp_electron_step(backend, *, fixed_shape: bool, flush_wall_charge: bool = False) -> None:
    """Launch WarpBackend's standard unfused electron kernels (push + bohm + mcc + spawn + deposit_e)."""
    config = backend.config
    grid = backend.masks.grid
    geometry = grid.geometry
    dev = backend.device
    dt = config.dt_s
    electrons = backend.species["e"]
    ions = backend.species["i"]
    e_dim = electrons.capacity if fixed_shape else electrons.bound
    if e_dim <= 0:
        return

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
            backend.tsc_fold_map, backend.shape_order,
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

    if config.anomalous is not None or backend.local_ecdi is not None:
        dt_e_over_m = dt * ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG
        alpha_scalar = config.anomalous.alpha if config.anomalous is not None else 0.0
        bohm_mode = (1 if config.anomalous.rotation else 0) if config.anomalous is not None else 1
        alpha_2d = backend.local_ecdi.d_alpha_node if backend.local_ecdi is not None else backend.dummy_f64
        use_alpha_2d = 1 if backend.local_ecdi is not None else 0
        wp.launch(
            bohm_kernel,
            dim=padded_dim(e_dim, PARTICLE_BLOCK),
            block_dim=PARTICLE_BLOCK,
            inputs=[
                electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, backend.slots,
                backend.seed_table, backend.step_counter, backend.b_r, backend.b_z,
                grid.dr_m, grid.dz_m, geometry.z_min_m, backend.nr, backend.nz,
                alpha_scalar * dt_e_over_m, backend.stats, STATS_ANOMALOUS,
                ELECTRON_MASS_KG * config.macro_weight, bohm_mode,
                backend.anomalous_alpha_z, 1 if backend.anomalous_use_z else 0, dt_e_over_m,
                electrons.weight_mult, 1 if backend.weighted_particles else 0,
                alpha_2d, use_alpha_2d,
            ],
            device=dev,
        )

    mcc = backend.mcc
    if mcc is not None:
        ion_thermal = sqrt(BOLTZMANN_J_PER_K * config.mcc.neutral_temperature_k / backend.ion.mass_kg)
        model = backend.neutral_model
        spatial_flag = 1 if backend.spatial_on else 0
        density_cell = model.density if backend.spatial_on else backend.dummy_f64
        gas_moments = (model.drift_r, model.drift_t, model.drift_z, model.thermal) if backend.spatial_on else (backend.dummy_f64,) * 4
        wp.launch(
            mcc_kernel,
            dim=padded_dim(e_dim, PARTICLE_BLOCK),
            block_dim=PARTICLE_BLOCK,
            inputs=[
                electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, backend.slots,
                backend.seed_table, backend.step_counter,
                backend.probability, mcc.nu_max, backend.neutral_density_ctrl,
                backend.table, backend.table_points, mcc.table.energy_step_ev, mcc.table.energy_max_ev,
                backend.exc_thresholds, backend.exc_count, STATS_EXC_LEVELS, mcc.table.thresholds_ev[-1], 8.7, ion_thermal,
                backend.ionize, backend.sec[0], backend.sec[1], backend.sec[2], backend.ionv[0], backend.ionv[1], backend.ionv[2],
                backend.stats, STATS_MCC, e_dim,
                electrons.r, electrons.z, backend.neutral_shape, 1 if backend.has_plume else 0, geometry.z_max_m,
                grid.dr_m, grid.dz_m, geometry.z_min_m, backend.nr, backend.nz, ELECTRON_MASS_KG * config.macro_weight,
                backend.ion.mass_kg * config.macro_weight, STATS_KE_BORN, STATS_PZ_BORN,
                spatial_flag, density_cell, *gas_moments,
                model.sink_iz if backend.spatial_on else backend.dummy_i64,
                model.sink_exc if backend.spatial_on else backend.dummy_i64,
                model.branching_units if backend.spatial_on else backend.dummy_i64, 1 << 20,
                0, backend.dummy_f64, backend.meta_table, backend.meta_points,
                mcc.table.energy_step_ev, mcc.table.energy_max_ev, 0.0, 0.0,
                backend.dummy_i64, backend.dummy_i64, STATS_STEPWISE, STATS_SUPERELASTIC,
                electrons.weight_mult, 1 if backend.weighted_particles else 0,
            ],
            device=dev,
        )
        wp.utils.array_scan(backend.ionize[:e_dim], backend.offsets[:e_dim], inclusive=False)
        wp.launch(
            spawn_kernel,
            dim=e_dim,
            inputs=[
                backend.ionize, backend.offsets, backend.slots, electrons.capacity, ions.capacity,
                electrons.r, electrons.z,
                backend.sec[0], backend.sec[1], backend.sec[2], backend.ionv[0], backend.ionv[1], backend.ionv[2],
                electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, electrons.charge_state,
                ions.r, ions.z, ions.vr, ions.vt, ions.vz, ions.alive_flags, ions.charge_state,
                backend.stats, STATS_OVERFLOW,
                grid.dr_m, grid.dz_m, geometry.z_min_m, backend.nr, backend.nz, FIXED_POINT_SCALE,
                backend.acc_i, 0, backend.d_ion,
                electrons.weight_mult, ions.weight_mult, 1 if backend.weighted_particles else 0,
            ],
            device=dev,
        )
        wp.launch(
            spawn_commit_kernel,
            dim=1,
            inputs=[backend.ionize, backend.offsets, backend.slots, electrons.capacity, ions.capacity],
            device=dev,
        )

    backend.acc_e.zero_()
    wp.launch(
        deposit_fixed_kernel,
        dim=e_dim,
        inputs=[
            electrons.r, electrons.z, electrons.alive_flags, backend.slots, 0,
            grid.dr_m, grid.dz_m, geometry.z_min_m, backend.nr, backend.nz, FIXED_POINT_SCALE, backend.acc_e,
        ],
        device=dev,
    )


def test_bridge_config_validation_and_roundtrip() -> None:
    """SuperParticleBridgeConfig validates types/bounds and round-trips via to_dict/from_dict."""
    default_cfg = SuperParticleBridgeConfig()
    assert default_cfg.enabled is False
    assert default_cfg.prefer_smem_tile is True
    assert default_cfg.fp32_compute is False
    assert default_cfg.birth_queue_capacity == 32768
    assert default_cfg.wall_queue_capacity == 32768

    custom = SuperParticleBridgeConfig(
        enabled=True,
        prefer_smem_tile=False,
        fp32_compute=True,
        birth_queue_capacity=4096,
        wall_queue_capacity=8192,
    )
    assert SuperParticleBridgeConfig.from_dict(custom.to_dict()) == custom

    with pytest.raises(PIC2DValidationError):
        SuperParticleBridgeConfig(birth_queue_capacity=0)
    with pytest.raises(PIC2DValidationError):
        SuperParticleBridgeConfig(wall_queue_capacity=-16)
    with pytest.raises(PIC2DValidationError):
        SuperParticleBridgeConfig(enabled=1)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        SuperParticleBridgeConfig(birth_queue_capacity=True)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        SuperParticleBridgeConfig.from_dict({"unknown_flag": True})


def test_can_accelerate_supported_and_fallback_reasons() -> None:
    """can_accelerate accepts CIC Boris/ECsim/spatial-MCC and rejects TSC/exact_angle cleanly."""
    # Supported: CIC Boris + Bohm + local ECDI + uniform MCC + dielectric wall
    sim_ok = _make_simulation(with_bohm=True, with_local_ecdi=True, with_mcc=True, with_dielectric=True)
    ok, reason = WarpSuperParticleBridge.can_accelerate(sim_ok.backend)
    assert ok is True
    assert reason == "ok"

    # Supported: CIC + spatial neutrals MCC
    sim_spatial = _make_simulation(
        with_mcc=True,
        with_spatial_neutrals=True,
        neutral_density_per_m3=2.0e21,
        with_dielectric=True,
    )
    ok_sp, reason_sp = WarpSuperParticleBridge.can_accelerate(sim_spatial.backend)
    assert ok_sp is True
    assert reason_sp == "ok"

    # Supported: CIC + exact ECsim midpoint
    ecsim_scheme = FieldSchemeConfig(
        gather="ec",
        semi_implicit_c=0.5,
        relax_explicit_stability_gates=True,
        ecsim_solver="mg",
        exact_ecsim=True,
        shape_order=1,
        pusher_mode="boris",
    )
    sim_ecsim = _make_simulation(field_scheme=ecsim_scheme)
    ok_ec, reason_ec = WarpSuperParticleBridge.can_accelerate(sim_ecsim.backend)
    assert ok_ec is True
    assert reason_ec == "ok"

    # Unsupported: TSC shape_order == 2
    tsc_scheme = FieldSchemeConfig(
        gather="ec",
        semi_implicit_c=0.5,
        relax_explicit_stability_gates=True,
        ecsim_solver="mg",
        shape_order=2,
        pusher_mode="boris",
    )
    sim_tsc = _make_simulation(field_scheme=tsc_scheme)
    ok_tsc, reason_tsc = WarpSuperParticleBridge.can_accelerate(sim_tsc.backend)
    assert ok_tsc is False
    assert "shape_order=2" in reason_tsc

    # Unsupported: magnetized exact_angle pusher without ECsim midpoint
    mag_scheme = FieldSchemeConfig(shape_order=1, pusher_mode="exact_angle")
    sim_mag = _make_simulation(field_scheme=mag_scheme)
    ok_mag, reason_mag = WarpSuperParticleBridge.can_accelerate(sim_mag.backend)
    assert ok_mag is False
    assert "pusher_mode" in reason_mag


@pytest.mark.parametrize("geometry_kind", ["straight", "diverging", "straight_plume"])
def test_attach_straight_and_diverging_with_full_physics(geometry_kind: str) -> None:
    """WarpSuperParticleBridge attaches cleanly to real WarpBackends (straight & diverging, Bohm+ECDI+MCC+dielectric)."""
    sim = _make_simulation(
        geometry_kind=geometry_kind,
        with_bohm=True,
        with_local_ecdi=True,
        with_mcc=True,
        with_dielectric=True,
        neutral_density_per_m3=2.0e21,
        electron_temperature_ev=25.0,
    )
    backend = sim.backend
    _solve_fields_once(backend)

    bridge = WarpSuperParticleBridge(
        backend,
        SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=True, birth_queue_capacity=8192, wall_queue_capacity=8192),
    )
    ok, reason = bridge.can_accelerate(backend)
    assert ok is True and reason == "ok"

    sp_cfg = bridge.super_config
    assert (sp_cfg.nr, sp_cfg.nz) == (16, 48)
    assert sp_cfg.bohm_enabled is True
    assert sp_cfg.use_local_alpha is True
    assert sp_cfg.mcc_enabled is True
    assert sp_cfg.nu_max == pytest.approx(backend.mcc.nu_max)
    assert sp_cfg.n_energy_bins == backend.table_points

    bridge.reset_interval(step=0)
    bridge.launch_fused_electron_step(backend, fixed_shape=False, fuse_deposit=True, flush_wall_charge=True)
    wp.synchronize_device(backend.device)

    stats = bridge.accumulate_stats_to_backend(backend)
    wp.synchronize_device(backend.device)
    assert bridge.last_kernel_variant == "fp64_smem_tile"
    assert stats["birth_overflow"] == 0.0
    assert stats["wall_overflow"] == 0.0
    assert stats["species_overflow"] == 0.0
    assert stats["invalid"] == 0.0
    assert stats["surviving"] > 0.0
    assert stats["mcc_candidates"] > 0.0

    # Verify stats were merged into backend.stats
    b_stats = backend.stats.numpy()
    assert b_stats[STATS_MCC + 0] == pytest.approx(stats["mcc_candidates"])
    assert b_stats[STATS_MCC + 3] == pytest.approx(stats["mcc_ionization"])
    assert b_stats[STATS_ANOMALOUS] == pytest.approx(stats["bohm_hits"])


def test_spatial_neutrals_mcc_fused_step_end_to_end() -> None:
    """WarpSuperParticleBridge reads backend.neutral_model.density and books sink_iz when spatial_on=True."""
    sim = _make_simulation(
        geometry_kind="diverging",
        with_bohm=True,
        with_local_ecdi=True,
        with_mcc=True,
        with_spatial_neutrals=True,
        with_dielectric=True,
        neutral_density_per_m3=8.0e21,
        density_per_m3=2.5e17,
        electron_temperature_ev=35.0,
        dt_s=2.5e-12,
        seed=808,
    )
    backend = sim.backend
    _solve_fields_once(backend)

    # Seed non-zero published neutral density field on device
    n_cells = backend.nr * backend.nz
    wp.copy(
        backend.neutral_model.density,
        wp.array(np.full(n_cells, 4.0e21, dtype=np.float64), dtype=wp.float64, device=backend.device),
    )
    backend.neutral_model.sink_iz.zero_()

    bridge = WarpSuperParticleBridge(
        backend,
        SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=True, birth_queue_capacity=4096, wall_queue_capacity=4096),
    )
    assert bridge.super_config.neutral_layout == 1
    assert bridge.super_config.mcc_enabled is True

    n_e0 = int(backend.slots.numpy()[0])
    n_i0 = int(backend.slots.numpy()[1])
    bridge.reset_interval(step=0)
    bridge.launch_fused_electron_step(backend, fixed_shape=False, fuse_deposit=True, flush_wall_charge=True)
    wp.synchronize_device(backend.device)

    stats = bridge.accumulate_stats_to_backend(backend)
    wp.synchronize_device(backend.device)
    assert stats["birth_overflow"] == 0.0
    assert stats["invalid"] == 0.0
    n_ion = int(stats["mcc_ionization"])
    assert n_ion > 0
    slots_after = backend.slots.numpy()
    assert int(slots_after[0]) == n_e0 + n_ion
    assert int(slots_after[1]) == n_i0 + n_ion
    # Verify ionization sinks were booked into backend.neutral_model.sink_iz
    sink_sum = float(np.sum(backend.neutral_model.sink_iz.numpy())) / float(1 << 20)
    assert sink_sum == pytest.approx(float(n_ion), abs=1e-6)


@pytest.mark.parametrize("geometry_kind", ["straight", "diverging"])
@pytest.mark.parametrize("prefer_smem_tile", [False, True])
def test_exact_fp64_push_and_deposit_parity_vs_warp_backend(geometry_kind: str, prefer_smem_tile: bool) -> None:
    """FP64 fused push + dielectric wall + charge deposit matches standard WarpBackend to < 1e-11."""
    sim_ref = _make_simulation(
        geometry_kind=geometry_kind,
        with_bohm=False,
        with_local_ecdi=False,
        with_mcc=False,
        with_dielectric=True,
        density_per_m3=2.0e17,
        electron_temperature_ev=20.0,
        seed=404,
    )
    sim_fused = _make_simulation(
        geometry_kind=geometry_kind,
        with_bohm=False,
        with_local_ecdi=False,
        with_mcc=False,
        with_dielectric=True,
        density_per_m3=2.0e17,
        electron_temperature_ev=20.0,
        seed=404,
    )
    b_ref = sim_ref.backend
    b_fused = sim_fused.backend

    _solve_fields_once(b_ref)
    _solve_fields_once(b_fused)
    b_ref.stats.zero_()
    b_fused.stats.zero_()

    # Reference standard WarpBackend electron path
    _launch_unfused_warp_electron_step(b_ref, fixed_shape=False, flush_wall_charge=True)
    wp.synchronize_device(b_ref.device)

    # Fused WarpSuperParticleBridge path
    bridge = WarpSuperParticleBridge(
        b_fused,
        SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=prefer_smem_tile),
    )
    bridge.reset_interval(step=0)
    bridge.launch_fused_electron_step(b_fused, fixed_shape=False, fuse_deposit=True, flush_wall_charge=True)
    wp.synchronize_device(b_fused.device)
    bridge_stats = bridge.accumulate_stats_to_backend(b_fused)
    wp.synchronize_device(b_fused.device)

    assert bridge.last_kernel_variant == ("fp64_smem_tile" if prefer_smem_tile else "fp64_warp_agg")

    e_ref = b_ref.species["e"]
    e_fus = b_fused.species["e"]
    n_e = int(e_ref.bound)
    assert n_e > 500

    alive_ref = e_ref.alive_flags.numpy()[:n_e]
    alive_fus = e_fus.alive_flags.numpy()[:n_e]
    np.testing.assert_array_equal(alive_fus, alive_ref)

    surv = alive_ref != 0
    assert int(np.sum(surv)) > 400
    assert np.max(np.abs(e_fus.r.numpy()[:n_e][surv] - e_ref.r.numpy()[:n_e][surv])) < 1e-11
    assert np.max(np.abs(e_fus.z.numpy()[:n_e][surv] - e_ref.z.numpy()[:n_e][surv])) < 1e-11

    v_scale = max(float(np.max(np.abs(e_ref.vr.numpy()[:n_e][surv]))), 1.0)
    assert np.max(np.abs(e_fus.vr.numpy()[:n_e][surv] - e_ref.vr.numpy()[:n_e][surv])) / v_scale < 1e-11
    assert np.max(np.abs(e_fus.vt.numpy()[:n_e][surv] - e_ref.vt.numpy()[:n_e][surv])) / v_scale < 1e-11
    assert np.max(np.abs(e_fus.vz.numpy()[:n_e][surv] - e_ref.vz.numpy()[:n_e][surv])) / v_scale < 1e-11

    # Exact charge deposit parity (< 1e-11)
    q_ref = b_ref.acc_e.numpy().astype(np.float64) / FIXED_POINT_SCALE
    q_fus = b_fused.acc_e.numpy().astype(np.float64) / FIXED_POINT_SCALE
    assert np.max(np.abs(q_fus - q_ref)) < 1e-11

    # Exact dielectric surface charge parity (< 1e-11)
    surf_ref = b_ref.surface.numpy()
    surf_fus = b_fused.surface.numpy()
    surf_scale = max(float(np.max(np.abs(surf_ref))), 1.0e-18)
    assert np.max(np.abs(surf_fus - surf_ref)) / surf_scale < 1e-11

    # Stats parity
    st_ref = b_ref.stats.numpy()
    st_fus = b_fused.stats.numpy()
    for k in range(3):
        assert int(st_fus[STATS_E_COUNTS + k]) == int(st_ref[STATS_E_COUNTS + k])
        assert int(st_fus[STATS_E_WCOUNTS + k]) == int(st_ref[STATS_E_WCOUNTS + k])
        assert st_fus[STATS_E_ENERGY + k] == pytest.approx(st_ref[STATS_E_ENERGY + k], rel=1e-11, abs=1e-24)
    assert st_fus[STATS_WORK] == pytest.approx(st_ref[STATS_WORK], rel=1e-11, abs=1e-24)
    assert st_fus[STATS_MAX_SPEED2] == pytest.approx(st_ref[STATS_MAX_SPEED2], rel=1e-11)
    assert st_fus[STATS_PZ_IMPULSE] == pytest.approx(st_ref[STATS_PZ_IMPULSE], rel=1e-11, abs=1e-30)
    assert bridge_stats["surviving"] == float(np.sum(surv))


def test_cuda_graph_capture_and_multistep_replay_with_bohm_ecdi_mcc() -> None:
    """wp.ScopedCapture captures launch_fused_electron_step and replays cleanly with Bohm/ECDI + MCC births."""
    sim = _make_simulation(
        geometry_kind="diverging",
        with_bohm=True,
        with_local_ecdi=True,
        with_mcc=True,
        with_dielectric=True,
        neutral_density_per_m3=8.0e21,
        density_per_m3=2.5e17,
        electron_temperature_ev=35.0,
        dt_s=2.5e-12,
        seed=707,
    )
    backend = sim.backend
    _solve_fields_once(backend)

    # Ensure generous capacity for 10 steps of high-rate ionization births
    e_sp = backend.species["e"]
    i_sp = backend.species["i"]
    n_e0 = int(backend.slots.numpy()[0])
    n_i0 = int(backend.slots.numpy()[1])
    assert n_e0 > 1000 and n_i0 == n_e0
    if e_sp.capacity < n_e0 + 8192:
        backend.species["e"] = backend._grow(e_sp, n_e0 + 8192)
    if i_sp.capacity < n_i0 + 8192:
        backend.species["i"] = backend._grow(i_sp, n_i0 + 8192)
    e_sp = backend.species["e"]
    i_sp = backend.species["i"]

    acc_i_before = float(np.sum(backend.acc_i.numpy())) / FIXED_POINT_SCALE

    bridge = WarpSuperParticleBridge(
        backend,
        SuperParticleBridgeConfig(
            enabled=True,
            prefer_smem_tile=True,
            birth_queue_capacity=4096,
            wall_queue_capacity=4096,
        ),
    )
    bridge.reset_interval(step=0)
    backend.stats.zero_()

    # Capture a single fixed-shape fused electron step into a CUDA graph
    with wp.ScopedCapture(device=backend.device) as capture:
        bridge.launch_fused_electron_step(backend, fixed_shape=True, fuse_deposit=True, flush_wall_charge=True)

    n_steps = 10
    for _ in range(n_steps):
        wp.capture_launch(capture.graph)
    wp.synchronize_device(backend.device)

    stats = bridge.accumulate_stats_to_backend(backend)
    wp.synchronize_device(backend.device)

    assert stats["birth_overflow"] == 0.0
    assert stats["wall_overflow"] == 0.0
    assert stats["species_overflow"] == 0.0
    assert stats["invalid"] == 0.0
    assert stats["bohm_hits"] > 0.0
    assert stats["mcc_ionization"] > 0.0

    n_ion = int(stats["mcc_ionization"])
    absorbed_e = int(stats["anode_count"] + stats["exit_count"] + stats["wall_count"])
    slots_after = backend.slots.numpy()
    assert int(slots_after[0]) == n_e0 + n_ion
    assert int(slots_after[1]) == n_i0 + n_ion

    # Exact particle-count conservation across 10 graph-replayed steps
    e_alive_after = int(np.sum(e_sp.alive_flags.numpy()[: int(slots_after[0])] != 0))
    i_alive_after = int(np.sum(i_sp.alive_flags.numpy()[: int(slots_after[1])] != 0))
    assert e_alive_after == n_e0 + n_ion - absorbed_e
    assert i_alive_after == n_i0 + n_ion

    # Exact fused charge conservation in acc_e (surviving + newborn electrons of final step) and acc_i (initial + all born ions)
    q_e_sum = float(np.sum(backend.acc_e.numpy())) / FIXED_POINT_SCALE
    q_i_sum = float(np.sum(backend.acc_i.numpy())) / FIXED_POINT_SCALE
    assert abs(q_e_sum - float(e_alive_after)) < 1e-8
    assert abs((q_i_sum - acc_i_before) - float(n_ion)) < 1e-8

    # Verify newborn ions and electrons have valid finite coordinates and velocities
    new_i_r = i_sp.r.numpy()[n_i0 : n_i0 + n_ion]
    new_i_z = i_sp.z.numpy()[n_i0 : n_i0 + n_ion]
    new_e_vr = e_sp.vr.numpy()[n_e0 : n_e0 + n_ion]
    assert np.all(np.isfinite(new_i_r)) and np.all(new_i_r >= 0.0)
    assert np.all(np.isfinite(new_i_z))
    assert np.all(np.isfinite(new_e_vr))

    # Verify reset_interval clears all per-interval stats and overflow counters
    bridge.reset_interval()
    wp.synchronize_device(backend.device)
    assert float(np.sum(np.abs(bridge.buffers.stats.numpy()))) == 0.0
    assert int(bridge.buffers.birth_overflow.numpy()[0]) == 0
    assert int(bridge.buffers.wall_queue_overflow.numpy()[0]) == 0
    assert int(bridge._species_overflow.numpy()[0]) == 0


def test_fail_closed_overflow_detection_on_warp_backend() -> None:
    """accumulate_stats_to_backend raises PIC2DValidationError when birth queue overflows."""
    sim = _make_simulation(
        geometry_kind="straight",
        with_mcc=True,
        with_dielectric=True,
        neutral_density_per_m3=2.0e22,
        density_per_m3=3.0e17,
        electron_temperature_ev=45.0,
        dt_s=4.0e-12,
        seed=909,
    )
    backend = sim.backend
    _solve_fields_once(backend)

    # Tiny birth queue capacity guarantees overflow in 1 step
    bridge = WarpSuperParticleBridge(
        backend,
        SuperParticleBridgeConfig(enabled=True, birth_queue_capacity=2, wall_queue_capacity=4096),
    )
    bridge.reset_interval(step=0)
    bridge.launch_fused_electron_step(backend, fixed_shape=False, fuse_deposit=True)
    wp.synchronize_device(backend.device)

    with pytest.raises(PIC2DValidationError, match="birth queue overflowed"):
        bridge.accumulate_stats_to_backend(backend)


def test_microbenchmark_fused_bridge_vs_unfused_warp_backend() -> None:
    """Micro-benchmark fused WarpSuperParticleBridge vs unfused WarpBackend electron kernels."""
    # Realistic production particle density (~45k macro-electrons on 16x48 grid) with Bohm + ECDI + MCC
    common_kwargs = dict(
        geometry_kind="diverging",
        with_bohm=True,
        with_local_ecdi=True,
        with_mcc=True,
        with_dielectric=True,
        neutral_density_per_m3=5.0e20,
        density_per_m3=5.0e17,
        electron_temperature_ev=18.0,
        macro_weight=1.0e5,
        dt_s=1.0e-12,
        seed=2026,
        device_sync_steps=120,
    )
    sim_unfused = _make_simulation(**common_kwargs)
    sim_fused = _make_simulation(**common_kwargs)
    b_unfused = sim_unfused.backend
    b_fused = sim_fused.backend

    _solve_fields_once(b_unfused)
    _solve_fields_once(b_fused)

    n_e = int(b_fused.slots.numpy()[0])
    assert n_e >= 10_000

    # Ensure equal capacity on both backends for fair fixed-shape CUDA graph benchmark
    target_cap = max(b_unfused.species["e"].capacity, b_fused.species["e"].capacity, n_e + 16384)
    for b in (b_unfused, b_fused):
        b.species["e"] = b._grow(b.species["e"], target_cap)
        b.species["i"] = b._grow(b.species["i"], target_cap)
        b._ensure_scratch(target_cap)

    # Warm up Warp modules before capture
    _launch_unfused_warp_electron_step(b_unfused, fixed_shape=True)
    wp.synchronize_device(b_unfused.device)

    bridge = WarpSuperParticleBridge(
        b_fused,
        SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=True, birth_queue_capacity=16384, wall_queue_capacity=16384),
    )
    bridge.launch_fused_electron_step(b_fused, fixed_shape=True, fuse_deposit=True)
    wp.synchronize_device(b_fused.device)

    # Capture both paths into CUDA graphs
    with wp.ScopedCapture(device=b_unfused.device) as cap_unfused:
        _launch_unfused_warp_electron_step(b_unfused, fixed_shape=True)
    with wp.ScopedCapture(device=b_fused.device) as cap_fused:
        bridge.launch_fused_electron_step(b_fused, fixed_shape=True, fuse_deposit=True)

    # Reset particle slots & warm up captured graphs
    n_warmup = 10
    n_iters = 80
    for _ in range(n_warmup):
        wp.capture_launch(cap_unfused.graph)
    wp.synchronize_device(b_unfused.device)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        wp.capture_launch(cap_unfused.graph)
    wp.synchronize_device(b_unfused.device)
    unfused_us = (time.perf_counter() - t0) * 1.0e6 / n_iters

    for _ in range(n_warmup):
        wp.capture_launch(cap_fused.graph)
    wp.synchronize_device(b_fused.device)

    t1 = time.perf_counter()
    for _ in range(n_iters):
        wp.capture_launch(cap_fused.graph)
    wp.synchronize_device(b_fused.device)
    fused_us = (time.perf_counter() - t1) * 1.0e6 / n_iters

    speedup = unfused_us / max(fused_us, 1e-9)
    print(
        f"\n[W1 Super-Kernel Micro-Benchmark | N_e={n_e}, 16x48 diverging, Bohm+ECDI+MCC+Deposit] "
        f"unfused={unfused_us:.2f} us/step, fused={fused_us:.2f} us/step, "
        f"speedup={speedup:.2f}x (variant={bridge.last_kernel_variant})"
    )
    assert unfused_us > 0.0 and fused_us > 0.0
    assert speedup > 1.0
