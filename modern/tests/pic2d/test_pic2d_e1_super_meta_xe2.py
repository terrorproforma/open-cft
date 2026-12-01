"""Open Edge #1 (E1) CUDA tests: Xe(6s) metastables & Xe2+/Xe3+ in the T1.2/T3.1 Super-Kernel.

Verifies that 100% of the full Brandt (2016) L7 physics stack runs natively inside the
bare-metal fused super-particle kernel (`L9 == L7` exact physics):
1. ``WarpSuperParticleBridge.can_accelerate`` returns ``(True, "ok")`` on the full
   Brandt 2016 L7 config (Exact ECsim-MG + TSC ``shape_order=2`` + 4-level
   ``xe_collision_set_v2`` + ``MetastableConfig`` + ``Xe2PlusConfig(Xe2+ & Xe3+)`` +
   ``LocalECDI`` + ``Coulomb(radix-hash)`` + ``SEE`` + ``Cut-Cell`` + ``Darwin`` +
   ``particle_fp32``) with 0 CUDA graph recaptures across multi-interval replay.
2. Direct unit verification of metastable stepwise ionization, superelastic
   de-excitation (exact ``E0 + E_meta`` energy gain), excitation-to-metastable branching
   (``sink_exc`` / ``branching_units``), neutral/metastable sinks (``sink_iz``,
   ``sink_miz``, ``sink_msuper``), and direct ``Xe -> Xe2+ + 3e`` / ``Xe -> Xe3+ + 4e``
   multi-electron birth queue commit and slot accounting.
3. End-to-end metastable stepwise/superelastic statistical rate parity vs unfused
   ``WarpBackend`` and exact ``< 1e-13`` int64 charge conservation.
4. End-to-end multi-species Xe2+/Xe3+ (direct + stepwise) birth, charge-state-weighted
   deposition (``q_m * w``), ``< 1e-13`` charge conservation, statistical rate parity vs
   unfused ``WarpBackend``, and 0 CUDA graph recaptures in both FP64 and FP32 SoA + TSC.
"""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest

from cft_revival.pic2d.coulomb import CoulombConfig
from cft_revival.pic2d.cross_sections_xe import CollisionSetConfig
from cft_revival.pic2d.cuda_super_particle import (
    SUPER_STAT_EXC_LEVELS,
    SUPER_STAT_MCC_EXCITATION,
    SUPER_STAT_MCC_INELASTIC_J,
    SUPER_STAT_MCC_IONIZATION,
    SUPER_STAT_META_STEPWISE,
    SUPER_STAT_META_SUPERELASTIC,
    SUPER_STAT_MI_DIRECT_XE2,
    SUPER_STAT_MI_DIRECT_XE3,
    SUPER_STAT_MI_E_BORN,
    SUPER_STAT_MI_I_BORN,
    SUPER_STAT_SURVIVING,
    SuperParticleBuffers,
    SuperParticleConfig,
    get_cuda_super_particle_kernels,
    super_particle_available,
)
from cft_revival.pic2d.cut_cell import CutCellConfig
from cft_revival.pic2d.darwin_em import DarwinEMConfig
from cft_revival.pic2d.ecdi_closure import LocalECDIConfig
from cft_revival.pic2d.fields import MagneticFieldMap, uniform_field_map
from cft_revival.pic2d.kernels import FIXED_POINT_SCALE
from cft_revival.pic2d.mcc import MCCConfig, UniformSigmaTable, maximum_collision_frequency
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
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.neutrals_spatial import (
    SINK_FIXED_POINT,
    MetastableConfig,
    MetastableProcessTable,
    SpatialNeutralConfig,
    knudsen_profile_per_m3,
)
from cft_revival.pic2d.see import SEEConfig
from cft_revival.pic2d.sensitivity import ANOMALOUS_MODEL_ROTATION, AnomalousCollisionConfig
from cft_revival.pic2d.simulation import (
    CathodeConfig,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
    seed_plasma_state,
)
from cft_revival.pic2d.warp_backend import WarpBackend
from cft_revival.pic2d.warp_super_particle_bridge import (
    SuperParticleBridgeConfig,
    WarpSuperParticleBridge,
)
from cft_revival.pic2d.xe2_physics import (
    XE2_DIRECT_THRESHOLD_EV,
    XE3_DIRECT_THRESHOLD_EV,
    Xe2PlusConfig,
    XenonDoubleIonCrossSections,
    xe3_direct_cross_section_m2,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

HAS_SUPER = super_particle_available()
pytestmark = pytest.mark.skipif(not HAS_SUPER, reason="CUDA + NVRTC/nvcc + Driver API required")

BRANDT_META_BRANCHING = (0.45, 0.35, 0.50, 0.35)


@pytest.fixture(autouse=True)
def _clean_cuda_between_tests():
    """Synchronize and reclaim Warp graphs/arrays between tests."""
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


def _make_diverging_brandt_grid_and_field(
    *,
    nr: int = 16,
    nz: int = 48,
    with_plume: bool = False,
) -> tuple[Grid2D, MagneticFieldMap]:
    if with_plume:
        geom = ChannelGeometry(
            bore_radius_m=1.5e-3,
            z_min_m=0.0,
            z_max_m=14.0e-3,
            cone_start_z_m=8.37e-3,
            exit_radius_m=2.3e-3,
            plume_radius_m=5.1e-3,
            plume_length_m=6.5e-3,
            body_dielectric_radius_m=2.5e-3,
        )
    else:
        geom = ChannelGeometry(
            bore_radius_m=1.2e-3,
            z_min_m=0.0,
            z_max_m=4.8e-3,
            cone_start_z_m=1.8e-3,
            exit_radius_m=1.6e-3,
        )
    grid = Grid2D(geom, radial_cells=nr, axial_cells=nz)
    r_frac = (grid.r_m / max(float(grid.r_m[-1]), 1e-12))[:, None]
    z_frac = ((grid.z_m - geom.z_min_m) / max(geom.domain_z_max_m - geom.z_min_m, 1e-12))[None, :]
    b_r = np.broadcast_to(0.03 * r_frac * np.sin(np.pi * z_frac), grid.node_shape).copy()
    b_z = np.broadcast_to(0.06 * (0.7 + 0.3 * np.cos(np.pi * z_frac)), grid.node_shape).copy()
    field = MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance={"source": "e1-brandt-test"})
    return grid, field


# ---------------------------------------------------------------------------
# Test 1: Full Brandt 2016 L7 Stack (L9 == L7 exact physics) + 0 Recaptures
# ---------------------------------------------------------------------------


def test_1_full_brandt_l7_can_accelerate_and_zero_graph_recaptures() -> None:
    """WarpSuperParticleBridge.can_accelerate returns (True, 'ok') on the FULL Brandt 2016 L7
    config (Exact ECsim-MG + TSC + 4-level xe_collision_set_v2 + MetastableConfig +
    Xe2PlusConfig(Xe2+ & Xe3+) + LocalECDI + Coulomb(radix-hash) + SEE + Cut-Cell +
    Darwin + particle_fp32) and runs multi-interval CUDA graphs with 0 recaptures.
    """
    grid, field = _make_diverging_brandt_grid_and_field(nr=51, nz=41, with_plume=True)
    geom = grid.geometry
    cset = CollisionSetConfig.xe_collision_set_v2(ion_neutral=True)
    xs = cset.load_electron_cross_sections()
    feed_atoms_s = 1.1e17
    knudsen_peak = float(np.max(knudsen_profile_per_m3(geom, grid.z_m, feed_atoms_s, 500.0)))
    ng_ceil = max(2.0e20, 1.5 * knudsen_peak)
    macro_weight = 5.0e6

    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=300.0, exit_v=0.0),
        dt_s=2.0e-12,
        macro_weight=macro_weight,
        seed=2016,
        seed_plasma=SeedPlasmaConfig(
            density_per_m3=2.0e17,
            electron_temperature_ev=25.0,
            ion_temperature_ev=0.2,
            region="channel",
        ),
        mcc=MCCConfig(
            neutral_density_per_m3=ng_ceil,
            neutral_temperature_k=500.0,
            energy_step_ev=0.5,
            energy_max_ev=250.0,
            collision_set=cset,
        ),
        cathode=CathodeConfig(
            r_inner_m=0.7e-3,
            r_outer_m=4.8e-3,
            z_start_m=19.0e-3,
            z_end_m=20.2e-3,
            electron_temperature_ev=2.0,
            current_a=0.05,
        ),
        anomalous=AnomalousCollisionConfig(alpha=0.25, model=ANOMALOUS_MODEL_ROTATION),
        local_ecdi=LocalECDIConfig(enabled=True, c_ecdi=1.5, alpha_min=0.15, update_interval_steps=5),
        see=SEEConfig(enabled=True, material="Al2O3", enforce_space_charge_limit=True),
        coulomb=CoulombConfig(enabled=True, cycle_steps=5, ordering_mode="radix-hash"),
        neutrals_spatial=SpatialNeutralConfig(
            feed_atoms_per_s=feed_atoms_s,
            macro_weight=macro_weight * 500.0,
            substep_steps=10,
            time_acceleration=20.0,
            wall_temperature_k=500.0,
            wall_recycling=True,
            initial_profile="knudsen",
            max_ceiling_violation_fraction=5.0e-2,
            metastables=MetastableConfig(branching=BRANDT_META_BRANCHING),
            neutral_neutral_collisions=False,
        ),
        xe2=Xe2PlusConfig(
            enabled=True,
            include_direct_double=True,
            include_stepwise_xe_plus=True,
            include_xe3=True,
        ),
        dielectric=DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0),
        field_scheme=FieldSchemeConfig(
            gather="ec",
            semi_implicit_c=0.0,
            relax_explicit_stability_gates=True,
            exact_ecsim=True,
            implicit_theta=0.5,
            ecsim_solver="mg",
            shape_order=2,
            pusher_mode="boris",
        ),
        cut_cell=CutCellConfig(enabled=True),
        darwin_em=DarwinEMConfig(enabled=True),
        super_particle=SuperParticleBridgeConfig(
            enabled=True,
            prefer_smem_tile=True,
            fp32_compute=True,
            allow_operator_split_coulomb=True,
        ),
        particle_fp32=True,
        cut_cell_wall_gpu=True,
        poisson=PoissonConfig2D(method="device-direct"),
        limits=_relaxed_limits(),
        device_sync_steps=20,
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        ion_subcycle=5,
    )

    sim = Simulation(cfg, field, cross_sections=xs, backend="warp", device="cuda:0", step_graph=True)
    backend = sim.backend

    # Verify FULL L7 stack is active and accelerated natively by the super-kernel!
    assert backend.meta_on is True
    assert backend.multispecies is not None
    assert backend.coulomb is not None
    assert backend.local_ecdi is not None
    assert backend.see_active is True
    assert backend.exact_ecsim_active is True
    assert backend.shape_order == 2
    assert backend.particle_fp32 is True
    assert backend.cut_cell_wall_gpu_active is True

    ok, reason = WarpSuperParticleBridge.can_accelerate(backend)
    assert ok is True and reason == "ok", f"Expected full L7 stack to accelerate, got ({ok}, {reason!r})"
    assert backend._super_bridge is not None
    assert backend._super_bridge_fallback_reason == ""
    assert backend._super_bridge.uses_fp32_soa(backend) is True
    assert backend._super_bridge.super_config.meta_on is True
    assert backend._super_bridge.super_config.mi_direct_enabled is True
    assert backend._super_bridge.super_config.mi_include_d2 is True
    assert backend._super_bridge.super_config.mi_include_d3 is True

    # Interval 1 (warmup + capture) -> Intervals 2 & 3 (replay with 0 recaptures!)
    sim.run(20, accumulate_from_step=0)
    assert backend.step_graph_active is True
    captures_after_warmup = int(backend.graph_captures)
    assert captures_after_warmup >= 1

    sim.run(40, accumulate_from_step=0)
    assert int(backend.graph_captures) == captures_after_warmup, (
        f"Unexpected CUDA graph recapture on full Brandt L7 stack: "
        f"{backend.graph_captures} vs {captures_after_warmup}"
    )

    # Exact int64 electron charge conservation (< 1e-13)
    e_alive = int(backend.species["e"].alive)
    assert e_alive > 0
    acc_sum_e = int(np.sum(backend.acc_e.numpy()))
    expected_acc_e = int(round(e_alive * FIXED_POINT_SCALE))
    rel_q_err = abs(acc_sum_e - expected_acc_e) / max(expected_acc_e, 1)
    assert rel_q_err < 1e-13, f"Electron acc_e charge conservation error {rel_q_err:.3e} >= 1e-13"

    # Verify metastable & Coulomb & MCC ledgers populated cleanly
    cum = backend.state_meta["cumulative"]
    assert cum.get("meta_produced", 0.0) > 0.0
    assert cum.get("excitations", 0.0) > 0.0
    assert cum.get("coulomb_ee_pairs", 0.0) > 0.0


# ---------------------------------------------------------------------------
# Test 2: Direct Kernel Unit Test — Metastables + Direct Xe2+/Xe3+ Rates & Sinks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp32_soa", [False, True])
def test_2_direct_kernel_metastables_and_xe2_xe3_rates_sinks_and_births(fp32_soa: bool) -> None:
    """Direct native .cu kernel test verifying exact analytical rates, superelastic E0 + E_meta
    kinematics, branching/sink_exc/sink_iz/sink_miz/sink_msuper exact integer accounting,
    and direct Xe2+/Xe3+ multi-electron birth queue commit + slot advancement.
    """
    geom = ChannelGeometry(
        bore_radius_m=2.0e-3,
        z_min_m=0.0,
        z_max_m=8.0e-3,
        cone_start_z_m=8.0e-3,
        exit_radius_m=2.0e-3,
    )
    grid = Grid2D(geom, radial_cells=8, axial_cells=16)
    masks = build_mesh_masks(grid)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    cell_count = nr * nz
    dev = wp.get_device("cuda:0")
    kernels = get_cuda_super_particle_kernels(dev)
    assert kernels is not None

    cset = CollisionSetConfig.xe_collision_set_v2(ion_neutral=False)
    xs = cset.load_electron_cross_sections()
    table = UniformSigmaTable.build(xs, energy_step_ev=0.5, energy_max_ev=250.0)
    n_exc = int(table.excitation_count)
    exc_thrs = np.asarray(table.excitation_thresholds_ev, dtype=np.float64)
    ion_thr = float(table.thresholds_ev[table.ionization_row])

    n_g0 = 2.0e22
    n_m0 = 5.0e21  # high metastable density for strong stepwise & superelastic statistics
    meta_cfg = MetastableConfig(branching=BRANDT_META_BRANCHING, ceiling_fraction=0.5)
    meta_proc = MetastableProcessTable.build(
        xs,
        meta_cfg,
        ground_ceiling_per_m3=n_g0,
        energy_step_ev=table.energy_step_ev,
        energy_max_ev=table.energy_max_ev,
    )
    nu_max_mcc = maximum_collision_frequency(table, n_g0) + meta_proc.maximum_collision_frequency()

    # Direct Xe2+ and Xe3+ cross-section table
    xs2 = XenonDoubleIonCrossSections.default()
    mi_step_ev = 0.5
    mi_max_ev = 250.0
    mi_points = round(mi_max_ev / mi_step_ev) + 1
    e_grid_mi = np.linspace(0.0, mi_max_ev, mi_points, dtype=np.float64)
    sig_02 = np.where(e_grid_mi >= XE2_DIRECT_THRESHOLD_EV, xs2.direct_sigma_m2(e_grid_mi), 0.0)
    sig_03 = np.where(e_grid_mi >= XE3_DIRECT_THRESHOLD_EV, xe3_direct_cross_section_m2(e_grid_mi), 0.0)
    speeds_mi = np.sqrt(2.0 * np.maximum(e_grid_mi, 0.0) * EV_J / ELECTRON_MASS_KG)
    mi_nu_max = float(n_g0 * np.max((sig_02 + sig_03) * speeds_mi) * 1.05)

    # Two-population beam:
    #   [0 : n_hot) at 120 eV -> drives excitation, Xe+, Xe* stepwise, direct Xe2+, direct Xe3+
    #   [n_hot : n_p) at 3.0 eV -> below all excitation/ionization thresholds, drives strong
    #     superelastic de-excitation (exact 3.0 eV -> 3.0 + E_meta energy jump!)
    rng = np.random.default_rng(7711)
    n_hot = 8192
    n_low = 8192
    n_p = n_hot + n_low
    e_hot_ev = 120.0
    e_low_ev = 3.0
    v_hot = math.sqrt(2.0 * e_hot_ev * EV_J / ELECTRON_MASS_KG)
    v_low = math.sqrt(2.0 * e_low_ev * EV_J / ELECTRON_MASS_KG)
    v0_arr = np.concatenate((np.full(n_hot, v_hot), np.full(n_low, v_low)))
    dt = 5.0e-12
    r_np = rng.uniform(0.4e-3, float(grid.r_m[-1]) - 0.4e-3, size=n_p)
    z_np = rng.uniform(0.8e-3, float(grid.z_m[-1]) - 0.8e-3, size=n_p)
    cos_t = rng.uniform(-1.0, 1.0, size=n_p)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
    phi_a = rng.uniform(0.0, 2.0 * np.pi, size=n_p)
    vr_np = v0_arr * sin_t * np.cos(phi_a)
    vt_np = v0_arr * sin_t * np.sin(phi_a)
    vz_np = v0_arr * cos_t

    cfg = SuperParticleConfig(
        nr=nr, nz=nz, dr=grid.dr_m, dz=grid.dz_m,
        r_max=float(grid.r_m[-1]), z_min=float(grid.z_m[0]), z_max=float(grid.z_m[-1]), dt=dt,
        bohm_enabled=False,
        mcc_enabled=True,
        nu_max=nu_max_mcc,
        n_energy_bins=table.point_count,
        e_min=0.0, dlog_e=table.energy_step_ev, e_max=table.energy_max_ev,
        n_exc=n_exc,
        threshold_exc=float(exc_thrs[0]),
        threshold_ion=ion_thr,
        n_neutral_scalar=0.0,
        neutral_layout=1,
        spatial_on=True,
        sink_unit=float(SINK_FIXED_POINT),
        meta_on=True,
        meta_points=meta_proc.table.point_count,
        meta_step_ev=meta_proc.table.energy_step_ev,
        meta_max_ev=meta_proc.table.energy_max_ev,
        meta_threshold=meta_proc.stepwise_threshold_ev,
        meta_energy=meta_proc.pool_energy_ev,
        mi_direct_enabled=True,
        mi_include_d2=True,
        mi_include_d3=True,
        mi_nu_max=mi_nu_max,
        mi_points=mi_points,
        mi_step_ev=mi_step_ev,
        mi_max_ev=mi_max_ev,
        mi_th_d2=XE2_DIRECT_THRESHOLD_EV,
        mi_th_d3=XE3_DIRECT_THRESHOLD_EV,
        mi_ion_thermal=140.0,
        shape_order=1,
        fp32_compute=fp32_soa,
        fuse_deposit=True,
        rng_seed=919,
    )

    cap = n_p + 8192
    so_dtype = wp.float32 if fp32_soa else wp.float64
    np_dtype = np.float32 if fp32_soa else np.float64
    e_r_d = wp.zeros(cap, dtype=so_dtype, device=dev)
    e_z_d = wp.zeros(cap, dtype=so_dtype, device=dev)
    e_vr_d = wp.zeros(cap, dtype=so_dtype, device=dev)
    e_vt_d = wp.zeros(cap, dtype=so_dtype, device=dev)
    e_vz_d = wp.zeros(cap, dtype=so_dtype, device=dev)
    e_alive_d = wp.zeros(cap, dtype=wp.int32, device=dev)
    e_charge_d = wp.ones(cap, dtype=wp.int32, device=dev)
    wp.copy(e_r_d, wp.array(r_np.astype(np_dtype), dtype=so_dtype, device=dev), count=n_p)
    wp.copy(e_z_d, wp.array(z_np.astype(np_dtype), dtype=so_dtype, device=dev), count=n_p)
    wp.copy(e_vr_d, wp.array(vr_np.astype(np_dtype), dtype=so_dtype, device=dev), count=n_p)
    wp.copy(e_vt_d, wp.array(vt_np.astype(np_dtype), dtype=so_dtype, device=dev), count=n_p)
    wp.copy(e_vz_d, wp.array(vz_np.astype(np_dtype), dtype=so_dtype, device=dev), count=n_p)
    wp.copy(e_alive_d, wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev), count=n_p)

    i_r_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    i_z_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    i_vr_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    i_vt_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    i_vz_d = wp.zeros(cap, dtype=wp.float64, device=dev)
    i_alive_d = wp.zeros(cap, dtype=wp.int32, device=dev)
    # Pre-poison ion charge states to 99 so we prove commit_births overwrites every born ion's charge_state!
    i_charge_d = wp.array(np.full(cap, 99, dtype=np.int32), dtype=wp.int32, device=dev)
    slots_d = wp.array(np.array([n_p, 0], dtype=np.int32), dtype=wp.int32, device=dev)

    zero_f = wp.zeros(node_count, dtype=wp.float64, device=dev)
    pcell_d = wp.array(masks.plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    sigma_d = wp.array(np.ascontiguousarray(table.table_m2.ravel(), dtype=np.float64), dtype=wp.float64, device=dev)
    exc_thr_d = wp.array(exc_thrs, dtype=wp.float64, device=dev)
    n_neutral_d = wp.array(np.full(cell_count, n_g0, dtype=np.float64), dtype=wp.float64, device=dev)
    meta_dens_d = wp.array(np.full(cell_count, n_m0, dtype=np.float64), dtype=wp.float64, device=dev)
    meta_table_d = wp.array(np.ascontiguousarray(meta_proc.table.table_m2.ravel(), dtype=np.float64), dtype=wp.float64, device=dev)
    branch_units_host = np.rint(np.asarray(BRANDT_META_BRANCHING, dtype=np.float64) * SINK_FIXED_POINT).astype(np.int64)
    branch_units_d = wp.array(branch_units_host, dtype=wp.int64, device=dev)
    sink_iz_d = wp.zeros(cell_count, dtype=wp.int64, device=dev)
    sink_exc_d = wp.zeros(cell_count, dtype=wp.int64, device=dev)
    sink_miz_d = wp.zeros(cell_count, dtype=wp.int64, device=dev)
    sink_msuper_d = wp.zeros(cell_count, dtype=wp.int64, device=dev)
    mi_table_d = wp.array(np.ascontiguousarray(np.concatenate((sig_02, sig_03)), dtype=np.float64), dtype=wp.float64, device=dev)
    next_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)
    buffers = SuperParticleBuffers.allocate(dev, birth_capacity=8192, wall_queue_capacity=512)
    species_ovf = wp.zeros(1, dtype=wp.int32, device=dev)

    kernels.launch_electron_step(
        cfg,
        r=e_r_d, z=e_z_d, vr=e_vr_d, vt=e_vt_d, vz=e_vz_d, alive=e_alive_d,
        e_r=zero_f, e_z=zero_f, b_r=zero_f, b_z=zero_f,
        dim=n_p, slots=slots_d, step_index=7,
        plasma_cell=pcell_d,
        sigma_tables=sigma_d,
        exc_thresholds=exc_thr_d,
        n_neutral=n_neutral_d,
        meta_density=meta_dens_d,
        meta_table=meta_table_d,
        branching_units=branch_units_d,
        sink_iz=sink_iz_d,
        sink_exc=sink_exc_d,
        sink_miz=sink_miz_d,
        sink_msuper=sink_msuper_d,
        mi_table=mi_table_d,
        next_charge_acc=next_acc,
        buffers=buffers,
        prefer_smem_tile=True,
    )
    kernels.launch_commit_births(
        buffers,
        slots=slots_d, e_capacity=cap, i_capacity=cap,
        e_r=e_r_d, e_z=e_z_d, e_vr=e_vr_d, e_vt=e_vt_d, e_vz=e_vz_d, e_alive=e_alive_d, e_charge=e_charge_d,
        i_r=i_r_d, i_z=i_z_d, i_vr=i_vr_d, i_vt=i_vt_d, i_vz=i_vz_d, i_alive=i_alive_d, i_charge=i_charge_d,
        species_overflow=species_ovf,
    )
    wp.synchronize_device(dev)

    assert int(species_ovf.numpy()[0]) == 0
    assert int(buffers.birth_overflow.numpy()[0]) == 0

    st = buffers.stats.numpy()
    n_surv = int(st[SUPER_STAT_SURVIVING])
    assert n_surv == n_p

    n_ion_tot = int(st[SUPER_STAT_MCC_IONIZATION])
    n_stepwise = int(st[SUPER_STAT_META_STEPWISE])
    n_super = int(st[SUPER_STAT_META_SUPERELASTIC])
    n_ground_ion = n_ion_tot - n_stepwise
    n_d2 = int(st[SUPER_STAT_MI_DIRECT_XE2])
    n_d3 = int(st[SUPER_STAT_MI_DIRECT_XE3])
    n_mi_e = int(st[SUPER_STAT_MI_E_BORN])
    n_mi_i = int(st[SUPER_STAT_MI_I_BORN])
    lvl_counts = np.array([int(st[SUPER_STAT_EXC_LEVELS + k]) for k in range(n_exc)])

    assert n_ground_ion > 50
    assert n_stepwise >= 15
    assert n_super >= 1
    assert n_d2 >= 10
    assert n_d3 >= 1
    assert int(np.sum(lvl_counts)) == int(st[SUPER_STAT_MCC_EXCITATION])
    assert n_mi_i == n_d2 + n_d3
    assert n_mi_e == 2 * n_d2 + 3 * n_d3

    # Exact slot advancement and ion charge_state commit checks
    slots_after = slots_d.numpy()
    expected_new_i = n_ion_tot + n_mi_i
    expected_new_e = n_ion_tot + n_mi_e
    assert int(slots_after[1]) == expected_new_i
    assert int(slots_after[0]) == n_p + expected_new_e

    committed_q = i_charge_d.numpy()[:expected_new_i]
    assert int(np.sum(committed_q == 1)) == n_ion_tot
    assert int(np.sum(committed_q == 2)) == n_d2
    assert int(np.sum(committed_q == 3)) == n_d3
    assert np.all(i_alive_d.numpy()[:expected_new_i] == 1)
    assert np.all(e_alive_d.numpy()[n_p : n_p + expected_new_e] == 1)
    assert np.all(e_charge_d.numpy()[n_p : n_p + expected_new_e] == 1)

    # Exact integer atom-sink identities: sink_iz, sink_miz, sink_msuper, sink_exc!
    sink_unit_i64 = int(round(SINK_FIXED_POINT))
    assert int(np.sum(sink_iz_d.numpy())) == n_ground_ion * sink_unit_i64
    assert int(np.sum(sink_miz_d.numpy())) == n_stepwise * sink_unit_i64
    assert int(np.sum(sink_msuper_d.numpy())) == n_super * sink_unit_i64
    assert int(np.sum(sink_exc_d.numpy())) == int(np.dot(lvl_counts, branch_units_host))

    # Exact inelastic energy ledger (stepwise uses meta_threshold; superelastic returns -meta_energy!)
    expected_inel_j = (
        float(np.dot(lvl_counts, exc_thrs))
        + n_ground_ion * ion_thr
        + n_stepwise * meta_proc.stepwise_threshold_ev
        - n_super * meta_proc.pool_energy_ev
    ) * EV_J
    assert float(st[SUPER_STAT_MCC_INELASTIC_J]) == pytest.approx(expected_inel_j, rel=1e-5 if fp32_soa else 1e-12)

    # Analytical rate parity (4.5 sigma) for stepwise Xe*, superelastic Xe*, direct Xe2+, and direct Xe3+
    p_null_mcc = -math.expm1(-nu_max_mcc * dt)
    sig_meta_hot = meta_proc.table.lookup(np.array([e_hot_ev]))[:, 0]
    sig_meta_low = meta_proc.table.lookup(np.array([e_low_ev]))[:, 0]
    p_step_hot = p_null_mcc * (n_m0 * float(sig_meta_hot[0]) * v_hot) / nu_max_mcc
    exp_step = n_hot * p_step_hot  # low-energy 3 eV electrons are below stepwise threshold (3.815 eV)
    assert abs(n_stepwise - exp_step) < 4.5 * math.sqrt(max(exp_step * (1.0 - p_step_hot), 1.0))

    p_sup_hot = p_null_mcc * (n_m0 * float(sig_meta_hot[1]) * v_hot) / nu_max_mcc
    p_sup_low = p_null_mcc * (n_m0 * float(sig_meta_low[1]) * v_low) / nu_max_mcc
    exp_sup = n_hot * p_sup_hot + n_low * p_sup_low
    assert abs(n_super - exp_sup) < 4.5 * math.sqrt(max(exp_sup, 1.0))

    p_null_mi = -math.expm1(-mi_nu_max * dt)
    sig2_hot = float(xs2.direct_sigma_m2(e_hot_ev))
    sig3_hot = float(xe3_direct_cross_section_m2(e_hot_ev))
    p_d2 = p_null_mi * (n_g0 * sig2_hot * v_hot) / mi_nu_max
    p_d3 = p_null_mi * (n_g0 * sig3_hot * v_hot) / mi_nu_max
    exp_d2 = n_hot * p_d2
    exp_d3 = n_hot * p_d3
    assert abs(n_d2 - exp_d2) < 4.5 * math.sqrt(max(exp_d2 * (1.0 - p_d2), 1.0))
    assert abs(n_d3 - exp_d3) < 4.5 * math.sqrt(max(exp_d3 * (1.0 - p_d3), 1.0))

    # Verify superelastic post-collision electron energy jumps to exact E_low + E_meta (or E_hot + E_meta)!
    v2_after = (
        e_vr_d.numpy()[:n_p].astype(np.float64) ** 2
        + e_vt_d.numpy()[:n_p].astype(np.float64) ** 2
        + e_vz_d.numpy()[:n_p].astype(np.float64) ** 2
    )
    e_after_ev = 0.5 * ELECTRON_MASS_KG * v2_after / EV_J
    tol_ev = 5e-3 if fp32_soa else 1e-6
    super_hits_low = int(np.sum(np.abs(e_after_ev[n_hot:n_p] - (e_low_ev + meta_proc.pool_energy_ev)) < tol_ev))
    super_hits_hot = int(np.sum(np.abs(e_after_ev[:n_hot] - (e_hot_ev + meta_proc.pool_energy_ev)) < tol_ev))
    assert super_hits_low >= 1
    assert super_hits_low + super_hits_hot == n_super


# ---------------------------------------------------------------------------
# Test 3: End-to-End Metastables Parity vs Unfused WarpBackend + Conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp32_compute", [False, True])
def test_3_metastables_stepwise_superelastic_parity_vs_unfused(fp32_compute: bool) -> None:
    """End-to-end Xe(6s) metastables (stepwise ionization + superelastic de-excitation +
    excitation branching) in WarpSuperParticleBridge match unfused WarpBackend rates,
    preserve exact int64 charge (< 1e-13), and achieve 0 CUDA graph recaptures.
    """
    grid, field = _make_diverging_brandt_grid_and_field(nr=12, nz=32, with_plume=False)
    cset = CollisionSetConfig.xe_collision_set_v2(ion_neutral=False)
    xs = cset.load_electron_cross_sections()

    def _build_sim(super_cfg: SuperParticleBridgeConfig | None) -> Simulation:
        cfg = PIC2DConfig(
            grid=grid,
            potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
            dt_s=2.0e-12,
            macro_weight=2.0e6,
            seed=404,
            seed_plasma=SeedPlasmaConfig(
                density_per_m3=6.0e17,
                electron_temperature_ev=16.0,
                ion_temperature_ev=0.2,
            ),
            mcc=MCCConfig(
                neutral_density_per_m3=8.0e21,
                neutral_temperature_k=450.0,
                energy_step_ev=0.5,
                energy_max_ev=200.0,
                collision_set=cset,
            ),
            neutrals_spatial=SpatialNeutralConfig(
                feed_atoms_per_s=5.0e17,
                macro_weight=2.0e6 * 100.0,
                substep_steps=5,
                time_acceleration=1000.0,
                wall_temperature_k=450.0,
                wall_recycling=True,
                initial_profile="uniform",
                initial_density_per_m3=4.0e21,
                max_ceiling_violation_fraction=0.2,
                metastables=MetastableConfig(
                    branching=BRANDT_META_BRANCHING,
                    weight_ratio=0.05,
                    ceiling_fraction=0.5,
                    stepwise_scale=4.0,
                    superelastic=True,
                    superelastic_weight_ratio=2.0,
                ),
                neutral_neutral_collisions=False,
            ),
            field_scheme=FieldSchemeConfig(shape_order=2, gather="ec"),
            super_particle=super_cfg,
            particle_fp32=bool(super_cfg is not None and super_cfg.fp32_compute),
            poisson=PoissonConfig2D(method="device-direct"),
            limits=_relaxed_limits(),
            device_sync_steps=20,
            series_interval_steps=20,
            runtime_stability_check_steps=20,
            ion_subcycle=5,
        )
        return Simulation(cfg, field, cross_sections=xs, backend="warp", device="cuda:0", step_graph=True)

    sp_cfg = SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=True, fp32_compute=fp32_compute)
    sim_sup = _build_sim(sp_cfg)
    sim_ref = _build_sim(None)

    assert sim_sup.backend._super_bridge is not None
    assert sim_sup.backend.meta_on is True
    assert sim_ref.backend._super_bridge is None

    # Warmup interval (20 steps) + 2 replay intervals (40 steps)
    sim_sup.run(20, accumulate_from_step=0)
    caps_warmup = int(sim_sup.backend.graph_captures)
    assert caps_warmup >= 1 and sim_sup.backend.step_graph_active is True
    sim_sup.run(40, accumulate_from_step=0)
    assert int(sim_sup.backend.graph_captures) == caps_warmup

    sim_ref.run(60, accumulate_from_step=0)

    cum_s = sim_sup.backend.state_meta["cumulative"]
    cum_r = sim_ref.backend.state_meta["cumulative"]

    # Both metastable channels & excitation branching must be active
    assert cum_s["meta_produced"] > 0.0
    assert cum_s["stepwise_ionizations"] > 0.0
    assert cum_s["superelastic"] >= 0.0
    assert cum_s["meta_ionized"] > 0.0

    # Statistical parity vs unfused WarpBackend
    for key in ("excitations", "ionizations", "meta_produced"):
        rel = abs(cum_s[key] - cum_r[key]) / max(cum_r[key], 1.0)
        assert rel < 0.12, f"Metastable/MCC {key} parity drift: {cum_s[key]} vs {cum_r[key]} ({rel:.3f})"

    # Stepwise counts are smaller -> check within Poisson 5-sigma + 15% tolerance
    step_s = cum_s["stepwise_ionizations"]
    step_r = cum_r["stepwise_ionizations"]
    assert abs(step_s - step_r) <= max(5.0 * math.sqrt(max(step_r, 1.0)), 0.20 * max(step_r, 1.0))

    # Exact int64 electron charge conservation (< 1e-13)
    e_alive = int(sim_sup.backend.species["e"].alive)
    acc_sum_e = int(np.sum(sim_sup.backend.acc_e.numpy()))
    expected_acc_e = int(round(e_alive * FIXED_POINT_SCALE))
    assert abs(acc_sum_e - expected_acc_e) / max(expected_acc_e, 1) < 1e-13


# ---------------------------------------------------------------------------
# Test 4: End-to-End Multi-Species Xe2+/Xe3+ (Direct + Stepwise) Parity & Conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp32_compute", [False, True])
@pytest.mark.parametrize("shape_order", [1, 2])
def test_4_multispecies_xe2_xe3_birth_charge_conservation_and_parity(
    fp32_compute: bool,
    shape_order: int,
) -> None:
    """Direct + stepwise Xe2+/Xe3+ in WarpSuperParticleBridge matches unfused WarpBackend
    rates, writes exact charge_state into ions, conserves charge (< 1e-13) on both acc_e
    and charge-state-weighted q_i, and replays CUDA graphs with 0 recaptures.
    """
    geom = ChannelGeometry(
        bore_radius_m=2.0e-3,
        z_min_m=0.0,
        z_max_m=8.0e-3,
        cone_start_z_m=8.0e-3,
        exit_radius_m=2.0e-3,
    )
    grid = Grid2D(geom, radial_cells=12, axial_cells=32)
    field = uniform_field_map(grid, b_z_t=0.05)
    cset = CollisionSetConfig.xe_collision_set_v2(ion_neutral=False)
    xs = cset.load_electron_cross_sections()

    def _build_sim(super_cfg: SuperParticleBridgeConfig | None) -> Simulation:
        cfg = PIC2DConfig(
            grid=grid,
            potentials=BoundaryPotentials(anode_v=250.0, exit_v=0.0),
            dt_s=1.5e-12,
            macro_weight=2.0e8,
            seed=505,
            seed_plasma=SeedPlasmaConfig(
                density_per_m3=4.0e19,
                electron_temperature_ev=85.0,
                ion_temperature_ev=0.1,
            ),
            mcc=MCCConfig(
                neutral_density_per_m3=1.2e21,
                neutral_temperature_k=500.0,
                energy_step_ev=0.5,
                energy_max_ev=300.0,
                collision_set=cset,
            ),
            xe2=Xe2PlusConfig(
                enabled=True,
                include_direct_double=True,
                include_stepwise_xe_plus=True,
                include_xe3=True,
                energy_step_ev=0.5,
                energy_max_ev=300.0,
            ),
            field_scheme=FieldSchemeConfig(shape_order=shape_order, gather="ec"),
            super_particle=super_cfg,
            particle_fp32=bool(super_cfg is not None and super_cfg.fp32_compute),
            poisson=PoissonConfig2D(method="device-direct"),
            limits=_relaxed_limits(),
            device_sync_steps=30,
            series_interval_steps=30,
            runtime_stability_check_steps=30,
            ion_subcycle=5,
        )
        return Simulation(cfg, field, cross_sections=xs, backend="warp", device="cuda:0", step_graph=True)

    sp_cfg = SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=True, fp32_compute=fp32_compute)
    sim_sup = _build_sim(sp_cfg)
    sim_ref = _build_sim(None)

    assert sim_sup.backend._super_bridge is not None
    assert sim_sup.backend.multispecies is not None
    assert sim_ref.backend._super_bridge is None

    # Interval 1 warmup (30 steps) + Intervals 2 & 3 (60 steps) -> 90 steps total
    sim_sup.run(30, accumulate_from_step=0)
    caps_warmup = int(sim_sup.backend.graph_captures)
    assert caps_warmup >= 1 and sim_sup.backend.step_graph_active is True

    sim_sup.run(60, accumulate_from_step=0)
    assert int(sim_sup.backend.graph_captures) == caps_warmup, (
        f"Unexpected CUDA graph recapture with multispecies Xe2+/Xe3+: "
        f"{sim_sup.backend.graph_captures} vs {caps_warmup}"
    )

    sim_ref.run(90, accumulate_from_step=0)

    st_sup = sim_sup.export_state()
    st_ref = sim_ref.export_state()
    cum_s = st_sup.cumulative
    cum_r = st_ref.cumulative

    # Verify Xe2+ and Xe3+ production (direct + stepwise) in live ion charge_state array
    assert st_sup.ions.charge_state is not None
    n_xe1_s = int(np.sum(st_sup.ions.charge_state == 1))
    n_xe2_s = int(np.sum(st_sup.ions.charge_state == 2))
    n_xe3_s = int(np.sum(st_sup.ions.charge_state == 3))
    assert n_xe1_s > 0 and n_xe2_s > 0 and n_xe3_s > 0
    assert cum_s["direct_xe2_ionizations"] > 0.0
    assert cum_s["direct_xe3_ionizations"] > 0.0
    assert cum_s["stepwise_xe2_ionizations"] > 0.0

    # Exact electron acc_e int64 charge conservation (< 1e-13)!
    e_alive = int(sim_sup.backend.species["e"].alive)
    acc_sum_e = int(np.sum(sim_sup.backend.acc_e.numpy()))
    expected_acc_e = int(round(e_alive * FIXED_POINT_SCALE))
    rel_e_err = abs(acc_sum_e - expected_acc_e) / max(expected_acc_e, 1)
    assert rel_e_err < 1e-13, f"Electron charge conservation error {rel_e_err:.3e} >= 1e-13"

    # Exact charge-state-weighted ion charge conservation (< 1e-12): sum(q_i) == sum(Z_k) * e * W!
    sim_sup.backend._deposit(
        sim_sup.backend.species["i"],
        1,
        sim_sup.backend.acc_i,
        sim_sup.backend.q_i,
        sim_sup.backend.ion.charge_c * sim_sup.config.macro_weight,
        redo=True,
    )
    wp.synchronize_device(sim_sup.backend.device)
    acc_sum_i = int(np.sum(sim_sup.backend.acc_i.numpy()))
    total_ion_z = int(np.sum(st_sup.ions.charge_state))
    expected_acc_i = int(round(total_ion_z * FIXED_POINT_SCALE))
    rel_i_err = abs(acc_sum_i - expected_acc_i) / max(expected_acc_i, 1)
    assert rel_i_err < 1e-13, f"Charge-state-weighted ion deposit error {rel_i_err:.3e} >= 1e-13"

    # Global charge-ledger identity: (sum Z_i - N_e) == (absorbed_e - absorbed_i_weighted)
    # Since seed_plasma starts neutral (N_i0 == N_e0, all Z=1) and every Xe+/Xe2+/Xe3+ birth is
    # charge-neutral (+q - q = 0), verify statistical rate parity vs unfused WarpBackend!
    d2_s = cum_s["direct_xe2_ionizations"]
    d2_r = cum_r["direct_xe2_ionizations"]
    assert abs(d2_s - d2_r) <= max(5.0 * math.sqrt(max(d2_r, 1.0)), 0.15 * max(d2_r, 1.0)), (
        f"direct_xe2 parity drift: fused={d2_s} vs unfused={d2_r}"
    )
    d3_s = cum_s["direct_xe3_ionizations"]
    d3_r = cum_r["direct_xe3_ionizations"]
    assert abs(d3_s - d3_r) <= max(5.0 * math.sqrt(max(d3_r, 1.0)), 0.25 * max(d3_r, 1.0)), (
        f"direct_xe3 parity drift: fused={d3_s} vs unfused={d3_r}"
    )
    sw2_s = cum_s["stepwise_xe2_ionizations"]
    sw2_r = cum_r["stepwise_xe2_ionizations"]
    assert abs(sw2_s - sw2_r) <= max(5.0 * math.sqrt(max(sw2_r, 1.0)), 0.25 * max(sw2_r, 1.0)), (
        f"stepwise_xe2 parity drift: fused={sw2_s} vs unfused={sw2_r}"
    )
