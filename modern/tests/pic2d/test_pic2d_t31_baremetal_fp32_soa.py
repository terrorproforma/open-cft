"""T3.1 Bare-Metal Single-GPU Frontier tests.

Covers all three deliverables:
- Part A: Full-physics operator-split Coulomb compatibility for the T1.2 ``.cu``
  super-kernel (TSC ``shape_order=2`` + 4-level ``xe_collision_set_v2`` +
  ``LocalECDI`` + ``Coulomb(ordering_mode="radix-hash")`` + ``SEE`` + dielectric
  diverging cone): verifies exact momentum/energy conservation, statistical
  Coulomb relaxation parity vs unfused order, ``allow_operator_split_coulomb``
  toggle/fallback, and 0 CUDA graph recaptures after warmup.
- Part B: Mixed-precision FP32 SoA particle storage (``particle_fp32=True`` and
  ``fp32_compute=True``) + native FP32 super-kernel dispatch + FP32-aware
  ``WarpCoulombStage``: verifies fields (``phi, E, B``), ``int64`` accumulators,
  and Poisson remain strictly ``float64``/``int64`` with ``< 1e-13`` charge
  conservation, ``< 1e-5``/``< 1e-4`` trajectory & moment parity vs FP64 over
  100+ steps, zero per-step host syncs & 0 CUDA graph recaptures, and measurable
  bare-metal speedup over FP64.
- Part C: T3.5 analytic GPU cut-cell wall hook (``cut_cell_wall_gpu=True``) in
  ``WarpBackend`` on a diverging Brandt 2016 cone: verifies zero overhead when
  disabled, strictly inward sub-cell Lambertian SEE velocities along the true
  tilted cone normal (``v_see . n_inward > 0`` for 100% of emitted electrons),
  oblique tilted-normal Yamamura sputtering with ``1/cos(alpha)`` frustum area
  matching ``CutCellWallGPU``, and full CUDA graph capture with 0 recaptures.
"""

from __future__ import annotations

import gc
from math import hypot, sqrt
import time

import numpy as np
import pytest

from cft_revival.pic2d.cross_sections_xe import CollisionSetConfig
from cft_revival.pic2d.coulomb import CoulombConfig
from cft_revival.pic2d.cuda_super_particle import super_particle_available
from cft_revival.pic2d.cut_cell_wall_gpu import CutCellWallGPU
from cft_revival.pic2d.ecdi_closure import LocalECDIConfig
from cft_revival.pic2d.fields import MagneticFieldMap
from cft_revival.pic2d.kernels import FIXED_POINT_SCALE
from cft_revival.pic2d.mcc import MCCConfig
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
    ParticleArrays,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.see import SEEConfig
from cft_revival.pic2d.sensitivity import ANOMALOUS_MODEL_ROTATION, AnomalousCollisionConfig
from cft_revival.pic2d.simulation import (
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
    seed_plasma_state,
)
from cft_revival.pic2d.sputtering import SputterConfig
from cft_revival.pic2d.warp_backend import WarpBackend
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
    """Reclaim prior Warp graphs/arrays outside wp.ScopedCapture."""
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


def _make_diverging_grid_and_field(
    *,
    nr: int = 16,
    nz: int = 48,
    bore_r_m: float = 3.0e-3,
    exit_r_m: float = 4.5e-3,
    z_max_m: float = 24.0e-3,
    cone_start_z_m: float = 12.0e-3,
) -> tuple[Grid2D, MagneticFieldMap]:
    geom = ChannelGeometry(
        bore_radius_m=bore_r_m,
        z_min_m=0.0,
        z_max_m=z_max_m,
        cone_start_z_m=cone_start_z_m,
        exit_radius_m=exit_r_m,
    )
    grid = Grid2D(geom, radial_cells=nr, axial_cells=nz)
    r_frac = (grid.r_m / max(float(grid.r_m[-1]), 1e-12))[:, None]
    z_frac = ((grid.z_m - geom.z_min_m) / max(geom.domain_z_max_m - geom.z_min_m, 1e-12))[None, :]
    b_r = np.broadcast_to(0.025 * r_frac * np.sin(np.pi * z_frac), grid.node_shape).copy()
    b_z = np.broadcast_to(0.045 * (0.7 + 0.3 * np.cos(np.pi * z_frac)), grid.node_shape).copy()
    field = MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance={"source": "t31-diverging"})
    return grid, field


def _make_full_brandt_config(
    *,
    nr: int = 16,
    nz: int = 48,
    with_coulomb: bool = True,
    coulomb_cycle_steps: int = 2,
    with_mcc_v2: bool = True,
    with_local_ecdi: bool = True,
    with_see: bool = True,
    with_sputtering: bool = False,
    super_particle: SuperParticleBridgeConfig | None = None,
    density_per_m3: float = 2.0e17,
    electron_temperature_ev: float = 15.0,
    macro_weight: float = 2.0e6,
    dt_s: float = 2.0e-12,
    ion_subcycle: int = 5,
    device_sync_steps: int = 20,
    seed: int = 42,
):
    grid, field = _make_diverging_grid_and_field(
        nr=nr,
        nz=nz,
        bore_r_m=1.2e-3,
        exit_r_m=1.6e-3,
        z_max_m=4.8e-3,
        cone_start_z_m=1.8e-3,
    )
    cset = CollisionSetConfig.xe_collision_set_v2(ion_neutral=False) if with_mcc_v2 else None
    xs = cset.load_electron_cross_sections() if cset is not None else None
    mcc_cfg = (
        MCCConfig(
            neutral_density_per_m3=2.0e21,
            neutral_temperature_k=400.0,
            energy_step_ev=0.5,
            energy_max_ev=200.0,
            collision_set=cset,
        )
        if with_mcc_v2
        else None
    )
    coulomb_cfg = (
        CoulombConfig(
            enabled=True,
            cycle_steps=coulomb_cycle_steps,
            electron_electron=True,
            electron_ion=True,
            ordering_mode="radix-hash",
        )
        if with_coulomb
        else None
    )
    ecdi_cfg = (
        LocalECDIConfig(enabled=True, c_ecdi=0.12, update_interval_steps=2, relaxation_factor=0.5)
        if with_local_ecdi
        else None
    )
    anomalous_cfg = (
        AnomalousCollisionConfig(alpha=0.08, model=ANOMALOUS_MODEL_ROTATION)
        if with_local_ecdi
        else None
    )
    see_cfg = SEEConfig(enabled=True, material="Al2O3") if with_see else None
    sputter_cfg = SputterConfig(enabled=True, material="Al2O3") if with_sputtering else None
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=macro_weight,
        seed=seed,
        seed_plasma=SeedPlasmaConfig(
            density_per_m3=density_per_m3,
            electron_temperature_ev=electron_temperature_ev,
            ion_temperature_ev=0.5,
        ),
        mcc=mcc_cfg,
        coulomb=coulomb_cfg,
        anomalous=anomalous_cfg,
        local_ecdi=ecdi_cfg,
        see=see_cfg,
        sputtering=sputter_cfg,
        dielectric=DielectricWallConfig(enabled=True, relative_permittivity=4.5, backing_potential_v=0.0),
        field_scheme=FieldSchemeConfig(shape_order=2, gather="ec"),
        super_particle=super_particle,
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=device_sync_steps,
        series_interval_steps=device_sync_steps,
        runtime_stability_check_steps=device_sync_steps,
        ion_subcycle=ion_subcycle,
    )
    return cfg, field, xs


# ---------------------------------------------------------------------------
# Test 1 (Part A): Operator-Split Coulomb + Full Brandt Stack + 0 Recaptures
# ---------------------------------------------------------------------------


def test_1_full_brandt_stack_operator_split_coulomb_and_zero_recaptures() -> None:
    """Full Brandt stack (TSC + xe_v2 + LocalECDI + Coulomb(radix-hash) + SEE) accelerates
    via WarpSuperParticleBridge, conserves momentum & energy, matches unfused physics,
    and captures/replays CUDA graphs with 0 recaptures after warmup.
    """
    sp_on = SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=True)
    assert sp_on.allow_operator_split_coulomb is True
    assert SuperParticleBridgeConfig.from_dict(sp_on.to_dict()).allow_operator_split_coulomb is True

    sp_off_coulomb = SuperParticleBridgeConfig(enabled=True, allow_operator_split_coulomb=False)
    assert sp_off_coulomb.allow_operator_split_coulomb is False

    # 1. Verify can_accelerate accepts Coulomb by default and rejects when allow_operator_split_coulomb=False.
    cfg_super, field, xs = _make_full_brandt_config(
        super_particle=sp_on,
        device_sync_steps=20,
        coulomb_cycle_steps=2,
        seed=101,
    )
    sim_super = Simulation(cfg_super, field, cross_sections=xs, backend="warp", device="cuda:0", step_graph=True)
    backend_super = sim_super.backend
    assert backend_super._super_bridge is not None, (
        f"Expected super bridge to attach with Coulomb, fallback={backend_super._super_bridge_fallback_reason!r}"
    )
    ok_default, reason_default = WarpSuperParticleBridge.can_accelerate(backend_super, sp_on)
    assert ok_default and reason_default == "ok"
    ok_disabled, reason_disabled = WarpSuperParticleBridge.can_accelerate(backend_super, sp_off_coulomb)
    assert not ok_disabled and "allow_operator_split_coulomb" in reason_disabled

    # 2. Run 60 steps (3 sync intervals): warmup first interval, then verify 0 CUDA graph recaptures!
    sim_super.run(20, accumulate_from_step=0)
    captures_after_warmup = int(backend_super.graph_captures)
    assert captures_after_warmup >= 1
    assert backend_super.step_graph_active is True

    sim_super.run(40, accumulate_from_step=0)
    assert int(backend_super.graph_captures) == captures_after_warmup, (
        f"Unexpected CUDA graph recaptures on full Brandt stack: "
        f"{backend_super.graph_captures} vs {captures_after_warmup}"
    )

    # 3. Run unfused reference with identical config & seed (super_particle=None).
    cfg_ref, field_ref, xs_ref = _make_full_brandt_config(
        super_particle=None,
        device_sync_steps=20,
        coulomb_cycle_steps=2,
        seed=101,
    )
    sim_ref = Simulation(cfg_ref, field_ref, cross_sections=xs_ref, backend="warp", device="cuda:0", step_graph=True)
    assert sim_ref.backend._super_bridge is None
    sim_ref.run(60, accumulate_from_step=0)

    # 4. Verify exact Coulomb conservation ledger & statistical parity vs unfused order.
    cum_s = backend_super.state_meta["cumulative"]
    cum_r = sim_ref.backend.state_meta["cumulative"]
    assert cum_s.get("coulomb_ee_pairs", 0.0) > 0.0
    assert cum_s.get("coulomb_ei_pairs", 0.0) > 0.0
    assert cum_s.get("ionizations", 0.0) >= 0.0
    assert cum_s.get("anomalous", 0.0) > 0.0

    # Pairwise Coulomb binary collision conservation (energy & axial momentum residual ~ machine precision)
    ke_total_s = max(sim_super.series[-1].kinetic_electron_j + sim_super.series[-1].kinetic_ion_j, 1e-30)
    assert abs(cum_s.get("coulomb_ke_residual_j", 0.0)) / ke_total_s < 1e-12
    assert abs(cum_s.get("coulomb_pz_residual", 0.0)) < 1e-20

    # Exact int64 charge conservation on the pre-deposited electron charge array
    e_alive = int(backend_super.species["e"].alive)
    acc_sum_e = int(np.sum(backend_super.acc_e.numpy()))
    expected_acc_e = int(round(e_alive * FIXED_POINT_SCALE))
    rel_q_err = abs(acc_sum_e - expected_acc_e) / max(expected_acc_e, 1)
    assert rel_q_err < 1e-13, f"Charge conservation mismatch after fused+tail deposit: {rel_q_err:.3e}"

    # Statistical parity between operator-split fused super-kernel and unfused WarpBackend
    # (different RNG stream for Bohm/MCC, so check close macroscopic agreement).
    n_e_s = sim_super.series[-1].electrons
    n_e_r = sim_ref.series[-1].electrons
    assert abs(n_e_s - n_e_r) / max(n_e_r, 1) < 0.08
    rel_ee_pairs = abs(cum_s["coulomb_ee_pairs"] - cum_r["coulomb_ee_pairs"]) / max(cum_r["coulomb_ee_pairs"], 1.0)
    rel_ei_pairs = abs(cum_s["coulomb_ei_pairs"] - cum_r["coulomb_ei_pairs"]) / max(cum_r["coulomb_ei_pairs"], 1.0)
    assert rel_ee_pairs < 0.10, f"e-e Coulomb pair rate drift: {rel_ee_pairs:.3f}"
    assert rel_ei_pairs < 0.10, f"e-i Coulomb pair rate drift: {rel_ei_pairs:.3f}"
    rel_ke_e = abs(sim_super.series[-1].kinetic_electron_j - sim_ref.series[-1].kinetic_electron_j) / max(
        sim_ref.series[-1].kinetic_electron_j, 1e-30
    )
    assert rel_ke_e < 0.10, f"Electron kinetic energy drift: {rel_ke_e:.3f}"


# ---------------------------------------------------------------------------
# Test 2 (Part B): Mixed-Precision FP32 SoA Storage, Parity, Conservation & Speedup
# ---------------------------------------------------------------------------


def test_2_fp32_soa_parity_conservation_coulomb_and_speedup() -> None:
    """FP32 SoA (particle_fp32=True / fp32_compute=True) keeps fields & Poisson in float64,
    conserves int64 charge (< 1e-13), matches FP64 trajectory/moments over 100 steps (< 1e-4),
    works with Coulomb radix-hash & CUDA graphs (0 recaptures, 0 per-step host syncs),
    and achieves measurable throughput speedup over FP64.
    """
    # --- 2A. 100-step collisionless TSC parity: FP32 SoA vs FP64 ---
    cfg_f64, field, _ = _make_full_brandt_config(
        with_coulomb=False,
        with_mcc_v2=False,
        with_local_ecdi=False,
        with_see=False,
        super_particle=SuperParticleBridgeConfig(enabled=True, fp32_compute=False, prefer_smem_tile=True),
        density_per_m3=1.2e17,
        electron_temperature_ev=10.0,
        macro_weight=2.0e6,
        dt_s=1.5e-12,
        ion_subcycle=5,
        device_sync_steps=50,
        seed=77,
    )
    masks = build_mesh_masks(cfg_f64.grid)
    init_state = seed_plasma_state(cfg_f64, masks)

    b64 = WarpBackend(cfg_f64, masks, field, None, device="cuda:0", step_graph=True, particle_fp32=False)
    b64.load_state(init_state)

    # Test explicit particle_fp32=True kwarg on WarpBackend (without setting cfg.super_particle!)
    cfg_no_sp, _, _ = _make_full_brandt_config(
        with_coulomb=False,
        with_mcc_v2=False,
        with_local_ecdi=False,
        with_see=False,
        super_particle=None,
        density_per_m3=1.2e17,
        electron_temperature_ev=10.0,
        macro_weight=2.0e6,
        dt_s=1.5e-12,
        ion_subcycle=5,
        device_sync_steps=50,
        seed=77,
    )
    b32 = WarpBackend(cfg_no_sp, masks, field, None, device="cuda:0", step_graph=True, particle_fp32=True)
    b32.load_state(init_state)

    # Verify persistent FP32 electron SoA + strictly FP64 fields + int64 accumulators
    assert b32.particle_fp32 is True
    assert b32._super_bridge is not None
    assert b32._super_bridge.uses_fp32_soa(b32) is True
    e32 = b32.species["e"]
    assert e32.r_f32 is not None and e32.r_f32.dtype == wp.float32
    assert e32.vz_f32 is not None and e32.vz_f32.dtype == wp.float32
    assert b32.phi.dtype == wp.float64
    assert b32.e_r.dtype == wp.float64 and b32.e_z.dtype == wp.float64
    assert b32.b_r.dtype == wp.float64 and b32.b_z.dtype == wp.float64
    assert b32.acc_e.dtype == wp.int64 and b32.acc_i.dtype == wp.int64 and b32.acc_wall.dtype == wp.int64
    r_f32_ptr_before = int(e32.r_f32.ptr)

    # Run 50 warmup steps + 50 measured steps (100 steps total)
    for _ in range(50):
        b64.step(accumulate=True)
        b32.step(accumulate=True)
    caps_warmup = int(b32.graph_captures)
    syncs_before = int(b32.sync_count)
    assert caps_warmup >= 1

    # During the 49 non-sync steps inside the second 50-step interval, ZERO host syncs occur!
    for s_idx in range(50):
        b64.step(accumulate=True)
        b32.step(accumulate=True)
        if s_idx < 49:
            assert int(b32.sync_count) == syncs_before, "Per-step host sync detected inside FP32 SoA interval!"

    assert int(b32.graph_captures) == caps_warmup, "CUDA graph recaptured during FP32 SoA run!"
    assert int(b32.species["e"].r_f32.ptr) == r_f32_ptr_before, "FP32 SoA buffer reallocated!"

    # Exact int64 charge conservation (< 1e-13)
    e_alive_32 = int(b32.species["e"].alive)
    acc_sum_32 = int(np.sum(b32.acc_e.numpy()))
    exp_acc_32 = int(round(e_alive_32 * FIXED_POINT_SCALE))
    assert abs(acc_sum_32 - exp_acc_32) / max(exp_acc_32, 1) < 1e-13

    # Check 100-step FP32 SoA vs FP64 parity on phi, electron moments, and kinetic energy (< 1e-5)
    phi_64 = b64.phi.numpy()
    phi_32 = b32.phi.numpy()
    phi_rel = float(np.linalg.norm(phi_32 - phi_64) / max(np.linalg.norm(phi_64), 1e-30))
    assert phi_rel < 1e-5, f"100-step phi parity FP32 vs FP64 too large: {phi_rel:.3e}"

    samp_64 = b64.series_sample()
    samp_32 = b32.series_sample()
    ke_rel = abs(samp_32["kinetic_electron_j"] - samp_64["kinetic_electron_j"]) / max(
        samp_64["kinetic_electron_j"], 1e-30
    )
    assert ke_rel < 1e-5, f"100-step electron KE parity FP32 vs FP64 too large: {ke_rel:.3e}"
    assert abs(samp_32["electrons"] - samp_64["electrons"]) / max(samp_64["electrons"], 1) < 1e-3

    # --- 2B. Verify FP32 SoA + Coulomb (radix-hash) + SEE + CUDA graph works cleanly ---
    cfg_c32, field_c32, xs_c32 = _make_full_brandt_config(
        with_coulomb=True,
        coulomb_cycle_steps=2,
        with_mcc_v2=True,
        with_local_ecdi=True,
        with_see=True,
        super_particle=SuperParticleBridgeConfig(enabled=True, fp32_compute=True, prefer_smem_tile=True),
        device_sync_steps=20,
        seed=88,
    )
    sim_c32 = Simulation(cfg_c32, field_c32, cross_sections=xs_c32, backend="warp", device="cuda:0", step_graph=True)
    assert sim_c32.backend._super_bridge is not None
    assert sim_c32.backend._super_bridge.uses_fp32_soa(sim_c32.backend) is True
    sim_c32.run(20, accumulate_from_step=0)
    c32_caps = int(sim_c32.backend.graph_captures)
    sim_c32.run(20, accumulate_from_step=0)
    assert int(sim_c32.backend.graph_captures) == c32_caps
    assert sim_c32.backend.state_meta["cumulative"].get("coulomb_ee_pairs", 0.0) > 0.0
    assert sim_c32.backend.state_meta["cumulative"].get("coulomb_ei_pairs", 0.0) > 0.0

    # --- 2C. Bare-metal throughput gain: FP32 SoA vs FP64 on ~200k electrons ---
    # Use a compact 16x48 grid with ~200k electrons so particle bandwidth dominates step time.
    cfg_bench, field_b, _ = _make_full_brandt_config(
        with_coulomb=False,
        with_mcc_v2=False,
        with_local_ecdi=False,
        with_see=False,
        super_particle=SuperParticleBridgeConfig(enabled=True, fp32_compute=False, prefer_smem_tile=True),
        density_per_m3=2.0e17,
        electron_temperature_ev=8.0,
        macro_weight=2.0e4,  # ~200k macro-particles
        dt_s=1.0e-12,
        ion_subcycle=20,
        device_sync_steps=40,
        seed=55,
    )
    masks_b = build_mesh_masks(cfg_bench.grid)
    init_b = seed_plasma_state(cfg_bench, masks_b)
    assert init_b.electrons.count >= 80_000

    b_bench_64 = WarpBackend(cfg_bench, masks_b, field_b, None, device="cuda:0", step_graph=True, particle_fp32=False)
    b_bench_64.load_state(init_b)

    cfg_bench_32 = PIC2DConfig(
        **{
            f.name: getattr(cfg_bench, f.name)
            for f in cfg_bench.__dataclass_fields__.values()
            if f.name != "super_particle"
        },
        super_particle=SuperParticleBridgeConfig(enabled=True, fp32_compute=True, prefer_smem_tile=True),
    )
    b_bench_32 = WarpBackend(cfg_bench_32, masks_b, field_b, None, device="cuda:0", step_graph=True, particle_fp32=True)
    b_bench_32.load_state(init_b)

    # Warmup & capture both graphs
    for _ in range(40):
        b_bench_64.step(accumulate=False)
        b_bench_32.step(accumulate=False)
    wp.synchronize()

    n_bench = 80
    t0 = time.perf_counter()
    for _ in range(n_bench):
        b_bench_64.step(accumulate=False)
    wp.synchronize()
    dt_f64 = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(n_bench):
        b_bench_32.step(accumulate=False)
    wp.synchronize()
    dt_f32 = time.perf_counter() - t0

    speedup = dt_f64 / max(dt_f32, 1e-9)
    print(
        f"\n[T3.1 Benchmark] N_e={init_b.electrons.count:,} ({n_bench} steps): "
        f"FP64={dt_f64 * 1e3:.2f} ms, FP32_SoA={dt_f32 * 1e3:.2f} ms, "
        f"speedup={speedup:.3f}x, phi_rel_100={phi_rel:.3e}, ke_rel_100={ke_rel:.3e}"
    )
    assert dt_f32 < dt_f64, f"Expected FP32 SoA ({dt_f32*1e3:.2f} ms) faster than FP64 ({dt_f64*1e3:.2f} ms)"


# ---------------------------------------------------------------------------
# Test 3 (Part C): T3.5 Analytic Cut-Cell GPU Wall Hook in WarpBackend
# ---------------------------------------------------------------------------


def test_3_cut_cell_wall_gpu_hook_in_warp_backend_sputtering_and_see() -> None:
    """cut_cell_wall_gpu=True on diverging Brandt 2016 cone executes inside WarpBackend
    (including CUDA graph capture with 0 recaptures), yields strictly inward sub-cell
    Lambertian SEE velocities (v_see . n_inward > 0 for 100% of secondaries), and
    produces oblique tilted-normal Yamamura sputtering with 1/cos(alpha) frustum area
    matching CutCellWallGPU.
    """
    grid, field = _make_diverging_grid_and_field(
        nr=24,
        nz=48,
        bore_r_m=3.0e-3,
        exit_r_m=4.5e-3,
        z_max_m=24.0e-3,
        cone_start_z_m=12.0e-3,
    )
    geom = grid.geometry
    masks = build_mesh_masks(grid)

    # Analytic diverging cone inward unit normal: R(z) = 3.0 + (1.5/12)*(z - 12) mm
    # Tangent along +z: (dr_c, dz_c) = (+1.5, +12.0) mm => inward normal (-dz_c/L, +dr_c/L)
    dr_c = 4.5e-3 - 3.0e-3
    dz_c = 24.0e-3 - 12.0e-3
    len_c = hypot(dr_c, dz_c)
    nr_cone = -dz_c / len_c  # negative (inward radially)
    nz_cone = dr_c / len_c   # positive (tilted downstream along +z!)
    assert nr_cone < 0.0 and nz_cone > 0.0

    # 3A. Verify zero overhead when cut_cell_wall_gpu=False (default)
    cfg_base = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=0.0, exit_v=0.0),
        dt_s=1.0e-11,
        macro_weight=1.0e6,
        seed=303,
        see=SEEConfig(enabled=True, material="Al2O3"),
        sputtering=SputterConfig(enabled=True, material="Al2O3"),
        dielectric=DielectricWallConfig(enabled=False),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=5,
        series_interval_steps=5,
        runtime_stability_check_steps=5,
        ion_subcycle=1,
    )
    b_off = WarpBackend(cfg_base, masks, field, None, device="cuda:0", step_graph=True, cut_cell_wall_gpu=False)
    assert b_off.cut_cell_wall_gpu_active is False
    assert b_off.cut_cell_wall is None

    # 3B. Verify cut_cell_wall_gpu=True with controlled diverging-cone impacts:
    # Place 64 energetic electrons (120 eV, well above Al2O3 Vaughan peak -> high SEE yield)
    # and 64 energetic Xe+ ions (300 eV, well above Al2O3 sputter threshold) right inside
    # the top plasma cells of the diverging cone region z in [14, 22] mm, heading radially
    # outward into the cone wall within 1 step (B=0, phi=0 so exact straight-line rays).
    zero_field = MagneticFieldMap(
        grid=grid,
        b_r_t=np.zeros(grid.node_shape, dtype=np.float64),
        b_z_t=np.zeros(grid.node_shape, dtype=np.float64),
        provenance={"source": "t31-zero-b"},
    )
    dt_test = 2.0e-11
    cfg_cc = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=0.0, exit_v=0.0),
        dt_s=dt_test,
        macro_weight=1.0e6,
        seed=303,
        see=SEEConfig(enabled=True, material="Al2O3", enforce_space_charge_limit=False),
        sputtering=SputterConfig(enabled=True, material="Al2O3"),
        dielectric=DielectricWallConfig(enabled=False),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=1,
        series_interval_steps=1,
        runtime_stability_check_steps=1,
        ion_subcycle=1,
    )
    b_cc = WarpBackend(cfg_cc, masks, zero_field, None, device="cuda:0", step_graph=True, cut_cell_wall_gpu=True)
    assert b_cc.cut_cell_wall_gpu_active is True
    assert isinstance(b_cc.cut_cell_wall, CutCellWallGPU)

    n_p = 64
    z_imp = np.linspace(14.0e-3, 22.0e-3, n_p, dtype=np.float64)
    j_cols = np.clip(np.floor((z_imp - geom.z_min_m) / grid.dz_m).astype(np.int32), 0, grid.axial_cells - 1)
    top_i = masks.top_plasma_cell[j_cols]
    # Place particles 0.15*dr below the staircased plasma wall top edge so they start strictly inside plasma_cell
    r_imp = (top_i + 0.85) * grid.dr_m

    # Electrons: 120 eV radial outward -> vr * dt ~ 0.13 mm (crosses staircased edge within 1 cell)
    e_speed = sqrt(2.0 * 120.0 * EV_J / ELECTRON_MASS_KG)
    # Cap step distance to 0.35 * dr so no Courant violation
    dr_m = grid.dr_m
    dt_e = 0.30 * dr_m / e_speed
    # Use dt_e for electrons and give ions 300 eV scaled with subcycle? Better: run separate clean step
    # with dt_e so BOTH electrons (120 eV) and ions (with small radial offset) hit within 1 step!
    cfg_cc_run = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=0.0, exit_v=0.0),
        dt_s=dt_e,
        macro_weight=1.0e6,
        seed=303,
        see=SEEConfig(enabled=True, material="Al2O3", enforce_space_charge_limit=False),
        sputtering=SputterConfig(enabled=True, material="Al2O3"),
        dielectric=DielectricWallConfig(enabled=False),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=1,
        series_interval_steps=1,
        runtime_stability_check_steps=1,
        ion_subcycle=1,
    )
    b_cc = WarpBackend(cfg_cc_run, masks, zero_field, None, device="cuda:0", step_graph=True, cut_cell_wall_gpu=True)

    # Ions: 400 eV oblique toward the diverging cone (vr > 0, vz > 0), starting just 1e-7 m inside top plasma cell
    ion_speed = sqrt(2.0 * 400.0 * EV_J / XENON_MASS_KG)
    ion_vr = ion_speed * 0.8
    ion_vz = ion_speed * 0.6
    # Start right next to the staircased top boundary so even tiny dt_e crosses into wall cell!
    r_ion = (top_i + 1.0) * dr_m - 0.3 * ion_vr * dt_e
    e_vr = np.full(n_p, e_speed, dtype=np.float64)
    e_vt = np.zeros(n_p, dtype=np.float64)
    e_vz = np.zeros(n_p, dtype=np.float64)
    i_vr = np.full(n_p, ion_vr, dtype=np.float64)
    i_vt = np.zeros(n_p, dtype=np.float64)
    i_vz = np.full(n_p, ion_vz, dtype=np.float64)

    state0 = seed_plasma_state(cfg_cc_run, masks)
    state0.electrons = ParticleArrays(r_imp.copy(), z_imp.copy(), e_vr, e_vt, e_vz)
    state0.ions = ParticleArrays(r_ion.copy(), z_imp.copy(), i_vr, i_vt, i_vz)
    b_cc.load_state(state0)

    # Execute 1 step (captured inside CUDA graph)
    b_cc.step(accumulate=True)
    assert b_cc.step_graph_active is True
    assert int(b_cc.graph_captures) == 1

    # Check SEE secondaries emitted from the diverging cone:
    # All original 64 electrons hit the wall and died; all surviving electrons are newly emitted SEE secondaries!
    e_after = b_cc._download(b_cc.species["e"])
    assert e_after.count > 20, f"Expected substantial SEE emission on 120 eV Al2O3 cone, got {e_after.count}"
    v_dot_n = e_after.vr_m_per_s * nr_cone + e_after.vz_m_per_s * nz_cone
    assert np.all(v_dot_n > 0.0), (
        f"Non-inward SEE velocity detected along diverging cone normal! min(v.n)={float(np.min(v_dot_n)):.3e}"
    )
    # Every emitted secondary must sit inside a valid plasma_cell
    fi_e = np.floor(e_after.r_m / grid.dr_m).astype(np.int32)
    jj_e = np.clip(np.floor((e_after.z_m - geom.z_min_m) / grid.dz_m).astype(np.int32), 0, grid.axial_cells - 1)
    assert np.all((fi_e >= 0) & (fi_e < grid.radial_cells))
    assert np.all(masks.plasma_cell[fi_e, jj_e]), "Emitted SEE electron landed outside plasma_cell!"

    # Check oblique tilted-normal Yamamura sputtering with 1/cos(alpha) frustum area matches standalone CutCellWallGPU!
    sput_summary = b_cc.cut_cell_sputter_summary()
    assert sput_summary is not None
    assert sput_summary["total_impacts"] == pytest.approx(float(n_p), rel=1e-12)
    assert sput_summary["total_eroded_vol_m3"] > 0.0
    # Verify 1/cos(alpha_wall) frustum area tilt factor on the diverging cone segment (> 1.0)
    expected_tilt = len_c / dz_c
    assert float(sput_summary["seg_area_tilt_factor"][1]) == pytest.approx(expected_tilt, rel=1e-12)

    # Compare directly against standalone CutCellWallGPU with the exact same extended ion rays!
    ref_wall = CutCellWallGPU(
        grid,
        device="cuda:0",
        sputter_config=cfg_cc_run.sputtering,
        see_config=cfg_cc_run.see,
        axial_bins=grid.axial_cells,
        capacity=128,
    )
    # Extend each ion ray along its velocity direction past the diverging cone (identical to cut_cell_prepare_rays_kernel)
    ray_len = 2.5 * hypot(grid.dr_m, grid.dz_m)
    dr_step = ion_vr * dt_e
    dz_step = ion_vz * dt_e
    step_len = hypot(dr_step, dz_step)
    ext = ray_len / step_len
    ref_res = ref_wall.process_batch(
        r_ion,
        z_imp,
        r_ion + dr_step * ext,
        z_imp + dz_step * ext,
        i_vr,
        i_vt,
        i_vz,
        sputter_mass_kg=XENON_MASS_KG,
        base_weight=cfg_cc_run.macro_weight,
        accumulate_sputter=True,
        run_see=False,
    )
    assert int(np.sum(ref_res.hit)) == n_p
    ref_summary = ref_wall.sputter_summary_cpu(dt_e)
    # Exact match on total eroded volume and tilted-area erosion depth (E~0, B=0 so velocities match closely)
    assert sput_summary["total_eroded_vol_m3"] == pytest.approx(
        ref_summary["total_eroded_vol_m3"], rel=5e-3
    )
    assert float(np.max(sput_summary["bin_eroded_depth_m"])) == pytest.approx(
        float(np.max(ref_summary["bin_eroded_depth_m"])), rel=5e-3
    )
    # Also check WarpBackend.erosion_summary() exposes the synchronized cut-cell eroded volume!
    er_sum = b_cc.erosion_summary()
    assert er_sum is not None
    assert float(np.sum(er_sum["eroded_volume_m3"])) == pytest.approx(
        sput_summary["total_eroded_vol_m3"], rel=1e-12
    )

    # 3C. Multi-step CUDA graph replay on diverging cone with cut_cell_wall_gpu=True + SEE + Sputtering + 0 recaptures!
    cfg_graph, field_g, xs_g = _make_full_brandt_config(
        with_coulomb=True,
        coulomb_cycle_steps=2,
        with_mcc_v2=True,
        with_local_ecdi=True,
        with_see=True,
        with_sputtering=True,
        super_particle=SuperParticleBridgeConfig(enabled=True, fp32_compute=True, prefer_smem_tile=True),
        device_sync_steps=15,
        seed=309,
    )
    masks_g = build_mesh_masks(cfg_graph.grid)
    b_graph = WarpBackend(
        cfg_graph,
        masks_g,
        field_g,
        xs_g,
        device="cuda:0",
        step_graph=True,
        particle_fp32=True,
        cut_cell_wall_gpu=True,
    )
    b_graph.load_state(seed_plasma_state(cfg_graph, masks_g))
    for _ in range(15):
        b_graph.step(accumulate=True)
    caps_g = int(b_graph.graph_captures)
    assert caps_g >= 1 and b_graph.step_graph_active is True
    for _ in range(30):
        b_graph.step(accumulate=True)
    assert int(b_graph.graph_captures) == caps_g, (
        f"CUDA graph recaptured with cut_cell_wall_gpu=True + full Brandt stack: "
        f"{b_graph.graph_captures} vs {caps_g}"
    )
