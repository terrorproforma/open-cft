"""End-to-end integration tests for Tier 2.3 (Darwin EM Coupler) & Tier 2.4 (3D3V Multi-Rank PIC).

Verifies:
1. ``DarwinEMCoupler`` coupled to a live CPU ``Simulation`` over 10 steps:
   - self-field ``B_self`` responds to Hall (``J_theta``) and discharge (``J_z``) currents;
   - exact discrete solenoidal condition ``div(B_self) < 1e-14``;
   - lossless ``export_state`` / ``load_state`` checkpoint parity for ``a_theta_prev``;
   - live JSONL ``telemetry_dict`` keys and physical units.
2. ``DarwinEMCoupler`` in-place ``wp.copy`` update on a live ``WarpBackend``
   (``cuda:0``, ``step_graph=True`` on a tiny ``8x16`` grid when CUDA is available):
   - device pointers ``backend.b_r.ptr`` / ``backend.b_z.ptr`` stay identical;
   - **ZERO CUDA graph recaptures** (``backend.graph_captures`` stays constant across
     multiple Darwin B-field updates and steps);
   - GPU current deposition ``step_from_warp_backend`` matches CPU ``step_from_state``.
3. ``Azimuthal3DMultiRankRunner`` 10-step 3D3V PIC parity:
   - ``4-rank`` decomposed run (with active migration + dynamic load balancing) matches
     ``1-rank`` global run to ``< 1e-12`` in potential ``phi``, total particle count,
     total kinetic energy, and azimuthal mode energies ``m = 0, 1, 2``.
4. Spoke-mode detection:
   - seeding an ``m = 1`` azimuthal density perturbation produces dominant ``m = 1``
     electrostatic mode energy and nonzero ``E_theta`` driving azimuthal drift.
5. Dynamic load balancing & checkpoint roundtrip on ``Azimuthal3DMultiRankRunner``.
"""

from __future__ import annotations

from math import pi

import numpy as np
import pytest

from cft_revival.pic2d.azimuthal_3d import AzimuthalModeConfig
from cft_revival.pic2d.darwin_em import DarwinEMConfig, divergence_b_rz_cpu
from cft_revival.pic2d.domain_decomp import DomainDecompConfig, LocalInMemoryCommunicator
from cft_revival.pic2d.em_3d_bridge import Azimuthal3DMultiRankRunner, DarwinEMCoupler
from cft_revival.pic2d.fields import MagneticFieldMap
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
    ParticleArrays,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.simulation import PIC2DConfig, SeedPlasmaConfig, Simulation

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover
    wp = None  # type: ignore[assignment]


def _cuda_available() -> bool:
    if wp is None:
        return False
    try:
        wp.init()
        return bool(wp.is_cuda_available())
    except (RuntimeError, OSError):
        return False


def _tiny_grid_and_field(nr: int = 8, nz: int = 16) -> tuple[Grid2D, MagneticFieldMap]:
    geom = ChannelGeometry(
        bore_radius_m=2.0e-3,
        z_min_m=0.0,
        z_max_m=8.0e-3,
        cone_start_z_m=8.0e-3,
        exit_radius_m=2.0e-3,
    )
    grid = Grid2D(geom, radial_cells=nr, axial_cells=nz)
    # Axis-regular oblique cusp-like field (B_r = 0 on r = 0)
    r_frac = (grid.r_m / geom.bore_radius_m)[:, None]
    b_r = np.broadcast_to(0.03 * r_frac, grid.node_shape).copy()
    b_z = np.full(grid.node_shape, 0.04, dtype=np.float64)
    field = MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance={"source": "test-tiny-oblique"})
    return grid, field


def _make_drifting_state_particles(
    grid: Grid2D,
    n_pairs: int = 256,
    *,
    seed: int = 123,
    vt_drift_e: float = 1.5e6,
    vz_drift_e: float = -8.0e5,
) -> tuple[ParticleArrays, ParticleArrays]:
    rng = np.random.default_rng(seed)
    geom = grid.geometry
    r = geom.bore_radius_m * np.sqrt(rng.uniform(0.08, 0.85, size=n_pairs))
    z = rng.uniform(geom.z_min_m + 1.5 * grid.dz_m, geom.z_max_m - 1.5 * grid.dz_m, size=n_pairs)
    e_vr = rng.normal(0.0, 2.0e5, size=n_pairs)
    e_vt = rng.normal(vt_drift_e, 2.0e5, size=n_pairs)
    e_vz = rng.normal(vz_drift_e, 2.0e5, size=n_pairs)
    i_vr = rng.normal(0.0, 1.5e3, size=n_pairs)
    i_vt = rng.normal(0.0, 1.5e3, size=n_pairs)
    i_vz = rng.normal(6.0e3, 1.5e3, size=n_pairs)
    electrons = ParticleArrays(r.copy(), z.copy(), e_vr, e_vt, e_vz)
    ions = ParticleArrays(r.copy(), z.copy(), i_vr, i_vt, i_vz)
    return electrons, ions


# ---------------------------------------------------------------------------
# 1. DarwinEMCoupler + live CPU Simulation (10 steps, div(B), checkpoint, telemetry)
# ---------------------------------------------------------------------------


def test_darwin_coupler_cpu_simulation_10_steps_div_b_checkpoint_and_telemetry() -> None:
    """Coupled 10-step CPU PIC + Darwin EM run verifies B_self response, div(B_self)<1e-14, telemetry, and checkpoint parity."""

    grid, ext_field = _tiny_grid_and_field(nr=8, nz=16)
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=2.0e-12,
        macro_weight=5.0e6,
        seed=7,
        seed_plasma=SeedPlasmaConfig(density_per_m3=5.0e16, electron_temperature_ev=5.0, ion_temperature_ev=0.2),
        poisson=PoissonConfig2D(method="direct", relative_tolerance=1e-11),
        limits=StabilityLimits(
            max_omega_pe_dt=2.0,
            max_omega_ce_dt=2.0,
            max_cell_debye_ratio=50.0,
            max_particle_courant=1.5,
            max_collision_probability=0.9,
        ),
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        device_sync_steps=10,
        ion_subcycle=1,
    )
    sim = Simulation(cfg, ext_field, backend="cpu")

    # Replace initial zero-drift seed with explicit Hall + discharge drifting plasma so both J_theta and J_z are strong
    init_state = sim.export_state()
    e_p, i_p = _make_drifting_state_particles(grid, n_pairs=320, seed=77)
    init_state.electrons = e_p
    init_state.ions = i_p
    sim.load_state(init_state)

    darwin_cfg = DarwinEMConfig(
        enabled=True,
        include_self_b_theta=True,
        include_self_b_rz=True,
        include_inductive_e_theta=True,
        damping_alpha=0.7,
        max_b_self_t=0.5,
        boundary_mode="open",
    )
    coupler = DarwinEMCoupler.from_simulation(sim, config=darwin_cfg)

    checkpoint_payload: dict[str, object] | None = None
    coupler_resumed: DarwinEMCoupler | None = None
    last_res = None

    for step_idx in range(10):
        sim.advance(1)
        state = sim.export_state()
        res = coupler.step_from_state(
            state,
            cfg.dt_s,
            macro_weight=cfg.macro_weight,
            update_backend=sim.backend,
        )
        last_res = res

        # Exact discrete solenoidal condition on poloidal self-field at every step
        div_b = divergence_b_rz_cpu(grid, res.b_r_self, res.b_z_self)
        scale_b = max(res.max_b_self_t / min(grid.dr_m, grid.dz_m), 1.0)
        assert float(np.max(np.abs(div_b))) / scale_b < 1.0e-14

        # Verify CPU backend magnetic field equals B_ext + B_self
        assert np.allclose(sim.backend.field.b_r_t, ext_field.b_r_t + res.b_r_self, rtol=0.0, atol=1e-15)
        assert np.allclose(sim.backend.field.b_z_t, ext_field.b_z_t + res.b_z_self, rtol=0.0, atol=1e-15)

        if step_idx == 4:
            checkpoint_payload = coupler.export_state()
            coupler_resumed = DarwinEMCoupler(
                sim.masks, ext_field.b_r_t, ext_field.b_z_t, config=darwin_cfg
            )
            coupler_resumed.load_state(checkpoint_payload)
        elif step_idx > 4:
            assert coupler_resumed is not None
            res_resumed = coupler_resumed.step_from_state(
                state,
                cfg.dt_s,
                macro_weight=cfg.macro_weight,
                update_backend=None,
            )
            # Exact checkpoint parity for all Darwin field outputs
            assert np.array_equal(res_resumed.a_theta, res.a_theta)
            assert np.array_equal(res_resumed.b_r_self, res.b_r_self)
            assert np.array_equal(res_resumed.b_theta_self, res.b_theta_self)
            assert np.array_equal(res_resumed.b_z_self, res.b_z_self)
            assert np.array_equal(res_resumed.e_theta_ind, res.e_theta_ind)
            assert res_resumed.magnetic_energy_j == res.magnetic_energy_j
            assert res_resumed.max_b_self_t == res.max_b_self_t

    assert last_res is not None
    assert coupler.step_count == 10
    # Self-fields genuinely respond to Hall (J_theta -> B_r, B_z, E_theta) & discharge (J_z -> B_theta)
    assert last_res.max_b_self_t > 0.0
    assert float(np.max(np.abs(last_res.b_theta_self))) > 0.0
    assert float(np.max(np.abs(last_res.b_z_self))) > 0.0
    assert float(np.max(np.abs(last_res.e_theta_ind))) > 0.0
    assert last_res.magnetic_energy_j > 0.0
    assert last_res.clamped_nodes == 0

    # Verify telemetry dict schema & exact unit conversions
    telem = coupler.telemetry_dict(last_res)
    expected_keys = {
        "darwin_max_b_self_mt",
        "darwin_max_b_theta_mt",
        "darwin_max_e_theta_v_m",
        "darwin_magnetic_energy_uj",
        "darwin_clamped_nodes",
    }
    assert set(telem.keys()) == expected_keys
    assert all(isinstance(v, float) and np.isfinite(v) for v in telem.values())
    assert telem["darwin_max_b_self_mt"] == pytest.approx(last_res.max_b_self_t * 1e3, rel=1e-14)
    assert telem["darwin_max_b_theta_mt"] == pytest.approx(float(np.max(np.abs(last_res.b_theta_self))) * 1e3, rel=1e-14)
    assert telem["darwin_max_e_theta_v_m"] == pytest.approx(float(np.max(np.abs(last_res.e_theta_ind))), rel=1e-14)
    assert telem["darwin_magnetic_energy_uj"] == pytest.approx(last_res.magnetic_energy_j * 1e6, rel=1e-14)
    assert telem["darwin_clamped_nodes"] == 0.0


# ---------------------------------------------------------------------------
# 2. DarwinEMCoupler in-place wp.copy on live WarpBackend (ZERO CUDA graph recaptures)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _cuda_available(), reason="CUDA GPU required for WarpBackend step_graph test")
def test_darwin_coupler_warp_cuda_in_place_zero_graph_recaptures() -> None:
    """In-place wp.copy B-field updates on WarpBackend(cuda:0, step_graph=True) cause ZERO graph recaptures."""

    grid, ext_field = _tiny_grid_and_field(nr=8, nz=16)
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=2.0e-12,
        macro_weight=5.0e6,
        seed=11,
        seed_plasma=SeedPlasmaConfig(density_per_m3=5.0e16, electron_temperature_ev=5.0, ion_temperature_ev=0.2),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-9),
        limits=StabilityLimits(
            max_omega_pe_dt=2.0,
            max_omega_ce_dt=2.0,
            max_cell_debye_ratio=50.0,
            max_particle_courant=1.5,
            max_collision_probability=0.9,
        ),
        series_interval_steps=2,
        runtime_stability_check_steps=2,
        device_sync_steps=2,
        ion_subcycle=1,
    )
    sim = Simulation(cfg, ext_field, backend="warp-cuda", device="cuda:0", step_graph=True)

    # Load drifting plasma so Darwin currents are strong, then warm up to capture the step graph
    st0 = sim.export_state()
    e_p, i_p = _make_drifting_state_particles(grid, n_pairs=320, seed=91)
    st0.electrons = e_p
    st0.ions = i_p
    sim.load_state(st0)

    sim.advance(2)
    assert sim.backend.step_graph is True
    assert sim.backend.step_graph_active is True
    assert sim.backend.graph_captures >= 1

    captures_before = sim.backend.graph_captures
    br_ptr_before = sim.backend.b_r.ptr
    bz_ptr_before = sim.backend.b_z.ptr

    darwin_cfg = DarwinEMConfig(enabled=True, damping_alpha=1.0, boundary_mode="open")
    coupler = DarwinEMCoupler.from_simulation(sim, config=darwin_cfg)
    assert coupler.b_r_ext_dev is not None
    assert coupler.b_z_ext_dev is not None

    # Execute 3 alternating Darwin B-field updates + CUDA-graph-replayed PIC batches
    for cycle in range(3):
        state = sim.export_state()
        res_cpu = coupler.step_from_state(
            state,
            cfg.dt_s,
            macro_weight=cfg.macro_weight,
            update_backend=sim.backend,
        )
        assert res_cpu.max_b_self_t > 0.0
        assert sim.backend.b_r.ptr == br_ptr_before
        assert sim.backend.b_z.ptr == bz_ptr_before

        # Verify GPU B-field buffers actually received B_ext + B_self in-place
        gpu_br = sim.backend.b_r.numpy().reshape(grid.node_shape)
        gpu_bz = sim.backend.b_z.numpy().reshape(grid.node_shape)
        assert np.allclose(gpu_br, ext_field.b_r_t + res_cpu.b_r_self, rtol=0.0, atol=1e-14)
        assert np.allclose(gpu_bz, ext_field.b_z_t + res_cpu.b_z_self, rtol=0.0, atol=1e-14)
        # External device baseline copy remains untouched
        assert np.allclose(coupler.b_z_ext_dev.numpy().reshape(grid.node_shape), ext_field.b_z_t, rtol=0.0, atol=1e-15)

        sim.advance(2)
        # ZERO CUDA graph recaptures across every Darwin update!
        assert sim.backend.graph_captures == captures_before, (
            f"Darwin update at cycle {cycle} triggered CUDA graph recapture: "
            f"{sim.backend.graph_captures} != {captures_before}"
        )

    # Also verify GPU-direct current deposition path matches CPU step_from_state & preserves graphs
    state_now = sim.export_state()
    coupler_ref = DarwinEMCoupler.from_simulation(sim, config=darwin_cfg)
    coupler_ref.load_state(coupler.export_state())
    res_ref = coupler_ref.step_from_state(state_now, cfg.dt_s, macro_weight=cfg.macro_weight, update_backend=None)
    res_gpu = coupler.step_from_warp_backend(sim.backend, cfg.dt_s)
    assert np.allclose(res_gpu.b_r_self, res_ref.b_r_self, rtol=1e-12, atol=1e-15)
    assert np.allclose(res_gpu.b_theta_self, res_ref.b_theta_self, rtol=1e-12, atol=1e-15)
    assert np.allclose(res_gpu.b_z_self, res_ref.b_z_self, rtol=1e-12, atol=1e-15)
    sim.advance(2)
    assert sim.backend.graph_captures == captures_before


# ---------------------------------------------------------------------------
# 3. Azimuthal3DMultiRankRunner: 10-step 4-rank vs 1-rank exact (< 1e-12) parity
# ---------------------------------------------------------------------------


def test_azimuthal_3d_multirank_10_step_4rank_vs_1rank_parity() -> None:
    """4-rank decomposed 3D3V PIC matches 1-rank global run to < 1e-12 across 10 steps."""

    grid, ext_field = _tiny_grid_and_field(nr=8, nz=16)
    masks = build_mesh_masks(grid)
    az_cfg = AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=2, sector_fraction=1.0)
    potentials = BoundaryPotentials(anode_v=120.0, exit_v=0.0)

    # Deterministic 3D3V plasma with m=0, m=1, and m=2 azimuthal structure and fast axial/azimuthal motion
    # so particles actively migrate across rank boundaries and wrap periodically across theta = 0 / 2*pi.
    rng = np.random.default_rng(2026)
    geom = grid.geometry
    n_e = 240
    n_i = 240

    r_e = geom.bore_radius_m * np.sqrt(rng.uniform(0.10, 0.80, size=n_e))
    z_e = rng.uniform(geom.z_min_m + 1.2 * grid.dz_m, geom.z_max_m - 1.2 * grid.dz_m, size=n_e)
    # Seed non-uniform azimuth so m=0, m=1, and m=2 all have strong non-zero mode energies
    th_raw_e = rng.uniform(0.0, 2.0 * pi, size=n_e)
    th_e = np.mod(th_raw_e + 0.35 * np.sin(th_raw_e) + 0.20 * np.sin(2.0 * th_raw_e), 2.0 * pi)
    vr_e = rng.normal(0.0, 4.0e5, size=n_e)
    vt_e = rng.normal(2.5e6, 5.0e5, size=n_e)
    vz_e = rng.normal(2.0e6, 1.5e6, size=n_e)

    r_i = geom.bore_radius_m * np.sqrt(rng.uniform(0.10, 0.80, size=n_i))
    z_i = rng.uniform(geom.z_min_m + 1.2 * grid.dz_m, geom.z_max_m - 1.2 * grid.dz_m, size=n_i)
    th_i = rng.uniform(0.0, 2.0 * pi, size=n_i)
    vr_i = rng.normal(0.0, 8.0e3, size=n_i)
    vt_i = rng.normal(5.0e3, 8.0e3, size=n_i)
    vz_i = rng.normal(1.2e4, 8.0e3, size=n_i)

    electrons = ParticleArrays(r_e, z_e, vr_e, vt_e, vz_e)
    ions = ParticleArrays(r_i, z_i, vr_i, vt_i, vz_i)

    common_kwargs = dict(
        azimuthal_config=az_cfg,
        potentials=potentials,
        b_r_t=ext_field.b_r_t,
        b_z_t=ext_field.b_z_t,
        dt_s=1.0e-11,
        macro_weight=2.0e5,
        ion_subcycle=1,
        fixed_point=True,
        boundary_mode="absorbing",
        poisson_relative_tolerance=1.0e-12,
    )

    runner_1 = Azimuthal3DMultiRankRunner(
        masks,
        decomp_config=DomainDecompConfig(num_ranks=1, halo_cells=2, balance_interval_steps=5),
        dynamic_load_balance=False,
        **common_kwargs,
    )
    runner_4 = Azimuthal3DMultiRankRunner(
        masks,
        decomp_config=DomainDecompConfig(num_ranks=4, halo_cells=2, balance_interval_steps=5),
        dynamic_load_balance=True,
        **common_kwargs,
    )

    runner_1.load_particles(electrons.copy(), th_e.copy(), ions.copy(), th_i.copy())
    runner_4.load_particles(electrons.copy(), th_e.copy(), ions.copy(), th_i.copy())

    hist_1 = runner_1.run(10)
    hist_4 = runner_4.run(10)

    total_migrated_e = sum(r.migrated_electrons for r in hist_4)
    assert total_migrated_e > 0, "Expected cross-rank electron migration during 10-step 4-rank run"
    assert isinstance(runner_4.communicator, LocalInMemoryCommunicator)
    assert runner_4.communicator.neighbor_exchanges > 0
    assert runner_4.communicator.alltoall_calls > 0
    assert runner_4.communicator.bytes_transferred > 0

    for step_idx, (r1, r4) in enumerate(zip(hist_1, hist_4), start=1):
        phi_scale = max(1.0, float(np.max(np.abs(r1.phi_v))))
        phi_rel_err = float(np.max(np.abs(r4.phi_v - r1.phi_v))) / phi_scale
        assert phi_rel_err < 1.0e-12, f"step {step_idx}: phi_rel_err={phi_rel_err:.3e}"

        assert r4.electron_count == r1.electron_count, f"step {step_idx}: electron count mismatch"
        assert r4.ion_count == r1.ion_count, f"step {step_idx}: ion count mismatch"

        ke_rel_err = abs(r4.total_kinetic_energy_j - r1.total_kinetic_energy_j) / max(r1.total_kinetic_energy_j, 1e-30)
        assert ke_rel_err < 1.0e-12, f"step {step_idx}: ke_rel_err={ke_rel_err:.3e}"

        assert r1.mode_energies_j.shape == (3,)
        for m in (0, 1, 2):
            assert r1.mode_energies_j[m] > 0.0, f"step {step_idx}: expected nonzero mode m={m} energy"
            m_rel_err = abs(r4.mode_energies_j[m] - r1.mode_energies_j[m]) / max(r1.mode_energies_j[m], 1e-30)
            assert m_rel_err < 1.0e-12, f"step {step_idx} mode m={m}: rel_err={m_rel_err:.3e}"


# ---------------------------------------------------------------------------
# 4. Spoke-mode detection test: seeded m = 1 density perturbation
# ---------------------------------------------------------------------------


def test_azimuthal_3d_m1_spoke_mode_detection_and_e_theta_drift() -> None:
    """Seeding an m=1 density perturbation yields dominant m=1 electrostatic mode energy and nonzero E_theta drift."""

    grid, _ = _tiny_grid_and_field(nr=8, nz=16)
    masks = build_mesh_masks(grid)
    az_cfg = AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=3, sector_fraction=1.0)
    decomp_cfg = DomainDecompConfig(num_ranks=4, halo_cells=2, balance_interval_steps=50)

    # Pure axial B_z with grounded electrodes so background m=0 electrostatic energy is strictly 0
    b_r = np.zeros(grid.node_shape, dtype=np.float64)
    b_z = np.full(grid.node_shape, 0.04, dtype=np.float64)

    # Build deterministic concentric rings in (r, z, theta) with identical particle coordinates
    # for electrons and ions:
    # - Baseline: uniform weights -> exact local charge neutrality (E = 0, E_theta = 0)
    # - Spoke run: electron weight_mult = 1 + 0.45 * cos(theta) -> exact zero m=0 net charge
    #   and pure m=1 azimuthal spoke charge perturbation!
    r_vals = np.linspace(0.25 * grid.geometry.bore_radius_m, 0.75 * grid.geometry.bore_radius_m, 4)
    z_vals = np.linspace(
        grid.geometry.z_min_m + 2.0 * grid.dz_m,
        grid.geometry.z_max_m - 2.0 * grid.dz_m,
        6,
    )
    th_vals = az_cfg.theta_rad
    rr, zz, tt = np.meshgrid(r_vals, z_vals, th_vals, indexing="ij")
    r_flat = rr.ravel()
    z_flat = zz.ravel()
    th_flat = tt.ravel()
    n_p = r_flat.size
    zeros = np.zeros(n_p, dtype=np.float64)

    # Give particles small thermal-like radial velocity so they stay well inside channel
    w_uniform = np.ones(n_p, dtype=np.float64)
    w_m1 = 1.0 + 0.45 * np.cos(th_flat)

    e_base = ParticleArrays(r_flat.copy(), z_flat.copy(), zeros.copy(), zeros.copy(), zeros.copy(), weight_mult=w_uniform.copy())
    i_base = ParticleArrays(r_flat.copy(), z_flat.copy(), zeros.copy(), zeros.copy(), zeros.copy(), weight_mult=w_uniform.copy())
    e_spoke = ParticleArrays(r_flat.copy(), z_flat.copy(), zeros.copy(), zeros.copy(), zeros.copy(), weight_mult=w_m1.copy())
    i_spoke = ParticleArrays(r_flat.copy(), z_flat.copy(), zeros.copy(), zeros.copy(), zeros.copy(), weight_mult=w_uniform.copy())

    runner_kwargs = dict(
        azimuthal_config=az_cfg,
        decomp_config=decomp_cfg,
        potentials=BoundaryPotentials(anode_v=0.0, exit_v=0.0),
        b_r_t=b_r,
        b_z_t=b_z,
        dt_s=1.0e-11,
        macro_weight=2.0e5,
        ion_subcycle=1,
        fixed_point=False,
        boundary_mode="reflecting",
        dynamic_load_balance=False,
    )

    runner_base = Azimuthal3DMultiRankRunner(masks, **runner_kwargs)
    runner_spoke = Azimuthal3DMultiRankRunner(masks, **runner_kwargs)

    runner_base.load_particles(e_base, th_flat.copy(), i_base, th_flat.copy())
    runner_spoke.load_particles(e_spoke, th_flat.copy(), i_spoke, th_flat.copy())

    res_base_list = runner_base.run(5)
    res_spoke_list = runner_spoke.run(5)

    # Step 1: exact pure m=1 mode dominance
    r_spoke_0 = res_spoke_list[0]
    assert int(np.argmax(r_spoke_0.mode_energies_j)) == 1
    assert r_spoke_0.mode_energies_j[1] > 0.0
    assert r_spoke_0.mode_energies_j[0] < 1.0e-20 * r_spoke_0.mode_energies_j[1]
    assert float(np.max(r_spoke_0.mode_energies_j[2:])) < 1.0e-20 * r_spoke_0.mode_energies_j[1]

    # Across all 5 steps, m=1 remains dominant and E_theta is strongly nonzero
    r_spoke_final = res_spoke_list[-1]
    r_base_final = res_base_list[-1]
    assert int(np.argmax(r_spoke_final.mode_energies_j)) == 1
    assert r_spoke_final.mode_energies_j[1] > 10.0 * r_spoke_final.mode_energies_j[0]
    assert r_spoke_final.mode_energies_j[1] > 10.0 * float(np.max(r_spoke_final.mode_energies_j[2:]))

    max_et_spoke = float(np.max(np.abs(r_spoke_final.e_theta_v_per_m)))
    max_et_base = float(np.max(np.abs(r_base_final.e_theta_v_per_m)))
    assert max_et_spoke > 1.0
    assert max_et_base < 1.0e-12

    # Telemetry reports dominant spoke mode m=1 and high spoke energy fraction
    telem = runner_spoke.telemetry_dict(r_spoke_final)
    assert telem["azimuthal_dominant_spoke_mode"] == 1.0
    assert telem["azimuthal_spoke_energy_fraction"] > 0.95
    assert telem["azimuthal_max_e_theta_v_m"] == pytest.approx(max_et_spoke, rel=1e-14)

    # Verify E_theta drives actual azimuthal particle drift (nonzero vt & theta displacement vs unperturbed baseline)
    e_fin_spoke, th_fin_spoke, _, _ = runner_spoke.gather_global_particles()
    e_fin_base, th_fin_base, _, _ = runner_base.gather_global_particles()
    assert float(np.max(np.abs(e_fin_base.vt_m_per_s))) < 1.0e-12
    assert float(np.max(np.abs(e_fin_spoke.vt_m_per_s))) > 1.0e3
    # Non-zero azimuthal angular drift driven by E_theta & E x B
    dtheta = np.abs(np.arctan2(np.sin(th_fin_spoke - th_fin_base), np.cos(th_fin_spoke - th_fin_base)))
    assert float(np.max(dtheta)) > 1.0e-6


# ---------------------------------------------------------------------------
# 5. Dynamic load balancing & checkpoint persistence on Azimuthal3DMultiRankRunner
# ---------------------------------------------------------------------------


def test_azimuthal_3d_dynamic_load_balance_and_checkpoint_roundtrip() -> None:
    """Skewed plasma triggers dynamic rebalancing that reduces rank imbalance, and export/load replays bit-for-bit."""

    grid, ext_field = _tiny_grid_and_field(nr=8, nz=16)
    masks = build_mesh_masks(grid)
    az_cfg = AzimuthalModeConfig(enabled=True, n_theta=8, max_mode=2)
    decomp_cfg = DomainDecompConfig(num_ranks=4, halo_cells=2, balance_interval_steps=2)

    rng = np.random.default_rng(55)
    geom = grid.geometry
    n_p = 200
    # Heavily concentrate 85% of particles near the anode (first quarter of domain)
    n_anode = int(0.85 * n_p)
    z_skew = np.concatenate([
        rng.uniform(geom.z_min_m + 0.5 * grid.dz_m, geom.z_min_m + 3.5 * grid.dz_m, size=n_anode),
        rng.uniform(geom.z_min_m + 3.5 * grid.dz_m, geom.z_max_m - 0.5 * grid.dz_m, size=n_p - n_anode),
    ])
    r_p = geom.bore_radius_m * np.sqrt(rng.uniform(0.1, 0.8, size=n_p))
    th_p = rng.uniform(0.0, 2.0 * pi, size=n_p)
    v0 = rng.normal(0.0, 2.0e5, size=n_p)
    v_i = rng.normal(0.0, 1.0e3, size=n_p)

    electrons = ParticleArrays(r_p.copy(), z_skew.copy(), v0.copy(), v0.copy(), v0.copy())
    ions = ParticleArrays(r_p.copy(), z_skew.copy(), v_i.copy(), v_i.copy(), v_i.copy())

    runner = Azimuthal3DMultiRankRunner(
        masks,
        azimuthal_config=az_cfg,
        decomp_config=decomp_cfg,
        potentials=BoundaryPotentials(50.0, 0.0),
        b_r_t=ext_field.b_r_t,
        b_z_t=ext_field.b_z_t,
        dt_s=5.0e-12,
        macro_weight=1.0e5,
        boundary_mode="reflecting",
        dynamic_load_balance=True,
    )
    runner.load_particles(electrons, th_p.copy(), ions, th_p.copy())

    res1 = runner.step()
    assert res1.rebalanced is False
    imb_before = res1.load_imbalance
    assert imb_before > 1.0

    res2 = runner.step()
    assert res2.rebalanced is True
    assert res2.load_imbalance < imb_before
    assert res2.electron_count == n_p
    assert res2.ion_count == n_p

    # Checkpoint export/load exact replay over the next 3 steps
    ckpt = runner.export_state()
    runner_clone = Azimuthal3DMultiRankRunner(
        masks,
        azimuthal_config=az_cfg,
        decomp_config=decomp_cfg,
        potentials=BoundaryPotentials(50.0, 0.0),
        b_r_t=ext_field.b_r_t,
        b_z_t=ext_field.b_z_t,
        dt_s=5.0e-12,
        macro_weight=1.0e5,
        boundary_mode="reflecting",
        dynamic_load_balance=True,
    )
    runner_clone.load_state(ckpt)

    for _ in range(3):
        a = runner.step()
        b = runner_clone.step()
        assert np.allclose(a.phi_v, b.phi_v, rtol=0.0, atol=1e-15)
        assert a.total_kinetic_energy_j == pytest.approx(b.total_kinetic_energy_j, rel=1e-15, abs=0.0)
        assert a.z_splits == b.z_splits
        assert np.allclose(a.mode_energies_j, b.mode_energies_j, rtol=0.0, atol=1e-30)
