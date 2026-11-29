"""Workstream 3 tests: GMG launch reduction, residual-controlled V-cycle batching & K=5 aliasing check.

Covers:
1. Exact float64 parity (<= 1e-14) of fused ``mg_prolong_jacobi_kernel`` against separate
   ``mg_prolong_kernel`` + ``mg_jacobi_kernel`` on 5-point fine and 9-point coarse levels.
2. Exact float64 parity (<= 1e-14) of fused ``mg_restrict_kernel`` (zero-start first pre-sweep)
   and coalesced transposed ``mg_dense_kernel``.
3. Exact kernel-launch count verification via ``wp.launch`` instrumentation across all
   ``(pre, post)`` sweep configurations (confirming zero ``mg_copy_kernel`` launches and
   exact reduction vs the pre-optimization launch count).
4. ``PoissonConfig2D.mg_batch_cycles`` validation and configuration-identity invariance
   (omitted from ``to_dict()`` when ``None`` so existing ``config_sha256`` hashes are unchanged).
5. Bounded residual-controlled V-cycle batching on ``MultigridPoisson2D`` (CPU) and
   ``WarpPoissonMG`` (Warp direct path): early stopping on warm starts, non-divisible
   remainder capping, fail-closed ``PIC2DConvergenceError``, and ``last_cycles_used`` tracking.
6. Quantitative K=5 vs K=1 diagnostic sampling aliasing check with Coulomb (period 10) enabled
   across all 5 phase offsets and all 10 Coulomb subcycle phases.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cft_revival.pic2d import artifacts
from cft_revival.pic2d.coulomb import COULOMB_KEYS, CoulombConfig
from cft_revival.pic2d.fields import linear_psi_field_map
from cft_revival.pic2d.mcc import MCCConfig, XenonCrossSections
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    EV_J,
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
    PIC2DConvergenceError,
    PIC2DValidationError,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.poisson import BlockTridiagonalSolver
from cft_revival.pic2d.poisson_mg import MultigridPoisson2D
from cft_revival.pic2d.simulation import (
    InjectionConfig,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
    window_peak_debye,
)

warp = pytest.importorskip("warp")

from cft_revival.pic2d import warp_poisson_mg as wmg  # noqa: E402
from cft_revival.pic2d.warp_backend import device_available, resolve_device  # noqa: E402
from cft_revival.pic2d.warp_poisson_mg import WarpPoissonMG  # noqa: E402

CFT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)
PLUME_GEOMETRY = ChannelGeometry(
    2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3,
    plume_radius_m=12.0e-3, plume_length_m=12.0e-3, body_dielectric_radius_m=4.4e-3,
)
POTENTIALS = BoundaryPotentials(300.0, 0.0)
DEVICES = [device for device in ("cpu", "cuda:0") if device_available(device)]
MODERN = Path(__file__).resolve().parents[2]
V4_PROTOCOL = MODERN / "experiments" / "pic2d_cft_steady_state_v4" / "protocol.json"
V4_CONFIG_SHA256_CUDA = "f10772b25b030e2ba9d86cbd48b9972b9e143cce689e0b0ee8d4d6f10ccc685f"


def _split_source(masks, seed: int):
    generator = np.random.default_rng(seed)
    q_e = np.zeros(masks.grid.node_shape)
    q_i = np.zeros(masks.grid.node_shape)
    surface = np.zeros(masks.grid.node_shape)
    q_e[masks.plasma_node] = -1.0e-15 * generator.random(masks.plasma_node.sum())
    q_i[masks.plasma_node] = 1.0e-15 * generator.random(masks.plasma_node.sum())
    surface[masks.wall_node] = -2.0e-16
    source = (q_e + q_i) * masks.charge_to_source + surface
    source[~masks.unknown_node] = 0.0
    return (q_e, q_i, surface), source


def _baseline_launch_count(depth: int, cycles: int, pre: int, post: int) -> int:
    """Pre-optimization launch count formula from original WarpPoissonMG._count_launches."""

    per_cycle = (depth - 1) * (pre + post + 2 + (pre % 2) + (post % 2)) + 1
    return 12 + cycles * per_cycle


def _to_device(arr: np.ndarray, device):
    return warp.array(np.ascontiguousarray(arr, dtype=np.float64).ravel(), dtype=warp.float64, device=device)


# ----------------------------------------------------------------------------- 1. Fused kernels exactness

@pytest.mark.skipif(not DEVICES, reason="no Warp device available")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("geometry, nr, nz", [(CFT_GEOMETRY, 30, 240), (PLUME_GEOMETRY, 60, 180)])
def test_mg_prolong_jacobi_matches_separate_prolong_and_jacobi_to_machine_precision(device, geometry, nr, nz):
    """Fused mg_prolong_jacobi_kernel must match separate mg_prolong_kernel + mg_jacobi_kernel
    to <= 1e-14 relative error on both level 0 (5-point) and coarse levels (9-point Galerkin)."""

    resolved = resolve_device(device)
    masks = build_mesh_masks(Grid2D(geometry, nr, nz))
    solver = WarpPoissonMG(masks, POTENTIALS, PoissonConfig2D(method="device-mg"), resolved, use_graph=False)
    rng = np.random.default_rng(17)
    omega = solver.omega

    for depth in range(len(solver.levels) - 1):
        level = solver.levels[depth]
        coarse = solver.levels[depth + 1]
        active_fine = level.active.numpy() != 0
        active_coarse = coarse.active.numpy() != 0

        x_in_host = np.where(active_fine, rng.standard_normal(level.count) * 100.0, 0.0)
        b_host = np.where(active_fine, rng.standard_normal(level.count) * 1.0e-12, 0.0)
        xc_host = np.where(active_coarse, rng.standard_normal(coarse.count) * 50.0, 0.0)

        x_in = _to_device(x_in_host, resolved)
        x_sep = _to_device(x_in_host, resolved)
        b_dev = _to_device(b_host, resolved)
        xc_dev = _to_device(xc_host, resolved)
        x_ref = warp.zeros(level.count, dtype=warp.float64, device=resolved)
        x_fused = warp.zeros(level.count, dtype=warp.float64, device=resolved)

        # Reference: separate prolong (in-place onto x_sep) followed by Jacobi into x_ref
        warp.launch(wmg.mg_prolong_kernel, dim=level.count,
                    inputs=[xc_dev, level.p_idx, level.p_w, x_sep], device=resolved)
        warp.launch(wmg.mg_jacobi_kernel, dim=level.count,
                    inputs=[x_sep, b_dev, level.active, level.ni, level.nj, level.diag, level.inv_diag,
                            level.a_e, level.a_n, level.a_ne, level.a_nw, omega, x_ref], device=resolved)

        # Fused: reads read-only x_in and xc_dev, writes directly to x_fused
        warp.launch(wmg.mg_prolong_jacobi_kernel, dim=level.count,
                    inputs=[x_in, xc_dev, level.p_idx, level.p_w,
                            b_dev, level.active, level.ni, level.nj, level.diag, level.inv_diag,
                            level.a_e, level.a_n, level.a_ne, level.a_nw, omega, x_fused], device=resolved)
        warp.synchronize_device(resolved)

        ref = x_ref.numpy()
        fused = x_fused.numpy()
        scale = max(float(np.abs(ref).max()), 1.0)
        assert float(np.abs(fused - ref).max()) <= 1.0e-14 * scale
        # Read-only guarantee: x_in is untouched
        np.testing.assert_array_equal(x_in.numpy(), x_in_host)
        # Inactive nodes stay identically zero
        assert np.all(fused[~active_fine] == 0.0)


@pytest.mark.skipif(not DEVICES, reason="no Warp device available")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("geometry, nr, nz", [(CFT_GEOMETRY, 30, 240), (PLUME_GEOMETRY, 60, 180)])
def test_mg_restrict_fused_presweep_and_coalesced_dense_match_reference(device, geometry, nr, nz):
    """Fused restrict + zero-start first pre-sweep and transposed coalesced dense solve match to <= 1e-14."""

    resolved = resolve_device(device)
    masks = build_mesh_masks(Grid2D(geometry, nr, nz))
    solver = WarpPoissonMG(masks, POTENTIALS, PoissonConfig2D(method="device-mg"), resolved, use_graph=False)
    rng = np.random.default_rng(23)

    # Check fused restrict + first pre-sweep from level 0 -> level 1
    fine, coarse = solver.levels[0], solver.levels[1]
    active_f = fine.active.numpy() != 0
    x_f = _to_device(np.where(active_f, rng.standard_normal(fine.count) * 100.0, 0.0), resolved)
    b_f = _to_device(np.where(active_f, rng.standard_normal(fine.count) * 1.0e-12, 0.0), resolved)

    b_sep = warp.zeros(coarse.count, dtype=warp.float64, device=resolved)
    x_zero = warp.zeros(coarse.count, dtype=warp.float64, device=resolved)
    x_ref = warp.zeros(coarse.count, dtype=warp.float64, device=resolved)
    b_fused = warp.zeros(coarse.count, dtype=warp.float64, device=resolved)
    x_fused = warp.zeros(coarse.count, dtype=warp.float64, device=resolved)

    warp.launch(wmg.mg_restrict_kernel, dim=coarse.count,
                inputs=[x_f, b_f, fine.active, fine.ni, fine.nj, fine.diag,
                        fine.a_e, fine.a_n, fine.a_ne, fine.a_nw, fine.r_idx, fine.r_w,
                        b_sep, x_zero, coarse.inv_diag, 0.0], device=resolved)
    warp.launch(wmg.mg_jacobi_kernel, dim=coarse.count,
                inputs=[x_zero, b_sep, coarse.active, coarse.ni, coarse.nj, coarse.diag, coarse.inv_diag,
                        coarse.a_e, coarse.a_n, coarse.a_ne, coarse.a_nw, solver.omega, x_ref], device=resolved)

    warp.launch(wmg.mg_restrict_kernel, dim=coarse.count,
                inputs=[x_f, b_f, fine.active, fine.ni, fine.nj, fine.diag,
                        fine.a_e, fine.a_n, fine.a_ne, fine.a_nw, fine.r_idx, fine.r_w,
                        b_fused, x_fused, coarse.inv_diag, solver.omega], device=resolved)
    warp.synchronize_device(resolved)

    np.testing.assert_array_equal(b_fused.numpy(), b_sep.numpy())
    ref = x_ref.numpy()
    fused = x_fused.numpy()
    scale = max(float(np.abs(ref).max()), 1.0)
    assert float(np.abs(fused - ref).max()) <= 1.0e-14 * scale

    # Check coalesced transposed dense solve on coarsest level
    coarsest = solver.levels[-1]
    active_c = coarsest.active.numpy() != 0
    b_c_host = np.where(active_c, rng.standard_normal(coarsest.count) * 1.0e-12, 0.0)
    b_c_dev = _to_device(b_c_host, resolved)
    x_c_dev = warp.zeros(coarsest.count, dtype=warp.float64, device=resolved)
    warp.launch(wmg.mg_dense_kernel, dim=solver.coarsest_count,
                inputs=[solver.coarsest_inverse_t, solver.coarsest_gather, solver.coarsest_count, b_c_dev, x_c_dev],
                device=resolved)
    warp.synchronize_device(resolved)
    idx = solver.hierarchy.coarsest_active_index
    expected = np.zeros(coarsest.count, dtype=np.float64)
    expected[idx] = solver.hierarchy.coarsest_inverse @ b_c_host[idx]
    actual = x_c_dev.numpy()
    assert float(np.abs(actual - expected).max()) <= 1.0e-14 * max(float(np.abs(expected).max()), 1.0)
    assert np.all(actual[~active_c] == 0.0)


# ----------------------------------------------------------------------------- 2. Launch count reduction

@pytest.mark.skipif(not DEVICES, reason="no Warp device available")
@pytest.mark.parametrize("pre, post", [(2, 2), (1, 1), (1, 2), (2, 1), (2, 0), (0, 2)])
def test_launch_count_matches_actual_launches_eliminates_copies_and_matches_numpy(pre, post, monkeypatch):
    """Instrument wp.launch to verify exact launch count, zero copy kernels, strict reduction vs
    baseline, and numerical parity with MultigridPoisson2D for even and odd sweep counts."""

    assert not hasattr(wmg, "mg_copy_kernel")
    resolved = resolve_device("cpu")
    masks = build_mesh_masks(Grid2D(CFT_GEOMETRY, 30, 240))
    parts, source = _split_source(masks, 31)
    config = PoissonConfig2D(method="device-mg", mg_cycles=6, mg_pre_sweeps=pre, mg_post_sweeps=post, relative_tolerance=1e-4)
    solver = WarpPoissonMG(masks, POTENTIALS, config, resolved, use_graph=False)
    d_qe, d_qi, d_surf = (_to_device(p, resolved) for p in parts)
    d_phi = warp.zeros(masks.grid.node_shape[0] * masks.grid.node_shape[1], dtype=warp.float64, device=resolved)
    # Warm-load module before counting
    solver.bind(d_qe, d_qi, d_surf, d_phi)
    d_phi.zero_()

    launched: list[str] = []
    original = warp.launch

    def counting_launch(kernel, *args, **kwargs):
        launched.append(getattr(kernel, "key", getattr(kernel, "__name__", str(kernel))))
        return original(kernel, *args, **kwargs)

    monkeypatch.setattr(warp, "launch", counting_launch)
    solver.solve_sequence(d_qe, d_qi, d_surf, d_phi)
    warp.synchronize_device(resolved)

    assert len(launched) == solver.launches_per_solve
    assert all("mg_copy_kernel" not in name for name in launched)
    baseline = _baseline_launch_count(len(solver.levels), config.mg_cycles, pre, post)
    assert solver.launches_per_solve < baseline, (pre, post, solver.launches_per_solve, baseline)
    if post >= 1:
        assert any("mg_prolong_jacobi_kernel" in name for name in launched)
        assert not any(name.endswith("mg_prolong_kernel") for name in launched)
    else:
        assert any("mg_prolong_kernel" in name for name in launched)

    # Parity with numpy reference for the exact same (pre, post, cycles)
    phi_warp = d_phi.numpy().reshape(masks.grid.node_shape)
    phi_numpy, _, _ = MultigridPoisson2D(masks, config).run_cycles(source, POTENTIALS)
    assert float(np.abs(phi_warp - phi_numpy).max()) <= 1.0e-9


@pytest.mark.skipif(not DEVICES, reason="no Warp device available")
def test_production_grid_launch_count_reduction_numbers():
    """Verify exact before -> after launch counts on 3-, 4- and 5-level production hierarchies."""

    resolved = resolve_device("cpu")
    cases = [
        # (geometry, nr, nz, expected_depth, baseline_launches, optimized_launches)
        (CFT_GEOMETRY, 30, 240, 3, 194, 149),
        (CFT_GEOMETRY, 60, 480, 4, 278, 205),
        (PLUME_GEOMETRY, 240, 720, 5, 362, 261),
    ]
    mg = PoissonConfig2D(method="device-mg")
    for geometry, nr, nz, expected_depth, baseline, optimized in cases:
        masks = build_mesh_masks(Grid2D(geometry, nr, nz))
        solver = WarpPoissonMG(masks, POTENTIALS, mg, resolved, use_graph=False)
        assert len(solver.levels) == expected_depth
        assert _baseline_launch_count(expected_depth, mg.mg_cycles, mg.mg_pre_sweeps, mg.mg_post_sweeps) == baseline
        assert solver.launches_per_solve == optimized
        assert solver.describe()["launches_per_solve"] == optimized
        assert solver.describe()["v_cycle_launch_count"] == solver.v_cycle_launch_count


# ----------------------------------------------------------------------------- 3. Config identity & batching

def test_mg_batch_cycles_validation_and_identity_invariance():
    """mg_batch_cycles=None must be omitted from to_dict() so every existing config_sha256 is 100% unchanged."""

    from experiments.pic2d_cft_steady_state_v1 import run as runner

    default_mg = PoissonConfig2D(method="device-mg")
    explicit_none = PoissonConfig2D(method="device-mg", mg_batch_cycles=None)
    assert default_mg.mg_batch_cycles is None
    assert default_mg.to_dict() == explicit_none.to_dict()
    assert default_mg.to_dict()["multigrid"] == {
        "cycles": 14, "pre_sweeps": 2, "post_sweeps": 2, "omega": 0.8, "coarsest_max_unknowns": 1024,
    }
    assert "batch_cycles" not in default_mg.to_dict()["multigrid"]
    assert artifacts.content_hash(default_mg.to_dict()) == artifacts.content_hash(explicit_none.to_dict())

    batched_2 = PoissonConfig2D(method="device-mg", mg_batch_cycles=2)
    batched_4 = PoissonConfig2D(method="device-mg", mg_batch_cycles=4)
    assert batched_2.to_dict()["multigrid"]["batch_cycles"] == 2
    assert batched_4.to_dict()["multigrid"]["batch_cycles"] == 4
    assert artifacts.content_hash(batched_2.to_dict()) != artifacts.content_hash(default_mg.to_dict())
    assert artifacts.content_hash(batched_2.to_dict()) != artifacts.content_hash(batched_4.to_dict())

    # Legacy non-MG methods ignore mg_batch_cycles in to_dict(); v4 production hash stays pinned
    direct = PoissonConfig2D(method="device-direct")
    assert "multigrid" not in direct.to_dict()
    protocol = runner.load_protocol(V4_PROTOCOL)
    assert artifacts.config_identity(runner.build_config(protocol, backend="warp-cuda")) == V4_CONFIG_SHA256_CUDA

    # Validation bounds: 1 <= mg_batch_cycles <= mg_cycles, integer only
    for bad in (0, -1, True, 2.5, 15):
        with pytest.raises(PIC2DValidationError):
            PoissonConfig2D(method="device-mg", mg_cycles=14, mg_batch_cycles=bad)  # type: ignore[arg-type]


@pytest.mark.skipif(not DEVICES, reason="no Warp device available")
@pytest.mark.parametrize("geometry, nr, nz", [(CFT_GEOMETRY, 30, 240), (PLUME_GEOMETRY, 60, 180)])
@pytest.mark.parametrize("batch_cycles", [2, 4])
def test_residual_controlled_batching_early_stops_and_matches_cpu_warp(geometry, nr, nz, batch_cycles):
    """Residual-controlled batching meets the strict true-residual contract, stops early on warm starts,
    agrees between MultigridPoisson2D and WarpPoissonMG, and records last_cycles_used."""

    resolved = resolve_device("cpu")
    masks = build_mesh_masks(Grid2D(geometry, nr, nz))
    parts, source = _split_source(masks, 41)
    reference = BlockTridiagonalSolver(masks).solve(source, POTENTIALS).phi_v
    config = PoissonConfig2D(method="device-mg", mg_cycles=14, mg_batch_cycles=batch_cycles)

    cpu_solver = MultigridPoisson2D(masks, config)
    warp_solver = WarpPoissonMG(masks, POTENTIALS, config, resolved, use_graph=False)
    d_qe, d_qi, d_surf = (_to_device(p, resolved) for p in parts)
    d_phi = warp.zeros(masks.grid.node_shape[0] * masks.grid.node_shape[1], dtype=warp.float64, device=resolved)
    warp_solver.bind(d_qe, d_qi, d_surf, d_phi)
    assert warp_solver.graph is None  # batched mode never captures a fixed-cycle graph in bind()

    # 1. Cold start
    d_phi.zero_()
    cpu_cold = cpu_solver.solve(source, POTENTIALS)
    w_cycles, w_res, w_tol = warp_solver.solve(d_qe, d_qi, d_surf, d_phi)
    warp.synchronize_device(resolved)
    phi_warp_cold = d_phi.numpy().reshape(masks.grid.node_shape).copy()

    assert cpu_cold.diagnostics.converged
    assert cpu_solver.last_cycles_used == cpu_cold.diagnostics.iterations
    assert warp_solver.last_cycles_used == w_cycles
    assert 1 <= w_cycles <= config.mg_cycles
    assert w_cycles == cpu_solver.last_cycles_used
    assert w_res <= w_tol and cpu_cold.diagnostics.true_residual_l2 <= cpu_cold.diagnostics.tolerance
    assert float(np.abs(phi_warp_cold - reference).max()) <= 1.0e-8
    assert float(np.abs(cpu_cold.phi_v - reference).max()) <= 1.0e-8
    v_res, v_tol = warp_solver.verify()
    assert v_res <= v_tol and 0.0 < warp_solver.last_worst_ratio <= 1.0

    # 2. Warm start (1% step-to-step perturbation -> must stop strictly early!)
    rng = np.random.default_rng(77)
    warm_phi = reference.copy()
    warm_phi[masks.unknown_node] += 1.0e-3 * rng.standard_normal(masks.unknown_count)
    cpu_warm = cpu_solver.solve(source, POTENTIALS, initial_phi_v=warm_phi)
    warp.copy(d_phi, _to_device(warm_phi, resolved))
    w_warm_cycles, w_warm_res, w_warm_tol = warp_solver.solve(d_qe, d_qi, d_surf, d_phi)
    warp.synchronize_device(resolved)
    phi_warp_warm = d_phi.numpy().reshape(masks.grid.node_shape).copy()

    assert cpu_warm.diagnostics.converged
    assert w_warm_cycles < config.mg_cycles
    assert cpu_solver.last_cycles_used == w_warm_cycles
    assert w_warm_res <= w_warm_tol
    assert float(np.abs(phi_warp_warm - reference).max()) <= 1.0e-8
    v_res, v_tol = warp_solver.verify()
    assert v_res <= v_tol

    # 3. Exact warm start -> stops after a single batch
    cpu_exact = cpu_solver.solve(source, POTENTIALS, initial_phi_v=reference)
    warp.copy(d_phi, _to_device(reference, resolved))
    w_exact_cycles, _, _ = warp_solver.solve(d_qe, d_qi, d_surf, d_phi)
    assert cpu_exact.diagnostics.iterations == batch_cycles
    assert cpu_solver.last_cycles_used == batch_cycles
    assert w_exact_cycles == batch_cycles and warp_solver.last_cycles_used == batch_cycles
    warp_solver.verify()


@pytest.mark.skipif(not DEVICES, reason="no Warp device available")
def test_residual_controlled_batching_fails_closed_and_respects_hard_cycle_cap():
    """Starved mg_cycles with non-divisible mg_batch_cycles fails closed with PIC2DConvergenceError
    and never executes more than mg_cycles total V-cycles."""

    resolved = resolve_device("cpu")
    masks = build_mesh_masks(Grid2D(CFT_GEOMETRY, 30, 240))
    parts, source = _split_source(masks, 53)
    # 5 cycles with batch=2 -> batches (2, 2, 1) = 5 max, insufficient to hit 1e-10 from cold start
    config = PoissonConfig2D(method="device-mg", mg_cycles=5, mg_batch_cycles=2, relative_tolerance=1e-10)

    cpu_solver = MultigridPoisson2D(masks, config)
    with pytest.raises(PIC2DConvergenceError):
        cpu_solver.solve(source, POTENTIALS)
    assert cpu_solver.last_cycles_used == 5

    warp_solver = WarpPoissonMG(masks, POTENTIALS, config, resolved, use_graph=False)
    d_qe, d_qi, d_surf = (_to_device(p, resolved) for p in parts)
    d_phi = warp.zeros(masks.grid.node_shape[0] * masks.grid.node_shape[1], dtype=warp.float64, device=resolved)
    warp_solver.bind(d_qe, d_qi, d_surf, d_phi)
    d_phi.zero_()
    with pytest.raises(PIC2DConvergenceError):
        warp_solver.solve(d_qe, d_qi, d_surf, d_phi)
    assert warp_solver.last_cycles_used == 5
    with pytest.raises(PIC2DConvergenceError):
        warp_solver.verify()


# ----------------------------------------------------------------------------- 4. K=5 vs K=1 aliasing check

MOMENT_KEYS = ("e_weight", "e_vr", "e_vt", "e_vz", "e_v2")


def _mean_te_ev(sums: dict[str, np.ndarray], plasma_mask: np.ndarray) -> float:
    """Weight-averaged isotropic electron temperature in eV over active plasma nodes."""

    w = sums["e_weight"][plasma_mask]
    active = w > 0.0
    if not np.any(active):
        return 0.0
    vr = sums["e_vr"][plasma_mask][active] / w[active]
    vt = sums["e_vt"][plasma_mask][active] / w[active]
    vz = sums["e_vz"][plasma_mask][active] / w[active]
    v2 = sums["e_v2"][plasma_mask][active] / w[active]
    thermal_v2 = np.maximum(v2 - (vr**2 + vt**2 + vz**2), 0.0)
    t_node = ELECTRON_MASS_KG * thermal_v2 / (3.0 * EV_J)
    return float(np.sum(w[active] * t_node) / np.sum(w[active]))


def test_k5_vs_k1_diagnostic_sampling_aliasing_with_coulomb_period_10():
    """Quantitative phase-aliasing verification for K=5 vs K=1 moment sampling with Coulomb (period 10).

    When Coulomb runs every 10 steps (at the end of steps 9, 19, 29, ...) and diagnostic moments
    are sampled every K=5 steps (at the start of steps 0, 5, 10, 15, ... for offset 0), K=5 observes
    only two of the ten subcycle phases ({offset, offset + 5} mod 10). This test measures and reports
    the exact discrepancy across all 5 phase offsets and all 10 Coulomb phases on a fast discharge fixture.
    """

    grid = Grid2D(CFT_GEOMETRY, 12, 96)
    masks = build_mesh_masks(grid)
    field = linear_psi_field_map(grid, 2.0)
    xs = XenonCrossSections.from_file()
    coulomb = CoulombConfig(enabled=True, cycle_steps=10)
    steps = 60  # 6 full Coulomb periods (10 steps each) = 12 K=5 samples per offset

    def make_config(k: int) -> PIC2DConfig:
        return PIC2DConfig(
            grid=grid, potentials=POTENTIALS, dt_s=5.0e-12, macro_weight=2.0e6, seed=7,
            injection=InjectionConfig(0.05, 2.0), seed_plasma=SeedPlasmaConfig(1.0e16, 5.0),
            mcc=MCCConfig(1.0e21), poisson=PoissonConfig2D(method="direct"),
            reference_density_per_m3=1.0e16, reference_electron_temperature_ev=5.0,
            limits=StabilityLimits(max_cell_debye_ratio=2.0),
            series_interval_steps=steps, ion_subcycle=4, coulomb=coulomb, moment_sample_interval=k,
        )

    sim_k1 = Simulation(make_config(1), field, cross_sections=xs, backend="cpu")
    sim_k5 = Simulation(make_config(5), field, cross_sections=xs, backend="cpu")

    # Step K=1 one step at a time to capture the exact per-step moment deposit at every step s = 0..steps-1
    per_step_moments: list[dict[str, np.ndarray]] = []
    n_e_sum = np.zeros(grid.node_shape, dtype=np.float64)
    for _ in range(steps):
        sim_k1.run(1, accumulate_from_step=0)
        inc = sim_k1.diagnostic_sums()
        per_step_moments.append({key: inc[key].copy() for key in MOMENT_KEYS})
        n_e_sum += inc["n_e"]
        sim_k1.backend.reset_diagnostics()

    sim_k5.run(steps, accumulate_from_step=0)

    # 1. Dynamics and Coulomb tallies are bitwise invariant to K=5
    a, b = sim_k1.state, sim_k5.state
    for species in ("electrons", "ions"):
        for comp in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s"):
            np.testing.assert_array_equal(getattr(getattr(a, species), comp), getattr(getattr(b, species), comp))
    np.testing.assert_array_equal(a.phi_v, b.phi_v)
    assert a.cumulative == b.cumulative
    assert a.cumulative["coulomb_ee_pairs"] + a.cumulative["coulomb_ei_pairs"] > 0.0
    for key in COULOMB_KEYS:
        assert key in a.cumulative

    # 2. Verify K=5 Simulation matches phase offset 0 (s % 5 == 0) bitwise
    k5_sums = sim_k5.diagnostic_sums()
    assert int(k5_sums["moment_samples"][0]) == steps // 5
    offset0 = {key: sum(per_step_moments[s][key] for s in range(0, steps, 5)) for key in MOMENT_KEYS}
    for key in MOMENT_KEYS:
        np.testing.assert_array_equal(k5_sums[key], offset0[key], err_msg=key)

    # 3. Aggregate K=1 and all 5 K=5 phase offsets (phi = 0..4), plus partition-of-unity check
    k1_totals = {key: sum(m[key] for m in per_step_moments) for key in MOMENT_KEYS}
    k1_full = {**k1_totals, "n_e": n_e_sum, "moment_samples": np.array([steps], dtype=np.int64)}
    offset_totals = [
        {key: sum(per_step_moments[s][key] for s in range(phi, steps, 5)) for key in MOMENT_KEYS}
        for phi in range(5)
    ]
    for key in MOMENT_KEYS:
        summed_offsets = sum(offset_totals[phi][key] for phi in range(5))
        np.testing.assert_allclose(
            summed_offsets, k1_totals[key], rtol=1e-13,
            atol=1e-13 * max(float(np.abs(k1_totals[key]).max()), 1.0),
        )

    # 4. Quantitative phase-aliasing metrics: T_e mean, peak-Debye gate, occupancy, Coulomb-phase spread
    cfg_k1 = make_config(1)
    te_k1 = _mean_te_ev(k1_full, masks.plasma_node)
    gate_k1 = window_peak_debye(masks, cfg_k1, k1_full, steps, min_mean_occupancy=1.0)
    assert te_k1 > 0.0 and np.isfinite(te_k1)
    assert np.isfinite(gate_k1["t_e_peak_ev"]) and np.isfinite(gate_k1["cells_per_debye"])

    offset_reports: list[dict[str, float | bool]] = []
    for phi in range(5):
        sums_phi = {
            **offset_totals[phi],
            "n_e": n_e_sum,
            "moment_samples": np.array([steps // 5], dtype=np.int64),
        }
        te_phi = _mean_te_ev(sums_phi, masks.plasma_node)
        gate_phi = window_peak_debye(masks, cfg_k1, sums_phi, steps, min_mean_occupancy=1.0)
        offset_reports.append({
            "offset": phi,
            "te_mean_ev": te_phi,
            "te_mean_rel_diff": abs(te_phi - te_k1) / te_k1,
            "te_peak_ev": float(gate_phi["t_e_peak_ev"]),
            "te_peak_rel_diff": abs(float(gate_phi["t_e_peak_ev"]) - float(gate_k1["t_e_peak_ev"])) / max(float(gate_k1["t_e_peak_ev"]), 1e-30),
            "debye_ratio_rel_diff": abs(float(gate_phi["cells_per_debye"]) - float(gate_k1["cells_per_debye"])) / max(float(gate_k1["cells_per_debye"]), 1e-30),
            "occ_rel_diff": abs(float(gate_phi["mean_macro_particles_at_peak"]) - float(gate_k1["mean_macro_particles_at_peak"])) / max(float(gate_k1["mean_macro_particles_at_peak"]), 1e-30),
            "resolved_matches": bool(gate_phi["resolved"]) == bool(gate_k1["resolved"]),
        })

    # Per-Coulomb-phase (s % 10 == 0..9) temperature profile: phase 0 is immediately after Coulomb (steps 10, 20, ...)
    phase10_te = [
        _mean_te_ev({key: sum(per_step_moments[s][key] for s in range(p, steps, 10)) for key in MOMENT_KEYS}, masks.plasma_node)
        for p in range(10)
    ]
    max_te_mean_rel_diff = max(float(r["te_mean_rel_diff"]) for r in offset_reports)
    max_te_peak_rel_diff = max(float(r["te_peak_rel_diff"]) for r in offset_reports)
    max_debye_rel_diff = max(float(r["debye_ratio_rel_diff"]) for r in offset_reports)
    max_occ_rel_diff = max(float(r["occ_rel_diff"]) for r in offset_reports)
    phase10_spread_rel = (max(phase10_te) - min(phase10_te)) / te_k1

    # Report exact quantitative measurements (visible with pytest -s)
    print(
        f"\n[K=5 vs K=1 Coulomb period-10 aliasing report] "
        f"K=1 T_e_mean={te_k1:.6f} eV, T_e_peak={gate_k1['t_e_peak_ev']:.6f} eV, "
        f"max |dT_e_mean|/T_e={max_te_mean_rel_diff:.4e}, "
        f"max |dT_e_peak|/T_e={max_te_peak_rel_diff:.4e}, "
        f"max |d(dx/lambda_D)|={max_debye_rel_diff:.4e}, "
        f"max |docc|/occ={max_occ_rel_diff:.4e}, "
        f"10-phase Coulomb spread={phase10_spread_rel:.4e}"
    )

    assert all(r["resolved_matches"] for r in offset_reports), offset_reports
    assert max_te_mean_rel_diff < 0.02, offset_reports
    assert max_te_peak_rel_diff < 0.03, offset_reports
    assert max_debye_rel_diff < 0.02, offset_reports
    assert max_occ_rel_diff < 0.02, offset_reports
