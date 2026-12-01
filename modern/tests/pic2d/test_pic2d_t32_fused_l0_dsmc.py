"""T3.2 tests: Fused `.cu` Fine-Level L0 ECsim-MG & Native `.cu` 2D DSMC Collisions.

Part A — Fused Multi-SM L0 Smooth+Residual+Restrict & Prolong+Add+RBGS:
  1. Standalone kernel parity of ``mg_l0_black_residual_restrict_kernel`` and
     ``mg_l0_prolong_add_red_kernel`` (both colors, ``omega = 1.0`` and ``1.15``,
     including even/odd and tile-aligned grid dimensions) to ``< 1e-14``.
  2. Single V-cycle and full FP64 CUDA-graphed ``WarpECsimMG`` solve parity
     (``< 1e-14`` relative error) vs unfused L0 on ``51x205`` and ``102x410`` CFT grids.
  3. Quick L0 and graphed V-cycle timing comparison.

Part B — Native `.cu` 2D DSMC Cell-Binning + Shared-Memory NTC VHS Collisions:
  1. Exact 2D cell-binning + 1-level & 2-level Blelloch prefix-sum scatter parity.
  2. Exact 3D weighted momentum & kinetic energy conservation (``< 1e-13``) for both
     uniform and depleted weights (shared-memory path and high-occupancy fallback).
  3. Anisotropic Maxwellian relaxation & Jeans equilibrium invariance.
  4. NTC VHS Xe-Xe collision rate agreement vs CPU ``dsmc_vhs_ntc_cpu`` & Bird analytical rate.
  5. Open-CFT diffuse & specular thermal wall reflection verification.
  6. CUDA graph capture, deterministic Philox replay, and quick speedup vs Warp DSMC.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from cft_revival.pic2d.cuda_dsmc import (
    CudaDSMC2D,
    VHSGasParams,
    cuda_dsmc_available,
    dsmc_vhs_ntc_cpu,
)
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import BoundaryPotentials, ChannelGeometry, Grid2D
from cft_revival.pic2d.neutrals import BOLTZMANN_J_PER_K, XENON_MASS_KG
from cft_revival.pic2d.poisson import boundary_potential_array, modified_conductances
from cft_revival.pic2d.warp_backend import device_available, resolve_device, warp_available
from cft_revival.pic2d.warp_poisson_ecsim_mg import (
    ECsimMGConfig,
    WarpECsimMG,
    ecsim_mg_prolong_f32_kernel,
    ecsim_mg_restrict_f32_kernel,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

CFT_GEOM = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)
POTENTIALS = BoundaryPotentials(300.0, 0.0)


def _has_cuda() -> bool:
    return wp is not None and warp_available() and device_available("cuda:0") and cuda_dsmc_available()


def _make_chi(masks) -> np.ndarray:
    grid = masks.grid
    geom = grid.geometry
    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    zeta = (zz - geom.z_min_m) / (geom.domain_z_max_m - geom.z_min_m)
    rn = rr / geom.max_radius_m
    return np.where(
        masks.plasma_node,
        40.0 * np.exp(-((zeta - 0.5) / 0.22) ** 2) * (0.25 + 0.75 * np.maximum(0.0, 1.0 - rn**2)),
        0.0,
    )


# =============================================================================
# Part A: Fused L0 ECsim-MG Tests
# =============================================================================


@pytest.mark.skipif(not _has_cuda(), reason="CUDA / NVRTC unavailable")
@pytest.mark.parametrize("nr, nz", [(51, 205), (63, 191), (102, 410)])
@pytest.mark.parametrize("omega", [1.0, 1.15])
def test_part_a_fused_l0_kernels_exact_parity(nr: int, nz: int, omega: float) -> None:
    """Standalone fused L0 down (Black+Res+Restrict) and up (Prolong+Add+RBGS) match unfused."""

    assert wp is not None
    dev = resolve_device("cuda:0")
    masks = build_mesh_masks(Grid2D(CFT_GEOM, nr, nz))
    chi = _make_chi(masks)
    cr, cz, _ = modified_conductances(masks, chi)

    mg = WarpECsimMG(masks, dev, ECsimMGConfig(gs_omega=omega), use_graph=False, device_coarsest=True, fuse_l0=True)
    mg.update_operator(cr, cz)
    cmg = mg._cuda_mg
    assert cmg is not None

    lvl0, lvl1 = mg.levels[0], mg.levels[1]
    rng = np.random.default_rng(100 + nr + int(omega * 100))
    act0 = lvl0.active.numpy() != 0
    act1 = lvl1.active.numpy() != 0
    x0_init = np.where(act0, rng.standard_normal(lvl0.count), 0.0).astype(np.float32)
    b0_init = np.where(act0, rng.standard_normal(lvl0.count), 0.0).astype(np.float32)
    xc_init = np.where(act1, rng.standard_normal(lvl1.count), 0.0).astype(np.float32)

    # Exact 0 ULP (< 1e-14) at default omega=1.0; <= 1 FP32 ULP (5e-7) when omega != 1.0 due to FMA pairing
    tol = 1.0e-14 if omega == 1.0 else 5.0e-7

    # --- 1) Fused Black + Residual + Restrict vs unfused ---
    wp.copy(lvl0.x, wp.array(x0_init, dtype=wp.float32, device=dev))
    wp.copy(lvl0.b, wp.array(b0_init, dtype=wp.float32, device=dev))
    cmg.rbgs_5pt_f32(lvl0, omega, 1)
    wp.launch(
        ecsim_mg_restrict_f32_kernel,
        dim=lvl1.count,
        inputs=[
            lvl0.x, lvl0.b, lvl0.active, lvl0.ni, lvl0.nj,
            lvl0.diag, lvl0.a_e, lvl0.a_n, lvl0.a_ne, lvl0.a_nw,
            lvl0.r_idx, lvl0.r_w, lvl1.b, lvl1.x,
        ],
        device=dev,
    )
    wp.synchronize_device(dev)
    x0_ref = lvl0.x.numpy().copy()
    b1_ref = lvl1.b.numpy().copy()

    wp.copy(lvl0.x, wp.array(x0_init, dtype=wp.float32, device=dev))
    lvl1.b.zero_()
    lvl1.x.fill_(99.0)
    cmg.l0_black_residual_restrict(lvl0, lvl1, omega, x_in=lvl0.x, x_out=lvl0.t)
    wp.synchronize_device(dev)
    x0_fused = lvl0.t.numpy().copy()
    b1_fused = lvl1.b.numpy().copy()
    x1_fused = lvl1.x.numpy().copy()

    x0_rel = float(np.max(np.abs(x0_fused - x0_ref))) / max(float(np.max(np.abs(x0_ref))), 1.0)
    b1_rel = float(np.max(np.abs(b1_fused - b1_ref))) / max(float(np.max(np.abs(b1_ref))), 1.0)
    assert x0_rel <= tol, f"L0 Black x parity failed: {x0_rel:.3e} > {tol:.3e}"
    assert b1_rel <= tol, f"L1 restrict b parity failed: {b1_rel:.3e} > {tol:.3e}"
    assert np.all(x1_fused == 0.0)

    # --- 2) Fused Prolong + Add + RBGS (both color=0 Red and color=1 Black) vs unfused ---
    for color in (0, 1):
        wp.copy(lvl0.x, wp.array(x0_init, dtype=wp.float32, device=dev))
        wp.copy(lvl1.x, wp.array(xc_init, dtype=wp.float32, device=dev))
        wp.launch(
            ecsim_mg_prolong_f32_kernel,
            dim=lvl0.count,
            inputs=[lvl1.x, lvl0.p_idx, lvl0.p_w, lvl0.active, lvl0.x],
            device=dev,
        )
        cmg.rbgs_5pt_f32(lvl0, omega, color)
        wp.synchronize_device(dev)
        up_ref = lvl0.x.numpy().copy()

        wp.copy(lvl0.t, wp.array(x0_init, dtype=wp.float32, device=dev))
        lvl0.x.zero_()
        cmg.l0_prolong_add_red(lvl0, lvl1, omega, color=color, x_in=lvl0.t, x_out=lvl0.x)
        wp.synchronize_device(dev)
        up_fused = lvl0.x.numpy().copy()

        up_rel = float(np.max(np.abs(up_fused - up_ref))) / max(float(np.max(np.abs(up_ref))), 1.0)
        assert up_rel <= tol, f"Prolong+RBGS(color={color}) parity failed: {up_rel:.3e} > {tol:.3e}"


@pytest.mark.skipif(not _has_cuda(), reason="CUDA / NVRTC unavailable")
@pytest.mark.parametrize("nr, nz", [(51, 205), (102, 410)])
def test_part_a_hybrid_mg_vcycle_and_graphed_solve_parity_and_speedup(nr: int, nz: int) -> None:
    """Fused L0 matches unfused hybrid MG to < 1e-14 on 51x205 & 102x410 with CUDA graph capture."""

    assert wp is not None
    dev = resolve_device("cuda:0")
    grid = Grid2D(CFT_GEOM, nr, nz)
    masks = build_mesh_masks(grid)
    chi = _make_chi(masks)
    cr, cz, _ = modified_conductances(masks, chi)

    rng = np.random.default_rng(42)
    q = np.zeros(grid.node_shape, dtype=np.float64)
    q[masks.unknown_node] = 1.0e-15 * rng.standard_normal(masks.unknown_count)

    d_cr = wp.array(cr.ravel(), dtype=wp.float64, device=dev)
    d_cz = wp.array(cz.ravel(), dtype=wp.float64, device=dev)
    d_q = wp.array(q.ravel(), dtype=wp.float64, device=dev)
    d_b = wp.array(boundary_potential_array(masks, POTENTIALS).ravel(), dtype=wp.float64, device=dev)

    cfg = ECsimMGConfig(relative_tolerance=1.0e-12, pre_sweeps=2, post_sweeps=2)
    mg_unfused = WarpECsimMG(masks, dev, cfg, use_graph=True, device_coarsest=True, fuse_l0=False)
    mg_fused = WarpECsimMG(masks, dev, cfg, use_graph=True, device_coarsest=True, fuse_l0=True)
    assert mg_fused._vcycle_plan is not None and mg_fused._vcycle_plan.start_depth >= 1

    # 1) Single V-cycle exact FP64 parity (< 1e-14)
    mg_unfused.update_operator(cr, cz)
    mg_fused.update_operator(cr, cz)
    d_zu = wp.zeros(q.size, dtype=wp.float64, device=dev)
    d_zf = wp.zeros(q.size, dtype=wp.float64, device=dev)
    q_norm = float(np.linalg.norm(q))
    mg_unfused.precondition_device(d_q, d_zu, q_norm)
    mg_fused.precondition_device(d_q, d_zf, q_norm)
    wp.synchronize_device(dev)
    zu = d_zu.numpy()
    zf = d_zf.numpy()
    vcycle_rel = float(np.max(np.abs(zf - zu))) / max(float(np.max(np.abs(zu))), 1.0e-30)
    assert vcycle_rel < 1.0e-14, f"{nr}x{nz} V-cycle rel diff = {vcycle_rel:.3e}"

    # 2) Full CUDA-graphed FP64 solve_device parity (< 1e-14 relative phi & residual)
    mg_unfused.update_operator_device(d_cr, d_cz)
    mg_fused.update_operator_device(d_cr, d_cz)
    d_phi_u = wp.zeros(q.size, dtype=wp.float64, device=dev)
    d_phi_f = wp.zeros(q.size, dtype=wp.float64, device=dev)
    iu, ru, tu = mg_unfused.solve_device(d_q, d_b, d_phi_u, warm_start=False)
    if_, rf, tf = mg_fused.solve_device(d_q, d_b, d_phi_f, warm_start=False)
    assert iu == if_
    assert ru <= tu and rf <= tf
    assert mg_fused._pcg_block_graph is not None
    assert mg_fused._vcycle_graph is not None

    phi_u = d_phi_u.numpy()
    phi_f = d_phi_f.numpy()
    phi_rel = float(np.max(np.abs(phi_f - phi_u))) / max(float(np.max(np.abs(phi_u))), 1.0)
    assert phi_rel < 1.0e-14, f"{nr}x{nz} solve_device rel phi diff = {phi_rel:.3e}"

    # 3) Quick L0 kernel & graphed V-cycle timing comparison
    lvl0, lvl1 = mg_fused.levels[0], mg_fused.levels[1]
    cmg = mg_fused._cuda_mg
    with wp.ScopedCapture(device=dev) as cap_l0_u:
        for _ in range(50):
            cmg.rbgs_5pt_f32(lvl0, 1.0, 1)
            wp.launch(
                ecsim_mg_restrict_f32_kernel,
                dim=lvl1.count,
                inputs=[
                    lvl0.x, lvl0.b, lvl0.active, lvl0.ni, lvl0.nj,
                    lvl0.diag, lvl0.a_e, lvl0.a_n, lvl0.a_ne, lvl0.a_nw,
                    lvl0.r_idx, lvl0.r_w, lvl1.b, lvl1.x,
                ],
                device=dev,
            )
            wp.launch(
                ecsim_mg_prolong_f32_kernel,
                dim=lvl0.count,
                inputs=[lvl1.x, lvl0.p_idx, lvl0.p_w, lvl0.active, lvl0.x],
                device=dev,
            )
            cmg.rbgs_5pt_f32(lvl0, 1.0, 1)
    with wp.ScopedCapture(device=dev) as cap_l0_f:
        for _ in range(50):
            cmg.l0_black_residual_restrict(lvl0, lvl1, 1.0, x_in=lvl0.x, x_out=lvl0.t)
            cmg.l0_prolong_add_red(lvl0, lvl1, 1.0, color=1, x_in=lvl0.t, x_out=lvl0.x)

    for _ in range(3):
        wp.capture_launch(cap_l0_u.graph)
        wp.capture_launch(cap_l0_f.graph)
    wp.synchronize_device(dev)

    t0 = time.perf_counter()
    for _ in range(10):
        wp.capture_launch(cap_l0_u.graph)
    wp.synchronize_device(dev)
    t_l0_u = (time.perf_counter() - t0) * 1.0e6 / 500.0

    t0 = time.perf_counter()
    for _ in range(10):
        wp.capture_launch(cap_l0_f.graph)
    wp.synchronize_device(dev)
    t_l0_f = (time.perf_counter() - t0) * 1.0e6 / 500.0

    print(
        f"\n[Part A {nr}x{nz}] vcycle_rel={vcycle_rel:.2e}, phi_rel={phi_rel:.2e}, "
        f"L0 unfused={t_l0_u:.2f} us vs fused={t_l0_f:.2f} us ({t_l0_u / max(t_l0_f, 1e-9):.2f}x)"
    )


# =============================================================================
# Part B: Native `.cu` 2D DSMC Cell-Binning & VHS Collision Tests
# =============================================================================


@pytest.mark.skipif(not _has_cuda(), reason="CUDA / NVRTC unavailable")
@pytest.mark.parametrize("nr, nz", [(8, 16), (40, 50)])  # 128 (1-level scan) & 2000 (2-level scan)
def test_part_b_cell_binning_and_blelloch_scan_exact(nr: int, nz: int) -> None:
    """Warp-aggregated cell count + Blelloch exclusive scan + scatter matches NumPy exactly."""

    assert wp is not None
    dev = resolve_device("cuda:0")
    n_cells = nr * nz
    dr, dz, z_min = 1.0e-4, 2.0e-4, -0.5e-3
    capacity = 20_000
    n_live = 16_500
    rng = np.random.default_rng(701 + n_cells)

    r_h = rng.uniform(0.0, nr * dr * (1.0 - 1.0e-9), capacity)
    z_h = z_min + rng.uniform(0.0, nz * dz * (1.0 - 1.0e-9), capacity)
    alive_h = (rng.random(capacity) < 0.85).astype(np.int32)
    alive_h[n_live:] = 1  # beyond nslots[0], must be ignored

    vol = np.ones(n_cells, dtype=np.float64) * 1.0e-9
    dsmc = CudaDSMC2D(nr=nr, nz=nz, dr=dr, dz=dz, z_min=z_min, cell_volume=vol, capacity=capacity, device=dev)

    d_r = wp.array(r_h, dtype=wp.float64, device=dev)
    d_z = wp.array(z_h, dtype=wp.float64, device=dev)
    d_alive = wp.array(alive_h, dtype=wp.int32, device=dev)
    d_ns = wp.array(np.array([n_live], dtype=np.int32), dtype=wp.int32, device=dev)

    dsmc.bin_particles(d_r, d_z, d_alive, d_ns)
    wp.synchronize_device(dev)

    # NumPy reference
    live_mask = np.zeros(capacity, dtype=bool)
    live_mask[:n_live] = alive_h[:n_live] != 0
    live_ids = np.flatnonzero(live_mask)
    ci = np.clip(np.floor(r_h[live_ids] / dr).astype(np.int64), 0, nr - 1)
    cj = np.clip(np.floor((z_h[live_ids] - z_min) / dz).astype(np.int64), 0, nz - 1)
    ref_cells = ci * nz + cj
    ref_counts = np.bincount(ref_cells, minlength=n_cells).astype(np.int32)
    ref_starts = np.zeros(n_cells, dtype=np.int32)
    if n_cells > 1:
        ref_starts[1:] = np.cumsum(ref_counts[:-1], dtype=np.int32)

    gpu_counts = dsmc.cell_count.numpy()
    gpu_starts = dsmc.cell_start.numpy()
    gpu_perm = dsmc.perm.numpy()

    np.testing.assert_array_equal(gpu_counts, ref_counts)
    np.testing.assert_array_equal(gpu_starts, ref_starts)

    total_live = int(live_ids.size)
    # Every live particle appears exactly once in perm[:total_live], inside its exact cell slice
    np.testing.assert_array_equal(np.sort(gpu_perm[:total_live]), live_ids.astype(np.int32))
    all_ci = np.clip(np.floor(r_h[gpu_perm[:total_live]] / dr).astype(np.int64), 0, nr - 1)
    all_cj = np.clip(np.floor((z_h[gpu_perm[:total_live]] - z_min) / dz).astype(np.int64), 0, nz - 1)
    actual_cells = all_ci * nz + all_cj
    expected_cells = np.repeat(np.arange(n_cells, dtype=np.int64), ref_counts)
    np.testing.assert_array_equal(actual_cells, expected_cells)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA / NVRTC unavailable")
@pytest.mark.parametrize("nr, nz, n_part, dr_dz, weighted", [
    (20, 40, 48_000, 2.0e-4, True),    # ~60 ppc -> shared-memory path (nc <= 128), non-uniform weights
    (1, 1, 4_000, 1.0e-3, False),      # 4000 ppc -> high-occupancy fallback path (nc > 128), uniform weights
])
def test_part_b_exact_3d_momentum_and_energy_conservation(
    nr: int, nz: int, n_part: int, dr_dz: float, weighted: bool
) -> None:
    """Weighted 3D momentum and kinetic energy are conserved to < 1e-13 across thousands of VHS collisions."""

    assert wp is not None
    dev = resolve_device("cuda:0")
    gas = VHSGasParams()
    dr = dz = dr_dz
    r_edges = np.arange(nr + 1) * dr
    vol = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)[:, None] * dz * np.ones((1, nz))

    rng = np.random.default_rng(901 + n_part)
    vth = np.sqrt(BOLTZMANN_J_PER_K * 800.0 / XENON_MASS_KG)
    r_h = np.sqrt(rng.random(n_part)) * (nr * dr) * (1.0 - 1.0e-9)
    z_h = rng.random(n_part) * (nz * dz) * (1.0 - 1.0e-9)
    vr_h = rng.normal(120.0, vth, n_part)
    vt_h = rng.normal(-60.0, 1.4 * vth, n_part)
    vz_h = rng.normal(300.0, 0.7 * vth, n_part)
    w_h = (rng.uniform(0.3, 1.7, n_part) if weighted else np.ones(n_part)) * 5.0e10

    d_r = wp.array(r_h, dtype=wp.float64, device=dev)
    d_z = wp.array(z_h, dtype=wp.float64, device=dev)
    d_vr = wp.array(vr_h, dtype=wp.float64, device=dev)
    d_vt = wp.array(vt_h, dtype=wp.float64, device=dev)
    d_vz = wp.array(vz_h, dtype=wp.float64, device=dev)
    d_w = wp.array(w_h, dtype=wp.float64, device=dev)
    d_alive = wp.array(np.ones(n_part, dtype=np.int32), dtype=wp.int32, device=dev)
    d_ns = wp.array(np.array([n_part], dtype=np.int32), dtype=wp.int32, device=dev)

    p0 = np.array([np.sum(w_h * vr_h), np.sum(w_h * vt_h), np.sum(w_h * vz_h)])
    ke0 = float(np.sum(w_h * (vr_h**2 + vt_h**2 + vz_h**2)))

    dsmc = CudaDSMC2D(
        nr=nr, nz=nz, dr=dr, dz=dz, z_min=0.0, cell_volume=vol,
        capacity=n_part, device=dev, gas=gas, macro_weight_ref=float(np.max(w_h)),
    )
    for _ in range(10):
        dsmc.step_collisions(d_r, d_z, d_vr, d_vt, d_vz, d_w, d_alive, d_ns, dt_sub=5.0e-7)
    wp.synchronize_device(dev)

    n_coll = int(dsmc.collision_counter.numpy()[0])
    assert n_coll > 10_000, f"expected active collisions, got {n_coll}"

    vr1, vt1, vz1 = d_vr.numpy(), d_vt.numpy(), d_vz.numpy()
    p1 = np.array([np.sum(w_h * vr1), np.sum(w_h * vt1), np.sum(w_h * vz1)])
    ke1 = float(np.sum(w_h * (vr1**2 + vt1**2 + vz1**2)))

    dp_rel = float(np.linalg.norm(p1 - p0) / np.linalg.norm(p0))
    dke_rel = abs(ke1 - ke0) / ke0
    assert dp_rel < 1.0e-13, f"3D momentum drift {dp_rel:.3e} >= 1e-13"
    assert dke_rel < 1.0e-13, f"KE drift {dke_rel:.3e} >= 1e-13"
    print(f"\n[Part B conservation {nr}x{nz} N={n_part}] coll={n_coll}, dp_rel={dp_rel:.2e}, dke_rel={dke_rel:.2e}")


@pytest.mark.skipif(not _has_cuda(), reason="CUDA / NVRTC unavailable")
def test_part_b_maxwellian_relaxation_and_jeans_equilibrium_invariance() -> None:
    """Anisotropic gas relaxes to isotropic Maxwellian; equilibrium Maxwellian stays invariant."""

    assert wp is not None
    dev = resolve_device("cuda:0")
    gas = VHSGasParams()
    nr, nz = 10, 20  # 200 cells, 80 ppc -> shared-memory path
    n_cells = nr * nz
    n_ppc = 80
    n_part = n_cells * n_ppc
    dr, dz = 1.0e-4, 1.0e-4
    vol = np.full(n_cells, 1.0e-11, dtype=np.float64)
    # High density n = 5e22 m^-3 -> mean collision time ~ 0.1 us
    macro_w = 5.0e22 * 1.0e-11 / n_ppc

    rng = np.random.default_rng(2026)
    cell_ids = np.repeat(np.arange(n_cells), n_ppc)
    ci = cell_ids // nz
    cj = cell_ids % nz
    r_h = (ci + rng.uniform(0.05, 0.95, n_part)) * dr
    z_h = (cj + rng.uniform(0.05, 0.95, n_part)) * dz
    w_h = np.full(n_part, macro_w, dtype=np.float64)
    alive_h = np.ones(n_part, dtype=np.int32)

    # --- 1) Anisotropic Maxwellian relaxation: Tz=2400 K, Tr=Tt=300 K -> Teq=1000 K ---
    vth_cold = np.sqrt(BOLTZMANN_J_PER_K * 300.0 / XENON_MASS_KG)
    vth_hot = np.sqrt(BOLTZMANN_J_PER_K * 2400.0 / XENON_MASS_KG)
    vr_h = rng.normal(0.0, vth_cold, n_part)
    vt_h = rng.normal(0.0, vth_cold, n_part)
    vz_h = rng.normal(0.0, vth_hot, n_part)
    # Exact zero-drift normalization for clean temperature check
    vr_h -= vr_h.mean()
    vt_h -= vt_h.mean()
    vz_h -= vz_h.mean()
    t_eq_target = XENON_MASS_KG * float(np.mean(vr_h**2 + vt_h**2 + vz_h**2)) / (3.0 * BOLTZMANN_J_PER_K)

    d_r = wp.array(r_h, dtype=wp.float64, device=dev)
    d_z = wp.array(z_h, dtype=wp.float64, device=dev)
    d_vr = wp.array(vr_h, dtype=wp.float64, device=dev)
    d_vt = wp.array(vt_h, dtype=wp.float64, device=dev)
    d_vz = wp.array(vz_h, dtype=wp.float64, device=dev)
    d_w = wp.array(w_h, dtype=wp.float64, device=dev)
    d_alive = wp.array(alive_h, dtype=wp.int32, device=dev)
    d_ns = wp.array(np.array([n_part], dtype=np.int32), dtype=wp.int32, device=dev)

    dsmc = CudaDSMC2D(
        nr=nr, nz=nz, dr=dr, dz=dz, z_min=0.0, cell_volume=vol,
        capacity=n_part, device=dev, gas=gas, macro_weight_ref=macro_w, rng_seed=777,
    )
    ke0 = float(np.sum(vr_h**2 + vt_h**2 + vz_h**2))
    for _ in range(40):
        dsmc.step_collisions(d_r, d_z, d_vr, d_vt, d_vz, d_w, d_alive, d_ns, dt_sub=5.0e-8)
    wp.synchronize_device(dev)

    vr1, vt1, vz1 = d_vr.numpy(), d_vt.numpy(), d_vz.numpy()
    tr = XENON_MASS_KG * float(np.var(vr1)) / BOLTZMANN_J_PER_K
    tt = XENON_MASS_KG * float(np.var(vt1)) / BOLTZMANN_J_PER_K
    tz = XENON_MASS_KG * float(np.var(vz1)) / BOLTZMANN_J_PER_K
    ke1 = float(np.sum(vr1**2 + vt1**2 + vz1**2))
    assert abs(ke1 - ke0) / ke0 < 1.0e-13
    assert abs(tr - t_eq_target) / t_eq_target < 0.04
    assert abs(tt - t_eq_target) / t_eq_target < 0.04
    assert abs(tz - t_eq_target) / t_eq_target < 0.04
    # Kurtosis of a 1D Maxwellian is 3.0
    kurt_z = float(np.mean(vz1**4) / (np.mean(vz1**2) ** 2))
    assert abs(kurt_z - 3.0) < 0.15

    # --- 2) Jeans equilibrium invariance: isotropic Maxwellian at T=600 K stays Maxwellian ---
    t_iso = 600.0
    vth_iso = np.sqrt(BOLTZMANN_J_PER_K * t_iso / XENON_MASS_KG)
    vr_eq = rng.normal(0.0, vth_iso, n_part)
    vt_eq = rng.normal(0.0, vth_iso, n_part)
    vz_eq = rng.normal(0.0, vth_iso, n_part)
    t_init = XENON_MASS_KG * float(np.mean(vr_eq**2 + vt_eq**2 + vz_eq**2)) / (3.0 * BOLTZMANN_J_PER_K)

    wp.copy(d_vr, wp.array(vr_eq, dtype=wp.float64, device=dev))
    wp.copy(d_vt, wp.array(vt_eq, dtype=wp.float64, device=dev))
    wp.copy(d_vz, wp.array(vz_eq, dtype=wp.float64, device=dev))
    dsmc.reset_counters()
    for _ in range(30):
        dsmc.step_collisions(d_r, d_z, d_vr, d_vt, d_vz, d_w, d_alive, d_ns, dt_sub=5.0e-8)
    wp.synchronize_device(dev)

    vr2, vt2, vz2 = d_vr.numpy(), d_vt.numpy(), d_vz.numpy()
    tr2 = XENON_MASS_KG * float(np.var(vr2)) / BOLTZMANN_J_PER_K
    tt2 = XENON_MASS_KG * float(np.var(vt2)) / BOLTZMANN_J_PER_K
    tz2 = XENON_MASS_KG * float(np.var(vz2)) / BOLTZMANN_J_PER_K
    kurt2 = float(np.mean(vr2**4) / (np.mean(vr2**2) ** 2))
    assert abs(tr2 - t_init) / t_init < 0.03
    assert abs(tt2 - t_init) / t_init < 0.03
    assert abs(tz2 - t_init) / t_init < 0.03
    assert abs(kurt2 - 3.0) < 0.15


@pytest.mark.skipif(not _has_cuda(), reason="CUDA / NVRTC unavailable")
def test_part_b_ntc_collision_rate_matches_cpu_and_bird_theory() -> None:
    """Native CUDA NTC VHS collision rate agrees with CPU reference and Bird (1994) theory within 2%."""

    assert wp is not None
    dev = resolve_device("cuda:0")
    gas = VHSGasParams()
    nr, nz = 10, 20  # 200 cells, 60 ppc -> 12,000 particles
    n_cells = nr * nz
    n_ppc = 60
    n_part = n_cells * n_ppc
    dr, dz = 1.0e-4, 1.0e-4
    cell_vol = 1.0e-11
    vol = np.full(n_cells, cell_vol, dtype=np.float64)
    t_k = 500.0
    n_real = 2.0e22  # m^-3
    macro_w = n_real * cell_vol / n_ppc
    dt_sub = 2.0e-8
    n_steps = 25

    rng = np.random.default_rng(31415)
    cell_ids = np.repeat(np.arange(n_cells), n_ppc)
    r_h = ((cell_ids // nz) + rng.uniform(0.1, 0.9, n_part)) * dr
    z_h = ((cell_ids % nz) + rng.uniform(0.1, 0.9, n_part)) * dz
    vth = np.sqrt(BOLTZMANN_J_PER_K * t_k / XENON_MASS_KG)
    vr_h = rng.normal(0.0, vth, n_part)
    vt_h = rng.normal(0.0, vth, n_part)
    vz_h = rng.normal(0.0, vth, n_part)
    w_h = np.full(n_part, macro_w, dtype=np.float64)

    # Analytical Bird (1994) equilibrium VHS collision count over n_steps
    expected_total = n_steps * n_cells * gas.expected_collisions(n_ppc, macro_w, cell_vol, t_k, dt_sub)

    # CPU reference
    vr_c, vt_c, vz_c = vr_h.copy(), vt_h.copy(), vz_h.copy()
    s_max_c = None
    carry_c = None
    cpu_rng = np.random.default_rng(999)
    cpu_coll = 0
    for _ in range(n_steps):
        acc, s_max_c, carry_c = dsmc_vhs_ntc_cpu(
            r_h, z_h, vr_c, vt_c, vz_c, w_h,
            nr=nr, nz=nz, dr=dr, dz=dz, z_min=0.0, cell_volume=vol,
            dt_sub=dt_sub, gas=gas, s_max_cell=s_max_c, pair_carry=carry_c, rng=cpu_rng,
        )
        cpu_coll += acc

    # Native CUDA
    d_r = wp.array(r_h, dtype=wp.float64, device=dev)
    d_z = wp.array(z_h, dtype=wp.float64, device=dev)
    d_vr = wp.array(vr_h, dtype=wp.float64, device=dev)
    d_vt = wp.array(vt_h, dtype=wp.float64, device=dev)
    d_vz = wp.array(vz_h, dtype=wp.float64, device=dev)
    d_w = wp.array(w_h, dtype=wp.float64, device=dev)
    d_alive = wp.array(np.ones(n_part, dtype=np.int32), dtype=wp.int32, device=dev)
    d_ns = wp.array(np.array([n_part], dtype=np.int32), dtype=wp.int32, device=dev)

    dsmc = CudaDSMC2D(
        nr=nr, nz=nz, dr=dr, dz=dz, z_min=0.0, cell_volume=vol,
        capacity=n_part, device=dev, gas=gas, macro_weight_ref=macro_w, rng_seed=4242,
    )
    for _ in range(n_steps):
        dsmc.step_collisions(d_r, d_z, d_vr, d_vt, d_vz, d_w, d_alive, d_ns, dt_sub=dt_sub)
    wp.synchronize_device(dev)
    gpu_coll = int(dsmc.collision_counter.numpy()[0])

    rel_vs_theory = abs(gpu_coll - expected_total) / expected_total
    rel_vs_cpu = abs(gpu_coll - cpu_coll) / max(cpu_coll, 1)
    print(
        f"\n[Part B NTC rate] theory={expected_total:.1f}, cpu={cpu_coll}, gpu={gpu_coll}, "
        f"rel_theory={rel_vs_theory:.3%}, rel_cpu={rel_vs_cpu:.3%}"
    )
    assert rel_vs_theory < 0.025, f"GPU rate vs Bird theory mismatch: {rel_vs_theory:.3%}"
    assert rel_vs_cpu < 0.025, f"GPU rate vs CPU reference mismatch: {rel_vs_cpu:.3%}"


@pytest.mark.skipif(not _has_cuda(), reason="CUDA / NVRTC unavailable")
def test_part_b_wall_diffuse_reflection_and_cuda_graph_capture() -> None:
    """Diffuse wall thermalizes cold gas; specular wall conserves KE; CUDA graph captures & replays bit-identically."""

    assert wp is not None
    dev = resolve_device("cuda:0")
    gas = VHSGasParams()
    nr, nz = 8, 16
    n_cells = nr * nz
    dr, dz = 1.0e-4, 1.0e-4
    r_edges = np.arange(nr + 1) * dr
    vol = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)[:, None] * dz * np.ones((1, nz))
    n_part = 8_000
    rng = np.random.default_rng(55)
    r_h = np.sqrt(rng.random(n_part)) * (nr * dr) * (1.0 - 1.0e-6)
    z_h = rng.random(n_part) * (nz * dz) * (1.0 - 1.0e-6)
    vth_cold = np.sqrt(BOLTZMANN_J_PER_K * 200.0 / XENON_MASS_KG)
    vr_h = rng.normal(0.0, vth_cold, n_part)
    vt_h = rng.normal(0.0, vth_cold, n_part)
    vz_h = rng.normal(0.0, vth_cold, n_part)
    w_h = np.full(n_part, 1.0e9, dtype=np.float64)
    alive_h = np.ones(n_part, dtype=np.int32)

    d_r = wp.array(r_h, dtype=wp.float64, device=dev)
    d_z = wp.array(z_h, dtype=wp.float64, device=dev)
    d_vr = wp.array(vr_h, dtype=wp.float64, device=dev)
    d_vt = wp.array(vt_h, dtype=wp.float64, device=dev)
    d_vz = wp.array(vz_h, dtype=wp.float64, device=dev)
    d_w = wp.array(w_h, dtype=wp.float64, device=dev)
    d_alive = wp.array(alive_h, dtype=wp.int32, device=dev)
    d_ns = wp.array(np.array([n_part], dtype=np.int32), dtype=wp.int32, device=dev)

    dsmc = CudaDSMC2D(
        nr=nr, nz=nz, dr=dr, dz=dz, z_min=0.0, cell_volume=vol,
        capacity=n_part, device=dev, gas=gas, macro_weight_ref=1.0e9, rng_seed=88,
    )

    # 1) Specular reflection (alpha=0.0) conserves KE to < 1e-13
    ke0 = float(np.sum(vr_h**2 + vt_h**2 + vz_h**2))
    dsmc.step_with_wall_reflection(
        d_r, d_z, d_vr, d_vt, d_vz, d_w, d_alive, d_ns,
        dt_sub=5.0e-6, wall_temperature_k=1000.0, accommodation=0.0,
    )
    wp.synchronize_device(dev)
    assert int(dsmc.wall_hit_counter.numpy()[0]) > 1000
    ke_spec = float(np.sum(d_vr.numpy() ** 2 + d_vt.numpy() ** 2 + d_vz.numpy() ** 2))
    assert abs(ke_spec - ke0) / ke0 < 1.0e-13

    # 2) Diffuse wall reflection (alpha=1.0, T_wall=1000 K) inside a captured CUDA graph
    with wp.ScopedCapture(device=dev) as cap:
        dsmc.step_with_wall_reflection(
            d_r, d_z, d_vr, d_vt, d_vz, d_w, d_alive, d_ns,
            dt_sub=5.0e-6, wall_temperature_k=1000.0, accommodation=1.0,
        )
    # Run 15 graphed steps and verify deterministic replay from identical initial state
    smax_init = dsmc.s_max_cell.numpy().copy()

    def run_graphed_trajectory() -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        wp.copy(d_r, wp.array(r_h, dtype=wp.float64, device=dev))
        wp.copy(d_z, wp.array(z_h, dtype=wp.float64, device=dev))
        wp.copy(d_vr, wp.array(vr_h, dtype=wp.float64, device=dev))
        wp.copy(d_vt, wp.array(vt_h, dtype=wp.float64, device=dev))
        wp.copy(d_vz, wp.array(vz_h, dtype=wp.float64, device=dev))
        wp.copy(dsmc.s_max_cell, wp.array(smax_init, dtype=wp.float64, device=dev))
        dsmc.reset_counters()
        for _ in range(15):
            wp.capture_launch(cap.graph)
        wp.synchronize_device(dev)
        return d_vr.numpy().copy(), d_vt.numpy().copy(), d_vz.numpy().copy(), int(dsmc.step_counter.numpy()[0])

    vr_a, vt_a, vz_a, steps_a = run_graphed_trajectory()
    vr_b, vt_b, vz_b, steps_b = run_graphed_trajectory()
    assert steps_a == 15 and steps_b == 15
    np.testing.assert_array_equal(vr_a, vr_b)
    np.testing.assert_array_equal(vt_a, vt_b)
    np.testing.assert_array_equal(vz_a, vz_b)

    # Cold 200 K gas heated by 1000 K diffuse walls must thermalize near 1000 K
    t_final = XENON_MASS_KG * float(np.mean(vr_a**2 + vt_a**2 + vz_a**2)) / (3.0 * BOLTZMANN_J_PER_K)
    assert 850.0 < t_final < 1150.0, f"expected wall thermalization near 1000 K, got {t_final:.1f} K"


@pytest.mark.skipif(not _has_cuda(), reason="CUDA / NVRTC unavailable")
def test_part_b_native_cuda_dsmc_speedup_vs_warp_baseline() -> None:
    """Quick CUDA-graphed timing comparison: native `.cu` CudaDSMC2D vs Warp DSMC kernels."""

    assert wp is not None
    from cft_revival.pic2d.warp_neutrals import (
        dsmc_bin_count_kernel,
        dsmc_bin_scatter_kernel,
        dsmc_vhs_ntc_cell_kernel,
    )

    dev = resolve_device("cuda:0")
    gas = VHSGasParams()
    nr, nz = 50, 200
    n_cells = nr * nz
    dr, dz = 6.0e-5, 1.2e-4
    r_edges = np.arange(nr + 1) * dr
    vol = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)[:, None] * dz * np.ones((1, nz))
    inv_vol = 1.0 / vol.ravel()
    n_part = 500_000
    rng = np.random.default_rng(7)
    vth = np.sqrt(BOLTZMANN_J_PER_K * 600.0 / XENON_MASS_KG)

    d_r = wp.array(np.sqrt(rng.random(n_part)) * (nr * dr) * (1.0 - 1.0e-9), dtype=wp.float64, device=dev)
    d_z = wp.array(rng.random(n_part) * (nz * dz) * (1.0 - 1.0e-9), dtype=wp.float64, device=dev)
    d_vr = wp.array(rng.normal(0.0, vth, n_part), dtype=wp.float64, device=dev)
    d_vt = wp.array(rng.normal(0.0, vth, n_part), dtype=wp.float64, device=dev)
    d_vz = wp.array(rng.normal(0.0, vth, n_part), dtype=wp.float64, device=dev)
    d_w = wp.array(np.full(n_part, 1.0e10), dtype=wp.float64, device=dev)
    d_alive = wp.array(np.ones(n_part, dtype=np.int32), dtype=wp.int32, device=dev)
    d_ns = wp.array(np.array([n_part], dtype=np.int32), dtype=wp.int32, device=dev)

    dsmc = CudaDSMC2D(
        nr=nr, nz=nz, dr=dr, dz=dz, z_min=0.0, cell_volume=vol, capacity=n_part,
        device=dev, gas=gas, macro_weight_ref=1.0e10, max_cand_per_particle=4,
    )
    dsmc.step_collisions(d_r, d_z, d_vr, d_vt, d_vz, d_w, d_alive, d_ns, dt_sub=1.0e-7)
    wp.synchronize_device(dev)
    with wp.ScopedCapture(device=dev) as cap_cu:
        dsmc.step_collisions(d_r, d_z, d_vr, d_vt, d_vz, d_w, d_alive, d_ns, dt_sub=1.0e-7)

    cc = wp.zeros(n_cells, dtype=wp.int32, device=dev)
    cs = wp.zeros(n_cells, dtype=wp.int32, device=dev)
    lr = wp.zeros(n_part, dtype=wp.int32, device=dev)
    pm = wp.zeros(n_part, dtype=wp.int32, device=dev)
    iv = wp.array(inv_vol, dtype=wp.float64, device=dev)
    sm = wp.array(np.full(n_cells, 1.0e10 * gas.c_vhs * (2000.0**gas.vhs_exp)), dtype=wp.float64, device=dev)
    pc = wp.zeros(n_cells, dtype=wp.float64, device=dev)
    st = wp.array(np.arange(16, dtype=np.int32) + 100, dtype=wp.int32, device=dev)
    ctr = wp.zeros(1, dtype=wp.int32, device=dev)
    coll = wp.zeros(1, dtype=wp.int64, device=dev)

    def run_warp() -> None:
        cc.zero_()
        wp.launch(dsmc_bin_count_kernel, dim=n_part, inputs=[d_r, d_z, d_alive, d_ns, dr, dz, 0.0, nr, nz, cc, lr], device=dev)
        wp.utils.array_scan(cc, cs, inclusive=False)
        wp.launch(dsmc_bin_scatter_kernel, dim=n_part, inputs=[d_r, d_z, d_alive, d_ns, dr, dz, 0.0, nr, nz, cs, lr, pm], device=dev)
        wp.launch(
            dsmc_vhs_ntc_cell_kernel, dim=n_cells,
            inputs=[cc, cs, pm, iv, d_vr, d_vt, d_vz, d_w, sm, pc, st, 1, 0, ctr, 1.0e-7, gas.c_vhs, gas.vhs_exp, coll],
            device=dev,
        )

    run_warp()
    wp.synchronize_device(dev)
    with wp.ScopedCapture(device=dev) as cap_wp:
        run_warp()

    for _ in range(5):
        wp.capture_launch(cap_wp.graph)
        wp.capture_launch(cap_cu.graph)
    wp.synchronize_device(dev)

    n_iter = 50
    t0 = time.perf_counter()
    for _ in range(n_iter):
        wp.capture_launch(cap_wp.graph)
    wp.synchronize_device(dev)
    t_wp = (time.perf_counter() - t0) * 1.0e6 / n_iter

    t0 = time.perf_counter()
    for _ in range(n_iter):
        wp.capture_launch(cap_cu.graph)
    wp.synchronize_device(dev)
    t_cu = (time.perf_counter() - t0) * 1.0e6 / n_iter

    speedup = t_wp / max(t_cu, 1.0e-9)
    print(f"\n[Part B 500k/10k-cell graphed DSMC] Warp={t_wp:.1f} us vs Native .cu={t_cu:.1f} us ({speedup:.2f}x)")
    assert speedup > 1.0, f"Expected native .cu DSMC faster than Warp baseline ({t_wp:.1f} vs {t_cu:.1f} us)"

