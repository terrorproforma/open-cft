"""RTX 5090 CUDA tests for the native .cu warp-aggregated & shared-memory tiled int64 depositor."""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d.bspline_tsc import build_plasma_fold_map, deposit_tsc_fixed_kernel
from cft_revival.pic2d.cuda_smem_deposit import CudaSmemDepositor, smem_deposit_available
from cft_revival.pic2d.fields import uniform_field_map
from cft_revival.pic2d.kernels import FIXED_POINT_SCALE
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    BoundaryPotentials,
    ChannelGeometry,
    FieldSchemeConfig,
    Grid2D,
    ParticleArrays,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.simulation import PIC2DConfig, SimulationState, empty_cumulative
from cft_revival.pic2d.warp_backend import WarpBackend, deposit_fixed_kernel

try:
    import warp as wp
except ImportError:
    wp = None  # type: ignore[assignment]

HAS_SMEM = smem_deposit_available()


@pytest.mark.skipif(not HAS_SMEM, reason="CUDA + nvcc + driver API required")
@pytest.mark.parametrize("sorted_cells", [False, True])
@pytest.mark.parametrize("prefer_smem_tile", [False, True])
def test_cuda_smem_cic_bit_identical_to_warp(sorted_cells: bool, prefer_smem_tile: bool) -> None:
    """Native .cu CIC deposition (both warp-agg and shared-memory tile) must match Warp bit-for-bit."""
    geom = ChannelGeometry(1.5e-3, 0.0, 4.0e-3, 4.0e-3, 1.5e-3)
    grid = Grid2D(geom, radial_cells=32, axial_cells=64)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    dev = wp.get_device("cuda:0")

    rng = np.random.default_rng(2026)
    n_p = 150_000
    r_np = rng.uniform(0.0, geom.exit_radius_m * 0.999, size=n_p)
    z_np = rng.uniform(0.0, geom.channel_length_m * 0.999, size=n_p)
    alive_np = (rng.uniform(0.0, 1.0, size=n_p) > 0.05).astype(np.int32)
    if sorted_cells:
        ci = np.clip((r_np / grid.dr_m).astype(np.int64), 0, nr - 1)
        cj = np.clip((z_np / grid.dz_m).astype(np.int64), 0, nz - 1)
        order = np.argsort(ci * nz + cj, kind="stable")
        r_np, z_np, alive_np = r_np[order], z_np[order], alive_np[order]

    r_d = wp.array(r_np, dtype=wp.float64, device=dev)
    z_d = wp.array(z_np, dtype=wp.float64, device=dev)
    alive_d = wp.array(alive_np, dtype=wp.int32, device=dev)
    slots_d = wp.array(np.array([n_p, 0], dtype=np.int32), dtype=wp.int32, device=dev)
    acc_ref = wp.zeros(node_count, dtype=wp.int64, device=dev)
    acc_cu = wp.zeros(node_count, dtype=wp.int64, device=dev)

    wp.launch(
        deposit_fixed_kernel,
        dim=n_p,
        inputs=[r_d, z_d, alive_d, slots_d, 0, grid.dr_m, grid.dz_m, 0.0, nr, nz, FIXED_POINT_SCALE, acc_ref],
        device=dev,
    )
    depositor = CudaSmemDepositor(dev)
    mode = depositor.deposit_cic(
        r_d, z_d, alive_d, slots_d, 0,
        grid.dr_m, grid.dz_m, 0.0, nr, nz,
        acc_cu, n_p,
        prefer_smem_tile=prefer_smem_tile,
    )
    wp.synchronize_device(dev)

    assert mode == ("smem_tile" if prefer_smem_tile else "warp_agg")
    np.testing.assert_array_equal(acc_cu.numpy(), acc_ref.numpy())


@pytest.mark.skipif(not HAS_SMEM, reason="CUDA + nvcc + driver API required")
def test_cuda_smem_tsc_bit_identical_to_warp() -> None:
    """Native .cu 9-point TSC warp-aggregated deposition must match Warp bit-for-bit."""
    geom = ChannelGeometry(1.5e-3, 0.0, 4.0e-3, 2.5e-3, 2.0e-3)
    grid = Grid2D(geom, radial_cells=24, axial_cells=48)
    masks = build_mesh_masks(grid)
    fmap = build_plasma_fold_map(masks)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    dev = wp.get_device("cuda:0")

    rng = np.random.default_rng(31415)
    n_p = 100_000
    r_np = rng.uniform(0.0, geom.bore_radius_m * 0.99, size=n_p)
    z_np = rng.uniform(0.0, geom.channel_length_m * 0.999, size=n_p)
    alive_np = np.ones(n_p, dtype=np.int32)

    r_d = wp.array(r_np, dtype=wp.float64, device=dev)
    z_d = wp.array(z_np, dtype=wp.float64, device=dev)
    alive_d = wp.array(alive_np, dtype=wp.int32, device=dev)
    slots_d = wp.array(np.array([n_p, 0], dtype=np.int32), dtype=wp.int32, device=dev)
    fmap_d = wp.array(fmap.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    acc_ref = wp.zeros(node_count, dtype=wp.int64, device=dev)
    acc_cu = wp.zeros(node_count, dtype=wp.int64, device=dev)

    wp.launch(
        deposit_tsc_fixed_kernel,
        dim=n_p,
        inputs=[r_d, z_d, alive_d, slots_d, 0, grid.dr_m, grid.dz_m, 0.0, nr, nz, FIXED_POINT_SCALE, fmap_d, acc_ref],
        device=dev,
    )
    depositor = CudaSmemDepositor(dev)
    mode = depositor.deposit_tsc(
        r_d, z_d, alive_d, slots_d, 0,
        grid.dr_m, grid.dz_m, 0.0, nr, nz,
        fmap_d, acc_cu, n_p,
    )
    wp.synchronize_device(dev)

    assert mode == "tsc_warp_agg"
    np.testing.assert_array_equal(acc_cu.numpy(), acc_ref.numpy())


@pytest.mark.skipif(not HAS_SMEM, reason="CUDA + nvcc + driver API required")
@pytest.mark.parametrize("shape_order", [1, 2])
def test_warp_backend_with_cuda_smem_deposit_bitwise_parity(shape_order: int) -> None:
    """Production WarpBackend(..., use_cuda_smem_deposit=True) matches standard WarpBackend bit-for-bit."""
    geom = ChannelGeometry(1.5e-3, 0.0, 4.0e-3, 4.0e-3, 1.5e-3)
    grid = Grid2D(geom, radial_cells=12, axial_cells=24)
    masks = build_mesh_masks(grid)
    field = uniform_field_map(grid, 0.04)
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=100.0, exit_v=0.0),
        dt_s=2.0e-12,
        macro_weight=1.0e5,
        reference_density_per_m3=1.0e17,
        reference_electron_temperature_ev=10.0,
        max_electron_energy_ev=200.0,
        poisson=PoissonConfig2D(method="device-direct"),
        limits=StabilityLimits(max_omega_pe_dt=0.5, max_omega_ce_dt=0.5, max_cell_debye_ratio=2.0),
        field_scheme=FieldSchemeConfig(
            gather="ec",
            shape_order=shape_order,  # type: ignore[arg-type]
            relax_explicit_stability_gates=True,
        ),
        seed=9,
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        device_sync_steps=5,
    )
    rng = np.random.default_rng(88)
    n_p = 2000
    r_p = rng.uniform(0.1e-3, 1.2e-3, size=n_p)
    z_p = rng.uniform(0.5e-3, 3.5e-3, size=n_p)
    v = rng.normal(0.0, 1.0e6, size=(3, n_p))
    init = SimulationState(
        step=0, time_s=0.0,
        electrons=ParticleArrays(r_p, z_p, v[0], v[1], v[2]),
        ions=ParticleArrays(r_p.copy(), z_p.copy(), np.zeros(n_p), np.zeros(n_p), np.zeros(n_p)),
        surface_charge_c=np.zeros(grid.node_shape),
        phi_v=np.zeros(grid.node_shape),
        injection_carry=0.0,
        cumulative=empty_cumulative(),
    )

    b_ref = WarpBackend(cfg, masks, field, None, device="cuda:0", step_graph=False)
    b_ref.load_state(init.copy())
    for _ in range(10):
        b_ref.step(False)
    st_ref = b_ref.export_state()

    b_cu = WarpBackend(cfg, masks, field, None, device="cuda:0", step_graph=False, use_cuda_smem_deposit=True)
    b_cu.load_state(init.copy())
    for _ in range(10):
        b_cu.step(False)
    st_cu = b_cu.export_state()

    np.testing.assert_array_equal(st_cu.phi_v, st_ref.phi_v)
    np.testing.assert_array_equal(st_cu.electrons.r_m, st_ref.electrons.r_m)
    np.testing.assert_array_equal(st_cu.electrons.z_m, st_ref.electrons.z_m)
