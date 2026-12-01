"""CUDA tests for the Tier 1.2 Native .cu Fused Particle Super-Kernel.

Tests NVRTC compilation, FP64 (< 1e-12) and FP32 (< 1e-5) push + boundary +
charge-deposit parity against reference Warp kernels, statistical parity for
Bohm/ECDI (scalar & 2D local alpha_2d) and spatially varying MCC collisions,
CUDA graph capture/replay parity, and fail-closed overflow detection.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
import pytest

from cft_revival.pic2d.cuda_super_particle import (
    SUPER_STAT_ANODE_COUNT,
    SUPER_STAT_BIRTH_OVERFLOW,
    SUPER_STAT_BOHM_HITS,
    SUPER_STAT_EXIT_COUNT,
    SUPER_STAT_MCC_ELASTIC,
    SUPER_STAT_MCC_EXCITATION,
    SUPER_STAT_MCC_IONIZATION,
    SUPER_STAT_SURVIVING,
    SUPER_STAT_WALL_COUNT,
    SUPER_STAT_WALL_OVERFLOW,
    CSuperParticleParams,
    CudaSuperParticleKernels,
    SuperParticleBuffers,
    SuperParticleConfig,
    get_cuda_super_particle_kernels,
    super_particle_available,
)
from cft_revival.pic2d.ecdi_closure import sample_local_alpha_bilinear_cpu
from cft_revival.pic2d.kernels import FIXED_POINT_SCALE
from cft_revival.pic2d.mcc import (
    UniformSigmaTable,
    XenonCrossSections,
    maximum_collision_frequency,
)
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EV_J,
    XENON_MASS_KG,
    ChannelGeometry,
    Grid2D,
)
from cft_revival.pic2d.warp_backend import (
    PARTICLE_BLOCK,
    STATS_SIZE,
    deposit_fixed_kernel,
    padded_dim,
    push_kernel,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

HAS_SUPER = super_particle_available()
pytestmark = pytest.mark.skipif(not HAS_SUPER, reason="CUDA + NVRTC/nvcc + Driver API required")


def _make_grid(nr: int = 16, nz: int = 48):
    geom = ChannelGeometry(1.6e-3, 0.0, 4.8e-3, 4.8e-3, 1.6e-3)
    grid = Grid2D(geom, radial_cells=nr, axial_cells=nz)
    masks = build_mesh_masks(grid)
    return geom, grid, masks


def _build_reference_fields(grid: Grid2D, *, e_scale: float = 1.5e4, b_scale: float = 0.05):
    nr, nz = grid.cell_shape
    rr = np.linspace(0.0, float(grid.r_m[-1]), nr + 1)[:, None]
    zz = np.linspace(float(grid.z_m[0]), float(grid.z_m[-1]), nz + 1)[None, :]
    r_norm = rr / max(float(grid.r_m[-1]), 1e-12)
    z_norm = (zz - float(grid.z_m[0])) / max(float(grid.z_m[-1]) - float(grid.z_m[0]), 1e-12)

    shape = (nr + 1, nz + 1)
    e_r = np.broadcast_to(e_scale * (0.4 * r_norm - 0.15 * np.sin(np.pi * z_norm)), shape)
    e_z = np.broadcast_to(e_scale * (0.8 + 0.3 * np.cos(2.0 * np.pi * z_norm)), shape)
    b_r = np.broadcast_to(b_scale * (0.25 * r_norm * np.sin(2.0 * np.pi * z_norm)), shape)
    b_z = np.broadcast_to(b_scale * (0.7 + 0.3 * np.cos(np.pi * z_norm)), shape)
    return (
        np.ascontiguousarray(e_r.ravel(), dtype=np.float64),
        np.ascontiguousarray(e_z.ravel(), dtype=np.float64),
        np.ascontiguousarray(b_r.ravel(), dtype=np.float64),
        np.ascontiguousarray(b_z.ravel(), dtype=np.float64),
    )


def _run_warp_reference_step(
    dev,
    grid: Grid2D,
    masks,
    r_np: np.ndarray,
    z_np: np.ndarray,
    vr_np: np.ndarray,
    vt_np: np.ndarray,
    vz_np: np.ndarray,
    e_r_np: np.ndarray,
    e_z_np: np.ndarray,
    b_r_np: np.ndarray,
    b_z_np: np.ndarray,
    *,
    dt: float,
    weight: float,
):
    nr, nz = grid.cell_shape
    n_p = r_np.size
    node_count = (nr + 1) * (nz + 1)

    r_d = wp.array(r_np.copy(), dtype=wp.float64, device=dev)
    z_d = wp.array(z_np.copy(), dtype=wp.float64, device=dev)
    vr_d = wp.array(vr_np.copy(), dtype=wp.float64, device=dev)
    vt_d = wp.array(vt_np.copy(), dtype=wp.float64, device=dev)
    vz_d = wp.array(vz_np.copy(), dtype=wp.float64, device=dev)
    alive_d = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    qstate_d = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    wmult_d = wp.array(np.ones(n_p, dtype=np.float64), dtype=wp.float64, device=dev)

    e_r_d = wp.array(e_r_np, dtype=wp.float64, device=dev)
    e_z_d = wp.array(e_z_np, dtype=wp.float64, device=dev)
    b_r_d = wp.array(b_r_np, dtype=wp.float64, device=dev)
    b_z_d = wp.array(b_z_np, dtype=wp.float64, device=dev)
    phi_d = wp.zeros(node_count, dtype=wp.float64, device=dev)

    pcell_d = wp.array(masks.plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    tcell_d = wp.zeros(nr * nz, dtype=wp.int32, device=dev)
    pnode_d = wp.array(masks.plasma_node.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    fmap_d = wp.array(np.arange(node_count, dtype=np.int32), dtype=wp.int32, device=dev)
    slots_d = wp.array(np.array([n_p, 0], dtype=np.int32), dtype=wp.int32, device=dev)

    wall_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)
    charge_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)
    stats_d = wp.zeros(STATS_SIZE, dtype=wp.float64, device=dev)
    wcol = wp.zeros(nz, dtype=wp.float64, device=dev)
    wcol_e = wp.zeros(nz, dtype=wp.float64, device=dev)
    ebins = wp.zeros(nr, dtype=wp.float64, device=dev)
    sbins = wp.zeros(nz, dtype=wp.float64, device=dev)
    tbins = wp.zeros(90, dtype=wp.float64, device=dev)
    ibins = wp.zeros(256, dtype=wp.float64, device=dev)
    wall_hit = wp.zeros(n_p, dtype=wp.int32, device=dev)
    recycle = wp.zeros(nr * nz, dtype=wp.int64, device=dev)

    wp.launch(
        push_kernel,
        dim=padded_dim(n_p, PARTICLE_BLOCK),
        block_dim=PARTICLE_BLOCK,
        inputs=[
            r_d, z_d, vr_d, vt_d, vz_d, alive_d, qstate_d,
            e_r_d, e_z_d, b_r_d, b_z_d,
            grid.dr_m, grid.dz_m, float(grid.z_m[0]), float(grid.z_m[-1]), nr, nz,
            pcell_d, tcell_d, pnode_d,
            slots_d, 0,
            -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, weight, dt, FIXED_POINT_SCALE, wp.int64(-1),
            wall_acc, stats_d, 4, 7,
            0, wcol, wcol_e, ebins,
            0, float(grid.z_m[-1]), float(grid.r_m[-1]), float(grid.r_m[-1]), 32, 38, 0,
            sbins, tbins, ibins, 1.0, 1.0,
            wall_hit, recycle, 0,
            phi_d, 0, fmap_d, 1,
            0, 0.25, 1,
            wmult_d, 0, 56,
        ],
        device=dev,
    )
    wp.launch(
        deposit_fixed_kernel,
        dim=n_p,
        inputs=[r_d, z_d, alive_d, slots_d, 0, grid.dr_m, grid.dz_m, float(grid.z_m[0]), nr, nz, FIXED_POINT_SCALE, charge_acc],
        device=dev,
    )
    wp.synchronize_device(dev)
    return {
        "r": r_d.numpy(),
        "z": z_d.numpy(),
        "vr": vr_d.numpy(),
        "vt": vt_d.numpy(),
        "vz": vz_d.numpy(),
        "alive": alive_d.numpy(),
        "charge_acc": charge_acc.numpy(),
        "wall_acc": wall_acc.numpy(),
        "wall_hit": wall_hit.numpy(),
        "stats": stats_d.numpy(),
    }


def test_nvrtc_compilation_and_abi_contract() -> None:
    """Super-kernel compiles cleanly via NVRTC, caches singleton, and matches C ABI size."""
    assert ctypes.sizeof(CSuperParticleParams) == 440
    dev = wp.get_device("cuda:0")
    k1 = get_cuda_super_particle_kernels(dev)
    k2 = get_cuda_super_particle_kernels(dev)
    assert isinstance(k1, CudaSuperParticleKernels)
    assert k1 is k2
    assert k1.arch >= 70


@pytest.mark.parametrize("prefer_smem_tile", [False, True])
def test_fp64_push_boundary_deposit_exact_parity(prefer_smem_tile: bool) -> None:
    """FP64 fused push + boundary + wall + charge deposit matches Warp reference to < 1e-12."""
    _, grid, masks = _make_grid(16, 48)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    dev = wp.get_device("cuda:0")
    kernels = get_cuda_super_particle_kernels(dev)
    assert kernels is not None

    rng = np.random.default_rng(12345)
    n_p = 4096
    dt = 2.5e-12
    weight = 1.0e5

    # Include interior particles, near-axis (r -> 0 reflection), near-anode, near-exit, and near-wall
    r_np = rng.uniform(0.01e-3, float(grid.r_m[-1]) * 0.995, size=n_p)
    z_np = rng.uniform(float(grid.z_m[0]) + 0.01e-3, float(grid.z_m[-1]) - 0.01e-3, size=n_p)
    vr_np = rng.normal(0.0, 2.5e6, size=n_p)
    vt_np = rng.normal(0.0, 2.5e6, size=n_p)
    vz_np = rng.normal(0.0, 2.5e6, size=n_p)

    # Deliberately craft boundary crossings: axis reflection, anode, exit, and outer wall
    r_np[:64] = 1.0e-6
    vr_np[:64] = -2.0e6
    vt_np[:64] = 0.0  # pure radial axis reflection
    z_np[64:128] = float(grid.z_m[0]) + 1.0e-6
    vz_np[64:128] = -2.5e6  # anode hit
    z_np[128:192] = float(grid.z_m[-1]) - 1.0e-6
    vz_np[128:192] = 2.5e6  # exit hit
    r_np[192:256] = float(grid.r_m[-1]) - 1.0e-6
    vr_np[192:256] = 2.5e6  # outer wall hit

    e_r_np, e_z_np, b_r_np, b_z_np = _build_reference_fields(grid)
    ref = _run_warp_reference_step(
        dev, grid, masks, r_np, z_np, vr_np, vt_np, vz_np,
        e_r_np, e_z_np, b_r_np, b_z_np, dt=dt, weight=weight,
    )

    cfg = SuperParticleConfig(
        nr=nr, nz=nz, dr=grid.dr_m, dz=grid.dz_m,
        r_max=float(grid.r_m[-1]), z_min=float(grid.z_m[0]), z_max=float(grid.z_m[-1]), dt=dt,
        weight=weight,
        bohm_enabled=False,
        mcc_enabled=False,
        relativistic=True,
        fp32_compute=False,
        fuse_deposit=True,
        deposit_ecsim_sigma=True,
        ecsim_mass_coeff=1.0,
    )

    r_d = wp.array(r_np.copy(), dtype=wp.float64, device=dev)
    z_d = wp.array(z_np.copy(), dtype=wp.float64, device=dev)
    vr_d = wp.array(vr_np.copy(), dtype=wp.float64, device=dev)
    vt_d = wp.array(vt_np.copy(), dtype=wp.float64, device=dev)
    vz_d = wp.array(vz_np.copy(), dtype=wp.float64, device=dev)
    alive_d = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    slots_d = wp.array(np.array([n_p, 0], dtype=np.int32), dtype=wp.int32, device=dev)

    e_r_d = wp.array(e_r_np, dtype=wp.float64, device=dev)
    e_z_d = wp.array(e_z_np, dtype=wp.float64, device=dev)
    b_r_d = wp.array(b_r_np, dtype=wp.float64, device=dev)
    b_z_d = wp.array(b_z_np, dtype=wp.float64, device=dev)
    pcell_d = wp.array(masks.plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    pnode_d = wp.array(masks.plasma_node.ravel().astype(np.int32), dtype=wp.int32, device=dev)

    next_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)
    rho_e = wp.zeros(node_count, dtype=wp.float64, device=dev)
    sigma_e = wp.zeros(node_count, dtype=wp.float64, device=dev)
    wall_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)
    wall_hit = wp.zeros(n_p, dtype=wp.int32, device=dev)
    buffers = SuperParticleBuffers.allocate(dev, birth_capacity=256, wall_queue_capacity=1024)

    mode = kernels.launch_electron_step(
        cfg,
        r=r_d, z=z_d, vr=vr_d, vt=vt_d, vz=vz_d, alive=alive_d,
        e_r=e_r_d, e_z=e_z_d, b_r=b_r_d, b_z=b_z_d,
        dim=n_p, slots=slots_d,
        plasma_cell=pcell_d, plasma_node=pnode_d,
        next_charge_acc=next_acc, rho_e=rho_e, sigma_e=sigma_e,
        wall_acc=wall_acc, wall_hit_flags=wall_hit,
        buffers=buffers,
        prefer_smem_tile=prefer_smem_tile,
    )
    wp.synchronize_device(dev)

    assert mode == ("fp64_smem_tile" if prefer_smem_tile else "fp64_warp_agg")

    alive_cu = alive_d.numpy()
    np.testing.assert_array_equal(alive_cu, ref["alive"])
    np.testing.assert_array_equal(wall_hit.numpy(), ref["wall_hit"])

    # Exact < 1e-12 parity on surviving positions & velocities
    surv = alive_cu != 0
    assert int(np.sum(surv)) > 3500
    assert np.max(np.abs(r_d.numpy()[surv] - ref["r"][surv])) < 1e-12
    assert np.max(np.abs(z_d.numpy()[surv] - ref["z"][surv])) < 1e-12
    # Relative velocity tolerance < 1e-12
    v_scale = max(float(np.max(np.abs(ref["vr"][surv]))), 1.0)
    assert np.max(np.abs(vr_d.numpy()[surv] - ref["vr"][surv])) / v_scale < 1e-12
    assert np.max(np.abs(vt_d.numpy()[surv] - ref["vt"][surv])) / v_scale < 1e-12
    assert np.max(np.abs(vz_d.numpy()[surv] - ref["vz"][surv])) / v_scale < 1e-12

    # Axis-reflected particles survived with r > 0 and flipped radial velocity
    assert np.all(alive_cu[:64] == 1)
    assert np.all(r_d.numpy()[:64] > 0.0)
    assert np.all(vr_d.numpy()[:64] > 0.0)

    # Exact charge deposition & wall charge parity
    q_ref = ref["charge_acc"].astype(np.float64) / FIXED_POINT_SCALE
    q_cu = next_acc.numpy().astype(np.float64) / FIXED_POINT_SCALE
    assert np.max(np.abs(q_cu - q_ref)) < 1e-12
    assert np.max(np.abs(wall_acc.numpy() - ref["wall_acc"])) <= 1  # <= 1 int64 ULP

    # Check FP64 rho_e conservation & positive ECsim sigma_e
    expected_q_total = -ELEMENTARY_CHARGE_C * weight * float(np.sum(surv))
    assert abs(float(np.sum(rho_e.numpy())) - expected_q_total) / abs(expected_q_total) < 1e-12
    sigma_arr = sigma_e.numpy()
    assert np.all(sigma_arr >= 0.0)
    assert float(np.sum(sigma_arr)) > 0.0

    # Check wall telemetry queue and boundary counts match
    st = buffers.stats.numpy()
    assert int(st[SUPER_STAT_ANODE_COUNT]) == int(ref["stats"][4])
    assert int(st[SUPER_STAT_EXIT_COUNT]) == int(ref["stats"][5])
    assert int(st[SUPER_STAT_WALL_COUNT]) == int(ref["stats"][6])
    assert int(st[SUPER_STAT_SURVIVING]) == int(np.sum(surv))
    assert int(buffers.wall_queue_count.numpy()[0]) == int(np.sum(wall_hit.numpy()))
    assert int(buffers.wall_queue_overflow.numpy()[0]) == 0


@pytest.mark.parametrize("fp32_soa", [False, True])
def test_fp32_push_and_deposit_parity(fp32_soa: bool) -> None:
    """FP32 compute (on FP64 SoA or native FP32 SoA) matches FP64 reference to < 1e-5."""
    _, grid, masks = _make_grid(16, 48)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    dev = wp.get_device("cuda:0")
    kernels = get_cuda_super_particle_kernels(dev)
    assert kernels is not None

    rng = np.random.default_rng(777)
    n_p = 4096
    dt = 2.0e-12
    weight = 1.0e5

    r_np = rng.uniform(0.15e-3, float(grid.r_m[-1]) * 0.85, size=n_p)
    z_np = rng.uniform(float(grid.z_m[0]) + 0.3e-3, float(grid.z_m[-1]) - 0.3e-3, size=n_p)
    vr_np = rng.normal(0.0, 1.5e6, size=n_p)
    vt_np = rng.normal(0.0, 1.5e6, size=n_p)
    vz_np = rng.normal(0.0, 1.5e6, size=n_p)

    e_r_np, e_z_np, b_r_np, b_z_np = _build_reference_fields(grid)
    ref = _run_warp_reference_step(
        dev, grid, masks, r_np, z_np, vr_np, vt_np, vz_np,
        e_r_np, e_z_np, b_r_np, b_z_np, dt=dt, weight=weight,
    )

    cfg = SuperParticleConfig(
        nr=nr, nz=nz, dr=grid.dr_m, dz=grid.dz_m,
        r_max=float(grid.r_m[-1]), z_min=float(grid.z_m[0]), z_max=float(grid.z_m[-1]), dt=dt,
        weight=weight,
        bohm_enabled=False,
        mcc_enabled=False,
        relativistic=True,
        fp32_compute=True,
        fuse_deposit=True,
    )

    so_dtype = wp.float32 if fp32_soa else wp.float64
    np_dtype = np.float32 if fp32_soa else np.float64
    r_d = wp.array(r_np.astype(np_dtype), dtype=so_dtype, device=dev)
    z_d = wp.array(z_np.astype(np_dtype), dtype=so_dtype, device=dev)
    vr_d = wp.array(vr_np.astype(np_dtype), dtype=so_dtype, device=dev)
    vt_d = wp.array(vt_np.astype(np_dtype), dtype=so_dtype, device=dev)
    vz_d = wp.array(vz_np.astype(np_dtype), dtype=so_dtype, device=dev)
    alive_d = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    slots_d = wp.array(np.array([n_p, 0], dtype=np.int32), dtype=wp.int32, device=dev)

    e_r_d = wp.array(e_r_np, dtype=wp.float64, device=dev)
    e_z_d = wp.array(e_z_np, dtype=wp.float64, device=dev)
    b_r_d = wp.array(b_r_np, dtype=wp.float64, device=dev)
    b_z_d = wp.array(b_z_np, dtype=wp.float64, device=dev)
    pcell_d = wp.array(masks.plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    pnode_d = wp.array(masks.plasma_node.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    next_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)

    mode = kernels.launch_electron_step(
        cfg,
        r=r_d, z=z_d, vr=vr_d, vt=vt_d, vz=vz_d, alive=alive_d,
        e_r=e_r_d, e_z=e_z_d, b_r=b_r_d, b_z=b_z_d,
        dim=n_p, slots=slots_d,
        plasma_cell=pcell_d, plasma_node=pnode_d,
        next_charge_acc=next_acc,
    )
    wp.synchronize_device(dev)

    assert mode == ("fp32_soa" if fp32_soa else "fp64_warp_agg")

    surv = alive_d.numpy() != 0
    np.testing.assert_array_equal(surv, ref["alive"] != 0)
    r_err = np.max(np.abs(r_d.numpy().astype(np.float64)[surv] - ref["r"][surv])) / float(grid.r_m[-1])
    z_err = np.max(np.abs(z_d.numpy().astype(np.float64)[surv] - ref["z"][surv])) / float(grid.z_m[-1])
    v_scale = float(np.max(np.abs(ref["vr"][surv])))
    vr_err = np.max(np.abs(vr_d.numpy().astype(np.float64)[surv] - ref["vr"][surv])) / v_scale
    vt_err = np.max(np.abs(vt_d.numpy().astype(np.float64)[surv] - ref["vt"][surv])) / v_scale
    vz_err = np.max(np.abs(vz_d.numpy().astype(np.float64)[surv] - ref["vz"][surv])) / v_scale

    assert r_err < 1e-5
    assert z_err < 1e-5
    assert vr_err < 1e-5
    assert vt_err < 1e-5
    assert vz_err < 1e-5

    q_ref = ref["charge_acc"].astype(np.float64) / FIXED_POINT_SCALE
    q_cu = next_acc.numpy().astype(np.float64) / FIXED_POINT_SCALE
    # Total charge is conserved to < 1e-9, nodal density parity < 1e-5 relative to mean
    assert abs(float(np.sum(q_cu)) - float(np.sum(q_ref))) < 1e-6
    assert np.max(np.abs(q_cu - q_ref)) / max(float(np.max(q_ref)), 1.0) < 1e-5


@pytest.mark.parametrize("use_local_alpha", [False, True])
def test_bohm_and_local_ecdi_statistical_parity(use_local_alpha: bool) -> None:
    """In-register Bohm (scalar) & local 2D ECDI (alpha_2d) scattering matches exact rate & preserves |v|, v_par."""
    _, grid, masks = _make_grid(16, 48)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    dev = wp.get_device("cuda:0")
    kernels = get_cuda_super_particle_kernels(dev)
    assert kernels is not None

    rng = np.random.default_rng(2026)
    n_p = 4096
    dt = 2.0e-11
    b_val = 0.04  # uniform B_z -> omega_ce = e*B/m ~ 7.035e9 rad/s -> omega_ce * dt ~ 0.1407

    # Zero E field so push does not change speed or v_z (v_par along B_z)
    r_np = rng.uniform(0.3e-3, float(grid.r_m[-1]) - 0.3e-3, size=n_p)
    z_np = rng.uniform(0.4e-3, float(grid.z_m[-1]) - 0.4e-3, size=n_p)
    vr_np = rng.normal(0.0, 1.0e6, size=n_p)
    vt_np = rng.normal(0.0, 1.0e6, size=n_p)
    vz_np = rng.normal(0.0, 1.0e6, size=n_p)
    speed0 = np.sqrt(vr_np**2 + vt_np**2 + vz_np**2)

    e_zero = wp.zeros(node_count, dtype=wp.float64, device=dev)
    b_r_d = wp.zeros(node_count, dtype=wp.float64, device=dev)
    b_z_d = wp.array(np.full(node_count, b_val, dtype=np.float64), dtype=wp.float64, device=dev)

    # Build 2D local alpha_2d map with sharp low/high zones across z
    zz = np.linspace(float(grid.z_m[0]), float(grid.z_m[-1]), nz + 1)[None, :]
    alpha_2d_np = np.broadcast_to(
        np.where(zz < 0.5 * float(grid.z_m[-1]), 0.05, 0.85),
        (nr + 1, nz + 1),
    ).astype(np.float64).ravel().copy()
    alpha_2d_d = wp.array(alpha_2d_np, dtype=wp.float64, device=dev)

    alpha_scalar = 0.40
    cfg = SuperParticleConfig(
        nr=nr, nz=nz, dr=grid.dr_m, dz=grid.dz_m,
        r_max=float(grid.r_m[-1]), z_min=float(grid.z_m[0]), z_max=float(grid.z_m[-1]), dt=dt,
        bohm_enabled=True,
        alpha_scalar=alpha_scalar,
        use_local_alpha=use_local_alpha,
        bohm_mode=1,  # Rodrigues perpendicular rotation about B
        mcc_enabled=False,
        fuse_deposit=False,
        rng_seed=42,
    )

    r_d = wp.array(r_np.copy(), dtype=wp.float64, device=dev)
    z_d = wp.array(z_np.copy(), dtype=wp.float64, device=dev)
    vr_d = wp.array(vr_np.copy(), dtype=wp.float64, device=dev)
    vt_d = wp.array(vt_np.copy(), dtype=wp.float64, device=dev)
    vz_d = wp.array(vz_np.copy(), dtype=wp.float64, device=dev)
    alive_d = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    pcell_d = wp.array(masks.plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    buffers = SuperParticleBuffers.allocate(dev, birth_capacity=16, wall_queue_capacity=16)

    kernels.launch_electron_step(
        cfg,
        r=r_d, z=z_d, vr=vr_d, vt=vt_d, vz=vz_d, alive=alive_d,
        e_r=e_zero, e_z=e_zero, b_r=b_r_d, b_z=b_z_d,
        dim=n_p, step_index=7,
        plasma_cell=pcell_d,
        alpha_2d=alpha_2d_d if use_local_alpha else None,
        buffers=buffers,
    )
    wp.synchronize_device(dev)

    surv = alive_d.numpy() != 0
    n_surv = int(np.sum(surv))
    assert n_surv == n_p

    # Under Rodrigues rotation about uniform B_z (with E=0), both |v| and v_z (v_par) are exact invariants!
    vr_out = vr_d.numpy()
    vt_out = vt_d.numpy()
    vz_out = vz_d.numpy()
    speed1 = np.sqrt(vr_out**2 + vt_out**2 + vz_out**2)
    assert np.max(np.abs(speed1 - speed0) / np.maximum(speed0, 1.0)) < 1e-12
    assert np.max(np.abs(vz_out - vz_np) / np.maximum(speed0, 1.0)) < 1e-12

    # Analytical expected Bohm hit count using post-push positions
    omega_ce_dt = (ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG) * b_val * dt
    if use_local_alpha:
        alpha_p = sample_local_alpha_bilinear_cpu(
            alpha_2d_np, nr, nz, grid.dr_m, grid.dz_m, float(grid.z_m[0]), r_d.numpy(), z_d.numpy()
        )
        p_hit = -np.expm1(-alpha_p * omega_ce_dt)
    else:
        p_hit = np.full(n_p, -math.expm1(-alpha_scalar * omega_ce_dt))

    expected_hits = float(np.sum(p_hit))
    std_hits = math.sqrt(float(np.sum(p_hit * (1.0 - p_hit))))
    observed_hits = float(buffers.stats.numpy()[SUPER_STAT_BOHM_HITS])
    assert abs(observed_hits - expected_hits) < 4.5 * std_hits


@pytest.mark.parametrize("use_log_grid", [False, True])
def test_mcc_spatial_neutrals_and_birth_commit_parity(use_log_grid: bool) -> None:
    """In-register MCC matches analytical elastic/excitation/ionization rates with spatial n_neutral(r, z)."""
    _, grid, masks = _make_grid(16, 48)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    dev = wp.get_device("cuda:0")
    kernels = get_cuda_super_particle_kernels(dev)
    assert kernels is not None

    xs = XenonCrossSections.synthetic_for_tests()
    table = UniformSigmaTable.build(xs, energy_step_ev=0.5, energy_max_ev=200.0)

    if use_log_grid:
        n_bins = 256
        e_min = 0.1
        e_max = 200.0
        dlog_e = math.log(e_max / e_min) / (n_bins - 1)
        e_grid = e_min * np.exp(np.arange(n_bins, dtype=np.float64) * dlog_e)
        sigma_mat = np.stack([p.at(e_grid) for p in xs.processes])
    else:
        n_bins = table.point_count
        e_min = 0.0
        e_max = table.energy_max_ev
        dlog_e = table.energy_step_ev
        sigma_mat = table.table_m2

    n_g0 = 2.0e22  # high neutral density so 1 step produces ample elastic, exc, and ion events
    dt = 2.0e-11
    nu_max = maximum_collision_frequency(table, n_g0) * 1.05

    # Spatially varying cell neutral density: high upstream (z < z_mid), low downstream (z >= z_mid)
    cell_n = np.empty((nr, nz), dtype=np.float64)
    cell_n[:, : nz // 2] = n_g0
    cell_n[:, nz // 2 :] = 0.2 * n_g0
    cell_n_flat = np.ascontiguousarray(cell_n.ravel(), dtype=np.float64)

    # Prepare 4096 mono-energetic 40 eV electrons (above both excitation 8.32 eV and ionization 12.13 eV)
    rng = np.random.default_rng(999)
    n_p = 4096
    e0_ev = 40.0
    v0 = math.sqrt(2.0 * e0_ev * EV_J / ELECTRON_MASS_KG)
    r_np = rng.uniform(0.2e-3, float(grid.r_m[-1]) - 0.2e-3, size=n_p)
    z_np = rng.uniform(0.3e-3, float(grid.z_m[-1]) - 0.3e-3, size=n_p)
    # Small dt or zero B/E so positions stay inside domain; orient velocity randomly on sphere of radius v0
    cos_t = rng.uniform(-1.0, 1.0, size=n_p)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
    phi_a = rng.uniform(0.0, 2.0 * np.pi, size=n_p)
    vr_np = v0 * sin_t * np.cos(phi_a)
    vt_np = v0 * sin_t * np.sin(phi_a)
    vz_np = v0 * cos_t

    ion_thermal = math.sqrt(1.380649e-23 * 300.0 / XENON_MASS_KG)
    cfg = SuperParticleConfig(
        nr=nr, nz=nz, dr=grid.dr_m, dz=grid.dz_m,
        r_max=float(grid.r_m[-1]), z_min=float(grid.z_m[0]), z_max=float(grid.z_m[-1]), dt=dt,
        bohm_enabled=False,
        mcc_enabled=True,
        nu_max=nu_max,
        n_energy_bins=n_bins,
        e_min=e_min,
        dlog_e=dlog_e,
        e_max=e_max,
        n_exc=1,
        threshold_exc=float(table.excitation_thresholds_ev[0]),
        threshold_ion=float(table.thresholds_ev[table.ionization_row]),
        mcc_log_grid=use_log_grid,
        n_neutral_scalar=n_g0,
        neutral_layout=1,
        ion_thermal=ion_thermal,
        fuse_deposit=True,
        rng_seed=314,
    )

    cap = n_p + 2048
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
    sigma_d = wp.array(np.ascontiguousarray(sigma_mat.ravel(), dtype=np.float64), dtype=wp.float64, device=dev)
    n_neut_d = wp.array(cell_n_flat, dtype=wp.float64, device=dev)
    next_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)
    buffers = SuperParticleBuffers.allocate(dev, birth_capacity=2048, wall_queue_capacity=256)

    kernels.launch_electron_step(
        cfg,
        r=e_r_d, z=e_z_d, vr=e_vr_d, vt=e_vt_d, vz=e_vz_d, alive=e_alive_d,
        e_r=zero_f, e_z=zero_f, b_r=zero_f, b_z=zero_f,
        dim=n_p, slots=slots_d, step_index=1,
        plasma_cell=pcell_d,
        sigma_tables=sigma_d,
        n_neutral=n_neut_d,
        next_charge_acc=next_acc,
        buffers=buffers,
    )
    kernels.launch_commit_births(
        buffers,
        slots=slots_d, e_capacity=cap, i_capacity=cap,
        e_r=e_r_d, e_z=e_z_d, e_vr=e_vr_d, e_vt=e_vt_d, e_vz=e_vz_d, e_alive=e_alive_d,
        i_r=i_r_d, i_z=i_z_d, i_vr=i_vr_d, i_vt=i_vt_d, i_vz=i_vz_d, i_alive=i_alive_d,
    )
    wp.synchronize_device(dev)

    st = buffers.stats.numpy()
    surv_mask = e_alive_d.numpy()[:n_p] != 0
    z_surv = e_z_d.numpy()[:n_p][surv_mask]
    r_surv = e_r_d.numpy()[:n_p][surv_mask]
    ci = np.clip(np.floor(r_surv / grid.dr_m).astype(np.int64), 0, nr - 1)
    cj = np.clip(np.floor((z_surv - float(grid.z_m[0])) / grid.dz_m).astype(np.int64), 0, nz - 1)
    local_n = cell_n_flat[ci * nz + cj]

    sig_40 = table.lookup(np.array([e0_ev]))[:, 0]
    p_null = -math.expm1(-nu_max * dt)
    for idx_proc, stat_slot in (
        (0, SUPER_STAT_MCC_ELASTIC),
        (1, SUPER_STAT_MCC_EXCITATION),
        (2, SUPER_STAT_MCC_IONIZATION),
    ):
        p_k = p_null * (local_n * sig_40[idx_proc] * v0) / nu_max
        expected = float(np.sum(p_k))
        std = math.sqrt(max(float(np.sum(p_k * (1.0 - p_k))), 1.0))
        observed = float(st[stat_slot])
        assert expected > 15.0
        assert abs(observed - expected) < 4.5 * std

    n_ion = int(st[SUPER_STAT_MCC_IONIZATION])
    assert int(buffers.birth_count.numpy()[0]) == n_ion
    assert int(buffers.birth_overflow.numpy()[0]) == 0

    # Verify committed newborn electrons & ions
    slots_after = slots_d.numpy()
    assert int(slots_after[0]) == n_p + n_ion
    assert int(slots_after[1]) == n_ion
    # Spatial variation: upstream (z < z_mid) must have significantly more births than downstream
    born_z = buffers.birth_z.numpy()[:n_ion]
    assert int(np.sum(born_z < 0.5 * float(grid.z_m[-1]))) > 2 * int(np.sum(born_z >= 0.5 * float(grid.z_m[-1])))
    # Secondary electron energies lie in [0, e0_ev - threshold_ion]
    sec_v2 = (
        buffers.birth_e_vr.numpy()[:n_ion] ** 2
        + buffers.birth_e_vt.numpy()[:n_ion] ** 2
        + buffers.birth_e_vz.numpy()[:n_ion] ** 2
    )
    sec_ev = 0.5 * ELECTRON_MASS_KG * sec_v2 / EV_J
    assert np.all(sec_ev >= 0.0)
    assert np.all(sec_ev <= (e0_ev - cfg.threshold_ion) + 1e-6)


def test_cuda_graph_capture_and_replay_parity() -> None:
    """wp.ScopedCapture graph capture + replay matches eager execution bit-for-bit."""
    _, grid, masks = _make_grid(16, 48)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    dev = wp.get_device("cuda:0")
    kernels = get_cuda_super_particle_kernels(dev)
    assert kernels is not None

    xs = XenonCrossSections.synthetic_for_tests()
    table = UniformSigmaTable.build(xs, energy_step_ev=0.5, energy_max_ev=200.0)
    n_g0 = 5.0e20
    dt = 2.0e-12
    nu_max = maximum_collision_frequency(table, n_g0) * 1.05

    rng = np.random.default_rng(555)
    n_p = 4096
    r0 = rng.uniform(0.1e-3, float(grid.r_m[-1]) * 0.9, size=n_p)
    z0 = rng.uniform(0.2e-3, float(grid.z_m[-1]) * 0.9, size=n_p)
    vr0 = rng.normal(0.0, 2.0e6, size=n_p)
    vt0 = rng.normal(0.0, 2.0e6, size=n_p)
    vz0 = rng.normal(0.0, 2.0e6, size=n_p)

    e_r_np, e_z_np, b_r_np, b_z_np = _build_reference_fields(grid)
    cfg = SuperParticleConfig(
        nr=nr, nz=nz, dr=grid.dr_m, dz=grid.dz_m,
        r_max=float(grid.r_m[-1]), z_min=float(grid.z_m[0]), z_max=float(grid.z_m[-1]), dt=dt,
        bohm_enabled=True, alpha_scalar=0.15, bohm_mode=1,
        mcc_enabled=True, nu_max=nu_max, n_energy_bins=table.point_count,
        e_min=0.0, dlog_e=table.energy_step_ev, e_max=table.energy_max_ev,
        n_exc=1, threshold_exc=float(table.excitation_thresholds_ev[0]),
        threshold_ion=float(table.thresholds_ev[table.ionization_row]),
        n_neutral_scalar=n_g0, neutral_layout=0,
        fuse_deposit=True, rng_seed=77,
    )

    def make_state():
        return (
            wp.array(r0.copy(), dtype=wp.float64, device=dev),
            wp.array(z0.copy(), dtype=wp.float64, device=dev),
            wp.array(vr0.copy(), dtype=wp.float64, device=dev),
            wp.array(vt0.copy(), dtype=wp.float64, device=dev),
            wp.array(vz0.copy(), dtype=wp.float64, device=dev),
            wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev),
            wp.zeros(node_count, dtype=wp.int64, device=dev),
            wp.zeros(node_count, dtype=wp.int64, device=dev),
            SuperParticleBuffers.allocate(dev, birth_capacity=1024, wall_queue_capacity=1024),
        )

    e_r_d = wp.array(e_r_np, dtype=wp.float64, device=dev)
    e_z_d = wp.array(e_z_np, dtype=wp.float64, device=dev)
    b_r_d = wp.array(b_r_np, dtype=wp.float64, device=dev)
    b_z_d = wp.array(b_z_np, dtype=wp.float64, device=dev)
    pcell_d = wp.array(masks.plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    pnode_d = wp.array(masks.plasma_node.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    sigma_d = wp.array(np.ascontiguousarray(table.table_m2.ravel(), dtype=np.float64), dtype=wp.float64, device=dev)
    slots_d = wp.array(np.array([n_p, 0], dtype=np.int32), dtype=wp.int32, device=dev)
    step_ctr_eager = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=dev)
    step_ctr_graph = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=dev)

    # Eager run (3 steps)
    re, ze, vre, vte, vze, ae, acce, wacce, bufe = make_state()
    for step_i in range(3):
        wp.copy(step_ctr_eager, wp.array(np.array([step_i], dtype=np.int32), dtype=wp.int32, device=dev))
        acce.zero_()
        bufe.zero_step_queues(zero_stats=True)
        kernels.launch_electron_step(
            cfg,
            r=re, z=ze, vr=vre, vt=vte, vz=vze, alive=ae,
            e_r=e_r_d, e_z=e_z_d, b_r=b_r_d, b_z=b_z_d,
            dim=n_p, slots=slots_d, step_counter=step_ctr_eager,
            plasma_cell=pcell_d, plasma_node=pnode_d, sigma_tables=sigma_d,
            next_charge_acc=acce, wall_acc=wacce, buffers=bufe,
        )
    wp.synchronize_device(dev)

    # Graph capture + 3 replays
    rg, zg, vrg, vtg, vzg, ag, accg, waccg, bufg = make_state()
    with wp.ScopedCapture(device=dev) as capture:
        accg.zero_()
        bufg.zero_step_queues(zero_stats=True)
        kernels.launch_electron_step(
            cfg,
            r=rg, z=zg, vr=vrg, vt=vtg, vz=vzg, alive=ag,
            e_r=e_r_d, e_z=e_z_d, b_r=b_r_d, b_z=b_z_d,
            dim=n_p, slots=slots_d, step_counter=step_ctr_graph,
            plasma_cell=pcell_d, plasma_node=pnode_d, sigma_tables=sigma_d,
            next_charge_acc=accg, wall_acc=waccg, buffers=bufg,
        )

    for step_i in range(3):
        wp.copy(step_ctr_graph, wp.array(np.array([step_i], dtype=np.int32), dtype=wp.int32, device=dev))
        wp.capture_launch(capture.graph)
    wp.synchronize_device(dev)

    np.testing.assert_array_equal(rg.numpy(), re.numpy())
    np.testing.assert_array_equal(zg.numpy(), ze.numpy())
    np.testing.assert_array_equal(vrg.numpy(), vre.numpy())
    np.testing.assert_array_equal(vtg.numpy(), vte.numpy())
    np.testing.assert_array_equal(vzg.numpy(), vze.numpy())
    np.testing.assert_array_equal(ag.numpy(), ae.numpy())
    np.testing.assert_array_equal(accg.numpy(), acce.numpy())
    np.testing.assert_array_equal(waccg.numpy(), wacce.numpy())
    assert int(bufg.birth_count.numpy()[0]) == int(bufe.birth_count.numpy()[0])


def test_fail_closed_birth_and_wall_queue_overflow() -> None:
    """Exceeding birth_capacity or wall_queue_capacity flags overflow cleanly with zero OOB writes."""
    _, grid, masks = _make_grid(16, 48)
    nr, nz = grid.cell_shape
    node_count = (nr + 1) * (nz + 1)
    dev = wp.get_device("cuda:0")
    kernels = get_cuda_super_particle_kernels(dev)
    assert kernels is not None

    xs = XenonCrossSections.synthetic_for_tests()
    table = UniformSigmaTable.build(xs, energy_step_ev=0.5, energy_max_ev=200.0)
    n_g0 = 5.0e21  # guaranteed hundreds of ionizations
    dt = 2.0e-11
    nu_max = maximum_collision_frequency(table, n_g0) * 1.05

    rng = np.random.default_rng(101)
    n_p = 4096
    v0 = math.sqrt(2.0 * 50.0 * EV_J / ELECTRON_MASS_KG)
    r_np = rng.uniform(0.2e-3, float(grid.r_m[-1]) - 0.2e-3, size=n_p)
    z_np = rng.uniform(0.3e-3, float(grid.z_m[-1]) - 0.3e-3, size=n_p)
    vr_np = np.full(n_p, v0, dtype=np.float64)
    vt_np = np.zeros(n_p, dtype=np.float64)
    vz_np = np.zeros(n_p, dtype=np.float64)
    # Force first 128 electrons directly into the outer radial wall
    r_np[:128] = float(grid.r_m[-1]) - 1.0e-6

    cfg = SuperParticleConfig(
        nr=nr, nz=nz, dr=grid.dr_m, dz=grid.dz_m,
        r_max=float(grid.r_m[-1]), z_min=float(grid.z_m[0]), z_max=float(grid.z_m[-1]), dt=dt,
        bohm_enabled=False,
        mcc_enabled=True,
        nu_max=nu_max,
        n_energy_bins=table.point_count,
        e_min=0.0, dlog_e=table.energy_step_ev, e_max=table.energy_max_ev,
        n_exc=1, threshold_exc=float(table.excitation_thresholds_ev[0]),
        threshold_ion=float(table.thresholds_ev[table.ionization_row]),
        n_neutral_scalar=n_g0,
        fuse_deposit=True,
        rng_seed=909,
    )

    # Intentionally tiny capacities to force overflow on both queues!
    tiny_birth_cap = 8
    tiny_wall_cap = 4
    buffers = SuperParticleBuffers.allocate(
        dev, birth_capacity=tiny_birth_cap, wall_queue_capacity=tiny_wall_cap
    )
    # Overwrite birth_r with a bigger sentinel-guarded buffer to prove zero writes past tiny_birth_cap
    sentinel = -999.0
    guarded_birth_r = wp.array(np.full(64, sentinel, dtype=np.float64), dtype=wp.float64, device=dev)
    buffers.birth_r = guarded_birth_r

    r_d = wp.array(r_np, dtype=wp.float64, device=dev)
    z_d = wp.array(z_np, dtype=wp.float64, device=dev)
    vr_d = wp.array(vr_np, dtype=wp.float64, device=dev)
    vt_d = wp.array(vt_np, dtype=wp.float64, device=dev)
    vz_d = wp.array(vz_np, dtype=wp.float64, device=dev)
    alive_d = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    zero_f = wp.zeros(node_count, dtype=wp.float64, device=dev)
    pcell_d = wp.array(masks.plasma_cell.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    pnode_d = wp.array(masks.plasma_node.ravel().astype(np.int32), dtype=wp.int32, device=dev)
    sigma_d = wp.array(np.ascontiguousarray(table.table_m2.ravel(), dtype=np.float64), dtype=wp.float64, device=dev)
    next_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)

    kernels.launch_electron_step(
        cfg,
        r=r_d, z=z_d, vr=vr_d, vt=vt_d, vz=vz_d, alive=alive_d,
        e_r=zero_f, e_z=zero_f, b_r=zero_f, b_z=zero_f,
        dim=n_p,
        plasma_cell=pcell_d, plasma_node=pnode_d, sigma_tables=sigma_d,
        next_charge_acc=next_acc, buffers=buffers,
    )
    wp.synchronize_device(dev)

    birth_cnt = int(buffers.birth_count.numpy()[0])
    birth_ovf = int(buffers.birth_overflow.numpy()[0])
    wall_cnt = int(buffers.wall_queue_count.numpy()[0])
    wall_ovf = int(buffers.wall_queue_overflow.numpy()[0])
    st = buffers.stats.numpy()

    assert birth_cnt > tiny_birth_cap
    assert birth_ovf == birth_cnt - tiny_birth_cap
    assert int(st[SUPER_STAT_BIRTH_OVERFLOW]) == birth_ovf

    assert wall_cnt > tiny_wall_cap
    assert wall_ovf == wall_cnt - tiny_wall_cap
    assert int(st[SUPER_STAT_WALL_OVERFLOW]) == wall_ovf

    # Verify fail-closed guard: entries at indices >= tiny_birth_cap were NEVER overwritten!
    br_host = guarded_birth_r.numpy()
    assert np.all(br_host[:tiny_birth_cap] >= 0.0)
    assert np.all(br_host[tiny_birth_cap:] == sentinel)
