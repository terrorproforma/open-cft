"""Verification tests for GraPHIC's general-purpose 2D Tile-SMEM & PCR GPU engine."""

from __future__ import annotations

import numpy as np
import pytest

try:
    import warp as wp
except ImportError:  # pragma: no cover
    wp = None  # type: ignore[assignment]

from cft_revival.pic2d.cuda_smem_deposit import CudaSmemDepositor, smem_deposit_available
from cft_revival.pic2d.cuda_tile_engine import (
    TileSmem2DConfig,
    TileSmem2DEngine,
    tile_smem_2d_available,
)
from cft_revival.pic2d.landmark_hall_2d import PeriodicYDirichletXPoisson2D
from cft_revival.pic2d.landmark_penning_2d import Dirichlet2DPoisson
from cft_revival.pic2d.magnetic_nozzle import AxisymmetricPoissonRZ

pytestmark = pytest.mark.skipif(
    wp is None or not tile_smem_2d_available(),
    reason="CUDA + TileSmem2DEngine required",
)

FP_SCALE = float(1 << 40)
FP_ONE = 1 << 40


def _ref_deposit_cic_int64(
    x: np.ndarray,
    y: np.ndarray,
    alive: np.ndarray,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    *,
    y_periodic: bool = False,
    x_min: float = 0.0,
    y_min: float = 0.0,
) -> np.ndarray:
    stride_y = ny if y_periodic else (ny + 1)
    out = np.zeros((nx + 1) * stride_y, dtype=np.int64)
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    mask = alive != 0
    xm = x[mask]
    ym = y[mask]
    fx = (xm - x_min) * inv_dx
    fy = (ym - y_min) * inv_dy
    ix = np.clip(np.floor(fx).astype(np.int64), 0, nx - 1)
    sx = fx - ix
    if not y_periodic:
        sx = np.clip(sx, 0.0, 1.0)
        iy = np.clip(np.floor(fy).astype(np.int64), 0, ny - 1)
        sy = np.clip(fy - iy, 0.0, 1.0)
        iy1 = iy + 1
    else:
        iy_raw = np.floor(fy).astype(np.int64)
        sy = fy - iy_raw
        iy = np.mod(iy_raw, ny)
        iy1 = np.where(iy + 1 >= ny, 0, iy + 1)

    q00 = np.rint((1.0 - sx) * (1.0 - sy) * FP_SCALE).astype(np.int64)
    q10 = np.rint(sx * (1.0 - sy) * FP_SCALE).astype(np.int64)
    q01 = np.rint((1.0 - sx) * sy * FP_SCALE).astype(np.int64)
    q11 = FP_ONE - q00 - q10 - q01

    np.add.at(out, ix * stride_y + iy, q00)
    np.add.at(out, (ix + 1) * stride_y + iy, q10)
    np.add.at(out, ix * stride_y + iy1, q01)
    np.add.at(out, (ix + 1) * stride_y + iy1, q11)
    return out


@pytest.mark.parametrize("nx,ny,y_periodic", [(256, 256, False), (256, 128, True)])
def test_tile_smem_deposit_bit_exact(nx: int, ny: int, y_periodic: bool) -> None:
    wp.init()
    eng = TileSmem2DEngine.get(0)
    rng = np.random.default_rng(123 + nx + ny + int(y_periodic))
    n = 65_536
    dx, dy = 1.0e-4, 1.25e-4
    x = rng.uniform(0.0, nx * dx, size=n)
    y = rng.uniform(0.0, ny * dy, size=n)
    alive = (rng.random(n) > 0.05).astype(np.int32)
    slots = np.array([n], dtype=np.int32)

    stride_y = ny if y_periodic else (ny + 1)
    acc = wp.zeros((nx + 1) * stride_y, dtype=wp.int64, device="cuda:0")
    eng.deposit_cic_unsorted_int64(
        wp.array(x, dtype=wp.float64, device="cuda:0"),
        wp.array(y, dtype=wp.float64, device="cuda:0"),
        wp.array(alive, dtype=wp.int32, device="cuda:0"),
        wp.array(slots, dtype=wp.int32, device="cuda:0"),
        0,
        acc,
        nx=nx,
        ny=ny,
        dim=n,
        inv_dx=1.0 / dx,
        inv_dy=1.0 / dy,
        y_periodic=y_periodic,
        scale=FP_SCALE,
    )
    wp.synchronize()
    ref = _ref_deposit_cic_int64(x, y, alive, nx, ny, dx, dy, y_periodic=y_periodic)
    got = acc.numpy()
    assert int(np.max(np.abs(got - ref))) == 0
    assert int(np.sum(got)) == int(np.sum(alive)) * FP_ONE


def test_smem_fft_pcr_periodic_y_dirichlet_x_poisson() -> None:
    wp.init()
    eng = TileSmem2DEngine.get(0)
    nx, ny = 200, 64
    dx, dy = 1.25e-4, 2.0e-4
    poiss = PeriodicYDirichletXPoisson2D(nx, ny, dx, dy, device="cuda:0")
    rng = np.random.default_rng(7)
    rhs_host = rng.standard_normal((nx - 1, ny))
    rhs_dev = wp.array(rhs_host.ravel(), dtype=wp.float64, device="cuda:0")
    phi_pcr = wp.zeros((nx + 1) * ny, dtype=wp.float64, device="cuda:0")
    phi_th = wp.zeros((nx + 1) * ny, dtype=wp.float64, device="cuda:0")

    eng.solve_periodic_y_dirichlet_x_poisson(
        rhs_dev, poiss.re_a, poiss.im_a, poiss.tri_cprime_dev, poiss.tri_inv_denom_dev, phi_pcr,
        nx=nx, ny=ny, off_diag=poiss.off_diag, u_left=0.0, u_right=0.0, lam_y=poiss.lam_y_dev,
    )
    eng.solve_periodic_y_dirichlet_x_poisson(
        rhs_dev, poiss.re_a, poiss.im_a, poiss.tri_cprime_dev, poiss.tri_inv_denom_dev, phi_th,
        nx=nx, ny=ny, off_diag=poiss.off_diag, u_left=0.0, u_right=0.0, lam_y=None,
    )
    wp.synchronize()
    phi_2d = phi_pcr.numpy().reshape(nx + 1, ny)
    phi_th_2d = phi_th.numpy().reshape(nx + 1, ny)
    assert np.max(np.abs(phi_2d - phi_th_2d)) / np.max(np.abs(phi_th_2d)) < 1.0e-13

    # Verify discrete 5-point Laplacian residual < 1e-11
    lap = -(
        (phi_2d[:-2, :] - 2.0 * phi_2d[1:-1, :] + phi_2d[2:, :]) / (dx * dx)
        + (np.roll(phi_2d[1:-1, :], 1, axis=1) - 2.0 * phi_2d[1:-1, :] + np.roll(phi_2d[1:-1, :], -1, axis=1))
        / (dy * dy)
    )
    rel_res = float(np.linalg.norm(lap - rhs_host) / np.linalg.norm(rhs_host))
    assert rel_res < 1.0e-11


def test_smem_dst1_pcr_dirichlet_2d_poisson() -> None:
    wp.init()
    eng = TileSmem2DEngine.get(0)
    nx, ny = 128, 128
    dx = dy = 1.0e-4
    poiss = Dirichlet2DPoisson(nx, ny, dx, dy, device="cuda:0")
    rng = np.random.default_rng(11)
    rhs_host = rng.standard_normal((nx - 1, ny - 1))
    rhs_dev = wp.array(rhs_host.ravel(), dtype=wp.float64, device="cuda:0")
    phi_pcr = wp.zeros((nx + 1) * (ny + 1), dtype=wp.float64, device="cuda:0")
    phi_th = wp.zeros((nx + 1) * (ny + 1), dtype=wp.float64, device="cuda:0")

    eng.solve_dirichlet_2d_poisson(
        rhs_dev, poiss.hat_buf, poiss.tri_cprime_dev, poiss.tri_inv_denom_dev, phi_pcr,
        nx=nx, ny=ny, off_diag=poiss.off_diag, lam_y=poiss.lam_y_dev,
    )
    eng.solve_dirichlet_2d_poisson(
        rhs_dev, poiss.hat_buf, poiss.tri_cprime_dev, poiss.tri_inv_denom_dev, phi_th,
        nx=nx, ny=ny, off_diag=poiss.off_diag, lam_y=None,
    )
    wp.synchronize()
    phi_2d = phi_pcr.numpy().reshape(nx + 1, ny + 1)
    phi_th_2d = phi_th.numpy().reshape(nx + 1, ny + 1)
    assert np.max(np.abs(phi_2d - phi_th_2d)) / np.max(np.abs(phi_th_2d)) < 1.0e-13

    lap = -(
        (phi_2d[:-2, 1:-1] - 2.0 * phi_2d[1:-1, 1:-1] + phi_2d[2:, 1:-1]) / (dx * dx)
        + (phi_2d[1:-1, :-2] - 2.0 * phi_2d[1:-1, 1:-1] + phi_2d[1:-1, 2:]) / (dy * dy)
    )
    rel_res = float(np.linalg.norm(lap - rhs_host) / np.linalg.norm(rhs_host))
    assert rel_res < 1.0e-11


def test_axisym_pcr_pcg_parity() -> None:
    wp.init()
    nr, nz = 32, 64
    ap_fast = AxisymmetricPoissonRZ(nr, nz, 1.0e-3, 1.0e-3, device="cuda:0")
    ap_ref = AxisymmetricPoissonRZ(nr, nz, 1.0e-3, 1.0e-3, device="cuda:0")
    ap_ref._tile_engine = None
    assert ap_fast._tile_engine is not None

    rng = np.random.default_rng(19)
    rhs = wp.array(rng.standard_normal(nr * nz), dtype=wp.float64, device="cuda:0")
    er = wp.array(1.0 + 4.0 * rng.random((nr + 1) * (nz + 1)), dtype=wp.float64, device="cuda:0")
    ez = wp.array(1.0 + 2.0 * rng.random((nr + 1) * (nz + 1)), dtype=wp.float64, device="cuda:0")
    phi_fast = wp.zeros((nr + 1) * (nz + 1), dtype=wp.float64, device="cuda:0")
    phi_ref = wp.zeros((nr + 1) * (nz + 1), dtype=wp.float64, device="cuda:0")

    ap_fast.launch_solve_pcg(rhs, er, ez, phi_fast, n_iters=14, warm_start=False)
    ap_ref.launch_solve_pcg(rhs, er, ez, phi_ref, n_iters=14, warm_start=False)
    wp.synchronize()
    a = phi_fast.numpy()
    b = phi_ref.numpy()
    assert float(np.max(np.abs(a - b)) / np.max(np.abs(b))) < 1.0e-12


def test_cartesian_push_warp_agg_vs_tile_smem_parity() -> None:
    wp.init()
    eng = TileSmem2DEngine.get(0)
    nx, ny = 64, 64
    dx = dy = 1.0e-4
    lx, ly = nx * dx, ny * dy
    n = 16_384
    rng = np.random.default_rng(31)
    x0 = rng.uniform(0.1 * lx, 0.9 * lx, size=n)
    y0 = rng.uniform(0.1 * ly, 0.9 * ly, size=n)
    vx0 = rng.normal(0.0, 2.0e5, size=n)
    vy0 = rng.normal(0.0, 2.0e5, size=n)
    ex_g = rng.normal(0.0, 1.0e4, size=(nx + 1) * (ny + 1))
    ey_g = rng.normal(0.0, 1.0e4, size=(nx + 1) * (ny + 1))

    # Path A: Warp-aggregated native CUDA C++
    px_a = wp.array(x0.copy(), dtype=wp.float64, device="cuda:0")
    py_a = wp.array(y0.copy(), dtype=wp.float64, device="cuda:0")
    vx_a = wp.array(vx0.copy(), dtype=wp.float64, device="cuda:0")
    vy_a = wp.array(vy0.copy(), dtype=wp.float64, device="cuda:0")
    ex_d = wp.array(ex_g, dtype=wp.float64, device="cuda:0")
    ey_d = wp.array(ey_g, dtype=wp.float64, device="cuda:0")
    fp_a = wp.zeros((nx + 1) * (ny + 1), dtype=wp.int64, device="cuda:0")
    ctr_a = wp.zeros(4, dtype=wp.int32, device="cuda:0")
    st_a = wp.array(np.array([0, n, 0, n], dtype=np.int32), dtype=wp.int32, device="cuda:0")

    eng.push_deposit_warp_agg_cartesian_f64(
        px_a, py_a, vx_a, vy_a, None, ex_d, ey_d, fp_a, ctr_a, st_a, 1,
        nx=nx, ny=ny, lx=lx, ly=ly, inv_dx=1.0 / dx, inv_dy=1.0 / dy,
        y_periodic=False, bfield_mode=1, dt=2.0e-11, h_qm=-1.75882e-11 * 1.0e11,
        bz_const=0.01,
    )

    # Path B: 32x32 Tile-SMEM sorted push + SMEM E-field
    wl = eng.create_worklist(nx, ny, config=TileSmem2DConfig(chunk_sz=1024, push_blocks=64, push_threads=256))
    px_b = wp.array(x0.copy(), dtype=wp.float64, device="cuda:0")
    py_b = wp.array(y0.copy(), dtype=wp.float64, device="cuda:0")
    vx_b = wp.array(vx0.copy(), dtype=wp.float64, device="cuda:0")
    vy_b = wp.array(vy0.copy(), dtype=wp.float64, device="cuda:0")
    sx = wp.zeros(n, dtype=wp.float64, device="cuda:0")
    sy = wp.zeros(n, dtype=wp.float64, device="cuda:0")
    svx = wp.zeros(n, dtype=wp.float64, device="cuda:0")
    svy = wp.zeros(n, dtype=wp.float64, device="cuda:0")
    fp_b = wp.zeros((nx + 1) * (ny + 1), dtype=wp.int64, device="cuda:0")
    ctr_b = wp.zeros(4, dtype=wp.int32, device="cuda:0")
    st_b = wp.array(np.array([0, n, 0, n], dtype=np.int32), dtype=wp.int32, device="cuda:0")

    eng.sort_species_f64(
        wl, px_b, py_b, vx_b, vy_b, None, None, sx, sy, svx, svy, None, None,
        st_b, 1, inv_dx=1.0 / dx, inv_dy=1.0 / dy, update_tail=True,
    )
    eng.push_deposit_cartesian_f64(
        wl, sx, sy, svx, svy, None, ex_d, ey_d, fp_b, ctr_b, st_b, 1,
        lx=lx, ly=ly, inv_dx=1.0 / dx, inv_dy=1.0 / dy,
        y_periodic=False, bfield_mode=1, dt=2.0e-11, h_qm=-1.75882e-11 * 1.0e11,
        bz_const=0.01,
    )
    wp.synchronize()

    # Exact bit-for-bit identical int64 charge grid & absorption counts!
    assert int(np.max(np.abs(fp_a.numpy() - fp_b.numpy()))) == 0
    assert int(ctr_a.numpy()[0]) == int(ctr_b.numpy()[0])


@pytest.mark.skipif(not smem_deposit_available(), reason="CudaSmemDepositor required")
def test_cuda_smem_depositor_large_grid_tile_fallback() -> None:
    wp.init()
    dep = CudaSmemDepositor(device="cuda:0")
    nr, nz = 200, 200  # 40,401 nodes * 8 B = 323 KB > max_optin_smem_bytes
    dim = 140_000
    rng = np.random.default_rng(99)
    dr, dz, z_min = 1.0e-4, 1.0e-4, -0.005
    r = rng.uniform(0.0, nr * dr, size=dim)
    z = rng.uniform(z_min, z_min + nz * dz, size=dim)
    alive = np.ones(dim, dtype=np.int32)
    slots = np.array([dim], dtype=np.int32)
    acc = wp.zeros((nr + 1) * (nz + 1), dtype=wp.int64, device="cuda:0")

    mode = dep.deposit_cic(
        wp.array(r, dtype=wp.float64, device="cuda:0"),
        wp.array(z, dtype=wp.float64, device="cuda:0"),
        wp.array(alive, dtype=wp.int32, device="cuda:0"),
        wp.array(slots, dtype=wp.int32, device="cuda:0"),
        0, dr, dz, z_min, nr, nz, acc, dim, scale=FP_SCALE, prefer_smem_tile=True,
    )
    wp.synchronize()
    assert mode == "tile_smem_2d"
    ref = _ref_deposit_cic_int64(r, z, alive, nr, nz, dr, dz, y_periodic=False, x_min=0.0, y_min=z_min)
    assert int(np.max(np.abs(acc.numpy() - ref))) == 0
