"""Verification tests for the exact Powis et al. (2025) Penning benchmark solvers."""

from __future__ import annotations

import ctypes
import math

import numpy as np
import pytest

from cft_revival.pic2d.powis2025_penning import (
    HELIUM4_MASS_RATIO,
    Powis2025Config,
    Powis2025Solver,
    _PowisCudaModule,
    _load_mgpu_c_driver,
    _load_mgpu_fused_c_driver,
    _ptr,
    compute_powis_spoke_frequency,
    fold_half_profile,
)
from cft_revival.pic2d.powis2025_tile import Powis2025TileSolver

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None


def _has_cuda() -> bool:
    if wp is None:
        return False
    try:
        wp.init()
        return any(str(d).startswith("cuda:") for d in wp.get_devices())
    except Exception:
        return False


HAS_CUDA = _has_cuda()


def test_powis2025_table1_config_invariants() -> None:
    cfg = Powis2025Config()
    assert cfg.nx == 256 and cfg.ny == 256
    assert math.isclose(cfg.dx_m, 5.0e-2 / 256.0, rel_tol=1e-12)
    assert math.isclose(cfg.mi_over_me, HELIUM4_MASS_RATIO, rel_tol=1e-12)
    assert math.isclose(cfg.r_inj_cells, 25.6, rel_tol=1e-12)
    assert math.isclose(cfg.n_inj_e_per_step, 49.932, rel_tol=1e-3)
    assert math.isclose(cfg.n_inj_i_per_step, 19.973, rel_tol=1e-3)


def test_fold_half_profile_and_spoke_frequency() -> None:
    x = np.linspace(-1.0, 1.0, 257)
    sym = np.cos(math.pi * x)
    half = fold_half_profile(sym)
    assert half.shape == (129,)
    assert np.allclose(half, np.cos(math.pi * x[128:]), atol=1e-12)

    dt_print = 50.0e-9  # 0.05 us -> 20 MHz sample rate
    t = np.arange(6000) * dt_print
    # 43.2 kHz cosine above 1e15 m^-3 threshold
    sig = 2.0e15 + 1.5e15 * np.cos(2.0 * math.pi * 43.2e3 * t)
    spoke = compute_powis_spoke_frequency(sig, dt_print_s=dt_print)
    assert spoke["n_peaks"] >= 10
    assert abs(spoke["f_spoke_khz"] - 43.2) < 0.5


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_powis2025_poisson_fd_and_mgpu_fusion_exactness() -> None:
    dev = wp.get_device("cuda:0")
    s = Powis2025TileSolver(Powis2025Config(device="cuda:0"))
    mod = _PowisCudaModule.get(0)

    # Manufactured discrete eigenmode sin(2*pi*i/256)*sin(3*pi*j/256)
    ii = np.arange(257, dtype=np.float64)[:, None]
    jj = np.arange(257, dtype=np.float64)[None, :]
    phi_exact = np.sin(2.0 * math.pi * ii / 256.0) * np.sin(3.0 * math.pi * jj / 256.0)
    eig = (4.0 / (s.dx * s.dx)) * (math.sin(math.pi * 2 / 512.0) ** 2 + math.sin(math.pi * 3 / 512.0) ** 2)
    rhs_exact = eig * phi_exact
    # Encode rhs = (ni_q - ne_q) * rhs_scale using separate positive arrays
    ni_q = np.maximum(rhs_exact / s.rhs_scale, 0.0).astype(np.float32)
    ne_q = np.maximum(-rhs_exact / s.rhs_scale, 0.0).astype(np.float32)

    wp.copy(s.ni_q, wp.array(ni_q.ravel(), dtype=wp.float32, device=dev))
    wp.copy(s.ne_q, wp.array(ne_q.ravel(), dtype=wp.float32, device=dev))
    s.solve_poisson_and_efield(zero_rho=True)
    wp.synchronize_device(dev)

    phi_got = s.phi.numpy().reshape(257, 257)
    # 5-point discrete FD residual against FP32-encoded RHS
    rhs_fp32 = (ni_q.astype(np.float64) - ne_q.astype(np.float64)) * s.rhs_scale
    lap = (
        4.0 * phi_got[1:-1, 1:-1]
        - phi_got[:-2, 1:-1]
        - phi_got[2:, 1:-1]
        - phi_got[1:-1, :-2]
        - phi_got[1:-1, 2:]
    ) / (s.dx * s.dx)
    rel_res = float(np.max(np.abs(lap - rhs_fp32[1:-1, 1:-1])) / np.max(np.abs(rhs_fp32)))
    assert rel_res < 1e-11
    assert float(np.max(np.abs(phi_got - phi_exact)) / np.max(np.abs(phi_exact))) < 1e-6
    assert float(np.max(np.abs(phi_got[0, :]))) == 0.0
    assert float(np.max(np.abs(phi_got[-1, :]))) == 0.0
    assert float(np.max(np.abs(phi_got[:, 0]))) == 0.0
    assert float(np.max(np.abs(phi_got[:, -1]))) == 0.0

    # Verify Fusion A (powis_dst1_rows_fwd_mgpu) + Fusion B (powis_efield_bcast_mgpu) + vec4 zero for k=8
    rng = np.random.default_rng(123)
    n_nodes = 257 * 257
    k = 8
    ne_list = [wp.array(rng.random(n_nodes, dtype=np.float32), dtype=wp.float32, device=dev) for _ in range(k)]
    ni_list = [wp.array(rng.random(n_nodes, dtype=np.float32), dtype=wp.float32, device=dev) for _ in range(k)]
    ex_list = [wp.zeros(n_nodes, dtype=wp.float32, device=dev) for _ in range(k)]
    ey_list = [wp.zeros(n_nodes, dtype=wp.float32, device=dev) for _ in range(k)]

    ne_sum = sum(a.numpy().astype(np.float64) for a in ne_list).astype(np.float32)
    ni_sum = sum(a.numpy().astype(np.float64) for a in ni_list).astype(np.float32)
    wp.copy(s.ne_q, wp.array(ne_sum, dtype=wp.float32, device=dev))
    wp.copy(s.ni_q, wp.array(ni_sum, dtype=wp.float32, device=dev))
    s.solve_poisson_and_efield(zero_rho=True)
    wp.synchronize_device(dev)
    phi_ref = s.phi.numpy().copy()
    ex_ref = s.ex.numpy().copy()
    ey_ref = s.ey.numpy().copy()

    sp = int(s.s_main.cuda_stream)
    p1_args: list[object] = []
    for r in range(8):
        p1_args.extend([_ptr(ne_list[r]), _ptr(ni_list[r])])
    p1_args.extend([ctypes.c_int32(k), _ptr(s.buf_t), _ptr(s.tw_re), _ptr(s.tw_im), ctypes.c_double(s.rhs_scale)])
    mod.launch("powis_dst1_rows_fwd_mgpu", (128, 1, 1), (256, 1, 1), p1_args, sp)
    mod.launch("powis_dst1_cols_solve", (128, 1, 1), (256, 1, 1), [_ptr(s.buf_t), _ptr(s.buf_x), _ptr(s.eig_1d), _ptr(s.tw_re), _ptr(s.tw_im)], sp)
    mod.launch("powis_dst1_rows_inv", (128, 1, 1), (256, 1, 1), [_ptr(s.buf_x), _ptr(s.phi), _ptr(s.tw_re), _ptr(s.tw_im)], sp)
    p4_args: list[object] = [_ptr(s.phi)]
    for r in range(8):
        p4_args.extend([_ptr(ex_list[r]), _ptr(ey_list[r])])
    p4_args.extend([ctypes.c_int32(k), _ptr(ne_list[0]), _ptr(ni_list[0]), ctypes.c_double(s.inv_dx), ctypes.c_double(s.inv_2dx)])
    mod.launch("powis_efield_bcast_mgpu", ((n_nodes + 255) // 256, 1, 1), (256, 1, 1), p4_args, sp)
    vec_blocks = ((n_nodes >> 2) + 256) // 256
    for r in range(1, k):
        mod.launch("powis_zero_two_f32_vec4", (vec_blocks, 1, 1), (256, 1, 1), [_ptr(ne_list[r]), _ptr(ni_list[r]), ctypes.c_int32(n_nodes)], sp)
    wp.synchronize_device(dev)

    assert float(np.max(np.abs(s.phi.numpy() - phi_ref)) / np.max(np.abs(phi_ref))) < 1e-6
    for r in range(k):
        assert float(np.max(np.abs(ex_list[r].numpy() - ex_ref)) / np.max(np.abs(ex_ref))) < 1e-6
        assert float(np.max(np.abs(ey_list[r].numpy() - ey_ref)) / np.max(np.abs(ey_ref))) < 1e-6
        assert float(np.max(np.abs(ne_list[r].numpy()))) == 0.0
        assert float(np.max(np.abs(ni_list[r].numpy()))) == 0.0


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
def test_powis2025_tile_vs_baseline_parity_smoke() -> None:
    cfg = Powis2025Config(device="cuda:0", seed=2025, avg_start_us=0.2)
    r_base = Powis2025Solver(cfg).run(total_steps=10_000, verbose=False)
    r_tile = Powis2025TileSolver(cfg, e_sort_every=125, i_sort_every=1250).run(total_steps=10_000, verbose=False)

    for key in ("ni_center_m3", "phi_center_v", "te_type2_center_ev", "mean_total_real_ions_avg_window"):
        vb = r_base.summary[key]
        vt = r_tile.summary[key]
        rel = abs(vt - vb) / max(abs(vb), 1e-30)
        assert rel < 0.02, f"{key}: base={vb}, tile={vt}, rel={rel}"


def test_mgpu_c_driver_loaders_safe() -> None:
    # Either compiles cleanly (when gcc/cc/clang is present) or returns None gracefully
    fn1 = _load_mgpu_c_driver()
    fn2 = _load_mgpu_fused_c_driver()
    assert (fn1 is None) == (fn2 is None)
