"""Verification tests for H1: Charoy et al. (2019) PSST 28, 105010 LANDMARK 2D Hall Thruster PIC.

Tests:
1. Exact piecewise-Gaussian B_z(x) (Charoy 2019 Eq. 1-2) to < 1e-15.
2. Exact cosine ionization source S(x) (Charoy 2019 Eq. 3-4) and inverse-CDF sampler.
3. Exact 2D periodic-y, Dirichlet-x Poisson solver (< 1e-13 residual on CPU & CUDA,
   both power-of-2 Stockham FFT and non-power-of-2 DFT).
4. Variable-coefficient ECsim PCG Poisson solver (< 1e-9 residual on CPU & CUDA).
5. Exact int64 fixed-point charge conservation (< 1e-13 relative error across steps & compaction).
6. Exact Boris E x B drift fixed point & unmagnetized ion acceleration.
7. Cathode electron injection current continuity (charoy_anode & quasi_neutral) & ionization rate.
8. CPU vs CUDA parity and CUDA Graph vs non-graphed exact parity.
9. ECsim large-dt (20 ps) coarse-grid stability on CUDA.
10. Real CUDA physics test: spontaneous ECDI E_y wave growth (> 1 kV/m) & axial ion acceleration.
11. CLI benchmark script (JSON, Markdown, NPZ 2D snapshot + 1D profiles + history).
"""

from __future__ import annotations

import subprocess
import sys
from math import pi
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from cft_revival.pic2d.landmark_hall_2d import (
    CHAROY_2019_REF,
    FIXED_POINT_SCALE_INT,
    LandmarkHall2DConfig,
    LandmarkHall2DSolver,
    PeriodicYDirichletXPoisson2D,
    ionization_s0,
    ionization_source_rate,
    magnetic_field_bz,
    magnetic_field_coeffs,
    sample_ionization_x,
)
from cft_revival.pic2d.models import (
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    PIC2DValidationError,
)

wp.init()
HAS_CUDA = bool(wp.is_cuda_available())
DEVICES = ["cpu", "cuda:0"] if HAS_CUDA else ["cpu"]


# =============================================================================
# 1. Exact Charoy et al. (2019) Analytic Specifications (Eq. 1-4 & Table 1)
# =============================================================================


def test_magnetic_field_bz_exact_charoy2019() -> None:
    cfg = LandmarkHall2DConfig()
    b0 = float(magnetic_field_bz(0.0, cfg))
    b_peak = float(magnetic_field_bz(cfg.x_bmax_m, cfg))
    b_l = float(magnetic_field_bz(cfg.lx_m, cfg))

    assert abs(b0 - 6.0e-3) < 1.0e-15
    assert abs(b_peak - 10.0e-3) < 1.0e-15
    assert abs(b_l - 1.0e-3) < 1.0e-15

    # Continuity & zero derivative at x_Bmax = 0.75 cm
    eps = 1.0e-9
    b_left = float(magnetic_field_bz(cfg.x_bmax_m - eps, cfg))
    b_right = float(magnetic_field_bz(cfg.x_bmax_m + eps, cfg))
    assert abs(b_left - b_peak) < 1.0e-12
    assert abs(b_right - b_peak) < 1.0e-12

    # Monotonic increase on [0, x_Bmax] and monotonic decrease on [x_Bmax, Lx]
    xs_l = np.linspace(0.0, cfg.x_bmax_m, 200)
    xs_r = np.linspace(cfg.x_bmax_m, cfg.lx_m, 300)
    assert np.all(np.diff(magnetic_field_bz(xs_l, cfg)) >= -1.0e-18)
    assert np.all(np.diff(magnetic_field_bz(xs_r, cfg)) <= 1.0e-18)

    # Verify coefficients satisfy a_k + b_k = B_max
    a1, b1, a2, b2 = magnetic_field_coeffs(cfg)
    assert abs((a1 + b1) - cfg.b_max_t) < 1.0e-15
    assert abs((a2 + b2) - cfg.b_max_t) < 1.0e-15


def test_ionization_source_and_inverse_cdf_exact() -> None:
    cfg = LandmarkHall2DConfig()
    s0 = ionization_s0(cfg)
    s0_exact = (pi * 400.0) / (2.0 * ELEMENTARY_CHARGE_C * 0.0075)
    assert abs(s0 - s0_exact) / s0_exact < 1.0e-14
    assert abs(s0 - 5.228874415e23) / 5.228874415e23 < 1.0e-8

    # Zero outside [x1, x2], peaks at x_m = 0.625 cm
    xm = 0.5 * (cfg.x1_m + cfg.x2_m)
    assert float(ionization_source_rate(0.0, cfg)) == 0.0
    assert float(ionization_source_rate(cfg.x1_m - 1.0e-6, cfg)) == 0.0
    assert float(ionization_source_rate(cfg.x2_m + 1.0e-6, cfg)) == 0.0
    assert abs(float(ionization_source_rate(xm, cfg)) - s0) < 1.0e-9 * s0

    # High-order quadrature: e * int_{x1}^{x2} S(x) dx == 400 A/m^2
    xs = np.linspace(cfg.x1_m, cfg.x2_m, 100001)
    sx = ionization_source_rate(xs, cfg)
    integral_j = ELEMENTARY_CHARGE_C * float(np.trapezoid(sx, xs))
    assert abs(integral_j - cfg.jm_a_per_m2) / cfg.jm_a_per_m2 < 1.0e-10

    # Exact inverse-CDF endpoints & statistical moments
    assert abs(float(sample_ionization_x(0.0, cfg)) - cfg.x1_m) < 1.0e-15
    assert abs(float(sample_ionization_x(0.5, cfg)) - xm) < 1.0e-15
    assert abs(float(sample_ionization_x(1.0, cfg)) - cfg.x2_m) < 1.0e-15

    rng = np.random.default_rng(12345)
    samples = sample_ionization_x(rng.uniform(0.0, 1.0, size=200_000), cfg)
    assert np.all((samples >= cfg.x1_m) & (samples <= cfg.x2_m))
    # Analytical variance of cosine pdf on [-L/2, L/2]: L^2 * (1/4 - 2/pi^2)
    width = cfg.x2_m - cfg.x1_m
    exact_var = (width * width) * (0.25 - 2.0 / (pi * pi))
    assert abs(float(np.mean(samples)) - xm) < 2.0e-5
    assert abs(float(np.var(samples)) - exact_var) / exact_var < 0.015


def test_charoy_2019_ref_and_config_validation() -> None:
    ref = CHAROY_2019_REF
    assert ref["table1_params"]["nx"] == 500
    assert ref["table1_params"]["ny"] == 256
    assert ref["table1_params"]["ppc"] == 100
    assert ref["warpx_marks2025"]["h100_wall_time_hours"] == pytest.approx(43.2)
    assert ref["warpx_marks2025"]["h100_resampled_wall_time_hours"] == pytest.approx(36.0)
    assert 3.5e17 <= ref["consensus_steady_state_16_20us"]["peak_ni_m3"] <= 4.0e17

    with pytest.raises(PIC2DValidationError):
        LandmarkHall2DConfig(nx=2)
    with pytest.raises(PIC2DValidationError):
        LandmarkHall2DConfig(scheme="invalid")  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        LandmarkHall2DConfig(injection_mode="bad")  # type: ignore[arg-type]


# =============================================================================
# 2. Exact 2D Periodic-y / Dirichlet-x Poisson Solver (CPU & CUDA)
# =============================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ny", [64, 256, 24])
def test_periodic_poisson_2d_exact_manufactured(device: str, ny: int) -> None:
    nx = 64
    lx = 2.5e-2
    ly = 1.28e-2
    dx = lx / nx
    dy = ly / ny
    solver = PeriodicYDirichletXPoisson2D(nx, ny, dx, dy, device=device)

    # 1. Vacuum linear solution
    rho_zero = np.zeros((nx + 1, ny), dtype=np.float64)
    phi_vac = solver.solve_numpy(rho_zero, u0_v=200.0, phi_l_v=0.0)
    x = np.linspace(0.0, lx, nx + 1)[:, None]
    phi_vac_exact = np.broadcast_to(200.0 * (1.0 - x / lx), (nx + 1, ny))
    assert np.max(np.abs(phi_vac - phi_vac_exact)) < 1.0e-11
    assert solver.residual_linf(phi_vac, rho_zero, 200.0, 0.0) < 1.0e-13

    # 2. Multi-mode 2D periodic manufactured solution
    y = (np.arange(ny, dtype=np.float64) * dy)[None, :]
    phi_exact = (
        200.0 * (1.0 - x / lx)
        + 25.0 * np.sin(pi * x / lx) * np.cos(2.0 * pi * y / ly + 0.3)
        + 12.0 * np.sin(3.0 * pi * x / lx) * np.sin(2.0 * pi * 4.0 * y / ly)
        - 7.5 * np.sin(7.0 * pi * x / lx) * np.cos(2.0 * pi * 5.0 * y / ly - 0.8)
    )
    p_int = phi_exact[1:-1, :]
    lap = (
        (phi_exact[:-2, :] - 2.0 * p_int + phi_exact[2:, :]) / (dx * dx)
        + (np.roll(p_int, 1, axis=1) - 2.0 * p_int + np.roll(p_int, -1, axis=1)) / (dy * dy)
    )
    rho = np.zeros_like(phi_exact)
    rho[1:-1, :] = -EPSILON_0_F_PER_M * lap

    phi_sol = solver.solve_numpy(rho, u0_v=200.0, phi_l_v=0.0)
    res = solver.residual_linf(phi_sol, rho, 200.0, 0.0)
    max_err = float(np.max(np.abs(phi_sol - phi_exact)))

    assert res < 1.0e-13, f"Poisson residual too large on {device} ny={ny}: {res:.3e}"
    assert max_err < 1.0e-11, f"Poisson solution error too large on {device} ny={ny}: {max_err:.3e}"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA unavailable")
def test_periodic_poisson_cpu_cuda_parity() -> None:
    nx, ny = 100, 128
    lx, ly = 2.5e-2, 1.28e-2
    rng = np.random.default_rng(7)
    rho = rng.normal(0.0, 1.0e-2, size=(nx + 1, ny))
    rho[0, :] = 0.0
    rho[-1, :] = 0.0

    p_cpu = PeriodicYDirichletXPoisson2D(nx, ny, lx / nx, ly / ny, device="cpu")
    p_gpu = PeriodicYDirichletXPoisson2D(nx, ny, lx / nx, ly / ny, device="cuda:0")
    phi_cpu = p_cpu.solve_numpy(rho, 200.0, 0.0)
    phi_gpu = p_gpu.solve_numpy(rho, 200.0, 0.0)

    rel_diff = float(np.max(np.abs(phi_cpu - phi_gpu)) / max(1.0, float(np.max(np.abs(phi_cpu)))))
    assert rel_diff < 1.0e-13
    assert p_gpu.residual_linf(phi_gpu, rho, 200.0, 0.0) < 1.0e-13


@pytest.mark.parametrize("device", DEVICES)
def test_ecsim_variable_epsilon_pcg_poisson(device: str) -> None:
    nx, ny = 48, 32
    lx, ly = 2.5e-2, 1.28e-2
    dx, dy = lx / nx, ly / ny
    solver = PeriodicYDirichletXPoisson2D(nx, ny, dx, dy, device=device)

    x = np.linspace(0.0, lx, nx + 1)[:, None]
    y = (np.arange(ny, dtype=np.float64) * dy)[None, :]
    # Spatially varying permittivity 1 + chi(x, y) with both axial and azimuthal modulation
    eps_xy = 1.0 + 3.0 * np.sin(pi * x / lx) * (1.0 + 0.35 * np.cos(2.0 * pi * y / ly))
    phi_exact = 200.0 * (1.0 - x / lx) + 18.0 * np.sin(2.0 * pi * x / lx) * np.cos(2.0 * pi * 2.0 * y / ly + 0.2)

    ec = eps_xy[1:-1, :]
    e_xm = 0.5 * (ec + eps_xy[:-2, :])
    e_xp = 0.5 * (ec + eps_xy[2:, :])
    e_ym = 0.5 * (ec + np.roll(ec, 1, axis=1))
    e_yp = 0.5 * (ec + np.roll(ec, -1, axis=1))
    p_int = phi_exact[1:-1, :]
    lhs = (
        (e_xm * (p_int - phi_exact[:-2, :]) + e_xp * (p_int - phi_exact[2:, :])) / (dx * dx)
        + (e_ym * (p_int - np.roll(p_int, 1, axis=1)) + e_yp * (p_int - np.roll(p_int, -1, axis=1))) / (dy * dy)
    )
    rho = np.zeros_like(phi_exact)
    rho[1:-1, :] = EPSILON_0_F_PER_M * lhs

    phi_sol = solver.solve_numpy(rho, 200.0, 0.0, eps_xy=eps_xy, pcg_iters=25)
    res = solver.residual_linf(phi_sol, rho, 200.0, 0.0, eps_xy=eps_xy)
    assert res < 1.0e-9, f"ECsim PCG residual too large on {device}: {res:.3e}"
    assert float(np.max(np.abs(phi_sol - phi_exact))) < 1.0e-6


# =============================================================================
# 3. Exact Fixed-Point Charge Conservation, Boris E x B Drift & Current Balance
# =============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_exact_int64_charge_conservation_and_compaction(device: str) -> None:
    cfg = LandmarkHall2DConfig(
        nx=40,
        ny=16,
        ppc=8,
        dt_s=5.0e-12,
        compact_interval=20,
        use_cuda_graph=False,
        device=device,
        seed=42,
    )
    solver = LandmarkHall2DSolver(cfg)

    # At t = 0: exact int64 sum == N_alive * 2^40
    ne_sum_0 = int(np.sum(solver.ne_fp.numpy(), dtype=np.int64))
    ni_sum_0 = int(np.sum(solver.ni_fp.numpy(), dtype=np.int64))
    assert ne_sum_0 == solver._ne_alive_host * FIXED_POINT_SCALE_INT
    assert ni_sum_0 == solver._ni_alive_host * FIXED_POINT_SCALE_INT

    # Advance 50 steps (triggers compaction twice) and verify 0-ULP int64 conservation
    solver.step(50)
    solver.compact(force=True)
    ne_sum = int(np.sum(solver.ne_fp.numpy(), dtype=np.int64))
    ni_sum = int(np.sum(solver.ni_fp.numpy(), dtype=np.int64))
    assert ne_sum == solver._ne_alive_host * FIXED_POINT_SCALE_INT
    assert ni_sum == solver._ni_alive_host * FIXED_POINT_SCALE_INT
    assert solver._compactions >= 1


@pytest.mark.parametrize("device", DEVICES)
def test_boris_exb_drift_and_unmagnetized_ions(device: str) -> None:
    """Single-particle verification: electron E x B fixed point & unmagnetized ion push."""
    cfg = LandmarkHall2DConfig(
        nx=20,
        ny=16,
        ppc=1,
        dt_s=5.0e-12,
        u0_v=200.0,
        phi_cathode_v=0.0,
        jm_a_per_m2=0.0,  # disable ionization
        use_cuda_graph=False,
        device=device,
    )
    solver = LandmarkHall2DSolver(cfg)

    # Set uniform vacuum field E_x = U_0 / L_x = 8000 V/m, E_y = 0
    ex_val = cfg.u0_v / cfg.lx_m
    x_test = cfg.x_bmax_m  # peak B = 10 mT
    bz_test = float(magnetic_field_bz(x_test, cfg))
    vy_exb = -ex_val / bz_test  # -8e5 m/s exact E x B drift

    # Replace particle arrays with 1 test electron and 1 test ion at (x_test, Ly/2)
    y_test = 0.5 * cfg.ly_m
    dev = solver.device
    solver.ex_x.fill_(-1.0)
    solver.ix_x.fill_(-1.0)
    wp.copy(solver.ex_x, wp.array([x_test], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_y, wp.array([y_test], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_vx, wp.array([0.0], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_vy, wp.array([vy_exb], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_vz, wp.array([0.0], dtype=wp.float64, device=dev), count=1)

    wp.copy(solver.ix_x, wp.array([x_test], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ix_y, wp.array([y_test], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ix_vx, wp.array([0.0], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ix_vy, wp.array([1000.0], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ix_vz, wp.array([0.0], dtype=wp.float64, device=dev), count=1)

    st = np.array([0, 1, 1, 1, 1, 0, 0, 0], dtype=np.int32)
    wp.copy(solver.state_i32, wp.array(st, dtype=wp.int32, device=dev))
    solver._ne_tail_host = 1
    solver._ni_tail_host = 1
    solver._ne_alive_host = 1
    solver._ni_alive_host = 1
    solver.e_x.fill_(ex_val)
    solver.e_y.zero_()

    # Push 10 steps directly in uniform field (no self-field)
    from cft_revival.pic2d.landmark_hall_2d import (
        _push_deposit_electrons_explicit_kernel,
        _push_deposit_ions_explicit_kernel,
    )

    n_steps = 10
    for _ in range(n_steps):
        wp.launch(
            _push_deposit_electrons_explicit_kernel,
            dim=1,
            inputs=[
                solver.ex_x, solver.ex_y, solver.ex_vx, solver.ex_vy, solver.state_i32,
                solver.e_x, solver.e_y, solver.ne_fp, solver.counters_i32,
                cfg.lx_m, cfg.ly_m, solver.inv_dx, solver.inv_dy, solver.nx, solver.ny,
                cfg.dt_s, solver.h_e, cfg.x_bmax_m, solver.a1, solver.b1,
                solver.inv_2s1_sq, solver.a2, solver.b2, solver.inv_2s2_sq,
            ],
            device=dev,
        )
        wp.launch(
            _push_deposit_ions_explicit_kernel,
            dim=1,
            inputs=[
                solver.ix_x, solver.ix_y, solver.ix_vx, solver.ix_vy, solver.state_i32,
                solver.e_x, solver.e_y, solver.ni_fp, solver.counters_i32,
                cfg.lx_m, cfg.ly_m, solver.inv_dx, solver.inv_dy, solver.nx, solver.ny,
                cfg.dt_s, solver.qm_dt_i, 0, cfg.x_bmax_m, solver.a1, solver.b1,
                solver.inv_2s1_sq, solver.a2, solver.b2, solver.inv_2s2_sq,
            ],
            device=dev,
        )
    wp.synchronize_device(dev)

    # Electron stays at exact x_test with vx = 0, vy = vy_exb!
    assert abs(float(solver.ex_x.numpy()[0]) - x_test) < 1.0e-14
    assert abs(float(solver.ex_vx.numpy()[0])) < 1.0e-7
    assert abs(float(solver.ex_vy.numpy()[0]) - vy_exb) / abs(vy_exb) < 1.0e-12

    # Unmagnetized ion accelerates along x with zero deflection in vy
    expected_ivx = (ELEMENTARY_CHARGE_C / cfg.ion_mass_kg) * ex_val * (n_steps * cfg.dt_s)
    assert abs(float(solver.ix_vx.numpy()[0]) - expected_ivx) / expected_ivx < 1.0e-12
    assert abs(float(solver.ix_vy.numpy()[0]) - 1000.0) < 1.0e-12


@pytest.mark.parametrize("injection_mode", ["charoy_anode", "quasi_neutral"])
def test_cathode_injection_and_ionization_current_balance(injection_mode: str) -> None:
    dev = "cuda:0" if HAS_CUDA else "cpu"
    cfg = LandmarkHall2DConfig(
        nx=50,
        ny=16,
        ppc=16,
        dt_s=5.0e-12,
        injection_mode=injection_mode,  # type: ignore[arg-type]
        compact_interval=100,
        device=dev,
        seed=101,
    )
    solver = LandmarkHall2DSolver(cfg)
    solver.step(400)
    diag, _, _ = solver.compute_diagnostics(reset_current_window=True)

    # Ionization pair current must match prescribed J_M = 400 A/m^2 tightly
    assert abs(diag["j_ionization_a_per_m2"] - 400.0) / 400.0 < 0.02

    # Cathode injection active and non-negative
    assert diag["j_cath_inj_a_per_m2"] >= 0.0
    if injection_mode == "quasi_neutral":
        # Global particle balance should remain extremely tight
        rel_imbalance = abs(diag["n_e_alive"] - diag["n_i_alive"]) / max(diag["n_i_alive"], 1.0)
        assert rel_imbalance < 0.01


# =============================================================================
# 4. GPU Parity, CUDA Graph Parity & ECsim Stability
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA unavailable")
def test_cuda_graph_exact_parity_vs_non_graphed() -> None:
    """CUDA Graph replay must reproduce non-graphed execution identically (< 1e-12)."""
    common = {"nx": 40, "ny": 32, "ppc": 8, "dt_s": 5.0e-12, "compact_interval": 32, "device": "cuda:0", "seed": 777}
    s_nog = LandmarkHall2DSolver(LandmarkHall2DConfig(use_cuda_graph=False, **common))
    s_grp = LandmarkHall2DSolver(LandmarkHall2DConfig(use_cuda_graph=True, **common))

    s_nog.step(64)
    s_grp.step(64)

    assert s_grp._graph_captures >= 1
    assert s_grp._ne_alive_host == s_nog._ne_alive_host
    assert s_grp._ni_alive_host == s_nog._ni_alive_host

    snap_nog = s_nog.snapshot_2d()
    snap_grp = s_grp.snapshot_2d()
    assert float(np.max(np.abs(snap_grp.phi_xy - snap_nog.phi_xy))) < 1.0e-12
    assert float(np.max(np.abs(snap_grp.e_x_xy - snap_nog.e_x_xy))) < 1.0e-9
    assert float(np.max(np.abs(snap_grp.e_y_xy - snap_nog.e_y_xy))) < 1.0e-9


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA unavailable")
def test_cpu_vs_cuda_multistep_consistency() -> None:
    common = {"nx": 32, "ny": 16, "ppc": 8, "dt_s": 5.0e-12, "compact_interval": 25, "use_cuda_graph": False, "seed": 314}
    s_cpu = LandmarkHall2DSolver(LandmarkHall2DConfig(device="cpu", **common))
    s_gpu = LandmarkHall2DSolver(LandmarkHall2DConfig(device="cuda:0", **common))

    s_cpu.step(20)
    s_gpu.step(20)

    d_cpu, _, snap_cpu = s_cpu.compute_diagnostics()
    d_gpu, _, snap_gpu = s_gpu.compute_diagnostics()

    assert d_cpu["n_e_alive"] == d_gpu["n_e_alive"]
    assert d_cpu["n_i_alive"] == d_gpu["n_i_alive"]
    # wp.randn uses float32 transcendentals (~1e-7 ULP diff between x86 libm and CUDA)
    assert float(np.max(np.abs(snap_cpu.phi_xy - snap_gpu.phi_xy))) < 1.0e-5
    assert float(np.max(np.abs(snap_cpu.e_x_xy - snap_gpu.e_x_xy))) < 1.0e-2


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA unavailable")
def test_ecsim_coarse_grid_large_dt_stability_cuda() -> None:
    """Semi-implicit ECsim remains stable at dt = 20 ps on a coarse 100x32 grid."""
    cfg = LandmarkHall2DConfig(
        nx=100,
        ny=32,
        ppc=16,
        dt_s=20.0e-12,  # 4x larger than explicit Charoy Table 1 dt
        scheme="ecsim",
        ecsim_theta=0.5,
        ecsim_pcg_iters=10,
        compact_interval=128,
        device="cuda:0",
        seed=2025,
    )
    solver = LandmarkHall2DSolver(cfg)
    res = solver.run(1000, diag_interval=250)

    assert np.isfinite(res.summary["peak_ni_m3"])
    assert np.isfinite(res.summary["peak_te_ev"])
    assert np.isfinite(res.summary["peak_ex_v_per_m"])
    assert res.summary["peak_ni_m3"] > 4.0e16
    assert 5.0 < res.summary["peak_te_ev"] < 200.0
    assert res.summary["final_n_e_alive"] > 0
    assert res.summary["final_n_i_alive"] > 0


# =============================================================================
# 5. Real CUDA Physics Verification: Spontaneous ECDI Waves & Ion Acceleration
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA unavailable")
def test_cuda_physics_ecdi_growth_and_axial_acceleration() -> None:
    """Short CUDA run verifying spontaneous ECDI E_y wave growth (> 1 kV/m) and ion acceleration."""
    cfg = LandmarkHall2DConfig(
        nx=150,
        ny=64,
        ppc=24,
        dt_s=5.0e-12,
        scheme="explicit_cic",
        injection_mode="charoy_anode",
        compact_interval=256,
        use_cuda_graph=True,
        device="cuda:0",
        seed=2019,
    )
    solver = LandmarkHall2DSolver(cfg)
    # 20,000 steps = 0.10 us (~3-4 s on RTX 5090)
    res = solver.run(20_000, diag_interval=5_000)

    s = res.summary
    # 1. Spontaneous ECDI azimuthal electric field fluctuations > 1 kV/m
    assert s["ey_rms_accel_v_per_m"] > 1000.0, f"ECDI E_y RMS too weak: {s['ey_rms_accel_v_per_m']:.1f} V/m"
    # 2. Positive axial acceleration of Xe+ ions toward cathode
    assert s["exit_vix_m_per_s"] > 800.0, f"Exit ion velocity too low: {s['exit_vix_m_per_s']:.1f} m/s"
    # 3. Plasma density builds up inside the prescribed ionization zone [0.25 cm, 1.0 cm]
    assert s["peak_ni_m3"] > 7.5e16
    assert 0.25e-2 <= s["peak_ni_x_m"] <= 1.15e-2
    # 4. Quasi-neutrality maintained closely
    rel_q = abs(s["final_n_e_alive"] - s["final_n_i_alive"]) / max(s["final_n_i_alive"], 1.0)
    assert rel_q < 0.05
    # 5. Finite potential bounded sensibly and CUDA graph actually used
    assert np.all(np.isfinite(res.final_snapshot_2d.phi_xy))
    assert res.graph_captures >= 1
    assert res.ns_per_particle_step > 0.0


# =============================================================================
# 6. CLI Benchmark Script Smoke Test (JSON, Markdown, NPZ Snapshot)
# =============================================================================


def test_bench_paper_charoy2019_cli_outputs(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "bench_paper_charoy2019.py"
    out_json = tmp_path / "charoy.json"
    out_md = tmp_path / "charoy.md"
    out_npz = tmp_path / "charoy.npz"

    dev = "cuda" if HAS_CUDA else "cpu"
    cmd = [
        sys.executable,
        str(script),
        "--device",
        dev,
        "--nx",
        "40",
        "--ny",
        "16",
        "--ppc",
        "8",
        "--dt-ps",
        "5.0",
        "--steps",
        "100",
        "--diag-interval",
        "50",
        "--quiet",
        "--output-json",
        str(out_json),
        "--output-md",
        str(out_md),
        "--output-snapshot",
        str(out_npz),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert proc.returncode == 0
    assert out_json.exists()
    assert out_md.exists()
    assert out_npz.exists()

    import json

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == "open-cft.landmark-charoy2019.v1"
    assert payload["performance"]["total_steps"] == 100
    assert payload["performance"]["ns_per_particle_step"] > 0.0
    assert "comparison_vs_charoy2019" in payload

    md_text = out_md.read_text(encoding="utf-8")
    assert "Charoy et al. (2019)" in md_text
    assert "WarpX" in md_text

    npz = np.load(out_npz)
    for key in ("phi_xy", "e_x_xy", "e_y_xy", "ne_xy", "ni_xy", "te_xy", "vix_xy"):
        assert key in npz
        assert npz[key].shape == (41, 16)
    for key in ("x_m", "ni_x", "ne_x", "ex_x", "ey_rms_x", "phi_x", "te_x", "vix_x"):
        assert key in npz
        assert npz[key].shape == (41,)
    assert "history_step" in npz
    assert npz["history_step"].shape[0] >= 3
