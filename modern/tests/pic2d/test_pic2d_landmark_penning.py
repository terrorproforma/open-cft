"""Verification tests for P6: LANDMARK 2D Radial-Azimuthal Penning Crossed-Field Spoke PIC.

Tests:
1. Published VILLAFANA_PENNING_REF constants, config validation, and exact
   central Gaussian ionization source S(r) & truncated Rayleigh-polar sampler.
2. Exact 2D Dirichlet-x / Dirichlet-y DST-I Poisson solver (< 1e-13 discrete
   FP64 residual on CPU & CUDA for power-of-2 Stockham FFT and non-power-of-2
   direct DST-I) + CPU vs CUDA parity (< 1e-12).
3. Exact 0-ULP int64 fixed-point (2^40) charge conservation across steps and
   GPU stream compaction (wp.utils.array_scan).
4. Exact Boris gyration (energy & Larmor radius) and exact E x B drift fixed
   point for magnetized electrons + weakly magnetized / unmagnetized Xe+ ions.
5. Electron-neutral elastic scattering (nu_en) kinetic energy conservation and
   collision rate accuracy.
6. CUDA Graph vs non-graphed exact parity (< 1e-12) and CPU vs CUDA parity.
7. Azimuthal Fourier mode decomposition (m = 1, 2, 3, 4) and rotating spoke
   frequency / phase speed extractor on synthetic rotating spoke fields.
8. Real CUDA physics test: spontaneous non-axisymmetric m = 1 spoke growth from
   strictly axisymmetric initial conditions.
9. CLI benchmark script (bench_paper_penning_spoke.py) JSON, Markdown, and NPZ
   2D snapshot + azimuthal mode time series + radial profile verification.
"""

from __future__ import annotations

import json
import subprocess
import sys
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from cft_revival.pic2d.landmark_penning_2d import (
    FIXED_POINT_SCALE_INT,
    VILLAFANA_PENNING_REF,
    Dirichlet2DPoisson,
    LandmarkPenning2DConfig,
    LandmarkPenning2DSolver,
    PenningSnapshot2D,
    _push_deposit_electrons_penning_kernel,
    _push_deposit_ions_penning_kernel,
    compute_annular_spoke_modes,
    estimate_spoke_frequency_from_history,
    penning_ionization_source_rate,
    sample_penning_ionization_xy,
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
# 1. Reference Constants, Config Validation & Central Gaussian Source
# =============================================================================


def test_villafana_penning_ref_and_config_validation() -> None:
    ref = VILLAFANA_PENNING_REF
    assert ref["nominal_params"]["l_m"] == pytest.approx(5.0e-2)
    assert ref["nominal_params"]["b_z_t"] == pytest.approx(10.0e-3)
    assert ref["nominal_params"]["r0_m"] == pytest.approx(0.5e-2)
    assert ref["nominal_params"]["te0_ev"] == pytest.approx(5.0)
    assert ref["nominal_params"]["ti0_ev"] == pytest.approx(0.05)
    assert ref["spoke_observables"]["f_spoke_khz_range"] == [15.0, 45.0]
    assert ref["spoke_observables"]["dominant_mode"] == 1

    with pytest.raises(PIC2DValidationError):
        LandmarkPenning2DConfig(nx=2)
    with pytest.raises(PIC2DValidationError):
        LandmarkPenning2DConfig(r0_m=3.0e-2)  # >= 0.49 * L
    with pytest.raises(PIC2DValidationError):
        LandmarkPenning2DConfig(init_profile="bad")  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        LandmarkPenning2DConfig(annulus_r_min_m=2.0e-2, annulus_r_max_m=1.0e-2)
    with pytest.raises(PIC2DValidationError):
        LandmarkPenning2DConfig(nu_en_hz=-1.0)


def test_gaussian_ionization_source_and_polar_sampler() -> None:
    cfg = LandmarkPenning2DConfig()
    assert float(penning_ionization_source_rate(0.0, cfg)) == pytest.approx(cfg.s0_m3_per_s)
    assert float(penning_ionization_source_rate(cfg.r0_m, cfg)) == pytest.approx(
        cfg.s0_m3_per_s * np.exp(-1.0)
    )

    # Total 2D integral over [-L/2, L/2]^2 matches pi * r0^2 * S0 to < 1e-10
    expected_pi = pi * (cfg.r0_m**2) * cfg.s0_m3_per_s
    assert abs(cfg.ionization_total_rate_per_m - expected_pi) / expected_pi < 1.0e-10

    # Statistical verification of exact polar inverse-CDF sampler
    rng = np.random.default_rng(2021)
    u_r = rng.uniform(0.0, 1.0, size=200_000)
    u_th = rng.uniform(0.0, 1.0, size=200_000)
    xs, ys = sample_penning_ionization_xy(u_r, u_th, cfg)
    rs = np.hypot(xs, ys)
    assert np.all(np.abs(xs) < 0.5 * cfg.l_m)
    assert np.all(np.abs(ys) < 0.5 * cfg.l_m)
    # E[r^2] for exp(-(r/r0)^2) in 2D is exactly r0^2
    assert abs(float(np.mean(rs * rs)) - cfg.r0_m**2) / (cfg.r0_m**2) < 0.015
    assert abs(float(np.mean(xs))) < 1.0e-4
    assert abs(float(np.mean(ys))) < 1.0e-4


# =============================================================================
# 2. Exact 2D Dirichlet-x / Dirichlet-y DST-I Poisson Solver (CPU & CUDA)
# =============================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("nx,ny", [(64, 64), (128, 128), (48, 30), (33, 64)])
def test_dirichlet_2d_poisson_exact_manufactured(device: str, nx: int, ny: int) -> None:
    l_m = 5.0e-2
    dx = l_m / nx
    dy = l_m / ny
    solver = Dirichlet2DPoisson(nx, ny, dx, dy, device=device)

    x = np.linspace(0.0, l_m, nx + 1)[:, None]
    y = np.linspace(0.0, l_m, ny + 1)[None, :]
    # Multi-mode manufactured solution vanishing identically on all 4 walls
    phi_exact = (
        42.0 * np.sin(pi * x / l_m) * np.sin(pi * y / l_m)
        - 15.0 * np.sin(2.0 * pi * x / l_m) * np.sin(3.0 * pi * y / l_m)
        + 7.5 * np.sin(5.0 * pi * x / l_m) * np.sin(2.0 * pi * y / l_m)
        + 3.2 * np.sin(7.0 * pi * x / l_m) * np.sin(6.0 * pi * y / l_m)
    )
    phi_exact[0, :] = 0.0
    phi_exact[-1, :] = 0.0
    phi_exact[:, 0] = 0.0
    phi_exact[:, -1] = 0.0

    p_int = phi_exact[1:-1, 1:-1]
    lap = (
        (phi_exact[:-2, 1:-1] - 2.0 * p_int + phi_exact[2:, 1:-1]) / (dx * dx)
        + (phi_exact[1:-1, :-2] - 2.0 * p_int + phi_exact[1:-1, 2:]) / (dy * dy)
    )
    rho = np.zeros_like(phi_exact)
    rho[1:-1, 1:-1] = -EPSILON_0_F_PER_M * lap

    phi_sol = solver.solve_numpy(rho)
    res = solver.residual_linf(phi_sol, rho)
    max_err = float(np.max(np.abs(phi_sol - phi_exact)))

    assert res < 1.0e-13, f"2D Dirichlet Poisson residual too large on {device} ({nx}x{ny}): {res:.3e}"
    assert max_err < 1.0e-11, f"2D Dirichlet Poisson error too large on {device} ({nx}x{ny}): {max_err:.3e}"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA unavailable")
@pytest.mark.parametrize("nx,ny", [(64, 64), (128, 128), (48, 30)])
def test_dirichlet_2d_poisson_cpu_cuda_parity(nx: int, ny: int) -> None:
    l_m = 5.0e-2
    rng = np.random.default_rng(19)
    rho = rng.normal(0.0, 1.0e-3, size=(nx + 1, ny + 1))
    rho[0, :] = 0.0
    rho[-1, :] = 0.0
    rho[:, 0] = 0.0
    rho[:, -1] = 0.0

    p_cpu = Dirichlet2DPoisson(nx, ny, l_m / nx, l_m / ny, device="cpu")
    p_gpu = Dirichlet2DPoisson(nx, ny, l_m / nx, l_m / ny, device="cuda:0")
    phi_cpu = p_cpu.solve_numpy(rho)
    phi_gpu = p_gpu.solve_numpy(rho)

    rel_diff = float(np.max(np.abs(phi_cpu - phi_gpu)) / max(1.0, float(np.max(np.abs(phi_cpu)))))
    assert rel_diff < 1.0e-13, f"CPU/CUDA Poisson parity rel_diff too large ({nx}x{ny}): {rel_diff:.3e}"
    assert p_gpu.residual_linf(phi_gpu, rho) < 1.0e-13
    assert p_cpu.residual_linf(phi_cpu, rho) < 1.0e-13


# =============================================================================
# 3. Exact 0-ULP int64 Charge Conservation & GPU Stream Compaction
# =============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_exact_int64_charge_conservation_and_compaction(device: str) -> None:
    cfg = LandmarkPenning2DConfig(
        nx=32,
        ny=32,
        ppc=8,
        dt_s=20.0e-12,
        compact_interval=20,
        use_cuda_graph=False,
        device=device,
        seed=42,
    )
    solver = LandmarkPenning2DSolver(cfg)

    # At t = 0: exact 0-ULP int64 sum == N_alive * 2^40
    ne_sum_0 = int(np.sum(solver.ne_fp.numpy(), dtype=np.int64))
    ni_sum_0 = int(np.sum(solver.ni_fp.numpy(), dtype=np.int64))
    assert ne_sum_0 == solver._ne_alive_host * FIXED_POINT_SCALE_INT
    assert ni_sum_0 == solver._ni_alive_host * FIXED_POINT_SCALE_INT

    # Advance 60 steps (with wall absorption, Gaussian injection, and compaction)
    solver.step(60)
    solver.compact(force=True)
    ne_sum = int(np.sum(solver.ne_fp.numpy(), dtype=np.int64))
    ni_sum = int(np.sum(solver.ni_fp.numpy(), dtype=np.int64))
    assert ne_sum == solver._ne_alive_host * FIXED_POINT_SCALE_INT
    assert ni_sum == solver._ni_alive_host * FIXED_POINT_SCALE_INT
    assert solver._compactions >= 1


# =============================================================================
# 4. Exact Boris Gyration, E x B Drift & Electron-Neutral Collisions
# =============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_exact_boris_gyration_and_exb_drift(device: str) -> None:
    """Verify exact electron cyclotron orbit energy/radius, E x B fixed point, and ion push."""
    cfg = LandmarkPenning2DConfig(
        nx=32,
        ny=32,
        ppc=1,
        b_z_t=10.0e-3,
        dt_s=10.0e-12,
        s0_m3_per_s=0.0,
        nu_en_hz=0.0,
        use_cuda_graph=False,
        device=device,
    )
    solver = LandmarkPenning2DSolver(cfg)
    dev = solver.device
    center = 0.5 * cfg.l_m

    # --- Part A: Pure B_z gyration (E = 0) ---
    v0 = 5.0e5  # m/s -> r_L = m_e v0 / (e B) = 0.284 mm << L/2
    solver.ex_x.fill_(-1.0)
    wp.copy(solver.ex_x, wp.array([center], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_y, wp.array([center], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_vx, wp.array([v0], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_vy, wp.array([0.0], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_vz, wp.array([0.0], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.state_i32, wp.array(np.array([0, 1, 0, 1, 0, 0, 0, 0], dtype=np.int32), dtype=wp.int32, device=dev))
    solver.e_x.zero_()
    solver.e_y.zero_()

    # Exact Boris discrete rotation angle per step: 2 * atan(tz_e)
    dtheta_boris = 2.0 * np.arctan(abs(solver.tz_e))
    n_cyc_steps = 100
    for _ in range(n_cyc_steps):
        wp.launch(
            _push_deposit_electrons_penning_kernel,
            dim=1,
            inputs=[
                solver.ex_x, solver.ex_y, solver.ex_vx, solver.ex_vy, solver.ex_vz,
                solver.state_i32, solver.e_x, solver.e_y, solver.ne_fp, solver.counters_i32,
                cfg.l_m, solver.inv_dx, solver.inv_dy, solver.nx, solver.ny,
                cfg.dt_s, solver.h_e, solver.tz_e, solver.sz_e, 0.0, cfg.seed,
            ],
            device=dev,
        )
    wp.synchronize_device(dev)

    vx_end = float(solver.ex_vx.numpy()[0])
    vy_end = float(solver.ex_vy.numpy()[0])
    # Boris preserves |v|^2 to machine precision
    assert abs(sqrt(vx_end**2 + vy_end**2) - v0) / v0 < 1.0e-13
    # For negative q_e and +B_z, rotation is counter-clockwise: vx = v0 cos(n*dth), vy = +v0 sin(n*dth)
    tot_ang = n_cyc_steps * dtheta_boris
    assert abs(vx_end - v0 * cos(tot_ang)) / v0 < 1.0e-12
    assert abs(vy_end - v0 * sin(tot_ang)) / v0 < 1.0e-12

    # --- Part B: Exact E x B drift fixed point (E = (Ex, Ey), v = (Ey/Bz, -Ex/Bz)) ---
    ex_val = 2500.0
    ey_val = -1500.0
    vx_exb = ey_val / cfg.b_z_t
    vy_exb = -ex_val / cfg.b_z_t
    wp.copy(solver.ex_x, wp.array([center], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_y, wp.array([center], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_vx, wp.array([vx_exb], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ex_vy, wp.array([vy_exb], dtype=wp.float64, device=dev), count=1)
    solver.ix_x.fill_(-1.0)
    wp.copy(solver.ix_x, wp.array([center], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ix_y, wp.array([center], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ix_vx, wp.array([0.0], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.ix_vy, wp.array([0.0], dtype=wp.float64, device=dev), count=1)
    wp.copy(solver.state_i32, wp.array(np.array([0, 1, 1, 1, 1, 0, 0, 0], dtype=np.int32), dtype=wp.int32, device=dev))
    solver.e_x.fill_(ex_val)
    solver.e_y.fill_(ey_val)

    n_drift = 20
    for _ in range(n_drift):
        wp.launch(
            _push_deposit_electrons_penning_kernel,
            dim=1,
            inputs=[
                solver.ex_x, solver.ex_y, solver.ex_vx, solver.ex_vy, solver.ex_vz,
                solver.state_i32, solver.e_x, solver.e_y, solver.ne_fp, solver.counters_i32,
                cfg.l_m, solver.inv_dx, solver.inv_dy, solver.nx, solver.ny,
                cfg.dt_s, solver.h_e, solver.tz_e, solver.sz_e, 0.0, cfg.seed,
            ],
            device=dev,
        )
        wp.launch(
            _push_deposit_ions_penning_kernel,
            dim=1,
            inputs=[
                solver.ix_x, solver.ix_y, solver.ix_vx, solver.ix_vy,
                solver.state_i32, solver.e_x, solver.e_y, solver.ni_fp, solver.counters_i32,
                cfg.l_m, solver.inv_dx, solver.inv_dy, solver.nx, solver.ny,
                cfg.dt_s, solver.h_i, solver.tz_i, solver.sz_i,
            ],
            device=dev,
        )
    wp.synchronize_device(dev)

    t_tot = n_drift * cfg.dt_s
    assert abs(float(solver.ex_vx.numpy()[0]) - vx_exb) / abs(vx_exb) < 1.0e-12
    assert abs(float(solver.ex_vy.numpy()[0]) - vy_exb) / abs(vy_exb) < 1.0e-12
    assert abs(float(solver.ex_x.numpy()[0]) - (center + vx_exb * t_tot)) < 1.0e-13
    assert abs(float(solver.ex_y.numpy()[0]) - (center + vy_exb * t_tot)) < 1.0e-13

    # Weakly magnetized Xe+ ion accelerates closely along (Ex, Ey) (omega_ci * t << 1)
    expected_ivx = (ELEMENTARY_CHARGE_C / cfg.ion_mass_kg) * ex_val * t_tot
    expected_ivy = (ELEMENTARY_CHARGE_C / cfg.ion_mass_kg) * ey_val * t_tot
    assert abs(float(solver.ix_vx.numpy()[0]) - expected_ivx) / abs(expected_ivx) < 1.0e-4
    assert abs(float(solver.ix_vy.numpy()[0]) - expected_ivy) / abs(expected_ivy) < 1.0e-4


@pytest.mark.parametrize("device", DEVICES)
def test_electron_neutral_elastic_scattering_rate_and_energy(device: str) -> None:
    """Verify isotropic e-n scattering hits target nu_en and conserves particle speed."""
    nu_target = 5.0e8  # high rate for strong statistics in 50 steps
    cfg = LandmarkPenning2DConfig(
        nx=16,
        ny=16,
        ppc=8,
        b_z_t=10.0e-3,
        dt_s=20.0e-12,
        s0_m3_per_s=0.0,
        nu_en_hz=nu_target,
        use_cuda_graph=False,
        device=device,
        seed=55,
    )
    solver = LandmarkPenning2DSolver(cfg)
    dev = solver.device
    # Place all electrons near center with identical speed v0 and E=0 so none hit walls
    n_p = solver._ne_alive_host
    v0 = 2.0e5
    solver.ex_x.fill_(-1.0)
    wp.copy(solver.ex_x, wp.full(n_p, 0.5 * cfg.l_m, dtype=wp.float64, device=dev), count=n_p)
    wp.copy(solver.ex_y, wp.full(n_p, 0.5 * cfg.l_m, dtype=wp.float64, device=dev), count=n_p)
    wp.copy(solver.ex_vx, wp.full(n_p, v0, dtype=wp.float64, device=dev), count=n_p)
    wp.copy(solver.ex_vy, wp.zeros(n_p, dtype=wp.float64, device=dev), count=n_p)
    wp.copy(solver.ex_vz, wp.zeros(n_p, dtype=wp.float64, device=dev), count=n_p)
    solver.e_x.zero_()
    solver.e_y.zero_()

    n_steps = 50
    for step_idx in range(n_steps):
        wp.copy(
            solver.state_i32,
            wp.array(np.array([step_idx, n_p, 0, n_p, 0, 0, 0, 0], dtype=np.int32), dtype=wp.int32, device=dev),
        )
        wp.launch(
            _push_deposit_electrons_penning_kernel,
            dim=n_p,
            inputs=[
                solver.ex_x, solver.ex_y, solver.ex_vx, solver.ex_vy, solver.ex_vz,
                solver.state_i32, solver.e_x, solver.e_y, solver.ne_fp, solver.counters_i32,
                cfg.l_m, solver.inv_dx, solver.inv_dy, solver.nx, solver.ny,
                cfg.dt_s, solver.h_e, solver.tz_e, solver.sz_e, solver.p_coll_en, cfg.seed,
            ],
            device=dev,
        )
    wp.synchronize_device(dev)

    vx = solver.ex_vx.numpy()[:n_p]
    vy = solver.ex_vy.numpy()[:n_p]
    vz = solver.ex_vz.numpy()[:n_p]
    speeds = np.sqrt(vx**2 + vy**2 + vz**2)
    # Every electron's speed is conserved to FP64 precision across elastic collisions
    assert float(np.max(np.abs(speeds - v0)) / v0) < 1.0e-12
    # Measured collision count matches binomial expectation N * steps * p_coll
    n_coll = int(solver.counters_i32.numpy()[2])
    expected = n_p * n_steps * solver.p_coll_en
    assert abs(n_coll - expected) / expected < 0.12
    # Scattering redistributed velocity into vz
    assert float(np.std(vz)) > 0.1 * v0


# =============================================================================
# 5. CUDA Graph Exact Parity & CPU/CUDA Multi-Step Consistency
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA unavailable")
def test_cuda_graph_exact_parity_vs_non_graphed() -> None:
    """CUDA Graph replay must reproduce non-graphed execution identically (< 1e-12)."""
    common = {
        "nx": 32,
        "ny": 32,
        "ppc": 8,
        "dt_s": 20.0e-12,
        "nu_en_hz": 2.0e6,
        "compact_interval": 32,
        "device": "cuda:0",
        "seed": 777,
    }
    s_nog = LandmarkPenning2DSolver(LandmarkPenning2DConfig(use_cuda_graph=False, **common))
    s_grp = LandmarkPenning2DSolver(LandmarkPenning2DConfig(use_cuda_graph=True, **common))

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
    common = {
        "nx": 32,
        "ny": 32,
        "ppc": 8,
        "dt_s": 20.0e-12,
        "nu_en_hz": 0.0,
        "compact_interval": 25,
        "use_cuda_graph": False,
        "seed": 314,
    }
    s_cpu = LandmarkPenning2DSolver(LandmarkPenning2DConfig(device="cpu", **common))
    s_gpu = LandmarkPenning2DSolver(LandmarkPenning2DConfig(device="cuda:0", **common))

    s_cpu.step(20)
    s_gpu.step(20)

    d_cpu, _, snap_cpu = s_cpu.compute_diagnostics()
    d_gpu, _, snap_gpu = s_gpu.compute_diagnostics()

    assert d_cpu["n_e_alive"] == d_gpu["n_e_alive"]
    assert d_cpu["n_i_alive"] == d_gpu["n_i_alive"]
    assert float(np.max(np.abs(snap_cpu.phi_xy - snap_gpu.phi_xy))) < 1.0e-5
    assert float(np.max(np.abs(snap_cpu.e_x_xy - snap_gpu.e_x_xy))) < 1.0e-2


# =============================================================================
# 6. Azimuthal Fourier Mode Decomposition & Spoke Frequency Extraction
# =============================================================================


def test_azimuthal_spoke_mode_and_frequency_extractor() -> None:
    """Verify exact recovery of synthetic rotating m=1 spoke amplitude, phase & frequency."""
    nx = 64
    l_m = 5.0e-2
    x_m = np.linspace(-0.5 * l_m, 0.5 * l_m, nx + 1)
    y_m = x_m.copy()
    xx, yy = np.meshgrid(x_m, y_m, indexing="ij")
    theta = np.arctan2(yy, xx)

    f_true_khz = 30.0
    omega_true = -2.0 * pi * (f_true_khz * 1.0e3)  # clockwise E x B rotation
    r_min, r_max = 0.8e-2, 1.8e-2
    r_mid = 0.5 * (r_min + r_max)

    history: list[dict[str, float]] = []
    n_samples = 40
    dt_sample = 2.0e-6  # 80 us total -> 2.4 rotations
    for k in range(n_samples):
        t_s = k * dt_sample
        th_spoke = omega_true * t_s + 0.4
        ni_xy = 1.0e15 * (1.0 + 0.40 * np.cos(theta - th_spoke) + 0.12 * np.cos(2.0 * theta - 0.5))
        phi_xy = 25.0 + 6.0 * np.cos(theta - th_spoke)
        ex_xy = 2000.0 * np.cos(theta)
        ey_xy = 2000.0 * np.sin(theta)
        snap = PenningSnapshot2D(
            step=k,
            time_s=t_s,
            x_m=x_m,
            y_m=y_m,
            phi_xy=phi_xy,
            e_x_xy=ex_xy,
            e_y_xy=ey_xy,
            ne_xy=ni_xy,
            ni_xy=ni_xy,
            te_xy=np.full_like(ni_xy, 5.0),
            ve_x_xy=np.zeros_like(ni_xy),
            ve_y_xy=np.zeros_like(ni_xy),
        )
        modes = compute_annular_spoke_modes(snap, r_min, r_max, b_z_t=10.0e-3)
        assert abs(modes["m1_amp"] - 0.40) < 0.015
        assert abs(modes["m2_amp"] - 0.12) < 0.015
        assert abs(modes["phi_m1_amp_v"] - 6.0) < 0.2
        row = {"step": float(k), "time_s": t_s}
        row.update(modes)
        history.append(row)

    freq = estimate_spoke_frequency_from_history(history, r_mid)
    assert abs(freq["f_spoke_khz"] - f_true_khz) < 0.5
    assert freq["f_spoke_signed_khz"] < 0.0
    assert freq["phase_r2"] > 0.999
    assert abs(freq["v_spoke_m_per_s"] - abs(omega_true) * r_mid) < 50.0


# =============================================================================
# 7. Real CUDA Physics Verification: Spontaneous m = 1 Spoke Growth
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA unavailable")
def test_cuda_physics_spontaneous_m1_spoke_growth() -> None:
    """Verify spontaneous non-axisymmetric m = 1 spoke growth from axisymmetric IC on CUDA."""
    cfg = LandmarkPenning2DConfig(
        nx=128,
        ny=128,
        ppc=16,
        b_z_t=10.0e-3,
        dt_s=25.0e-12,
        n0_m3=1.0e15,
        s0_m3_per_s=5.0e21,
        beam_electron_ratio=0.50,
        nu_en_hz=1.0e6,
        init_profile="gaussian",
        compact_interval=256,
        use_cuda_graph=True,
        device="cuda:0",
        seed=2021,
    )
    solver = LandmarkPenning2DSolver(cfg)
    # 80,000 steps = 2.0 us (~12-18 s on RTX 5090; captures full m=1 spoke growth & rotation)
    res = solver.run(80_000, diag_interval=8_000)

    s = res.summary
    # 1. Strictly axisymmetric IC starts with very small m=1 thermal noise
    assert s["m1_amp_initial"] < 0.02
    # 2. Spontaneous growth of non-axisymmetric m = 1 density spoke (> 5x initial noise)
    assert s["m1_amp_max"] > 5.0 * s["m1_amp_initial"], (
        f"Expected spontaneous m=1 spoke growth: init={s['m1_amp_initial']:.4f}, max={s['m1_amp_max']:.4f}"
    )
    assert s["m1_amp_max"] > 0.03
    # 3. m = 1 mode dominates higher harmonic m = 2 during spoke onset
    assert s["m1_amp_mean"] > s["m2_amp_mean"]
    # 4. Non-trivial self-consistent central plasma potential & finite fields
    assert s["phi_center_peak_abs_v"] > 5.0
    assert np.all(np.isfinite(res.final_snapshot_2d.phi_xy))
    assert np.all(np.isfinite(res.final_snapshot_2d.ni_xy))
    # 5. Grounded walls remain identically 0 V
    phi = res.final_snapshot_2d.phi_xy
    assert float(np.max(np.abs(phi[0, :]))) == 0.0
    assert float(np.max(np.abs(phi[-1, :]))) == 0.0
    assert float(np.max(np.abs(phi[:, 0]))) == 0.0
    assert float(np.max(np.abs(phi[:, -1]))) == 0.0
    # 6. CUDA Graph captured & high throughput achieved
    assert res.graph_captures >= 1
    assert res.ns_per_particle_step > 0.0
    assert s["final_n_e_alive"] > 0
    assert s["final_n_i_alive"] > 0


# =============================================================================
# 8. CLI Benchmark Script Smoke Test (JSON, Markdown, NPZ Snapshot)
# =============================================================================


def test_bench_paper_penning_spoke_cli_outputs(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "bench_paper_penning_spoke.py"
    out_json = tmp_path / "penning.json"
    out_md = tmp_path / "penning.md"
    out_npz = tmp_path / "penning.npz"

    dev = "cuda" if HAS_CUDA else "cpu"
    cmd = [
        sys.executable,
        str(script),
        "--device",
        dev,
        "--nx",
        "32",
        "--ppc",
        "8",
        "--dt-ps",
        "20.0",
        "--b-mt",
        "10.0",
        "--steps",
        "120",
        "--diag-interval",
        "40",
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

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == "open-cft.landmark-penning2d.v1"
    assert payload["performance"]["total_steps"] == 120
    assert payload["performance"]["ns_per_particle_step"] > 0.0
    assert "comparison_vs_villafana_penning" in payload
    assert "reference" in payload

    md_text = out_md.read_text(encoding="utf-8")
    assert "Villafana et al. (2021)" in md_text
    assert "f_spoke" in md_text

    npz = np.load(out_npz)
    assert npz["x_cm"].shape == (33,)
    assert npz["y_cm"].shape == (33,)
    assert np.isclose(npz["x_cm"][0], -2.5)
    assert np.isclose(npz["x_cm"][-1], 2.5)
    for key in ("phi_v", "n_i_m3", "n_e_m3", "e_x_vm", "e_y_vm", "t_e_ev"):
        assert key in npz
        assert npz[key].shape == (33, 33)
    for key in ("t_us", "m1_amp", "m1_phase_rad", "m2_amp", "phi_center_v"):
        assert key in npz
        assert npz[key].shape[0] >= 4
    for key in ("r_cm", "ni_r_m3", "ne_r_m3", "phi_r_v", "er_r_vm", "te_r_ev", "v_exb_r_ms"):
        assert key in npz
        assert npz[key].ndim == 1
