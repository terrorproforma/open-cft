"""Comprehensive verification suite for Benchmark M1: Axisymmetric 2D-rz
Magnetic Nozzle / Helicon Plume Expansion & Plasma Detachment (CPU + CUDA).

Covers:
  1. Exact AGM complete elliptic integrals ``K(m), E(m)`` (< 1e-15 accuracy) and
     exact Biot-Savart / finite-solenoid magnetic nozzle field: ``div(B) < 1e-14``
     (Stokes flux < 1e-15, 2nd-order FD convergence, continuum check),
     ``B_r(0, z) == 0``, ``B_z(0, 0) == 30 mT``, ``> 10x`` decay to ``< 2.5 mT``.
  2. Axisymmetric 2D-rz FVM Poisson & variable-permittivity ECsim PCG solver:
     FP64 relative residual ``< 1e-11`` on manufactured solutions (CPU + CUDA)
     and exact CPU/CUDA parity (``< 1e-12``).
  3. Exact ``int64`` fixed-point charge conservation across steps & compaction
     (CPU + CUDA) and uniform cylindrical axis density accuracy.
  4. Exact 3D cylindrical Boris push: kinetic energy conservation (``< 1e-13``),
     canonical angular momentum ``P_theta`` conservation, and adiabatic
     magnetic-mirror conversion (``mu = m v_perp^2 / (2 B)``).
  5. CUDA Graph vs non-graphed step parity and CPU vs CUDA parity.
  6. Full kinetic 2D3V magnetic nozzle expansion physics: supersonic ambipolar
     ion acceleration (``M_exit > 1.8``), positive diamagnetic magnetic-nozzle
     thrust (``F_mag > 0``, ``F_total > F_0``), downstream inertial plasma
     detachment (``theta_ion < theta_B``), adiabatic electron cooling, and
     FP64 Poisson residual ``< 1e-11``.
  7. CLI ``bench_paper_magnetic_nozzle.py`` JSON, Markdown, and NPZ full 2D
     ``(nr+1, nz+1)`` snapshot export verification.
"""

from __future__ import annotations

import json
import subprocess
import sys
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from cft_revival.pic2d.magnetic_nozzle import (
    ARGON_MASS_KG,
    FIXED_POINT_SCALE_INT,
    MAGNOZZLE_ANALYTICAL_REF,
    AxisymmetricPoissonRZ,
    MagneticNozzleConfig,
    MagneticNozzleFieldSpec,
    MagneticNozzleSolver,
    _boris_cyl_step,
    ellipk_agm,
    ellipke_agm,
    magnetic_nozzle_flux_and_field,
    verify_magnetic_divergence_free,
)
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    XENON_MASS_KG,
    PIC2DValidationError,
)

wp.init()
HAS_CUDA = bool(wp.is_cuda_available())
DEVICES = ["cpu", "cuda:0"] if HAS_CUDA else ["cpu"]


# =============================================================================
# 1. Exact Biot-Savart / Elliptic-Integral Magnetic Nozzle Field & Validation
# =============================================================================


def test_elliptic_integrals_agm_exact() -> None:
    # Known exact values and Legendre's identity:
    # E(m) K(1-m) + E(1-m) K(m) - K(m) K(1-m) == pi / 2
    m_vals = np.array([0.0, 1.0e-8, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999], dtype=np.float64)
    k_v, e_v = ellipke_agm(m_vals)
    k_only = ellipk_agm(m_vals)
    assert np.max(np.abs(k_v - k_only)) < 1.0e-15
    assert abs(float(k_v[0]) - 0.5 * pi) < 1.0e-15
    assert abs(float(e_v[0]) - 0.5 * pi) < 1.0e-15

    # Legendre's identity on strictly interior points m in (0, 1)
    m_int = m_vals[1:]
    k_m, e_m = ellipke_agm(m_int)
    k_c, e_c = ellipke_agm(1.0 - m_int)
    legendre = e_m * k_c + e_c * k_m - k_m * k_c
    assert float(np.max(np.abs(legendre - 0.5 * pi))) < 1.0e-14


def test_magnetic_nozzle_field_div_free_and_decay() -> None:
    spec = MagneticNozzleFieldSpec(b0_t=0.030, r_coil_m=0.030, z_coil_m=0.0)
    r_m = np.linspace(0.0, 0.08, 65)
    z_m = np.linspace(0.0, 0.16, 129)
    rr, zz = np.meshgrid(r_m, z_m, indexing="ij")
    psi, b_r, b_z = magnetic_nozzle_flux_and_field(rr, zz, spec)

    diag = verify_magnetic_divergence_free(r_m, z_m, psi, b_r, b_z, spec=spec)
    assert diag["max_stokes_flux_rel"] < 1.0e-14
    assert diag["max_continuum_div_b_rel"] < 1.0e-6
    assert diag["axis_max_abs_br_t"] == 0.0
    assert abs(diag["b0_throat_t"] - 0.030) < 1.0e-15
    assert diag["b_exit_axis_t"] < 2.5e-3
    assert diag["axial_decay_factor"] > 10.0

    # Throat symmetry: B_r(r, 0) == 0 and monotonic B_z(0, z) decay downstream
    assert float(np.max(np.abs(b_r[:, 0]))) < 1.0e-15
    assert np.all(np.diff(b_z[0, :]) < 0.0)
    # Expanding plume core (r <= R_0, z > 0) flares radially outward (B_r > 0, B_z > 0)
    assert np.all(b_r[1:12, 1:] > 0.0)
    assert np.all(b_z[:12, :] > 0.0)

    # Second-order FD div(B) convergence on mesh refinement
    r2 = np.linspace(0.0, 0.08, 129)
    z2 = np.linspace(0.0, 0.16, 257)
    rr2, zz2 = np.meshgrid(r2, z2, indexing="ij")
    psi2, br2, bz2 = magnetic_nozzle_flux_and_field(rr2, zz2, spec)
    diag2 = verify_magnetic_divergence_free(r2, z2, psi2, br2, bz2)
    assert diag2["max_stokes_flux_rel"] < 1.0e-14
    assert diag2["max_fd_div_b_t_per_m"] < 0.30 * diag["max_fd_div_b_t_per_m"]


def test_finite_solenoid_superposition_div_free() -> None:
    spec = MagneticNozzleFieldSpec(
        b0_t=0.030, r_coil_m=0.030, z_coil_m=0.0, solenoid_length_m=0.040, n_turns=9
    )
    r_m = np.linspace(0.0, 0.08, 49)
    z_m = np.linspace(0.0, 0.16, 97)
    rr, zz = np.meshgrid(r_m, z_m, indexing="ij")
    psi, b_r, b_z = magnetic_nozzle_flux_and_field(rr, zz, spec)
    diag = verify_magnetic_divergence_free(r_m, z_m, psi, b_r, b_z, spec=spec)
    assert diag["max_stokes_flux_rel"] < 1.0e-14
    assert abs(diag["b0_throat_t"] - 0.030) < 1.0e-15
    assert diag["axial_decay_factor"] > 10.0


def test_config_validation_and_reference_dict() -> None:
    ref = MAGNOZZLE_ANALYTICAL_REF
    assert ref["canonical_geometry_m"]["r_max_m"] == pytest.approx(0.08)
    assert ref["canonical_geometry_m"]["l_z_m"] == pytest.approx(0.16)
    assert ref["canonical_geometry_m"]["r_throat_m"] == pytest.approx(0.015)
    assert ref["canonical_geometry_m"]["b0_t"] == pytest.approx(0.030)
    assert ref["canonical_geometry_m"]["te0_ev"] == pytest.approx(15.0)

    cfg_ar = MagneticNozzleConfig(propellant="Ar")
    cfg_xe = MagneticNozzleConfig(propellant="Xe")
    assert cfg_ar.effective_ion_mass_kg == pytest.approx(ARGON_MASS_KG)
    assert cfg_xe.effective_ion_mass_kg == pytest.approx(XENON_MASS_KG)
    assert cfg_ar.bohm_speed_m_per_s > cfg_xe.bohm_speed_m_per_s

    with pytest.raises(PIC2DValidationError):
        MagneticNozzleConfig(nr=4)
    with pytest.raises(PIC2DValidationError):
        MagneticNozzleConfig(r_throat_m=0.09, r_max_m=0.08)
    with pytest.raises(PIC2DValidationError):
        MagneticNozzleConfig(propellant="He")  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        MagneticNozzleConfig(scheme="invalid")  # type: ignore[arg-type]


# =============================================================================
# 2. Axisymmetric 2D-rz Poisson & Variable-Epsilon ECsim Solver (CPU + CUDA)
# =============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_axisymmetric_poisson_vacuum_and_ecsim_residual(device: str) -> None:
    nr, nz = 32, 64
    r_max, l_z = 0.08, 0.16
    dr, dz = r_max / nr, l_z / nz
    solver = AxisymmetricPoissonRZ(nr, nz, dr, dz, device=device)

    r = np.linspace(0.0, r_max, nr + 1)[:, None]
    z = np.linspace(0.0, l_z, nz + 1)[None, :]

    # Manufactured solution satisfying axisymmetry (even in r), Neumann at z=0 (cos),
    # and grounded Dirichlet phi = 0 at r = R_max and z = L_z
    phi_exact = (
        60.0 * np.cos(0.5 * pi * r / r_max) * np.cos(0.5 * pi * z / l_z)
        + 15.0 * np.cos(1.5 * pi * r / r_max) * np.cos(1.5 * pi * z / l_z)
    )
    phi_exact[-1, :] = 0.0
    phi_exact[:, -1] = 0.0

    # 1. Exact vacuum direct solve (< 1e-12 residual)
    lhs_vac = solver.apply_operator_numpy(phi_exact)
    rho_vac = np.zeros_like(phi_exact)
    rho_vac[:-1, :-1] = (lhs_vac / solver.vol_geom_2d[:-1, :-1]) * EPSILON_0_F_PER_M
    phi_vac = solver.solve_numpy(rho_vac)
    res_vac = solver.relative_residual(phi_vac, rho_vac)
    assert res_vac < 1.0e-12, f"Vacuum Poisson residual on {device}: {res_vac:.3e}"
    assert float(np.max(np.abs(phi_vac - phi_exact))) < 1.0e-11

    # 2. Variable anisotropic ECsim permittivity solve (< 1e-11 residual)
    eps_r = 1.0 + 1.8 * np.exp(-((r / 0.025) ** 2)) * np.exp(-z / 0.06)
    eps_z = 1.0 + 2.5 * np.exp(-((r / 0.025) ** 2)) * np.exp(-z / 0.05)
    lhs_ecsim = solver.apply_operator_numpy(phi_exact, eps_r, eps_z)
    rho_ecsim = np.zeros_like(phi_exact)
    rho_ecsim[:-1, :-1] = (lhs_ecsim / solver.vol_geom_2d[:-1, :-1]) * EPSILON_0_F_PER_M

    phi_ecsim = solver.solve_numpy(rho_ecsim, eps_r_node=eps_r, eps_z_node=eps_z, pcg_iters=24)
    res_ecsim = solver.relative_residual(phi_ecsim, rho_ecsim, eps_r, eps_z)
    assert res_ecsim < 1.0e-11, f"ECsim PCG residual on {device}: {res_ecsim:.3e}"
    assert float(np.max(np.abs(phi_ecsim - phi_exact))) < 1.0e-9


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA unavailable")
def test_axisymmetric_poisson_cpu_cuda_parity() -> None:
    nr, nz = 32, 64
    dr, dz = 0.08 / nr, 0.16 / nz
    rng = np.random.default_rng(123)
    rho = rng.normal(0.0, 1.0e-4, size=(nr + 1, nz + 1))
    rho[-1, :] = 0.0
    rho[:, -1] = 0.0
    r = np.linspace(0.0, 0.08, nr + 1)[:, None]
    z = np.linspace(0.0, 0.16, nz + 1)[None, :]
    eps_r = 1.0 + 1.2 * np.exp(-((r / 0.03) ** 2) - z / 0.08)
    eps_z = 1.0 + 1.6 * np.exp(-((r / 0.03) ** 2) - z / 0.08)

    p_cpu = AxisymmetricPoissonRZ(nr, nz, dr, dz, device="cpu")
    p_gpu = AxisymmetricPoissonRZ(nr, nz, dr, dz, device="cuda:0")

    phi_cpu = p_cpu.solve_numpy(rho, eps_r_node=eps_r, eps_z_node=eps_z, pcg_iters=24)
    phi_gpu = p_gpu.solve_numpy(rho, eps_r_node=eps_r, eps_z_node=eps_z, pcg_iters=24)
    assert float(np.max(np.abs(phi_cpu - phi_gpu))) < 1.0e-12
    assert p_gpu.relative_residual(phi_gpu, rho, eps_r, eps_z) < 1.0e-11


# =============================================================================
# 3. Exact int64 Fixed-Point Charge Conservation & Axis CIC Volume Accuracy
# =============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_exact_int64_charge_conservation_and_compaction(device: str) -> None:
    cfg = MagneticNozzleConfig(
        nr=20,
        nz=40,
        dt_s=80.0e-12,
        ppc_throat=12,
        ecsim_pcg_iters=10,
        prefill_plume=True,
        compact_interval=25,
        use_cuda_graph=False,
        device=device,
        seed=77,
    )
    solver = MagneticNozzleSolver(cfg)
    cons0 = solver.check_fixed_point_charge_conservation()
    assert cons0["e_fp_exact_diff"] == 0.0
    assert cons0["i_fp_exact_diff"] == 0.0

    # Advance through multiple compactions and verify exact bit-level charge conservation
    solver.step_many(60)
    cons1 = solver.check_fixed_point_charge_conservation()
    assert cons1["e_fp_exact_diff"] == 0.0
    assert cons1["i_fp_exact_diff"] == 0.0
    assert cons1["e_rel_error"] < 1.0e-15
    assert cons1["i_rel_error"] < 1.0e-15
    assert solver.compactions >= 2
    assert solver.current_poisson_relative_residual() < 1.0e-11
    assert FIXED_POINT_SCALE_INT == 1 << 40

    # Exact total cylindrical volume partition (V_geom and V_cic both sum to pi R^2 L_z)
    exact_vol = pi * cfg.r_max_m**2 * cfg.l_z_m
    assert float(np.sum(solver.poisson.vol_geom_2d)) == pytest.approx(exact_vol, rel=1.0e-13)
    assert float(np.sum(solver.poisson.vol_cic_2d)) == pytest.approx(exact_vol, rel=1.0e-13)


# =============================================================================
# 4. Exact 3D Cylindrical Boris Push & Adiabatic Magnetic-Mirror Conservation
# =============================================================================


@wp.kernel
def _trace_single_electron_kernel(
    state: wp.array(dtype=wp.float64),
    br_grid: wp.array(dtype=wp.float64),
    bz_grid: wp.array(dtype=wp.float64),
    inv_dr: wp.float64,
    inv_dz: wp.float64,
    nr: int,
    nz: int,
    half_qm_dt: wp.float64,
    dt: wp.float64,
    n_steps: int,
):
    r = state[0]
    z = state[1]
    vr = state[2]
    vt = state[3]
    vz = state[4]
    stride = nz + 1
    for _ in range(n_steps):
        fr = r * inv_dr
        fz = z * inv_dz
        ir = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        iz = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        sr = wp.clamp(fr - wp.float64(ir), wp.float64(0.0), wp.float64(1.0))
        sz = wp.clamp(fz - wp.float64(iz), wp.float64(0.0), wp.float64(1.0))
        om_r = wp.float64(1.0) - sr
        om_z = wp.float64(1.0) - sz
        row0 = ir * stride
        row1 = row0 + stride
        br = (
            om_r * om_z * br_grid[row0 + iz]
            + sr * om_z * br_grid[row1 + iz]
            + om_r * sz * br_grid[row0 + iz + 1]
            + sr * sz * br_grid[row1 + iz + 1]
        )
        bz = (
            om_r * om_z * bz_grid[row0 + iz]
            + sr * om_z * bz_grid[row1 + iz]
            + om_r * sz * bz_grid[row0 + iz + 1]
            + sr * sz * bz_grid[row1 + iz + 1]
        )
        r, z, vr, vt, vz = _boris_cyl_step(
            r, z, vr, vt, vz, wp.float64(0.0), wp.float64(0.0), br, bz, half_qm_dt, dt
        )
    state[0] = r
    state[1] = z
    state[2] = vr
    state[3] = vt
    state[4] = vz


def test_cylindrical_boris_energy_and_adiabatic_mirror_conservation() -> None:
    """Verify pure-B energy conservation (< 1e-13) and adiabatic mu conversion in nozzle."""
    nr, nz = 64, 128
    r_m = np.linspace(0.0, 0.08, nr + 1)
    z_m = np.linspace(0.0, 0.16, nz + 1)
    rr, zz = np.meshgrid(r_m, z_m, indexing="ij")
    spec = MagneticNozzleFieldSpec(b0_t=0.030, r_coil_m=0.030, z_coil_m=0.0)
    _psi_2d, br_2d, bz_2d = magnetic_nozzle_flux_and_field(rr, zz, spec)

    dev = wp.get_device("cpu")
    br_dev = wp.array(br_2d.ravel(), dtype=wp.float64, device=dev)
    bz_dev = wp.array(bz_2d.ravel(), dtype=wp.float64, device=dev)

    # Launch magnetized electron at throat with large perpendicular velocity v_perp and small v_par
    v_perp0 = 1.5e6
    v_par0 = 4.0e5
    r0 = 0.008
    z0 = 0.005
    state0 = np.array([r0, z0, 0.0, v_perp0, v_par0], dtype=np.float64)
    state_dev = wp.array(state0, dtype=wp.float64, device=dev)

    dt = 2.0e-11
    half_qm_dt = -0.5 * (ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG) * dt
    wp.launch(
        _trace_single_electron_kernel,
        dim=1,
        inputs=[state_dev, br_dev, bz_dev, nr / 0.08, nz / 0.16, nr, nz, half_qm_dt, dt, 2200],
        device=dev,
    )
    wp.synchronize_device(dev)
    r1, z1, vr1, vt1, vz1 = [float(x) for x in state_dev.numpy()]

    # 1. Exact kinetic energy conservation under pure B
    v2_0 = v_perp0**2 + v_par0**2
    v2_1 = vr1**2 + vt1**2 + vz1**2
    assert abs(v2_1 - v2_0) / v2_0 < 1.0e-13

    # 2. Electron moved downstream into weaker B, converting v_perp^2 -> v_par^2 (magnetic mirror!)
    psi0_pt, br0_pt, bz0_pt = magnetic_nozzle_flux_and_field(np.array([r0]), np.array([z0]), spec)
    psi1_pt, br1_pt, bz1_pt = magnetic_nozzle_flux_and_field(np.array([r1]), np.array([z1]), spec)
    b0_mag = sqrt(float(br0_pt.item()) ** 2 + float(bz0_pt.item()) ** 2)
    b1_mag = sqrt(float(br1_pt.item()) ** 2 + float(bz1_pt.item()) ** 2)
    assert z1 > 0.03 and b1_mag < 0.4 * b0_mag

    vpar0_exact = (v_par0 * float(bz0_pt.item())) / b0_mag
    vperp0_sq_exact = max(v2_0 - vpar0_exact**2, 0.0)
    vpar1 = (vr1 * float(br1_pt.item()) + vz1 * float(bz1_pt.item())) / b1_mag
    vperp1_sq = max(v2_1 - vpar1**2, 0.0)
    mu0 = 0.5 * ELECTRON_MASS_KG * vperp0_sq_exact / b0_mag
    mu1 = 0.5 * ELECTRON_MASS_KG * vperp1_sq / b1_mag
    # Adiabatic magnetic moment conserved within O(r_L / L_B) ~ 6% over a >3x B expansion
    assert abs(mu1 - mu0) / mu0 < 0.08
    assert vpar1 > 2.5 * v_par0  # Strong magnetic-mirror parallel acceleration!
    assert vperp1_sq < 0.5 * vperp0_sq_exact  # Strong perpendicular adiabatic cooling!

    # 3. Canonical angular momentum P_theta = m r v_theta + q psi(r, z) conserved (Busch's theorem)
    p_theta0 = ELECTRON_MASS_KG * r0 * v_perp0 - ELEMENTARY_CHARGE_C * float(psi0_pt.item())
    p_theta1 = ELECTRON_MASS_KG * r1 * vt1 - ELEMENTARY_CHARGE_C * float(psi1_pt.item())
    p_scale = max(abs(p_theta0), abs(ELEMENTARY_CHARGE_C * float(psi0_pt.item())))
    assert abs(p_theta1 - p_theta0) / p_scale < 0.02


# =============================================================================
# 5. CPU/CUDA Parity & CUDA Graph Parity
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA unavailable")
def test_cuda_graph_and_cpu_parity() -> None:
    common: dict[str, object] = {
        "nr": 20,
        "nz": 40,
        "dt_s": 80.0e-12,
        "ppc_throat": 10,
        "ecsim_pcg_iters": 10,
        "prefill_plume": True,
        "compact_interval": 20,
        "seed": 99,
    }
    s_cpu = MagneticNozzleSolver(MagneticNozzleConfig(**common, use_cuda_graph=False, device="cpu"))
    s_gpu_ng = MagneticNozzleSolver(MagneticNozzleConfig(**common, use_cuda_graph=False, device="cuda:0"))
    s_gpu_g = MagneticNozzleSolver(MagneticNozzleConfig(**common, use_cuda_graph=True, device="cuda:0"))

    s_cpu.step_many(15)
    s_gpu_ng.step_many(15)
    s_gpu_g.step_many(15)

    phi_cpu = s_cpu.phi_full.numpy()
    phi_gpu_ng = s_gpu_ng.phi_full.numpy()
    phi_gpu_g = s_gpu_g.phi_full.numpy()

    scale = max(float(np.max(np.abs(phi_cpu))), 1.0)
    assert float(np.max(np.abs(phi_gpu_g - phi_gpu_ng))) / scale < 1.0e-11
    assert float(np.max(np.abs(phi_gpu_ng - phi_cpu))) / scale < 1.0e-11
    assert s_gpu_g.graph_captures >= 1


# =============================================================================
# 6. Full Kinetic 2D3V Magnetic Nozzle Expansion Physics Verification
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="Full 10 us kinetic nozzle physics test runs on CUDA")
def test_full_kinetic_magnetic_nozzle_physics_cuda() -> None:
    """Verify Ahedo & Merino (2010) / Takahashi physics on NVIDIA Warp CUDA:

      * Supersonic ambipolar ion acceleration (M_exit > 1.8)
      * Positive floating throat potential & ambipolar potential drop
      * Azimuthal diamagnetic electron current & positive magnetic thrust (F_mag > 0)
      * Downstream inertial plasma detachment (theta_ion < theta_B)
      * Adiabatic electron cooling (T_e cools downstream, gamma_e > 1.0)
      * Axisymmetric ECsim FP64 Poisson residual < 1e-11
    """
    cfg = MagneticNozzleConfig(
        nr=28,
        nz=56,
        b0_t=0.030,
        te0_ev=15.0,
        n0_m3=5.0e15,
        propellant="Ar",
        dt_s=160.0e-12,
        ppc_throat=48,
        scheme="ecsim",
        ecsim_pcg_iters=14,
        prefill_plume=False,
        compact_interval=512,
        use_cuda_graph=True,
        seed=2010,
        device="cuda:0",
    )
    solver = MagneticNozzleSolver(cfg)
    # 10.4 us = 65,000 steps @ 160 ps -> full supersonic plume across 16 cm
    res = solver.run(total_steps=65_000, diag_interval=2500, avg_window_fraction=0.25)
    s = res.summary

    assert res.magnetic_divergence["max_stokes_flux_rel"] < 1.0e-14
    assert s["poisson_residual_rel"] < 1.0e-11
    assert s["charge_conservation_e_rel"] < 1.0e-14
    assert s["charge_conservation_i_rel"] < 1.0e-14

    # Supersonic ambipolar ion acceleration
    assert s["phi_throat_v"] > 20.0
    assert s["delta_phi_exit_v"] > 15.0
    assert s["mach_exit"] > 1.8, f"Expected supersonic M_exit > 1.8, got {s['mach_exit']:.3f}"
    assert s["mach_peak"] > 2.2

    # Diamagnetic azimuthal current and positive magnetic nozzle thrust augmentation
    assert s["j_theta_min_a_m2"] < -10.0
    assert s["f_mag_mn"] > 0.0, f"Expected F_mag > 0, got {s['f_mag_mn']:.5f} mN"
    assert s["f_total_mn"] > s["f0_throat_mn"]
    assert s["thrust_augmentation_ratio"] > 1.0

    # Downstream inertial plasma detachment: ion streamlines diverge less than magnetic field lines
    assert s["theta_ion_deg"] < s["theta_b_deg"], (
        f"Expected theta_ion < theta_B, got {s['theta_ion_deg']:.2f} vs {s['theta_b_deg']:.2f} deg"
    )
    assert s["detached"] is True

    # Polytropic adiabatic cooling signature
    assert s["gamma_e_effective"] > 1.0


# =============================================================================
# 7. CLI Benchmark Script JSON / Markdown / NPZ Snapshot Export Verification
# =============================================================================


def test_cli_bench_paper_magnetic_nozzle_exports(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "modern" / "scripts" / "bench_paper_magnetic_nozzle.py"
    assert script.is_file()

    out_json = tmp_path / "magnozzle.json"
    out_md = tmp_path / "magnozzle.md"
    out_npz = tmp_path / "magnozzle.npz"

    cmd = [
        sys.executable,
        str(script),
        "--device",
        "cpu",
        "--nr",
        "16",
        "--nz",
        "32",
        "--steps",
        "25",
        "--dt-ps",
        "80.0",
        "--ppc",
        "8",
        "--ecsim-pcg-iters",
        "10",
        "--b0-mt",
        "30.0",
        "--te0-ev",
        "15.0",
        "--output-json",
        str(out_json),
        "--output-md",
        str(out_md),
        "--output-snapshot",
        str(out_npz),
        "--quiet",
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    assert out_json.is_file()
    assert out_md.is_file()
    assert out_npz.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "open-cft.paper-magnetic-nozzle.v1"
    assert payload["magnetic_divergence"]["max_stokes_flux_rel"] < 1.0e-14
    assert payload["summary"]["poisson_residual_rel"] < 1.0e-11
    assert payload["performance"]["total_steps"] == 25

    md = out_md.read_text(encoding="utf-8")
    assert "Benchmark M1" in md
    assert "F_mag" in md
    assert "theta_ion" in md

    with np.load(out_npz) as snap:
        expected_shape = (17, 33)
        assert snap["r_mm"].shape == (17,)
        assert snap["z_mm"].shape == (33,)
        for key in (
            "phi_v",
            "n_e_m3",
            "n_i_m3",
            "t_e_ev",
            "v_iz_kms",
            "v_ir_kms",
            "j_theta_a_m2",
            "b_r_t",
            "b_z_t",
            "psi",
        ):
            assert key in snap, f"Missing required NPZ key {key!r}"
            assert snap[key].shape == expected_shape
            assert np.all(np.isfinite(snap[key]))
        for cl_key in ("cl_mach", "cl_delta_phi_v", "cl_t_e_ev", "gamma_e_effective", "theta_ion_deg", "theta_b_deg"):
            assert cl_key in snap
