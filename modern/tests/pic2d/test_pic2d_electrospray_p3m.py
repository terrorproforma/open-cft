"""Verification suite for Benchmark E4: Electrospray / ILIS Hybrid GPU P3M (CPU + CUDA).

Covers:
  1. Exact analytical two-ion 3D softened Coulomb PP force & Newton's 3rd law momentum
     conservation ``< 1e-14`` (CPU + CUDA) and direct-vs-cell-list agreement.
  2. P3M Ewald force splitting identity ``g_sr(r) + g_lr(r) == 1`` to machine precision,
     smoothness/continuity, and exact Warp Ewald-split PP force verification.
  3. Emitter-extractor axisymmetric Laplace & space-charge Poisson solver: residual
     ``< 1e-11`` (both cached direct LU and native Warp FP64 SSOR-PCG), exact ``> 1e8 V/m``
     Taylor-cone tip field, Dirichlet boundary enforcement, and CPU/CUDA parity ``< 1e-11``.
  4. Multi-species EMI-BF4 stoichiometry & exact mass, charge, momentum, and kinetic-energy
     conservation during stochastic field-assisted dimer/trimer fragmentation in Warp
     (CPU + CUDA, ``< 1e-14``).
  5. Hybrid P3M space-charge Coulomb explosion plume widening: verifies
     ``theta_95(P3M) > theta_95(PM-only)`` and extractor interception ``< 1%``.
  6. Synthetic Time-of-Flight (ToF) mass spectrometry curve at ``L_ToF = 0.50 m``: sharp
     monomer/dimer/trimer steps at analytical arrival times and sloped acceleration-zone
     fragmentation ramp strictly present with fragmentation enabled vs. disabled.
  7. Propulsion metric identities (collimated pure monomer ``eta_p == 1``, 480-emitter
     scaling, ``I_sp = F / (m_dot g_0)``) and CLI JSON/MD/NPZ export contract.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from cft_revival.pic2d.electrospray_p3m import (
    COULOMB_K_E,
    ILIS_EXPERIMENTAL_REF,
    MASS_DIMER_AMU,
    MASS_DIMER_KG,
    MASS_MONOMER_AMU,
    MASS_MONOMER_KG,
    MASS_NEUTRAL_AMU,
    MASS_NEUTRAL_KG,
    MASS_TRIMER_AMU,
    MASS_TRIMER_KG,
    SPECIES_DIMER,
    SPECIES_MONOMER,
    SPECIES_NEUTRAL,
    SPECIES_TRIMER,
    STANDARD_GRAVITY_M_S2,
    AxisymmetricFieldSolver,
    ElectrosprayConfig,
    ElectrosprayGeometry,
    ElectrosprayP3MSimulation,
    EMIBF4SpeciesConfig,
    P3MConfig,
    _k_fragment_metastable_ions,
    compute_propulsion_metrics,
    compute_synthetic_tof_spectrum,
    evaluate_pp_coulomb_forces,
    ewald_force_factors,
    theoretical_tof_us,
)
from cft_revival.pic2d.models import ELEMENTARY_CHARGE_C, PIC2DValidationError


def _warp_cuda_available() -> bool:
    try:
        import warp as wp

        wp.init()
        return bool(wp.is_cuda_available())
    except (ImportError, RuntimeError, OSError):
        return False


def _available_devices() -> list[str]:
    return ["cpu", "cuda"] if _warp_cuda_available() else ["cpu"]


# ---------------------------------------------------------------------------
# 1. Exact Two-Ion & Multi-Ion 3D Coulomb PP Force + Momentum Conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _available_devices())
def test_exact_two_ion_coulomb_repulsion_and_momentum_conservation(device: str) -> None:
    """Verify exact analytical softened 3D Coulomb force and Newton's 3rd law < 1e-14."""
    r1 = np.array([1.2e-6, -0.7e-6, 85.3e-6], dtype=np.float64)
    r2 = np.array([-0.5e-6, 1.4e-6, 88.1e-6], dtype=np.float64)
    pos = np.vstack([r1, r2])
    q = np.array([ELEMENTARY_CHARGE_C, ELEMENTARY_CHARGE_C], dtype=np.float64)
    a = 0.06e-6

    forces = evaluate_pp_coulomb_forces(
        pos, q, softening_m=a, ewald_rs_m=None, cutoff_m=None, device=device, use_cell_list=False
    )

    dr = r1 - r2
    r2_val = float(np.dot(dr, dr))
    f1_exact = COULOMB_K_E * (ELEMENTARY_CHARGE_C**2) * dr / ((r2_val + a * a) ** 1.5)
    f2_exact = -f1_exact

    rel_err_1 = float(np.linalg.norm(forces[0] - f1_exact) / np.linalg.norm(f1_exact))
    rel_err_2 = float(np.linalg.norm(forces[1] - f2_exact) / np.linalg.norm(f2_exact))
    mom_rel = float(np.linalg.norm(forces[0] + forces[1]) / np.linalg.norm(f1_exact))

    assert rel_err_1 < 1.0e-14
    assert rel_err_2 < 1.0e-14
    assert mom_rel < 1.0e-14


@pytest.mark.parametrize("device", _available_devices())
def test_nbody_pp_momentum_conservation_and_cell_list_equivalence(device: str) -> None:
    """Verify N-ion direct FP64 momentum conservation < 1e-14 and cell-list agreement."""
    rng = np.random.default_rng(123)
    n = 48
    pos = rng.uniform([-8.0e-6, -8.0e-6, 80.0e-6], [8.0e-6, 8.0e-6, 98.0e-6], size=(n, 3))
    q = np.full(n, ELEMENTARY_CHARGE_C, dtype=np.float64)
    rs = 4.5e-6
    rcut = 15.0e-6
    a = 0.05e-6

    f_direct = evaluate_pp_coulomb_forces(
        pos, q, softening_m=a, ewald_rs_m=rs, cutoff_m=rcut, device=device, use_cell_list=False
    )
    f_cell = evaluate_pp_coulomb_forces(
        pos, q, softening_m=a, ewald_rs_m=rs, cutoff_m=rcut, device=device, use_cell_list=True
    )

    force_scale = float(np.sum(np.linalg.norm(f_direct, axis=1)))
    mom_direct = float(np.linalg.norm(np.sum(f_direct, axis=0)) / force_scale)
    assert mom_direct < 1.0e-14

    # Coalesced FP32 cell-list matches exact FP64 direct all-pairs to < 1e-5 relative
    rel_diff = float(np.linalg.norm(f_cell - f_direct) / np.linalg.norm(f_direct))
    assert rel_diff < 1.0e-5


@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA not available")
def test_pp_coulomb_cpu_cuda_parity() -> None:
    rng = np.random.default_rng(99)
    pos = rng.uniform([-6.0e-6, -6.0e-6, 80.0e-6], [6.0e-6, 6.0e-6, 96.0e-6], size=(32, 3))
    q = np.full(32, ELEMENTARY_CHARGE_C, dtype=np.float64)

    f_cpu = evaluate_pp_coulomb_forces(
        pos, q, softening_m=0.04e-6, ewald_rs_m=4.5e-6, cutoff_m=15.0e-6, device="cpu"
    )
    f_gpu = evaluate_pp_coulomb_forces(
        pos, q, softening_m=0.04e-6, ewald_rs_m=4.5e-6, cutoff_m=15.0e-6, device="cuda"
    )
    rel_diff = float(np.linalg.norm(f_gpu - f_cpu) / np.linalg.norm(f_cpu))
    assert rel_diff < 1.0e-13


# ---------------------------------------------------------------------------
# 2. P3M Ewald Splitting Continuity & Analytical Consistency
# ---------------------------------------------------------------------------


def test_p3m_ewald_splitting_identity_and_continuity() -> None:
    """Verify g_sr(r) + g_lr(r) == 1 identically, monotonicity, smoothness, and Warp match."""
    rs = 4.5e-6
    r = np.linspace(0.0, 25.0e-6, 501, dtype=np.float64)
    g_sr, g_lr = ewald_force_factors(r, rs)

    # Exact partition of unity (zero double-counting!)
    assert float(np.max(np.abs((g_sr + g_lr) - 1.0))) < 1.0e-14
    assert math.isclose(float(g_sr[0]), 1.0, abs_tol=1.0e-15)
    assert math.isclose(float(g_lr[0]), 0.0, abs_tol=1.0e-15)
    # Monotonic decay of short-range kernel and monotonic growth of long-range kernel
    assert bool(np.all(np.diff(g_sr) <= 1.0e-15))
    assert bool(np.all(np.diff(g_lr) >= -1.0e-15))
    # Smooth C^1 continuity: small step changes and negligible tail at 4.5 * r_s
    assert float(np.max(np.abs(np.diff(g_sr)))) < 0.01
    g_tail, _ = ewald_force_factors(4.5 * rs, rs)
    assert float(g_tail) < 2.0e-4

    # Verify Warp direct PP kernel reproduces exact analytical Ewald-split force
    sep = 3.2e-6
    pos = np.array([[0.0, 0.0, 85.0e-6], [sep, 0.0, 85.0e-6]], dtype=np.float64)
    q = np.array([ELEMENTARY_CHARGE_C, ELEMENTARY_CHARGE_C], dtype=np.float64)
    a = 0.02e-6
    f_wp = evaluate_pp_coulomb_forces(
        pos, q, softening_m=a, ewald_rs_m=rs, cutoff_m=None, device="cpu", use_cell_list=False
    )
    g_sr_exact, _ = ewald_force_factors(sep, rs)
    f_expected = -COULOMB_K_E * (ELEMENTARY_CHARGE_C**2) * sep / ((sep * sep + a * a) ** 1.5) * float(g_sr_exact)
    assert abs(float(f_wp[0, 0]) - f_expected) / abs(f_expected) < 1.0e-14


# ---------------------------------------------------------------------------
# 3. Axisymmetric Emitter-Extractor Laplace & Space-Charge Poisson Solver
# ---------------------------------------------------------------------------


def test_emitter_extractor_laplace_poisson_residual_and_tip_field() -> None:
    """Verify FP64 residual < 1e-11, > 1e8 V/m tip field, and exact direct-vs-PCG parity."""
    geom = ElectrosprayGeometry()
    # Coarse grid for fast native Warp PCG vs direct LU exact parity verification
    p3m_coarse = P3MConfig(nr=50, nz=120, pm_solver="warp_pcg", poisson_tol=1.0e-12)
    sol_pcg = AxisymmetricFieldSolver(geom, p3m_coarse, device="cpu")
    res_pcg, iters_pcg = sol_pcg.solve_laplace(method="warp_pcg")
    assert res_pcg < 1.0e-11
    assert iters_pcg > 0

    phi_pcg = sol_pcg.phi_laplace_wp.numpy().reshape(sol_pcg.nr + 1, sol_pcg.nz + 1)
    phi_ref = sol_pcg.solve_reference_direct()
    rel_err = float(np.linalg.norm(phi_pcg - phi_ref) / np.linalg.norm(phi_ref))
    assert rel_err < 1.0e-11

    # Verify exact Dirichlet BCs on emitter, extractor, and far boundary
    assert float(np.max(np.abs(phi_pcg[sol_pcg.emitter_mask] - geom.v_emit_v))) < 1.0e-12
    assert float(np.max(np.abs(phi_pcg[sol_pcg.extractor_mask] - geom.v_ext_v))) < 1.0e-12
    assert float(np.max(np.abs(phi_pcg[sol_pcg.far_mask] - geom.v_far_v))) < 1.0e-12

    # Verify self-consistent space-charge Poisson solve residual < 1e-11
    import warp as wp

    R, Z = np.meshgrid(sol_pcg.r_m, sol_pcg.z_m, indexing="ij")
    rho_test = 2.0e-2 * np.exp(-((R / 15.0e-6) ** 2) - (((Z - 140.0e-6) / 30.0e-6) ** 2))
    rho_wp = wp.array(rho_test.ravel(), dtype=wp.float64, device="cpu")
    sc_res, _ = sol_pcg.solve_space_charge(rho_wp, method="warp_pcg")
    assert sc_res < 1.0e-11
    phi_tot_pcg = sol_pcg.phi_total_wp.numpy().reshape(sol_pcg.nr + 1, sol_pcg.nz + 1)
    phi_tot_ref = sol_pcg.solve_reference_direct(rho_c_m3=rho_test)
    assert float(np.linalg.norm(phi_tot_pcg - phi_tot_ref) / np.linalg.norm(phi_tot_ref)) < 1.0e-11

    # Verify production grid tip electric field > 1e8 V/m and residual < 1e-11
    sol_fine = AxisymmetricFieldSolver(geom, P3MConfig(nr=125, nz=300, pm_solver="direct_lu"), device="cpu")
    res_fine, _ = sol_fine.solve_laplace()
    assert res_fine < 1.0e-11
    assert sol_fine.tip_electric_field_v_m() > 1.0e8


@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA not available")
def test_poisson_solver_cpu_cuda_parity() -> None:
    """Verify native Warp FP64 PCG & direct LU Laplace + SC fields agree CPU vs CUDA < 1e-11."""
    geom = ElectrosprayGeometry()
    p3m = P3MConfig(nr=50, nz=120, pm_solver="warp_pcg", poisson_tol=1.0e-12)
    sol_cpu = AxisymmetricFieldSolver(geom, p3m, device="cpu")
    sol_gpu = AxisymmetricFieldSolver(geom, p3m, device="cuda")

    res_cpu, _ = sol_cpu.solve_laplace(method="warp_pcg")
    res_gpu, _ = sol_gpu.solve_laplace(method="warp_pcg")
    assert res_cpu < 1.0e-11
    assert res_gpu < 1.0e-11

    f_cpu = sol_cpu.export_fields_numpy()
    f_gpu = sol_gpu.export_fields_numpy()
    assert float(np.linalg.norm(f_gpu["phi_v"] - f_cpu["phi_v"]) / np.linalg.norm(f_cpu["phi_v"])) < 1.0e-11
    assert float(np.linalg.norm(f_gpu["ez_v_m"] - f_cpu["ez_v_m"]) / np.linalg.norm(f_cpu["ez_v_m"])) < 1.0e-11


# ---------------------------------------------------------------------------
# 4. Exact Mass, Charge, Momentum & Energy Conservation in Fragmentation
# ---------------------------------------------------------------------------


def test_emibf4_stoichiometry_exact_mass_conservation() -> None:
    assert math.isclose(MASS_MONOMER_AMU + MASS_NEUTRAL_AMU, MASS_DIMER_AMU, abs_tol=1.0e-12)
    assert math.isclose(MASS_DIMER_AMU + MASS_NEUTRAL_AMU, MASS_TRIMER_AMU, abs_tol=1.0e-12)
    assert math.isclose(MASS_MONOMER_KG + MASS_NEUTRAL_KG, MASS_DIMER_KG, rel_tol=1.0e-15)
    assert math.isclose(MASS_DIMER_KG + MASS_NEUTRAL_KG, MASS_TRIMER_KG, rel_tol=1.0e-15)


@pytest.mark.parametrize("device", _available_devices())
def test_warp_fragmentation_conserves_exact_mass_charge_momentum_energy(device: str) -> None:
    """Launch Warp fragmentation kernel on dimers & trimers and verify < 1e-14 conservation."""
    import warp as wp

    wp.init()
    wp_dev = "cuda:0" if device == "cuda" else "cpu"

    n0 = 200
    cap = 600
    rng = np.random.default_rng(77)

    x_np = np.zeros(cap, dtype=np.float64)
    y_np = np.zeros(cap, dtype=np.float64)
    z_np = np.zeros(cap, dtype=np.float64)
    vx_np = np.zeros(cap, dtype=np.float64)
    vy_np = np.zeros(cap, dtype=np.float64)
    vz_np = np.zeros(cap, dtype=np.float64)
    m_np = np.zeros(cap, dtype=np.float64)
    q_np = np.zeros(cap, dtype=np.float64)
    sp_np = np.zeros(cap, dtype=np.int32)
    bsp_np = np.zeros(cap, dtype=np.int32)
    ff_np = np.zeros(cap, dtype=np.int32)
    fphi_np = np.full(cap, -1.0, dtype=np.float64)
    alive_np = np.zeros(cap, dtype=np.int32)
    emag_np = np.zeros(cap, dtype=np.float64)
    phi_np = np.zeros(cap, dtype=np.float64)

    x_np[:n0] = rng.uniform(-5e-6, 5e-6, size=n0)
    y_np[:n0] = rng.uniform(-5e-6, 5e-6, size=n0)
    z_np[:n0] = rng.uniform(90e-6, 200e-6, size=n0)
    vx_np[:n0] = rng.normal(0.0, 2000.0, size=n0)
    vy_np[:n0] = rng.normal(0.0, 2000.0, size=n0)
    vz_np[:n0] = rng.uniform(12000.0, 28000.0, size=n0)
    # Half dimers, half trimers
    sp_np[:100] = SPECIES_DIMER
    sp_np[100:n0] = SPECIES_TRIMER
    bsp_np[:n0] = sp_np[:n0]
    m_np[:100] = MASS_DIMER_KG
    m_np[100:n0] = MASS_TRIMER_KG
    q_np[:n0] = ELEMENTARY_CHARGE_C
    alive_np[:n0] = 1
    emag_np[:n0] = 5.0e7
    phi_np[:n0] = 750.0

    # Pre-fragmentation totals
    m_before = float(np.sum(m_np[:n0]))
    q_before = float(np.sum(q_np[:n0]))
    p_before = np.array(
        [
            float(np.sum(m_np[:n0] * vx_np[:n0])),
            float(np.sum(m_np[:n0] * vy_np[:n0])),
            float(np.sum(m_np[:n0] * vz_np[:n0])),
        ],
        dtype=np.float64,
    )
    ke_before = float(
        0.5 * np.sum(m_np[:n0] * (vx_np[:n0] ** 2 + vy_np[:n0] ** 2 + vz_np[:n0] ** 2))
    )

    x_wp = wp.array(x_np, dtype=wp.float64, device=wp_dev)
    y_wp = wp.array(y_np, dtype=wp.float64, device=wp_dev)
    z_wp = wp.array(z_np, dtype=wp.float64, device=wp_dev)
    vx_wp = wp.array(vx_np, dtype=wp.float64, device=wp_dev)
    vy_wp = wp.array(vy_np, dtype=wp.float64, device=wp_dev)
    vz_wp = wp.array(vz_np, dtype=wp.float64, device=wp_dev)
    m_wp = wp.array(m_np, dtype=wp.float64, device=wp_dev)
    q_wp = wp.array(q_np, dtype=wp.float64, device=wp_dev)
    sp_wp = wp.array(sp_np, dtype=wp.int32, device=wp_dev)
    bsp_wp = wp.array(bsp_np, dtype=wp.int32, device=wp_dev)
    ff_wp = wp.array(ff_np, dtype=wp.int32, device=wp_dev)
    fphi_wp = wp.array(fphi_np, dtype=wp.float64, device=wp_dev)
    alive_wp = wp.array(alive_np, dtype=wp.int32, device=wp_dev)
    emag_wp = wp.array(emag_np, dtype=wp.float64, device=wp_dev)
    phi_wp = wp.array(phi_np, dtype=wp.float64, device=wp_dev)
    n_live_wp = wp.array(np.array([n0], dtype=np.int32), dtype=wp.int32, device=wp_dev)
    frag_cnt_wp = wp.zeros(1, dtype=wp.int32, device=wp_dev)

    # Large dt so ~50% fragment in one step
    wp.launch(
        _k_fragment_metastable_ions,
        dim=n0,
        inputs=[
            x_wp,
            y_wp,
            z_wp,
            vx_wp,
            vy_wp,
            vz_wp,
            m_wp,
            q_wp,
            sp_wp,
            bsp_wp,
            ff_wp,
            fphi_wp,
            alive_wp,
            emag_wp,
            phi_wp,
            n_live_wp,
            frag_cnt_wp,
            n0,
            cap,
            1.0e-8,
            5.0e7,
            1.0e-4,
            5.0e7,
            1.0e-4,
            2.0e9,
            MASS_MONOMER_KG,
            MASS_DIMER_KG,
            MASS_NEUTRAL_KG,
            2026,
        ],
        device=wp_dev,
    )
    wp.synchronize_device(wp_dev)

    n_frag = int(frag_cnt_wp.numpy()[0])
    n_after = int(n_live_wp.numpy()[0])
    assert n_frag > 40
    assert n_after == n0 + n_frag

    m_a = m_wp.numpy()[:n_after]
    q_a = q_wp.numpy()[:n_after]
    vx_a = vx_wp.numpy()[:n_after]
    vy_a = vy_wp.numpy()[:n_after]
    vz_a = vz_wp.numpy()[:n_after]
    sp_a = sp_wp.numpy()[:n_after]

    assert int(np.count_nonzero(sp_a == SPECIES_NEUTRAL)) == n_frag
    assert float(np.max(np.abs(q_a[sp_a == SPECIES_NEUTRAL]))) == 0.0

    m_after = float(np.sum(m_a))
    q_after = float(np.sum(q_a))
    p_after = np.array(
        [float(np.sum(m_a * vx_a)), float(np.sum(m_a * vy_a)), float(np.sum(m_a * vz_a))],
        dtype=np.float64,
    )
    ke_after = float(0.5 * np.sum(m_a * (vx_a**2 + vy_a**2 + vz_a**2)))

    assert abs(m_after - m_before) / m_before < 1.0e-14
    assert abs(q_after - q_before) / q_before < 1.0e-14
    assert float(np.linalg.norm(p_after - p_before) / np.linalg.norm(p_before)) < 1.0e-14
    assert abs(ke_after - ke_before) / ke_before < 1.0e-14


# ---------------------------------------------------------------------------
# 5. PP Space-Charge Plume Widening & ToF Fragmentation Ramp (CPU + CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _available_devices())
def test_p3m_widens_plume_over_pm_only_and_produces_tof_steps_and_ramp(device: str) -> None:
    """Verify theta_95(P3M) > theta_95(PM-only), ext interception < 1%, and ToF steps + ramp."""
    # Lightweight parameters fast on both CPU (< 8s) and CUDA (< 2s)
    p3m_base = {"nr": 64, "nz": 150, "pm_update_interval": 50, "compact_interval": 100, "pm_solver": "direct_lu"}
    common = {
        "current_na": 1600.0,
        "dt_ps": 16.0,
        "duration_ns": 36.0,
        "steady_start_ns": 20.0,
        "macro_weight": 48.0,
        "device": device,
        "seed": 17,
    }

    sim_p3m = ElectrosprayP3MSimulation(
        ElectrosprayConfig(p3m=P3MConfig(enable_pp=True, **p3m_base), **common)  # type: ignore[arg-type]
    )
    res_p3m = sim_p3m.run()

    sim_pm = ElectrosprayP3MSimulation(
        ElectrosprayConfig(p3m=P3MConfig(enable_pp=False, **p3m_base), **common)  # type: ignore[arg-type]
    )
    res_pm = sim_pm.run()

    sim_nofrag = ElectrosprayP3MSimulation(
        ElectrosprayConfig(
            species=EMIBF4SpeciesConfig(enable_fragmentation=False),
            p3m=P3MConfig(enable_pp=False, **p3m_base),  # type: ignore[arg-type]
            **common,  # type: ignore[arg-type]
        )
    )
    res_nofrag = sim_nofrag.run()

    pr_p3m = res_p3m["propulsion"]
    pr_pm = res_pm["propulsion"]

    # Exact short-range PP Coulomb explosion MUST significantly widen plume over PM-only
    assert pr_p3m["theta_95_deg"] > pr_pm["theta_95_deg"] + 5.0
    assert pr_p3m["theta_95_deg"] > 10.0
    assert pr_p3m["extractor_interception_frac"] < 0.01
    assert 1500.0 <= pr_p3m["isp_s"] <= 3400.0
    assert 0.65 <= pr_p3m["polydispersive_efficiency"] <= 0.96

    # ToF steps and sloped acceleration-zone fragmentation ramp
    tof_frag = res_p3m["tof"]
    tof_nofrag = res_nofrag["tof"]
    assert tof_frag["monomer_step_drop"] > 0.10
    assert tof_frag["dimer_step_drop"] > 0.20
    assert tof_frag["trimer_step_drop"] > 0.05
    # Fragmentation ramp strictly present with fragmentation enabled and ~0 when disabled
    assert tof_frag["frag_ramp_drop"] > 0.06
    assert tof_frag["frag_ramp_drop"] > 5.0 * tof_nofrag["frag_ramp_drop"]
    # Monotonic non-increasing ToF trace from 1.0 to ~0.0
    i_norm = tof_frag["i_norm"]
    assert float(i_norm[0]) == pytest.approx(1.0)
    assert float(i_norm[-1]) < 0.05
    assert bool(np.all(np.diff(i_norm) <= 1.0e-12))


# ---------------------------------------------------------------------------
# 6. Analytical Propulsion Metrics, ToF Helper & Config Validation
# ---------------------------------------------------------------------------


def test_propulsion_metrics_and_tof_analytical_identities() -> None:
    """Collimated pure-monomer beam has eta_p == 1.0 and exact analytical Isp & ToF."""
    v0 = math.sqrt(2.0 * ELEMENTARY_CHARGE_C * 1500.0 / MASS_MONOMER_KG)
    n = 1000
    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)
    vz = np.full(n, v0, dtype=np.float64)
    sp = np.full(n, SPECIES_MONOMER, dtype=np.int32)
    ff = np.zeros(n, dtype=np.int32)

    m = compute_propulsion_metrics(
        vx,
        vy,
        vz,
        sp,
        ff,
        steady_duration_s=1.0e-8,
        macro_weight=1.0,
        v_emit_v=1500.0,
        emitted_steady_count=n,
        extractor_hit_steady_count=0,
        array_emitter_count=480,
    )
    assert math.isclose(m["polydispersive_efficiency"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(m["isp_s"], v0 / STANDARD_GRAVITY_M_S2, rel_tol=1.0e-12)
    assert math.isclose(m["thrust_array_480_un"], 480.0 * m["thrust_single_un"], rel_tol=1.0e-12)
    assert m["theta_95_deg"] == pytest.approx(0.0, abs=1.0e-12)

    tof = compute_synthetic_tof_spectrum(vz, sp, v_emit_v=1500.0, l_tof_m=0.50)
    assert math.isclose(tof["t_monomer_theory_us"], theoretical_tof_us(MASS_MONOMER_AMU), rel_tol=1e-12)
    assert tof["monomer_step_drop"] == pytest.approx(1.0, abs=1.0e-12)
    assert tof["frag_ramp_drop"] == pytest.approx(0.0, abs=1.0e-12)


def test_validation_errors_and_experimental_reference_integrity() -> None:
    with pytest.raises(PIC2DValidationError):
        EMIBF4SpeciesConfig(f_monomer=0.5, f_dimer=0.5, f_trimer=0.5)
    with pytest.raises(PIC2DValidationError):
        ElectrosprayGeometry(z_tip_m=300.0e-6, z_ext_m=230.0e-6)
    with pytest.raises(PIC2DValidationError):
        P3MConfig(ewald_rs_m=10.0e-6, pp_cutoff_m=5.0e-6)

    ref = ILIS_EXPERIMENTAL_REF
    assert ref["operating_point"]["array_emitter_count"] == 480
    assert ref["species_masses_amu"]["monomer_emi_plus"] == MASS_MONOMER_AMU
    assert ref["species_masses_amu"]["dimer_emi_bf4_emi_plus"] == MASS_DIMER_AMU
    assert ref["species_masses_amu"]["trimer_emi_bf4_2_emi_plus"] == MASS_TRIMER_AMU
    assert ref["species_masses_amu"]["neutral_emi_bf4"] == MASS_NEUTRAL_AMU
    assert len(ref["citations"]) >= 5


# ---------------------------------------------------------------------------
# 7. CLI End-to-End JSON / Markdown / Compressed NPZ Snapshot Export
# ---------------------------------------------------------------------------


def test_cli_json_md_npz_export_and_no_pp_ablation(tmp_path: Path) -> None:
    """Verify bench_paper_electrospray.py CLI writes valid JSON, MD, and full NPZ snapshot."""
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import bench_paper_electrospray as cli

    out_json = tmp_path / "e4.json"
    out_md = tmp_path / "e4.md"
    out_npz = tmp_path / "e4_snapshot.npz"

    dev = "cuda" if _warp_cuda_available() else "cpu"
    rc = cli.main(
        [
            "--device",
            dev,
            "--quick",
            "--duration-ns",
            "32.0",
            "--steady-start-ns",
            "18.0",
            "--dt-ps",
            "16.0",
            "--macro-weight",
            "48.0",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--output-snapshot",
            str(out_npz),
            "--quiet",
        ]
    )
    assert rc == 0
    assert out_json.exists()
    assert out_md.exists()
    assert out_npz.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == cli.SCHEMA_VERSION
    assert payload["run"]["enable_pp"] is True
    assert payload["field_verification"]["laplace_rel_residual"] < 1.0e-11
    assert payload["field_verification"]["tip_electric_field_v_m"] > 1.0e8
    assert payload["propulsion"]["theta_95_deg"] > 10.0
    assert payload["tof_summary"]["frag_ramp_drop"] > 0.05

    md_text = out_md.read_text(encoding="utf-8")
    assert "Benchmark E4" in md_text
    assert "Time-of-Flight" in md_text

    with np.load(out_npz) as snap:
        required_keys = {
            "x_um",
            "y_um",
            "z_um",
            "vx",
            "vy",
            "vz",
            "species_id",
            "fragmented_flag",
            "r_um",
            "z_um_grid",
            "phi_v",
            "phi_laplace_v",
            "phi_sc_v",
            "er_v_m",
            "ez_v_m",
            "rho_c_m3",
            "beam_density_m3",
            "t_tof_us",
            "i_norm",
        }
        assert required_keys.issubset(set(snap.files))
        assert snap["x_um"].size > 0
        assert snap["phi_v"].shape == (151, 361)
        assert snap["rho_c_m3"].shape == (151, 361)
        assert snap["beam_density_m3"].shape == (151, 361)
        assert snap["t_tof_us"].shape == snap["i_norm"].shape
        assert bool(np.all(np.isfinite(snap["phi_v"])))
        assert bool(np.all(np.isfinite(snap["x_um"])))

    # Also verify --no-pp ablation flag cleanly records enable_pp=False
    out_nopp = tmp_path / "e4_nopp.json"
    rc2 = cli.main(
        [
            "--device",
            dev,
            "--quick",
            "--no-pp",
            "--duration-ns",
            "32.0",
            "--steady-start-ns",
            "18.0",
            "--dt-ps",
            "16.0",
            "--macro-weight",
            "48.0",
            "--output-json",
            str(out_nopp),
            "--quiet",
        ]
    )
    assert rc2 == 0
    payload_nopp = json.loads(out_nopp.read_text(encoding="utf-8"))
    assert payload_nopp["run"]["enable_pp"] is False
    assert payload["propulsion"]["theta_95_deg"] > payload_nopp["propulsion"]["theta_95_deg"]
