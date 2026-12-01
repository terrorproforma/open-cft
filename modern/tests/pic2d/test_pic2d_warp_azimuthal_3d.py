"""Verification suite for T3.4: GPU Self-Consistent 3D3V Azimuthal Fourier-Mode PIC Engine.

Tests:
1. ``m = 0`` axisymmetric limit matches exact 2D-rz Poisson + Boris push (``< 1e-12``)
   and conserves canonical angular momentum ``P_theta`` (``< 1e-13``), including
   singularity-free orbits near ``r -> 0``.
2. Manufactured 3D modal solution ``phi(r, theta, z) = sum_m A_m f_m(r) cos/sin(m*theta) sin(pi*z/L)``:
   verifies GPU spectral charge deposit (CIC & TSC with register Chebyshev recurrence),
   per-mode cylindrical Poisson solve, exact ``(E_r, E_theta, E_z)`` gather (``< 1e-12``
   analytic parity), exact ``E_theta`` force on test electrons, and 2nd-order Bessel PDE convergence.
3. 3D magnetized ExB rotating spoke / diocotron instability: seeds a small quasineutral
   ``m = 1`` / ``m = 2`` density perturbation in a magnetized cylindrical plasma with radial
   ``E_r`` + axial ``B_z``, verifies self-consistent ``E_theta`` growth, azimuthal rotation
   (``f_spoke``), and emergent first-principles ``alpha_eff > 0`` with ZERO prescribed alpha.
4. CUDA graph capture + GPU vs CPU parity (``< 1e-12``) across direct SuperLU, eager GPU PCG,
   and CUDA-graph-captured GPU PCG, plus optional MCC scattering, dielectric wall charging,
   and graph-safe ``DarwinEMCoupler`` magnetic field updates.
"""

from __future__ import annotations

from math import isfinite, pi
import time

import numpy as np
import pytest
from scipy.special import jn_zeros, jv
import warp as wp

from cft_revival.pic2d import kernels
from cft_revival.pic2d.em_3d_bridge import DarwinEMCoupler
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
    ParticleArrays,
    PoissonConfig2D,
    electron_species,
    xenon_ion_species,
)
from cft_revival.pic2d.poisson import Poisson2D, electric_field_nodes
from cft_revival.pic2d.warp_azimuthal_3d import (
    WarpAzimuthal3DConfig,
    WarpAzimuthal3DEngine,
    canonical_angular_momentum,
)

wp.init()
HAS_CUDA = bool(wp.is_cuda_available())
TEST_DEVICE = "cuda:0" if HAS_CUDA else "cpu"

STRAIGHT_GEOM = ChannelGeometry(2.0e-3, 0.0, 8.0e-3, 8.0e-3, 2.0e-3)


def _rel_err(a: np.ndarray, b: np.ndarray, floor: float = 1.0e-30) -> float:
    scale = max(float(np.max(np.abs(b))), floor)
    return float(np.max(np.abs(a - b))) / scale


# ---------------------------------------------------------------------------
# Test 1: m = 0 Axisymmetric Limit & Canonical Angular Momentum Conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_mode", [0, 3])
def test_1_m0_axisymmetric_limit_matches_2d_rz_and_conserves_p_theta(max_mode: int) -> None:
    """Verify exact <1e-12 parity with 2D-rz Poisson + Boris push and <1e-13 P_theta conservation."""

    grid = Grid2D(STRAIGHT_GEOM, 8, 16)
    masks = build_mesh_masks(grid)
    potentials = BoundaryPotentials(anode_v=200.0, exit_v=20.0)
    dt_s = 1.0e-12
    macro_weight = 1.0e5

    # Uniform axial magnetic field B_z (axisymmetric)
    b_r = np.zeros(grid.node_shape, dtype=np.float64)
    b_z = np.full(grid.node_shape, 0.04, dtype=np.float64)

    # Construct strictly axisymmetric particle distribution: for each (r, z, vr, vt, vz),
    # place N_ring = 12 identical particles uniformly around theta in [0, 2*pi) so all
    # m = 1..3 Fourier charge projections vanish identically.
    rng = np.random.default_rng(101)
    n_base = 24
    n_ring = 12
    r_base = rng.uniform(0.25 * grid.dr_m, STRAIGHT_GEOM.bore_radius_m - 0.5 * grid.dr_m, size=n_base)
    z_base = rng.uniform(2.0 * grid.dz_m, STRAIGHT_GEOM.z_max_m - 2.0 * grid.dz_m, size=n_base)
    vr_e_base = rng.normal(0.0, 1.5e5, size=n_base)
    vt_e_base = rng.normal(2.5e5, 1.0e5, size=n_base)
    vz_e_base = rng.normal(0.5e5, 1.0e5, size=n_base)
    vr_i_base = rng.normal(0.0, 2.0e3, size=n_base)
    vt_i_base = rng.normal(1.0e3, 1.0e3, size=n_base)
    vz_i_base = rng.normal(3.0e3, 1.0e3, size=n_base)

    th_ring = np.linspace(0.0, 2.0 * pi, n_ring, endpoint=False)
    e_r = np.repeat(r_base, n_ring)
    e_z = np.repeat(z_base, n_ring)
    e_th = np.tile(th_ring, n_base)
    e_vr = np.repeat(vr_e_base, n_ring)
    e_vt = np.repeat(vt_e_base, n_ring)
    e_vz = np.repeat(vz_e_base, n_ring)

    # Offset ion radii slightly from electrons so both axisymmetric E_r and E_z are strongly non-zero
    r_i_base = np.clip(r_base * 0.85, 0.2 * grid.dr_m, STRAIGHT_GEOM.bore_radius_m - 0.5 * grid.dr_m)
    i_r = np.repeat(r_i_base, n_ring)
    i_z = e_z.copy()
    i_th = e_th.copy()
    i_vr = np.repeat(vr_i_base, n_ring)
    i_vt = np.repeat(vt_i_base, n_ring)
    i_vz = np.repeat(vz_i_base, n_ring)

    cfg = WarpAzimuthal3DConfig(
        max_mode=max_mode,
        sector_fraction=1.0,
        shape_order=1,
        field_gather="nodal",
        poisson_solver="gpu_pcg",
        poisson_relative_tolerance=1.0e-13,
        dt_s=dt_s,
        macro_weight=macro_weight,
        ion_subcycle=1,
        relativistic=True,
        boundary_mode="reflecting",
    )
    engine = WarpAzimuthal3DEngine(
        masks,
        cfg,
        potentials=potentials,
        b_r_t=b_r,
        b_z_t=b_z,
        device=TEST_DEVICE,
    )
    engine.load_particles(
        e_r, e_th, e_z, e_vr, e_vt, e_vz,
        i_r=i_r, i_theta=i_th, i_z=i_z, i_vr=i_vr, i_vt=i_vt, i_vz=i_vz,
    )

    # Exact 2D-rz reference loop
    poisson_2d = Poisson2D(masks, PoissonConfig2D(method="direct", relative_tolerance=1.0e-14))
    e_sp = electron_species(macro_weight)
    i_sp = xenon_ion_species(macro_weight)
    ref_e = ParticleArrays(e_r.copy(), e_z.copy(), e_vr.copy(), e_vt.copy(), e_vz.copy())
    ref_i = ParticleArrays(i_r.copy(), i_z.copy(), i_vr.copy(), i_vt.copy(), i_vz.copy())

    n_steps = 8
    for _ in range(n_steps):
        res_3d = engine.step(compute_diagnostics=True)

        q_e_2d = kernels.deposit_node_charge(masks, e_sp, ref_e, fixed_point=False)
        q_i_2d = kernels.deposit_node_charge(masks, i_sp, ref_i, fixed_point=False)
        src_2d = (q_e_2d + q_i_2d) * masks.charge_to_source
        p2d = poisson_2d.solve(src_2d, potentials)
        er_2d, ez_2d = electric_field_nodes(masks, p2d.phi_v)

        # Field parity (< 1e-12) and exact zero m >= 1 / E_theta
        scale_e = max(float(np.max(np.abs(er_2d))), float(np.max(np.abs(ez_2d))), 1.0)
        assert _rel_err(res_3d.phi_cos[0], p2d.phi_v) < 1.0e-12
        assert float(np.max(np.abs(res_3d.e_r_cos[0] - er_2d))) / scale_e < 1.0e-12
        assert float(np.max(np.abs(res_3d.e_z_cos[0] - ez_2d))) / scale_e < 1.0e-12
        assert res_3d.diagnostics is not None
        assert res_3d.diagnostics.e_theta_rms_v_per_m < 1.0e-10
        assert res_3d.diagnostics.alpha_eff_mean < 1.0e-12
        if max_mode >= 1:
            assert float(np.max(res_3d.diagnostics.mode_energies_j[1:])) < 1.0e-24 * max(
                float(res_3d.diagnostics.mode_energies_j[0]), 1.0e-30
            )

        # Push 2D reference particles identically
        for sp, part in ((e_sp, ref_e), (i_sp, ref_i)):
            er_p = kernels.gather_nodes(grid, er_2d, part.r_m, part.z_m)
            ez_p = kernels.gather_nodes(grid, ez_2d, part.r_m, part.z_m)
            br_p = kernels.gather_nodes(grid, b_r, part.r_m, part.z_m)
            bz_p = kernels.gather_nodes(grid, b_z, part.r_m, part.z_m)
            vr_p, vt_p, vz_p = kernels.boris_push(
                part.vr_m_per_s, part.vt_m_per_s, part.vz_m_per_s,
                er_p, ez_p, br_p, bz_p, sp.charge_c, sp.mass_kg, dt_s,
            )
            r_n, z_n, vr_n, vt_n, _, _ = kernels.advance_positions(
                part.r_m, part.z_m, vr_p, vt_p, vz_p, dt_s
            )
            part.r_m[:] = r_n
            part.z_m[:] = z_n
            part.vr_m_per_s[:] = vr_n
            part.vt_m_per_s[:] = vt_n
            part.vz_m_per_s[:] = vz_p

    # Final particle phase-space parity against 2D-rz (< 1e-12)
    e_3d = engine.get_particles("electrons")
    i_3d = engine.get_particles("ions")
    assert _rel_err(e_3d["r"], ref_e.r_m) < 1.0e-12
    assert _rel_err(e_3d["z"], ref_e.z_m) < 1.0e-12
    assert _rel_err(e_3d["vr"], ref_e.vr_m_per_s) < 1.0e-12
    assert _rel_err(e_3d["vt"], ref_e.vt_m_per_s) < 1.0e-12
    assert _rel_err(e_3d["vz"], ref_e.vz_m_per_s) < 1.0e-12
    assert _rel_err(i_3d["r"], ref_i.r_m) < 1.0e-12
    assert _rel_err(i_3d["z"], ref_i.z_m) < 1.0e-12


def test_1b_canonical_angular_momentum_conservation_and_axis_regularity() -> None:
    """Verify P_theta = gamma*m*r*v_theta + q*psi conservation to < 1e-13 over 150 steps (incl. r -> 0)."""

    grid = Grid2D(STRAIGHT_GEOM, 8, 16)
    masks = build_mesh_masks(grid)
    bz_val = 0.05
    b_r = np.zeros(grid.node_shape, dtype=np.float64)
    b_z = np.full(grid.node_shape, bz_val, dtype=np.float64)
    dt_s = 1.0e-12

    # Part A: Pure uniform B_z (relativistic Boris, exact E_theta = 0 via m=0) including an orbit passing near r -> 0
    cfg_rel = WarpAzimuthal3DConfig(
        max_mode=0,
        poisson_solver="gpu_pcg",
        dt_s=dt_s,
        macro_weight=1.0e-6,  # negligible test-particle self-field
        relativistic=True,
        boundary_mode="reflecting",
    )
    eng_rel = WarpAzimuthal3DEngine(
        masks, cfg_rel, potentials=BoundaryPotentials(0.0, 0.0), b_r_t=b_r, b_z_t=b_z, device=TEST_DEVICE
    )

    # 4 test electrons: cyclotron orbits at various radii plus an axis-crossing orbit (r0 < r_L)
    r0 = np.array([1.0e-3, 0.6e-3, 1.3e-3, 0.04e-3], dtype=np.float64)
    th0 = np.array([0.2, 1.7, 4.1, 0.9], dtype=np.float64)
    z0 = np.full(4, 4.0e-3, dtype=np.float64)
    vr0 = np.array([2.0e5, -1.5e5, 1.0e5, -4.0e5], dtype=np.float64)
    vt0 = np.array([3.5e5, -2.5e5, 4.5e5, 0.0], dtype=np.float64)
    vz0 = np.array([1.0e5, -0.5e5, 0.2e5, 0.0], dtype=np.float64)

    eng_rel.load_particles(r0, th0, z0, vr0, vt0, vz0)

    # Take 1 step to establish staggered leapfrog state (r^{n+1}, v^{n+1/2})
    eng_rel.step(compute_diagnostics=False)
    p_init = eng_rel.get_particles("electrons")
    p_theta_0 = canonical_angular_momentum(
        p_init["r"], p_init["vt"], bz_val, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG,
        vr_m_per_s=p_init["vr"], vz_m_per_s=p_init["vz"], dt_s=dt_s, relativistic=True,
    )

    max_rel_drift_rel = 0.0
    min_r_seen = float(np.min(p_init["r"]))
    for _ in range(150):
        eng_rel.step(compute_diagnostics=False)
        ps = eng_rel.get_particles("electrons")
        min_r_seen = min(min_r_seen, float(np.min(ps["r"])))
        assert np.isfinite(ps["r"]).all() and np.isfinite(ps["theta"]).all()
        assert np.isfinite(ps["vr"]).all() and np.isfinite(ps["vt"]).all()
        p_th = canonical_angular_momentum(
            ps["r"], ps["vt"], bz_val, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG,
            vr_m_per_s=ps["vr"], vz_m_per_s=ps["vz"], dt_s=dt_s, relativistic=True,
        )
        drift = float(np.max(np.abs(p_th - p_theta_0) / np.maximum(np.abs(p_theta_0), 1.0e-30)))
        max_rel_drift_rel = max(max_rel_drift_rel, drift)

    assert max_rel_drift_rel < 1.0e-13, f"relativistic P_theta drift={max_rel_drift_rel:.3e}"
    assert min_r_seen < 0.05e-3  # Confirmed near-axis crossing remained finite & conservative

    # Part B: Non-relativistic Boris with strong axisymmetric radial E_r(r) AND uniform B_z != 0
    # Radial parabolic potential phi(r) = V0 * (1 - (r/R)^2) on Dirichlet boundaries -> strong E_r(r)
    dirichlet = masks.dirichlet_node.copy()
    dirichlet[-1, :] = True
    rr, _ = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    phi_bc_cos = np.zeros((1, *grid.node_shape), dtype=np.float64)
    phi_bc_sin = np.zeros((1, *grid.node_shape), dtype=np.float64)
    phi_bc_cos[0] = 50.0 * (1.0 - (rr / STRAIGHT_GEOM.bore_radius_m) ** 2)

    cfg_nr = WarpAzimuthal3DConfig(
        max_mode=0,
        poisson_solver="gpu_pcg",
        dt_s=dt_s,
        macro_weight=1.0e-6,
        relativistic=False,
        boundary_mode="reflecting",
    )
    eng_nr = WarpAzimuthal3DEngine(
        masks,
        cfg_nr,
        boundary_phi_cos=phi_bc_cos,
        boundary_phi_sin=phi_bc_sin,
        dirichlet_mask=dirichlet,
        b_r_t=b_r,
        b_z_t=b_z,
        device=TEST_DEVICE,
    )
    eng_nr.load_particles(r0[:3], th0[:3], z0[:3], vr0[:3], vt0[:3], vz0[:3])
    eng_nr.step(compute_diagnostics=False)
    p0_nr = eng_nr.get_particles("electrons")
    p_th_nr_0 = canonical_angular_momentum(
        p0_nr["r"], p0_nr["vt"], bz_val, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG,
        vr_m_per_s=p0_nr["vr"], dt_s=dt_s, relativistic=False,
    )
    max_rel_drift_nr = 0.0
    for _ in range(100):
        eng_nr.step(compute_diagnostics=False)
        ps = eng_nr.get_particles("electrons")
        p_th = canonical_angular_momentum(
            ps["r"], ps["vt"], bz_val, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG,
            vr_m_per_s=ps["vr"], dt_s=dt_s, relativistic=False,
        )
        drift = float(np.max(np.abs(p_th - p_th_nr_0) / np.maximum(np.abs(p_th_nr_0), 1.0e-30)))
        max_rel_drift_nr = max(max_rel_drift_nr, drift)

    assert max_rel_drift_nr < 1.0e-13, f"ExB radial-Er P_theta drift={max_rel_drift_nr:.3e}"


# ---------------------------------------------------------------------------
# Test 2: Manufactured 3D Modal Solution (Deposit + Poisson + Gather + Force)
# ---------------------------------------------------------------------------


def test_2_manufactured_3d_modal_solution_and_exact_e_theta_force() -> None:
    """Verify <1e-12 parity on manufactured 3D Bessel/harmonic modes, GPU spectral deposit,
    (E_r, E_theta, E_z) gather, exact E_theta force on test electrons, and 2nd-order PDE convergence."""

    grid = Grid2D(STRAIGHT_GEOM, 12, 24)
    masks = build_mesh_masks(grid)
    dirichlet = masks.dirichlet_node.copy()
    dirichlet[-1, :] = True

    max_mode = 3
    r_max = STRAIGHT_GEOM.bore_radius_m
    length = STRAIGHT_GEOM.length_m
    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    sin_z = np.sin(pi * (zz - STRAIGHT_GEOM.z_min_m) / length)

    # Manufactured multi-mode potential:
    # phi(r, theta, z) = sum_{m=0}^3 [A_m J_m(alpha_{m,1} r / R) cos(m*theta) + B_m (r/R)^m sin(m*theta)] sin(pi*z/L)
    amps_c = [15.0, 8.0, 5.0, 3.0]
    amps_s = [0.0, -4.5, 2.5, -1.5]
    phi_exact_c = np.zeros((max_mode + 1, *grid.node_shape), dtype=np.float64)
    phi_exact_s = np.zeros((max_mode + 1, *grid.node_shape), dtype=np.float64)
    for m in range(max_mode + 1):
        alpha_m1 = float(jn_zeros(m, 1)[0])
        phi_exact_c[m] = amps_c[m] * jv(m, alpha_m1 * rr / r_max) * sin_z
        if m >= 1:
            phi_exact_s[m] = amps_s[m] * ((rr / r_max) ** m) * sin_z
            phi_exact_c[m, 0, :] = 0.0
            phi_exact_s[m, 0, :] = 0.0

    # Build engine on GPU/CPU with gpu_pcg and direct solvers
    cfg_pcg = WarpAzimuthal3DConfig(
        max_mode=max_mode,
        poisson_solver="gpu_pcg",
        poisson_relative_tolerance=1.0e-13,
        pcg_max_iters=350,
        dt_s=1.0e-12,
        macro_weight=1.0e-9,  # test-particle regime
        relativistic=False,
        boundary_mode="reflecting",
    )
    eng = WarpAzimuthal3DEngine(
        masks,
        cfg_pcg,
        boundary_phi_cos=phi_exact_c,
        boundary_phi_sin=phi_exact_s,
        dirichlet_mask=dirichlet,
        device=TEST_DEVICE,
    )

    # Exact discrete manufactured charge density rho = (A_m phi_exact) / V_geom
    rho_mms_c = np.zeros_like(phi_exact_c)
    rho_mms_s = np.zeros_like(phi_exact_s)
    geom_v = masks.geometric_volume_m3
    for m in range(max_mode + 1):
        rho_mms_c[m] = np.where(masks.plasma_node, eng.poisson_3d.apply_mode_operator(m, phi_exact_c[m]) / geom_v, 0.0)
        if m >= 1:
            rho_mms_s[m] = np.where(masks.plasma_node, eng.poisson_3d.apply_mode_operator(m, phi_exact_s[m]) / geom_v, 0.0)

    # 1. Solve manufactured 3D modal Poisson on GPU -> verify < 1e-12 parity with exact phi_m
    phi_c, phi_s, er_c, er_s, et_c, et_s, ez_c, ez_s, max_res = eng.solve_modal_poisson(rho_mms_c, rho_mms_s)
    assert _rel_err(phi_c, phi_exact_c) < 1.0e-12
    assert _rel_err(phi_s, phi_exact_s) < 1.0e-12
    # Exact r = 0 axis regularity for m >= 1
    assert float(np.max(np.abs(phi_c[1:, 0, :]))) == 0.0
    assert float(np.max(np.abs(phi_s[1:, 0, :]))) == 0.0

    # Compare modal electric fields against AzimuthalPoisson3D direct oracle (< 1e-12)
    ref_direct = eng.poisson_3d.solve_modal_coefficients(
        rho_mms_c, rho_mms_s, boundary_phi_cos=phi_exact_c, boundary_phi_sin=phi_exact_s
    )
    assert _rel_err(er_c, ref_direct.e_r_cos) < 1.0e-12
    assert _rel_err(er_s, ref_direct.e_r_sin) < 1.0e-12
    assert _rel_err(et_c, ref_direct.e_theta_cos) < 1.0e-12
    assert _rel_err(et_s, ref_direct.e_theta_sin) < 1.0e-12
    assert _rel_err(ez_c, ref_direct.e_z_cos) < 1.0e-12
    assert _rel_err(ez_s, ref_direct.e_z_sin) < 1.0e-12

    # 2. Verify GPU spectral gather (E_r, E_theta, E_z) at nodal & off-node test points (< 1e-12)
    # Test at interior grid nodes (i >= 1) and arbitrary angles theta_q:
    # at grid nodes, CIC interpolation reproduces nodal phi_m, E_r_m, E_z_m identically!
    rng = np.random.default_rng(202)
    n_q = 64
    qi = rng.integers(1, grid.radial_cells, size=n_q)
    qj = rng.integers(1, grid.axial_cells, size=n_q)
    r_q = grid.r_m[qi]
    z_q = grid.z_m[qj]
    th_q = rng.uniform(0.0, 2.0 * pi, size=n_q)

    er_g, et_g, ez_g = eng.gather_electric_field(r_q, th_q, z_q)

    # Exact analytic modal evaluation at (r_q, th_q, z_q)
    er_ref = er_c[0, qi, qj].copy()
    ez_ref = ez_c[0, qi, qj].copy()
    et_ref = np.zeros(n_q, dtype=np.float64)
    for m in range(1, max_mode + 1):
        cm = np.cos(m * th_q)
        sm = np.sin(m * th_q)
        er_ref += er_c[m, qi, qj] * cm + er_s[m, qi, qj] * sm
        ez_ref += ez_c[m, qi, qj] * cm + ez_s[m, qi, qj] * sm
        et_ref += (m / r_q) * (phi_exact_c[m, qi, qj] * sm - phi_exact_s[m, qi, qj] * cm)

    assert _rel_err(er_g, er_ref) < 1.0e-12
    assert _rel_err(et_g, et_ref) < 1.0e-12
    assert _rel_err(ez_g, ez_ref) < 1.0e-12

    # Also check exact dipole m = 1 E_theta all the way to r = 0!
    phi_dip_c = np.zeros_like(phi_exact_c)
    phi_dip_s = np.zeros_like(phi_exact_s)
    phi_dip_c[1] = 12.0 * (rr / r_max) * sin_z
    phi_dip_s[1] = -7.0 * (rr / r_max) * sin_z
    r_axis_q = np.array([0.0, 1.0e-9, 0.35 * grid.dr_m, 0.9 * grid.dr_m], dtype=np.float64)
    th_axis_q = np.array([0.4, 1.1, 2.3, 5.2], dtype=np.float64)
    z_axis_q = np.full(4, grid.z_m[grid.axial_cells // 2], dtype=np.float64)
    _, et_axis_g, _ = eng.gather_electric_field(
        r_axis_q, th_axis_q, z_axis_q, phi_cos=phi_dip_c, phi_sin=phi_dip_s
    )
    sin_z_mid = float(np.sin(pi * (z_axis_q[0] - STRAIGHT_GEOM.z_min_m) / length))
    et_axis_exact = (1.0 / r_max) * sin_z_mid * (12.0 * np.sin(th_axis_q) - (-7.0) * np.cos(th_axis_q))
    assert _rel_err(et_axis_g, et_axis_exact) < 1.0e-12

    # 3. Verify exact E_theta Lorentz force on test electrons (B = 0, single push step)
    # Restore manufactured modal potential, place test electrons at rest at (r_q, th_q, z_q)
    eng.solve_modal_poisson(rho_mms_c, rho_mms_s)
    zeros_q = np.zeros(n_q, dtype=np.float64)
    eng.load_particles(r_q, th_q, z_q, zeros_q, zeros_q, zeros_q)
    # Push particles directly in the solved manufactured field (using _launch_push with fixed field)
    eng._launch_push(push_ions=False)
    pushed = eng.get_particles("electrons")
    # For a particle starting at rest (vr0 = vt0 = 0), after 1 step:
    # vr_p = (q/m) E_r dt, vt_p = (q/m) E_theta dt; then Cartesian rotation by alpha = atan2(vt_p dt, r0 + vr_p dt)
    qm = -ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG
    dt = cfg_pcg.dt_s
    vr_p_exp = qm * er_ref * dt
    vt_p_exp = qm * et_ref * dt
    vz_p_exp = qm * ez_ref * dt
    x_exp = r_q + vr_p_exp * dt
    y_exp = vt_p_exp * dt
    r_exp = np.hypot(x_exp, y_exp)
    cos_a = x_exp / r_exp
    sin_a = y_exp / r_exp
    vt_new_exp = -vr_p_exp * sin_a + vt_p_exp * cos_a
    vr_new_exp = vr_p_exp * cos_a + vt_p_exp * sin_a
    assert _rel_err(pushed["vt"], vt_new_exp) < 1.0e-12
    assert _rel_err(pushed["vr"], vr_new_exp) < 1.0e-12
    assert _rel_err(pushed["vz"], vz_p_exp) < 1.0e-12
    # Confirm significant azimuthal acceleration occurred from E_theta
    assert float(np.max(np.abs(pushed["vt"]))) > 1.0e3

    # 4. Verify GPU spectral charge deposition (CIC and TSC) via Chebyshev recurrence (< 1e-12)
    for shape_order in (1, 2):
        cfg_dep = WarpAzimuthal3DConfig(max_mode=4, shape_order=shape_order, poisson_solver="direct")
        eng_dep = WarpAzimuthal3DEngine(masks, cfg_dep, device=TEST_DEVICE)
        # Place N_th = 32 equally spaced particles on one interior (r_i, z_j) ring with exact multi-mode weights
        n_th = 32
        i0, j0 = 5, 10
        th_ring = np.linspace(0.0, 2.0 * pi, n_th, endpoint=False)
        a_true = np.array([1.0, 0.35, -0.22, 0.14, -0.09], dtype=np.float64)
        b_true = np.array([0.0, -0.18, 0.27, -0.11, 0.06], dtype=np.float64)
        w_ring = np.full(n_th, a_true[0], dtype=np.float64)
        for m in range(1, 5):
            w_ring += a_true[m] * np.cos(m * th_ring) + b_true[m] * np.sin(m * th_ring)
        eng_dep.load_particles(
            np.full(n_th, grid.r_m[i0]),
            th_ring,
            np.full(n_th, grid.z_m[j0]),
            np.zeros(n_th),
            np.zeros(n_th),
            np.zeros(n_th),
            e_w=w_ring,
        )
        rho_c_dep, rho_s_dep, _, _ = eng_dep.deposit_modal_charge()
        # Total deposited charge per mode across the whole grid must equal exact Fourier coefficients!
        q_tot_0 = float(np.sum(rho_c_dep[0] * masks.shape_volume_m3))
        q_expected_0 = float(n_th * (-ELEMENTARY_CHARGE_C * cfg_dep.macro_weight) * a_true[0])
        assert abs(q_tot_0 - q_expected_0) / abs(q_expected_0) < 1.0e-12
        for m in range(1, 5):
            q_c_m = float(np.sum(rho_c_dep[m] * masks.shape_volume_m3))
            q_s_m = float(np.sum(rho_s_dep[m] * masks.shape_volume_m3))
            q_c_exp = float(n_th * (-ELEMENTARY_CHARGE_C * cfg_dep.macro_weight) * a_true[m])
            q_s_exp = float(n_th * (-ELEMENTARY_CHARGE_C * cfg_dep.macro_weight) * b_true[m])
            assert abs(q_c_m - q_c_exp) / abs(q_expected_0) < 1.0e-12
            assert abs(q_s_m - q_s_exp) / abs(q_expected_0) < 1.0e-12

    # 5. Verify 2nd-order continuous PDE convergence for Bessel eigenmode J_2(alpha_{2,1} r/R) cos(2*th) sin(pi*z/L)
    alpha_21 = float(jn_zeros(2, 1)[0])
    k_r = alpha_21 / r_max
    k_z = pi / length
    errs = []
    for nr in (8, 16, 32):
        g_conv = Grid2D(STRAIGHT_GEOM, nr, 2 * nr)
        m_conv = build_mesh_masks(g_conv)
        d_conv = m_conv.dirichlet_node.copy()
        d_conv[-1, :] = True
        rr_c, zz_c = np.meshgrid(g_conv.r_m, g_conv.z_m, indexing="ij")
        phi_c_ex = np.zeros((3, *g_conv.node_shape), dtype=np.float64)
        phi_s_ex = np.zeros((3, *g_conv.node_shape), dtype=np.float64)
        phi_c_ex[2] = jv(2, k_r * rr_c) * np.sin(k_z * (zz_c - STRAIGHT_GEOM.z_min_m))
        rho_c_ex = EPSILON_0_F_PER_M * (k_r**2 + k_z**2) * phi_c_ex
        eng_c = WarpAzimuthal3DEngine(
            m_conv,
            WarpAzimuthal3DConfig(max_mode=2, poisson_solver="direct"),
            boundary_phi_cos=phi_c_ex,
            boundary_phi_sin=phi_s_ex,
            dirichlet_mask=d_conv,
            device=TEST_DEVICE,
        )
        phi_c_sol, _, _, _, _, _, _, _, _ = eng_c.solve_modal_poisson(rho_c_ex, phi_s_ex)
        errs.append(float(np.max(np.abs(phi_c_sol[2] - phi_c_ex[2]))))
    orders = [float(np.log2(errs[k] / errs[k + 1])) for k in range(len(errs) - 1)]
    assert all(o > 1.9 for o in orders), f"Bessel m=2 convergence orders={orders} errs={errs}"


# ---------------------------------------------------------------------------
# Test 3: 3D Magnetized ExB Rotating Spoke / Diocotron Instability & Emergent alpha_eff
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_mode", [1, 2])
def test_3_magnetized_exb_spoke_instability_and_emergent_alpha_eff(seed_mode: int) -> None:
    """Seed a small quasineutral m=1 or m=2 perturbation in a magnetized cylindrical plasma
    with radial E_r + axial B_z, verify self-consistent E_theta growth, azimuthal rotation,
    and emergent first-principles alpha_eff > 0 with ZERO prescribed alpha."""

    grid = Grid2D(STRAIGHT_GEOM, 10, 12)
    masks = build_mesh_masks(grid)
    dirichlet = masks.dirichlet_node.copy()
    dirichlet[-1, :] = True  # outer conducting cylinder at 0 V

    r_max = STRAIGHT_GEOM.bore_radius_m
    rr, _ = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    max_mode = 3

    # Axisymmetric radial potential profile phi_0(r) = V0 * (1 - (r/R)^2) on boundaries -> radial E_r > 0
    phi_bc_cos = np.zeros((max_mode + 1, *grid.node_shape), dtype=np.float64)
    phi_bc_sin = np.zeros((max_mode + 1, *grid.node_shape), dtype=np.float64)
    phi_bc_cos[0] = 60.0 * (1.0 - (rr / r_max) ** 2)

    b_r = np.zeros(grid.node_shape, dtype=np.float64)
    b_z = np.full(grid.node_shape, 0.05, dtype=np.float64)

    cfg = WarpAzimuthal3DConfig(
        max_mode=max_mode,
        sector_fraction=1.0,
        shape_order=1,
        field_gather="nodal",
        poisson_solver="gpu_pcg",
        poisson_relative_tolerance=1.0e-12,
        dt_s=1.0e-11,
        macro_weight=5.0e5,
        ion_subcycle=1,
        relativistic=True,
        boundary_mode="reflecting",
    )
    engine = WarpAzimuthal3DEngine(
        masks,
        cfg,
        boundary_phi_cos=phi_bc_cos,
        boundary_phi_sin=phi_bc_sin,
        dirichlet_mask=dirichlet,
        b_r_t=b_r,
        b_z_t=b_z,
        device=TEST_DEVICE,
    )

    # Seed magnetized electrons + heavy Xenon ions on concentric cylindrical shells with a small 5%
    # quasineutral azimuthal density perturbation in mode `seed_mode`:
    # At t = 0: n_e == n_i everywhere -> net charge rho_m == 0 -> E_theta == 0, alpha_eff == 0!
    # Under radial E_r + axial B_z, electrons ExB drift azimuthally while heavy ions lag ->
    # charge separation drives growing self-consistent E_theta, spoke rotation, and emergent alpha_eff > 0!
    r_vals = np.linspace(0.25 * r_max, 0.75 * r_max, 5)
    z_vals = np.linspace(2.0 * grid.dz_m, STRAIGHT_GEOM.z_max_m - 2.0 * grid.dz_m, 6)
    th_vals = np.linspace(0.0, 2.0 * pi, 24, endpoint=False)
    rg, zg, tg = np.meshgrid(r_vals, z_vals, th_vals, indexing="ij")
    r_p = rg.ravel()
    z_p = zg.ravel()
    th_p = tg.ravel()
    n_p = r_p.size

    w_pert = 1.0 + 0.05 * np.cos(seed_mode * th_p)
    zeros = np.zeros(n_p, dtype=np.float64)
    # Give electrons initial azimuthal ExB drift close to equilibrium (-E_r / B_z)
    er_est = 2.0 * 60.0 * r_p / (r_max**2)
    vt_e0 = -er_est / 0.05

    engine.load_particles(
        r_p, th_p, z_p, zeros, vt_e0, zeros, e_w=w_pert,
        i_r=r_p, i_theta=th_p, i_z=z_p, i_vr=zeros, i_vt=zeros, i_vz=zeros, i_w=w_pert,
    )

    results = engine.run(35, diagnostics_every=1)
    d0 = results[0].diagnostics
    d_end = results[-1].diagnostics
    assert d0 is not None and d_end is not None

    # Step 1 (initial quasineutral state): E_theta ~ 0 and alpha_eff ~ 0
    assert d0.e_theta_rms_v_per_m < 1.0e-8
    assert d0.alpha_eff_mean < 1.0e-10

    # Self-consistent E_theta grows strongly across the ExB evolution
    et_series = np.array([r.diagnostics.e_theta_rms_v_per_m for r in results if r.diagnostics is not None])
    alpha_series = np.array([r.diagnostics.alpha_eff_mean for r in results if r.diagnostics is not None])
    w_seed_series = np.array([r.diagnostics.mode_energies_j[seed_mode] for r in results if r.diagnostics is not None])

    peak_et_rms = float(np.max(et_series))
    peak_alpha = float(np.max(alpha_series))
    assert peak_et_rms > 50.0, f"seed_mode={seed_mode} peak E_theta_rms={peak_et_rms:.3e}"
    assert float(np.max(w_seed_series)) > 1.0e-14
    assert float(np.max(w_seed_series)) > 1.0e10 * max(float(w_seed_series[0]), 1.0e-45)
    assert d_end.dominant_spoke_mode == seed_mode

    # Azimuthal spoke rotation & drift verified (non-zero spoke frequency and electron theta displacement)
    assert abs(d_end.spoke_freq_hz) > 1.0e5, f"spoke_freq_hz={d_end.spoke_freq_hz:.3e}"
    e_fin = engine.get_particles("electrons")
    dtheta = np.abs(np.arctan2(np.sin(e_fin["theta"] - th_p), np.cos(e_fin["theta"] - th_p)))
    assert float(np.mean(dtheta)) > 1.0e-2

    # Emergent first-principles effective cross-field mobility / Bohm parameter alpha_eff > 0 (ZERO prescribed alpha!)
    assert peak_alpha > 1.0e-4, f"seed_mode={seed_mode} peak alpha_eff={peak_alpha:.3e}"
    assert d_end.alpha_eff_mean > 0.0
    assert isfinite(d_end.hall_param_eff) and d_end.hall_param_eff > 0.0


# ---------------------------------------------------------------------------
# Test 4: CUDA Graph Capture + GPU vs CPU Parity (< 1e-12) + MCC / Wall / Darwin Bridge
# ---------------------------------------------------------------------------


def test_4_cuda_graph_capture_and_gpu_vs_cpu_parity() -> None:
    """Verify <1e-12 parity between CPU direct, CPU PCG, GPU eager PCG, and CUDA-graph-captured GPU PCG."""

    grid = Grid2D(STRAIGHT_GEOM, 8, 16)
    masks = build_mesh_masks(grid)
    potentials = BoundaryPotentials(anode_v=180.0, exit_v=10.0)
    b_r = np.zeros(grid.node_shape, dtype=np.float64)
    b_z = np.full(grid.node_shape, 0.035, dtype=np.float64)

    rng = np.random.default_rng(404)
    n_p = 320
    e_r = rng.uniform(0.2 * grid.dr_m, STRAIGHT_GEOM.bore_radius_m - 0.5 * grid.dr_m, size=n_p)
    e_th = rng.uniform(0.0, 2.0 * pi, size=n_p)
    e_z = rng.uniform(2.0 * grid.dz_m, STRAIGHT_GEOM.z_max_m - 2.0 * grid.dz_m, size=n_p)
    e_vr = rng.normal(0.0, 1.5e5, size=n_p)
    e_vt = rng.normal(2.0e5, 1.5e5, size=n_p)
    e_vz = rng.normal(0.5e5, 1.0e5, size=n_p)
    e_w = rng.uniform(0.7, 1.3, size=n_p)

    i_r = rng.uniform(0.2 * grid.dr_m, STRAIGHT_GEOM.bore_radius_m - 0.5 * grid.dr_m, size=n_p)
    i_th = rng.uniform(0.0, 2.0 * pi, size=n_p)
    i_z = rng.uniform(2.0 * grid.dz_m, STRAIGHT_GEOM.z_max_m - 2.0 * grid.dz_m, size=n_p)
    i_vr = rng.normal(0.0, 2.0e3, size=n_p)
    i_vt = rng.normal(0.0, 2.0e3, size=n_p)
    i_vz = rng.normal(4.0e3, 1.5e3, size=n_p)
    i_w = rng.uniform(0.7, 1.3, size=n_p)

    common_kwargs = dict(
        max_mode=3,
        sector_fraction=1.0,
        shape_order=1,
        field_gather="nodal",
        poisson_relative_tolerance=1.0e-13,
        pcg_max_iters=300,
        dt_s=1.5e-12,
        macro_weight=2.0e5,
        ion_subcycle=1,
        relativistic=True,
        boundary_mode="reflecting",
    )

    def _run_variant(device: str, solver: str, use_graph: bool):
        cfg = WarpAzimuthal3DConfig(poisson_solver=solver, use_cuda_graph=use_graph, **common_kwargs)  # type: ignore[arg-type]
        eng = WarpAzimuthal3DEngine(
            masks, cfg, potentials=potentials, b_r_t=b_r, b_z_t=b_z, device=device
        )
        eng.load_particles(
            e_r, e_th, e_z, e_vr, e_vt, e_vz, e_w=e_w,
            i_r=i_r, i_theta=i_th, i_z=i_z, i_vr=i_vr, i_vt=i_vt, i_vz=i_vz, i_w=i_w,
        )
        if use_graph:
            eng.capture_step_graph()
            assert eng.graph_captured is True
        t0 = time.perf_counter()
        res = eng.run(12, diagnostics_every=12)[-1]
        elapsed = time.perf_counter() - t0
        return res, eng.get_particles("electrons"), eng.get_particles("ions"), eng, elapsed

    ref_res, ref_e, ref_i, _, _ = _run_variant("cpu", "direct", False)
    variants = [("cpu_pcg", "cpu", "gpu_pcg", False)]
    if HAS_CUDA:
        variants.append(("gpu_eager", "cuda:0", "gpu_pcg", False))
        variants.append(("gpu_graph", "cuda:0", "gpu_pcg", True))

    for label, dev, solver, use_graph in variants:
        res, pe, pi_out, eng, _ = _run_variant(dev, solver, use_graph)
        assert _rel_err(res.phi_cos, ref_res.phi_cos) < 1.0e-12, f"{label} phi_cos mismatch"
        assert _rel_err(res.phi_sin, ref_res.phi_sin) < 1.0e-12, f"{label} phi_sin mismatch"
        assert _rel_err(res.e_r_cos, ref_res.e_r_cos) < 1.0e-12, f"{label} e_r_cos mismatch"
        assert _rel_err(res.e_theta_cos, ref_res.e_theta_cos) < 1.0e-12, f"{label} e_theta_cos mismatch"
        assert _rel_err(res.e_theta_sin, ref_res.e_theta_sin) < 1.0e-12, f"{label} e_theta_sin mismatch"
        assert _rel_err(res.e_z_cos, ref_res.e_z_cos) < 1.0e-12, f"{label} e_z_cos mismatch"
        for key in ("r", "theta", "z", "vr", "vt", "vz"):
            assert _rel_err(pe[key], ref_e[key]) < 1.0e-12, f"{label} electron {key} mismatch"
            assert _rel_err(pi_out[key], ref_i[key]) < 1.0e-12, f"{label} ion {key} mismatch"
        assert res.diagnostics is not None and ref_res.diagnostics is not None
        assert _rel_err(res.diagnostics.mode_energies_j, ref_res.diagnostics.mode_energies_j) < 1.0e-12
        assert abs(res.diagnostics.e_theta_rms_v_per_m - ref_res.diagnostics.e_theta_rms_v_per_m) / max(
            ref_res.diagnostics.e_theta_rms_v_per_m, 1.0e-30
        ) < 1.0e-12
        assert abs(res.diagnostics.alpha_eff_mean - ref_res.diagnostics.alpha_eff_mean) / max(
            ref_res.diagnostics.alpha_eff_mean, 1.0e-12
        ) < 1.0e-12

        # Verify graph-safe in-place DarwinEMCoupler magnetic field update does NOT invalidate graph
        if use_graph:
            coupler = DarwinEMCoupler(masks, b_r, b_z)
            b_r_new, b_t_new, b_z_new = coupler.apply_to_backend(eng, coupler.solver.solve(
                np.zeros(grid.node_shape), np.zeros(grid.node_shape), np.zeros(grid.node_shape), dt_s=1.0e-12
            ))
            assert eng.graph_captured is True
            assert np.allclose(b_z_new, b_z)
            r_after = eng.step(compute_diagnostics=True)
            assert np.isfinite(r_after.phi_cos).all()


def test_5_optional_mcc_scattering_and_dielectric_wall_absorption() -> None:
    """Verify optional GPU elastic MCC neutral scattering (energy-conserving) and dielectric wall absorption."""

    grid = Grid2D(STRAIGHT_GEOM, 8, 12)
    masks = build_mesh_masks(grid)

    # 1. Elastic MCC scattering conserves single-particle speed in E = 0, B = 0 while isotropizing velocity
    cfg_mcc = WarpAzimuthal3DConfig(
        max_mode=2,
        poisson_solver="gpu_pcg",
        dt_s=1.0e-11,
        macro_weight=1.0e-9,
        relativistic=False,
        boundary_mode="reflecting",
        mcc_collision_freq_hz=5.0e10,  # ~39% scatter probability per step
        seed=777,
    )
    eng_mcc = WarpAzimuthal3DEngine(masks, cfg_mcc, device=TEST_DEVICE)
    n_p = 200
    v0 = 2.0e5
    eng_mcc.load_particles(
        np.full(n_p, 1.0e-3),
        np.linspace(0.0, 2.0 * pi, n_p, endpoint=False),
        np.full(n_p, 4.0e-3),
        np.zeros(n_p),
        np.zeros(n_p),
        np.full(n_p, v0),
    )
    eng_mcc.run(5, diagnostics_every=5)
    p_after = eng_mcc.get_particles("electrons")
    speeds = np.sqrt(p_after["vr"] ** 2 + p_after["vt"] ** 2 + p_after["vz"] ** 2)
    assert np.max(np.abs(speeds - v0)) / v0 < 1.0e-10
    # Many particles scattered into radial/azimuthal velocity components
    assert float(np.std(p_after["vr"])) > 0.2 * v0

    # 2. Dielectric wall absorption deposits modal surface charge and marks absorbed particles dead
    cfg_wall = WarpAzimuthal3DConfig(
        max_mode=2,
        poisson_solver="gpu_pcg",
        dt_s=1.0e-10,
        macro_weight=1.0e5,
        boundary_mode="absorbing",
        dielectric_wall_charging=True,
    )
    eng_wall = WarpAzimuthal3DEngine(masks, cfg_wall, device=TEST_DEVICE)
    # Place particles right near outer wall moving radially outward at theta = 0 (m=1 cosine peak)
    n_w = 16
    eng_wall.load_particles(
        np.full(n_w, STRAIGHT_GEOM.bore_radius_m - 0.1 * grid.dr_m),
        np.zeros(n_w),
        np.full(n_w, 4.0e-3),
        np.full(n_w, 1.0e6),
        np.zeros(n_w),
        np.zeros(n_w),
    )
    res_w1 = eng_wall.step(compute_diagnostics=True)
    assert res_w1.absorbed_electrons["wall"] == n_w
    assert res_w1.electron_count == 0
    # Next step sees non-zero m=0 and m=1 potential driven purely by the deposited dielectric wall surface charge!
    res_w2 = eng_wall.step(compute_diagnostics=True)
    assert res_w2.diagnostics is not None
    assert res_w2.diagnostics.mode_energies_j[0] > 0.0
    assert res_w2.diagnostics.mode_energies_j[1] > 0.0
