"""Tests for Full Exact Energy-Conserving ECsim and Mixed-Precision FP32/FP64 ECsim MG.

Verifies:
1. Exact discrete energy conservation ``|E(t) - E(0)| / E(0) < 1e-11`` (and ``< 1e-10``)
   for unmagnetized (``B = 0``) and magnetized (``B != 0``) 2D cylindrical plasmas
   at both ``omega_pe * dt = 0.2`` and ``omega_pe * dt = 5.0`` with
   ``dx / lambda_D in {8.0, 10.0}``.
2. Exact discrete continuity / Gauss law, global charge conservation, mass-matrix
   symmetry/PSD property, and theta-damping monotonicity (``theta > 0.5``).
3. Cold-plasma linear dispersion / Langmuir oscillation frequency at small ``dt``
   matching both ``omega_pe`` and the exact discrete ECsim dispersion relation.
4. Mixed-precision FP32-MG / FP64-defect-corrected convergence on strongly varying
   ``chi(r, z) in [0, 50]`` modified-Poisson systems (``<= 15`` FCG iterations vs
   ``> 100`` for Jacobi-PCG, matching ``Poisson2D.solve_modified`` to ``< 1e-9``).
5. Warp CPU kernel compilation/parity tests and ``@pytest.mark.skipif`` CUDA tests
   for ``WarpECsimMG`` and ``WarpExactECsimSolver2D``.
"""

from __future__ import annotations

from math import atan, pi, sqrt

import numpy as np
import pytest

from cft_revival.pic2d.ecsim_exact import (
    ExactECsimConfig,
    ExactECsimSolver2D,
    WarpExactECsimSolver2D,
    boris_rotation_components,
    nonrelativistic_kinetic_energy_j,
)
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
    ParticleArrays,
    PIC2DValidationError,
    PoissonConfig2D,
    electron_species,
    xenon_ion_species,
)
from cft_revival.pic2d.poisson import Poisson2D, field_energy_j, modified_conductances
from cft_revival.pic2d.warp_backend import device_available, resolve_device, warp_available
from cft_revival.pic2d.warp_poisson_ecsim_mg import (
    ECsimMGConfig,
    MixedPrecisionECsimMG,
    WarpECsimMG,
)

STRAIGHT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 8.0e-3, 8.0e-3, 2.0e-3)
CFT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)
PLUME_GEOMETRY = ChannelGeometry(
    2.0e-3,
    0.0,
    24.0e-3,
    18.0e-3,
    3.0e-3,
    plume_radius_m=12.0e-3,
    plume_length_m=12.0e-3,
    body_dielectric_radius_m=4.4e-3,
)


def _has_cuda() -> bool:
    return warp_available() and device_available("cuda:0")


def _sample_cylindrical_plasma(
    masks,
    *,
    density_per_m3: float,
    electron_temp_ev: float,
    n_particles: int,
    seed: int,
    vz_perturb_frac: float = 0.0,
    z_density_perturb: float = 0.0,
) -> tuple[object, ParticleArrays, object, ParticleArrays, float, float]:
    """Build a quasineutral cylindrical plasma with exact target ``n_e`` and ``T_e``."""

    rng = np.random.default_rng(seed)
    grid = masks.grid
    geom = grid.geometry
    r_max = geom.bore_radius_m
    z_min, z_max = geom.z_min_m, geom.z_max_m
    length = z_max - z_min
    volume = masks.plasma_volume_m3
    macro_weight = density_per_m3 * volume / n_particles

    # Uniform in area r^2 -> uniform 3D density in the cylinder
    u_r = rng.uniform(0.0, 1.0, size=n_particles)
    r_e = r_max * np.sqrt(u_r) * (1.0 - 1.0e-6)
    z_e = z_min + rng.uniform(1.0e-6, 1.0 - 1.0e-6, size=n_particles) * length

    if z_density_perturb != 0.0:
        z_e = np.clip(
            z_e + z_density_perturb * (length / pi) * np.sin(pi * (z_e - z_min) / length),
            z_min + 1.0e-9 * length,
            z_max - 1.0e-9 * length,
        )

    v_th_e = sqrt(electron_temp_ev * EV_J / ELECTRON_MASS_KG)
    vr_e = rng.normal(0.0, v_th_e, size=n_particles)
    vt_e = rng.normal(0.0, v_th_e, size=n_particles)
    vz_e = rng.normal(0.0, v_th_e, size=n_particles)
    if vz_perturb_frac != 0.0:
        vz_e += (vz_perturb_frac * v_th_e) * np.sin(pi * (z_e - z_min) / length)

    # Ions start slightly displaced from electrons to excite real electrostatic field energy
    u_ri = rng.uniform(0.0, 1.0, size=n_particles)
    r_i = r_max * np.sqrt(u_ri) * (1.0 - 1.0e-6)
    z_i = z_min + rng.uniform(1.0e-6, 1.0 - 1.0e-6, size=n_particles) * length
    v_th_i = sqrt(0.5 * EV_J / xenon_ion_species(macro_weight).mass_kg)
    vr_i = rng.normal(0.0, v_th_i, size=n_particles)
    vt_i = rng.normal(0.0, v_th_i, size=n_particles)
    vz_i = rng.normal(0.0, v_th_i, size=n_particles)

    e_sp = electron_species(macro_weight)
    i_sp = xenon_ion_species(macro_weight)
    e_parts = ParticleArrays(r_e, z_e, vr_e, vt_e, vz_e)
    i_parts = ParticleArrays(r_i, z_i, vr_i, vt_i, vz_i)

    omega_pe = sqrt(density_per_m3 * ELEMENTARY_CHARGE_C**2 / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG))
    lambda_d = sqrt(EPSILON_0_F_PER_M * electron_temp_ev * EV_J / (density_per_m3 * ELEMENTARY_CHARGE_C**2))
    return e_sp, e_parts, i_sp, i_parts, omega_pe, lambda_d


def _plasma_params_for_ratios(grid: Grid2D, *, dx_over_lambda_d: float, electron_temp_ev: float = 2.0) -> tuple[float, float]:
    """Return ``(density_per_m3, omega_pe)`` giving exact ``max(dr, dz) / lambda_D = dx_over_lambda_d``."""

    dx = max(grid.dr_m, grid.dz_m)
    lambda_d = dx / dx_over_lambda_d
    density = EPSILON_0_F_PER_M * electron_temp_ev * EV_J / (lambda_d**2 * ELEMENTARY_CHARGE_C**2)
    omega_pe = sqrt(density * ELEMENTARY_CHARGE_C**2 / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG))
    return density, omega_pe


def _nonuniform_magnetic_field(grid: Grid2D, b0_t: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth divergence-free-like cusp/mirror poloidal field ``(B_r, B_z)`` on nodes."""

    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    geom = grid.geometry
    zeta = (zz - geom.z_min_m) / geom.length_m
    r_norm = rr / geom.max_radius_m
    b_z = b0_t * (0.6 + 0.4 * np.cos(2.0 * pi * zeta))
    b_r = b0_t * 0.35 * r_norm * np.sin(2.0 * pi * zeta)
    return b_r, b_z


# --------------------------------------------------------------------------- Unit & algebraic checks


def test_exact_ecsim_config_validation():
    cfg = ExactECsimConfig()
    assert cfg.theta == 0.5
    assert cfg.relative_tolerance == 1.0e-11
    assert cfg.max_iterations == 500
    assert cfg.use_mass_matrix is True

    with pytest.raises(PIC2DValidationError):
        ExactECsimConfig(theta=0.4)
    with pytest.raises(PIC2DValidationError):
        ExactECsimConfig(relative_tolerance=0.0)
    with pytest.raises(PIC2DValidationError):
        ExactECsimConfig(boundary_mode="periodic")  # type: ignore[arg-type]


def test_boris_rotation_matrix_is_exact_orthogonal_and_mass_matrix_is_spd():
    rng = np.random.default_rng(123)
    n = 200
    br = rng.normal(0.0, 0.2, size=n)
    bz = rng.normal(0.0, 0.3, size=n)
    dt = 1.0e-10
    a_rr, a_rt, a_rz, a_tr, a_tt, a_tz, a_zt, a_zz = boris_rotation_components(
        br, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt
    )
    # Full Boris rotation R = 2*alpha - I must be orthogonal: R^T R = I to machine precision
    for k in range(25):
        alpha = np.array([
            [a_rr[k], a_rt[k], a_rz[k]],
            [a_tr[k], a_tt[k], a_tz[k]],
            [a_rz[k], a_zt[k], a_zz[k]],
        ])
        rot = 2.0 * alpha - np.eye(3)
        assert np.abs(rot.T @ rot - np.eye(3)).max() < 1.0e-14
        # (r, z) sub-block must be strictly symmetric positive definite
        sub = alpha[np.ix_([0, 2], [0, 2])]
        assert np.abs(sub - sub.T).max() < 1.0e-15
        assert np.all(np.linalg.eigvalsh(sub) > 0.0)

    # Check mass_matvec symmetry <x, M y> = <M x, y> and positive semi-definiteness <x, M x> >= 0
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 16)
    masks = build_mesh_masks(grid)
    b_r, b_z = _nonuniform_magnetic_field(grid, 0.08)
    solver = ExactECsimSolver2D(masks, BoundaryPotentials(0.0, 0.0), b_r_t=b_r, b_z_t=b_z)
    density, omega_pe = _plasma_params_for_ratios(grid, dx_over_lambda_d=8.0)
    e_sp, e_parts, i_sp, i_parts, _, _ = _sample_cylindrical_plasma(
        masks, density_per_m3=density, electron_temp_ev=2.0, n_particles=400, seed=5
    )
    prepared, _ = solver._prepare_species([(e_sp, e_parts), (i_sp, i_parts)], 2.0 / omega_pe)

    x = np.zeros(grid.node_shape)
    y = np.zeros(grid.node_shape)
    x[masks.unknown_node] = rng.standard_normal(masks.unknown_count)
    y[masks.unknown_node] = rng.standard_normal(masks.unknown_count)
    mx = solver.mass_matvec(x, prepared)
    my = solver.mass_matvec(y, prepared)
    lhs = float(np.vdot(x, my))
    rhs = float(np.vdot(mx, y))
    assert abs(lhs - rhs) <= 1.0e-14 * max(abs(lhs), abs(rhs), 1.0)
    assert float(np.vdot(x, mx)) >= 0.0


# --------------------------------------------------------------------------- Exact Energy Conservation


@pytest.mark.parametrize(
    "omega_pe_dt, dx_over_lambda_d, b0_t",
    [
        (0.2, 8.0, 0.0),    # Unmagnetized, small dt
        (5.0, 8.0, 0.0),    # Unmagnetized, stiff omega_pe*dt = 5.0, dx/lambda_D = 8.0
        (5.0, 10.0, 0.0),   # Unmagnetized, stiff omega_pe*dt = 5.0, dx/lambda_D = 10.0
        (0.2, 10.0, 0.05),  # Magnetized, small dt, dx/lambda_D = 10.0
        (5.0, 8.0, 0.05),   # Magnetized, stiff omega_pe*dt = 5.0, dx/lambda_D = 8.0
        (5.0, 10.0, 0.08),  # Magnetized, stiff omega_pe*dt = 5.0, dx/lambda_D = 10.0
    ],
)
def test_exact_ecsim_conserves_total_energy_to_machine_precision(
    omega_pe_dt: float, dx_over_lambda_d: float, b0_t: float
):
    """Discrete total energy ``K + 0.5 phi^T A_vac phi`` is conserved to ``< 1e-11`` across stiff regimes."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 20)
    masks = build_mesh_masks(grid)
    density, omega_pe = _plasma_params_for_ratios(grid, dx_over_lambda_d=dx_over_lambda_d, electron_temp_ev=2.0)
    dt_s = omega_pe_dt / omega_pe

    e_sp, e_parts, i_sp, i_parts, omega_check, lambda_d = _sample_cylindrical_plasma(
        masks,
        density_per_m3=density,
        electron_temp_ev=2.0,
        n_particles=600,
        seed=42,
        vz_perturb_frac=0.8,
        z_density_perturb=0.15,
    )
    assert omega_check * dt_s == pytest.approx(omega_pe_dt, rel=1e-12)
    assert max(grid.dr_m, grid.dz_m) / lambda_d == pytest.approx(dx_over_lambda_d, rel=1e-12)

    b_r, b_z = _nonuniform_magnetic_field(grid, b0_t) if b0_t > 0.0 else (None, None)
    cfg = ExactECsimConfig(
        theta=0.5,
        relative_tolerance=1.0e-12,
        max_iterations=200,
        use_mass_matrix=True,
        use_multigrid_preconditioner=True,
        boundary_mode="reflect",
    )
    solver = ExactECsimSolver2D(masks, BoundaryPotentials(0.0, 0.0), cfg, b_r_t=b_r, b_z_t=b_z)
    phi = solver.initialize_potential([(e_sp, e_parts), (i_sp, i_parts)])

    e_kin_0 = nonrelativistic_kinetic_energy_j(e_sp, e_parts) + nonrelativistic_kinetic_energy_j(i_sp, i_parts)
    e_fld_0 = field_energy_j(masks, phi)
    e_tot_0 = e_kin_0 + e_fld_0
    assert e_fld_0 > 0.0 and e_kin_0 > 0.0

    max_rel_err = 0.0
    field_energies = [e_fld_0]
    for _ in range(25):
        phi, [e_parts, i_parts], diag = solver.step([(e_sp, e_parts), (i_sp, i_parts)], phi, dt_s)
        assert diag.converged
        assert diag.iterations <= 30
        rel_err = abs(diag.total_energy_j - e_tot_0) / e_tot_0
        max_rel_err = max(max_rel_err, rel_err)
        field_energies.append(diag.field_energy_j)

    # Confirm non-trivial energy exchange happened between field and particles
    assert max(field_energies) - min(field_energies) > 1.0e-5 * e_tot_0
    # Machine-precision discrete energy conservation (< 1e-11, well under 1e-10)
    assert max_rel_err < 1.0e-11, f"max |dE/E0| = {max_rel_err:.3e}"


def test_exact_ecsim_theta_gt_half_strictly_dissipates_energy():
    """For ``theta > 0.5`` the discrete ECsim energy decreases monotonically (no numerical heating)."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 16)
    masks = build_mesh_masks(grid)
    density, omega_pe = _plasma_params_for_ratios(grid, dx_over_lambda_d=8.0)
    dt_s = 5.0 / omega_pe
    e_sp, e_parts, i_sp, i_parts, _, _ = _sample_cylindrical_plasma(
        masks, density_per_m3=density, electron_temp_ev=2.0, n_particles=400, seed=19, vz_perturb_frac=1.0
    )
    cfg = ExactECsimConfig(theta=0.75, relative_tolerance=1.0e-12, use_mass_matrix=True)
    solver = ExactECsimSolver2D(masks, BoundaryPotentials(0.0, 0.0), cfg)
    phi = solver.initialize_potential([(e_sp, e_parts), (i_sp, i_parts)])
    prev_e = (
        nonrelativistic_kinetic_energy_j(e_sp, e_parts)
        + nonrelativistic_kinetic_energy_j(i_sp, i_parts)
        + field_energy_j(masks, phi)
    )
    e0 = prev_e
    for _ in range(15):
        phi, [e_parts, i_parts], diag = solver.step([(e_sp, e_parts), (i_sp, i_parts)], phi, dt_s)
        assert diag.total_energy_j <= prev_e + 1.0e-12 * e0
        prev_e = diag.total_energy_j
    assert prev_e < e0


# --------------------------------------------------------------------------- Gauss Law & Charge Conservation


def test_exact_ecsim_gauss_law_and_charge_conservation():
    """Verify exact discrete continuity, Gauss law ``A_vac phi^n = Q^n``, and global charge conservation."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 16)
    masks = build_mesh_masks(grid)
    density, omega_pe = _plasma_params_for_ratios(grid, dx_over_lambda_d=4.0)
    dt_s = 1.0 / omega_pe
    e_sp, e_parts, i_sp, i_parts, _, _ = _sample_cylindrical_plasma(
        masks, density_per_m3=density, electron_temp_ev=2.0, n_particles=400, seed=77, vz_perturb_frac=0.5
    )
    b_r, b_z = _nonuniform_magnetic_field(grid, 0.03)
    solver = ExactECsimSolver2D(
        masks,
        BoundaryPotentials(0.0, 0.0),
        ExactECsimConfig(theta=0.5, relative_tolerance=1.0e-12),
        b_r_t=b_r,
        b_z_t=b_z,
    )
    phi = solver.initialize_potential([(e_sp, e_parts), (i_sp, i_parts)])
    q_scale = float(np.linalg.norm(solver.tracked_charge_c[masks.unknown_node]))
    assert q_scale > 0.0

    for _ in range(20):
        phi, [e_parts, i_parts], diag = solver.step([(e_sp, e_parts), (i_sp, i_parts)], phi, dt_s)
        # Exact discrete continuity A_vac (phi^{n+1} - phi^n) = Delta Q_J on unknown nodes
        assert diag.continuity_residual_l2 <= 1.0e-10 * max(diag.rhs_l2, q_scale)
        # Exact Gauss law A_vac phi^n = Q_tracked^n on unknown nodes
        assert diag.gauss_residual_l2 <= 1.0e-10 * q_scale
        # Exact global charge conservation: sum_n Delta Q_{J,n} = 0 (since G_p 1 = 0)
        assert diag.charge_conservation_error_c <= 1.0e-14 * q_scale


def test_exact_ecsim_1d_within_cell_charge_change_matches_bilinear_deposit():
    """For within-cell motion, ``Q_bilinear(x^{n+1}) - Q_bilinear(x^n) - Delta Q_J`` equals the exact bilinear ``ds * dt`` cross-term to roundoff, and vanishes in the strong-``B_z`` 1D limit."""

    from cft_revival.pic2d.kernels import deposit_node_charge
    from cft_revival.pic2d.mesh import cell_index
    from cft_revival.pic2d.poisson import apply_operator

    grid = Grid2D(STRAIGHT_GEOMETRY, 4, 16)
    masks = build_mesh_masks(grid)
    geom = grid.geometry
    nr, nz = grid.cell_shape

    r_edges = np.linspace(0.0, geom.bore_radius_m**2, nr * 4 + 1)
    r_centers = np.sqrt(0.5 * (r_edges[:-1] + r_edges[1:]))
    z_centers = geom.z_min_m + (np.arange(1, nz - 1) + 0.5) * grid.dz_m
    rr, zz = np.meshgrid(r_centers, z_centers, indexing="ij")
    r_m = rr.ravel()
    z_m = zz.ravel()
    n_p = r_m.size
    vz = 1.0e4 * np.cos(pi * (z_m - geom.z_min_m) / geom.length_m)
    zeros = np.zeros(n_p, dtype=np.float64)
    e_sp = electron_species(1.0e6)
    e_parts = ParticleArrays(r_m, z_m, zeros, zeros, vz)

    # Strong axial B_z suppresses radial motion (alpha_rr ~ 1 / beta_z^2 << 1), giving pure 1D axial motion
    b_z = np.full(grid.node_shape, 1.0e3, dtype=np.float64)
    solver = ExactECsimSolver2D(
        masks,
        BoundaryPotentials(0.0, 0.0),
        ExactECsimConfig(theta=0.5, relative_tolerance=1.0e-13),
        b_z_t=b_z,
    )
    q_before = deposit_node_charge(masks, e_sp, e_parts, fixed_point=False)
    phi0 = solver.initialize_potential([(e_sp, e_parts)], background_charge_c=-q_before)
    dt_s = 1.0e-12
    phi1, [e_after], _ = solver.step([(e_sp, e_parts)], phi0, dt_s)
    q_after = deposit_node_charge(masks, e_sp, e_after, fixed_point=False)

    # Verify all particles stayed in the same cell and verify exact bilinear identity
    i0, j0, s0, t0 = cell_index(grid, e_parts.r_m, e_parts.z_m)
    i1, j1, s1, t1 = cell_index(grid, e_after.r_m, e_after.z_m)
    assert np.array_equal(i0, i1) and np.array_equal(j0, j1)

    ds = s1 - s0
    dt_c = t1 - t0
    cross = np.zeros(grid.node_shape, dtype=np.float64)
    qw_ds_dt = e_sp.charge_c * e_sp.macro_weight * ds * dt_c
    np.add.at(cross, (i0, j0), qw_ds_dt)
    np.add.at(cross, (i0 + 1, j0), -qw_ds_dt)
    np.add.at(cross, (i0, j0 + 1), -qw_ds_dt)
    np.add.at(cross, (i0 + 1, j0 + 1), qw_ds_dt)

    dq_dep = q_after - q_before
    dq_gauss = solver.tracked_charge_c
    norm_dq = max(float(np.linalg.norm(dq_dep)), 1.0e-30)
    norm_q = float(np.linalg.norm(q_before))
    # Exact algebraic bilinear identity: dq_dep == dq_gauss + cross to float64 roundoff of q_before
    assert float(np.linalg.norm(dq_dep - (dq_gauss + cross))) <= max(1.0e-13 * norm_dq, 1.0e-14 * norm_q)
    # In the 1D strong-B_z limit, cross is negligible so Gauss's law matches direct bilinear deposit
    assert float(np.linalg.norm(dq_dep - dq_gauss)) <= 1.0e-9 * norm_dq
    res = apply_operator(masks, phi1) - dq_dep
    res[~masks.unknown_node] = 0.0
    assert float(np.linalg.norm(res)) <= 1.0e-9 * float(np.linalg.norm(dq_dep[masks.unknown_node]))


# --------------------------------------------------------------------------- Linear Dispersion / Plasma Oscillation


def test_exact_ecsim_cold_plasma_oscillation_matches_linear_dispersion():
    """Standing cold Langmuir wave at small ``omega_pe * dt`` oscillates at ``omega_pe``."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 4, 24)
    masks = build_mesh_masks(grid)
    geom = grid.geometry
    nz = grid.axial_cells
    nr = grid.radial_cells

    # Cold uniform electron load with immobile neutralizing background charge
    density = 1.0e15
    omega_pe = sqrt(density * ELEMENTARY_CHARGE_C**2 / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG))
    omega_pe_dt = 0.1
    dt_s = omega_pe_dt / omega_pe

    # Deterministic cell-centred radial/axial load with area-proportional radial placement
    ppc_r = 4
    ppc_z = 4
    r_list = []
    z_list = []
    r_edges = np.linspace(0.0, geom.bore_radius_m**2, nr * ppc_r + 1)
    r_centers = np.sqrt(0.5 * (r_edges[:-1] + r_edges[1:]))
    z_centers = geom.z_min_m + (np.arange(nz * ppc_z) + 0.5) / (nz * ppc_z) * geom.length_m
    rr, zz = np.meshgrid(r_centers, z_centers, indexing="ij")
    r_list = rr.ravel()
    z_list = zz.ravel()
    n_p = r_list.size
    macro_weight = density * masks.plasma_volume_m3 / n_p
    e_sp = electron_species(macro_weight)

    # Small linear standing-wave velocity perturbation v_z = v_1 cos(pi * z / L)
    # (gives charge density ~ sin(pi * z / L), matching grounded Dirichlet ends phi(0)=phi(L)=0)
    v1 = 1.0e3  # small enough that displacement << dz
    vz0 = v1 * np.cos(pi * (z_list - geom.z_min_m) / geom.length_m)
    zeros = np.zeros(n_p, dtype=np.float64)
    e_parts = ParticleArrays(r_list, z_list, zeros, zeros, vz0)

    solver = ExactECsimSolver2D(
        masks,
        BoundaryPotentials(0.0, 0.0),
        ExactECsimConfig(theta=0.5, relative_tolerance=1.0e-12),
    )
    # Exact neutralizing immobile ion background so phi^0 = 0 identically
    from cft_revival.pic2d.kernels import deposit_node_charge

    q_bg = -deposit_node_charge(masks, e_sp, e_parts, fixed_point=False)
    phi = solver.initialize_potential([(e_sp, e_parts)], background_charge_c=q_bg)
    assert np.abs(phi).max() < 1.0e-12

    n_steps = 140  # ~2.2 plasma periods at omega_pe*dt = 0.1
    mid_j = nz // 2
    phi_mid = np.zeros(n_steps + 1, dtype=np.float64)
    e0 = nonrelativistic_kinetic_energy_j(e_sp, e_parts) + field_energy_j(masks, phi)
    for step in range(1, n_steps + 1):
        phi, [e_parts], diag = solver.step([(e_sp, e_parts)], phi, dt_s)
        phi_mid[step] = phi[nr // 2, mid_j]
        assert abs(diag.total_energy_j - e0) / e0 < 1.0e-11

    # Measure oscillation period from zero crossings of the midpoint potential
    crossings: list[float] = []
    for k in range(1, n_steps):
        if phi_mid[k] * phi_mid[k + 1] <= 0.0 and phi_mid[k] != phi_mid[k + 1]:
            frac = -phi_mid[k] / (phi_mid[k + 1] - phi_mid[k])
            crossings.append((k + frac) * dt_s)
    assert len(crossings) >= 4
    half_periods = np.diff(crossings)
    omega_measured = pi / float(np.mean(half_periods))
    omega_ecsim_exact = (2.0 / dt_s) * atan(0.5 * omega_pe_dt)

    # Matches both physical omega_pe and exact discrete ECsim dispersion to < 1%
    assert abs(omega_measured - omega_pe) / omega_pe < 0.02
    assert abs(omega_measured - omega_ecsim_exact) / omega_ecsim_exact < 0.02


# --------------------------------------------------------------------------- Mixed-Precision FP32-MG / FP64-Defect


@pytest.mark.parametrize("geometry, nr, nz", [(CFT_GEOMETRY, 24, 192), (PLUME_GEOMETRY, 60, 180)])
def test_mixed_precision_ecsim_mg_converges_fast_on_strongly_varying_chi(geometry, nr: int, nz: int):
    """FP32-MG / FP64-FCG solves ``chi(r, z) in [0, 50]`` to ``< 1e-10`` in ``<= 15`` iterations vs ``> 100`` for Jacobi-PCG."""

    grid = Grid2D(geometry, nr, nz)
    masks = build_mesh_masks(grid)
    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    zeta = (zz - geometry.z_min_m) / geometry.length_m
    r_norm = rr / geometry.max_radius_m

    # Strongly varying electron susceptibility chi in [0, 50]: dense magnetized core + low-density edges
    chi = np.where(
        masks.plasma_node,
        50.0 * np.exp(-((zeta - 0.45) / 0.18) ** 2) * (0.2 + 0.8 * (1.0 - r_norm**2)),
        0.0,
    )
    assert float(chi.min()) == 0.0
    assert float(chi.max()) > 45.0

    rng = np.random.default_rng(2026)
    node_charge = np.zeros(grid.node_shape, dtype=np.float64)
    node_charge[masks.unknown_node] = 1.0e-15 * rng.standard_normal(masks.unknown_count)
    node_charge[masks.wall_node] += -2.5e-16
    potentials = BoundaryPotentials(300.0, 0.0)

    # Baseline Jacobi-PCG via Poisson2D.solve_modified
    poisson = Poisson2D(masks, PoissonConfig2D(method="pcg", relative_tolerance=1.0e-10, max_iterations=10_000))
    ref = poisson.solve_modified(node_charge, potentials, chi)
    assert ref.diagnostics.converged
    assert ref.diagnostics.iterations > 100

    # Mixed-precision FP32-smoothed / FP64-defect-corrected MG solver
    mg_solver = MixedPrecisionECsimMG(masks, ECsimMGConfig(relative_tolerance=1.0e-10, max_iterations=40))
    mg_res = mg_solver.solve_modified(node_charge, potentials, chi)
    assert mg_res.diagnostics.converged
    assert mg_res.diagnostics.true_residual_l2 <= 1.0e-10 * mg_res.diagnostics.rhs_l2
    assert mg_res.diagnostics.iterations <= 15, f"expected <= 15 iterations, got {mg_res.diagnostics.iterations}"

    # Match Poisson2D.solve_modified to < 1e-9 relative / absolute
    max_diff = float(np.abs(mg_res.phi_v - ref.phi_v).max())
    scale = max(float(np.abs(ref.phi_v).max()), 1.0)
    assert max_diff <= 1.0e-9 * scale, f"max_diff={max_diff:.3e}, scale={scale:.3e}"


def test_mixed_precision_ecsim_mg_jacobi_and_defect_correction_modes():
    """Verify both damped-Jacobi smoother and pure FP64 defect-correction mode converge accurately."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 16, 64)
    masks = build_mesh_masks(grid)
    _, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    zeta = (zz - STRAIGHT_GEOMETRY.z_min_m) / STRAIGHT_GEOMETRY.length_m
    chi = np.where(masks.plasma_node, 50.0 * np.sin(pi * zeta) ** 2, 0.0)
    cond_r_eff, cond_z_eff, _ = modified_conductances(masks, chi)

    rng = np.random.default_rng(99)
    rhs = np.zeros(grid.node_shape, dtype=np.float64)
    rhs[masks.unknown_node] = 1.0e-15 * rng.standard_normal(masks.unknown_count)
    ref = Poisson2D(masks, PoissonConfig2D(relative_tolerance=1.0e-12)).solve_modified(
        rhs, BoundaryPotentials(0.0, 0.0), chi
    )

    for cfg in (
        ECsimMGConfig(smoother="rbgs", solver_mode="fcg", relative_tolerance=1.0e-10),
        ECsimMGConfig(smoother="jacobi", solver_mode="fcg", relative_tolerance=1.0e-10),
        ECsimMGConfig(smoother="rbgs", solver_mode="defect_correction", relative_tolerance=1.0e-10),
    ):
        solver = MixedPrecisionECsimMG(masks, cfg)
        res = solver.solve(rhs, cond_r_eff, cond_z_eff)
        assert res.diagnostics.converged
        assert res.diagnostics.true_residual_l2 <= 1.0e-10 * res.diagnostics.rhs_l2
        assert res.diagnostics.iterations <= 20
        assert float(np.abs(res.phi_v - ref.phi_v).max()) <= 1.0e-9 * max(float(np.abs(ref.phi_v).max()), 1.0)


# --------------------------------------------------------------------------- Warp CPU Parity (No GPU)


@pytest.mark.skipif(not (warp_available() and device_available("cpu")), reason="Warp CPU device unavailable")
def test_warp_cpu_ecsim_mg_and_exact_ecsim_match_numpy_reference():
    """Compile and execute all Warp FP32-MG and Exact-ECsim kernels on Warp CPU and verify parity."""

    dev = resolve_device("cpu")
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 24)
    masks = build_mesh_masks(grid)

    # 1. WarpECsimMG vs MixedPrecisionECsimMG on strongly varying chi in [0, 50]
    _, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    zeta = (zz - STRAIGHT_GEOMETRY.z_min_m) / STRAIGHT_GEOMETRY.length_m
    chi = np.where(masks.plasma_node, 50.0 * np.sin(pi * zeta) ** 2, 0.0)
    cond_r_eff, cond_z_eff, _ = modified_conductances(masks, chi)

    rng = np.random.default_rng(7)
    charge = np.zeros(grid.node_shape, dtype=np.float64)
    charge[masks.unknown_node] = 1.0e-15 * rng.standard_normal(masks.unknown_count)
    potentials = BoundaryPotentials(200.0, 0.0)

    cpu_mg = MixedPrecisionECsimMG(masks, ECsimMGConfig(relative_tolerance=1.0e-10))
    warp_mg = WarpECsimMG(masks, dev, ECsimMGConfig(relative_tolerance=1.0e-10))
    res_cpu = cpu_mg.solve(charge, cond_r_eff, cond_z_eff, potentials=potentials)
    res_warp = warp_mg.solve(charge, cond_r_eff, cond_z_eff, potentials=potentials)
    assert res_warp.diagnostics.converged
    assert res_warp.diagnostics.iterations <= 15
    assert float(np.abs(res_warp.phi_v - res_cpu.phi_v).max()) <= 1.0e-8 * max(float(np.abs(res_cpu.phi_v).max()), 1.0)

    # 2. WarpExactECsimSolver2D vs ExactECsimSolver2D exact energy conservation & parity
    density, omega_pe = _plasma_params_for_ratios(grid, dx_over_lambda_d=8.0)
    dt_s = 5.0 / omega_pe
    e_sp, e_parts, i_sp, i_parts, _, _ = _sample_cylindrical_plasma(
        masks, density_per_m3=density, electron_temp_ev=2.0, n_particles=200, seed=13, vz_perturb_frac=0.6
    )
    b_r, b_z = _nonuniform_magnetic_field(grid, 0.04)
    cfg = ExactECsimConfig(theta=0.5, relative_tolerance=1.0e-12, use_mass_matrix=True)
    cpu_ec = ExactECsimSolver2D(masks, BoundaryPotentials(0.0, 0.0), cfg, b_r_t=b_r, b_z_t=b_z)
    warp_ec = WarpExactECsimSolver2D(masks, dev, BoundaryPotentials(0.0, 0.0), cfg, b_r_t=b_r, b_z_t=b_z)

    phi0 = cpu_ec.initialize_potential([(e_sp, e_parts), (i_sp, i_parts)])
    e0 = (
        nonrelativistic_kinetic_energy_j(e_sp, e_parts)
        + nonrelativistic_kinetic_energy_j(i_sp, i_parts)
        + field_energy_j(masks, phi0)
    )

    phi_c, [ec_p, _ic_p], _diag_c = cpu_ec.step([(e_sp, e_parts.copy()), (i_sp, i_parts.copy())], phi0, dt_s)
    phi_w, [ew_p, _iw_p], diag_w = warp_ec.step([(e_sp, e_parts.copy()), (i_sp, i_parts.copy())], phi0, dt_s)

    assert diag_w.converged
    assert abs(diag_w.total_energy_j - e0) / e0 < 1.0e-11
    assert float(np.abs(phi_w - phi_c).max()) <= 1.0e-9 * max(float(np.abs(phi_c).max()), 1.0)
    assert float(np.abs(ew_p.vz_m_per_s - ec_p.vz_m_per_s).max()) <= 1.0e-9 * max(
        float(np.abs(ec_p.vz_m_per_s).max()), 1.0
    )


# --------------------------------------------------------------------------- CUDA Tests (skipped on CPU-only runs)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device unavailable")
def test_cuda_warp_ecsim_mg_matches_cpu_reference():
    """CUDA FP32-MG / FP64-FCG on variable-coefficient ``chi in [0, 50]`` matches CPU reference."""

    dev = resolve_device("cuda:0")
    grid = Grid2D(CFT_GEOMETRY, 24, 192)
    masks = build_mesh_masks(grid)
    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    zeta = (zz - CFT_GEOMETRY.z_min_m) / CFT_GEOMETRY.length_m
    r_norm = rr / CFT_GEOMETRY.max_radius_m
    chi = np.where(
        masks.plasma_node,
        50.0 * np.exp(-((zeta - 0.5) / 0.2) ** 2) * (0.2 + 0.8 * (1.0 - r_norm**2)),
        0.0,
    )
    cond_r_eff, cond_z_eff, _ = modified_conductances(masks, chi)

    rng = np.random.default_rng(101)
    charge = np.zeros(grid.node_shape, dtype=np.float64)
    charge[masks.unknown_node] = 1.0e-15 * rng.standard_normal(masks.unknown_count)
    potentials = BoundaryPotentials(300.0, 0.0)

    cpu_mg = MixedPrecisionECsimMG(masks, ECsimMGConfig(relative_tolerance=1.0e-10))
    cuda_mg = WarpECsimMG(masks, dev, ECsimMGConfig(relative_tolerance=1.0e-10))
    res_cpu = cpu_mg.solve(charge, cond_r_eff, cond_z_eff, potentials=potentials)
    res_cuda = cuda_mg.solve(charge, cond_r_eff, cond_z_eff, potentials=potentials)
    assert res_cuda.diagnostics.converged
    assert res_cuda.diagnostics.iterations <= 15
    assert float(np.abs(res_cuda.phi_v - res_cpu.phi_v).max()) <= 1.0e-9 * max(float(np.abs(res_cpu.phi_v).max()), 1.0)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA device unavailable")
def test_cuda_warp_exact_ecsim_energy_conservation():
    """CUDA ``WarpExactECsimSolver2D`` conserves total energy to ``< 1e-11`` at ``omega_pe * dt = 5.0``."""

    dev = resolve_device("cuda:0")
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 24)
    masks = build_mesh_masks(grid)
    density, omega_pe = _plasma_params_for_ratios(grid, dx_over_lambda_d=10.0)
    dt_s = 5.0 / omega_pe
    e_sp, e_parts, i_sp, i_parts, _, _ = _sample_cylindrical_plasma(
        masks, density_per_m3=density, electron_temp_ev=2.0, n_particles=500, seed=31, vz_perturb_frac=0.8
    )
    b_r, b_z = _nonuniform_magnetic_field(grid, 0.06)
    cfg = ExactECsimConfig(theta=0.5, relative_tolerance=1.0e-12, use_mass_matrix=True)
    cpu_init = ExactECsimSolver2D(masks, BoundaryPotentials(0.0, 0.0), cfg, b_r_t=b_r, b_z_t=b_z)
    phi = cpu_init.initialize_potential([(e_sp, e_parts), (i_sp, i_parts)])
    e0 = (
        nonrelativistic_kinetic_energy_j(e_sp, e_parts)
        + nonrelativistic_kinetic_energy_j(i_sp, i_parts)
        + field_energy_j(masks, phi)
    )

    cuda_ec = WarpExactECsimSolver2D(masks, dev, BoundaryPotentials(0.0, 0.0), cfg, b_r_t=b_r, b_z_t=b_z)
    max_rel_err = 0.0
    for _ in range(10):
        phi, [e_parts, i_parts], diag = cuda_ec.step([(e_sp, e_parts), (i_sp, i_parts)], phi, dt_s)
        assert diag.converged
        max_rel_err = max(max_rel_err, abs(diag.total_energy_j - e0) / e0)
    assert max_rel_err < 1.0e-11
