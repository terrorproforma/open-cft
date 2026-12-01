"""CPU/NumPy verification suite for Tier 2.4:
3D3V Azimuthal Fourier-Mode Cylindrical Poisson + PIC kernels and
1D Axial Multi-GPU Domain Decomposition Primitives.
"""

from __future__ import annotations

from math import pi
import time

import numpy as np
import pytest

from cft_revival.pic2d.azimuthal_3d import (
    AzimuthalModeConfig,
    AzimuthalPoisson3D,
    azimuthal_mode_energies,
    deposit_charge_3d_cpu,
    gather_field_3d_cpu,
    gather_scalar_3d_cpu,
)
from cft_revival.pic2d.domain_decomp import (
    AxialDomainDecomposition,
    DomainDecompConfig,
    LocalInMemoryCommunicator,
    NCCLCommunicatorStub,
    load_imbalance,
)
from cft_revival.pic2d.kernels import deposit_node_charge
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    EPSILON_0_F_PER_M,
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    Grid2D,
    ParticleArrays,
    PIC2DDeviceError,
    PIC2DValidationError,
    PoissonConfig2D,
    electron_species,
    xenon_ion_species,
)
from cft_revival.pic2d.poisson import Poisson2D, apply_operator, electric_field_nodes, field_energy_j

STRAIGHT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 8.0e-3, 8.0e-3, 2.0e-3)
CFT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)


# ---------------------------------------------------------------------------
# Configuration validation & serialization
# ---------------------------------------------------------------------------


def test_azimuthal_config_roundtrip_and_validation():
    default = AzimuthalModeConfig()
    assert default.enabled is False
    assert default.n_theta == 16
    assert default.max_mode == 4
    assert default.sector_fraction == 1.0
    assert default.active_max_mode == 0

    cfg = AzimuthalModeConfig(enabled=True, n_theta=12, max_mode=3, sector_fraction=0.5)
    assert AzimuthalModeConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.theta_span_rad == pytest.approx(pi)
    assert cfg.active_max_mode == 3
    assert cfg.effective_mode_number(2) == pytest.approx(4.0)

    with pytest.raises(PIC2DValidationError):
        AzimuthalModeConfig(enabled=True, n_theta=8, max_mode=5)  # exceeds Nyquist
    with pytest.raises(PIC2DValidationError):
        AzimuthalModeConfig(sector_fraction=0.0)
    with pytest.raises(PIC2DValidationError):
        AzimuthalModeConfig(sector_fraction=1.5)
    with pytest.raises(PIC2DValidationError):
        AzimuthalModeConfig(n_theta=0)
    with pytest.raises(PIC2DValidationError):
        AzimuthalModeConfig(enabled="yes")  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        AzimuthalModeConfig.from_dict({"unknown_key": 1})


def test_domain_decomp_config_roundtrip_and_validation():
    default = DomainDecompConfig()
    assert default.num_ranks == 1
    assert default.axis == "z"
    assert default.halo_cells == 2
    assert default.balance_interval_steps == 200

    cfg = DomainDecompConfig(num_ranks=4, axis="z", halo_cells=3, balance_interval_steps=50)
    assert DomainDecompConfig.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(PIC2DValidationError):
        DomainDecompConfig(num_ranks=0)
    with pytest.raises(PIC2DValidationError):
        DomainDecompConfig(axis="r")  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        DomainDecompConfig(halo_cells=0)
    with pytest.raises(PIC2DValidationError):
        DomainDecompConfig(balance_interval_steps=0)
    with pytest.raises(PIC2DValidationError):
        DomainDecompConfig.from_dict({"bad_key": 2})


# ---------------------------------------------------------------------------
# AzimuthalPoisson3D: m=0 parity, analytic 3D modes, regularity & Parseval
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("geometry", "nr", "nz"),
    [
        (STRAIGHT_GEOMETRY, 12, 32),
        (CFT_GEOMETRY, 12, 72),
    ],
)
def test_azimuthal_poisson_m0_exact_parity_with_2d(geometry: ChannelGeometry, nr: int, nz: int):
    grid = Grid2D(geometry, nr, nz)
    masks = build_mesh_masks(grid)
    rng = np.random.default_rng(42)

    rho_2d = np.zeros(grid.node_shape, dtype=np.float64)
    rho_2d[masks.plasma_node] = 1.0e-3 * rng.standard_normal(int(np.count_nonzero(masks.plasma_node)))
    potentials = BoundaryPotentials(anode_v=300.0, exit_v=15.0)

    source_2d = np.where(masks.plasma_node, rho_2d * masks.geometric_volume_m3, 0.0)
    res_2d = Poisson2D(masks, PoissonConfig2D(method="direct", relative_tolerance=1e-13)).solve(
        source_2d, potentials
    )
    er_2d, ez_2d = electric_field_nodes(masks, res_2d.phi_v)
    energy_2d = field_energy_j(masks, res_2d.phi_v)

    cfg = AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=4, sector_fraction=1.0)
    solver_3d = AzimuthalPoisson3D(masks, cfg, relative_tolerance=1e-13)
    rho_3d = np.broadcast_to(rho_2d[:, :, None], (*grid.node_shape, cfg.n_theta)).copy()
    res_3d = solver_3d.solve(rho_3d, potentials)

    # Every azimuthal plane must match 2D axisymmetric potential and (E_r, E_z) to < 1e-12
    phi_diff = np.max(np.abs(res_3d.phi_v - res_2d.phi_v[:, :, None]))
    er_diff = np.max(np.abs(res_3d.e_r_v_per_m - er_2d[:, :, None]))
    ez_diff = np.max(np.abs(res_3d.e_z_v_per_m - ez_2d[:, :, None]))
    et_max = float(np.max(np.abs(res_3d.e_theta_v_per_m)))

    scale_phi = max(1.0, float(np.max(np.abs(res_2d.phi_v))))
    scale_e = max(1.0, float(np.max(np.abs(ez_2d))))
    assert phi_diff / scale_phi < 1e-12
    assert er_diff / scale_e < 1e-12
    assert ez_diff / scale_e < 1e-12
    assert et_max == 0.0
    assert res_3d.mode_energies_j[0] == pytest.approx(energy_2d, rel=1e-12, abs=0.0)
    assert np.max(res_3d.mode_energies_j[1:]) == 0.0


def test_azimuthal_disabled_config_filters_to_m0():
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 16)
    masks = build_mesh_masks(grid)
    cfg = AzimuthalModeConfig(enabled=False, n_theta=16, max_mode=4)
    solver = AzimuthalPoisson3D(masks, cfg)
    assert solver.active_max_mode == 0

    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    th = cfg.theta_rad
    rho_3d = 1.0e-3 * (1.0 + 0.5 * (rr[:, :, None] / STRAIGHT_GEOMETRY.bore_radius_m) * np.cos(th[None, None, :]))
    res = solver.solve(rho_3d, BoundaryPotentials(100.0, 0.0))
    # All azimuthal planes are identical when enabled=False
    assert np.max(np.abs(res.phi_v - res.phi_v[:, :, :1])) < 1e-14
    assert np.max(np.abs(res.e_theta_v_per_m)) == 0.0


@pytest.mark.parametrize("mode", [1, 2, 3])
def test_azimuthal_poisson_analytic_mode_second_order_convergence_and_regularity(mode: int):
    """Verify phi(r,z,theta) = (r/R)^m * sin(pi*z/L) * cos(m*theta) for m = 1, 2, 3.

    Checks:
      * 2nd-order convergence of phi, E_r, E_theta, E_z under grid refinement
      * Exact axis regularity phi_m(r=0) == 0 identically for m >= 1
      * Exact Parseval mode energy concentration in bin m
    """

    r_max = STRAIGHT_GEOMETRY.bore_radius_m
    length = STRAIGHT_GEOMETRY.length_m
    cfg = AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=4, sector_fraction=1.0)
    theta = cfg.theta_rad

    phi_errors: list[float] = []
    er_errors: list[float] = []
    et_errors: list[float] = []
    ez_errors: list[float] = []

    for nr in (8, 16, 32):
        nz = 2 * nr
        grid = Grid2D(STRAIGHT_GEOMETRY, nr, nz)
        masks = build_mesh_masks(grid)
        rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
        r3 = rr[:, :, None]
        z3 = zz[:, :, None]
        t3 = theta[None, None, :]

        # Exact harmonic in (r, theta): radial and azimuthal Laplacians cancel identically
        sin_z = np.sin(pi * (z3 - STRAIGHT_GEOMETRY.z_min_m) / length)
        cos_z = np.cos(pi * (z3 - STRAIGHT_GEOMETRY.z_min_m) / length)
        cos_mt = np.cos(mode * t3)
        sin_mt = np.sin(mode * t3)
        r_norm = r3 / r_max

        phi_exact = (r_norm**mode) * sin_z * cos_mt
        rho_exact = EPSILON_0_F_PER_M * ((pi / length) ** 2) * phi_exact
        er_exact = -(mode / r_max) * (r_norm ** (mode - 1)) * sin_z * cos_mt
        et_exact = +(mode / r_max) * (r_norm ** (mode - 1)) * sin_z * sin_mt
        ez_exact = -(pi / length) * (r_norm**mode) * cos_z * cos_mt

        dirichlet = masks.dirichlet_node.copy()
        dirichlet[-1, :] = True  # Dirichlet at outer cylindrical wall r = R
        solver = AzimuthalPoisson3D(masks, cfg, dirichlet_mask=dirichlet, relative_tolerance=1e-12)
        res = solver.solve(rho_exact, boundary_phi_3d=phi_exact)

        # Exact axis regularity: phi_m(r=0, z) == 0 identically for all m >= 1
        # (phi_v at r=0 is bounded by ~1e-16 float64 DC roundoff of cos(m*theta)).
        assert np.max(np.abs(res.phi_modes[0, :, 1:])) == 0.0
        assert np.max(np.abs(res.phi_v[0, :, :])) < 1e-15
        assert np.isfinite(res.e_r_v_per_m).all()
        assert np.isfinite(res.e_theta_v_per_m).all()
        assert np.isfinite(res.e_z_v_per_m).all()

        # Interior + axis errors (all plasma nodes)
        phi_errors.append(float(np.max(np.abs(res.phi_v - phi_exact))))
        er_errors.append(float(np.max(np.abs(res.e_r_v_per_m - er_exact))))
        et_errors.append(float(np.max(np.abs(res.e_theta_v_per_m - et_exact))))
        ez_errors.append(float(np.max(np.abs(res.e_z_v_per_m - ez_exact))))

        # Exact Parseval L2 mode energy recovery on the solved 3D potential
        l2_modes = azimuthal_mode_energies(res.phi_v)
        direct_l2 = float(np.mean(np.sum(res.phi_v**2, axis=(0, 1))))
        assert float(np.sum(l2_modes)) == pytest.approx(direct_l2, rel=1e-13, abs=0.0)
        assert l2_modes[mode] == pytest.approx(direct_l2, rel=1e-13, abs=0.0)
        other_mask = np.arange(l2_modes.size) != mode
        assert float(np.max(l2_modes[other_mask])) < 1e-26 * direct_l2

        # Exact physical electrostatic mode energy concentration
        assert res.mode_energies_j[mode] > 0.0
        other_phys = np.arange(res.mode_energies_j.size) != mode
        assert float(np.max(res.mode_energies_j[other_phys])) < 1e-26 * res.mode_energies_j[mode]

    for label, errs in (("phi", phi_errors), ("E_r", er_errors), ("E_theta", et_errors), ("E_z", ez_errors)):
        orders = [np.log2(errs[k] / errs[k + 1]) for k in range(len(errs) - 1)]
        assert all(order > 1.9 for order in orders), f"mode={mode} {label} orders={orders} errs={errs}"


def test_azimuthal_poisson_neumann_wall_and_parseval_superposition():
    """Verify multi-mode superposition with default Neumann wall and exact 3D Parseval energy."""

    r_max = STRAIGHT_GEOMETRY.bore_radius_m
    length = STRAIGHT_GEOMETRY.length_m
    grid = Grid2D(STRAIGHT_GEOMETRY, 16, 32)
    masks = build_mesh_masks(grid)
    cfg = AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=4, sector_fraction=1.0)
    solver = AzimuthalPoisson3D(masks, cfg, relative_tolerance=1e-12)

    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    r_n = rr[:, :, None] / r_max
    sin_z = np.sin(pi * (zz[:, :, None] - STRAIGHT_GEOMETRY.z_min_m) / length)
    th = cfg.theta_rad[None, None, :]

    # Superpose m = 0, 1, 2, 3 with distinct phases and amplitudes; each radial profile has dphi/dr(R) = 0
    amps = {0: 12.0, 1: 5.0, 2: 3.5, 3: 2.0}
    phases = {0: 0.0, 1: 0.3, 2: -0.7, 3: 1.1}
    rho_total = np.zeros((*grid.node_shape, cfg.n_theta), dtype=np.float64)
    single_results = {}

    for m, amp in amps.items():
        if m == 0:
            radial = 1.0 - 0.5 * (r_n**2)
        else:
            radial = (r_n**m) - (m / (m + 2.0)) * (r_n ** (m + 2))
        rho_m = 1.0e-3 * amp * radial * sin_z * np.cos(m * th + phases[m])
        rho_total += rho_m
        single_results[m] = solver.solve(rho_m, BoundaryPotentials(0.0, 0.0))

    res_total = solver.solve(rho_total, BoundaryPotentials(0.0, 0.0))

    # Linear superposition across decoupled modes
    phi_sum = sum(r.phi_v for r in single_results.values())
    assert np.max(np.abs(res_total.phi_v - phi_sum)) < 1e-12 * np.max(np.abs(phi_sum))

    # Mode-by-mode Parseval energy matches isolated single-mode solves
    for m, single in single_results.items():
        assert res_total.mode_energies_j[m] == pytest.approx(single.mode_energies_j[m], rel=1e-12)
    assert res_total.mode_energies_j[4] < 1e-26 * float(np.sum(res_total.mode_energies_j))

    # Direct physical-space 3D electrostatic energy matches sum_m W_m to machine precision
    total_phys_rz = 0.0
    total_phys_th = 0.0
    for k in range(cfg.n_theta):
        phi_k = res_total.phi_v[:, :, k]
        total_phys_rz += 0.5 * float(np.sum(phi_k * apply_operator(masks, phi_k)))
        et_k = res_total.e_theta_v_per_m[:, :, k]
        # Exclude r=0 where geometric_volume_m3 is non-zero; for m>=1 E_theta(r=0) contributes
        # at the single measure-zero axis line, whereas the discrete Helmholtz mass is on i >= 1.
        total_phys_th += 0.5 * float(
            np.sum(EPSILON_0_F_PER_M * masks.geometric_volume_m3[1:, :] * (et_k[1:, :] ** 2))
        )
    direct_energy_3d = (total_phys_rz + total_phys_th) / cfg.n_theta
    assert float(np.sum(res_total.mode_energies_j)) == pytest.approx(direct_energy_3d, rel=1e-12)


def test_azimuthal_sector_fraction_matches_full_cylinder_harmonic():
    """Mode m=1 on a 1/4-cylinder sector matches mode m=4 on the full cylinder."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 12, 24)
    masks = build_mesh_masks(grid)
    dirichlet = masks.dirichlet_node.copy()
    dirichlet[-1, :] = True

    cfg_full = AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=4, sector_fraction=1.0)
    cfg_sec = AzimuthalModeConfig(enabled=True, n_theta=4, max_mode=1, sector_fraction=0.25)

    r_max = STRAIGHT_GEOMETRY.bore_radius_m
    length = STRAIGHT_GEOMETRY.length_m
    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    sin_z = np.sin(pi * zz / length)

    def _analytic(theta_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi = ((rr[:, :, None] / r_max) ** 4) * sin_z[:, :, None] * np.cos(4.0 * theta_arr[None, None, :])
        rho = EPSILON_0_F_PER_M * ((pi / length) ** 2) * phi
        return phi, rho

    phi_full_bc, rho_full = _analytic(cfg_full.theta_rad)
    phi_sec_bc, rho_sec = _analytic(cfg_sec.theta_rad)

    res_full = AzimuthalPoisson3D(masks, cfg_full, dirichlet_mask=dirichlet).solve(
        rho_full, boundary_phi_3d=phi_full_bc
    )
    res_sec = AzimuthalPoisson3D(masks, cfg_sec, dirichlet_mask=dirichlet).solve(
        rho_sec, boundary_phi_3d=phi_sec_bc
    )

    # Quarter-sector nodes coincide with the first 4 azimuthal nodes of the 16-node full cylinder
    assert np.max(np.abs(res_sec.phi_v - res_full.phi_v[:, :, :4])) < 1e-13
    assert np.max(np.abs(res_sec.e_theta_v_per_m - res_full.e_theta_v_per_m[:, :, :4])) < 1e-10
    assert res_sec.mode_energies_j[1] == pytest.approx(0.25 * res_full.mode_energies_j[4], rel=1e-12)


# ---------------------------------------------------------------------------
# 3D Trilinear Deposit & Gather
# ---------------------------------------------------------------------------


def test_trilinear_deposit_gather_conservation_wraparound_and_adjoint():
    grid = Grid2D(STRAIGHT_GEOMETRY, 10, 20)
    masks = build_mesh_masks(grid)
    rng = np.random.default_rng(123)
    n_theta = 12
    sector = 0.5
    theta_span = 2.0 * pi * sector
    n_part = 2500

    r_p = rng.uniform(0.0, STRAIGHT_GEOMETRY.bore_radius_m, size=n_part)
    z_p = rng.uniform(STRAIGHT_GEOMETRY.z_min_m, STRAIGHT_GEOMETRY.z_max_m, size=n_part)
    # Include negative angles, > 2*pi angles, and angles right across the periodic seam
    theta_p = rng.uniform(-2.0 * theta_span, 3.0 * theta_span, size=n_part)
    theta_p[:5] = np.array([-1.0e-12, 0.0, theta_span - 1.0e-12, theta_span, -theta_span + 1.0e-12])
    q_p = rng.uniform(-2.0e-15, 2.0e-15, size=n_part)

    q_3d = deposit_charge_3d_cpu(grid, r_p, z_p, theta_p, q_p, n_theta=n_theta, sector_fraction=sector)
    assert q_3d.shape == (*grid.node_shape, n_theta)

    # Exact total charge conservation
    assert float(q_3d.sum()) == pytest.approx(float(q_p.sum()), rel=1e-14, abs=1e-28)

    # Exact periodic wraparound invariance under +/- integer multiples of theta_span
    shifts = rng.integers(-5, 6, size=n_part) * theta_span
    q_3d_shifted = deposit_charge_3d_cpu(
        grid, r_p, z_p, theta_p + shifts, q_p, n_theta=n_theta, sector_fraction=sector
    )
    assert np.max(np.abs(q_3d_shifted - q_3d)) < 1e-13 * np.max(np.abs(q_3d))

    # Fixed-point order independence
    q_scalar = -1.602e-13
    perm = rng.permutation(n_part)
    q_fp_a = deposit_charge_3d_cpu(
        grid, r_p, z_p, theta_p, q_scalar, n_theta=n_theta, sector_fraction=sector, fixed_point=True
    )
    q_fp_b = deposit_charge_3d_cpu(
        grid, r_p[perm], z_p[perm], theta_p[perm], q_scalar, n_theta=n_theta, sector_fraction=sector, fixed_point=True
    )
    assert np.array_equal(q_fp_a, q_fp_b)
    assert float(q_fp_a.sum()) == pytest.approx(n_part * q_scalar, rel=1e-11)

    # Exact reduction of theta-summed 3D deposit to 2D bilinear deposit
    species = electron_species(macro_weight=1.0e6)
    p2d = ParticleArrays(r_p, z_p, np.zeros(n_part), np.zeros(n_part), np.zeros(n_part))
    q_2d_ref = deposit_node_charge(masks, species, p2d, fixed_point=False)
    q_3d_spec = deposit_charge_3d_cpu(
        grid, r_p, z_p, theta_p, species.charge_c * species.macro_weight, n_theta=n_theta, sector_fraction=sector
    )
    assert np.max(np.abs(q_3d_spec.sum(axis=-1) - q_2d_ref)) < 1e-13 * np.max(np.abs(q_2d_ref))

    # Exact adjoint identity: <deposit(q), F> == sum_p q_p * gather(F)_p
    f_r = rng.standard_normal((*grid.node_shape, n_theta))
    f_t = rng.standard_normal((*grid.node_shape, n_theta))
    f_z = rng.standard_normal((*grid.node_shape, n_theta))
    gr, gt, gz = gather_field_3d_cpu(grid, f_r, f_t, f_z, r_p, z_p, theta_p, sector_fraction=sector)
    for field, gathered in ((f_r, gr), (f_t, gt), (f_z, gz)):
        lhs = float(np.sum(q_3d * field))
        rhs = float(np.sum(q_p * gathered))
        assert lhs == pytest.approx(rhs, rel=1e-13, abs=1e-26)

    # Periodic gather invariance across seam
    gr_s, gt_s, gz_s = gather_field_3d_cpu(grid, f_r, f_t, f_z, r_p, z_p, theta_p + shifts, sector_fraction=sector)
    assert np.max(np.abs(gr_s - gr)) < 1e-13
    assert np.max(np.abs(gt_s - gt)) < 1e-13
    assert np.max(np.abs(gz_s - gz)) < 1e-13

    # Exact linear function interpolation in (r, z) independent of theta
    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    linear_3d = np.broadcast_to((2.5 * rr - 7.0 * zz + 1.25)[:, :, None], (*grid.node_shape, n_theta)).copy()
    interp_lin = gather_scalar_3d_cpu(grid, linear_3d, r_p, z_p, theta_p, sector_fraction=sector)
    assert np.max(np.abs(interp_lin - (2.5 * r_p - 7.0 * z_p + 1.25))) < 1e-14


def test_deposited_3d_charge_uniform_in_theta_matches_2d_poisson():
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 16)
    masks = build_mesh_masks(grid)
    cfg = AzimuthalModeConfig(enabled=True, n_theta=8, max_mode=3, sector_fraction=1.0)
    rng = np.random.default_rng(7)
    n_base = 200
    r_base = rng.uniform(0.1 * grid.dr_m, STRAIGHT_GEOMETRY.bore_radius_m - 0.1 * grid.dr_m, size=n_base)
    z_base = rng.uniform(0.1 * grid.dz_m, STRAIGHT_GEOMETRY.z_max_m - 0.1 * grid.dz_m, size=n_base)

    # Replicate each (r, z) particle uniformly across all n_theta planes
    r_all = np.repeat(r_base, cfg.n_theta)
    z_all = np.repeat(z_base, cfg.n_theta)
    theta_all = np.tile(cfg.theta_rad, n_base)
    species = xenon_ion_species(macro_weight=1.0e5)
    q_each = species.charge_c * species.macro_weight

    q_3d = deposit_charge_3d_cpu(grid, r_all, z_all, theta_all, q_each, n_theta=cfg.n_theta)
    res_3d = AzimuthalPoisson3D(masks, cfg, relative_tolerance=1e-13).solve_deposited_charge(
        q_3d, BoundaryPotentials(200.0, 0.0)
    )

    p2d = ParticleArrays(r_all, z_all, np.zeros_like(r_all), np.zeros_like(r_all), np.zeros_like(r_all))
    q_2d = deposit_node_charge(masks, species, p2d, fixed_point=False)
    source_2d = q_2d * masks.charge_to_source
    res_2d = Poisson2D(masks, PoissonConfig2D(method="direct", relative_tolerance=1e-13)).solve(
        source_2d, BoundaryPotentials(200.0, 0.0)
    )
    assert np.max(np.abs(res_3d.phi_v - res_2d.phi_v[:, :, None])) < 1e-11


# ---------------------------------------------------------------------------
# AxialDomainDecomposition: migration, charge fold, field halo & load balance
# ---------------------------------------------------------------------------


def _make_random_particles(
    rng: np.random.Generator,
    grid: Grid2D,
    count: int,
    *,
    with_optional: bool = True,
) -> tuple[ParticleArrays, dict[str, np.ndarray]]:
    r = rng.uniform(0.0, grid.geometry.bore_radius_m, size=count)
    z = rng.uniform(grid.geometry.z_min_m, grid.geometry.z_max_m, size=count)
    vr = rng.standard_normal(count) * 1.0e5
    vt = rng.standard_normal(count) * 1.0e5
    vz = rng.standard_normal(count) * 1.0e5
    q_state = rng.integers(1, 3, size=count, dtype=np.int32) if with_optional else None
    w_mult = rng.uniform(0.5, 2.0, size=count) if with_optional else None
    particles = ParticleArrays(r, z, vr, vt, vz, charge_state=q_state, weight_mult=w_mult)
    extra = {
        "particle_id": np.arange(count, dtype=np.int64),
        "theta_rad": rng.uniform(0.0, 2.0 * pi, size=count),
    }
    return particles, extra


@pytest.mark.parametrize("num_ranks", [2, 4, 8])
def test_particle_migration_exact_conservation_across_ranks(num_ranks: int):
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 64)
    cfg = DomainDecompConfig(num_ranks=num_ranks, halo_cells=2)
    decomp = AxialDomainDecomposition(grid, cfg)
    rng = np.random.default_rng(100 + num_ranks)

    particles, extra = _make_random_particles(rng, grid, 4000, with_optional=True)
    # Place edge particles directly on internal split planes and outside anode/exit boundaries
    split_z = decomp.split_planes_z_m
    particles.z_m[: split_z.size] = split_z
    particles.z_m[split_z.size] = grid.geometry.z_min_m - 1.0e-6
    particles.z_m[split_z.size + 1] = grid.geometry.z_max_m + 1.0e-6

    # Initially scramble particles onto arbitrary wrong ranks so every pair (src, dst) migrates
    rank_particles: list[ParticleArrays] = []
    rank_extra: list[dict[str, np.ndarray]] = []
    wrong_owner = rng.integers(0, num_ranks, size=particles.count)
    for r in range(num_ranks):
        m = wrong_owner == r
        rank_particles.append(particles.select(m))
        rank_extra.append({k: v[m].copy() for k, v in extra.items()})

    mig = decomp.migrate_particles(rank_particles, extra_fields=rank_extra)
    assert mig.migrated_count > 0
    assert mig.extra_fields is not None
    assert int(mig.transfer_matrix.sum()) == particles.count

    # Verify every particle landed on its exact owner rank and total count is conserved
    total_after = sum(rp.count for rp in mig.rank_particles)
    assert total_after == particles.count
    for r, rp in enumerate(mig.rank_particles):
        if rp.count > 0:
            assert np.all(decomp.owner_rank(rp.z_m) == r)

    # Reconstruct full multiset sorted by particle_id and verify bit-for-bit equality
    all_ids = np.concatenate([ef["particle_id"] for ef in mig.extra_fields])
    order = np.argsort(all_ids)
    assert np.array_equal(all_ids[order], extra["particle_id"])
    assert np.array_equal(np.concatenate([rp.r_m for rp in mig.rank_particles])[order], particles.r_m)
    assert np.array_equal(np.concatenate([rp.z_m for rp in mig.rank_particles])[order], particles.z_m)
    assert np.array_equal(np.concatenate([rp.vr_m_per_s for rp in mig.rank_particles])[order], particles.vr_m_per_s)
    assert np.array_equal(np.concatenate([rp.vt_m_per_s for rp in mig.rank_particles])[order], particles.vt_m_per_s)
    assert np.array_equal(np.concatenate([rp.vz_m_per_s for rp in mig.rank_particles])[order], particles.vz_m_per_s)
    assert np.array_equal(
        np.concatenate([rp.charge_state for rp in mig.rank_particles])[order],  # type: ignore[arg-type]
        particles.charge_state,  # type: ignore[arg-type]
    )
    assert np.array_equal(
        np.concatenate([rp.weight_mult for rp in mig.rank_particles])[order],  # type: ignore[arg-type]
        particles.weight_mult,  # type: ignore[arg-type]
    )
    assert np.array_equal(
        np.concatenate([ef["theta_rad"] for ef in mig.extra_fields])[order],
        extra["theta_rad"],
    )


@pytest.mark.parametrize("num_ranks", [2, 4, 8])
def test_charge_halo_fold_exact_parity_2d_and_3d(num_ranks: int):
    grid = Grid2D(STRAIGHT_GEOMETRY, 10, 48)
    masks = build_mesh_masks(grid)
    cfg = DomainDecompConfig(num_ranks=num_ranks, halo_cells=2)
    decomp = AxialDomainDecomposition(grid, cfg)
    rng = np.random.default_rng(200 + num_ranks)
    species = electron_species(macro_weight=1.0e6)

    particles, extra = _make_random_particles(rng, grid, 3000, with_optional=True)
    rank_particles, rank_extra = decomp.partition_particles(particles, extra_fields=extra)
    assert rank_extra is not None

    # 2D float64 parity (< 1e-14 relative)
    q_global_2d = deposit_node_charge(masks, species, particles, fixed_point=False)
    local_q_2d = [decomp.deposit_local_charge_2d(r, species, rank_particles[r], fixed_point=False) for r in range(num_ranks)]
    folded_2d = decomp.fold_charge_halos(local_q_2d)
    assembled_2d = decomp.assemble_global_field(folded_2d)
    scale_2d = max(1.0e-30, float(np.max(np.abs(q_global_2d))))
    assert float(np.max(np.abs(assembled_2d - q_global_2d))) / scale_2d < 1e-14
    # Zero double-counting when summing across all rank buffers
    assert float(sum(arr.sum() for arr in folded_2d)) == pytest.approx(float(q_global_2d.sum()), rel=1e-14)

    # 2D fixed-point parity (<= 1 ULP float64 scaling difference on shared interfaces)
    q_global_fp = deposit_node_charge(masks, species, particles, fixed_point=True)
    local_q_fp = [decomp.deposit_local_charge_2d(r, species, rank_particles[r], fixed_point=True) for r in range(num_ranks)]
    assembled_fp = decomp.assemble_global_field(decomp.fold_charge_halos(local_q_fp))
    assert float(np.max(np.abs(assembled_fp - q_global_fp))) / scale_2d < 1e-15

    # 3D trilinear parity (< 1e-14 relative)
    n_theta = 8
    q_each = species.charge_c * species.macro_weight
    q_global_3d = deposit_charge_3d_cpu(grid, particles.r_m, particles.z_m, extra["theta_rad"], q_each, n_theta=n_theta)
    local_q_3d = [
        decomp.deposit_local_charge_3d(
            r, rank_particles[r].r_m, rank_particles[r].z_m, rank_extra[r]["theta_rad"], q_each, n_theta=n_theta
        )
        for r in range(num_ranks)
    ]
    folded_3d = decomp.fold_charge_halos(local_q_3d)
    assembled_3d = decomp.assemble_global_field(folded_3d)
    scale_3d = max(1.0e-30, float(np.max(np.abs(q_global_3d))))
    assert float(np.max(np.abs(assembled_3d - q_global_3d))) / scale_3d < 1e-14


def test_charge_halo_fold_deep_ghost_deposits_both_sides():
    """Verify additive folding of wide-stencil (e.g. TSC) deposits extending into both halos."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 6, 32)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=4, halo_cells=2))
    rng = np.random.default_rng(77)

    # Construct synthetic local deposits with non-zero entries in EVERY local cell (including all halos)
    local_q = [rng.standard_normal((grid.radial_cells + 1, decomp.slab(r).local_node_count)) for r in range(4)]

    # Direct global oracle by scattering-adding each local slab into a global array
    expected = np.zeros(grid.node_shape, dtype=np.float64)
    for r in range(4):
        expected[:, decomp.slab(r).global_local_slice] += local_q[r]

    folded = decomp.fold_charge_halos(local_q, sync_halos=False)
    assembled = decomp.assemble_global_field(folded)
    assert np.max(np.abs(assembled - expected)) < 1e-14

    # With sync_halos=True, every rank's full local buffer (including halos) matches expected
    folded_synced = decomp.fold_charge_halos(local_q, sync_halos=True)
    expected_scattered = decomp.scatter_global_field(expected)
    for r in range(4):
        assert np.max(np.abs(folded_synced[r] - expected_scattered[r])) < 1e-14


@pytest.mark.parametrize("num_ranks", [2, 4, 8])
def test_field_halo_exchange_exact_parity_2d_and_3d(num_ranks: int):
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 48)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=num_ranks, halo_cells=2))
    rng = np.random.default_rng(300 + num_ranks)

    for global_field in (
        rng.standard_normal(grid.node_shape),
        rng.standard_normal((*grid.node_shape, 6)),
    ):
        expected_local = decomp.scatter_global_field(global_field)
        # Corrupt all non-canonical halo and interface entries on every rank
        corrupted = []
        for r in range(num_ranks):
            buf = np.full_like(expected_local[r], -999.0)
            s = decomp.slab(r)
            buf[:, s.canonical_local_slice, ...] = expected_local[r][:, s.canonical_local_slice, ...]
            corrupted.append(buf)

        exchanged = decomp.exchange_field_halos(corrupted)
        for r in range(num_ranks):
            assert np.array_equal(exchanged[r], expected_local[r])
        assert np.array_equal(decomp.assemble_global_field(exchanged), global_field)


@pytest.mark.parametrize("num_ranks", [2, 4, 8])
def test_dynamic_load_balancer_converges_skewed_distribution_under_5_percent(num_ranks: int):
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 128)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=num_ranks, halo_cells=2))
    rng = np.random.default_rng(400 + num_ranks)
    n_part = 24_000

    # Strongly skewed exponential + peaked bimodal particle distribution near anode/ionization zone
    z_min = grid.geometry.z_min_m
    length = grid.geometry.length_m
    n_exp = int(0.75 * n_part)
    n_peak = n_part - n_exp
    z_exp = z_min + np.clip(rng.exponential(scale=0.18 * length, size=n_exp), 0.0, length * (1.0 - 1e-12))
    z_peak = z_min + np.clip(
        rng.normal(loc=0.65 * length, scale=0.05 * length, size=n_peak), 0.0, length * (1.0 - 1e-12)
    )
    z_all = np.concatenate((z_exp, z_peak))
    r_all = rng.uniform(0.0, grid.geometry.bore_radius_m, size=n_part)
    zeros = np.zeros(n_part, dtype=np.float64)
    particles = ParticleArrays(r_all, z_all, zeros, zeros, zeros)

    rank_particles, _ = decomp.partition_particles(particles)
    result = decomp.rebalance_and_migrate(rank_particles, min_slab_cells=2)

    assert result.imbalance_before > 0.30
    assert result.imbalance_after < 0.05, (
        f"num_ranks={num_ranks} imbalance_after={result.imbalance_after:.4f} "
        f"counts={result.counts_after} splits={result.new_splits}"
    )
    assert int(result.counts_after.sum()) == n_part
    for r, rp in enumerate(result.migration.rank_particles):
        if rp.count > 0:
            assert np.all(decomp.owner_rank(rp.z_m) == r)

    # Also verify incremental damped rebalancing (max_shift_cells=4) converges to < 5% imbalance
    decomp_inc = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=num_ranks, halo_cells=2))
    rp_inc, _ = decomp_inc.partition_particles(particles)
    for _ in range(30):
        step_res = decomp_inc.rebalance_and_migrate(rp_inc, min_slab_cells=2, max_shift_cells=4)
        rp_inc = step_res.migration.rank_particles
        if step_res.imbalance_after < 0.05:
            break
    assert load_imbalance([rp.count for rp in rp_inc]) < 0.05
    assert sum(rp.count for rp in rp_inc) == n_part


def test_communicator_telemetry_and_nccl_stub_contract():
    comm = LocalInMemoryCommunicator(4)
    grid = Grid2D(STRAIGHT_GEOMETRY, 4, 16)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=4, halo_cells=2), communicator=comm)

    field = np.ones(grid.node_shape, dtype=np.float64)
    local = decomp.scatter_global_field(field)
    decomp.exchange_field_halos(local)
    stats = comm.stats()
    assert stats["backend"] == "local_in_memory"
    assert stats["neighbor_exchanges"] == 1
    assert int(stats["bytes_transferred"]) > 0

    # NCCL stub reports capabilities cleanly and fails closed on uninitialized collectives
    for backend in ("torch_nccl", "cupy_nccl"):
        stub = NCCLCommunicatorStub(4, backend=backend, rank=0, device_id=0)  # type: ignore[arg-type]
        caps = stub.capabilities()
        assert caps["backend"] == backend
        assert caps["world_size"] == 4
        assert "neighbor_exchange" in caps["collectives"]  # type: ignore[operator]
        with pytest.raises(PIC2DDeviceError):
            stub.send_recv_neighbors([None] * 4, [None] * 4)
        with pytest.raises(PIC2DDeviceError):
            stub.alltoall_particles([{}] * 4)
        with pytest.raises(PIC2DDeviceError):
            stub.allreduce_sum([np.zeros(2)] * 4)
        with pytest.raises(PIC2DDeviceError):
            stub.allgather_scalars([0.0] * 4)


def test_azimuthal_poisson_with_dielectric_wall_m0_parity_and_3d_modes():
    grid = Grid2D(CFT_GEOMETRY, 12, 48)
    diel = DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0)
    masks = build_mesh_masks(grid, dielectric=diel)
    rng = np.random.default_rng(99)

    rho_2d = np.zeros(grid.node_shape, dtype=np.float64)
    rho_2d[masks.plasma_node] = 1.0e-3 * rng.standard_normal(int(np.count_nonzero(masks.plasma_node)))
    potentials = BoundaryPotentials(250.0, 0.0)

    source_2d = np.where(masks.plasma_node, rho_2d * masks.geometric_volume_m3, 0.0)
    res_2d = Poisson2D(masks, PoissonConfig2D(method="direct", relative_tolerance=1e-13)).solve(
        source_2d, potentials
    )

    cfg = AzimuthalModeConfig(enabled=True, n_theta=8, max_mode=2, sector_fraction=1.0)
    solver = AzimuthalPoisson3D(masks, cfg, relative_tolerance=1e-13)
    rho_3d = np.broadcast_to(rho_2d[:, :, None], (*grid.node_shape, cfg.n_theta)).copy()
    res_m0 = solver.solve(rho_3d, potentials)
    assert np.max(np.abs(res_m0.phi_v - res_2d.phi_v[:, :, None])) < 1e-11

    # Add an m=1 azimuthal spoke perturbation and verify exact axis regularity & positive mode-1 energy
    rr, _ = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    rho_spoke = rho_3d + np.where(
        masks.plasma_node[:, :, None],
        5.0e-4 * (rr[:, :, None] / CFT_GEOMETRY.max_radius_m) * np.cos(cfg.theta_rad[None, None, :]),
        0.0,
    )
    res_spoke = solver.solve(rho_spoke, potentials)
    assert np.max(np.abs(res_spoke.phi_modes[0, :, 1:])) == 0.0
    assert res_spoke.mode_energies_j[1] > 0.0
    assert res_spoke.max_mode_residual_l2 < 1e-12


def test_single_rank_domain_decomp_passthrough():
    grid = Grid2D(STRAIGHT_GEOMETRY, 6, 16)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=1, halo_cells=2))
    assert decomp.z_splits == (0, 16)
    rng = np.random.default_rng(11)
    field = rng.standard_normal(grid.node_shape)
    scattered = decomp.scatter_global_field(field)
    assert len(scattered) == 1
    assert np.array_equal(decomp.exchange_field_halos(scattered)[0], field)
    assert np.array_equal(decomp.fold_charge_halos(scattered)[0], field)
    assert np.array_equal(decomp.assemble_global_field(scattered), field)

    particles, extra = _make_random_particles(rng, grid, 50)
    mig = decomp.migrate_particles([particles], extra_fields=[extra])
    assert mig.migrated_count == 0
    assert mig.rank_particles[0].count == 50
    reb = decomp.rebalance_and_migrate([particles])
    assert reb.new_splits == (0, 16)
    assert reb.imbalance_after == 0.0


# ---------------------------------------------------------------------------
# W6: Direct Real GEMM Azimuthal Fourier Transform parity & benchmark
# ---------------------------------------------------------------------------


def test_azimuthal_gemm_backend_selection_and_validation():
    grid = Grid2D(STRAIGHT_GEOMETRY, 6, 12)
    masks = build_mesh_masks(grid)

    # Auto selects GEMM when 2 * active_max_mode + 1 < n_theta
    s_auto_gemm = AzimuthalPoisson3D(
        masks, AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=4), transform_backend="auto"
    )
    assert s_auto_gemm.resolved_transform_backend == "gemm"
    assert s_auto_gemm._fwd_mat.shape == (16, 9)
    assert s_auto_gemm._inv_mat.shape == (9, 16)
    assert s_auto_gemm._dtheta_inv_mat.shape == (9, 16)

    # Auto falls back to rfft at even Nyquist (2 * 8 + 1 >= 16) and odd Nyquist (2 * 7 + 1 >= 15)
    s_auto_nyq_even = AzimuthalPoisson3D(
        masks, AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=8), transform_backend="auto"
    )
    assert s_auto_nyq_even.resolved_transform_backend == "rfft"
    assert s_auto_nyq_even._fwd_mat.shape == (16, 16)

    s_auto_nyq_odd = AzimuthalPoisson3D(
        masks, AzimuthalModeConfig(enabled=True, n_theta=15, max_mode=7), transform_backend="auto"
    )
    assert s_auto_nyq_odd.resolved_transform_backend == "rfft"
    assert s_auto_nyq_odd._fwd_mat.shape == (15, 15)

    # Explicit overrides honored regardless of Nyquist
    s_force_gemm = AzimuthalPoisson3D(
        masks, AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=8), transform_backend="gemm"
    )
    assert s_force_gemm.resolved_transform_backend == "gemm"

    s_force_rfft = AzimuthalPoisson3D(
        masks, AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=4), transform_backend="rfft"
    )
    assert s_force_rfft.resolved_transform_backend == "rfft"

    # Invalid backend raises PIC2DValidationError
    with pytest.raises(PIC2DValidationError):
        AzimuthalPoisson3D(
            masks,
            AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=4),
            transform_backend="dct",  # type: ignore[arg-type]
        )
    with pytest.raises(PIC2DValidationError):
        azimuthal_mode_energies(
            np.zeros((*grid.node_shape, 16)),
            max_mode=4,
            transform_backend="dct",  # type: ignore[arg-type]
        )


def _rel_or_abs_err(a: np.ndarray, b: np.ndarray) -> float:
    scale = float(np.max(np.abs(b)))
    diff = float(np.max(np.abs(a - b)))
    return diff if scale == 0.0 else diff / scale


@pytest.mark.parametrize("n_theta", [1, 2, 15, 16, 31, 32, 64])
@pytest.mark.parametrize("sector_fraction", [1.0, 0.25])
def test_azimuthal_gemm_vs_rfft_exact_parity(n_theta: int, sector_fraction: float):
    """Verify < 1e-13 parity between GEMM and rfft across even/odd n_theta, modes, and sectors."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 16)
    masks = build_mesh_masks(grid)
    dirichlet = masks.dirichlet_node.copy()
    dirichlet[-1, :] = True

    nyquist = n_theta // 2
    candidate_modes = sorted({m for m in (0, 1, 4, nyquist) if m <= nyquist})

    rng = np.random.default_rng(10_000 + 37 * n_theta + (0 if sector_fraction == 1.0 else 7))
    rho_3d = 1.0e-3 * rng.standard_normal((*grid.node_shape, n_theta))
    bc_3d = 50.0 * rng.standard_normal((*grid.node_shape, n_theta))
    extra_3d = 1.0e-12 * rng.standard_normal((*grid.node_shape, n_theta))
    raw_phi = rng.standard_normal((*grid.node_shape, n_theta))

    for max_mode in candidate_modes:
        cfg = AzimuthalModeConfig(
            enabled=True,
            n_theta=n_theta,
            max_mode=max_mode,
            sector_fraction=sector_fraction,
        )
        solver_gemm = AzimuthalPoisson3D(
            masks,
            cfg,
            dirichlet_mask=dirichlet,
            relative_tolerance=1e-12,
            transform_backend="gemm",
        )
        solver_rfft = AzimuthalPoisson3D(
            masks,
            cfg,
            dirichlet_mask=dirichlet,
            relative_tolerance=1e-12,
            transform_backend="rfft",
        )

        # Direct forward/inverse transform matrix parity against np.fft.rfft / irfft (< 1e-14)
        flat_raw = raw_phi.reshape(-1, n_theta)
        packed_raw = (flat_raw @ solver_gemm._fwd_mat).reshape(*grid.node_shape, solver_gemm._n_basis)
        unpacked_raw = solver_gemm._unpack_modes(packed_raw)
        rfft_raw = (
            raw_phi.astype(np.complex128) if n_theta == 1 else np.fft.rfft(raw_phi, axis=-1)
        )
        assert _rel_or_abs_err(unpacked_raw, rfft_raw[:, :, : max_mode + 1]) < 1e-14

        rfft_trunc = rfft_raw.copy()
        if max_mode + 1 < rfft_trunc.shape[2]:
            rfft_trunc[:, :, max_mode + 1 :] = 0.0
        irfft_raw = (
            rfft_trunc[:, :, :1].real if n_theta == 1 else np.fft.irfft(rfft_trunc, n=n_theta, axis=-1)
        )
        gemm_inv_raw = solver_gemm._inverse_theta_packed(packed_raw, solver_gemm._inv_mat)
        assert _rel_or_abs_err(gemm_inv_raw, irfft_raw) < 1e-14

        # Full 3D solve with 3D Dirichlet BCs + extra nodal source
        res_g = solver_gemm.solve(rho_3d, boundary_phi_3d=bc_3d, extra_source_3d=extra_3d)
        res_r = solver_rfft.solve(rho_3d, boundary_phi_3d=bc_3d, extra_source_3d=extra_3d)

        assert _rel_or_abs_err(res_g.phi_v, res_r.phi_v) < 1e-13
        assert _rel_or_abs_err(res_g.e_r_v_per_m, res_r.e_r_v_per_m) < 1e-13
        assert _rel_or_abs_err(res_g.e_theta_v_per_m, res_r.e_theta_v_per_m) < 1e-13
        assert _rel_or_abs_err(res_g.e_z_v_per_m, res_r.e_z_v_per_m) < 1e-13
        assert _rel_or_abs_err(res_g.phi_modes, res_r.phi_modes) < 1e-13
        assert _rel_or_abs_err(res_g.mode_energies_j, res_r.mode_energies_j) < 1e-13

        # Direct electric_field_3d parity on unfiltered 3D potential
        er_g, et_g, ez_g = solver_gemm.electric_field_3d(raw_phi)
        er_r, et_r, ez_r = solver_rfft.electric_field_3d(raw_phi)
        assert _rel_or_abs_err(er_g, er_r) < 1e-13
        assert _rel_or_abs_err(et_g, et_r) < 1e-13
        assert _rel_or_abs_err(ez_g, ez_r) < 1e-13

        # azimuthal_mode_energies parity (both L2 spectral power and physical electrostatic energy)
        l2_g = azimuthal_mode_energies(
            raw_phi, sector_fraction=sector_fraction, max_mode=max_mode, transform_backend="gemm"
        )
        l2_r = azimuthal_mode_energies(
            raw_phi, sector_fraction=sector_fraction, max_mode=max_mode, transform_backend="rfft"
        )
        assert _rel_or_abs_err(l2_g, l2_r) < 1e-13

        phys_g = azimuthal_mode_energies(
            res_g.phi_v,
            masks=masks,
            sector_fraction=sector_fraction,
            max_mode=max_mode,
            transform_backend="gemm",
        )
        phys_r = azimuthal_mode_energies(
            res_r.phi_v,
            masks=masks,
            sector_fraction=sector_fraction,
            max_mode=max_mode,
            transform_backend="rfft",
        )
        assert _rel_or_abs_err(phys_g, phys_r) < 1e-13
        assert _rel_or_abs_err(phys_g, res_g.mode_energies_j) < 1e-13


def test_azimuthal_gemm_vs_rfft_cft_dielectric_parity():
    """Verify < 1e-13 GEMM vs rfft parity on stepped CFT geometry with dielectric wall."""

    grid = Grid2D(CFT_GEOMETRY, 12, 36)
    diel = DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0)
    masks = build_mesh_masks(grid, dielectric=diel)
    cfg = AzimuthalModeConfig(enabled=True, n_theta=16, max_mode=4, sector_fraction=1.0)
    rng = np.random.default_rng(2026)
    rho_3d = 1.0e-3 * rng.standard_normal((*grid.node_shape, cfg.n_theta))
    pots = BoundaryPotentials(anode_v=250.0, exit_v=10.0)

    res_g = AzimuthalPoisson3D(masks, cfg, relative_tolerance=1e-12, transform_backend="gemm").solve(
        rho_3d, pots
    )
    res_r = AzimuthalPoisson3D(masks, cfg, relative_tolerance=1e-12, transform_backend="rfft").solve(
        rho_3d, pots
    )

    assert _rel_or_abs_err(res_g.phi_v, res_r.phi_v) < 1e-13
    assert _rel_or_abs_err(res_g.e_r_v_per_m, res_r.e_r_v_per_m) < 1e-13
    assert _rel_or_abs_err(res_g.e_theta_v_per_m, res_r.e_theta_v_per_m) < 1e-13
    assert _rel_or_abs_err(res_g.e_z_v_per_m, res_r.e_z_v_per_m) < 1e-13
    assert _rel_or_abs_err(res_g.mode_energies_j, res_r.mode_energies_j) < 1e-13


def test_azimuthal_gemm_speedup_benchmark_32x64x64():
    """Benchmark Direct Real GEMM vs rfft on 32x64x64 (max_mode=4) and confirm speedup."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 32, 64)
    masks = build_mesh_masks(grid)
    cfg = AzimuthalModeConfig(enabled=True, n_theta=64, max_mode=4, sector_fraction=1.0)
    solver_gemm = AzimuthalPoisson3D(masks, cfg, relative_tolerance=1e-12, transform_backend="gemm")
    solver_rfft = AzimuthalPoisson3D(masks, cfg, relative_tolerance=1e-12, transform_backend="rfft")

    rng = np.random.default_rng(64)
    rho_3d = 1.0e-3 * rng.standard_normal((*grid.node_shape, cfg.n_theta))
    pots = BoundaryPotentials(anode_v=200.0, exit_v=0.0)

    # Warmup & parity check
    res_g = solver_gemm.solve(rho_3d, pots)
    res_r = solver_rfft.solve(rho_3d, pots)
    err_phi = _rel_or_abs_err(res_g.phi_v, res_r.phi_v)
    err_er = _rel_or_abs_err(res_g.e_r_v_per_m, res_r.e_r_v_per_m)
    err_et = _rel_or_abs_err(res_g.e_theta_v_per_m, res_r.e_theta_v_per_m)
    err_ez = _rel_or_abs_err(res_g.e_z_v_per_m, res_r.e_z_v_per_m)
    err_en = _rel_or_abs_err(res_g.mode_energies_j, res_r.mode_energies_j)
    assert max(err_phi, err_er, err_et, err_ez, err_en) < 1e-13

    n_solve = 25
    t0 = time.perf_counter()
    for _ in range(n_solve):
        solver_gemm.solve(rho_3d, pots)
    t_solve_gemm = (time.perf_counter() - t0) / n_solve

    t0 = time.perf_counter()
    for _ in range(n_solve):
        solver_rfft.solve(rho_3d, pots)
    t_solve_rfft = (time.perf_counter() - t0) / n_solve

    n_efield = 30
    t0 = time.perf_counter()
    for _ in range(n_efield):
        solver_gemm.electric_field_3d(res_g.phi_v)
    t_efield_gemm = (time.perf_counter() - t0) / n_efield

    t0 = time.perf_counter()
    for _ in range(n_efield):
        solver_rfft.electric_field_3d(res_r.phi_v)
    t_efield_rfft = (time.perf_counter() - t0) / n_efield

    n_energy = 40
    t0 = time.perf_counter()
    for _ in range(n_energy):
        azimuthal_mode_energies(res_g.phi_v, max_mode=4, transform_backend="gemm")
    t_energy_gemm = (time.perf_counter() - t0) / n_energy

    t0 = time.perf_counter()
    for _ in range(n_energy):
        azimuthal_mode_energies(res_r.phi_v, max_mode=4, transform_backend="rfft")
    t_energy_rfft = (time.perf_counter() - t0) / n_energy

    n_xform = 80
    flat_rho = rho_3d.reshape(-1, cfg.n_theta)
    t0 = time.perf_counter()
    for _ in range(n_xform):
        p = flat_rho @ solver_gemm._fwd_mat
        _ = (p @ solver_gemm._inv_mat).reshape(rho_3d.shape)
    t_xform_gemm = (time.perf_counter() - t0) / n_xform

    t0 = time.perf_counter()
    for _ in range(n_xform):
        fm = np.fft.rfft(rho_3d, axis=-1)
        fm[:, :, 5:] = 0.0
        _ = np.fft.irfft(fm, n=cfg.n_theta, axis=-1)
    t_xform_rfft = (time.perf_counter() - t0) / n_xform

    solve_speedup = t_solve_rfft / t_solve_gemm
    efield_speedup = t_efield_rfft / t_efield_gemm
    energy_speedup = t_energy_rfft / t_energy_gemm
    xform_speedup = t_xform_rfft / t_xform_gemm

    print(
        "\n[W6 GEMM vs rfft benchmark 32x64x64, max_mode=4]\n"
        f"  parity:    phi={err_phi:.2e} E_r={err_er:.2e} E_theta={err_et:.2e} "
        f"E_z={err_ez:.2e} energies={err_en:.2e}\n"
        f"  fwd+inv:   GEMM={t_xform_gemm * 1e3:.3f} ms vs rfft={t_xform_rfft * 1e3:.3f} ms "
        f"({xform_speedup:.2f}x)\n"
        f"  efield_3d: GEMM={t_efield_gemm * 1e3:.3f} ms vs rfft={t_efield_rfft * 1e3:.3f} ms "
        f"({efield_speedup:.2f}x)\n"
        f"  energies:  GEMM={t_energy_gemm * 1e3:.3f} ms vs rfft={t_energy_rfft * 1e3:.3f} ms "
        f"({energy_speedup:.2f}x)\n"
        f"  solve:     GEMM={t_solve_gemm * 1e3:.3f} ms vs rfft={t_solve_rfft * 1e3:.3f} ms "
        f"({solve_speedup:.2f}x)"
    )

    assert solve_speedup > 1.2
    assert efield_speedup > 1.5
    assert energy_speedup > 1.2
    assert xform_speedup > 2.0


