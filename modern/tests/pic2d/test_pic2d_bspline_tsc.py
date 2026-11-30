"""Physics and numerical verification for 2nd-order Quadratic B-Spline (TSC) PIC."""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d import bspline_tsc, kernels
from cft_revival.pic2d.mesh import MeshMasks, build_mesh_masks
from cft_revival.pic2d.models import (
    ChannelGeometry,
    DielectricWallConfig,
    Grid2D,
    ParticleArrays,
    PIC2DValidationError,
    electron_species,
    xenon_ion_species,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

STRAIGHT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 12.0e-3, 12.0e-3, 2.0e-3)
CFT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)
PLUME_GEOMETRY = ChannelGeometry(
    2.0e-3,
    0.0,
    8.0e-3,
    6.0e-3,
    3.0e-3,
    plume_radius_m=6.0e-3,
    plume_length_m=4.0e-3,
    body_dielectric_radius_m=4.0e-3,
)


def _uniform_plasma_particles(
    masks: MeshMasks, count: int, rng: np.random.Generator
) -> ParticleArrays:
    grid = masks.grid
    r_list, z_list = [], []
    accepted = 0
    while accepted < count:
        r = grid.geometry.max_radius_m * np.sqrt(rng.random(2 * count))
        z = grid.geometry.z_min_m + grid.geometry.length_m * rng.random(2 * count)
        keep = kernels.classify_boundary(masks, r, z) == kernels.BOUNDARY_INSIDE
        r_list.append(r[keep])
        z_list.append(z[keep])
        accepted += int(keep.sum())
    r = np.concatenate(r_list)[:count]
    z = np.concatenate(z_list)[:count]
    zeros = np.zeros(count, dtype=np.float64)
    return ParticleArrays(r, z, zeros, zeros.copy(), zeros.copy())


def _boundary_and_interior_sample_points(masks: MeshMasks) -> tuple[np.ndarray, np.ndarray]:
    """Build test points right at r=0, z=z_min, z=z_max, half-cells, and dielectric walls."""

    grid = masks.grid
    dr, dz = grid.dr_m, grid.dz_m
    z_min = grid.geometry.z_min_m
    z_max = grid.geometry.domain_z_max_m
    nr, nz = grid.cell_shape

    pts_r: list[float] = []
    pts_z: list[float] = []

    # Exactly on symmetry axis r = 0, at z_min, z_max, and interior z
    for z_val in (z_min, z_min + 0.17 * dz, 0.5 * (z_min + z_max), z_max - 0.13 * dz, z_max):
        pts_r.append(0.0)
        pts_z.append(z_val)

    # Near axis (inside [0, 0.5*dr)) and right on half-cell transition r = 0.5*dr
    for frac_r in (1.0e-6, 0.25, 0.499, 0.5, 0.501, 1.0, 1.5):
        pts_r.append(frac_r * dr)
        pts_z.append(z_min + 3.3 * dz)

    # Right along the plasma wall for every column (including straight bore, cone, and plume lip)
    for j in range(0, nz, max(1, nz // 16)):
        top_i = int(masks.top_plasma_cell[j])
        r_wall = (top_i + 1) * dr
        for eps in (0.0, 0.05 * dr, 0.35 * dr, 0.5 * dr):
            r_val = max(0.0, r_wall - eps)
            pts_r.append(r_val)
            pts_z.append(z_min + (j + 0.37) * dz)

    # Also test right at outer z corners on the wall
    pts_r.extend([(masks.top_plasma_cell[0] + 1) * dr, (masks.top_plasma_cell[nz - 1] + 1) * dr])
    pts_z.extend([z_min, z_max])

    # Plume exit-lip and front-face corner if present
    if grid.geometry.has_plume:
        j_exit = round(grid.geometry.channel_length_m / dz)
        i_exit = round(grid.geometry.exit_radius_m / dr)
        for di in (0.2, 1.3, 2.7):
            if i_exit + di < nr:
                pts_r.append((i_exit + di) * dr)
                pts_z.append(z_min + (j_exit + 0.12) * dz)

    return np.asarray(pts_r, dtype=np.float64), np.asarray(pts_z, dtype=np.float64)


def test_tsc_weights_1d_partition_of_unity_continuity_and_validation():
    n_nodes = 12
    u = np.concatenate(
        [
            np.array([0.0, 1.0e-9, 0.25, 0.49999999, 0.5, 0.50000001, 1.0, 5.5, n_nodes - 1.5, n_nodes - 1.0]),
            np.linspace(0.0, float(n_nodes - 1), 500),
        ]
    )
    for reflect_low in (False, True):
        im1, i0, ip1, wm1, w0, wp1, dwm1, dw0, dwp1 = bspline_tsc.tsc_weights_1d(
            u, n_nodes, reflect_low=reflect_low, dx=0.25
        )
        assert np.all((im1 >= 0) & (im1 < n_nodes))
        assert np.all((i0 >= 0) & (i0 < n_nodes))
        assert np.all((ip1 >= 0) & (ip1 < n_nodes))
        assert np.all(wm1 >= 0.0) and np.all(w0 >= 0.0) and np.all(wp1 >= 0.0)
        assert np.max(np.abs((wm1 + w0 + wp1) - 1.0)) < 1.0e-15
        assert np.max(np.abs(dwm1 + dw0 + dwp1)) < 1.0e-14

    # C^1 continuity across half-cell transition u = 0.5 (and u = 3.5) for arbitrary nodal phi
    rng = np.random.default_rng(10)
    phi_1d = rng.standard_normal(n_nodes)
    for reflect_low in (False, True):
        for u0 in (0.5, 3.5, n_nodes - 1.5):
            eps = 1.0e-8
            vals = []
            grads = []
            for uu in (u0 - eps, u0, u0 + eps):
                im1, i0, ip1, wm1, w0, wp1, dwm1, dw0, dwp1 = bspline_tsc.tsc_weights_1d(
                    uu, n_nodes, reflect_low=reflect_low, dx=0.1
                )
                vals.append(float(wm1 * phi_1d[im1] + w0 * phi_1d[i0] + wp1 * phi_1d[ip1]))
                grads.append(float(dwm1 * phi_1d[im1] + dw0 * phi_1d[i0] + dwp1 * phi_1d[ip1]))
            assert abs(vals[0] - vals[1]) < 1.0e-6
            assert abs(vals[2] - vals[1]) < 1.0e-6
            assert abs(grads[0] - grads[1]) < 1.0e-5
            assert abs(grads[2] - grads[1]) < 1.0e-5

    with pytest.raises(PIC2DValidationError):
        bspline_tsc.tsc_weights_1d(0.5, 1)
    with pytest.raises(PIC2DValidationError):
        bspline_tsc.tsc_weights_1d(0.5, 5, dx=0.0)


@pytest.mark.parametrize(
    ("geometry", "nr", "nz", "dielectric"),
    [
        (STRAIGHT_GEOMETRY, 10, 24, None),
        (CFT_GEOMETRY, 12, 48, DielectricWallConfig(enabled=True, relative_permittivity=9.8)),
        (PLUME_GEOMETRY, 12, 24, None),
    ],
)
def test_partition_of_unity_everywhere_including_axis_electrodes_and_walls(
    geometry: ChannelGeometry,
    nr: int,
    nz: int,
    dielectric: DielectricWallConfig | None,
):
    grid = Grid2D(geometry, nr, nz)
    masks = build_mesh_masks(grid, dielectric=dielectric)
    fmap = bspline_tsc.build_plasma_fold_map(masks)

    # Every grid node folds onto a valid plasma node; plasma nodes are fixed points.
    plasma_flat = masks.plasma_node.ravel()
    assert np.all(plasma_flat[fmap.ravel()])
    identity = np.arange(plasma_flat.size, dtype=np.int32).reshape(grid.node_shape)
    assert np.array_equal(fmap[masks.plasma_node], identity[masks.plasma_node])

    # Evaluate partition of unity on all boundary, axis, electrode, and wall points
    r_pts, z_pts = _boundary_and_interior_sample_points(masks)
    ones = np.ones(grid.node_shape, dtype=np.float64)
    # Put non-zero garbage outside plasma_node to ensure out-of-plasma nodes are never read
    ones_masked = np.where(masks.plasma_node, 1.0, -999.0)
    weight_sum = bspline_tsc.gather_nodes_tsc(masks, ones_masked, r_pts, z_pts, fold_map=fmap)
    assert np.max(np.abs(weight_sum - 1.0)) < 1.0e-15

    # Also verify via single-particle float64 deposition sum_n Q_n == q * W
    sp = xenon_ion_species(1.0)
    for k in range(r_pts.size):
        p = ParticleArrays(
            np.array([r_pts[k]]),
            np.array([z_pts[k]]),
            np.zeros(1),
            np.zeros(1),
            np.zeros(1),
        )
        q_dep = bspline_tsc.deposit_node_charge_tsc(masks, sp, p, fixed_point=False, fold_map=fmap)
        assert not q_dep[~masks.plasma_node].any()
        assert abs(float(q_dep.sum()) / sp.charge_c - 1.0) < 1.0e-15

    # Constant potential gives bitwise-zero electric field everywhere (including boundaries)
    er, ez = bspline_tsc.gather_electric_field_tsc_ec(masks, 42.5 * ones, r_pts, z_pts, fold_map=fmap)
    assert np.all(er == 0.0)
    assert np.all(ez == 0.0)


def test_exact_gradient_for_linear_and_symmetric_quadratic_potentials():
    grid = Grid2D(CFT_GEOMETRY, 12, 48)
    masks = build_mesh_masks(grid)
    dr, dz = grid.dr_m, grid.dz_m
    z_min = grid.geometry.z_min_m
    z_max = grid.geometry.domain_z_max_m
    R, Z = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")

    # Test multiple linear + symmetric-quadratic polynomials phi = c0 + c1*r^2 + c2*z + c3*z^2
    coeff_sets = [
        (17.5, 0.0, 2500.0, 0.0),
        (-3.2, 4.5e7, 0.0, 0.0),
        (100.0, -3.2e7, -1.5e4, 8.5e5),
        (0.0, 1.1e8, 7.2e3, -2.4e6),
    ]

    # Sample everywhere the 3x3 stencil lies inside plasma_node (including r = 0 and r in [0, 0.5*dr]!)
    rng = np.random.default_rng(2026)
    r_bore_limit = grid.geometry.bore_radius_m - 0.55 * dr
    r_samples = np.concatenate(
        [
            np.zeros(40),
            rng.uniform(0.0, 0.5 * dr, 60),
            rng.uniform(0.0, r_bore_limit, 400),
        ]
    )
    z_samples = rng.uniform(z_min + 0.55 * dz, z_max - 0.55 * dz, r_samples.size)

    for c0, c1, c2, c3 in coeff_sets:
        phi = c0 + c1 * (R**2) + c2 * Z + c3 * (Z**2)
        er, ez = bspline_tsc.gather_electric_field_tsc_ec(masks, phi, r_samples, z_samples)
        er_exact = -2.0 * c1 * r_samples
        ez_exact = -(c2 + 2.0 * c3 * z_samples)
        er_scale = max(float(np.max(np.abs(er_exact))), 1.0)
        ez_scale = max(float(np.max(np.abs(ez_exact))), 1.0)
        assert np.max(np.abs(er - er_exact)) / er_scale < 1.0e-11
        assert np.max(np.abs(ez - ez_exact)) / ez_scale < 1.0e-11
        # Exact zero radial electric field at r = 0
        assert np.all(er[:40] == 0.0)

    # Even for a completely arbitrary random potential, E_r(r = 0) == 0.0 identically!
    phi_rand = rng.standard_normal(grid.node_shape) * 300.0
    z_axis = np.linspace(z_min, z_max, 100)
    r_axis = np.zeros_like(z_axis)
    er_axis, _ = bspline_tsc.gather_electric_field_tsc_ec(masks, phi_rand, r_axis, z_axis)
    assert np.all(er_axis == 0.0)


@pytest.mark.parametrize(
    ("geometry", "nr", "nz"),
    [
        (STRAIGHT_GEOMETRY, 10, 24),
        (CFT_GEOMETRY, 12, 48),
        (PLUME_GEOMETRY, 12, 24),
    ],
)
def test_exact_discrete_variational_energy_conservation_everywhere(
    geometry: ChannelGeometry, nr: int, nz: int
):
    """Verify d/dx (sum_n Q_n(x) phi_n) == -q W E_TSC(x) via central FD to < 1e-9."""

    grid = Grid2D(geometry, nr, nz)
    masks = build_mesh_masks(grid)
    fmap = bspline_tsc.build_plasma_fold_map(masks)
    dr, dz = grid.dr_m, grid.dz_m
    z_min = grid.geometry.z_min_m
    z_max = grid.geometry.domain_z_max_m

    rng = np.random.default_rng(77)
    # Random potential on plasma nodes, huge sentinel on non-plasma nodes to verify isolation
    phi = np.where(masks.plasma_node, rng.standard_normal(grid.node_shape) * 200.0, 1.0e12)
    species = electron_species(2.5e4)
    qw = species.charge_c * species.macro_weight

    # Construct test points covering: interior, near r=0, near electrodes,
    # and right next to straight, conical, and plume front-face dielectric walls.
    pts_r: list[float] = []
    pts_z: list[float] = []
    # Smooth points (away from C^1 half-cell knots u = m + 0.5)
    for rr in (0.08 * dr, 0.25 * dr, 0.49 * dr, 1.23 * dr, 2.51 * dr):
        for zz in (z_min + 0.12 * dz, z_min + 0.77 * dz, z_min + 4.3 * dz, z_max - 0.15 * dz):
            pts_r.append(rr)
            pts_z.append(zz)
    # Right next to dielectric wall (inside outermost plasma cell)
    for j in (0, nz // 3, (2 * nz) // 3, nz - 1):
        r_wall = (int(masks.top_plasma_cell[j]) + 1) * dr
        pts_r.append(r_wall - 0.12 * dr)
        pts_z.append(z_min + (j + 0.31) * dz)
        pts_r.append(r_wall - 0.45 * dr)
        pts_z.append(z_min + (j + 0.72) * dz)
    # Plume exit lip / front face
    if geometry.has_plume:
        j_exit = round(geometry.channel_length_m / dz)
        i_exit = round(geometry.exit_radius_m / dr)
        pts_r.append((i_exit + 1.4) * dr)
        pts_z.append(z_min + (j_exit + 0.15) * dz)

    r_arr = np.asarray(pts_r, dtype=np.float64)
    z_arr = np.asarray(pts_z, dtype=np.float64)
    er, ez = bspline_tsc.gather_electric_field_tsc_ec(masks, phi, r_arr, z_arr, fold_map=fmap)

    eps_r = 1.0e-5 * dr
    eps_z = 1.0e-5 * dz
    zeros1 = np.zeros(1, dtype=np.float64)

    def potential_energy(r_val: float, z_val: float) -> float:
        p = ParticleArrays(np.array([r_val]), np.array([z_val]), zeros1, zeros1, zeros1)
        q_dep = bspline_tsc.deposit_node_charge_tsc(masks, species, p, fixed_point=False, fold_map=fmap)
        return float(np.sum(q_dep * phi))

    e_scale = float(np.max(np.hypot(er, ez)))
    tol = 1.0e-9 * abs(qw) * e_scale
    for idx in range(r_arr.size):
        rv, zv = float(r_arr[idx]), float(z_arr[idx])
        du_dr = (potential_energy(rv + eps_r, zv) - potential_energy(rv - eps_r, zv)) / (2.0 * eps_r)
        du_dz = (potential_energy(rv, zv + eps_z) - potential_energy(rv, zv - eps_z)) / (2.0 * eps_z)
        expected_r = -qw * float(er[idx])
        expected_z = -qw * float(ez[idx])
        assert abs(du_dr - expected_r) < tol, f"radial energy mismatch at ({rv}, {zv})"
        assert abs(du_dz - expected_z) < tol, f"axial energy mismatch at ({rv}, {zv})"

    # Also verify exact C^1 continuity right on half-cell knots (left and right 2nd-order one-sided FD)
    knot_r = np.array([0.5 * dr, 1.5 * dr, (int(masks.top_plasma_cell[3]) + 0.5) * dr])
    knot_z = np.array([z_min + 0.5 * dz, z_min + 3.5 * dz, z_max - 0.5 * dz])
    er_k, ez_k = bspline_tsc.gather_electric_field_tsc_ec(masks, phi, knot_r, knot_z, fold_map=fmap)
    for idx in range(knot_r.size):
        rv, zv = float(knot_r[idx]), float(knot_z[idx])
        u0 = potential_energy(rv, zv)
        du_dr_plus = (-3.0 * u0 + 4.0 * potential_energy(rv + eps_r, zv) - potential_energy(rv + 2.0 * eps_r, zv)) / (2.0 * eps_r)
        du_dr_minus = (3.0 * u0 - 4.0 * potential_energy(rv - eps_r, zv) + potential_energy(rv - 2.0 * eps_r, zv)) / (2.0 * eps_r)
        du_dz_plus = (-3.0 * u0 + 4.0 * potential_energy(rv, zv + eps_z) - potential_energy(rv, zv + 2.0 * eps_z)) / (2.0 * eps_z)
        du_dz_minus = (3.0 * u0 - 4.0 * potential_energy(rv, zv - eps_z) + potential_energy(rv, zv - 2.0 * eps_z)) / (2.0 * eps_z)
        assert abs(du_dr_plus + qw * float(er_k[idx])) < tol
        assert abs(du_dr_minus + qw * float(er_k[idx])) < tol
        assert abs(du_dz_plus + qw * float(ez_k[idx])) < tol
        assert abs(du_dz_minus + qw * float(ez_k[idx])) < tol


def test_deposition_charge_conservation_fixed_point_order_independence_and_adjointness():
    grid = Grid2D(CFT_GEOMETRY, 12, 48)
    masks = build_mesh_masks(grid)
    rng = np.random.default_rng(123)
    particles = _uniform_plasma_particles(masks, 10_000, rng)
    species = electron_species(1.0e5)
    exact_q = species.charge_c * species.macro_weight * particles.count

    q_float = bspline_tsc.deposit_node_charge_tsc(masks, species, particles, fixed_point=False)
    q_fixed = bspline_tsc.deposit_node_charge_tsc(masks, species, particles, fixed_point=True)

    assert not q_float[~masks.plasma_node].any()
    assert not q_fixed[~masks.plasma_node].any()
    assert float(q_float.sum()) == pytest.approx(exact_q, rel=1.0e-13)
    assert float(q_fixed.sum()) == pytest.approx(exact_q, rel=1.0e-11)
    assert np.max(np.abs(q_fixed - q_float)) <= particles.count * abs(species.charge_c) * species.macro_weight * 2.0**-37

    # Permutation invariance (strict order independence) of fixed-point deposition
    perm = rng.permutation(particles.count)
    shuffled = ParticleArrays(
        particles.r_m[perm],
        particles.z_m[perm],
        particles.vr_m_per_s[perm],
        particles.vt_m_per_s[perm],
        particles.vz_m_per_s[perm],
    )
    assert np.array_equal(
        bspline_tsc.deposit_node_charge_tsc(masks, species, shuffled, fixed_point=True),
        q_fixed,
    )

    # Multi-charge-state support
    q_states = rng.integers(1, 4, size=particles.count, dtype=np.int32)
    ion_species = xenon_ion_species(1.0e5)
    ions = ParticleArrays(
        particles.r_m, particles.z_m, particles.vr_m_per_s, particles.vt_m_per_s, particles.vz_m_per_s,
        charge_state=q_states,
    )
    q_ion = bspline_tsc.deposit_node_charge_tsc(masks, ion_species, ions, fixed_point=True)
    exact_ion_q = ion_species.charge_c * ion_species.macro_weight * int(q_states.sum())
    assert float(q_ion.sum()) == pytest.approx(exact_ion_q, rel=1.0e-11)

    # Exact adjointness: <Q, phi> == q W sum_p gather_nodes_tsc(phi)
    phi = rng.standard_normal(grid.node_shape)
    gathered = bspline_tsc.gather_nodes_tsc(masks, phi, particles.r_m, particles.z_m)
    assert float(np.sum(q_float * phi)) == pytest.approx(
        species.charge_c * species.macro_weight * float(np.sum(gathered)), rel=1.0e-12
    )


def test_tsc_shape_volume_partitions_plasma_volume_and_unbiased_uniform_density():
    for geometry, nr, nz in ((STRAIGHT_GEOMETRY, 12, 36), (CFT_GEOMETRY, 12, 48), (PLUME_GEOMETRY, 12, 24)):
        grid = Grid2D(geometry, nr, nz)
        masks = build_mesh_masks(grid)
        vol = bspline_tsc.tsc_shape_volume_m3(masks)
        assert not vol[~masks.plasma_node].any()
        assert np.all(vol[masks.plasma_node] > 0.0)
        assert float(vol.sum()) == pytest.approx(masks.plasma_volume_m3, rel=1.0e-14)

    # Monte Carlo uniform-density check on straight bore including axis r = 0
    grid = Grid2D(STRAIGHT_GEOMETRY, 12, 36)
    masks = build_mesh_masks(grid)
    rng = np.random.default_rng(55)
    count = 200_000
    particles = _uniform_plasma_particles(masks, count, rng)
    species = xenon_ion_species(1.0)
    q_tsc = bspline_tsc.deposit_node_charge_tsc(masks, species, particles, fixed_point=False)
    vol_tsc = bspline_tsc.tsc_shape_volume_m3(masks)
    n_est = q_tsc / vol_tsc / species.charge_c
    n_true = count / masks.plasma_volume_m3
    assert abs(float(np.mean(n_est[1:-1, 3:-3])) / n_true - 1.0) < 0.01
    assert abs(float(np.mean(n_est[0, 3:-3])) / n_true - 1.0) < 0.06


def test_shot_noise_reduction_tsc_vs_cic():
    """Verify TSC suppresses shot noise vs CIC on an identical random particle cloud.

    Checks:
    1. Grid-scale Nyquist-band density & E-field RMS noise is strictly < 0.5x of CIC
       (exact asymptotic Nyquist limit is (2/pi)^2 = 0.405).
    2. Cell-crossing E-field discontinuity jump RMS is < 0.01x of CIC (C^0 TSC vs
       piecewise-constant CIC EC gather).
    3. All-wavenumber interior density RMS and variance are strictly lower than CIC
       (consistent with the exact 2D Parseval bound 33/40 = 0.825 RMS / 0.681 variance).
    """

    grid = Grid2D(STRAIGHT_GEOMETRY, 24, 64)
    masks = build_mesh_masks(grid)
    rng = np.random.default_rng(123)
    particles = _uniform_plasma_particles(masks, 40_000, rng)
    species = xenon_ion_species(1.0)

    metric = bspline_tsc.tsc_noise_comparison_metric(masks, species, particles, interior_margin=3)
    as_dict = metric.to_dict()
    assert as_dict["interior_nodes"] > 0
    assert as_dict["interior_particles"] > 0

    # Global Parseval white-noise reduction (exact 2D bound = 0.825 RMS, 0.6806 variance)
    assert metric.density_rms_ratio < 0.88
    assert metric.density_variance_ratio < 0.78
    assert metric.efield_rms_ratio < 1.0

    # Grid-scale Nyquist-band density & E-field RMS noise strictly < 0.5x of CIC
    assert metric.high_k_density_rms_ratio < 0.5
    assert metric.high_k_efield_rms_ratio < 0.5

    # Cell-crossing E-field discontinuity elimination (C^0 TSC vs discontinuous CIC)
    assert metric.cell_crossing_efield_jump_ratio < 1.0e-2


def _assert_warp_tsc_parity(device: str) -> None:
    for geometry, nr, nz in ((CFT_GEOMETRY, 12, 48), (PLUME_GEOMETRY, 12, 24)):
        grid = Grid2D(geometry, nr, nz)
        masks = build_mesh_masks(grid)
        rng = np.random.default_rng(999)
        particles = _uniform_plasma_particles(masks, 4_000, rng)
        # Append explicit boundary/axis/wall points to stress all folding branches
        r_bnd, z_bnd = _boundary_and_interior_sample_points(masks)
        zeros_b = np.zeros(r_bnd.size, dtype=np.float64)
        all_particles = particles.append(ParticleArrays(r_bnd, z_bnd, zeros_b, zeros_b, zeros_b))

        # Single-charge-state fixed-point deposition parity (bitwise on CPU; <=2 quanta on CUDA FMA)
        e_sp = electron_species(2.0e6)
        cpu_q = bspline_tsc.deposit_node_charge_tsc(masks, e_sp, all_particles, fixed_point=True)
        dev_q = bspline_tsc.warp_deposit_node_charge_tsc(masks, e_sp, all_particles, device=device)
        if device == "cpu":
            assert np.array_equal(dev_q, cpu_q)
        else:
            q_quantum = abs(e_sp.charge_c * e_sp.macro_weight) / bspline_tsc.FIXED_POINT_SCALE
            assert float(np.max(np.abs(dev_q - cpu_q))) <= 2.5 * q_quantum
            # CUDA int64 fixed-point must still be strictly bitwise permutation-invariant
            perm = rng.permutation(all_particles.count)
            dev_q_perm = bspline_tsc.warp_deposit_node_charge_tsc(
                masks, e_sp, all_particles.select(perm), device=device
            )
            assert np.array_equal(dev_q, dev_q_perm)

        # Multi-charge-state fixed-point deposition parity
        q_states = rng.integers(1, 4, size=all_particles.count, dtype=np.int32)
        ions = ParticleArrays(
            all_particles.r_m,
            all_particles.z_m,
            all_particles.vr_m_per_s,
            all_particles.vt_m_per_s,
            all_particles.vz_m_per_s,
            charge_state=q_states,
        )
        i_sp = xenon_ion_species(2.0e6)
        cpu_qi = bspline_tsc.deposit_node_charge_tsc(masks, i_sp, ions, fixed_point=True)
        dev_qi = bspline_tsc.warp_deposit_node_charge_tsc(masks, i_sp, ions, device=device)
        if device == "cpu":
            assert np.array_equal(dev_qi, cpu_qi)
        else:
            qi_quantum = abs(i_sp.charge_c * i_sp.macro_weight) / bspline_tsc.FIXED_POINT_SCALE
            assert float(np.max(np.abs(dev_qi - cpu_qi))) <= 8.0 * qi_quantum

        # Analytical gradient gather parity to roundoff + bitwise zero at r = 0
        phi = np.where(masks.plasma_node, rng.standard_normal(grid.node_shape) * 300.0, -1.0e9)
        cpu_er, cpu_ez = bspline_tsc.gather_electric_field_tsc_ec(masks, phi, all_particles.r_m, all_particles.z_m)
        dev_er, dev_ez = bspline_tsc.warp_gather_electric_field_tsc_ec(
            masks, phi, all_particles.r_m, all_particles.z_m, device=device
        )
        scale_r = max(float(np.max(np.abs(cpu_er))), 1.0)
        scale_z = max(float(np.max(np.abs(cpu_ez))), 1.0)
        assert np.max(np.abs(dev_er - cpu_er)) <= 64.0 * np.finfo(np.float64).eps * scale_r
        assert np.max(np.abs(dev_ez - cpu_ez)) <= 64.0 * np.finfo(np.float64).eps * scale_z
        on_axis = all_particles.r_m == 0.0
        assert on_axis.any()
        assert np.all(dev_er[on_axis] == 0.0)


@pytest.mark.skipif(wp is None, reason="NVIDIA Warp is unavailable")
def test_warp_cpu_tsc_deposition_and_gather_parity():
    _assert_warp_tsc_parity("cpu")


@pytest.mark.skipif(wp is None, reason="NVIDIA Warp is unavailable")
def test_warp_cuda_tsc_deposition_and_gather_parity():
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA device is unavailable")
    _assert_warp_tsc_parity("cuda:0")
