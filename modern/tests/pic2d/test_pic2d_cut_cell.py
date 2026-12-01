"""Unit and verification tests for Tier 2.1 cut-cell / embedded-boundary geometry (CPU/NumPy)."""

from __future__ import annotations

from math import atan, degrees, log, pi, radians

import numpy as np
import pytest

from cft_revival.pic2d.cut_cell import (
    CutCellConfig,
    CutCellGeometry,
    analytic_channel_volume_m3,
    apply_eb_operator,
    build_cut_cell_geometry,
    incidence_angle_rad_cpu,
    intersect_wall_segment_cpu,
    specular_reflect_velocity_cpu,
)
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    EPSILON_0_F_PER_M,
    ChannelGeometry,
    DielectricWallConfig,
    Grid2D,
    PIC2DValidationError,
)
from cft_revival.pic2d.sputtering import yamamura_angular_factor


def _assemble_and_solve_laplace(
    cond_r: np.ndarray,
    cond_z: np.ndarray,
    phi_dirichlet: np.ndarray,
    dirichlet_mask: np.ndarray,
    rhs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble dense SPD system on unknown active nodes and solve directly."""

    nr_p1, nz_p1 = phi_dirichlet.shape
    nr = nr_p1 - 1
    nz = nz_p1 - 1
    diag = np.zeros((nr_p1, nz_p1), dtype=np.float64)
    diag[:-1, :] += cond_r
    diag[1:, :] += cond_r
    diag[:, :-1] += cond_z
    diag[:, 1:] += cond_z

    active = diag > 0.0
    unknown = active & ~dirichlet_mask
    idx = np.full((nr_p1, nz_p1), -1, dtype=np.int64)
    idx[unknown] = np.arange(int(np.count_nonzero(unknown)), dtype=np.int64)
    n = int(np.count_nonzero(unknown))

    mat = np.zeros((n, n), dtype=np.float64)
    vec = np.zeros(n, dtype=np.float64)
    if rhs is not None:
        vec[:] = rhs[unknown]

    for i in range(nr_p1):
        for j in range(nz_p1):
            u = int(idx[i, j])
            if u < 0:
                continue
            mat[u, u] = diag[i, j]
            neighbors = (
                (i - 1, j, cond_r[i - 1, j] if i > 0 else 0.0),
                (i + 1, j, cond_r[i, j] if i < nr else 0.0),
                (i, j - 1, cond_z[i, j - 1] if j > 0 else 0.0),
                (i, j + 1, cond_z[i, j] if j < nz else 0.0),
            )
            for ni, nj, c in neighbors:
                if c <= 0.0:
                    continue
                v = int(idx[ni, nj])
                if v >= 0:
                    mat[u, v] -= c
                else:
                    vec[u] += c * phi_dirichlet[ni, nj]

    phi = np.where(dirichlet_mask, phi_dirichlet, 0.0)
    if n > 0:
        phi[unknown] = np.linalg.solve(mat, vec)
    return phi, mat, unknown


# ---------------------------------------------------------------------------
# 1. CutCellConfig validation & serialization
# ---------------------------------------------------------------------------


def test_cut_cell_config_validation_and_roundtrip() -> None:
    default_cfg = CutCellConfig()
    assert default_cfg.enabled is False
    assert default_cfg.min_aperture_fraction == pytest.approx(1e-4)
    assert default_cfg.min_volume_fraction == pytest.approx(1e-4)
    assert default_cfg.subsamples_per_edge == 32

    cfg = CutCellConfig(
        enabled=True,
        min_aperture_fraction=5e-5,
        min_volume_fraction=2e-4,
        subsamples_per_edge=64,
    )
    assert CutCellConfig.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(PIC2DValidationError):
        CutCellConfig(enabled=1)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        CutCellConfig(min_aperture_fraction=-1e-5)
    with pytest.raises(PIC2DValidationError):
        CutCellConfig(min_aperture_fraction=1.0)
    with pytest.raises(PIC2DValidationError):
        CutCellConfig(min_volume_fraction=float("nan"))
    with pytest.raises(PIC2DValidationError):
        CutCellConfig(subsamples_per_edge=0)
    with pytest.raises(PIC2DValidationError):
        CutCellConfig(subsamples_per_edge=True)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        CutCellConfig.from_dict("invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Exact straight-channel limit vs build_mesh_masks
# ---------------------------------------------------------------------------


def test_straight_channel_matches_build_mesh_masks_to_machine_precision() -> None:
    geom = ChannelGeometry(
        bore_radius_m=3.0e-3,
        z_min_m=0.0,
        z_max_m=24.0e-3,
        cone_start_z_m=24.0e-3,
        exit_radius_m=3.0e-3,
    )
    grid = Grid2D(geom, radial_cells=15, axial_cells=48)
    masks = build_mesh_masks(grid)
    eb = build_cut_cell_geometry(grid)

    assert isinstance(eb, CutCellGeometry)
    assert eb.cut_cell_count == 0
    assert np.all((eb.cell_plasma_fraction == 0.0) | (eb.cell_plasma_fraction == 1.0))
    assert np.allclose(eb.cond_r_eb, masks.cond_r, rtol=1e-13, atol=1e-30)
    assert np.allclose(eb.cond_z_eb, masks.cond_z, rtol=1e-13, atol=1e-30)
    assert np.allclose(eb.node_volume_eb, masks.geometric_volume_m3, rtol=1e-13, atol=1e-30)
    assert eb.plasma_volume_m3 == pytest.approx(analytic_channel_volume_m3(geom), rel=1e-13)
    assert np.allclose(eb.wall_normal_r, 1.0, atol=1e-15)
    assert np.allclose(eb.wall_normal_z, 0.0, atol=1e-15)
    assert float(np.sum(eb.wall_area_m2)) == pytest.approx(
        2.0 * pi * geom.bore_radius_m * geom.channel_length_m, rel=1e-13
    )


def test_straight_channel_with_plume_and_dielectric_matches_build_mesh_masks() -> None:
    geom = ChannelGeometry(
        bore_radius_m=3.0e-3,
        z_min_m=0.0,
        z_max_m=12.0e-3,
        cone_start_z_m=12.0e-3,
        exit_radius_m=3.0e-3,
        plume_radius_m=6.0e-3,
        plume_length_m=6.0e-3,
        body_dielectric_radius_m=4.5e-3,
    )
    grid = Grid2D(geom, radial_cells=24, axial_cells=36)
    diel = DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0)
    masks = build_mesh_masks(grid, dielectric=diel)
    eb = build_cut_cell_geometry(grid, dielectric=diel)

    assert eb.has_plume is True
    assert eb.has_dielectric is True
    assert eb.cut_cell_count == 0
    assert np.allclose(eb.plasma_cond_r_eb, masks.plasma_cond_r, rtol=1e-13, atol=1e-30)
    assert np.allclose(eb.plasma_cond_z_eb, masks.plasma_cond_z, rtol=1e-13, atol=1e-30)
    assert np.allclose(eb.cond_r_eb, masks.cond_r, rtol=1e-13, atol=1e-30)
    assert np.allclose(eb.cond_z_eb, masks.cond_z, rtol=1e-13, atol=1e-30)
    assert np.allclose(eb.node_volume_eb, masks.geometric_volume_m3, rtol=1e-13, atol=1e-30)
    assert np.array_equal(eb.backing_node_eb, masks.backing_node)


# ---------------------------------------------------------------------------
# 3. Exact volume conservation on diverging (+8.1 deg) & converging (-6.1 deg) cones
# ---------------------------------------------------------------------------


def test_exact_volume_conservation_diverging_8p1_deg_cone() -> None:
    # +8.1 deg diverging cone: R0 = 3 mm, L_cone = 14 mm -> R1 = R0 + L * tan(8.1 deg)
    # Choose bore_radius_m / exit_radius_m = 3 / 5 (atan(2/14) = 8.1301 deg) for Grid2D alignment.
    r0 = 3.0e-3
    r1 = 5.0e-3
    l_bore = 10.0e-3
    l_cone = 14.0e-3
    half_angle_deg = degrees(atan((r1 - r0) / l_cone))
    assert half_angle_deg == pytest.approx(8.130102354, rel=1e-6)

    geom = ChannelGeometry(
        bore_radius_m=r0,
        z_min_m=0.0,
        z_max_m=l_bore + l_cone,
        cone_start_z_m=l_bore,
        exit_radius_m=r1,
    )
    grid = Grid2D(geom, radial_cells=20, axial_cells=48)
    eb = build_cut_cell_geometry(grid)
    masks = build_mesh_masks(grid)

    exact_vol = pi * r0 * r0 * l_bore + (pi / 3.0) * l_cone * (r0 * r0 + r0 * r1 + r1 * r1)
    assert exact_vol == pytest.approx(analytic_channel_volume_m3(geom), rel=1e-15)

    eb_vol = float(np.sum(eb.node_volume_eb))
    eb_rel_err = abs(eb_vol - exact_vol) / exact_vol
    stair_rel_err = abs(masks.plasma_volume_m3 - exact_vol) / exact_vol

    assert eb_rel_err < 1e-12
    assert stair_rel_err > 1e-2  # Staircasing drops O(dr) volume (> 1%)

    # Cell fractions partition the exact same volume.
    full_cell_vol = pi * (grid.r_m[1:] ** 2 - grid.r_m[:-1] ** 2) * grid.dz_m
    cell_vol_sum = float(np.sum(eb.cell_plasma_fraction * full_cell_vol[:, None]))
    assert abs(cell_vol_sum - exact_vol) / exact_vol < 1e-12

    # Exact conical frustum lateral surface area conservation.
    exact_area = 2.0 * pi * r0 * l_bore + pi * (r0 + r1) * float(np.hypot(r1 - r0, l_cone))
    assert abs(float(np.sum(eb.wall_area_m2)) - exact_area) / exact_area < 1e-12


def test_exact_volume_conservation_converging_minus_6p1_deg_cone() -> None:
    # -6.1 deg converging cone: R0 = 4 mm, L_cone = 14 mm, R1 = 2.5 mm (atan(-1.5/14) = -6.1155 deg)
    r0 = 4.0e-3
    r1 = 2.5e-3
    l_bore = 8.0e-3
    l_cone = 14.0e-3
    half_angle_deg = degrees(atan((r1 - r0) / l_cone))
    assert half_angle_deg == pytest.approx(-6.115503566, rel=1e-6)

    geom = ChannelGeometry(
        bore_radius_m=r0,
        z_min_m=0.0,
        z_max_m=l_bore + l_cone,
        cone_start_z_m=l_bore,
        exit_radius_m=r1,
    )
    grid = Grid2D(geom, radial_cells=20, axial_cells=44)
    eb = build_cut_cell_geometry(grid)
    masks = build_mesh_masks(grid)

    exact_vol = pi * r0 * r0 * l_bore + (pi / 3.0) * l_cone * (r0 * r0 + r0 * r1 + r1 * r1)
    eb_rel_err = abs(float(np.sum(eb.node_volume_eb)) - exact_vol) / exact_vol
    stair_rel_err = abs(masks.plasma_volume_m3 - exact_vol) / exact_vol

    assert eb_rel_err < 1e-12
    assert stair_rel_err > 1e-2

    # Outward unit normal in the converging cone must point in (+r, +z).
    cone_cols = eb.wall_segment_z0 >= l_bore - 1e-12
    assert np.all(eb.wall_normal_r[cone_cols] > 0.0)
    assert np.all(eb.wall_normal_z[cone_cols] > 0.0)
    assert np.allclose(
        eb.wall_normal_r**2 + eb.wall_normal_z**2, 1.0, atol=1e-14
    )


def test_exact_volume_with_non_grid_aligned_cone_start_and_smooth_wall_fn() -> None:
    # cone_start_z_m falls strictly inside an axial cell (not on a grid line).
    r0 = 3.0e-3
    r1 = 5.0e-3
    geom = ChannelGeometry(
        bore_radius_m=r0,
        z_min_m=0.0,
        z_max_m=20.0e-3,
        cone_start_z_m=7.37e-3,
        exit_radius_m=r1,
    )
    grid = Grid2D(geom, radial_cells=15, axial_cells=20)
    eb = build_cut_cell_geometry(grid)
    exact_vol = analytic_channel_volume_m3(geom)
    assert abs(float(np.sum(eb.node_volume_eb)) - exact_vol) / exact_vol < 1e-12

    # Smooth curved wall using wall_radius_fn & subsamples_per_edge:
    # R(z) = 3 mm + 1.5 mm * sin(pi * z / L) -> exact volume = pi * int_0^L R(z)^2 dz
    # = pi * L * (a^2 + 4*a*b/pi + b^2/2)
    length = geom.length_m
    a_r = 3.0e-3
    b_r = 1.5e-3
    exact_smooth_vol = pi * length * (a_r * a_r + 4.0 * a_r * b_r / pi + 0.5 * b_r * b_r)

    def bell_wall(z_arr: np.ndarray) -> np.ndarray:
        return a_r + b_r * np.sin(pi * z_arr / length)

    eb_coarse_sub = build_cut_cell_geometry(
        grid, config=CutCellConfig(subsamples_per_edge=2), wall_radius_fn=bell_wall
    )
    eb_fine_sub = build_cut_cell_geometry(
        grid, config=CutCellConfig(subsamples_per_edge=32), wall_radius_fn=bell_wall
    )
    err_coarse = abs(eb_coarse_sub.plasma_volume_m3 - exact_smooth_vol) / exact_smooth_vol
    err_fine = abs(eb_fine_sub.plasma_volume_m3 - exact_smooth_vol) / exact_smooth_vol
    assert err_fine < 1e-6
    assert err_fine < err_coarse / 200.0


# ---------------------------------------------------------------------------
# 4. SPD discrete Laplacian & exact linear potential / constant-E conservation
# ---------------------------------------------------------------------------


def test_eb_operator_is_symmetric_positive_semidefinite_and_conserves_linear_potential() -> None:
    r0 = 3.0e-3
    r1 = 5.0e-3
    length = 14.0e-3
    geom = ChannelGeometry(
        bore_radius_m=r0,
        z_min_m=0.0,
        z_max_m=length,
        cone_start_z_m=0.0,
        exit_radius_m=r1,
    )
    grid = Grid2D(geom, radial_cells=10, axial_cells=14)
    eb = build_cut_cell_geometry(grid)

    # All conductances must be finite and non-negative.
    assert np.all(np.isfinite(eb.cond_r_eb)) and np.all(eb.cond_r_eb >= 0.0)
    assert np.all(np.isfinite(eb.cond_z_eb)) and np.all(eb.cond_z_eb >= 0.0)

    # Build full active-node matrix A_full (without Dirichlet elimination) to check PSD & nullspace.
    active = eb.active_node_eb
    n_act = int(np.count_nonzero(active))
    a_full = np.zeros((n_act, n_act), dtype=np.float64)
    basis = np.zeros(grid.node_shape, dtype=np.float64)
    coords = np.argwhere(active)
    for col_idx, (ci, cj) in enumerate(coords):
        basis.fill(0.0)
        basis[ci, cj] = 1.0
        a_full[:, col_idx] = apply_eb_operator(eb, basis)[active]

    assert np.allclose(a_full, a_full.T, rtol=1e-14, atol=1e-28)
    # Constant potential lies in exact nullspace (row sums == 0).
    assert np.max(np.abs(a_full.sum(axis=1))) < 1e-26
    eigvals = np.linalg.eigvalsh(a_full)
    assert eigvals[0] >= -1e-24
    assert eigvals[1] > 0.0  # Connected single component -> strictly 1 zero eigenvalue

    # Dirichlet on anode (j=0) and exit (j=nz) -> strictly SPD on unknown nodes.
    dirichlet = np.zeros(grid.node_shape, dtype=bool)
    dirichlet[:, 0] = active[:, 0]
    dirichlet[:, -1] = active[:, -1]

    # Exact linear axial potential: phi(r, z) = phi_0 - E_z * z (constant E_z, Laplace=0).
    # By exact finite-volume divergence on every cut dual cell Omega_{i,j}:
    #   (A_eb phi)_{i,j} = int_{Gamma_{i,j}} eps_0 * (-E_z * n_z) dA
    #                    = eps_0 * E_z * (A_z(i, j) - A_z(i, j-1)).
    e_z = 1.5e4
    phi_exact = 300.0 - e_z * np.broadcast_to(grid.z_m[None, :], grid.node_shape)
    dz = grid.dz_m
    a_z_face = eb.cond_z_eb * (dz / EPSILON_0_F_PER_M)
    wall_flux = np.zeros(grid.node_shape, dtype=np.float64)
    wall_flux[:, 1:-1] = EPSILON_0_F_PER_M * e_z * (a_z_face[:, 1:] - a_z_face[:, :-1])

    # 1) Forward discrete divergence identity holds to machine precision everywhere (interior & cut).
    residual = apply_eb_operator(eb, phi_exact) - wall_flux
    unk = active & ~dirichlet
    scale = EPSILON_0_F_PER_M * e_z * pi * r1 * r1
    assert np.max(np.abs(residual[unk])) / scale < 1e-14

    # 2) Solving the BVP with exact wall Neumann flux recovers phi_exact and constant E_z to < 1e-12.
    phi_solved, a_unk, _ = _assemble_and_solve_laplace(
        eb.cond_r_eb, eb.cond_z_eb, phi_exact, dirichlet, rhs=wall_flux
    )
    assert np.allclose(a_unk, a_unk.T, rtol=1e-14, atol=1e-28)
    assert np.linalg.eigvalsh(a_unk)[0] > 0.0
    assert np.max(np.abs(phi_solved[unk] - phi_exact[unk])) / 300.0 < 1e-12

    # 3) Constant-E check in full cylindrical domain with dielectric eps_r = 1.0 (zero wall jump).
    diel_vac = DielectricWallConfig(enabled=True, relative_permittivity=1.0, backing_potential_v=0.0)
    eb_vac = build_cut_cell_geometry(grid, dielectric=diel_vac)
    dir_vac = np.zeros(grid.node_shape, dtype=bool)
    dir_vac[:, 0] = True
    dir_vac[:, -1] = True
    phi_vac, _, unk_vac = _assemble_and_solve_laplace(
        eb_vac.cond_r_eb, eb_vac.cond_z_eb, phi_exact, dir_vac
    )
    assert np.max(np.abs(phi_vac[unk_vac] - phi_exact[unk_vac])) / 300.0 < 1e-12
    ez_num = -(phi_vac[:, 1:] - phi_vac[:, :-1]) / dz
    assert np.max(np.abs(ez_num - e_z)) / e_z < 1e-11


# ---------------------------------------------------------------------------
# 5. 2nd-order mesh refinement convergence on oblique cone vs staircasing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("r0", "r1", "l_cone", "nr_base", "nz_base"),
    [
        # +8.1 deg diverging cone
        (3.0e-3, 5.0e-3, 14.0e-3, 10, 28),
        # -6.1 deg converging cone
        (4.0e-3, 2.5e-3, 14.0e-3, 8, 28),
    ],
)
def test_second_order_convergence_on_oblique_cone_vs_staircased_first_order(
    r0: float,
    r1: float,
    l_cone: float,
    nr_base: int,
    nz_base: int,
) -> None:
    """Conical harmonic solution phi = 1 / sqrt(r^2 + (z - z_apex)^2).

    Satisfies Laplace(phi) == 0 everywhere in the cone, dphi/dr == 0 on axis,
    and grad(phi) . n_wall == 0 EXACTLY on the oblique cone wall.
    """

    geom = ChannelGeometry(
        bore_radius_m=r0,
        z_min_m=0.0,
        z_max_m=l_cone,
        cone_start_z_m=0.0,
        exit_radius_m=r1,
    )
    slope = (r1 - r0) / l_cone
    z_apex = -r0 / slope  # Outside [0, l_cone] for both diverging (<0) and converging (>l_cone)

    eb_l2_errors: list[float] = []
    eb_linf_errors: list[float] = []
    stair_l2_errors: list[float] = []

    for scale in (1, 2, 4):
        grid = Grid2D(geom, radial_cells=nr_base * scale, axial_cells=nz_base * scale)
        r = grid.r_m[:, None]
        z = grid.z_m[None, :]
        phi_exact = 1.0 / np.sqrt(r * r + (z - z_apex) ** 2)
        inside_cone = (r <= geom.wall_radius_m(z) - 1e-12) & (z > 0.0) & (z < l_cone)

        # Cut-cell EB solve
        eb = build_cut_cell_geometry(grid)
        dir_eb = np.zeros(grid.node_shape, dtype=bool)
        dir_eb[:, 0] = eb.active_node_eb[:, 0]
        dir_eb[:, -1] = eb.active_node_eb[:, -1]
        phi_eb, _, unk_eb = _assemble_and_solve_laplace(
            eb.cond_r_eb, eb.cond_z_eb, phi_exact, dir_eb
        )
        eval_eb = inside_cone & unk_eb
        rel_err_eb = np.abs(phi_eb[eval_eb] - phi_exact[eval_eb]) / np.max(np.abs(phi_exact[eval_eb]))
        eb_l2_errors.append(float(np.sqrt(np.mean(rel_err_eb**2))))
        eb_linf_errors.append(float(np.max(rel_err_eb)))

        # Staircased baseline solve
        masks = build_mesh_masks(grid)
        dir_st = masks.anode_node | masks.exit_node
        phi_st, _, unk_st = _assemble_and_solve_laplace(
            masks.cond_r, masks.cond_z, phi_exact, dir_st
        )
        eval_st = inside_cone & unk_st
        rel_err_st = np.abs(phi_st[eval_st] - phi_exact[eval_st]) / np.max(np.abs(phi_exact[eval_st]))
        stair_l2_errors.append(float(np.sqrt(np.mean(rel_err_st**2))))

    eb_order_1 = float(np.log2(eb_l2_errors[0] / eb_l2_errors[1]))
    eb_order_2 = float(np.log2(eb_l2_errors[1] / eb_l2_errors[2]))
    eb_linf_order = float(np.log2(eb_linf_errors[1] / eb_linf_errors[2]))
    stair_avg_order = 0.5 * float(np.log2(stair_l2_errors[0] / stair_l2_errors[2]))

    # Cut-cell EB achieves 2nd-order convergence on both L2 and L-infinity.
    assert eb_order_1 > 1.85
    assert eb_order_2 > 1.90
    assert eb_linf_order > 1.85
    # Staircased mesh is limited to ~1st-order convergence and much larger error.
    assert stair_avg_order < 1.35
    assert eb_l2_errors[-1] < stair_l2_errors[-1] / 100.0


# ---------------------------------------------------------------------------
# 6. Exact particle-wall intersection, reflection & incidence angle tests
# ---------------------------------------------------------------------------


def test_particle_intersection_straight_diverging_converging_grazing_and_miss() -> None:
    # Diverging +8.1 deg channel (bore 0..10 mm at R=3 mm, cone 10..24 mm to R=5 mm)
    div_geom = ChannelGeometry(
        bore_radius_m=3.0e-3,
        z_min_m=0.0,
        z_max_m=24.0e-3,
        cone_start_z_m=10.0e-3,
        exit_radius_m=5.0e-3,
    )
    m_div = (5.0e-3 - 3.0e-3) / 14.0e-3
    inv_div = 1.0 / float(np.hypot(1.0, m_div))
    nr_div_exp, nz_div_exp = inv_div, -m_div * inv_div

    # 1) Straight bore hit: r0=2.5 mm -> r1=3.5 mm at z=5 mm => exact t_hit=0.5, r_hit=3 mm
    hit, t_hit, r_hit, z_hit, n_r, n_z = intersect_wall_segment_cpu(
        2.5e-3, 5.0e-3, 3.5e-3, 5.0e-3, div_geom
    )
    assert hit is True
    assert t_hit == pytest.approx(0.5, abs=1e-14)
    assert r_hit == pytest.approx(3.0e-3, abs=1e-15)
    assert z_hit == pytest.approx(5.0e-3, abs=1e-15)
    assert (n_r, n_z) == pytest.approx((1.0, 0.0), abs=1e-14)

    # 2) Diverging cone hit: radial flight at z=17 mm (wall at R=4 mm) from r=3.5 mm to 4.5 mm
    hit, t_hit, r_hit, z_hit, n_r, n_z = intersect_wall_segment_cpu(
        3.5e-3, 17.0e-3, 4.5e-3, 17.0e-3, div_geom
    )
    assert hit is True
    assert t_hit == pytest.approx(0.5, abs=1e-14)
    assert r_hit == pytest.approx(float(div_geom.wall_radius_m(z_hit)), abs=1e-15)
    assert (n_r, n_z) == pytest.approx((nr_div_exp, nz_div_exp), abs=1e-14)

    # 3) Upstream axial flight in diverging cone: hits sloping wall from inside
    #    Start at (r=3.5 mm, z=17 mm) where R_wall=4 mm, fly purely -z to z=11 mm (R_wall=3.14 mm)
    #    Wall equals 3.5 mm at z = 10 + 0.5 / m_div = 13.5 mm => t = (17 - 13.5) / (17 - 11) = 3.5 / 6
    hit, t_hit, r_hit, z_hit, n_r, n_z = intersect_wall_segment_cpu(
        3.5e-3, 17.0e-3, 3.5e-3, 11.0e-3, div_geom
    )
    assert hit is True
    assert t_hit == pytest.approx(3.5 / 6.0, abs=1e-13)
    assert z_hit == pytest.approx(13.5e-3, abs=1e-14)
    assert r_hit == pytest.approx(3.5e-3, abs=1e-15)
    assert (n_r, n_z) == pytest.approx((nr_div_exp, nz_div_exp), abs=1e-14)

    # 4) Grazing parallel trajectory strictly inside diverging cone (dr = m_div * dz) -> no hit
    dz_g = 4.0e-3
    hit_g, t_g, _, _, _, _ = intersect_wall_segment_cpu(
        3.0e-3, 12.0e-3, 3.0e-3 + m_div * dz_g, 12.0e-3 + dz_g, div_geom
    )
    assert hit_g is False
    assert t_g == pytest.approx(1.0)

    # 5) Non-hitting inward trajectory -> no hit
    hit_m, t_m, _, _, _, _ = intersect_wall_segment_cpu(
        2.9e-3, 5.0e-3, 1.5e-3, 9.0e-3, div_geom
    )
    assert hit_m is False
    assert t_m == pytest.approx(1.0)

    # 6) Converging -6.1 deg cone: purely axial +z flight from bore into converging cone hits cone!
    conv_geom = ChannelGeometry(
        bore_radius_m=4.0e-3,
        z_min_m=0.0,
        z_max_m=22.0e-3,
        cone_start_z_m=8.0e-3,
        exit_radius_m=2.5e-3,
    )
    m_conv = (2.5e-3 - 4.0e-3) / 14.0e-3
    inv_conv = 1.0 / float(np.hypot(1.0, m_conv))
    nr_conv_exp, nz_conv_exp = inv_conv, -m_conv * inv_conv
    assert nz_conv_exp > 0.0

    # Particle at r=3.25 mm moves axially from z=6 mm (bore) to z=20 mm (past converging wall).
    # Wall crosses r=3.25 mm at midpoint of cone z = 8 + 7 = 15 mm => t = (15 - 6) / (20 - 6) = 9/14.
    hit_c, t_c, r_c, z_c, nr_c, nz_c = intersect_wall_segment_cpu(
        3.25e-3, 6.0e-3, 3.25e-3, 20.0e-3, conv_geom
    )
    assert hit_c is True
    assert t_c == pytest.approx(9.0 / 14.0, abs=1e-13)
    assert z_c == pytest.approx(15.0e-3, abs=1e-14)
    assert r_c == pytest.approx(3.25e-3, abs=1e-15)
    assert (nr_c, nz_c) == pytest.approx((nr_conv_exp, nz_conv_exp), abs=1e-14)

    # 7) Vectorized batch matches scalar results bit-for-bit.
    r0_v = np.array([2.5e-3, 3.5e-3, 3.5e-3, 3.0e-3, 2.9e-3])
    z0_v = np.array([5.0e-3, 17.0e-3, 17.0e-3, 12.0e-3, 5.0e-3])
    r1_v = np.array([3.5e-3, 4.5e-3, 3.5e-3, 3.0e-3 + m_div * dz_g, 1.5e-3])
    z1_v = np.array([5.0e-3, 17.0e-3, 11.0e-3, 12.0e-3 + dz_g, 9.0e-3])
    hits, ts, rs, zs, nrs, nzs = intersect_wall_segment_cpu(r0_v, z0_v, r1_v, z1_v, div_geom)
    assert np.array_equal(hits, np.array([True, True, True, False, False]))
    assert ts[0] == pytest.approx(0.5, abs=1e-14)
    assert ts[1] == pytest.approx(0.5, abs=1e-14)
    assert ts[2] == pytest.approx(3.5 / 6.0, abs=1e-13)
    assert np.allclose(rs[hits], div_geom.wall_radius_m(zs[hits]), atol=1e-15)
    assert np.allclose(nrs[hits] ** 2 + nzs[hits] ** 2, 1.0, atol=1e-14)


def test_specular_reflection_and_oblique_incidence_angle_for_sputtering() -> None:
    alpha = atan(2.0 / 14.0)  # +8.13 deg diverging cone
    n_r = float(np.cos(alpha))
    n_z = float(-np.sin(alpha))

    # Specular reflection preserves speed, reverses normal component, preserves tangent, and is involutive.
    vr = np.array([1.0e4, 3.0e3, 0.0, 2.5e4])
    vz = np.array([0.0, 1.5e4, -2.0e4, -8.0e3])
    vr1, vz1 = specular_reflect_velocity_cpu(vr, vz, n_r, n_z)
    assert np.allclose(vr1**2 + vz1**2, vr**2 + vz**2, rtol=1e-14)
    assert np.allclose(vr1 * n_r + vz1 * n_z, -(vr * n_r + vz * n_z), rtol=1e-14)
    # Tangential vector t = (-n_z, n_r)
    assert np.allclose(-vr1 * n_z + vz1 * n_r, -vr * n_z + vz * n_r, rtol=1e-14)
    vr2, vz2 = specular_reflect_velocity_cpu(vr1, vz1, n_r, n_z)
    assert np.allclose(vr2, vr, rtol=1e-14, atol=1e-10)
    assert np.allclose(vz2, vz, rtol=1e-14, atol=1e-10)

    # Exact incidence angles:
    # 1) Normal impact (v parallel to n) -> theta = 0
    assert incidence_angle_rad_cpu(1e4 * n_r, 0.0, 1e4 * n_z, n_r, n_z) == pytest.approx(
        0.0, abs=1e-14
    )
    # 2) Purely radial velocity hitting +8.13 deg cone -> theta = alpha (vs 0 deg staircased!)
    theta_rad = incidence_angle_rad_cpu(1e4, 0.0, 0.0, n_r, n_z)
    assert theta_rad == pytest.approx(alpha, abs=1e-14)
    # 3) Grazing parallel velocity (v perpendicular to n) -> theta = pi/2
    assert incidence_angle_rad_cpu(-1e4 * n_z, 0.0, 1e4 * n_r, n_r, n_z) == pytest.approx(
        0.5 * pi, abs=1e-14
    )
    # 4) Oblique impact with azimuthal swirl vt != 0
    theta_swirl = incidence_angle_rad_cpu(1e4 * n_r, 1e4, 1e4 * n_z, n_r, n_z)
    assert theta_swirl == pytest.approx(0.25 * pi, abs=1e-14)
    # 5) Zero velocity -> 0.0 (safe, no NaN)
    assert incidence_angle_rad_cpu(0.0, 0.0, 0.0, n_r, n_z) == 0.0

    # Yamamura sputtering enhancement sensitivity to exact oblique angle vs staircased angle:
    # An ion flying at 60 deg from the radial axis (vr=cos60, vz=sin60) impacts a +8.13 deg
    # diverging cone at theta_true = 60 + 8.13 = 68.13 deg (near Yamamura peak!),
    # whereas a staircased radial wall sees theta_stair = 60.0 deg.
    v_ang = radians(60.0)
    vr_ion = 2.0e4 * float(np.cos(v_ang))
    vz_ion = 2.0e4 * float(np.sin(v_ang))
    theta_true = float(incidence_angle_rad_cpu(vr_ion, 0.0, vz_ion, n_r, n_z))
    theta_stair = float(incidence_angle_rad_cpu(vr_ion, 0.0, vz_ion, 1.0, 0.0))
    assert degrees(theta_true) == pytest.approx(60.0 + degrees(alpha), abs=1e-12)
    assert degrees(theta_stair) == pytest.approx(60.0, abs=1e-12)
    f_true = float(yamamura_angular_factor(float(np.cos(theta_true)), "Al2O3"))
    f_stair = float(yamamura_angular_factor(float(np.cos(theta_stair)), "Al2O3"))
    assert f_true > f_stair > 1.0


def test_plume_front_face_intersection() -> None:
    geom = ChannelGeometry(
        bore_radius_m=3.0e-3,
        z_min_m=0.0,
        z_max_m=12.0e-3,
        cone_start_z_m=12.0e-3,
        exit_radius_m=3.0e-3,
        plume_radius_m=6.0e-3,
        plume_length_m=6.0e-3,
        body_dielectric_radius_m=4.5e-3,
    )
    # Particle in plume moving upstream into front face at r = 4.0 mm (> exit_radius_m = 3.0 mm)
    hit, t_hit, r_hit, z_hit, n_r, n_z = intersect_wall_segment_cpu(
        4.0e-3, 13.0e-3, 4.0e-3, 11.0e-3, geom
    )
    assert hit is True
    assert t_hit == pytest.approx(0.5, abs=1e-14)
    assert r_hit == pytest.approx(4.0e-3, abs=1e-15)
    assert z_hit == pytest.approx(12.0e-3, abs=1e-15)
    assert (n_r, n_z) == pytest.approx((0.0, -1.0), abs=1e-14)


# ---------------------------------------------------------------------------
# 7. Dielectric permittivity continuity (Al2O3 eps_r=9.8 & BN eps_r=4.5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eps_r", [4.5, 9.8])
def test_dielectric_series_harmonic_and_parallel_continuity_across_cut_cells(eps_r: float) -> None:
    """Two-layer coaxial plasma + ceramic sleeve with sub-cell interface radius R_if.

    Analytic coaxial potential for phi(r_in) = V0, phi(r_out) = 0 with vacuum
    (eps_0) on [r_in, R_if] and ceramic (eps_r * eps_0) on [R_if, r_out]:
      D_r(r) * r = const = Q' / (2 * pi)
      C' = 2 * pi * eps_0 / (ln(R_if / r_in) + ln(r_out / R_if) / eps_r)
    Tests exact sub-cell series radial conductance, parallel axial conductance,
    exact displacement continuity, and convergence vs staircasing.
    """

    r_out = 5.0e-3
    # Place R_if = 3.17 mm (strictly sub-cell on nr=10, 20, 40!).
    r_if = 3.17e-3
    length = 10.0e-3
    geom = ChannelGeometry(
        bore_radius_m=3.0e-3,
        z_min_m=0.0,
        z_max_m=length,
        cone_start_z_m=0.0,
        exit_radius_m=r_out,
    )
    diel = DielectricWallConfig(enabled=True, relative_permittivity=eps_r, backing_potential_v=0.0)

    def const_subcell_wall(z_arr: np.ndarray) -> np.ndarray:
        return np.full_like(z_arr, r_if, dtype=np.float64)

    grid = Grid2D(geom, radial_cells=20, axial_cells=10)
    eb = build_cut_cell_geometry(grid, dielectric=diel, wall_radius_fn=const_subcell_wall)

    # 1) Plasma + dielectric volume fractions partition every cell inside r_out exactly.
    assert np.allclose(eb.cell_plasma_fraction + eb.cell_dielectric_fraction, 1.0, atol=1e-13)
    assert eb.has_dielectric is True
    assert eb.dielectric_relative_permittivity == pytest.approx(eps_r)

    # 2) Verify exact series harmonic radial conductance on the cut radial edge.
    dr = grid.dr_m
    dz = grid.dz_m
    i_cut = int(r_if // dr)
    theta_r = (r_if - i_cut * dr) / dr
    assert 0.0 < theta_r < 1.0
    eps_series_expected = eps_r / (1.0 + (eps_r - 1.0) * theta_r)
    r_mid_cut = (i_cut + 0.5) * dr
    expected_cond_r_int = EPSILON_0_F_PER_M * eps_series_expected * 2.0 * pi * r_mid_cut * dz / dr
    assert np.allclose(eb.cond_r_eb[i_cut, 1:-1], expected_cond_r_int, rtol=1e-13)

    # 3) Verify exact parallel area-weighted axial conductance on cut dual faces.
    r_mid = 0.5 * (grid.r_m[:-1] + grid.r_m[1:])
    r_lo = np.concatenate(([0.0], r_mid))
    r_hi = np.concatenate((r_mid, [grid.r_m[-1]]))
    r_clip = np.clip(r_if, r_lo, r_hi)
    a_plasma = pi * (r_clip**2 - r_lo**2)
    a_diel = pi * (r_hi**2 - r_clip**2)
    expected_cond_z = EPSILON_0_F_PER_M * (a_plasma + eps_r * a_diel) / dz
    assert np.allclose(eb.cond_z_eb, expected_cond_z[:, None], rtol=1e-13)

    # 4) Solve 1D radial coaxial capacitor (phi=100 V at r=r_in=1 mm, phi=0 at r=r_out=5 mm)
    #    and check total capacitance per unit length & radial D_r continuity across R_if.
    r_in = 1.0e-3
    v0 = 100.0
    c_analytic = 2.0 * pi * EPSILON_0_F_PER_M / (log(r_if / r_in) + log(r_out / r_if) / eps_r)

    cap_errors: list[float] = []
    for nr_test in (10, 20, 40):
        g_test = Grid2D(geom, radial_cells=nr_test, axial_cells=4)
        eb_t = build_cut_cell_geometry(g_test, dielectric=diel, wall_radius_fn=const_subcell_wall)
        i_in = round(r_in / g_test.dr_m)
        dir_m = np.zeros(g_test.node_shape, dtype=bool)
        dir_m[: i_in + 1, :] = True
        dir_m[-1, :] = True
        phi_bc = np.zeros(g_test.node_shape, dtype=np.float64)
        phi_bc[: i_in + 1, :] = v0
        phi_sol, _, _ = _assemble_and_solve_laplace(
            eb_t.cond_r_eb, eb_t.cond_z_eb, phi_bc, dir_m
        )
        # Induced charge on outer conductor divided by (V0 * L) = capacitance per unit length.
        q_outer = -float(apply_eb_operator(eb_t, phi_sol)[-1, :].sum())
        c_num = q_outer / (v0 * length)
        cap_errors.append(abs(c_num - c_analytic) / c_analytic)

        # Exact discrete radial flux conservation (D_r * 2*pi*r = const across every radial ring,
        # including the cut plasma/ceramic interface!).
        ring_flux = np.sum(eb_t.cond_r_eb[i_in:, :] * (phi_sol[i_in:-1, :] - phi_sol[i_in + 1 :, :]), axis=1)
        assert np.allclose(ring_flux, ring_flux[0], rtol=1e-12)

    assert cap_errors[-1] < 2e-3
    assert cap_errors[2] < cap_errors[1] < cap_errors[0]


def test_dielectric_monotonicity_on_oblique_cone_and_plasma_cond_invariance() -> None:
    geom = ChannelGeometry(
        bore_radius_m=3.0e-3,
        z_min_m=0.0,
        z_max_m=24.0e-3,
        cone_start_z_m=10.0e-3,
        exit_radius_m=5.0e-3,
    )
    grid = Grid2D(geom, radial_cells=15, axial_cells=24)

    eb_vac = build_cut_cell_geometry(grid)
    eb_bn = build_cut_cell_geometry(
        grid, dielectric=DielectricWallConfig(enabled=True, relative_permittivity=4.5)
    )
    eb_al2o3 = build_cut_cell_geometry(
        grid, dielectric=DielectricWallConfig(enabled=True, relative_permittivity=9.8)
    )

    # Pure plasma-side conductances are strictly invariant to ceramic permittivity.
    assert np.allclose(eb_bn.plasma_cond_r_eb, eb_vac.plasma_cond_r_eb, rtol=1e-15, atol=0.0)
    assert np.allclose(eb_bn.plasma_cond_z_eb, eb_vac.plasma_cond_z_eb, rtol=1e-15, atol=0.0)
    assert np.allclose(eb_al2o3.plasma_cond_r_eb, eb_vac.plasma_cond_r_eb, rtol=1e-15, atol=0.0)
    assert np.allclose(eb_al2o3.plasma_cond_z_eb, eb_vac.plasma_cond_z_eb, rtol=1e-15, atol=0.0)

    # Total conductances increase monotonically with relative permittivity across dielectric/cut cells.
    assert np.all(eb_al2o3.cond_r_eb >= eb_bn.cond_r_eb - 1e-30)
    assert np.all(eb_bn.cond_r_eb >= eb_vac.cond_r_eb - 1e-30)
    assert np.all(eb_al2o3.cond_z_eb >= eb_bn.cond_z_eb - 1e-30)
    assert np.all(eb_bn.cond_z_eb >= eb_vac.cond_z_eb - 1e-30)
    assert float(eb_al2o3.cond_r_eb.sum()) > float(eb_bn.cond_r_eb.sum()) > float(eb_vac.cond_r_eb.sum())

    # Summary dictionary is clean and JSON-friendly.
    summary = eb_al2o3.to_dict()
    assert summary["has_dielectric"] is True
    assert summary["dielectric_relative_permittivity"] == pytest.approx(9.8)
    assert summary["cut_cells"] > 0


def test_warp_func_exports_available_when_warp_installed() -> None:
    import cft_revival.pic2d.cut_cell as cc

    if cc.wp is not None:
        assert hasattr(cc, "intersect_piecewise_cone_wp")
        assert hasattr(cc, "wall_normal_wp")
        assert hasattr(cc, "specular_reflect_velocity_wp")
        assert hasattr(cc, "incidence_angle_rad_wp")
