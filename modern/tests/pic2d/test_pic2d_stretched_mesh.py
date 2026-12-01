"""CPU/NumPy unit and convergence tests for Tier 2.2 non-uniform stretched meshes."""

from __future__ import annotations

from math import pi

import numpy as np
import pytest

from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    EPSILON_0_F_PER_M,
    Grid2D,
    PIC2DValidationError,
    PoissonConfig2D,
)
from cft_revival.pic2d.poisson import Poisson2D, apply_operator_conductances
from cft_revival.pic2d.stretched_mesh import (
    AxisStretchSpec,
    StretchedGrid2D,
    StretchedMeshConfig,
    build_stretched_grid,
    build_stretched_mesh_masks,
    deposit_charge_stretched_cpu,
    gather_electric_field_stretched_ec_cpu,
    gather_field_stretched_cpu,
    map_forward_1d,
    map_inverse_1d,
    map_jacobian_1d,
    stretched_cell_index,
)


def _straight_channel(radius_m: float = 2.0e-3, length_m: float = 20.0e-3) -> ChannelGeometry:
    return ChannelGeometry(
        bore_radius_m=radius_m,
        z_min_m=0.0,
        z_max_m=length_m,
        cone_start_z_m=length_m,
        exit_radius_m=radius_m,
    )


def _divergent_channel() -> ChannelGeometry:
    return ChannelGeometry(
        bore_radius_m=2.0e-3,
        z_min_m=0.0,
        z_max_m=24.0e-3,
        cone_start_z_m=16.0e-3,
        exit_radius_m=3.0e-3,
    )


def _plume_channel() -> ChannelGeometry:
    return ChannelGeometry(
        bore_radius_m=2.0e-3,
        z_min_m=0.0,
        z_max_m=20.0e-3,
        cone_start_z_m=14.0e-3,
        exit_radius_m=3.0e-3,
        plume_radius_m=6.0e-3,
        plume_length_m=10.0e-3,
        body_dielectric_radius_m=4.5e-3,
    )


def _solve_annular_laplace_fv(
    cond_r: np.ndarray,
    cond_z: np.ndarray,
    r_nodes: np.ndarray,
    i_inner: int,
    phi_exact_fn,
) -> np.ndarray:
    """Solve discrete cylindrical Laplace equation on annulus ``i in [i_inner, nr]``."""

    nr = cond_r.shape[0]
    nz = cond_z.shape[1]
    n_r = nr + 1
    n_z = nz + 1

    dirichlet = np.zeros((n_r, n_z), dtype=bool)
    dirichlet[: i_inner + 1, :] = True
    dirichlet[nr, :] = True

    phi_bc = np.zeros((n_r, n_z), dtype=np.float64)
    for i in range(i_inner, n_r):
        phi_bc[i, :] = phi_exact_fn(r_nodes[i])

    unknown = np.zeros((n_r, n_z), dtype=bool)
    unknown[i_inner + 1 : nr, :] = True

    idx_map = np.full((n_r, n_z), -1, dtype=np.int64)
    coords = np.argwhere(unknown)
    n_unk = coords.shape[0]
    for k, (i, j) in enumerate(coords):
        idx_map[i, j] = k

    mat = np.zeros((n_unk, n_unk), dtype=np.float64)
    rhs = np.zeros(n_unk, dtype=np.float64)

    for k, (i, j) in enumerate(coords):
        diag = 0.0
        for ni, nj, c in (
            (i - 1, j, cond_r[i - 1, j]),
            (i + 1, j, cond_r[i, j]),
            (i, j - 1, cond_z[i, j - 1] if j > 0 else 0.0),
            (i, j + 1, cond_z[i, j] if j < nz else 0.0),
        ):
            if c == 0.0:
                continue
            diag += c
            nk = idx_map[ni, nj]
            if nk >= 0:
                mat[k, nk] -= c
            else:
                rhs[k] += c * phi_bc[ni, nj]
        mat[k, k] = diag

    sol = np.linalg.solve(mat, rhs)
    phi = phi_bc.copy()
    for k, (i, j) in enumerate(coords):
        phi[i, j] = sol[k]
    return phi


# ---------------------------------------------------------------------------
# 1. Config validation and serialization
# ---------------------------------------------------------------------------


def test_axis_stretch_spec_validation_and_serialization():
    spec = AxisStretchSpec(kind="anchor_clustered", strength=2.75, anchor_fraction=0.65)
    restored = AxisStretchSpec.from_dict(spec.to_dict())
    assert restored == spec
    assert not spec.is_uniform

    assert AxisStretchSpec(kind="wall_clustered", strength=0.0).is_uniform

    with pytest.raises(PIC2DValidationError):
        AxisStretchSpec(kind="bogus")  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        AxisStretchSpec(kind="wall_clustered", strength=-0.1)
    with pytest.raises(PIC2DValidationError):
        AxisStretchSpec(kind="wall_clustered", strength=float("nan"))
    with pytest.raises(PIC2DValidationError):
        AxisStretchSpec(kind="wall_clustered", strength=float("inf"))
    with pytest.raises(PIC2DValidationError):
        AxisStretchSpec(kind="wall_clustered", strength=True)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        AxisStretchSpec(kind="anchor_clustered", strength=2.0, anchor_fraction=-0.01)
    with pytest.raises(PIC2DValidationError):
        AxisStretchSpec(kind="anchor_clustered", strength=2.0, anchor_fraction=1.01)


def test_stretched_mesh_config_validation_and_serialization():
    cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind="wall_clustered", strength=3.5),
        axial=AxisStretchSpec(kind="anchor_clustered", strength=2.5, anchor_fraction=0.6),
    )
    restored = StretchedMeshConfig.from_dict(cfg.to_dict())
    assert restored == cfg
    assert not cfg.is_uniform

    disabled = StretchedMeshConfig(
        enabled=False,
        radial=AxisStretchSpec(kind="wall_clustered", strength=3.5),
        axial=AxisStretchSpec(kind="two_sided", strength=3.0),
    )
    assert disabled.is_uniform
    assert disabled.effective_radial.is_uniform
    assert disabled.effective_axial.is_uniform

    with pytest.raises(PIC2DValidationError):
        StretchedMeshConfig(enabled=1)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        StretchedMeshConfig(enabled=True, radial="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Analytical 1D forward / inverse / Jacobian exactness & monotonicity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["uniform", "wall_clustered", "two_sided", "anchor_clustered"])
@pytest.mark.parametrize("strength", [0.0, 1.0e-6, 0.5, 1.5, 2.5, 4.0])
def test_map_1d_roundtrip_monotonicity_and_jacobian(kind: str, strength: float):
    anchors = (0.0, 0.2, 0.5, 0.75, 1.0) if kind == "anchor_clustered" else (0.5,)
    x_min, x_max = -3.0e-3, 17.0e-3
    xi_grid = np.linspace(0.0, 1.0, 401, dtype=np.float64)

    for anchor in anchors:
        spec = AxisStretchSpec(kind=kind, strength=strength, anchor_fraction=anchor)  # type: ignore[arg-type]

        # Exact endpoint mapping
        assert abs(float(map_forward_1d(0.0, x_min, x_max, spec)) - x_min) < 1.0e-15
        assert abs(float(map_forward_1d(1.0, x_min, x_max, spec)) - x_max) < 1.0e-15
        assert abs(float(map_inverse_1d(x_min, x_min, x_max, spec)) - 0.0) < 1.0e-14
        assert abs(float(map_inverse_1d(x_max, x_min, x_max, spec)) - 1.0) < 1.0e-14

        # Strict monotonicity
        x_vals = np.asarray(map_forward_1d(xi_grid, x_min, x_max, spec), dtype=np.float64)
        assert np.all(np.diff(x_vals) > 0.0)

        # O(1) inverse round-trip < 1e-13
        xi_rt = np.asarray(map_inverse_1d(x_vals, x_min, x_max, spec), dtype=np.float64)
        max_xi_err = float(np.max(np.abs(xi_rt - xi_grid)))
        assert max_xi_err < 1.0e-13, f"kind={kind}, strength={strength}, anchor={anchor}, err={max_xi_err}"

        # Reverse round-trip x -> xi -> x
        x_probe = np.linspace(x_min, x_max, 257, dtype=np.float64)
        x_rt = np.asarray(
            map_forward_1d(map_inverse_1d(x_probe, x_min, x_max, spec), x_min, x_max, spec),
            dtype=np.float64,
        )
        max_x_rel_err = float(np.max(np.abs(x_rt - x_probe))) / (x_max - x_min)
        assert max_x_rel_err < 1.0e-13

        # Exact analytical Jacobian vs central finite differences
        xi_int = xi_grid[1:-1]
        jac = np.asarray(map_jacobian_1d(xi_int, x_min, x_max, spec), dtype=np.float64)
        assert np.all(jac > 0.0)
        h = 1.0e-7
        x_p = np.asarray(map_forward_1d(xi_int + h, x_min, x_max, spec), dtype=np.float64)
        x_m = np.asarray(map_forward_1d(xi_int - h, x_min, x_max, spec), dtype=np.float64)
        jac_fd = (x_p - x_m) / (2.0 * h)
        rel_jac_err = float(np.max(np.abs(jac - jac_fd) / np.maximum(jac, 1.0e-30)))
        assert rel_jac_err < 1.0e-8, f"kind={kind}, strength={strength}, anchor={anchor}, rel={rel_jac_err}"


def test_map_clustering_locations():
    x_min, x_max = 0.0, 10.0e-3
    xi = np.linspace(0.0, 1.0, 101)

    # wall_clustered: smallest cell at upper boundary x_max, largest at x_min
    dx_wall = np.diff(map_forward_1d(xi, x_min, x_max, AxisStretchSpec("wall_clustered", 3.5)))
    assert np.argmin(dx_wall) == len(dx_wall) - 1
    assert np.argmax(dx_wall) == 0

    # two_sided: smallest cells symmetrically at both ends, largest in center
    dx_two = np.diff(map_forward_1d(xi, x_min, x_max, AxisStretchSpec("two_sided", 3.5)))
    assert abs(dx_two[0] - dx_two[-1]) / dx_two[0] < 1.0e-13
    assert dx_two[0] < dx_two[len(dx_two) // 2] / 4.0

    # anchor_clustered: smallest cell right at the physical anchor plane
    anchor = 0.7
    x_anc = np.asarray(
        map_forward_1d(xi, x_min, x_max, AxisStretchSpec("anchor_clustered", 3.5, anchor_fraction=anchor))
    )
    dx_anc = np.diff(x_anc)
    i_min = int(np.argmin(dx_anc))
    x_min_cell_center = 0.5 * (x_anc[i_min] + x_anc[i_min + 1])
    x_target = x_min + anchor * (x_max - x_min)
    assert abs(x_min_cell_center - x_target) <= 2.0 * dx_anc[i_min]


# ---------------------------------------------------------------------------
# 3. Uniform-limit exact parity with build_mesh_masks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["uniform", "wall_clustered", "two_sided", "anchor_clustered"])
def test_uniform_limit_matches_build_mesh_masks_channel(kind: str):
    grid = Grid2D(_divergent_channel(), radial_cells=24, axial_cells=48)
    ref = build_mesh_masks(grid)

    stretch_zero = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind=kind, strength=0.0, anchor_fraction=0.4),  # type: ignore[arg-type]
        axial=AxisStretchSpec(kind=kind, strength=0.0, anchor_fraction=0.6),  # type: ignore[arg-type]
    )
    sm = build_stretched_mesh_masks(grid, stretch_zero)

    assert np.array_equal(sm.plasma_cell, ref.plasma_cell)
    assert np.array_equal(sm.plasma_node, ref.plasma_node)
    assert np.array_equal(sm.unknown_node, ref.unknown_node)
    assert np.array_equal(sm.wall_node, ref.wall_node)
    assert np.allclose(sm.cond_r, ref.cond_r, rtol=1.0e-12, atol=0.0)
    assert np.allclose(sm.cond_z, ref.cond_z, rtol=1.0e-12, atol=0.0)
    assert np.allclose(sm.diagonal, ref.diagonal, rtol=1.0e-12, atol=0.0)
    assert np.allclose(sm.node_volume_m3, ref.geometric_volume_m3, rtol=1.0e-12, atol=0.0)
    assert np.allclose(sm.shape_volume_m3, ref.shape_volume_m3, rtol=1.0e-12, atol=0.0)
    assert np.allclose(sm.charge_to_source, ref.charge_to_source, rtol=1.0e-12, atol=0.0)
    assert abs(sm.plasma_volume_m3 - ref.plasma_volume_m3) / ref.plasma_volume_m3 < 1.0e-14
    assert abs(sm.radial_refinement_ratio - 1.0) < 1.0e-14
    assert abs(sm.axial_refinement_ratio - 1.0) < 1.0e-14


def test_uniform_limit_matches_build_mesh_masks_plume_and_dielectric():
    grid = Grid2D(_plume_channel(), radial_cells=24, axial_cells=30)
    diel = DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0)
    ref = build_mesh_masks(grid, dielectric=diel)

    # Even with non-zero strengths, enabled=False must reproduce build_mesh_masks identically.
    cfg = StretchedMeshConfig(
        enabled=False,
        radial=AxisStretchSpec("wall_clustered", 3.5),
        axial=AxisStretchSpec("two_sided", 3.0),
    )
    sm = build_stretched_mesh_masks(grid, cfg, dielectric=diel)

    assert np.array_equal(sm.plasma_cell, ref.plasma_cell)
    assert np.array_equal(sm.dielectric_cell, ref.dielectric_cell)
    assert np.array_equal(sm.backing_node, ref.backing_node)
    assert np.array_equal(sm.far_field_node, ref.far_field_node)
    assert np.array_equal(sm.body_conductor_node, ref.body_conductor_node)
    assert np.allclose(sm.cond_r, ref.cond_r, rtol=1.0e-12, atol=0.0)
    assert np.allclose(sm.cond_z, ref.cond_z, rtol=1.0e-12, atol=0.0)
    assert np.allclose(sm.plasma_cond_r, ref.plasma_cond_r, rtol=1.0e-12, atol=0.0)
    assert np.allclose(sm.plasma_cond_z, ref.plasma_cond_z, rtol=1.0e-12, atol=0.0)
    assert np.allclose(sm.node_volume_m3, ref.geometric_volume_m3, rtol=1.0e-12, atol=0.0)


# ---------------------------------------------------------------------------
# 4. Exact cylindrical volume conservation & Gauss-law flux conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "r_spec,z_spec",
    [
        (AxisStretchSpec("wall_clustered", 3.5), AxisStretchSpec("uniform", 0.0)),
        (AxisStretchSpec("wall_clustered", 4.0), AxisStretchSpec("two_sided", 3.5)),
        (AxisStretchSpec("two_sided", 2.8), AxisStretchSpec("anchor_clustered", 3.2, 0.7)),
        (AxisStretchSpec("anchor_clustered", 3.0, 0.35), AxisStretchSpec("wall_clustered", 2.5)),
    ],
)
def test_exact_cylindrical_volume_and_gauss_law_conservation(
    r_spec: AxisStretchSpec,
    z_spec: AxisStretchSpec,
):
    radius_m = 2.5e-3
    length_m = 22.0e-3
    grid = Grid2D(_straight_channel(radius_m, length_m), radial_cells=25, axial_cells=44)
    cfg = StretchedMeshConfig(enabled=True, radial=r_spec, axial=z_spec)
    sm = build_stretched_mesh_masks(grid, cfg)

    exact_vol = pi * (radius_m**2) * length_m
    assert abs(float(sm.node_volume_m3.sum()) - exact_vol) / exact_vol < 1.0e-12
    assert abs(float(sm.shape_volume_m3.sum()) - exact_vol) / exact_vol < 1.0e-12
    assert abs(sm.plasma_volume_m3 - exact_vol) / exact_vol < 1.0e-12

    # Dual-cell and cell width sums match bounding box extents
    assert abs(float(sm.dr_cells.sum()) - radius_m) / radius_m < 1.0e-14
    assert abs(float(sm.dz_cells.sum()) - length_m) / length_m < 1.0e-14
    assert abs(float(sm.dr_dual.sum()) - radius_m) / radius_m < 1.0e-14
    assert abs(float(sm.dz_dual.sum()) - length_m) / length_m < 1.0e-14

    # Exact discrete Gauss-law conservation: sum_n (A phi)_n == 0 for arbitrary potential
    rng = np.random.default_rng(42)
    phi_rand = rng.normal(loc=100.0, scale=25.0, size=grid.node_shape)
    flux = apply_operator_conductances(sm.cond_r, sm.cond_z, phi_rand)
    flux_scale = float(np.sum(np.abs(flux)))
    assert abs(float(np.sum(flux))) <= 1.0e-13 * flux_scale


# ---------------------------------------------------------------------------
# 5. Exact cylindrical Laplace solutions, 2nd-order convergence & >=4x sheath refinement
# ---------------------------------------------------------------------------


def test_axial_linear_laplace_exact_on_stretched_mesh():
    radius_m = 2.0e-3
    length_m = 20.0e-3
    v0 = 300.0
    grid = Grid2D(_straight_channel(radius_m, length_m), radial_cells=20, axial_cells=40)
    cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec("wall_clustered", 3.5),
        axial=AxisStretchSpec("two_sided", 3.2),
    )
    sm = build_stretched_mesh_masks(grid, cfg)
    solver = Poisson2D(sm, PoissonConfig2D(method="direct"))
    zero_q = np.zeros(grid.node_shape, dtype=np.float64)
    res = solver.solve(zero_q, BoundaryPotentials(anode_v=v0, exit_v=0.0))

    phi_exact = v0 * (1.0 - sm.z_nodes / length_m)[None, :]
    max_rel_err = float(np.max(np.abs(res.phi_v - phi_exact))) / v0
    assert max_rel_err < 1.0e-11, f"axial linear potential relative error {max_rel_err} exceeds tolerance"


def test_radial_logarithmic_laplace_second_order_and_sheath_refinement():
    radius_m = 2.0e-3
    length_m = 10.0e-3
    stretch_cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec("wall_clustered", strength=3.6),
        axial=AxisStretchSpec("two_sided", strength=2.5),
    )

    # Exact cylindrical Laplace solution: phi(r) = A + B * ln(r)
    r_ref_in = 0.25 * radius_m
    v_in = 250.0
    v_out = 0.0
    b_coeff = (v_out - v_in) / np.log(radius_m / r_ref_in)
    a_coeff = v_in - b_coeff * np.log(r_ref_in)

    def phi_log(r: float | np.ndarray):
        return a_coeff + b_coeff * np.log(r)

    nr_seq = (16, 32, 64, 128)
    nz_seq = (8, 16, 32, 64)
    linf_errors: list[float] = []
    l2_errors: list[float] = []
    sheath_ratios: list[float] = []

    for nr, nz in zip(nr_seq, nz_seq):
        grid = Grid2D(_straight_channel(radius_m, length_m), radial_cells=nr, axial_cells=nz)
        sm = build_stretched_mesh_masks(grid, stretch_cfg)
        sm_unif = build_stretched_mesh_masks(grid, StretchedMeshConfig(enabled=False))

        # Verify >= 4x finer wall-sheath resolution at the identical node count
        assert sm.radial_refinement_ratio >= 4.0
        sheath_ratio = sm.sheath_cells_per_mm / sm_unif.sheath_cells_per_mm
        assert sheath_ratio >= 4.0
        sheath_ratios.append(sheath_ratio)

        # Pick fixed logical inner boundary xi_in = 1/4 so physical r_in is identical across all refinements!
        i_in = nr // 4
        phi_num = _solve_annular_laplace_fv(sm.cond_r, sm.cond_z, sm.r_nodes, i_in, phi_log)
        phi_ex = phi_log(sm.r_nodes[i_in:])[:, None] * np.ones((1, nz + 1))
        err = np.abs(phi_num[i_in:, :] - phi_ex)
        linf_errors.append(float(np.max(err)))

        vol_sub = sm.node_volume_m3[i_in:, :]
        l2_err = float(np.sqrt(np.sum(vol_sub * err**2) / np.sum(vol_sub)))
        l2_errors.append(l2_err)

    # Observed convergence order must be 2nd-order (~2.0) across doublings
    orders_linf = [np.log2(linf_errors[k] / linf_errors[k + 1]) for k in range(len(linf_errors) - 1)]
    orders_l2 = [np.log2(l2_errors[k] / l2_errors[k + 1]) for k in range(len(l2_errors) - 1)]
    assert orders_linf[-1] >= 1.95, f"expected 2nd-order L_inf convergence, got {orders_linf}"
    assert orders_l2[-1] >= 1.95, f"expected 2nd-order L_2 convergence, got {orders_l2}"
    assert linf_errors[-1] < 1.0e-3
    assert min(sheath_ratios) >= 4.0


def test_radial_poisson_uniform_charge_density_exact_and_quartic_convergence():
    """Verify exact Gauss-law reproduction for uniform rho and 2nd-order convergence for quartic phi(r)."""

    radius_m = 2.0e-3
    length_m = 10.0e-3
    v0 = 100.0
    stretch_cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec("wall_clustered", strength=3.5),
        axial=AxisStretchSpec("uniform", strength=0.0),
    )

    def _solve_1d_radial(sm, q_slice: np.ndarray) -> np.ndarray:
        nr = sm.grid.radial_cells
        c_r = sm.cond_r[:, 4]
        mat = np.zeros((nr, nr), dtype=np.float64)
        for i in range(nr):
            if i > 0:
                mat[i, i] += c_r[i - 1]
                mat[i, i - 1] -= c_r[i - 1]
            mat[i, i] += c_r[i]
            if i + 1 < nr:
                mat[i, i + 1] -= c_r[i]
        phi_r = np.zeros(nr + 1, dtype=np.float64)
        phi_r[:nr] = np.linalg.solve(mat, q_slice[:nr])
        return phi_r

    # 1) Uniform charge density rho_const => phi(r) = v0 * (1 - (r/R)^2) is algebraically exact
    #    on ANY non-uniform radial mesh!
    rho_const = 4.0 * EPSILON_0_F_PER_M * v0 / (radius_m**2)
    for nr in (16, 32, 64):
        grid = Grid2D(_straight_channel(radius_m, length_m), radial_cells=nr, axial_cells=8)
        sm = build_stretched_mesh_masks(grid, stretch_cfg)
        phi_r = _solve_1d_radial(sm, rho_const * sm.node_volume_m3[:, 4])
        phi_exact = v0 * (1.0 - (sm.r_nodes / radius_m) ** 2)
        assert float(np.max(np.abs(phi_r - phi_exact))) / v0 < 1.0e-12

    # 2) Non-uniform quartic solution phi(r) = v0 * (1 - (r/R)^4), rho(r) = 16 * eps0 * v0 * r^2 / R^4
    #    exhibits clean 2nd-order convergence on the stretched cylindrical grid.
    quartic_errors: list[float] = []
    for nr in (16, 32, 64, 128):
        grid = Grid2D(_straight_channel(radius_m, length_m), radial_cells=nr, axial_cells=8)
        sm = build_stretched_mesh_masks(grid, stretch_cfg)
        r = sm.r_nodes
        # Exact integrated charge inside each dual radial shell [r_{i-1/2}, r_{i+1/2}]:
        # integral_a^b rho(r) 2*pi*r dr = (8*pi*eps0*v0/R^4) * (b^4 - a^4).
        r_mid = 0.5 * (r[:-1] + r[1:])
        r_lo = np.concatenate(([0.0], r_mid))
        r_hi = np.concatenate((r_mid, [radius_m]))
        q_shell = (8.0 * pi * EPSILON_0_F_PER_M * v0 / (radius_m**4)) * (r_hi**4 - r_lo**4) * sm.dz_dual[4]
        phi_r = _solve_1d_radial(sm, q_shell)
        phi_exact = v0 * (1.0 - (r / radius_m) ** 4)
        quartic_errors.append(float(np.max(np.abs(phi_r - phi_exact))))

    order = float(np.log2(quartic_errors[-2] / quartic_errors[-1]))
    assert order >= 1.95, f"expected 2nd-order quartic Poisson convergence, got {order} (errors={quartic_errors})"


# ---------------------------------------------------------------------------
# 6. O(1) bilinear field gather & charge deposit on stretched meshes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "r_spec,z_spec",
    [
        (AxisStretchSpec("uniform", 0.0), AxisStretchSpec("uniform", 0.0)),
        (AxisStretchSpec("wall_clustered", 3.5), AxisStretchSpec("two_sided", 3.0)),
        (AxisStretchSpec("anchor_clustered", 3.0, 0.4), AxisStretchSpec("anchor_clustered", 3.5, 0.7)),
    ],
)
def test_gather_linear_exactness_and_charge_conservation(
    r_spec: AxisStretchSpec,
    z_spec: AxisStretchSpec,
):
    radius_m = 2.0e-3
    length_m = 20.0e-3
    grid = Grid2D(_straight_channel(radius_m, length_m), radial_cells=24, axial_cells=40)
    cfg = StretchedMeshConfig(enabled=True, radial=r_spec, axial=z_spec)
    sm = build_stretched_mesh_masks(grid, cfg)

    rng = np.random.default_rng(12345)
    n_p = 4000
    r_p = rng.uniform(0.0, radius_m, size=n_p)
    z_p = rng.uniform(0.0, length_m, size=n_p)
    # Include exact node lines and domain corners to stress boundary ULP handling
    r_p[:10] = sm.r_nodes[np.linspace(0, grid.radial_cells, 10, dtype=int)]
    z_p[:10] = sm.z_nodes[np.linspace(0, grid.axial_cells, 10, dtype=int)]

    # Verify O(1) cell bracketing: r_i <= r_p <= r_{i+1} and z_j <= z_p <= z_{j+1}
    i, j, s, t = stretched_cell_index(sm, r_p, z_p)
    assert np.all((r_p >= sm.r_nodes[i] - 1.0e-15) & (r_p <= sm.r_nodes[i + 1] + 1.0e-15))
    assert np.all((z_p >= sm.z_nodes[j] - 1.0e-15) & (z_p <= sm.z_nodes[j + 1] + 1.0e-15))
    assert np.all((s >= 0.0) & (s <= 1.0))
    assert np.all((t >= 0.0) & (t <= 1.0))

    # 1. Exact linear-field reproduction in gather_field_stretched_cpu
    c0, cr, cz = 12.5, -4.2e4, 7.8e3
    rr, zz = np.meshgrid(sm.r_nodes, sm.z_nodes, indexing="ij")
    linear_field = c0 + cr * rr + cz * zz
    gathered = gather_field_stretched_cpu(sm, linear_field, r_p, z_p)
    expected = c0 + cr * r_p + cz * z_p
    max_gather_err = float(np.max(np.abs(gathered - expected)))
    assert max_gather_err < 1.0e-12, f"linear field gather error {max_gather_err}"

    # 2. Exact energy-conserving electric field gather for linear potential
    er_const, ez_const = 1.5e4, -2.2e4
    phi_lin = 300.0 - er_const * rr - ez_const * zz
    er_g, ez_g = gather_electric_field_stretched_ec_cpu(sm, phi_lin, r_p, z_p)
    assert float(np.max(np.abs(er_g - er_const))) < 1.0e-8 * abs(er_const)
    assert float(np.max(np.abs(ez_g - ez_const))) < 1.0e-8 * abs(ez_const)

    # 3. Exact charge conservation: sum(rho_grid * V_node) == sum(q_p)
    q_p = rng.uniform(0.5e-15, 2.5e-15, size=n_p) * rng.choice([-1.0, 1.0], size=n_p)
    q_grid, rho_grid = deposit_charge_stretched_cpu(sm, r_p, z_p, q_p)
    total_q = float(np.sum(q_p))
    total_scale = float(np.sum(np.abs(q_p)))
    assert abs(float(np.sum(q_grid)) - total_q) <= 1.0e-14 * total_scale
    assert abs(float(np.sum(rho_grid * sm.node_volume_m3)) - total_q) <= 1.0e-14 * total_scale

    # Fixed-point deposition also conserves charge
    q_fp, rho_fp = deposit_charge_stretched_cpu(sm, r_p, z_p, q_p, fixed_point=True)
    assert abs(float(np.sum(q_fp)) - total_q) <= 1.0e-10 * total_scale
    assert abs(float(np.sum(rho_fp * sm.node_volume_m3)) - total_q) <= 1.0e-10 * total_scale

    # 4. Exact discrete gather/deposit adjointness: sum_p q_p * gather(phi) == sum_n Q_n * phi_n
    phi_rand = rng.normal(0.0, 100.0, size=grid.node_shape)
    lhs = float(np.sum(q_p * gather_field_stretched_cpu(sm, phi_rand, r_p, z_p)))
    rhs = float(np.sum(q_grid * phi_rand))
    assert abs(lhs - rhs) <= 1.0e-12 * max(abs(lhs), abs(rhs), 1.0)


def test_resolution_diagnostics_and_serialization():
    grid = Grid2D(_straight_channel(2.0e-3, 20.0e-3), radial_cells=40, axial_cells=80)
    cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec("wall_clustered", strength=3.6),
        axial=AxisStretchSpec("two_sided", strength=3.0),
    )
    sgrid = build_stretched_grid(grid, cfg)
    sm = build_stretched_mesh_masks(grid, cfg)

    assert isinstance(sgrid, StretchedGrid2D)
    assert sgrid.min_dr_m < grid.dr_m < sgrid.max_dr_m
    assert sgrid.min_dz_m < grid.dz_m < sgrid.max_dz_m
    assert sgrid.radial_refinement_ratio > 4.5
    assert sgrid.axial_refinement_ratio > 3.0
    assert sgrid.sheath_cells_per_mm > 90.0  # uniform is 20 cells/mm -> >4.5x finer

    d_grid = sgrid.to_dict()
    d_masks = sm.to_dict()
    assert d_grid["sheath_cells_per_mm"] == pytest.approx(sm.sheath_cells_per_mm)
    assert d_masks["resolution"]["radial_refinement_ratio"] == pytest.approx(sm.radial_refinement_ratio)
    assert d_masks["resolution"]["axial_refinement_ratio"] == pytest.approx(sm.axial_refinement_ratio)


def test_warp_func_exports_available_when_warp_installed():
    import cft_revival.pic2d.stretched_mesh as sm_mod

    if sm_mod.wp is not None:
        for fn_name in (
            "wp_map_forward_1d",
            "wp_map_inverse_1d",
            "wp_map_jacobian_1d",
            "wp_logical_coords_2d",
            "wp_stretched_cell_index_1d",
        ):
            assert hasattr(sm_mod, fn_name), f"missing Warp func export {fn_name}"
