"""2nd-order Quadratic B-Spline (TSC — Triangular-Shaped Cloud) deposition and
exact energy-conserving analytical gradient gather for axisymmetric ``(r, z)`` PIC.

Provides both vectorised NumPy CPU reference implementations and matching NVIDIA
Warp (CPU / CUDA) kernels:

* **1D quadratic B-spline (TSC) basis** on a uniform node grid with nearest node
  ``k = floor(u + 0.5)`` and offset ``d = u - k in [-0.5, 0.5]``:
  ``W_{-1}(d) = 0.5 * (0.5 - d)^2``, ``W_0(d) = 0.75 - d^2``,
  ``W_{+1}(d) = 0.5 * (0.5 + d)^2``, with exact analytical derivatives
  ``dW_{-1}/dx = -(0.5 - d)/dx``, ``dW_0/dx = -2 d/dx``,
  ``dW_{+1}/dx = (0.5 + d)/dx``.
* **Exact symmetry-axis reflection at ``r = 0``** (``i = 0``): the ghost index
  ``i = -1`` reflects onto ``i = +1`` because ``phi(-r, z) = phi(+r, z)`` by
  cylindrical symmetry, giving ``E_r(r = 0) == 0`` identically, exact gradients
  for radial quadratics ``c0 + c1 * r^2`` all the way to the axis, and exact
  unit weight sum.
* **Conservative boundary & plasma-wall folding**: out-of-domain indices
  (``j = -1``, ``i = nr + 1``, ``j = nz + 1``) clamp onto the boundary node, and
  any stencil node outside ``masks.plasma_node`` folds deterministically onto its
  nearest plasma node via a static node map ``fold_map[i, j]``.  Because the map
  depends only on the grid index ``(i, j)`` (not on the particle's continuous
  position), the folded 2D basis is ``C^1``-continuous everywhere inside the
  domain and strictly variationally energy-conserving:
  ``grad_x (sum_n Q_n(x) phi_n) == -q W E_TSC(x)`` everywhere up to the wall.
* **Bit-for-bit order-independent fixed-point deposition**: uses the codebase's
  ``FIXED_POINT_SCALE = 2**40`` ``int64`` accumulation on both CPU and Warp.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np

from . import kernels
from .mesh import MeshMasks
from .models import (
    BoundaryPotentials,
    ParticleArrays,
    PIC2DDeviceError,
    PIC2DValidationError,
    Species2D,
)
from .poisson import Poisson2D

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

FIXED_POINT_SCALE = kernels.FIXED_POINT_SCALE


def build_plasma_fold_map(masks: MeshMasks) -> np.ndarray:
    """Build a static ``(nr+1, nz+1)`` int32 map from any grid node to a plasma node.

    Every plasma node maps to itself (``i * (nz + 1) + j``).  Every non-plasma
    node maps to its nearest plasma node in grid-index Euclidean distance
    ``(i - i_p)^2 + (j - j_p)^2`` with deterministic tie-breaking favouring the
    same axial column (radial projection onto the wall).

    Because the map depends solely on grid index ``(i, j)``, folding preserves
    ``C^1`` continuity of the TSC basis across cell half-boundaries and makes
    ``E_TSC = -grad(phi_TSC)`` strictly variationally energy-conserving right up
    to stair-stepped dielectric walls and L-shaped plume corners.
    """

    plasma = masks.plasma_node
    n_r, n_z = plasma.shape
    stride = n_z
    if not plasma.any():
        raise PIC2DValidationError("mesh has no plasma nodes")
    if plasma.all():
        return np.arange(n_r * n_z, dtype=np.int32).reshape(n_r, n_z)

    ii = np.arange(n_r, dtype=np.int64)[:, None]
    jj = np.arange(n_z, dtype=np.int64)[None, :]
    sentinel = (n_r + n_z + 1) ** 2
    fi = np.where(plasma, ii, -1)
    fj = np.where(plasma, jj, -1)
    d2 = np.where(plasma, 0, sentinel)

    def _relax_row(dst_i: int, src_i: int) -> None:
        valid = fi[src_i] >= 0
        if not valid.any():
            return
        cand_fi = fi[src_i]
        cand_fj = fj[src_i]
        cand_d2 = (dst_i - cand_fi) ** 2 + (jj[0] - cand_fj) ** 2
        better = valid & (cand_d2 < d2[dst_i])
        if better.any():
            fi[dst_i, better] = cand_fi[better]
            fj[dst_i, better] = cand_fj[better]
            d2[dst_i, better] = cand_d2[better]

    def _relax_col(dst_j: int, src_j: int) -> None:
        valid = fi[:, src_j] >= 0
        if not valid.any():
            return
        cand_fi = fi[:, src_j]
        cand_fj = fj[:, src_j]
        cand_d2 = (ii[:, 0] - cand_fi) ** 2 + (dst_j - cand_fj) ** 2
        better = valid & (cand_d2 < d2[:, dst_j])
        if better.any():
            fi[better, dst_j] = cand_fi[better]
            fj[better, dst_j] = cand_fj[better]
            d2[better, dst_j] = cand_d2[better]

    # Radial sweeps first so same-column radial wall projection wins distance ties.
    for i in range(1, n_r):
        _relax_row(i, i - 1)
    for i in range(n_r - 2, -1, -1):
        _relax_row(i, i + 1)
    # Axial sweeps pick up front-face / vertical wall plasma nodes when strictly closer.
    for j in range(1, n_z):
        _relax_col(j, j - 1)
    for j in range(n_z - 2, -1, -1):
        _relax_col(j, j + 1)
    # Final radial sweeps propagate diagonal improvements from the axial sweeps.
    for i in range(1, n_r):
        _relax_row(i, i - 1)
    for i in range(n_r - 2, -1, -1):
        _relax_row(i, i + 1)

    return (fi * stride + fj).astype(np.int32)


def tsc_weights_1d(
    u: np.ndarray | float,
    n_nodes: int,
    *,
    reflect_low: bool = False,
    dx: float = 1.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """1D quadratic B-spline (TSC) node indices, weights, and analytical derivatives.

    Parameters
    ----------
    u:
        Normalized coordinate ``(x - x_0) / dx`` in ``[0, n_nodes - 1]``.
    n_nodes:
        Number of grid nodes along this axis (``nr + 1`` or ``nz + 1``, must be >= 2).
    reflect_low:
        When ``True`` (symmetry axis ``r = 0``), reflects the ``k - 1 = -1`` ghost
        index onto node ``1``.  When ``False``, clamps ``-1`` onto node ``0``.
        The upper boundary always clamps ``n_nodes`` onto ``n_nodes - 1``.
    dx:
        Grid spacing used to scale derivatives ``dW/dx = (dW/du) / dx``.
        Defaults to ``1.0`` (dimensionless ``dW/du``).

    Returns
    -------
    tuple
        ``(idx_m1, idx_0, idx_p1, w_m1, w_0, w_p1, dw_m1, dw_0, dw_p1)``.
    """

    if n_nodes < 2:
        raise PIC2DValidationError("n_nodes must be >= 2 for TSC weights")
    if not np.isfinite(dx) or dx <= 0.0:
        raise PIC2DValidationError("dx must be finite and positive")

    u_arr = np.asarray(u, dtype=np.float64)
    u_clamped = np.clip(u_arr, 0.0, float(n_nodes - 1))
    k = np.clip(np.floor(u_clamped + 0.5).astype(np.int64), 0, n_nodes - 1)
    d = u_clamped - k

    hm = 0.5 - d
    hp = 0.5 + d
    w_m1 = 0.5 * (hm * hm)
    w_0 = 0.75 - d * d
    w_p1 = 0.5 * (hp * hp)

    inv_dx = 1.0 / float(dx)
    dw_m1 = -hm * inv_dx
    dw_0 = (-2.0 * d) * inv_dx
    dw_p1 = hp * inv_dx

    raw_m1 = k - 1
    if reflect_low:
        idx_m1 = np.where(raw_m1 < 0, 1, raw_m1)
    else:
        idx_m1 = np.maximum(raw_m1, 0)
    idx_0 = k
    idx_p1 = np.minimum(k + 1, n_nodes - 1)

    return idx_m1, idx_0, idx_p1, w_m1, w_0, w_p1, dw_m1, dw_0, dw_p1


def _tsc_logical_coords(
    masks: MeshMasks,
    r_m: np.ndarray,
    z_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized TSC coordinates ``(u_r, u_z)`` in ``[0, nr] x [0, nz]``."""

    grid = masks.grid
    sgrid = getattr(masks, "stretched_grid", None)
    if sgrid is None:
        return r_m / grid.dr_m, (z_m - grid.geometry.z_min_m) / grid.dz_m
    from .stretched_mesh import map_inverse_1d

    nr, nz = grid.cell_shape
    r_max = float(grid.geometry.max_radius_m)
    z_min = float(grid.geometry.z_min_m)
    z_max = float(grid.geometry.domain_z_max_m)
    xi_r = np.asarray(map_inverse_1d(r_m, 0.0, r_max, sgrid.stretch.effective_radial), dtype=np.float64)
    xi_z = np.asarray(map_inverse_1d(z_m, z_min, z_max, sgrid.stretch.effective_axial), dtype=np.float64)
    return xi_r * nr, xi_z * nz


def _tsc_stretched_spacing_1d(
    u: np.ndarray,
    n_cells: int,
    d_cells: np.ndarray,
) -> np.ndarray:
    """Exact C^0 discrete TSC coordinate derivative ``dx_tsc / du`` on a non-uniform mesh."""

    u_clamped = np.clip(np.asarray(u, dtype=np.float64), 0.0, float(n_cells))
    k = np.clip(np.floor(u_clamped + 0.5).astype(np.int64), 0, n_cells)
    d = u_clamped - k
    k_lo = np.clip(k - 1, 0, n_cells - 1)
    k_hi = np.clip(k, 0, n_cells - 1)
    spacing = (0.5 - d) * d_cells[k_lo] + (0.5 + d) * d_cells[k_hi]
    spacing = np.where(k <= 0, d_cells[0], spacing)
    spacing = np.where(k >= n_cells, d_cells[n_cells - 1], spacing)
    return spacing


def tsc_shape_volume_m3(
    masks: MeshMasks,
    *,
    fold_map: np.ndarray | None = None,
) -> np.ndarray:
    """Exact axisymmetric TSC shape-function node volumes ``int S_n(r, z) 2*pi*r dr dz``.

    Evaluated via 3-point Gauss-Legendre quadrature on every half-cell
    ``[m, m + 0.5]`` and ``[m + 0.5, m + 1]``, which is analytically exact to
    binary64 precision because the integrand ``r * W_r(r) * W_z(z)`` is a smooth
    polynomial of degree 3 in ``r`` and degree 2 in ``z`` on each half-cell.

    Uniform physical density ``n_0`` deposits to ``Q_n = n_0 * q * V_tsc[n]``
    with zero bias at the axis, walls, and electrodes, and
    ``vol_tsc.sum() == masks.plasma_volume_m3``.
    """

    grid = masks.grid
    nr, nz = grid.cell_shape
    fmap = build_plasma_fold_map(masks) if fold_map is None else fold_map
    sgrid = getattr(masks, "stretched_grid", None)

    if sgrid is not None:
        from .stretched_mesh import map_forward_1d, map_jacobian_1d

        gl_x, gl_w = np.polynomial.legendre.leggauss(5)
        sub_x = np.concatenate((0.25 * (gl_x + 1.0), 0.5 + 0.25 * (gl_x + 1.0)))
        sub_w = np.concatenate((0.25 * gl_w, 0.25 * gl_w))
        r_max = float(grid.geometry.max_radius_m)
        z_min = float(grid.geometry.z_min_m)
        z_max = float(grid.geometry.domain_z_max_m)
        r_spec = sgrid.stretch.effective_radial
        z_spec = sgrid.stretch.effective_axial

        wr_mat = np.zeros((nr, nr + 1), dtype=np.float64)
        for ic in range(nr):
            u = ic + sub_x
            xi = u / nr
            r = np.asarray(map_forward_1d(xi, 0.0, r_max, r_spec), dtype=np.float64)
            jac_r = np.asarray(map_jacobian_1d(xi, 0.0, r_max, r_spec), dtype=np.float64) / nr
            ir_m1, ir_0, ir_p1, wm1, w0, wp1, _, _, _ = tsc_weights_1d(u, nr + 1, reflect_low=True)
            measure = 2.0 * pi * r * jac_r * sub_w
            for idx, wt in ((ir_m1, wm1), (ir_0, w0), (ir_p1, wp1)):
                np.add.at(wr_mat[ic], idx, measure * wt)

        wz_mat = np.zeros((nz, nz + 1), dtype=np.float64)
        for jc in range(nz):
            u = jc + sub_x
            eta = u / nz
            jac_z = np.asarray(map_jacobian_1d(eta, z_min, z_max, z_spec), dtype=np.float64) / nz
            jz_m1, jz_0, jz_p1, wm1, w0, wp1, _, _, _ = tsc_weights_1d(u, nz + 1, reflect_low=False)
            measure = jac_z * sub_w
            for idx, wt in ((jz_m1, wm1), (jz_0, w0), (jz_p1, wp1)):
                np.add.at(wz_mat[jc], idx, measure * wt)

        vol_raw = wr_mat.T @ masks.plasma_cell.astype(np.float64) @ wz_mat
        vol_flat = np.zeros((nr + 1) * (nz + 1), dtype=np.float64)
        np.add.at(vol_flat, fmap.ravel(), vol_raw.ravel())
        return vol_flat.reshape(grid.node_shape)

    gl_x, gl_w = np.polynomial.legendre.leggauss(3)
    sub_x = np.concatenate((0.25 * (gl_x + 1.0), 0.5 + 0.25 * (gl_x + 1.0)))
    sub_w = np.concatenate((0.25 * gl_w, 0.25 * gl_w))

    wr_mat = np.zeros((nr, nr + 1), dtype=np.float64)
    for ic in range(nr):
        u = ic + sub_x
        r = u * grid.dr_m
        ir_m1, ir_0, ir_p1, wm1, w0, wp1, _, _, _ = tsc_weights_1d(u, nr + 1, reflect_low=True)
        measure = 2.0 * pi * r * grid.dr_m * sub_w
        for idx, wt in ((ir_m1, wm1), (ir_0, w0), (ir_p1, wp1)):
            np.add.at(wr_mat[ic], idx, measure * wt)

    wz_mat = np.zeros((nz, nz + 1), dtype=np.float64)
    for jc in range(nz):
        u = jc + sub_x
        jz_m1, jz_0, jz_p1, wm1, w0, wp1, _, _, _ = tsc_weights_1d(u, nz + 1, reflect_low=False)
        measure = grid.dz_m * sub_w
        for idx, wt in ((jz_m1, wm1), (jz_0, w0), (jz_p1, wp1)):
            np.add.at(wz_mat[jc], idx, measure * wt)

    vol_raw = wr_mat.T @ masks.plasma_cell.astype(np.float64) @ wz_mat
    vol_flat = np.zeros((nr + 1) * (nz + 1), dtype=np.float64)
    np.add.at(vol_flat, fmap.ravel(), vol_raw.ravel())
    return vol_flat.reshape(grid.node_shape)


def deposit_node_charge_tsc(
    masks: MeshMasks,
    species: Species2D,
    particles: ParticleArrays,
    *,
    fixed_point: bool = True,
    fold_map: np.ndarray | None = None,
) -> np.ndarray:
    """Deposit macro-particle charges onto plasma nodes with the 3x3 TSC stencil.

    Parameters
    ----------
    masks:
        Axisymmetric ``MeshMasks`` defining the grid and ``plasma_node`` region.
    species:
        Particle species carrying base charge ``charge_c`` and ``macro_weight``.
    particles:
        Particle coordinates (and optional integer ``charge_state``).
    fixed_point:
        When ``True`` (default), rounds each of the 9 stencil weights to
        ``2**-40`` and accumulates ``int64`` counts so the result is strictly
        independent of particle ordering and matches ``deposit_tsc_fixed_kernel``
        bit-for-bit.
    fold_map:
        Optional precomputed output of :func:`build_plasma_fold_map`.
    """

    grid = masks.grid
    shape = grid.node_shape
    if particles.count == 0:
        return np.zeros(shape, dtype=np.float64)

    nr, nz = grid.cell_shape
    fmap = build_plasma_fold_map(masks) if fold_map is None else fold_map
    u_r, u_z = _tsc_logical_coords(masks, particles.r_m, particles.z_m)
    ir_m1, ir_0, ir_p1, wr_m1, wr_0, wr_p1, _, _, _ = tsc_weights_1d(u_r, nr + 1, reflect_low=True)
    jz_m1, jz_0, jz_p1, wz_m1, wz_0, wz_p1, _, _, _ = tsc_weights_1d(u_z, nz + 1, reflect_low=False)

    per_particle = species.charge_c * species.macro_weight
    node_count = shape[0] * shape[1]
    qm = None
    if particles.charge_state is not None:
        qm = np.maximum(particles.charge_state, 1).astype(np.int64)
    wm = particles.weight_mult

    r_terms = ((ir_m1, wr_m1), (ir_0, wr_0), (ir_p1, wr_p1))
    z_terms = ((jz_m1, wz_m1), (jz_0, wz_0), (jz_p1, wz_p1))

    if fixed_point:
        accumulator = np.zeros(node_count, dtype=np.int64)
        for ir, wr in r_terms:
            for jz, wz in z_terms:
                w2 = (wr * wz) if wm is None else (wr * wz * wm)
                counts = np.rint(w2 * FIXED_POINT_SCALE).astype(np.int64)
                if qm is not None:
                    counts = counts * qm
                np.add.at(accumulator, fmap[ir, jz], counts)
        return accumulator.reshape(shape).astype(np.float64) * (per_particle / FIXED_POINT_SCALE)

    charge = np.zeros(node_count, dtype=np.float64)
    scale = per_particle if qm is None else per_particle * qm.astype(np.float64)
    if wm is not None:
        scale = scale * wm
    for ir, wr in r_terms:
        for jz, wz in z_terms:
            np.add.at(charge, fmap[ir, jz], (wr * wz) * scale)
    return charge.reshape(shape)


def gather_nodes_tsc(
    masks: MeshMasks,
    node_values: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
    *,
    fold_map: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate the folded 3x3 TSC scalar field (exact adjoint of deposition)."""

    grid = masks.grid
    if node_values.shape != grid.node_shape:
        raise PIC2DValidationError("node_values shape must match masks.grid.node_shape")
    r_arr = np.asarray(r_m, dtype=np.float64)
    z_arr = np.asarray(z_m, dtype=np.float64)
    if r_arr.shape != z_arr.shape:
        raise PIC2DValidationError("r_m and z_m must have identical shapes")
    if r_arr.size == 0:
        return np.zeros_like(r_arr)

    nr, nz = grid.cell_shape
    fmap = build_plasma_fold_map(masks) if fold_map is None else fold_map
    vals_flat = np.ascontiguousarray(node_values, dtype=np.float64).ravel()

    u_r, u_z = _tsc_logical_coords(masks, r_arr, z_arr)
    ir_m1, ir_0, ir_p1, wr_m1, wr_0, wr_p1, _, _, _ = tsc_weights_1d(u_r, nr + 1, reflect_low=True)
    jz_m1, jz_0, jz_p1, wz_m1, wz_0, wz_p1, _, _, _ = tsc_weights_1d(u_z, nz + 1, reflect_low=False)

    out = np.zeros_like(r_arr, dtype=np.float64)
    for jz, wz in ((jz_m1, wz_m1), (jz_0, wz_0), (jz_p1, wz_p1)):
        p_m1 = vals_flat[fmap[ir_m1, jz]]
        p_0 = vals_flat[fmap[ir_0, jz]]
        p_p1 = vals_flat[fmap[ir_p1, jz]]
        out += wz * (wr_m1 * p_m1 + wr_0 * p_0 + wr_p1 * p_p1)
    return out


def gather_electric_field_tsc_ec(
    masks: MeshMasks,
    phi_v: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
    *,
    fold_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact energy-conserving negative analytical gradient of ``phi_TSC(r, z)``.

    Evaluates:
    ``E_r = -sum_{a,b} (dW_{r,a}/dr) W_{z,b} phi[fold(i_a, j_b)]``
    ``E_z = -sum_{a,b} W_{r,a} (dW_{z,b}/dz) phi[fold(i_a, j_b)]``

    Uses the exact same axis reflection and plasma-wall folding map as
    :func:`deposit_node_charge_tsc`, guaranteeing:
    * ``E_r(r = 0) == 0.0`` bitwise identically for any potential ``phi_v``;
    * exact reproduction of ``(-2 c1 r, -c2 - 2 c3 z)`` for any symmetric
      quadratic polynomial ``phi(r, z) = c0 + c1 r^2 + c2 z + c3 z^2`` on the
      unfolded stencil (including right down to ``r = 0``);
    * strict discrete variational energy conservation
      ``grad_x (sum_n Q_n(x) phi_n) == -q W E_TSC(x)`` everywhere up to walls.
    """

    grid = masks.grid
    if phi_v.shape != grid.node_shape:
        raise PIC2DValidationError("phi_v shape must match masks.grid.node_shape")
    r_arr = np.asarray(r_m, dtype=np.float64)
    z_arr = np.asarray(z_m, dtype=np.float64)
    if r_arr.shape != z_arr.shape:
        raise PIC2DValidationError("r_m and z_m must have identical shapes")
    if r_arr.size == 0:
        return np.zeros_like(r_arr), np.zeros_like(z_arr)

    nr, nz = grid.cell_shape
    fmap = build_plasma_fold_map(masks) if fold_map is None else fold_map
    phi_flat = np.ascontiguousarray(phi_v, dtype=np.float64).ravel()

    sgrid = getattr(masks, "stretched_grid", None)
    if sgrid is not None:
        u_r, u_z = _tsc_logical_coords(masks, r_arr, z_arr)
        ir_m1, ir_0, ir_p1, wr_m1, wr_0, wr_p1, dwr_m1, _, dwr_p1 = tsc_weights_1d(
            u_r, nr + 1, reflect_low=True, dx=1.0
        )
        jz_m1, jz_0, jz_p1, wz_m1, wz_0, wz_p1, dwz_m1, _, dwz_p1 = tsc_weights_1d(
            u_z, nz + 1, reflect_low=False, dx=1.0
        )
        inv_dr_tsc = 1.0 / _tsc_stretched_spacing_1d(u_r, nr, sgrid.dr_cells)
        inv_dz_tsc = 1.0 / _tsc_stretched_spacing_1d(u_z, nz, sgrid.dz_cells)
        dwr_m1 = dwr_m1 * inv_dr_tsc
        dwr_p1 = dwr_p1 * inv_dr_tsc
        dwz_m1 = dwz_m1 * inv_dz_tsc
        dwz_p1 = dwz_p1 * inv_dz_tsc
    else:
        u_r = r_arr / grid.dr_m
        u_z = (z_arr - grid.geometry.z_min_m) / grid.dz_m
        ir_m1, ir_0, ir_p1, wr_m1, wr_0, wr_p1, dwr_m1, _, dwr_p1 = tsc_weights_1d(
            u_r, nr + 1, reflect_low=True, dx=grid.dr_m
        )
        jz_m1, jz_0, jz_p1, wz_m1, wz_0, wz_p1, dwz_m1, _, dwz_p1 = tsc_weights_1d(
            u_z, nz + 1, reflect_low=False, dx=grid.dz_m
        )

    # Because dW_{-1} + dW_0 + dW_{+1} == 0 identically, writing the derivative in
    # difference form dW_{-1}*(p_{-1} - p_0) + dW_{+1}*(p_{+1} - p_0) eliminates
    # DC-offset cancellation (zero field for any constant phi, bitwise) while
    # preserving bitwise E_r(r = 0) == 0.0.
    p_m1_m1 = phi_flat[fmap[ir_m1, jz_m1]]
    p_0_m1 = phi_flat[fmap[ir_0, jz_m1]]
    p_p1_m1 = phi_flat[fmap[ir_p1, jz_m1]]
    p_m1_0 = phi_flat[fmap[ir_m1, jz_0]]
    p_0_0 = phi_flat[fmap[ir_0, jz_0]]
    p_p1_0 = phi_flat[fmap[ir_p1, jz_0]]
    p_m1_p1 = phi_flat[fmap[ir_m1, jz_p1]]
    p_0_p1 = phi_flat[fmap[ir_0, jz_p1]]
    p_p1_p1 = phi_flat[fmap[ir_p1, jz_p1]]

    grad_r = (
        wz_m1 * (dwr_m1 * (p_m1_m1 - p_0_m1) + dwr_p1 * (p_p1_m1 - p_0_m1))
        + wz_0 * (dwr_m1 * (p_m1_0 - p_0_0) + dwr_p1 * (p_p1_0 - p_0_0))
        + wz_p1 * (dwr_m1 * (p_m1_p1 - p_0_p1) + dwr_p1 * (p_p1_p1 - p_0_p1))
    )
    q_m1 = wr_m1 * p_m1_m1 + wr_0 * p_0_m1 + wr_p1 * p_p1_m1
    q_0 = wr_m1 * p_m1_0 + wr_0 * p_0_0 + wr_p1 * p_p1_0
    q_p1 = wr_m1 * p_m1_p1 + wr_0 * p_0_p1 + wr_p1 * p_p1_p1
    grad_z = dwz_m1 * (q_m1 - q_0) + dwz_p1 * (q_p1 - q_0)
    return -grad_r, -grad_z


@dataclass(frozen=True, slots=True)
class TSCNoiseComparisonMetric:
    """CIC vs TSC shot-noise and grid-crossing smoothness comparison metrics."""

    cic_density_rms_per_m3: float
    tsc_density_rms_per_m3: float
    density_rms_ratio: float
    density_variance_ratio: float
    cic_efield_rms_v_per_m: float
    tsc_efield_rms_v_per_m: float
    efield_rms_ratio: float
    efield_variance_ratio: float
    cic_high_k_density_rms_per_m3: float
    tsc_high_k_density_rms_per_m3: float
    high_k_density_rms_ratio: float
    cic_high_k_efield_rms_v_per_m: float
    tsc_high_k_efield_rms_v_per_m: float
    high_k_efield_rms_ratio: float
    cic_cell_crossing_efield_jump_rms_v_per_m: float
    tsc_cell_crossing_efield_jump_rms_v_per_m: float
    cell_crossing_efield_jump_ratio: float
    interior_nodes: int
    interior_particles: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "cic_density_rms_per_m3": self.cic_density_rms_per_m3,
            "tsc_density_rms_per_m3": self.tsc_density_rms_per_m3,
            "density_rms_ratio": self.density_rms_ratio,
            "density_variance_ratio": self.density_variance_ratio,
            "cic_efield_rms_v_per_m": self.cic_efield_rms_v_per_m,
            "tsc_efield_rms_v_per_m": self.tsc_efield_rms_v_per_m,
            "efield_rms_ratio": self.efield_rms_ratio,
            "efield_variance_ratio": self.efield_variance_ratio,
            "cic_high_k_density_rms_per_m3": self.cic_high_k_density_rms_per_m3,
            "tsc_high_k_density_rms_per_m3": self.tsc_high_k_density_rms_per_m3,
            "high_k_density_rms_ratio": self.high_k_density_rms_ratio,
            "cic_high_k_efield_rms_v_per_m": self.cic_high_k_efield_rms_v_per_m,
            "tsc_high_k_efield_rms_v_per_m": self.tsc_high_k_efield_rms_v_per_m,
            "high_k_efield_rms_ratio": self.high_k_efield_rms_ratio,
            "cic_cell_crossing_efield_jump_rms_v_per_m": self.cic_cell_crossing_efield_jump_rms_v_per_m,
            "tsc_cell_crossing_efield_jump_rms_v_per_m": self.tsc_cell_crossing_efield_jump_rms_v_per_m,
            "cell_crossing_efield_jump_ratio": self.cell_crossing_efield_jump_ratio,
            "interior_nodes": self.interior_nodes,
            "interior_particles": self.interior_particles,
        }


def _hann_high_k_rms(array_2d: np.ndarray, *, nyquist_fraction: float = 0.8) -> float:
    """Hann-windowed 2D FFT RMS amplitude in the upper-Nyquist corner band."""

    centered = array_2d - float(np.mean(array_2d))
    win = np.hanning(centered.shape[0])[:, None] * np.hanning(centered.shape[1])[None, :]
    spectrum = np.fft.rfft2(centered * win)
    kr = np.fft.fftfreq(centered.shape[0])[:, None]
    kz = np.fft.rfftfreq(centered.shape[1])[None, :]
    thresh = 0.5 * nyquist_fraction
    band = (np.abs(kr) >= thresh) & (np.abs(kz) >= thresh)
    if not band.any():
        band = (np.abs(kr) >= thresh) | (np.abs(kz) >= thresh)
    return float(np.sqrt(np.mean(np.abs(spectrum[band]) ** 2)))


def tsc_noise_comparison_metric(
    masks: MeshMasks,
    species: Species2D,
    particles: ParticleArrays,
    *,
    potentials: BoundaryPotentials | None = None,
    interior_margin: int = 3,
    nyquist_fraction: float = 0.8,
    fixed_point: bool = False,
) -> TSCNoiseComparisonMetric:
    """Benchmark CIC (bilinear) vs TSC (quadratic B-spline) shot noise on one cloud.

    Deposits the identical particle cloud with CIC and TSC, normalizes each by its
    exact axisymmetric shape volume (eliminating axis/wall volume bias), solves the
    same finite-volume Poisson operator against a uniform neutralizing background,
    and compares:

    1. All-wavenumber interior density RMS/variance (asymptotic 2D Parseval white-noise
       ratio ``(11/20)/(2/3) = 0.825`` in RMS, ``0.6806`` in variance).
    2. All-wavenumber interior gathered electric-field RMS/variance.
    3. Grid-scale Nyquist-band (``|k| >= nyquist_fraction * k_Nyq``) density and
       electric-field spectral RMS (asymptotically ``(2/pi)^2 = 0.405 < 0.5`` at Nyquist).
    4. Cell-boundary electric-field jump RMS across radial/axial grid lines (``C^0``
       TSC gather eliminates the piecewise-constant discontinuity of CIC EC gather).
    """

    if particles.count == 0:
        raise PIC2DValidationError("particles must be non-empty for noise comparison")
    bc_potentials = BoundaryPotentials(0.0, 0.0) if potentials is None else potentials
    grid = masks.grid
    nr, nz = grid.cell_shape
    if interior_margin < 1 or 2 * interior_margin + 2 >= nr or 2 * interior_margin + 2 >= nz:
        raise PIC2DValidationError("interior_margin is too large for grid dimensions")

    fmap = build_plasma_fold_map(masks)
    q_cic = kernels.deposit_node_charge(masks, species, particles, fixed_point=fixed_point)
    q_tsc = deposit_node_charge_tsc(masks, species, particles, fixed_point=fixed_point, fold_map=fmap)

    vol_cic = masks.shape_volume_m3
    vol_tsc = tsc_shape_volume_m3(masks, fold_map=fmap)

    n_cic = np.where(masks.plasma_node, q_cic / np.where(vol_cic > 0.0, vol_cic, np.inf) / species.charge_c, 0.0)
    n_tsc = np.where(masks.plasma_node, q_tsc / np.where(vol_tsc > 0.0, vol_tsc, np.inf) / species.charge_c, 0.0)

    # Identify largest rectangular interior sub-block inside plasma_node for spectral analysis.
    m = interior_margin
    i_max_rect = int(np.min(masks.top_plasma_cell[m : nz - m])) + 1
    if i_max_rect - m <= m + 2:
        raise PIC2DValidationError("plasma channel too narrow for requested interior_margin")
    sl = (slice(m, i_max_rect - m), slice(m, nz + 1 - m))
    n_cic_in = n_cic[sl]
    n_tsc_in = n_tsc[sl]

    cic_rho_rms = float(np.std(n_cic_in))
    tsc_rho_rms = float(np.std(n_tsc_in))
    rho_rms_ratio = tsc_rho_rms / cic_rho_rms if cic_rho_rms > 0.0 else 0.0

    # Poisson solve for charge fluctuation around uniform neutralizing background.
    n0 = (particles.count * species.macro_weight) / masks.plasma_volume_m3
    bg_cic = n0 * species.charge_c * vol_cic
    bg_tsc = n0 * species.charge_c * vol_tsc
    tsc_c2s = np.where(
        masks.plasma_node,
        masks.geometric_volume_m3 / np.where(vol_tsc > 0.0, vol_tsc, np.inf),
        0.0,
    )
    solver = Poisson2D(masks)
    phi_cic = solver.solve((q_cic - bg_cic) * masks.charge_to_source, bc_potentials).phi_v
    phi_tsc = solver.solve((q_tsc - bg_tsc) * tsc_c2s, bc_potentials).phi_v

    er_cic, ez_cic = kernels.gather_electric_field_ec(grid, phi_cic, particles.r_m, particles.z_m)
    er_tsc, ez_tsc = gather_electric_field_tsc_ec(masks, phi_tsc, particles.r_m, particles.z_m, fold_map=fmap)

    r_lo = m * grid.dr_m
    r_hi = (i_max_rect - m) * grid.dr_m
    z_lo = grid.geometry.z_min_m + m * grid.dz_m
    z_hi = grid.geometry.domain_z_max_m - m * grid.dz_m
    in_p = (
        (particles.r_m >= r_lo)
        & (particles.r_m <= r_hi)
        & (particles.z_m >= z_lo)
        & (particles.z_m <= z_hi)
    )
    if not in_p.any():
        raise PIC2DValidationError("no particles lie inside the interior comparison box")

    cic_e_rms = float(np.sqrt(np.mean(er_cic[in_p] ** 2 + ez_cic[in_p] ** 2)))
    tsc_e_rms = float(np.sqrt(np.mean(er_tsc[in_p] ** 2 + ez_tsc[in_p] ** 2)))
    e_rms_ratio = tsc_e_rms / cic_e_rms if cic_e_rms > 0.0 else 0.0

    # Grid-scale Nyquist-band spectral RMS for density and edge electric fields.
    cic_hk_rho = _hann_high_k_rms(n_cic_in, nyquist_fraction=nyquist_fraction)
    tsc_hk_rho = _hann_high_k_rms(n_tsc_in, nyquist_fraction=nyquist_fraction)
    hk_rho_ratio = tsc_hk_rho / cic_hk_rho if cic_hk_rho > 0.0 else 0.0

    er_edge_cic = -(phi_cic[1:, :] - phi_cic[:-1, :]) / grid.dr_m
    ez_edge_cic = -(phi_cic[:, 1:] - phi_cic[:, :-1]) / grid.dz_m
    er_edge_tsc = -(phi_tsc[1:, :] - phi_tsc[:-1, :]) / grid.dr_m
    ez_edge_tsc = -(phi_tsc[:, 1:] - phi_tsc[:, :-1]) / grid.dz_m
    sl_er = (slice(m, i_max_rect - m - 1), slice(m, nz + 1 - m))
    sl_ez = (slice(m, i_max_rect - m), slice(m, nz - m))

    cic_hk_e = float(
        np.hypot(
            _hann_high_k_rms(er_edge_cic[sl_er], nyquist_fraction=nyquist_fraction),
            _hann_high_k_rms(ez_edge_cic[sl_ez], nyquist_fraction=nyquist_fraction),
        )
    )
    tsc_hk_e = float(
        np.hypot(
            _hann_high_k_rms(er_edge_tsc[sl_er], nyquist_fraction=nyquist_fraction),
            _hann_high_k_rms(ez_edge_tsc[sl_ez], nyquist_fraction=nyquist_fraction),
        )
    )
    hk_e_ratio = tsc_hk_e / cic_hk_e if cic_hk_e > 0.0 else 0.0

    # Cell-crossing discontinuity jump across interior grid lines.
    rr_g, zz_g = np.meshgrid(
        grid.r_m[m : i_max_rect - m],
        grid.z_m[m : nz + 1 - m],
        indexing="ij",
    )
    rp = rr_g.ravel()
    zp = zz_g.ravel()
    eps_r = 1.0e-4 * grid.dr_m
    eps_z = 1.0e-4 * grid.dz_m

    erc_rm, _ = kernels.gather_electric_field_ec(grid, phi_cic, rp - eps_r, zp)
    erc_rp, _ = kernels.gather_electric_field_ec(grid, phi_cic, rp + eps_r, zp)
    _, ezc_zm = kernels.gather_electric_field_ec(grid, phi_cic, rp, zp - eps_z)
    _, ezc_zp = kernels.gather_electric_field_ec(grid, phi_cic, rp, zp + eps_z)

    ert_rm, _ = gather_electric_field_tsc_ec(masks, phi_tsc, rp - eps_r, zp, fold_map=fmap)
    ert_rp, _ = gather_electric_field_tsc_ec(masks, phi_tsc, rp + eps_r, zp, fold_map=fmap)
    _, ezt_zm = gather_electric_field_tsc_ec(masks, phi_tsc, rp, zp - eps_z, fold_map=fmap)
    _, ezt_zp = gather_electric_field_tsc_ec(masks, phi_tsc, rp, zp + eps_z, fold_map=fmap)

    cic_jump_rms = float(np.sqrt(np.mean((erc_rp - erc_rm) ** 2 + (ezc_zp - ezc_zm) ** 2)))
    tsc_jump_rms = float(np.sqrt(np.mean((ert_rp - ert_rm) ** 2 + (ezt_zp - ezt_zm) ** 2)))
    jump_ratio = tsc_jump_rms / cic_jump_rms if cic_jump_rms > 0.0 else 0.0

    return TSCNoiseComparisonMetric(
        cic_density_rms_per_m3=cic_rho_rms,
        tsc_density_rms_per_m3=tsc_rho_rms,
        density_rms_ratio=rho_rms_ratio,
        density_variance_ratio=rho_rms_ratio * rho_rms_ratio,
        cic_efield_rms_v_per_m=cic_e_rms,
        tsc_efield_rms_v_per_m=tsc_e_rms,
        efield_rms_ratio=e_rms_ratio,
        efield_variance_ratio=e_rms_ratio * e_rms_ratio,
        cic_high_k_density_rms_per_m3=cic_hk_rho,
        tsc_high_k_density_rms_per_m3=tsc_hk_rho,
        high_k_density_rms_ratio=hk_rho_ratio,
        cic_high_k_efield_rms_v_per_m=cic_hk_e,
        tsc_high_k_efield_rms_v_per_m=tsc_hk_e,
        high_k_efield_rms_ratio=hk_e_ratio,
        cic_cell_crossing_efield_jump_rms_v_per_m=cic_jump_rms,
        tsc_cell_crossing_efield_jump_rms_v_per_m=tsc_jump_rms,
        cell_crossing_efield_jump_ratio=jump_ratio,
        interior_nodes=int(n_cic_in.size),
        interior_particles=int(np.count_nonzero(in_p)),
    )


if wp is not None:
    F64 = wp.float64

    @wp.func
    def tsc_indices_1d(k: int, n_nodes: int, reflect_low: int) -> wp.vec3i:
        im1 = k - 1
        if im1 < 0:
            if reflect_low != 0:
                im1 = 1
            else:
                im1 = 0
        ip1 = k + 1
        if ip1 >= n_nodes:
            ip1 = n_nodes - 1
        return wp.vec3i(im1, k, ip1)

    @wp.func
    def tsc_weights_vec(d: F64) -> wp.vec3d:
        hm = F64(0.5) - d
        hp = F64(0.5) + d
        return wp.vec3d(F64(0.5) * (hm * hm), F64(0.75) - d * d, F64(0.5) * (hp * hp))

    @wp.func
    def tsc_dweights_vec(d: F64, inv_dx: F64) -> wp.vec3d:
        hm = F64(0.5) - d
        hp = F64(0.5) + d
        return wp.vec3d(-hm * inv_dx, F64(-2.0) * d * inv_dx, hp * inv_dx)

    @wp.kernel
    def deposit_tsc_fixed_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        scale: F64,
        fold_map: wp.array(dtype=wp.int32),
        accumulator: wp.array(dtype=wp.int64),
    ):
        """9-point fixed-point ``int64`` TSC deposition matching CPU bit-for-bit."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        ur = wp.clamp(r[p] / dr, F64(0.0), F64(nr))
        uz = wp.clamp((z[p] - z_min) / dz, F64(0.0), F64(nz))
        kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
        kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
        dr_off = ur - F64(kr)
        dz_off = uz - F64(kz)
        ir = tsc_indices_1d(kr, nr + 1, 1)
        jz = tsc_indices_1d(kz, nz + 1, 0)
        wr = tsc_weights_vec(dr_off)
        wz = tsc_weights_vec(dz_off)
        stride = nz + 1
        for a in range(3):
            row = ir[a] * stride
            wra = wr[a]
            for b in range(3):
                counts = wp.int64(wp.rint((wra * wz[b]) * scale))
                if counts != wp.int64(0):
                    dst = fold_map[row + jz[b]]
                    wp.atomic_add(accumulator, dst, counts)

    @wp.kernel
    def deposit_tsc_fixed_q_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        scale: F64,
        fold_map: wp.array(dtype=wp.int32),
        accumulator: wp.array(dtype=wp.int64),
    ):
        """Multi-charge-state 9-point fixed-point ``int64`` TSC deposition."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        ur = wp.clamp(r[p] / dr, F64(0.0), F64(nr))
        uz = wp.clamp((z[p] - z_min) / dz, F64(0.0), F64(nz))
        kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
        kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
        dr_off = ur - F64(kr)
        dz_off = uz - F64(kz)
        ir = tsc_indices_1d(kr, nr + 1, 1)
        jz = tsc_indices_1d(kz, nz + 1, 0)
        wr = tsc_weights_vec(dr_off)
        wz = tsc_weights_vec(dz_off)
        qm = wp.int64(wp.max(charge_state[p], 1))
        stride = nz + 1
        for a in range(3):
            row = ir[a] * stride
            wra = wr[a]
            for b in range(3):
                counts = wp.int64(wp.rint((wra * wz[b]) * scale)) * qm
                if counts != wp.int64(0):
                    dst = fold_map[row + jz[b]]
                    wp.atomic_add(accumulator, dst, counts)

    @wp.kernel
    def deposit_tsc_fixed_w_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        weight_mult: wp.array(dtype=F64),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        scale: F64,
        fold_map: wp.array(dtype=wp.int32),
        accumulator: wp.array(dtype=wp.int64),
    ):
        """Variable-weight + multi-charge-state 9-point fixed-point ``int64`` TSC deposition."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        ur = wp.clamp(r[p] / dr, F64(0.0), F64(nr))
        uz = wp.clamp((z[p] - z_min) / dz, F64(0.0), F64(nz))
        kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
        kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
        dr_off = ur - F64(kr)
        dz_off = uz - F64(kz)
        ir = tsc_indices_1d(kr, nr + 1, 1)
        jz = tsc_indices_1d(kz, nz + 1, 0)
        wr = tsc_weights_vec(dr_off)
        wz = tsc_weights_vec(dz_off)
        qm = wp.int64(wp.max(charge_state[p], 1))
        wp_scale = weight_mult[p] * scale
        stride = nz + 1
        for a in range(3):
            row = ir[a] * stride
            wra = wr[a]
            for b in range(3):
                counts = wp.int64(wp.rint((wra * wz[b]) * wp_scale)) * qm
                if counts != wp.int64(0):
                    dst = fold_map[row + jz[b]]
                    wp.atomic_add(accumulator, dst, counts)

    @wp.kernel
    def gather_efield_tsc_ec_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        phi: wp.array(dtype=F64),
        fold_map: wp.array(dtype=wp.int32),
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        e_r_out: wp.array(dtype=F64),
        e_z_out: wp.array(dtype=F64),
    ):
        """9-point exact analytical gradient TSC gather matching CPU to roundoff."""

        p = wp.tid()
        if p >= slots[slot]:
            return
        if alive[p] == 0:
            e_r_out[p] = F64(0.0)
            e_z_out[p] = F64(0.0)
            return
        ur = wp.clamp(r[p] / dr, F64(0.0), F64(nr))
        uz = wp.clamp((z[p] - z_min) / dz, F64(0.0), F64(nz))
        kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
        kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
        dr_off = ur - F64(kr)
        dz_off = uz - F64(kz)
        ir = tsc_indices_1d(kr, nr + 1, 1)
        jz = tsc_indices_1d(kz, nz + 1, 0)
        wr = tsc_weights_vec(dr_off)
        wz = tsc_weights_vec(dz_off)
        dwr = tsc_dweights_vec(dr_off, F64(1.0) / dr)
        dwz = tsc_dweights_vec(dz_off, F64(1.0) / dz)
        stride = nz + 1
        row0 = ir[0] * stride
        row1 = ir[1] * stride
        row2 = ir[2] * stride
        j0 = jz[0]
        j1 = jz[1]
        j2 = jz[2]
        p00 = phi[fold_map[row0 + j0]]
        p10 = phi[fold_map[row1 + j0]]
        p20 = phi[fold_map[row2 + j0]]
        p01 = phi[fold_map[row0 + j1]]
        p11 = phi[fold_map[row1 + j1]]
        p21 = phi[fold_map[row2 + j1]]
        p02 = phi[fold_map[row0 + j2]]
        p12 = phi[fold_map[row1 + j2]]
        p22 = phi[fold_map[row2 + j2]]
        grad_r = (
            wz[0] * (dwr[0] * (p00 - p10) + dwr[2] * (p20 - p10))
            + wz[1] * (dwr[0] * (p01 - p11) + dwr[2] * (p21 - p11))
            + wz[2] * (dwr[0] * (p02 - p12) + dwr[2] * (p22 - p12))
        )
        if r[p] <= F64(0.0):
            grad_r = F64(0.0)
        q0 = wr[0] * p00 + wr[1] * p10 + wr[2] * p20
        q1 = wr[0] * p01 + wr[1] * p11 + wr[2] * p21
        q2 = wr[0] * p02 + wr[1] * p12 + wr[2] * p22
        grad_z = dwz[0] * (q0 - q1) + dwz[2] * (q2 - q1)
        e_r_out[p] = -grad_r
        e_z_out[p] = -grad_z


def _require_warp_device(device: str):
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is unavailable")
    wp.init()
    requested = device.strip().lower()
    if requested == "cuda":
        requested = "cuda:0"
    if requested != "cpu" and not requested.startswith("cuda:"):
        raise PIC2DDeviceError("device must be 'cpu', 'cuda', or 'cuda:N'")
    try:
        return wp.get_device(requested)
    except (RuntimeError, ValueError) as error:
        raise PIC2DDeviceError(f"Warp device {requested!r} is unavailable") from error


def warp_deposit_node_charge_tsc(
    masks: MeshMasks,
    species: Species2D,
    particles: ParticleArrays,
    *,
    device: str = "cpu",
    fold_map: np.ndarray | None = None,
) -> np.ndarray:
    """Launch ``deposit_tsc_fixed_kernel`` (or ``_q_kernel``) on a Warp device."""

    dev = _require_warp_device(device)
    grid = masks.grid
    shape = grid.node_shape
    n_p = particles.count
    if n_p == 0:
        return np.zeros(shape, dtype=np.float64)

    nr, nz = grid.cell_shape
    fmap = build_plasma_fold_map(masks) if fold_map is None else fold_map
    r_d = wp.array(np.ascontiguousarray(particles.r_m, dtype=np.float64), dtype=wp.float64, device=dev)
    z_d = wp.array(np.ascontiguousarray(particles.z_m, dtype=np.float64), dtype=wp.float64, device=dev)
    alive_d = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    slots_d = wp.array(np.array([n_p], dtype=np.int32), dtype=wp.int32, device=dev)
    fold_d = wp.array(np.ascontiguousarray(fmap.ravel(), dtype=np.int32), dtype=wp.int32, device=dev)
    acc_d = wp.zeros(shape[0] * shape[1], dtype=wp.int64, device=dev)

    if particles.charge_state is not None:
        q_d = wp.array(np.ascontiguousarray(particles.charge_state, dtype=np.int32), dtype=wp.int32, device=dev)
        wp.launch(
            deposit_tsc_fixed_q_kernel,
            dim=n_p,
            inputs=[
                r_d, z_d, alive_d, q_d, slots_d, 0,
                grid.dr_m, grid.dz_m, grid.geometry.z_min_m, nr, nz,
                FIXED_POINT_SCALE, fold_d, acc_d,
            ],
            device=dev,
        )
    else:
        wp.launch(
            deposit_tsc_fixed_kernel,
            dim=n_p,
            inputs=[
                r_d, z_d, alive_d, slots_d, 0,
                grid.dr_m, grid.dz_m, grid.geometry.z_min_m, nr, nz,
                FIXED_POINT_SCALE, fold_d, acc_d,
            ],
            device=dev,
        )
    wp.synchronize_device(dev)
    per_particle = species.charge_c * species.macro_weight
    return acc_d.numpy().reshape(shape).astype(np.float64) * (per_particle / FIXED_POINT_SCALE)


def warp_gather_electric_field_tsc_ec(
    masks: MeshMasks,
    phi_v: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
    *,
    device: str = "cpu",
    fold_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Launch ``gather_efield_tsc_ec_kernel`` on a Warp device."""

    dev = _require_warp_device(device)
    grid = masks.grid
    if phi_v.shape != grid.node_shape:
        raise PIC2DValidationError("phi_v shape must match masks.grid.node_shape")
    r_arr = np.ascontiguousarray(np.asarray(r_m, dtype=np.float64))
    z_arr = np.ascontiguousarray(np.asarray(z_m, dtype=np.float64))
    if r_arr.shape != z_arr.shape:
        raise PIC2DValidationError("r_m and z_m must have identical shapes")
    orig_shape = r_arr.shape
    r_flat = r_arr.ravel()
    z_flat = z_arr.ravel()
    n_p = r_flat.size
    if n_p == 0:
        return np.zeros(orig_shape, dtype=np.float64), np.zeros(orig_shape, dtype=np.float64)

    nr, nz = grid.cell_shape
    fmap = build_plasma_fold_map(masks) if fold_map is None else fold_map
    r_d = wp.array(r_flat, dtype=wp.float64, device=dev)
    z_d = wp.array(z_flat, dtype=wp.float64, device=dev)
    alive_d = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    slots_d = wp.array(np.array([n_p], dtype=np.int32), dtype=wp.int32, device=dev)
    phi_d = wp.array(np.ascontiguousarray(phi_v, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)
    fold_d = wp.array(np.ascontiguousarray(fmap.ravel(), dtype=np.int32), dtype=wp.int32, device=dev)
    er_d = wp.zeros(n_p, dtype=wp.float64, device=dev)
    ez_d = wp.zeros(n_p, dtype=wp.float64, device=dev)

    wp.launch(
        gather_efield_tsc_ec_kernel,
        dim=n_p,
        inputs=[
            r_d, z_d, alive_d, slots_d, 0,
            phi_d, fold_d, grid.dr_m, grid.dz_m, grid.geometry.z_min_m, nr, nz,
            er_d, ez_d,
        ],
        device=dev,
    )
    wp.synchronize_device(dev)
    return er_d.numpy().reshape(orig_shape), ez_d.numpy().reshape(orig_shape)


__all__ = [
    "FIXED_POINT_SCALE",
    "TSCNoiseComparisonMetric",
    "build_plasma_fold_map",
    "deposit_node_charge_tsc",
    "gather_electric_field_tsc_ec",
    "gather_nodes_tsc",
    "tsc_noise_comparison_metric",
    "tsc_shape_volume_m3",
    "tsc_weights_1d",
    "warp_deposit_node_charge_tsc",
    "warp_gather_electric_field_tsc_ec",
]
if wp is not None:
    __all__.extend(
        [
            "deposit_tsc_fixed_kernel",
            "deposit_tsc_fixed_q_kernel",
            "deposit_tsc_fixed_w_kernel",
            "gather_efield_tsc_ec_kernel",
            "tsc_dweights_vec",
            "tsc_indices_1d",
            "tsc_weights_vec",
        ]
    )
