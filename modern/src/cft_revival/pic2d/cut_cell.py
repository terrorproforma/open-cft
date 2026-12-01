"""Tier 2.1: Cut-cell / embedded-boundary (EB) sub-cell geometry for axisymmetric PIC2D.

Replaces one-cell staircasing in oblique diverging/converging cones with exact
cylindrical finite-volume sub-cell metrics (Johansen-Colella aperture-weighted
conductances, exact dual-cell volumes, exact piecewise-linear/smooth wall
segments and outward unit normals, and exact analytic particle-wall
intersection/reflection/incidence-angle utilities for both CPU and Warp).

Design contracts
----------------
* **Exact straight-channel limit**: when the wall lies on a radial grid line
  (``bore_radius_m == exit_radius_m``), ``cond_r_eb``, ``cond_z_eb``, and
  ``node_volume_eb`` agree with ``build_mesh_masks`` to machine precision
  (``< 1e-12``).
* **Exact cylindrical volume conservation**: ``node_volume_eb.sum()`` partitions
  the exact plasma volume (bore + conical frustum + optional plume) to machine
  precision (``< 1e-11``) for arbitrary diverging, converging, and straight
  channels, eliminating the ``O(dr)`` staircasing volume error.
* **Discrete divergence consistency & SPD operator**: ``cond_r_eb >= 0`` and
  ``cond_z_eb >= 0`` define a symmetric positive semi-definite discrete
  divergence operator (strictly SPD on unknown interior/cut nodes) satisfying
  the exact discrete divergence identity for every linear potential
  ``phi(r, z) = c_0 + c_r r + c_z z`` and achieving 2nd-order ``O(h^2)``
  convergence on oblique cones.
* **Dielectric continuity across cut boundaries**: when ``DielectricWallConfig``
  is enabled, radial edges straddling the plasma/ceramic interface use the exact
  length-averaged series harmonic permittivity (enforcing normal ``D = eps E``
  continuity), while axial edges use exact cylindrical area-weighted parallel
  permittivity.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite, pi
from numbers import Real
from typing import Any

import numpy as np

from .models import (
    EPSILON_0_F_PER_M,
    ChannelGeometry,
    DielectricWallConfig,
    Grid2D,
    PIC2DValidationError,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

_SNAP_TOL: float = 1.0e-13
_GEOM_TOL_FACTOR: float = 1.0e-9

# Wall material IDs shared by CPU piecewise wall profiles and GPU cut-cell wall kernels.
WALL_MAT_CONDUCTOR: int = 0
WALL_MAT_AL2O3: int = 1
WALL_MAT_BN: int = 2

_WALL_MATERIAL_IDS: dict[str, int] = {
    "conductor": WALL_MAT_CONDUCTOR,
    "metal": WALL_MAT_CONDUCTOR,
    "al2o3": WALL_MAT_AL2O3,
    "alumina": WALL_MAT_AL2O3,
    "bn": WALL_MAT_BN,
    "boron_nitride": WALL_MAT_BN,
}


def resolve_wall_material_id(material: str | int) -> int:
    """Resolve a ceramic/conductor wall material name or integer ID."""

    if isinstance(material, bool):
        raise PIC2DValidationError("wall material must be a string or non-negative integer")
    if isinstance(material, (int, np.integer)):
        mat_id = int(material)
        if mat_id < 0:
            raise PIC2DValidationError(f"wall material ID must be >= 0, got {mat_id}")
        return mat_id
    if not isinstance(material, str):
        raise PIC2DValidationError(
            f"wall material must be a string or integer, not {type(material).__name__}"
        )
    key = material.strip().lower()
    if key not in _WALL_MATERIAL_IDS:
        raise PIC2DValidationError(
            f"unknown wall material {material!r}; expected one of {sorted(_WALL_MATERIAL_IDS)}"
        )
    return _WALL_MATERIAL_IDS[key]


def _validate_fraction(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    out = float(value)
    if not isfinite(out) or not (0.0 <= out < 1.0):
        raise PIC2DValidationError(f"{name} must be finite and lie in [0, 1)")
    return out


def _validate_positive_int(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    out = int(value)
    if out < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return out


@dataclass(frozen=True, slots=True)
class CutCellConfig:
    """Configuration for embedded-boundary (EB) sub-cell finite-volume geometry."""

    enabled: bool = False
    min_aperture_fraction: float = 1.0e-4
    min_volume_fraction: float = 1.0e-4
    subsamples_per_edge: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise PIC2DValidationError("cut_cell.enabled must be a bool")
        object.__setattr__(
            self,
            "min_aperture_fraction",
            _validate_fraction("cut_cell.min_aperture_fraction", self.min_aperture_fraction),
        )
        object.__setattr__(
            self,
            "min_volume_fraction",
            _validate_fraction("cut_cell.min_volume_fraction", self.min_volume_fraction),
        )
        object.__setattr__(
            self,
            "subsamples_per_edge",
            _validate_positive_int("cut_cell.subsamples_per_edge", self.subsamples_per_edge, 1),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "min_aperture_fraction": self.min_aperture_fraction,
            "min_volume_fraction": self.min_volume_fraction,
            "subsamples_per_edge": self.subsamples_per_edge,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CutCellConfig:
        if not isinstance(data, Mapping):
            raise PIC2DValidationError("CutCellConfig.from_dict expects a mapping")
        return cls(
            enabled=data.get("enabled", False),
            min_aperture_fraction=data.get("min_aperture_fraction", 1.0e-4),
            min_volume_fraction=data.get("min_volume_fraction", 1.0e-4),
            subsamples_per_edge=data.get("subsamples_per_edge", 32),
        )


@dataclass(frozen=True, slots=True)
class CutCellGeometry:
    """Exact axisymmetric sub-cell finite-volume metrics for one ``Grid2D``.

    Array shapes follow the codebase's radial-major convention:
    * Cell arrays: ``(nr, nz)``
    * Node arrays: ``(nr + 1, nz + 1)``
    * Radial edge arrays (connecting ``(i, j)`` to ``(i + 1, j)``): ``(nr, nz + 1)``
    * Axial edge arrays (connecting ``(i, j)`` to ``(i, j + 1)``): ``(nr + 1, nz)``
    * Per-column wall segment arrays: ``(nz,)``
    """

    grid: Grid2D
    config: CutCellConfig
    cell_plasma_fraction: np.ndarray
    edge_r_aperture: np.ndarray
    edge_z_aperture: np.ndarray
    cond_r_eb: np.ndarray
    cond_z_eb: np.ndarray
    node_volume_eb: np.ndarray
    wall_segment_z0: np.ndarray
    wall_segment_z1: np.ndarray
    wall_segment_r0: np.ndarray
    wall_segment_r1: np.ndarray
    wall_normal_r: np.ndarray
    wall_normal_z: np.ndarray
    wall_area_m2: np.ndarray
    # Companion fields for drop-in field solvers, ECsim, and small-cell handling
    plasma_cond_r_eb: np.ndarray
    plasma_cond_z_eb: np.ndarray
    diagonal_eb: np.ndarray
    cell_dielectric_fraction: np.ndarray
    plasma_node_eb: np.ndarray
    active_node_eb: np.ndarray
    cut_cell_mask: np.ndarray
    small_cell_mask: np.ndarray
    regularized_node_volume_eb: np.ndarray
    backing_node_eb: np.ndarray
    dielectric_relative_permittivity: float = 0.0
    backing_potential_v: float = 0.0
    plasma_volume_m3: float = 0.0
    channel_volume_m3: float = 0.0

    @property
    def has_dielectric(self) -> bool:
        return self.dielectric_relative_permittivity > 0.0

    @property
    def has_plume(self) -> bool:
        return self.grid.geometry.has_plume

    @property
    def cut_cell_count(self) -> int:
        return int(np.count_nonzero(self.cut_cell_mask))

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "plasma_volume_m3": self.plasma_volume_m3,
            "channel_volume_m3": self.channel_volume_m3,
            "cut_cells": self.cut_cell_count,
            "small_cells": int(np.count_nonzero(self.small_cell_mask)),
            "plasma_nodes": int(np.count_nonzero(self.plasma_node_eb)),
            "active_nodes": int(np.count_nonzero(self.active_node_eb)),
            "total_wall_area_m2": float(np.sum(self.wall_area_m2)),
            "has_dielectric": self.has_dielectric,
            "dielectric_relative_permittivity": self.dielectric_relative_permittivity,
            "backing_potential_v": self.backing_potential_v,
        }


def analytic_channel_volume_m3(geometry: ChannelGeometry) -> float:
    """Exact analytic cylindrical plasma volume (bore + conical frustum + optional plume)."""

    l_bore = geometry.cone_start_z_m - geometry.z_min_m
    l_cone = geometry.z_max_m - geometry.cone_start_z_m
    r0 = geometry.bore_radius_m
    r1 = geometry.exit_radius_m
    vol_bore = pi * (r0 * r0) * l_bore
    vol_cone = (pi / 3.0) * l_cone * (r0 * r0 + r0 * r1 + r1 * r1)
    vol_plume = 0.0
    if geometry.has_plume:
        assert geometry.plume_radius_m is not None and geometry.plume_length_m is not None
        vol_plume = pi * (geometry.plume_radius_m**2) * geometry.plume_length_m
    return float(vol_bore + vol_cone + vol_plume)


def _channel_wall_radius(geometry: ChannelGeometry, z_m: np.ndarray | float) -> np.ndarray:
    """Continuous channel wall radius on ``[z_min_m, z_max_m]`` (ignoring any plume jump)."""

    z = np.asarray(z_m, dtype=np.float64)
    if geometry.cone_start_z_m >= geometry.z_max_m:
        return np.full_like(z, geometry.bore_radius_m, dtype=np.float64)
    slope = (geometry.exit_radius_m - geometry.bore_radius_m) / (
        geometry.z_max_m - geometry.cone_start_z_m
    )
    return geometry.bore_radius_m + slope * np.clip(
        z - geometry.cone_start_z_m, 0.0, geometry.z_max_m - geometry.cone_start_z_m
    )


def _linear_cyl_volume(
    r_lo: np.ndarray,
    r_hi: np.ndarray,
    r_a: np.ndarray,
    r_b: np.ndarray,
    dz_seg: np.ndarray,
) -> np.ndarray:
    """Exact cylindrical volume of ``{(r, z) in [r_lo, r_hi] x [0, dz_seg] : r <= R(z)}``.

    ``R(z)`` varies linearly from ``r_a`` to ``r_b`` across ``dz_seg``.
    All inputs broadcast under standard NumPy rules.
    """

    r_min = np.minimum(r_a, r_b)
    r_max = np.maximum(r_a, r_b)
    d_r = r_max - r_min
    full_cross = r_hi * r_hi - r_lo * r_lo

    # Handle constant-R segments safely without division by zero.
    safe_dr = np.where(d_r > 0.0, d_r, 1.0)
    s_lo = np.clip((r_lo - r_min) / safe_dr, 0.0, 1.0)
    s_hi = np.clip((r_hi - r_min) / safe_dr, 0.0, 1.0)
    y0 = np.clip(r_min, r_lo, r_hi)
    y1 = np.clip(r_max, r_lo, r_hi)
    frustum_term = (s_hi - s_lo) * ((y0 * y0 + y0 * y1 + y1 * y1) / 3.0 - r_lo * r_lo)
    full_term = (1.0 - s_hi) * full_cross
    vol_sloped = pi * dz_seg * (frustum_term + full_term)

    r_const = np.clip(r_min, r_lo, r_hi)
    vol_const = pi * dz_seg * (r_const * r_const - r_lo * r_lo)

    vol = np.where(
        r_max <= r_lo,
        0.0,
        np.where(
            r_min >= r_hi,
            pi * dz_seg * full_cross,
            np.where(d_r > 0.0, vol_sloped, vol_const),
        ),
    )
    return np.maximum(vol, 0.0)


def _linear_r_aperture(
    r_face: np.ndarray,
    r_a: np.ndarray,
    r_b: np.ndarray,
) -> np.ndarray:
    """Exact axial fraction of a linear segment where ``r_face <= R(z)``."""

    r_min = np.minimum(r_a, r_b)
    r_max = np.maximum(r_a, r_b)
    d_r = r_max - r_min
    safe_dr = np.where(d_r > 0.0, d_r, 1.0)
    frac = np.where(
        r_face <= r_min,
        1.0,
        np.where(
            r_face >= r_max,
            0.0,
            np.where(d_r > 0.0, (r_max - r_face) / safe_dr, 0.0),
        ),
    )
    return np.clip(frac, 0.0, 1.0)


def _linear_series_eps_r(
    r_lo: np.ndarray,
    r_hi: np.ndarray,
    r_a: np.ndarray,
    r_b: np.ndarray,
    eps_r: float,
) -> np.ndarray:
    """Exact z-averaged series harmonic relative permittivity across ``[r_lo, r_hi]``.

    At each axial coordinate ``z``, the radial interval ``[r_lo, r_hi]`` is split
    into plasma ``[r_lo, clip(R(z), r_lo, r_hi)]`` (relative permittivity 1) and
    dielectric ``[clip(R(z), r_lo, r_hi), r_hi]`` (relative permittivity ``eps_r``)
    in series, giving local effective relative permittivity:

        eps_eff(theta) = eps_r / (1 + (eps_r - 1) * theta),
        theta = clip((R(z) - r_lo) / (r_hi - r_lo), 0, 1).

    Integrating analytically over the linear segment ``R(z)`` from ``r_a`` to
    ``r_b`` produces an exact closed-form average that reduces to ``1`` in pure
    plasma, ``eps_r`` in pure dielectric, and the exact series capacitor harmonic
    mean for a sub-cell cylindrical boundary.
    """

    if abs(eps_r - 1.0) <= 1.0e-12:
        return np.ones(np.broadcast_shapes(r_lo.shape, r_hi.shape, r_a.shape, r_b.shape), dtype=np.float64)

    dr = r_hi - r_lo
    r_min = np.minimum(r_a, r_b)
    r_max = np.maximum(r_a, r_b)
    d_r = r_max - r_min
    safe_dr = np.where(d_r > 0.0, d_r, 1.0)

    s_lo = np.clip((r_lo - r_min) / safe_dr, 0.0, 1.0)
    s_hi = np.clip((r_hi - r_min) / safe_dr, 0.0, 1.0)

    th0 = np.clip((r_min - r_lo) / dr, 0.0, 1.0)
    th1 = np.clip((r_max - r_lo) / dr, 0.0, 1.0)
    d_th = th1 - th0
    k = eps_r - 1.0

    # Integral on [s_lo, s_hi] where theta moves linearly from th0 to th1.
    denom0 = 1.0 + k * th0
    denom1 = 1.0 + k * th1
    safe_dth = np.where(d_th > 1.0e-14, d_th, 1.0)
    cut_mean_log = (eps_r / (k * safe_dth)) * np.log(denom1 / denom0)
    cut_mean_pt = eps_r / (1.0 + k * 0.5 * (th0 + th1))
    cut_mean = np.where(d_th > 1.0e-14, cut_mean_log, cut_mean_pt)

    avg_sloped = s_lo * eps_r + (s_hi - s_lo) * cut_mean + (1.0 - s_hi) * 1.0
    th_const = np.clip((0.5 * (r_min + r_max) - r_lo) / dr, 0.0, 1.0)
    avg_const = eps_r / (1.0 + k * th_const)

    return np.where(
        r_max <= r_lo,
        eps_r,
        np.where(
            r_min >= r_hi,
            1.0,
            np.where(d_r > 0.0, avg_sloped, avg_const),
        ),
    )


def _snap_unit_interval(values: np.ndarray) -> np.ndarray:
    """Snap values within ``_SNAP_TOL`` of 0 or 1 to exact 0.0 or 1.0."""

    out = np.clip(values, 0.0, 1.0)
    out = np.where(out <= _SNAP_TOL, 0.0, out)
    out = np.where(out >= 1.0 - _SNAP_TOL, 1.0, out)
    return out


def _evaluate_wall_profile(
    geometry: ChannelGeometry,
    z_arr: np.ndarray,
    is_plume: np.ndarray,
    wall_radius_fn: Callable[[np.ndarray], np.ndarray] | None,
) -> np.ndarray:
    """Evaluate wall radius at ``z_arr`` for channel vs plume intervals."""

    if wall_radius_fn is not None:
        r_vals = np.asarray(wall_radius_fn(z_arr), dtype=np.float64)
        if r_vals.shape != z_arr.shape:
            r_vals = np.broadcast_to(r_vals, z_arr.shape).copy()
        if not np.all(np.isfinite(r_vals)) or np.any(r_vals <= 0.0):
            raise PIC2DValidationError("wall_radius_fn must return finite positive radii")
        return r_vals
    r_chan = _channel_wall_radius(geometry, z_arr)
    if geometry.has_plume:
        assert geometry.plume_radius_m is not None
        return np.where(is_plume, float(geometry.plume_radius_m), r_chan)
    return r_chan


def _subsegments_for_intervals(
    geometry: ChannelGeometry,
    z0: np.ndarray,
    z1: np.ndarray,
    is_plume: np.ndarray,
    wall_radius_fn: Callable[[np.ndarray], np.ndarray] | None,
    subsamples: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decompose 1-D axial intervals ``[z0, z1]`` into linear ``(r_a, r_b, dz_seg)`` pieces.

    For piecewise-linear ``ChannelGeometry`` (``wall_radius_fn is None``), each
    interval is split only at ``cone_start_z_m`` if that breakpoint falls
    strictly inside the interval (at most 2 exact sub-segments). For a general
    smooth ``wall_radius_fn``, each interval is subdivided into ``subsamples``
    uniform piecewise-linear sub-segments.
    """

    if wall_radius_fn is None:
        z_cone = geometry.cone_start_z_m
        splits = (~is_plume) & (z0 < z_cone) & (z_cone < z1)
        if not np.any(splits):
            r_a = _evaluate_wall_profile(geometry, z0, is_plume, None)
            r_b = _evaluate_wall_profile(geometry, z1, is_plume, None)
            return [(r_a, r_b, z1 - z0)]
        z_mid_split = np.where(splits, z_cone, z1)
        r_a1 = _evaluate_wall_profile(geometry, z0, is_plume, None)
        r_b1 = _evaluate_wall_profile(geometry, z_mid_split, is_plume, None)
        dz1 = z_mid_split - z0

        r_a2 = r_b1
        r_b2 = _evaluate_wall_profile(geometry, z1, is_plume, None)
        dz2 = np.where(splits, z1 - z_cone, 0.0)
        return [(r_a1, r_b1, dz1), (r_a2, r_b2, dz2)]

    # Smooth wall_radius_fn: subdivide into `subsamples` sub-intervals.
    n_sub = int(subsamples)
    fracs = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float64)
    z_pts = z0[:, None] + (z1 - z0)[:, None] * fracs[None, :]
    plume_pts = np.broadcast_to(is_plume[:, None], z_pts.shape)
    r_pts = _evaluate_wall_profile(geometry, z_pts, plume_pts, wall_radius_fn)
    dz_sub = (z1 - z0) / float(n_sub)
    return [(r_pts[:, s], r_pts[:, s + 1], dz_sub) for s in range(n_sub)]


_DEFAULT_CUT_CELL_CONFIG = CutCellConfig()


def build_cut_cell_geometry(
    grid: Grid2D,
    *,
    dielectric: DielectricWallConfig | None = None,
    config: CutCellConfig = _DEFAULT_CUT_CELL_CONFIG,
    wall_radius_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> CutCellGeometry:
    """Build exact sub-cell embedded-boundary finite-volume metrics for ``grid``.

    Parameters
    ----------
    grid:
        Axisymmetric ``Grid2D`` defining the bounding box and ``ChannelGeometry``.
    dielectric:
        Optional ``DielectricWallConfig`` enabling finite-permittivity ceramic
        walls outside ``r = R_wall(z)`` up to ``outer_radius_m``.
    config:
        ``CutCellConfig`` specifying small-cell/aperture thresholds and smooth-wall
        subsampling density.
    wall_radius_fn:
        Optional smooth callable ``z_m -> R_wall(z_m)`` overriding the built-in
        piecewise-linear ``ChannelGeometry`` profile; integrated with
        ``config.subsamples_per_edge`` linear sub-segments per half-cell.
    """

    if not isinstance(grid, Grid2D):
        raise PIC2DValidationError("grid must be a Grid2D instance")
    if not isinstance(config, CutCellConfig):
        raise PIC2DValidationError("config must be a CutCellConfig instance")
    if dielectric is not None and not isinstance(dielectric, DielectricWallConfig):
        raise PIC2DValidationError("dielectric must be a DielectricWallConfig or None")

    geometry = grid.geometry
    nr, nz = grid.cell_shape
    r = grid.r_m
    z = grid.z_m
    dr = grid.dr_m
    dz = grid.dz_m
    r_mid = 0.5 * (r[:-1] + r[1:])  # (nr,)
    z_mid = 0.5 * (z[:-1] + z[1:])  # (nz,)
    tol = _GEOM_TOL_FACTOR * dr

    j_exit = round(geometry.channel_length_m / dz) if geometry.has_plume else nz
    col_is_plume = np.zeros(nz, dtype=bool)
    if geometry.has_plume:
        col_is_plume[j_exit:] = True

    # Half-cell axial intervals: left [z_j, z_mid_j] and right [z_mid_j, z_{j+1}] for each column j.
    left_segs = _subsegments_for_intervals(
        geometry, z[:-1], z_mid, col_is_plume, wall_radius_fn, config.subsamples_per_edge
    )
    right_segs = _subsegments_for_intervals(
        geometry, z_mid, z[1:], col_is_plume, wall_radius_fn, config.subsamples_per_edge
    )

    # 1. Exact 4-quadrant cylindrical plasma volumes for every cell (i, j):
    #    inner radial half [r_i, r_mid_i], outer radial half [r_mid_i, r_{i+1}],
    #    left axial half [z_j, z_mid_j], right axial half [z_mid_j, z_{j+1}].
    r_i = r[:-1, None]
    r_m = r_mid[:, None]
    r_ip1 = r[1:, None]

    vol_q00 = np.zeros((nr, nz), dtype=np.float64)
    vol_q10 = np.zeros((nr, nz), dtype=np.float64)
    for r_a, r_b, dz_seg in left_segs:
        vol_q00 += _linear_cyl_volume(r_i, r_m, r_a[None, :], r_b[None, :], dz_seg[None, :])
        vol_q10 += _linear_cyl_volume(r_m, r_ip1, r_a[None, :], r_b[None, :], dz_seg[None, :])

    vol_q01 = np.zeros((nr, nz), dtype=np.float64)
    vol_q11 = np.zeros((nr, nz), dtype=np.float64)
    for r_a, r_b, dz_seg in right_segs:
        vol_q01 += _linear_cyl_volume(r_i, r_m, r_a[None, :], r_b[None, :], dz_seg[None, :])
        vol_q11 += _linear_cyl_volume(r_m, r_ip1, r_a[None, :], r_b[None, :], dz_seg[None, :])

    cell_plasma_vol = vol_q00 + vol_q10 + vol_q01 + vol_q11
    full_cell_vol = pi * (r[1:] ** 2 - r[:-1] ** 2) * dz  # (nr,)
    cell_plasma_fraction = _snap_unit_interval(cell_plasma_vol / full_cell_vol[:, None])

    # Assemble exact dual-cell cylindrical plasma volumes at every node (nr+1, nz+1).
    node_volume_eb = np.zeros((nr + 1, nz + 1), dtype=np.float64)
    node_volume_eb[:-1, :-1] += vol_q00
    node_volume_eb[1:, :-1] += vol_q10
    node_volume_eb[:-1, 1:] += vol_q01
    node_volume_eb[1:, 1:] += vol_q11

    # Full geometric dual-cell volumes (for small-cell regularization).
    inner_full_q = pi * (r_mid**2 - r[:-1] ** 2) * (0.5 * dz)
    outer_full_q = pi * (r[1:] ** 2 - r_mid**2) * (0.5 * dz)
    full_node_vol = np.zeros((nr + 1, nz + 1), dtype=np.float64)
    for dj in (0, 1):
        full_node_vol[:-1, dj : nz + dj] += inner_full_q[:, None]
        full_node_vol[1:, dj : nz + dj] += outer_full_q[:, None]

    # 2. Exact radial dual-face apertures (nr, nz+1) at r = r_mid[i].
    #    Half-cell face length in column j left [z_j, z_mid_j] contributes to radial edge (i, j);
    #    half-cell face length in column j right [z_mid_j, z_{j+1}] contributes to radial edge (i, j+1).
    dz_half = 0.5 * dz
    ap_left_half = np.zeros((nr, nz), dtype=np.float64)
    for r_a, r_b, dz_seg in left_segs:
        ap_left_half += _linear_r_aperture(r_m, r_a[None, :], r_b[None, :]) * (
            dz_seg[None, :] / dz_half
        )
    ap_right_half = np.zeros((nr, nz), dtype=np.float64)
    for r_a, r_b, dz_seg in right_segs:
        ap_right_half += _linear_r_aperture(r_m, r_a[None, :], r_b[None, :]) * (
            dz_seg[None, :] / dz_half
        )
    ap_left_half = _snap_unit_interval(ap_left_half)
    ap_right_half = _snap_unit_interval(ap_right_half)

    edge_r_aperture = np.zeros((nr, nz + 1), dtype=np.float64)
    edge_r_aperture[:, 0] = ap_left_half[:, 0]
    edge_r_aperture[:, 1:-1] = 0.5 * (ap_right_half[:, :-1] + ap_left_half[:, 1:])
    edge_r_aperture[:, nz] = ap_right_half[:, nz - 1]
    edge_r_aperture = _snap_unit_interval(edge_r_aperture)

    radial_half_cond = EPSILON_0_F_PER_M * 2.0 * pi * r_mid * dz_half / dr  # (nr,)
    plasma_cond_r_eb = np.zeros((nr, nz + 1), dtype=np.float64)
    plasma_cond_r_eb[:, :-1] += ap_left_half * radial_half_cond[:, None]
    plasma_cond_r_eb[:, 1:] += ap_right_half * radial_half_cond[:, None]

    # 3. Exact axial dual-face apertures (nr+1, nz) at z = z_mid[j].
    r_node_lo = np.concatenate(([0.0], r_mid))[:, None]  # (nr+1, 1)
    r_node_hi = np.concatenate((r_mid, [r[nr]]))[:, None]  # (nr+1, 1)
    r_wall_mid = _evaluate_wall_profile(geometry, z_mid, col_is_plume, wall_radius_fn)[None, :]  # (1, nz)

    r_eff_z = np.clip(r_wall_mid, r_node_lo, r_node_hi)
    full_axial_area = pi * (r_node_hi**2 - r_node_lo**2)  # (nr+1, 1)
    plasma_axial_area = np.maximum(pi * (r_eff_z**2 - r_node_lo**2), 0.0)
    edge_z_aperture = _snap_unit_interval(plasma_axial_area / full_axial_area)
    plasma_cond_z_eb = EPSILON_0_F_PER_M * (edge_z_aperture * full_axial_area) / dz

    # 4. Optional finite-permittivity dielectric ceramic wall across cut cells.
    cell_dielectric_fraction = np.zeros((nr, nz), dtype=np.float64)
    backing_node_eb = np.zeros((nr + 1, nz + 1), dtype=bool)
    diel_eps_r = 0.0
    backing_v = 0.0

    if dielectric is not None and dielectric.enabled:
        diel_eps_r = float(dielectric.relative_permittivity)
        backing_v = float(dielectric.backing_potential_v)
        r_outer_diel = (
            float(dielectric.outer_radius_m)
            if dielectric.outer_radius_m is not None
            else (
                float(geometry.body_dielectric_radius_m)
                if geometry.has_plume
                else float(geometry.max_radius_m)
            )
        )
        if r_outer_diel > float(geometry.max_radius_m) + tol:
            raise PIC2DValidationError(
                "dielectric.outer_radius_m cannot exceed geometry.max_radius_m"
            )
        j_diel_end = j_exit

        # Exact cylindrical volume fraction of each channel cell inside (R_wall(z), r_outer_diel].
        r_outer_clipped = np.clip(r_outer_diel, r[:-1], r[1:])
        cell_inside_outer_frac = _snap_unit_interval(
            (r_outer_clipped**2 - r[:-1] ** 2) / (r[1:] ** 2 - r[:-1] ** 2)
        )
        cell_dielectric_fraction[:, :j_diel_end] = _snap_unit_interval(
            np.maximum(cell_inside_outer_frac[:, None] - cell_plasma_fraction[:, :j_diel_end], 0.0)
        )
        if not np.any(cell_dielectric_fraction > 0.0):
            raise PIC2DValidationError(
                "dielectric wall enabled but no solid dielectric volume lies inside outer_radius_m"
            )

        # Radial edge conductances: exact length-averaged series harmonic permittivity on
        # channel half-cells inside r_outer_diel; vacuum plasma permittivity on plume half-cells.
        edge_in_diel_r = r[1:] <= r_outer_diel + tol  # (nr,)
        use_diel = edge_in_diel_r[:, None] & (~col_is_plume[None, :])
        eff_eps_left = np.zeros((nr, nz), dtype=np.float64)
        for r_a, r_b, dz_seg in left_segs:
            series_eps = _linear_series_eps_r(r_i, r_ip1, r_a[None, :], r_b[None, :], diel_eps_r)
            plasma_only = _linear_r_aperture(r_m, r_a[None, :], r_b[None, :])
            weight = 1.0 if len(left_segs) == 1 else (dz_seg[None, :] / dz_half)
            eff_eps_left += np.where(use_diel, series_eps, plasma_only) * weight

        eff_eps_right = np.zeros((nr, nz), dtype=np.float64)
        for r_a, r_b, dz_seg in right_segs:
            series_eps = _linear_series_eps_r(r_i, r_ip1, r_a[None, :], r_b[None, :], diel_eps_r)
            plasma_only = _linear_r_aperture(r_m, r_a[None, :], r_b[None, :])
            weight = 1.0 if len(right_segs) == 1 else (dz_seg[None, :] / dz_half)
            eff_eps_right += np.where(use_diel, series_eps, plasma_only) * weight

        cond_r_eb = np.zeros((nr, nz + 1), dtype=np.float64)
        cond_r_eb[:, :-1] += eff_eps_left * radial_half_cond[:, None]
        cond_r_eb[:, 1:] += eff_eps_right * radial_half_cond[:, None]

        # Axial edge conductances: parallel cylindrical area-weighted permittivity
        # eps_0 * (A_plasma + eps_r * A_diel) / dz on channel columns.
        r_diel_lo = np.clip(r_wall_mid, r_node_lo, r_node_hi)
        r_diel_hi = np.clip(r_outer_diel, r_node_lo, r_node_hi)
        diel_axial_area = np.maximum(pi * (r_diel_hi**2 - r_diel_lo**2), 0.0)
        diel_axial_area = np.where(col_is_plume[None, :], 0.0, diel_axial_area)
        diel_axial_frac = _snap_unit_interval(diel_axial_area / full_axial_area)
        cond_z_eb = (
            EPSILON_0_F_PER_M
            * ((edge_z_aperture + diel_eps_r * diel_axial_frac) * full_axial_area)
            / dz
        )

        # Grounded outer backing along the outermost radial face of each dielectric column,
        # excluding anode and exit/far-field/body-conductor Dirichlet nodes (matches mesh.py).
        for j in range(j_diel_end):
            diel_col = np.flatnonzero(cell_dielectric_fraction[:, j] > 0.0)
            if diel_col.size:
                i_back = int(diel_col.max()) + 1
                backing_node_eb[i_back, j] = True
                backing_node_eb[i_back, j + 1] = True
        plasma_node_prelim = node_volume_eb > 0.0
        anode_prelim = np.zeros((nr + 1, nz + 1), dtype=bool)
        anode_prelim[:, 0] = plasma_node_prelim[:, 0]
        exit_prelim = np.zeros((nr + 1, nz + 1), dtype=bool)
        exit_prelim[:, nz] = plasma_node_prelim[:, nz]
        if geometry.has_plume:
            assert geometry.body_dielectric_radius_m is not None
            i_body = round(float(geometry.body_dielectric_radius_m) / dr)
            exit_prelim[nr, j_exit:] = plasma_node_prelim[nr, j_exit:]
            exit_prelim[i_body + 1 :, j_exit] = plasma_node_prelim[i_body + 1 :, j_exit]
        backing_node_eb &= ~(anode_prelim | exit_prelim)
    else:
        cond_r_eb = plasma_cond_r_eb
        cond_z_eb = plasma_cond_z_eb

    # 5. Laplacian diagonal and node/cell classification masks.
    diagonal_eb = np.zeros((nr + 1, nz + 1), dtype=np.float64)
    diagonal_eb[:-1, :] += cond_r_eb
    diagonal_eb[1:, :] += cond_r_eb
    diagonal_eb[:, :-1] += cond_z_eb
    diagonal_eb[:, 1:] += cond_z_eb

    plasma_node_eb = node_volume_eb > 0.0
    active_node_eb = diagonal_eb > 0.0
    cut_cell_mask = (cell_plasma_fraction > 0.0) & (cell_plasma_fraction < 1.0)
    small_cell_mask = (cell_plasma_fraction > 0.0) & (
        cell_plasma_fraction < config.min_volume_fraction
    )
    regularized_node_volume_eb = np.where(
        plasma_node_eb,
        np.maximum(node_volume_eb, config.min_volume_fraction * full_node_vol),
        0.0,
    )

    # 6. Exact per-axial-cell wall segments, outward unit normals, and frustum surface areas.
    wall_segment_z0 = z[:-1].copy()
    wall_segment_z1 = z[1:].copy()
    wall_segment_r0 = _evaluate_wall_profile(geometry, wall_segment_z0, col_is_plume, wall_radius_fn)
    wall_segment_r1 = _evaluate_wall_profile(geometry, wall_segment_z1, col_is_plume, wall_radius_fn)

    dr_seg = wall_segment_r1 - wall_segment_r0
    dz_seg_arr = wall_segment_z1 - wall_segment_z0
    seg_len = np.hypot(dr_seg, dz_seg_arr)
    wall_normal_r = dz_seg_arr / seg_len
    wall_normal_z = -dr_seg / seg_len

    # Exact lateral surface area integrating sub-segments (exact across cone_start_z_m too).
    full_col_segs = _subsegments_for_intervals(
        geometry, wall_segment_z0, wall_segment_z1, col_is_plume, wall_radius_fn, config.subsamples_per_edge
    )
    wall_area_m2 = np.zeros(nz, dtype=np.float64)
    for r_a, r_b, dz_s in full_col_segs:
        wall_area_m2 += pi * (r_a + r_b) * np.hypot(r_b - r_a, dz_s)

    plasma_volume_m3 = float(np.sum(node_volume_eb))
    channel_volume_m3 = (
        float(np.sum(cell_plasma_vol[:, :j_exit])) if geometry.has_plume else plasma_volume_m3
    )

    return CutCellGeometry(
        grid=grid,
        config=config,
        cell_plasma_fraction=cell_plasma_fraction,
        edge_r_aperture=edge_r_aperture,
        edge_z_aperture=edge_z_aperture,
        cond_r_eb=cond_r_eb,
        cond_z_eb=cond_z_eb,
        node_volume_eb=node_volume_eb,
        wall_segment_z0=wall_segment_z0,
        wall_segment_z1=wall_segment_z1,
        wall_segment_r0=wall_segment_r0,
        wall_segment_r1=wall_segment_r1,
        wall_normal_r=wall_normal_r,
        wall_normal_z=wall_normal_z,
        wall_area_m2=wall_area_m2,
        plasma_cond_r_eb=plasma_cond_r_eb,
        plasma_cond_z_eb=plasma_cond_z_eb,
        diagonal_eb=diagonal_eb,
        cell_dielectric_fraction=cell_dielectric_fraction,
        plasma_node_eb=plasma_node_eb,
        active_node_eb=active_node_eb,
        cut_cell_mask=cut_cell_mask,
        small_cell_mask=small_cell_mask,
        regularized_node_volume_eb=regularized_node_volume_eb,
        backing_node_eb=backing_node_eb,
        dielectric_relative_permittivity=diel_eps_r,
        backing_potential_v=backing_v,
        plasma_volume_m3=plasma_volume_m3,
        channel_volume_m3=channel_volume_m3,
    )


def apply_eb_operator(cut_geom: CutCellGeometry, phi: np.ndarray) -> np.ndarray:
    """Apply the symmetric EB finite-volume divergence operator ``A_eb phi``."""

    phi_arr = np.asarray(phi, dtype=np.float64)
    if phi_arr.shape != cut_geom.grid.node_shape:
        raise PIC2DValidationError(
            f"phi shape {phi_arr.shape} does not match grid node shape {cut_geom.grid.node_shape}"
        )
    out = np.zeros_like(phi_arr)
    radial = cut_geom.cond_r_eb * (phi_arr[:-1, :] - phi_arr[1:, :])
    out[:-1, :] += radial
    out[1:, :] -= radial
    axial = cut_geom.cond_z_eb * (phi_arr[:, :-1] - phi_arr[:, 1:])
    out[:, :-1] += axial
    out[:, 1:] -= axial
    return out


def _resolve_channel_geometry(
    geom: ChannelGeometry | Grid2D | CutCellGeometry,
) -> ChannelGeometry:
    if isinstance(geom, ChannelGeometry):
        return geom
    if isinstance(geom, Grid2D):
        return geom.geometry
    if isinstance(geom, CutCellGeometry):
        return geom.grid.geometry
    raise PIC2DValidationError(
        f"geom must be ChannelGeometry, Grid2D, or CutCellGeometry, not {type(geom).__name__}"
    )


def _intersect_linear_wall_piece(
    r0: np.ndarray,
    z0: np.ndarray,
    r1: np.ndarray,
    z1: np.ndarray,
    z_a: float,
    z_b: float,
    r_a: float,
    slope: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Exact ray intersection with ``r = r_a + slope * (z - z_a)`` over ``z in [z_a, z_b]``.

    Returns ``(hit_mask, t_hit, n_r, n_z)`` with outward unit normal ``(n_r, n_z)``.
    """

    inv_norm = 1.0 / float(np.hypot(1.0, slope))
    n_r = inv_norm
    n_z = -slope * inv_norm

    dz = z1 - z0
    dr = r1 - r0
    z_tol = 1.0e-12 * max(abs(z_b - z_a), 1.0)

    # Parameter interval [t_lo, t_hi] where z(t) lies in [z_a, z_b].
    non_vert = np.abs(dz) > 0.0
    safe_dz = np.where(non_vert, dz, 1.0)
    ta = (z_a - z0) / safe_dz
    tb = (z_b - z0) / safe_dz
    t_lo = np.where(non_vert, np.maximum(0.0, np.minimum(ta, tb)), 0.0)
    t_hi = np.where(non_vert, np.minimum(1.0, np.maximum(ta, tb)), 1.0)
    in_z_window = np.where(
        non_vert,
        t_lo <= t_hi + 1.0e-14,
        (z0 >= z_a - z_tol) & (z0 <= z_b + z_tol),
    )
    t_lo = np.minimum(t_lo, t_hi)

    # Signed distance f(t) = r(t) - R(z(t)) = f0 + t * df (negative inside plasma).
    f0 = r0 - (r_a + slope * (z0 - z_a))
    df = dr - slope * dz
    f_lo = f0 + t_lo * df
    f_hi = f0 + t_hi * df

    f_tol = 1.0e-14 * max(abs(r_a), 1.0)
    # Outward crossing: df > 0, enters/starts inside (f_lo <= tol), reaches/exits wall (f_hi >= -tol).
    # Require strictly moving outward (df > 0) and crossing or touching from inside (f_hi >= 0).
    moving_out = df > 0.0
    crosses = in_z_window & moving_out & (f_lo <= f_tol) & (f_hi >= -f_tol)
    safe_df = np.where(moving_out, df, 1.0)
    t_raw = -f0 / safe_df
    t_hit = np.clip(t_raw, t_lo, t_hi)
    # Guard against numerical grazing where f_hi is barely negative within -f_tol only if f_lo == f_hi.
    crosses = crosses & (f_hi >= 0.0)
    return crosses, np.where(crosses, t_hit, 2.0), n_r, n_z


def intersect_wall_segment_cpu(
    r0: np.ndarray | float,
    z0: np.ndarray | float,
    r1: np.ndarray | float,
    z1: np.ndarray | float,
    geom: ChannelGeometry | Grid2D | CutCellGeometry,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Exact analytic particle-wall intersection for straight, diverging, and converging cones.

    Solves ``r(t) = R_wall(z(t))`` along ``(r(t), z(t)) = (1 - t)(r0, z0) + t(r1, z1)``
    for ``t in [0, 1]`` with zero staircasing across all piecewise-linear wall
    segments (straight bore, linear diverging/converging cone, and optional plume
    front face and outer boundary).

    Returns ``(hit, t_hit, r_hit, z_hit, n_r, n_z)`` where ``(n_r, n_z)`` is the
    exact outward unit normal at the earliest crossing point. For non-hitting
    trajectories, returns ``hit=False, t_hit=1.0, r_hit=r1, z_hit=z1, n_r=0.0, n_z=0.0``.
    """

    channel = _resolve_channel_geometry(geom)
    is_scalar = all(
        not isinstance(v, np.ndarray) and np.ndim(v) == 0 for v in (r0, z0, r1, z1)
    )
    r0_a, z0_a, r1_a, z1_a = np.broadcast_arrays(
        np.asarray(r0, dtype=np.float64),
        np.asarray(z0, dtype=np.float64),
        np.asarray(r1, dtype=np.float64),
        np.asarray(z1, dtype=np.float64),
    )

    best_hit = np.zeros(r0_a.shape, dtype=bool)
    best_t = np.full(r0_a.shape, 2.0, dtype=np.float64)
    best_nr = np.zeros(r0_a.shape, dtype=np.float64)
    best_nz = np.zeros(r0_a.shape, dtype=np.float64)

    segments: list[tuple[float, float, float, float]] = []
    if channel.cone_start_z_m > channel.z_min_m:
        segments.append((channel.z_min_m, channel.cone_start_z_m, channel.bore_radius_m, 0.0))
    if channel.cone_start_z_m < channel.z_max_m:
        slope = (channel.exit_radius_m - channel.bore_radius_m) / (
            channel.z_max_m - channel.cone_start_z_m
        )
        segments.append((channel.cone_start_z_m, channel.z_max_m, channel.bore_radius_m, slope))
    if channel.has_plume:
        assert channel.plume_radius_m is not None
        segments.append(
            (channel.z_max_m, channel.domain_z_max_m, float(channel.plume_radius_m), 0.0)
        )

    for z_a, z_b, r_a, slope in segments:
        hit_s, t_s, nr_s, nz_s = _intersect_linear_wall_piece(
            r0_a, z0_a, r1_a, z1_a, z_a, z_b, r_a, slope
        )
        better = hit_s & (t_s < best_t)
        best_hit = best_hit | hit_s
        best_t = np.where(better, t_s, best_t)
        best_nr = np.where(better, nr_s, best_nr)
        best_nz = np.where(better, nz_s, best_nz)

    # Optional plume front face: z = z_max_m, r in [exit_radius_m, plume_radius_m],
    # outward normal from plume into thruster body is (0, -1).
    if channel.has_plume:
        assert channel.plume_radius_m is not None
        dz = z1_a - z0_a
        moving_upstream = dz < 0.0
        safe_dz = np.where(moving_upstream, dz, -1.0)
        t_ff = (channel.z_max_m - z0_a) / safe_dz
        r_ff = r0_a + t_ff * (r1_a - r0_a)
        hit_ff = (
            moving_upstream
            & (t_ff >= 0.0)
            & (t_ff <= 1.0)
            & (r_ff >= channel.exit_radius_m)
            & (r_ff <= float(channel.plume_radius_m))
        )
        better_ff = hit_ff & (t_ff < best_t)
        best_hit = best_hit | hit_ff
        best_t = np.where(better_ff, t_ff, best_t)
        best_nr = np.where(better_ff, 0.0, best_nr)
        best_nz = np.where(better_ff, -1.0, best_nz)

    t_out = np.where(best_hit, best_t, 1.0)
    r_out = r0_a + t_out * (r1_a - r0_a)
    z_out = z0_a + t_out * (z1_a - z0_a)

    if is_scalar:
        return (
            bool(best_hit),
            float(t_out),
            float(r_out),
            float(z_out),
            float(best_nr),
            float(best_nz),
        )
    return best_hit, t_out, r_out, z_out, best_nr, best_nz


def specular_reflect_velocity_cpu(
    vr: np.ndarray | float,
    vz: np.ndarray | float,
    n_r: np.ndarray | float,
    n_z: np.ndarray | float,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Specular reflection ``v' = v - 2 (v . n) n`` across a wall with normal ``(n_r, n_z)``."""

    is_scalar = all(
        not isinstance(v, np.ndarray) and np.ndim(v) == 0 for v in (vr, vz, n_r, n_z)
    )
    vr_a, vz_a, nr_a, nz_a = np.broadcast_arrays(
        np.asarray(vr, dtype=np.float64),
        np.asarray(vz, dtype=np.float64),
        np.asarray(n_r, dtype=np.float64),
        np.asarray(n_z, dtype=np.float64),
    )
    norm = np.hypot(nr_a, nz_a)
    valid = norm > 0.0
    safe_norm = np.where(valid, norm, 1.0)
    un_r = np.where(valid, nr_a / safe_norm, 0.0)
    un_z = np.where(valid, nz_a / safe_norm, 0.0)
    v_dot_n = vr_a * un_r + vz_a * un_z
    vr_ref = vr_a - 2.0 * v_dot_n * un_r
    vz_ref = vz_a - 2.0 * v_dot_n * un_z
    if is_scalar:
        return float(vr_ref), float(vz_ref)
    return vr_ref, vz_ref


def incidence_angle_rad_cpu(
    vr: np.ndarray | float,
    vt: np.ndarray | float,
    vz: np.ndarray | float,
    n_r: np.ndarray | float,
    n_z: np.ndarray | float,
) -> np.ndarray | float:
    """Exact impact incidence angle ``theta in [0, pi / 2]`` from the local wall normal.

    Follows the SEE and Yamamura sputtering convention
    ``cos(theta) = |v . n| / |v|`` where ``theta = 0`` is normal incidence and
    ``theta = pi / 2`` is grazing incidence. Zero-speed particles return ``0.0``.
    """

    is_scalar = all(
        not isinstance(v, np.ndarray) and np.ndim(v) == 0 for v in (vr, vt, vz, n_r, n_z)
    )
    vr_a, vt_a, vz_a, nr_a, nz_a = np.broadcast_arrays(
        np.asarray(vr, dtype=np.float64),
        np.asarray(vt, dtype=np.float64),
        np.asarray(vz, dtype=np.float64),
        np.asarray(n_r, dtype=np.float64),
        np.asarray(n_z, dtype=np.float64),
    )
    speed = np.sqrt(vr_a * vr_a + vt_a * vt_a + vz_a * vz_a)
    n_mag = np.hypot(nr_a, nz_a)
    denom = speed * n_mag
    valid = denom > 0.0
    safe_denom = np.where(valid, denom, 1.0)
    cos_theta = np.where(valid, np.abs(vr_a * nr_a + vz_a * nz_a) / safe_denom, 1.0)
    theta = np.arccos(np.clip(cos_theta, 0.0, 1.0))
    if is_scalar:
        return float(theta)
    return theta


@dataclass(frozen=True, slots=True)
class PiecewiseWallProfile:
    """Compact piecewise-linear axisymmetric wall polyline with exact inward normals and frustum areas.

    Each segment ``k`` runs from ``(r0_m[k], z0_m[k])`` to ``(r1_m[k], z1_m[k])`` with
    the plasma on its interior side (``r < R(z)`` for radial walls, ``z > z_max`` for
    an exit front face).  The unit inward normal pointing INTO the plasma is:

        n_r_in = -(z1 - z0) / L,   n_z_in = +(r1 - r0) / L,   L = hypot(r1 - r0, z1 - z0)

    and the exact conical-frustum surface area is:

        dA = 2 * pi * r_mid * L = pi * (r0 + r1) * sqrt((r1 - r0)^2 + (z1 - z0)^2).
    """

    r0_m: np.ndarray
    z0_m: np.ndarray
    r1_m: np.ndarray
    z1_m: np.ndarray
    normal_r_in: np.ndarray
    normal_z_in: np.ndarray
    length_m: np.ndarray
    area_m2: np.ndarray
    mat_id: np.ndarray
    z_min_m: float
    z_max_m: float
    axial_bins: int
    bin_area_m2: np.ndarray

    @property
    def n_segments(self) -> int:
        return int(self.r0_m.size)

    @property
    def dz_bin_m(self) -> float:
        return (self.z_max_m - self.z_min_m) / float(self.axial_bins)

    @property
    def total_area_m2(self) -> float:
        return float(np.sum(self.area_m2))


def _compute_axial_bin_areas(
    r0_m: np.ndarray,
    z0_m: np.ndarray,
    r1_m: np.ndarray,
    z1_m: np.ndarray,
    z_min_m: float,
    z_max_m: float,
    axial_bins: int,
) -> np.ndarray:
    """Exact conical-frustum lateral wall surface area ``dA = 2*pi*r_mid*sqrt(dr^2+dz^2)`` per axial bin."""

    bin_areas = np.zeros(axial_bins, dtype=np.float64)
    dz_bin = (z_max_m - z_min_m) / float(axial_bins)
    z_edges = z_min_m + np.arange(axial_bins + 1, dtype=np.float64) * dz_bin

    for k in range(r0_m.size):
        ra = float(r0_m[k])
        za = float(z0_m[k])
        rb = float(r1_m[k])
        zb = float(z1_m[k])
        dz_s = zb - za
        dr_s = rb - ra
        if abs(dz_s) <= 1.0e-15:
            # Vertical face (e.g. plume front face at z = z_max): assign to nearest axial bin.
            j_bin = int(np.clip(np.floor((za - z_min_m) / dz_bin), 0, axial_bins - 1))
            bin_areas[j_bin] += pi * (ra + rb) * abs(dr_s)
            continue
        z_lo_s = min(za, zb)
        z_hi_s = max(za, zb)
        slope = dr_s / dz_s
        for j in range(axial_bins):
            ov_lo = max(z_lo_s, float(z_edges[j]))
            ov_hi = min(z_hi_s, float(z_edges[j + 1]))
            if ov_hi > ov_lo:
                r_lo = ra + slope * (ov_lo - za)
                r_hi = ra + slope * (ov_hi - za)
                bin_areas[j] += pi * (r_lo + r_hi) * float(np.hypot(r_hi - r_lo, ov_hi - ov_lo))
    return bin_areas


def build_piecewise_wall_profile(
    geom: ChannelGeometry | Grid2D | CutCellGeometry | list[tuple[float, float, float, float, int | str]],
    *,
    wall_material: str | int = "Al2O3",
    cone_material: str | int | None = None,
    front_face_material: str | int | None = None,
    include_plume_outer: bool = False,
    axial_bins: int | None = None,
) -> PiecewiseWallProfile:
    """Build a ``PiecewiseWallProfile`` from a channel geometry, grid, cut-cell geometry, or segment list.

    When passing an explicit segment list, each entry is ``(r0_m, z0_m, r1_m, z1_m, mat_id)``.
    """

    if isinstance(geom, list):
        if len(geom) == 0:
            raise PIC2DValidationError("segment list must be non-empty")
        raw_segs: list[tuple[float, float, float, float, int]] = []
        for idx, item in enumerate(geom):
            if len(item) != 5:
                raise PIC2DValidationError(
                    f"segment {idx} must be a 5-tuple (r0_m, z0_m, r1_m, z1_m, mat_id)"
                )
            ra, za, rb, zb, mat = item
            ra_f, za_f, rb_f, zb_f = float(ra), float(za), float(rb), float(zb)
            if not all(isfinite(v) for v in (ra_f, za_f, rb_f, zb_f)):
                raise PIC2DValidationError(f"segment {idx} coordinates must be finite")
            if ra_f < 0.0 or rb_f < 0.0:
                raise PIC2DValidationError(f"segment {idx} radii must be non-negative")
            if float(np.hypot(rb_f - ra_f, zb_f - za_f)) <= 0.0:
                raise PIC2DValidationError(f"segment {idx} must have positive length")
            raw_segs.append((ra_f, za_f, rb_f, zb_f, resolve_wall_material_id(mat)))
        z_min_m = min(min(s[1], s[3]) for s in raw_segs)
        z_max_m = max(max(s[1], s[3]) for s in raw_segs)
        if z_max_m <= z_min_m:
            z_max_m = z_min_m + 1.0
        n_bins = _validate_positive_int("axial_bins", axial_bins if axial_bins is not None else max(len(raw_segs), 16), 1)
    else:
        channel = _resolve_channel_geometry(geom)
        if axial_bins is not None:
            n_bins = _validate_positive_int("axial_bins", axial_bins, 1)
        elif isinstance(geom, Grid2D):
            n_bins = geom.axial_cells
        elif isinstance(geom, CutCellGeometry):
            n_bins = geom.grid.axial_cells
        else:
            n_bins = 32

        mat_bore = resolve_wall_material_id(wall_material)
        mat_cone = mat_bore if cone_material is None else resolve_wall_material_id(cone_material)
        mat_ff = mat_bore if front_face_material is None else resolve_wall_material_id(front_face_material)

        raw_segs = []
        if channel.cone_start_z_m > channel.z_min_m:
            raw_segs.append(
                (channel.bore_radius_m, channel.z_min_m, channel.bore_radius_m, channel.cone_start_z_m, mat_bore)
            )
        if channel.cone_start_z_m < channel.z_max_m:
            raw_segs.append(
                (channel.bore_radius_m, channel.cone_start_z_m, channel.exit_radius_m, channel.z_max_m, mat_cone)
            )
        if channel.has_plume:
            assert channel.plume_radius_m is not None
            assert channel.body_dielectric_radius_m is not None
            if channel.body_dielectric_radius_m > channel.exit_radius_m:
                raw_segs.append(
                    (
                        channel.exit_radius_m,
                        channel.z_max_m,
                        float(channel.body_dielectric_radius_m),
                        channel.z_max_m,
                        mat_ff,
                    )
                )
            if float(channel.plume_radius_m) > float(channel.body_dielectric_radius_m):
                raw_segs.append(
                    (
                        float(channel.body_dielectric_radius_m),
                        channel.z_max_m,
                        float(channel.plume_radius_m),
                        channel.z_max_m,
                        WALL_MAT_CONDUCTOR,
                    )
                )
            if include_plume_outer:
                raw_segs.append(
                    (
                        float(channel.plume_radius_m),
                        channel.z_max_m,
                        float(channel.plume_radius_m),
                        channel.domain_z_max_m,
                        WALL_MAT_CONDUCTOR,
                    )
                )
        z_min_m = channel.z_min_m
        z_max_m = channel.domain_z_max_m if (channel.has_plume and include_plume_outer) else channel.z_max_m

    r0_m = np.array([s[0] for s in raw_segs], dtype=np.float64)
    z0_m = np.array([s[1] for s in raw_segs], dtype=np.float64)
    r1_m = np.array([s[2] for s in raw_segs], dtype=np.float64)
    z1_m = np.array([s[3] for s in raw_segs], dtype=np.float64)
    mat_id = np.array([s[4] for s in raw_segs], dtype=np.int32)

    dr = r1_m - r0_m
    dz = z1_m - z0_m
    length_m = np.hypot(dr, dz)
    # Unit inward normal pointing into the plasma: (-dz/L, +dr/L)
    normal_r_in = -dz / length_m
    normal_z_in = dr / length_m
    area_m2 = pi * (r0_m + r1_m) * length_m
    bin_area_m2 = _compute_axial_bin_areas(r0_m, z0_m, r1_m, z1_m, z_min_m, z_max_m, n_bins)

    return PiecewiseWallProfile(
        r0_m=r0_m,
        z0_m=z0_m,
        r1_m=r1_m,
        z1_m=z1_m,
        normal_r_in=normal_r_in,
        normal_z_in=normal_z_in,
        length_m=length_m,
        area_m2=area_m2,
        mat_id=mat_id,
        z_min_m=float(z_min_m),
        z_max_m=float(z_max_m),
        axial_bins=int(n_bins),
        bin_area_m2=bin_area_m2,
    )


if wp is not None:
    F64 = wp.float64
    vec2d = wp.types.vector(length=2, dtype=wp.float64)
    vec6d = wp.types.vector(length=6, dtype=wp.float64)

    @wp.func
    def wall_normal_wp(
        z: F64,
        z_min: F64,
        z_cone: F64,
        z_max: F64,
        r_bore: F64,
        r_exit: F64,
    ) -> vec2d:
        """Exact outward unit normal ``(n_r, n_z)`` for a piecewise-linear bore + cone wall."""

        if z < z_cone or z_cone >= z_max:
            return vec2d(F64(1.0), F64(0.0))
        slope = (r_exit - r_bore) / (z_max - z_cone)
        inv_norm = F64(1.0) / wp.sqrt(F64(1.0) + slope * slope)
        return vec2d(inv_norm, -slope * inv_norm)

    @wp.func
    def _intersect_linear_piece_wp(
        r0: F64,
        z0: F64,
        r1: F64,
        z1: F64,
        z_a: F64,
        z_b: F64,
        r_a: F64,
        slope: F64,
    ) -> F64:
        """Return ``t_hit in [0, 1]`` for a linear wall piece, or ``2.0`` if no outward crossing."""

        dz = z1 - z0
        dr = r1 - r0
        z_tol = F64(1.0e-12) * wp.max(wp.abs(z_b - z_a), F64(1.0))
        t_lo = F64(0.0)
        t_hi = F64(1.0)
        in_window = 0
        if wp.abs(dz) > F64(0.0):
            ta = (z_a - z0) / dz
            tb = (z_b - z0) / dz
            t_lo = wp.max(F64(0.0), wp.min(ta, tb))
            t_hi = wp.min(F64(1.0), wp.max(ta, tb))
            if t_lo <= t_hi + F64(1.0e-14):
                in_window = 1
                t_lo = wp.min(t_lo, t_hi)
        else:
            if z0 >= z_a - z_tol and z0 <= z_b + z_tol:
                in_window = 1
        if in_window == 0:
            return F64(2.0)

        f0 = r0 - (r_a + slope * (z0 - z_a))
        df = dr - slope * dz
        if df <= F64(0.0):
            return F64(2.0)
        f_lo = f0 + t_lo * df
        f_hi = f0 + t_hi * df
        f_tol = F64(1.0e-14) * wp.max(wp.abs(r_a), F64(1.0))
        if f_lo <= f_tol and f_hi >= F64(0.0):
            return wp.clamp(-f0 / df, t_lo, t_hi)
        return F64(2.0)

    @wp.func
    def intersect_piecewise_cone_wp(
        r0: F64,
        z0: F64,
        r1: F64,
        z1: F64,
        z_min: F64,
        z_cone: F64,
        z_max: F64,
        r_bore: F64,
        r_exit: F64,
    ) -> vec6d:
        """Exact analytic ray intersection with a straight-bore + linear-cone wall.

        Returns ``vec6d(hit_flag, t_hit, r_hit, z_hit, n_r, n_z)`` where
        ``hit_flag`` is ``1.0`` on impact and ``0.0`` otherwise.
        """

        best_t = F64(2.0)
        best_nr = F64(0.0)
        best_nz = F64(0.0)

        if z_cone > z_min:
            t_bore = _intersect_linear_piece_wp(
                r0, z0, r1, z1, z_min, z_cone, r_bore, F64(0.0)
            )
            if t_bore < best_t:
                best_t = t_bore
                best_nr = F64(1.0)
                best_nz = F64(0.0)

        if z_cone < z_max:
            slope = (r_exit - r_bore) / (z_max - z_cone)
            t_cone = _intersect_linear_piece_wp(
                r0, z0, r1, z1, z_cone, z_max, r_bore, slope
            )
            if t_cone < best_t:
                inv_norm = F64(1.0) / wp.sqrt(F64(1.0) + slope * slope)
                best_t = t_cone
                best_nr = inv_norm
                best_nz = -slope * inv_norm

        if best_t <= F64(1.0):
            r_hit = r0 + best_t * (r1 - r0)
            z_hit = z0 + best_t * (z1 - z0)
            return vec6d(F64(1.0), best_t, r_hit, z_hit, best_nr, best_nz)
        return vec6d(F64(0.0), F64(1.0), r1, z1, F64(0.0), F64(0.0))

    @wp.func
    def specular_reflect_velocity_wp(vr: F64, vz: F64, n_r: F64, n_z: F64) -> vec2d:
        """Device-side specular reflection ``v' = v - 2 (v . n) n``."""

        norm = wp.sqrt(n_r * n_r + n_z * n_z)
        if norm <= F64(0.0):
            return vec2d(vr, vz)
        un_r = n_r / norm
        un_z = n_z / norm
        v_dot_n = vr * un_r + vz * un_z
        return vec2d(vr - F64(2.0) * v_dot_n * un_r, vz - F64(2.0) * v_dot_n * un_z)

    @wp.func
    def incidence_angle_rad_wp(vr: F64, vt: F64, vz: F64, n_r: F64, n_z: F64) -> F64:
        """Device-side impact incidence angle ``theta in [0, pi / 2]`` from wall normal."""

        speed = wp.sqrt(vr * vr + vt * vt + vz * vz)
        n_mag = wp.sqrt(n_r * n_r + n_z * n_z)
        denom = speed * n_mag
        if denom <= F64(0.0):
            return F64(0.0)
        cos_theta = wp.clamp(wp.abs(vr * n_r + vz * n_z) / denom, F64(0.0), F64(1.0))
        return wp.acos(cos_theta)


__all__ = [
    "WALL_MAT_AL2O3",
    "WALL_MAT_BN",
    "WALL_MAT_CONDUCTOR",
    "CutCellConfig",
    "CutCellGeometry",
    "PiecewiseWallProfile",
    "analytic_channel_volume_m3",
    "apply_eb_operator",
    "build_cut_cell_geometry",
    "build_piecewise_wall_profile",
    "incidence_angle_rad_cpu",
    "intersect_wall_segment_cpu",
    "resolve_wall_material_id",
    "specular_reflect_velocity_cpu",
]
if wp is not None:
    __all__.extend(
        [
            "incidence_angle_rad_wp",
            "intersect_piecewise_cone_wp",
            "specular_reflect_velocity_wp",
            "wall_normal_wp",
        ]
    )
