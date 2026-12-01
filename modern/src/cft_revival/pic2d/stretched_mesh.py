"""Non-uniform stretched mesh and sheath-refined analytical coordinate mapping for PIC2D.

Provides O(1) analytically invertible monotone coordinate maps ``x(xi)`` on
``[0, 1] -> [x_min, x_max]`` (hyperbolic ``sinh``/``asinh`` and ``tanh``/``atanh``
families) so GPU and CPU particle push, field gather, and charge deposition
resolve logical coordinates ``(xi(r), eta(z))`` and physical cell fractions in
O(1) time without binary search.

Finite-volume edge conductances ``(cond_r, cond_z)``, dual-cell cylindrical
volumes ``node_volume_m3`` (Gauss-law control volumes), and bilinear shape
volumes ``shape_volume_m3`` are assembled cell-by-cell on the stretched
``(r_i, z_j)`` mesh, preserving exact discrete Gauss-law conservation, exact
total volume partitioning, and exact reduction to ``build_mesh_masks`` in the
uniform limit (``strength == 0`` or ``enabled == False``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from math import isfinite, pi
from numbers import Real
from typing import Any, Literal, Mapping

import numpy as np

from .models import (
    ChannelGeometry,
    DielectricWallConfig,
    EPSILON_0_F_PER_M,
    Grid2D,
    PIC2DValidationError,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

StretchKind = Literal["uniform", "wall_clustered", "two_sided", "anchor_clustered"]

STRETCH_KIND_UNIFORM = 0
STRETCH_KIND_WALL_CLUSTERED = 1
STRETCH_KIND_TWO_SIDED = 2
STRETCH_KIND_ANCHOR_CLUSTERED = 3

STRETCH_KIND_CODES: dict[str, int] = {
    "uniform": STRETCH_KIND_UNIFORM,
    "wall_clustered": STRETCH_KIND_WALL_CLUSTERED,
    "two_sided": STRETCH_KIND_TWO_SIDED,
    "anchor_clustered": STRETCH_KIND_ANCHOR_CLUSTERED,
}

_VALID_STRETCH_KINDS = frozenset(STRETCH_KIND_CODES.keys())
_MAX_STRETCH_STRENGTH = 20.0
_UNIFORM_BETA_EPS = 1.0e-12
_FIXED_POINT_SCALE = float(2**40)


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    converted = float(value)
    if not isfinite(converted):
        raise PIC2DValidationError(f"{name} must be finite")
    return converted


@dataclass(frozen=True, slots=True)
class AxisStretchSpec:
    """Analytical 1D coordinate stretching specification on ``[0, 1] -> [x_min, x_max]``.

    * ``uniform``: identity map ``x(xi) = x_min + L * xi``.
    * ``wall_clustered``: one-sided ``sinh`` map clustering cells toward the upper
      boundary ``x_max`` (e.g. outer radial dielectric wall sheath ``r = R``).
    * ``two_sided``: symmetric ``tanh`` map clustering cells toward both endpoints
      ``x_min`` and ``x_max`` (e.g. anode and exit sheaths).
    * ``anchor_clustered``: interior ``sinh`` map clustering cells around the
      physical plane ``x_anchor = x_min + anchor_fraction * L`` (e.g. exit plane
      ``z = z_exit`` or straight bore radius ``r = R_bore`` in a plume box).

    Setting ``strength == 0.0`` reduces every stretch kind identically to uniform.
    """

    kind: StretchKind = "uniform"
    strength: float = 0.0
    anchor_fraction: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in _VALID_STRETCH_KINDS:
            raise PIC2DValidationError(
                f"stretch kind must be one of {sorted(_VALID_STRETCH_KINDS)}, got {self.kind!r}"
            )
        beta = _finite_real("strength", self.strength)
        if beta < 0.0:
            raise PIC2DValidationError("strength must be non-negative")
        if beta > _MAX_STRETCH_STRENGTH:
            raise PIC2DValidationError(f"strength must be <= {_MAX_STRETCH_STRENGTH}")
        anchor = _finite_real("anchor_fraction", self.anchor_fraction)
        if not (0.0 <= anchor <= 1.0):
            raise PIC2DValidationError("anchor_fraction must lie in [0, 1]")
        object.__setattr__(self, "strength", beta)
        object.__setattr__(self, "anchor_fraction", anchor)

    @property
    def is_uniform(self) -> bool:
        return self.kind == "uniform" or self.strength <= _UNIFORM_BETA_EPS

    @property
    def kind_code(self) -> int:
        return STRETCH_KIND_UNIFORM if self.is_uniform else STRETCH_KIND_CODES[self.kind]

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "strength": self.strength,
            "anchor_fraction": self.anchor_fraction,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AxisStretchSpec":
        if not isinstance(data, Mapping):
            raise PIC2DValidationError("AxisStretchSpec.from_dict expects a mapping")
        return cls(
            kind=data.get("kind", "uniform"),  # type: ignore[arg-type]
            strength=data.get("strength", 0.0),  # type: ignore[arg-type]
            anchor_fraction=data.get("anchor_fraction", 0.5),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class StretchedMeshConfig:
    """Configuration for 2D axisymmetric ``(r, z)`` analytical mesh stretching."""

    enabled: bool = False
    radial: AxisStretchSpec = field(default_factory=AxisStretchSpec)
    axial: AxisStretchSpec = field(default_factory=AxisStretchSpec)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise PIC2DValidationError("StretchedMeshConfig.enabled must be a bool")
        if not isinstance(self.radial, AxisStretchSpec):
            raise PIC2DValidationError("StretchedMeshConfig.radial must be an AxisStretchSpec")
        if not isinstance(self.axial, AxisStretchSpec):
            raise PIC2DValidationError("StretchedMeshConfig.axial must be an AxisStretchSpec")

    @property
    def effective_radial(self) -> AxisStretchSpec:
        return self.radial if self.enabled else AxisStretchSpec()

    @property
    def effective_axial(self) -> AxisStretchSpec:
        return self.axial if self.enabled else AxisStretchSpec()

    @property
    def is_uniform(self) -> bool:
        return (not self.enabled) or (self.radial.is_uniform and self.axial.is_uniform)

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "radial": self.radial.to_dict(),
            "axial": self.axial.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "StretchedMeshConfig":
        if not isinstance(data, Mapping):
            raise PIC2DValidationError("StretchedMeshConfig.from_dict expects a mapping")
        raw_radial = data.get("radial", {})
        raw_axial = data.get("axial", {})
        radial = raw_radial if isinstance(raw_radial, AxisStretchSpec) else AxisStretchSpec.from_dict(raw_radial)  # type: ignore[arg-type]
        axial = raw_axial if isinstance(raw_axial, AxisStretchSpec) else AxisStretchSpec.from_dict(raw_axial)  # type: ignore[arg-type]
        return cls(
            enabled=data.get("enabled", False),  # type: ignore[arg-type]
            radial=radial,
            axial=axial,
        )


def _validate_bounds(x_min: float, x_max: float) -> tuple[float, float, float]:
    lo = _finite_real("x_min", x_min)
    hi = _finite_real("x_max", x_max)
    if not (hi > lo):
        raise PIC2DValidationError("x_max must be strictly greater than x_min")
    return lo, hi, hi - lo


def _anchor_logical_coord(beta: float, anchor: float) -> float:
    """Return logical coordinate ``xi_a in [0, 1]`` mapped to ``u(xi_a) = anchor``.

    Solves ``sinh(beta*(1 - xi_a)) / sinh(beta*xi_a) = (1 - anchor) / anchor``
    in closed form without small-``beta`` or boundary cancellation.
    """

    if anchor <= 0.0:
        return 0.0
    if anchor >= 1.0:
        return 1.0
    ratio_minus_1 = (2.0 * anchor * math.sinh(beta)) / (1.0 + anchor * math.expm1(-beta))
    return math.log1p(ratio_minus_1) / (2.0 * beta)


def map_forward_1d(
    xi: np.ndarray | float,
    x_min: float,
    x_max: float,
    spec: AxisStretchSpec,
) -> np.ndarray | float:
    """Map logical coordinate ``xi in [0, 1]`` to physical coordinate ``x in [x_min, x_max]``."""

    if not isinstance(spec, AxisStretchSpec):
        raise PIC2DValidationError("spec must be an AxisStretchSpec")
    lo, hi, length = _validate_bounds(x_min, x_max)
    is_scalar = np.isscalar(xi)
    xi_arr = np.asarray(xi, dtype=np.float64)
    if not np.isfinite(xi_arr).all():
        raise PIC2DValidationError("xi must contain only finite values")

    if spec.is_uniform:
        out = lo + length * xi_arr
    elif spec.kind == "wall_clustered":
        beta = spec.strength
        inv_sh = 1.0 / math.sinh(beta)
        u = 1.0 - np.sinh(beta * (1.0 - xi_arr)) * inv_sh
        out = lo + length * u
    elif spec.kind == "two_sided":
        beta = spec.strength
        inv_th = 1.0 / math.tanh(0.5 * beta)
        u = 0.5 * (1.0 + np.tanh(beta * (xi_arr - 0.5)) * inv_th)
        out = lo + length * u
    else:  # anchor_clustered
        beta = spec.strength
        xi_a = _anchor_logical_coord(beta, spec.anchor_fraction)
        s_lo = math.sinh(beta * xi_a)
        s_hi = math.sinh(beta * (1.0 - xi_a))
        denom = s_lo + s_hi
        u = (s_lo + np.sinh(beta * (xi_arr - xi_a))) / denom
        out = lo + length * u

    if is_scalar:
        return float(out)
    return np.asarray(out, dtype=np.float64)


def map_inverse_1d(
    x: np.ndarray | float,
    x_min: float,
    x_max: float,
    spec: AxisStretchSpec,
) -> np.ndarray | float:
    """Exact O(1) closed-form inverse mapping physical ``x in [x_min, x_max]`` to logical ``xi``."""

    if not isinstance(spec, AxisStretchSpec):
        raise PIC2DValidationError("spec must be an AxisStretchSpec")
    lo, hi, length = _validate_bounds(x_min, x_max)
    is_scalar = np.isscalar(x)
    x_arr = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x_arr).all():
        raise PIC2DValidationError("x must contain only finite values")

    if spec.is_uniform:
        out = (x_arr - lo) / length
    elif spec.kind == "wall_clustered":
        beta = spec.strength
        sh = math.sinh(beta)
        one_minus_u = (hi - x_arr) / length
        out = 1.0 - np.arcsinh(one_minus_u * sh) / beta
    elif spec.kind == "two_sided":
        beta = spec.strength
        th = math.tanh(0.5 * beta)
        # Symmetric normalized coordinate 2*u - 1 in [-1, 1] without endpoint bias.
        s_phys = ((x_arr - lo) - (hi - x_arr)) / length
        arg = np.clip(s_phys * th, -1.0 + 1.0e-15, 1.0 - 1.0e-15)
        out = 0.5 + np.arctanh(arg) / beta
    else:  # anchor_clustered
        beta = spec.strength
        xi_a = _anchor_logical_coord(beta, spec.anchor_fraction)
        s_lo = math.sinh(beta * xi_a)
        s_hi = math.sinh(beta * (1.0 - xi_a))
        # Exact identity: u*(s_lo + s_hi) - s_lo == u*s_hi - (1 - u)*s_lo.
        sinh_arg = ((x_arr - lo) * s_hi - (hi - x_arr) * s_lo) / length
        out = xi_a + np.arcsinh(sinh_arg) / beta

    if is_scalar:
        return float(out)
    return np.asarray(out, dtype=np.float64)


def map_jacobian_1d(
    xi: np.ndarray | float,
    x_min: float,
    x_max: float,
    spec: AxisStretchSpec,
) -> np.ndarray | float:
    """Exact analytical metric Jacobian ``dx / dxi > 0`` at logical coordinate ``xi``."""

    if not isinstance(spec, AxisStretchSpec):
        raise PIC2DValidationError("spec must be an AxisStretchSpec")
    _, _, length = _validate_bounds(x_min, x_max)
    is_scalar = np.isscalar(xi)
    xi_arr = np.asarray(xi, dtype=np.float64)
    if not np.isfinite(xi_arr).all():
        raise PIC2DValidationError("xi must contain only finite values")

    if spec.is_uniform:
        out = np.full_like(xi_arr, length, dtype=np.float64)
    elif spec.kind == "wall_clustered":
        beta = spec.strength
        out = length * (beta / math.sinh(beta)) * np.cosh(beta * (1.0 - xi_arr))
    elif spec.kind == "two_sided":
        beta = spec.strength
        scale = 0.5 * beta / math.tanh(0.5 * beta)
        ch = np.cosh(beta * (xi_arr - 0.5))
        out = length * scale / (ch * ch)
    else:  # anchor_clustered
        beta = spec.strength
        xi_a = _anchor_logical_coord(beta, spec.anchor_fraction)
        denom = math.sinh(beta * xi_a) + math.sinh(beta * (1.0 - xi_a))
        out = length * (beta / denom) * np.cosh(beta * (xi_arr - xi_a))

    if is_scalar:
        return float(out)
    return np.asarray(out, dtype=np.float64)


def _dual_widths(cell_widths: np.ndarray) -> np.ndarray:
    """Dual-cell widths ``(n+1,)`` summing identically to the domain length."""

    n = cell_widths.shape[0]
    dual = np.empty(n + 1, dtype=np.float64)
    dual[0] = 0.5 * cell_widths[0]
    dual[1:n] = 0.5 * (cell_widths[:-1] + cell_widths[1:])
    dual[n] = 0.5 * cell_widths[-1]
    return dual


def _sheath_wall_cell_width_m(r_nodes: np.ndarray, dr_cells: np.ndarray, geometry: ChannelGeometry) -> float:
    """Radial cell width immediately inside the channel bore wall ``r = bore_radius_m``."""

    bore_r = float(geometry.bore_radius_m)
    idx = int(np.searchsorted(r_nodes, bore_r, side="left")) - 1
    idx = max(0, min(int(dr_cells.shape[0]) - 1, idx))
    return float(dr_cells[idx])


@dataclass(frozen=True, slots=True)
class StretchedGrid2D:
    """Non-uniform analytically stretched ``(r, z)`` mesh over a ``Grid2D`` bounding box."""

    grid: Grid2D
    stretch: StretchedMeshConfig
    r_nodes: np.ndarray
    z_nodes: np.ndarray
    dr_cells: np.ndarray
    dz_cells: np.ndarray
    dr_dual: np.ndarray
    dz_dual: np.ndarray
    min_dr_m: float
    max_dr_m: float
    radial_refinement_ratio: float
    min_dz_m: float
    max_dz_m: float
    axial_refinement_ratio: float
    sheath_cells_per_mm: float

    @property
    def geometry(self) -> ChannelGeometry:
        return self.grid.geometry

    @property
    def radial_cells(self) -> int:
        return self.grid.radial_cells

    @property
    def axial_cells(self) -> int:
        return self.grid.axial_cells

    @property
    def node_shape(self) -> tuple[int, int]:
        return self.grid.node_shape

    @property
    def cell_shape(self) -> tuple[int, int]:
        return self.grid.cell_shape

    @property
    def r_m(self) -> np.ndarray:
        return self.r_nodes

    @property
    def z_m(self) -> np.ndarray:
        return self.z_nodes

    @property
    def radial_grading_ratio(self) -> float:
        return self.max_dr_m / self.min_dr_m

    @property
    def axial_grading_ratio(self) -> float:
        return self.max_dz_m / self.min_dz_m

    @classmethod
    def from_grid(
        cls,
        grid: Grid2D,
        stretch: StretchedMeshConfig | None = None,
    ) -> "StretchedGrid2D":
        return build_stretched_grid(grid, StretchedMeshConfig() if stretch is None else stretch)

    def to_dict(self) -> dict[str, object]:
        return {
            "grid": self.grid.to_dict(),
            "stretch": self.stretch.to_dict(),
            "min_dr_m": self.min_dr_m,
            "max_dr_m": self.max_dr_m,
            "radial_refinement_ratio": self.radial_refinement_ratio,
            "radial_grading_ratio": self.radial_grading_ratio,
            "min_dz_m": self.min_dz_m,
            "max_dz_m": self.max_dz_m,
            "axial_refinement_ratio": self.axial_refinement_ratio,
            "axial_grading_ratio": self.axial_grading_ratio,
            "sheath_cells_per_mm": self.sheath_cells_per_mm,
        }


def build_stretched_grid(grid: Grid2D, stretch: StretchedMeshConfig) -> StretchedGrid2D:
    """Construct a validated ``StretchedGrid2D`` from a base ``Grid2D`` and stretch config."""

    if not isinstance(grid, Grid2D):
        raise PIC2DValidationError("grid must be a Grid2D instance")
    if not isinstance(stretch, StretchedMeshConfig):
        raise PIC2DValidationError("stretch must be a StretchedMeshConfig instance")

    nr, nz = grid.cell_shape
    r_spec = stretch.effective_radial
    z_spec = stretch.effective_axial
    r_max = float(grid.geometry.max_radius_m)
    z_min = float(grid.geometry.z_min_m)
    z_max = float(grid.geometry.domain_z_max_m)

    if r_spec.is_uniform:
        r_nodes = grid.r_m.copy()
    else:
        xi = np.linspace(0.0, 1.0, nr + 1, dtype=np.float64)
        r_nodes = np.asarray(map_forward_1d(xi, 0.0, r_max, r_spec), dtype=np.float64)
        r_nodes[0] = 0.0
        r_nodes[-1] = r_max

    if z_spec.is_uniform:
        z_nodes = grid.z_m.copy()
    else:
        eta = np.linspace(0.0, 1.0, nz + 1, dtype=np.float64)
        z_nodes = np.asarray(map_forward_1d(eta, z_min, z_max, z_spec), dtype=np.float64)
        z_nodes[0] = z_min
        z_nodes[-1] = z_max

    dr_cells = np.diff(r_nodes)
    dz_cells = np.diff(z_nodes)
    if not (np.isfinite(dr_cells).all() and np.all(dr_cells > 0.0)):
        raise PIC2DValidationError("stretched radial node coordinates are not strictly increasing")
    if not (np.isfinite(dz_cells).all() and np.all(dz_cells > 0.0)):
        raise PIC2DValidationError("stretched axial node coordinates are not strictly increasing")

    dr_dual = _dual_widths(dr_cells)
    dz_dual = _dual_widths(dz_cells)

    min_dr = float(np.min(dr_cells))
    max_dr = float(np.max(dr_cells))
    min_dz = float(np.min(dz_cells))
    max_dz = float(np.max(dz_cells))
    radial_refinement_ratio = float(grid.dr_m / min_dr)
    axial_refinement_ratio = float(grid.dz_m / min_dz)
    wall_dr = _sheath_wall_cell_width_m(r_nodes, dr_cells, grid.geometry)
    sheath_cells_per_mm = float(1.0e-3 / wall_dr)

    return StretchedGrid2D(
        grid=grid,
        stretch=stretch,
        r_nodes=r_nodes,
        z_nodes=z_nodes,
        dr_cells=dr_cells,
        dz_cells=dz_cells,
        dr_dual=dr_dual,
        dz_dual=dz_dual,
        min_dr_m=min_dr,
        max_dr_m=max_dr,
        radial_refinement_ratio=radial_refinement_ratio,
        min_dz_m=min_dz,
        max_dz_m=max_dz,
        axial_refinement_ratio=axial_refinement_ratio,
        sheath_cells_per_mm=sheath_cells_per_mm,
    )


@dataclass(frozen=True, slots=True)
class StretchedMeshMasks:
    """Finite-volume geometry, conductances, volumes, and diagnostics on a stretched 2D mesh.

    Drop-in compatible with ``MeshMasks`` for ``Poisson2D`` and ``apply_operator``,
    while additionally exposing non-uniform coordinate arrays (``r_nodes``,
    ``z_nodes``, ``dr_cells``, ``dz_cells``, ``dr_dual``, ``dz_dual``), exact
    dual-cell cylindrical volumes ``node_volume_m3``, and resolution diagnostics.
    """

    grid: Grid2D
    stretched_grid: StretchedGrid2D
    r_nodes: np.ndarray
    z_nodes: np.ndarray
    dr_cells: np.ndarray
    dz_cells: np.ndarray
    dr_dual: np.ndarray
    dz_dual: np.ndarray
    plasma_cell: np.ndarray
    plasma_node: np.ndarray
    dirichlet_node: np.ndarray
    anode_node: np.ndarray
    exit_node: np.ndarray
    unknown_node: np.ndarray
    wall_node: np.ndarray
    axis_node: np.ndarray
    cond_r: np.ndarray
    cond_z: np.ndarray
    diagonal: np.ndarray
    node_volume_m3: np.ndarray
    shape_volume_m3: np.ndarray
    geometric_volume_m3: np.ndarray
    charge_to_source: np.ndarray
    top_plasma_cell: np.ndarray
    plasma_volume_m3: float
    min_dr_m: float
    max_dr_m: float
    radial_refinement_ratio: float
    min_dz_m: float
    max_dz_m: float
    axial_refinement_ratio: float
    sheath_cells_per_mm: float
    far_field_node: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    body_face_node: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    body_conductor_node: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    plume_cell: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    channel_volume_m3: float = 0.0
    dielectric_cell: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    dielectric_node: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    backing_node: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    dielectric_relative_permittivity: float = 0.0
    backing_potential_v: float = 0.0
    plasma_cond_r: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    plasma_cond_z: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))

    @property
    def unknown_count(self) -> int:
        return int(np.count_nonzero(self.unknown_node))

    @property
    def has_plume(self) -> bool:
        return bool(self.grid.geometry.has_plume)

    @property
    def has_dielectric(self) -> bool:
        return bool(self.dielectric_cell.size and self.dielectric_cell.any())

    def to_dict(self) -> dict[str, object]:
        record: dict[str, object] = {
            "plasma_cells": int(np.count_nonzero(self.plasma_cell)),
            "plasma_nodes": int(np.count_nonzero(self.plasma_node)),
            "dirichlet_nodes": int(np.count_nonzero(self.dirichlet_node)),
            "unknown_nodes": self.unknown_count,
            "wall_nodes": int(np.count_nonzero(self.wall_node)),
            "plasma_volume_m3": self.plasma_volume_m3,
            "stretch": self.stretched_grid.stretch.to_dict(),
            "resolution": {
                "min_dr_m": self.min_dr_m,
                "max_dr_m": self.max_dr_m,
                "radial_refinement_ratio": self.radial_refinement_ratio,
                "radial_grading_ratio": self.stretched_grid.radial_grading_ratio,
                "min_dz_m": self.min_dz_m,
                "max_dz_m": self.max_dz_m,
                "axial_refinement_ratio": self.axial_refinement_ratio,
                "axial_grading_ratio": self.stretched_grid.axial_grading_ratio,
                "sheath_cells_per_mm": self.sheath_cells_per_mm,
            },
        }
        if self.has_plume:
            record["plume"] = {
                "channel_cells": int(np.count_nonzero(self.plasma_cell & ~self.plume_cell)),
                "plume_cells": int(np.count_nonzero(self.plume_cell)),
                "channel_volume_m3": self.channel_volume_m3,
                "plume_volume_m3": self.plasma_volume_m3 - self.channel_volume_m3,
                "far_field_nodes": int(np.count_nonzero(self.far_field_node)),
                "body_face_nodes": int(np.count_nonzero(self.body_face_node)),
                "body_dielectric_nodes": int(np.count_nonzero(self.body_face_node & ~self.body_conductor_node)),
                "body_conductor_nodes": int(np.count_nonzero(self.body_conductor_node)),
            }
        if self.has_dielectric:
            record["dielectric"] = {
                "dielectric_cells": int(np.count_nonzero(self.dielectric_cell)),
                "dielectric_nodes": int(np.count_nonzero(self.dielectric_node)),
                "backing_nodes": int(np.count_nonzero(self.backing_node)),
                "relative_permittivity": self.dielectric_relative_permittivity,
                "backing_potential_v": self.backing_potential_v,
            }
        return record


def build_stretched_mesh_masks(
    grid: Grid2D,
    stretch: StretchedMeshConfig,
    *,
    dielectric: DielectricWallConfig | None = None,
) -> StretchedMeshMasks:
    """Build exact cylindrical finite-volume masks, conductances, and volumes on a stretched mesh.

    In the uniform limit (``stretch.enabled=False`` or ``strength=0.0``), ``cond_r``,
    ``cond_z``, ``diagonal``, ``node_volume_m3`` (``geometric_volume_m3``), and
    ``shape_volume_m3`` match ``build_mesh_masks(grid, dielectric=dielectric)``
    to floating-point roundoff (``< 1e-12``).
    """

    sgrid = build_stretched_grid(grid, stretch)
    nr, nz = sgrid.cell_shape
    r = sgrid.r_nodes
    z = sgrid.z_nodes
    dr = sgrid.dr_cells
    dz = sgrid.dz_cells
    geometry = grid.geometry

    wall_lo = geometry.wall_radius_m(z[:-1])  # (nz,)
    wall_hi = geometry.wall_radius_m(z[1:])   # (nz,)
    if geometry.has_plume:
        j_exit = int(np.argmin(np.abs(z - geometry.z_max_m)))
        wall_at_cell_low_z = wall_lo.copy()
        wall_at_cell_low_z[:j_exit] = np.minimum(wall_lo[:j_exit], wall_hi[:j_exit])
        wall_at_cell_low_z[j_exit:] = float(geometry.plume_radius_m)
    else:
        j_exit = nz
        wall_at_cell_low_z = np.minimum(wall_lo, wall_hi)

    outer_radius = r[1:]  # (nr,)
    tolerance = 1.0e-9 * sgrid.min_dr_m
    plasma_cell = outer_radius[:, None] <= wall_at_cell_low_z[None, :] + tolerance
    if not plasma_cell.any():
        raise PIC2DValidationError("no plasma cell: grid is coarser than the channel")
    if not plasma_cell[0, :].all():
        raise PIC2DValidationError("the axis cell column must be plasma everywhere")

    plasma_node = np.zeros((nr + 1, nz + 1), dtype=bool)
    for di in (0, 1):
        for dj in (0, 1):
            plasma_node[di:nr + di, dj:nz + dj] |= plasma_cell

    anode_node = np.zeros_like(plasma_node)
    anode_node[:, 0] = plasma_node[:, 0]
    exit_node = np.zeros_like(plasma_node)
    exit_node[:, nz] = plasma_node[:, nz]
    far_field_node = np.zeros_like(plasma_node)
    body_face_node = np.zeros_like(plasma_node)
    body_conductor_node = np.zeros_like(plasma_node)
    plume_cell = np.zeros_like(plasma_cell)
    if geometry.has_plume:
        i_exit = int(np.argmin(np.abs(r - geometry.exit_radius_m)))
        i_body = int(np.argmin(np.abs(r - float(geometry.body_dielectric_radius_m))))
        plume_cell[:, j_exit:] = plasma_cell[:, j_exit:]
        far_field_node[:, nz] = plasma_node[:, nz]
        far_field_node[nr, j_exit:] = plasma_node[nr, j_exit:]
        body_face_node[i_exit + 1:, j_exit] = (
            plasma_node[i_exit + 1:, j_exit] & ~far_field_node[i_exit + 1:, j_exit]
        )
        body_conductor_node[i_body + 1:, j_exit] = body_face_node[i_body + 1:, j_exit]
        exit_node = far_field_node | body_conductor_node

    dielectric_cell = np.zeros_like(plasma_cell)
    dielectric_node = np.zeros_like(plasma_node)
    backing_node = np.zeros_like(plasma_node)
    diel_eps_r = 0.0
    backing_v = 0.0
    if dielectric is not None and dielectric.enabled:
        diel_eps_r = float(dielectric.relative_permittivity)
        backing_v = float(dielectric.backing_potential_v)
        r_outer_diel = (
            float(dielectric.outer_radius_m)
            if dielectric.outer_radius_m is not None
            else (float(geometry.body_dielectric_radius_m) if geometry.has_plume else float(geometry.max_radius_m))
        )
        if r_outer_diel > float(geometry.max_radius_m) + tolerance:
            raise PIC2DValidationError("dielectric.outer_radius_m cannot exceed geometry.max_radius_m")
        j_diel_end = j_exit if geometry.has_plume else nz
        dielectric_cell[:, :j_diel_end] = (
            (~plasma_cell[:, :j_diel_end]) & (outer_radius[:, None] <= r_outer_diel + tolerance)
        )
        if not dielectric_cell.any():
            raise PIC2DValidationError("dielectric wall enabled but no solid dielectric cells lie inside outer_radius_m")
        for di in (0, 1):
            for dj in (0, 1):
                dielectric_node[di:nr + di, dj:nz + dj] |= dielectric_cell
        for j in range(j_diel_end):
            diel_col = np.flatnonzero(dielectric_cell[:, j])
            if diel_col.size:
                i_back = int(diel_col.max()) + 1
                backing_node[i_back, j] = True
                backing_node[i_back, j + 1] = True
        backing_node &= ~(anode_node | exit_node)

    dirichlet_node = anode_node | exit_node | backing_node
    active_node = plasma_node | dielectric_node
    unknown_node = active_node & ~dirichlet_node
    axis_node = np.zeros_like(plasma_node)
    axis_node[0, :] = plasma_node[0, :]

    outside_cell = ~plasma_cell
    touches_outside = np.zeros_like(plasma_node)
    for di in (0, 1):
        for dj in (0, 1):
            touches_outside[di:nr + di, dj:nz + dj] |= outside_cell
    wall_node = (plasma_node & ~dirichlet_node) & touches_outside

    # Non-uniform cylindrical finite-volume edge conductances (farads).
    # Cell (i, j) spans [r_i, r_{i+1}] x [z_j, z_{j+1}] with dual faces at r_{i+1/2}, z_{j+1/2}.
    r_mid = 0.5 * (r[:-1] + r[1:])  # (nr,)
    # Radial conductance per cell half-height: eps0 * 2*pi*r_{i+1/2} * (0.5 * dz_j) / dr_i
    radial_per_cell = EPSILON_0_F_PER_M * (2.0 * pi * r_mid / dr)[:, None] * (0.5 * dz)[None, :]  # (nr, nz)
    plasma_mask_f = plasma_cell.astype(np.float64)
    plasma_contrib_r = plasma_mask_f * radial_per_cell
    plasma_cond_r = np.zeros((nr, nz + 1), dtype=np.float64)
    plasma_cond_r[:, :-1] += plasma_contrib_r
    plasma_cond_r[:, 1:] += plasma_contrib_r

    # Axial conductances: inner annulus [r_i, r_{i+1/2}] and outer annulus [r_{i+1/2}, r_{i+1}]
    inner_area = pi * (r_mid**2 - r[:-1] ** 2)  # (nr,)
    outer_area = pi * (r[1:] ** 2 - r_mid**2)   # (nr,)
    inv_dz = 1.0 / dz  # (nz,)
    inner_axial = EPSILON_0_F_PER_M * inner_area[:, None] * inv_dz[None, :]  # (nr, nz)
    outer_axial = EPSILON_0_F_PER_M * outer_area[:, None] * inv_dz[None, :]  # (nr, nz)
    plasma_cond_z = np.zeros((nr + 1, nz), dtype=np.float64)
    plasma_cond_z[:-1, :] += plasma_mask_f * inner_axial
    plasma_cond_z[1:, :] += plasma_mask_f * outer_axial

    if diel_eps_r > 0.0:
        diel_mask_f = diel_eps_r * dielectric_cell.astype(np.float64)
        cond_r = plasma_cond_r.copy()
        diel_contrib_r = diel_mask_f * radial_per_cell
        cond_r[:, :-1] += diel_contrib_r
        cond_r[:, 1:] += diel_contrib_r
        cond_z = plasma_cond_z.copy()
        cond_z[:-1, :] += diel_mask_f * inner_axial
        cond_z[1:, :] += diel_mask_f * outer_axial
    else:
        cond_r = plasma_cond_r
        cond_z = plasma_cond_z

    diagonal = np.zeros((nr + 1, nz + 1), dtype=np.float64)
    diagonal[:-1, :] += cond_r
    diagonal[1:, :] += cond_r
    diagonal[:, :-1] += cond_z
    diagonal[:, 1:] += cond_z

    # Exact bilinear shape-function node volumes on the non-uniform cylindrical grid:
    # integral of S_n(r, z) * 2*pi*r dr dz over every plasma cell.
    inner_shape_r = 2.0 * pi * dr * (2.0 * r[:-1] + r[1:]) / 6.0  # (nr,)
    outer_shape_r = 2.0 * pi * dr * (r[:-1] + 2.0 * r[1:]) / 6.0  # (nr,)
    half_dz = 0.5 * dz  # (nz,)
    inner_shape = plasma_mask_f * inner_shape_r[:, None] * half_dz[None, :]
    outer_shape = plasma_mask_f * outer_shape_r[:, None] * half_dz[None, :]
    shape_volume = np.zeros((nr + 1, nz + 1), dtype=np.float64)
    for dj in (0, 1):
        shape_volume[:-1, dj:nz + dj] += inner_shape
        shape_volume[1:, dj:nz + dj] += outer_shape

    # Exact dual-cell cylindrical control volumes (Gauss-law node volumes).
    inner_geom = plasma_mask_f * inner_area[:, None] * half_dz[None, :]
    outer_geom = plasma_mask_f * outer_area[:, None] * half_dz[None, :]
    node_volume = np.zeros((nr + 1, nz + 1), dtype=np.float64)
    for dj in (0, 1):
        node_volume[:-1, dj:nz + dj] += inner_geom
        node_volume[1:, dj:nz + dj] += outer_geom

    charge_to_source = np.zeros_like(shape_volume)
    charge_to_source[plasma_node] = node_volume[plasma_node] / shape_volume[plasma_node]

    top_plasma_cell = np.full(nz, -1, dtype=np.int64)
    for j in range(nz):
        column = np.flatnonzero(plasma_cell[:, j])
        top_plasma_cell[j] = int(column.max())
        if not plasma_cell[: top_plasma_cell[j] + 1, j].all():
            raise PIC2DValidationError("plasma cells must be contiguous from the axis")

    cell_volume = (pi * (r[1:] ** 2 - r[:-1] ** 2))[:, None] * dz[None, :]
    plasma_volume = float(np.sum(plasma_mask_f * cell_volume))
    if not np.isclose(plasma_volume, float(shape_volume.sum()), rtol=1.0e-12, atol=0.0):
        raise PIC2DValidationError("stretched shape volumes do not partition the plasma volume")
    if not np.isclose(plasma_volume, float(node_volume.sum()), rtol=1.0e-12, atol=0.0):
        raise PIC2DValidationError("stretched node volumes do not partition the plasma volume")

    channel_volume = (
        float(np.sum((plasma_cell & ~plume_cell) * cell_volume)) if geometry.has_plume else plasma_volume
    )

    return StretchedMeshMasks(
        grid=grid,
        stretched_grid=sgrid,
        r_nodes=r,
        z_nodes=z,
        dr_cells=dr,
        dz_cells=dz,
        dr_dual=sgrid.dr_dual,
        dz_dual=sgrid.dz_dual,
        plasma_cell=plasma_cell,
        plasma_node=plasma_node,
        dirichlet_node=dirichlet_node,
        anode_node=anode_node,
        exit_node=exit_node,
        unknown_node=unknown_node,
        wall_node=wall_node,
        axis_node=axis_node,
        cond_r=cond_r,
        cond_z=cond_z,
        diagonal=diagonal,
        node_volume_m3=node_volume,
        shape_volume_m3=shape_volume,
        geometric_volume_m3=node_volume,
        charge_to_source=charge_to_source,
        top_plasma_cell=top_plasma_cell,
        plasma_volume_m3=plasma_volume,
        min_dr_m=sgrid.min_dr_m,
        max_dr_m=sgrid.max_dr_m,
        radial_refinement_ratio=sgrid.radial_refinement_ratio,
        min_dz_m=sgrid.min_dz_m,
        max_dz_m=sgrid.max_dz_m,
        axial_refinement_ratio=sgrid.axial_refinement_ratio,
        sheath_cells_per_mm=sgrid.sheath_cells_per_mm,
        far_field_node=far_field_node,
        body_face_node=body_face_node,
        body_conductor_node=body_conductor_node,
        plume_cell=plume_cell,
        channel_volume_m3=channel_volume,
        dielectric_cell=dielectric_cell,
        dielectric_node=dielectric_node,
        backing_node=backing_node,
        dielectric_relative_permittivity=diel_eps_r,
        backing_potential_v=backing_v,
        plasma_cond_r=plasma_cond_r,
        plasma_cond_z=plasma_cond_z,
    )


def _extract_stretched_grid(grid_or_masks: StretchedGrid2D | StretchedMeshMasks) -> StretchedGrid2D:
    if isinstance(grid_or_masks, StretchedGrid2D):
        return grid_or_masks
    if isinstance(grid_or_masks, StretchedMeshMasks):
        return grid_or_masks.stretched_grid
    raise PIC2DValidationError(
        f"expected StretchedGrid2D or StretchedMeshMasks, got {type(grid_or_masks).__name__}"
    )


def stretched_cell_index(
    grid_or_masks: StretchedGrid2D | StretchedMeshMasks,
    r_m: np.ndarray,
    z_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(i, j, s, t)`` via O(1) analytical inverse map and exact physical cell fractions.

    ``i, j`` are the containing cell indices found directly from logical
    coordinates ``(xi(r), eta(z))`` (no binary search), with a 1-step ULP guard
    so particles lying on node lines always land in the bracketing cell.
    ``s = (r - r_i) / dr_i`` and ``t = (z - z_j) / dz_j`` are exact physical
    cell fractions in ``[0, 1]``.
    """

    sgrid = _extract_stretched_grid(grid_or_masks)
    r_arr = np.asarray(r_m, dtype=np.float64)
    z_arr = np.asarray(z_m, dtype=np.float64)
    if r_arr.shape != z_arr.shape:
        raise PIC2DValidationError("r_m and z_m must have identical shapes")
    if r_arr.size == 0:
        empty_i = np.zeros(r_arr.shape, dtype=np.int64)
        empty_f = np.zeros(r_arr.shape, dtype=np.float64)
        return empty_i, empty_i.copy(), empty_f, empty_f.copy()

    nr, nz = sgrid.cell_shape
    r_nodes = sgrid.r_nodes
    z_nodes = sgrid.z_nodes
    r_max = float(sgrid.geometry.max_radius_m)
    z_min = float(sgrid.geometry.z_min_m)
    z_max = float(sgrid.geometry.domain_z_max_m)

    xi = np.asarray(map_inverse_1d(r_arr, 0.0, r_max, sgrid.stretch.effective_radial), dtype=np.float64)
    eta = np.asarray(map_inverse_1d(z_arr, z_min, z_max, sgrid.stretch.effective_axial), dtype=np.float64)

    i = np.clip(np.floor(xi * nr).astype(np.int64), 0, nr - 1)
    j = np.clip(np.floor(eta * nz).astype(np.int64), 0, nz - 1)

    # O(1) 1-step ULP guard around cell boundaries (guarantees r_i <= r <= r_{i+1} inside domain).
    i = np.where((i < nr - 1) & (r_arr >= r_nodes[i + 1]), i + 1, i)
    i = np.where((i > 0) & (r_arr < r_nodes[i]), i - 1, i)
    j = np.where((j < nz - 1) & (z_arr >= z_nodes[j + 1]), j + 1, j)
    j = np.where((j > 0) & (z_arr < z_nodes[j]), j - 1, j)

    s = np.clip((r_arr - r_nodes[i]) / sgrid.dr_cells[i], 0.0, 1.0)
    t = np.clip((z_arr - z_nodes[j]) / sgrid.dz_cells[j], 0.0, 1.0)
    return i, j, s, t


def gather_field_stretched_cpu(
    grid_or_masks: StretchedGrid2D | StretchedMeshMasks,
    field_nodes: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
) -> np.ndarray:
    """Exact O(1) bilinear field gather on a stretched mesh using physical cell fractions.

    Reproduces any physically linear nodal field ``f(r, z) = c0 + c_r * r + c_z * z``
    to machine precision on arbitrarily stretched meshes.
    """

    sgrid = _extract_stretched_grid(grid_or_masks)
    values = np.asarray(field_nodes, dtype=np.float64)
    if values.shape != sgrid.node_shape:
        raise PIC2DValidationError(
            f"field_nodes shape {values.shape} does not match grid node_shape {sgrid.node_shape}"
        )
    i, j, s, t = stretched_cell_index(sgrid, r_m, z_m)
    w00 = (1.0 - s) * (1.0 - t)
    w10 = s * (1.0 - t)
    w01 = (1.0 - s) * t
    w11 = s * t
    return (
        w00 * values[i, j]
        + w10 * values[i + 1, j]
        + w01 * values[i, j + 1]
        + w11 * values[i + 1, j + 1]
    )


def gather_electric_field_stretched_ec_cpu(
    grid_or_masks: StretchedGrid2D | StretchedMeshMasks,
    phi_v: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Energy-conserving staggered edge-field gather ``E = -grad(phi_h)`` on a stretched mesh."""

    sgrid = _extract_stretched_grid(grid_or_masks)
    phi = np.asarray(phi_v, dtype=np.float64)
    if phi.shape != sgrid.node_shape:
        raise PIC2DValidationError(
            f"phi_v shape {phi.shape} does not match grid node_shape {sgrid.node_shape}"
        )
    i, j, s, t = stretched_cell_index(sgrid, r_m, z_m)
    p00 = phi[i, j]
    p10 = phi[i + 1, j]
    p01 = phi[i, j + 1]
    p11 = phi[i + 1, j + 1]
    er = -((1.0 - t) * (p10 - p00) + t * (p11 - p01)) / sgrid.dr_cells[i]
    ez = -((1.0 - s) * (p01 - p00) + s * (p11 - p10)) / sgrid.dz_cells[j]
    return er, ez


def _full_box_node_volume_m3(sgrid: StretchedGrid2D) -> np.ndarray:
    """Dual-cell cylindrical node volumes over the full bounding box of ``sgrid``."""

    r = sgrid.r_nodes
    r_mid = 0.5 * (r[:-1] + r[1:])
    nr = sgrid.radial_cells
    r_lo = np.empty(nr + 1, dtype=np.float64)
    r_hi = np.empty(nr + 1, dtype=np.float64)
    r_lo[0] = r[0]
    r_lo[1:] = r_mid
    r_hi[:-1] = r_mid
    r_hi[-1] = r[-1]
    radial_area = pi * (r_hi**2 - r_lo**2)
    return radial_area[:, None] * sgrid.dz_dual[None, :]


def deposit_charge_stretched_cpu(
    grid_or_masks: StretchedMeshMasks | StretchedGrid2D,
    r_m: np.ndarray,
    z_m: np.ndarray,
    particle_charges_c: np.ndarray | float,
    *,
    fixed_point: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(1) bilinear charge deposition on a stretched mesh.

    Returns ``(node_charge_c, rho_c_per_m3)`` of shape ``(nr + 1, nz + 1)``,
    where ``node_charge_c`` is the deposited node charge in coulombs and
    ``rho_c_per_m3 = node_charge_c / node_volume_m3`` (zero on zero-volume
    inactive nodes).  Conserves total charge exactly:
    ``sum(node_charge_c) == sum(rho_c_per_m3 * node_volume_m3) == sum(q_p)``.
    """

    sgrid = _extract_stretched_grid(grid_or_masks)
    r_arr = np.asarray(r_m, dtype=np.float64)
    z_arr = np.asarray(z_m, dtype=np.float64)
    if r_arr.shape != z_arr.shape:
        raise PIC2DValidationError("r_m and z_m must have identical shapes")

    if np.isscalar(particle_charges_c):
        q_scalar = _finite_real("particle_charges_c", particle_charges_c)
        q_arr = np.full(r_arr.shape, q_scalar, dtype=np.float64)
    else:
        q_arr = np.asarray(particle_charges_c, dtype=np.float64)
        if q_arr.shape != r_arr.shape:
            raise PIC2DValidationError("particle_charges_c must match r_m shape")
        if not np.isfinite(q_arr).all():
            raise PIC2DValidationError("particle_charges_c must be finite")

    node_vol = (
        grid_or_masks.node_volume_m3
        if isinstance(grid_or_masks, StretchedMeshMasks)
        else _full_box_node_volume_m3(sgrid)
    )
    node_charge = np.zeros(sgrid.node_shape, dtype=np.float64)

    if r_arr.size > 0:
        i, j, s, t = stretched_cell_index(sgrid, r_arr, z_arr)
        w00 = (1.0 - s) * (1.0 - t)
        w10 = s * (1.0 - t)
        w01 = (1.0 - s) * t
        w11 = s * t
        if fixed_point:
            q_scale = float(np.max(np.abs(q_arr)))
            if q_scale > 0.0:
                q_norm = q_arr / q_scale
                acc = np.zeros(sgrid.node_shape, dtype=np.int64)
                for di, dj, w in ((0, 0, w00), (1, 0, w10), (0, 1, w01), (1, 1, w11)):
                    counts = np.rint(w * q_norm * _FIXED_POINT_SCALE).astype(np.int64)
                    np.add.at(acc, (i + di, j + dj), counts)
                node_charge = acc.astype(np.float64) * (q_scale / _FIXED_POINT_SCALE)
        else:
            for di, dj, w in ((0, 0, w00), (1, 0, w10), (0, 1, w01), (1, 1, w11)):
                np.add.at(node_charge, (i + di, j + dj), w * q_arr)

    rho = np.zeros_like(node_charge)
    positive = node_vol > 0.0
    rho[positive] = node_charge[positive] / node_vol[positive]
    return node_charge, rho


if wp is not None:
    F64 = wp.float64

    @wp.func
    def _wp_asinh(y: F64) -> F64:
        ay = wp.abs(y)
        res = F64(0.0)
        if ay < F64(0.05):
            y2 = ay * ay
            c1 = F64(-1.0) / F64(6.0)
            c2 = F64(3.0) / F64(40.0)
            c3 = F64(-5.0) / F64(112.0)
            c4 = F64(35.0) / F64(1152.0)
            c5 = F64(63.0) / F64(2816.0)
            res = ay * (F64(1.0) + y2 * (c1 + y2 * (c2 + y2 * (c3 + y2 * (c4 - y2 * c5)))))
        else:
            res = wp.log(ay + wp.sqrt(ay * ay + F64(1.0)))
        if y < F64(0.0):
            return -res
        return res

    @wp.func
    def _wp_atanh(y: F64) -> F64:
        ay = wp.abs(y)
        if ay < F64(0.05):
            y2 = y * y
            c1 = F64(1.0) / F64(3.0)
            c2 = F64(1.0) / F64(5.0)
            c3 = F64(1.0) / F64(7.0)
            c4 = F64(1.0) / F64(9.0)
            c5 = F64(1.0) / F64(11.0)
            return y * (F64(1.0) + y2 * (c1 + y2 * (c2 + y2 * (c3 + y2 * (c4 + y2 * c5)))))
        return F64(0.5) * wp.log((F64(1.0) + y) / (F64(1.0) - y))

    @wp.func
    def _wp_anchor_xi(beta: F64, anchor: F64) -> F64:
        if anchor <= F64(0.0):
            return F64(0.0)
        if anchor >= F64(1.0):
            return F64(1.0)
        if beta <= F64(1.0e-12):
            return anchor
        e_p = wp.exp(beta)
        e_m = wp.exp(-beta)
        num = F64(1.0) + anchor * (e_p - F64(1.0))
        den = F64(1.0) + anchor * (e_m - F64(1.0))
        return F64(0.5) * wp.log(num / den) / beta

    @wp.func
    def wp_map_forward_1d(
        xi: F64,
        x_min: F64,
        x_max: F64,
        kind: int,
        strength: F64,
        anchor: F64,
    ) -> F64:
        length = x_max - x_min
        if kind == 0 or strength <= F64(1.0e-12):
            return x_min + length * xi
        if kind == 1:
            u = F64(1.0) - wp.sinh(strength * (F64(1.0) - xi)) / wp.sinh(strength)
            return x_min + length * u
        if kind == 2:
            th = wp.tanh(F64(0.5) * strength)
            u = F64(0.5) * (F64(1.0) + wp.tanh(strength * (xi - F64(0.5))) / th)
            return x_min + length * u
        xi_a = _wp_anchor_xi(strength, anchor)
        s_lo = wp.sinh(strength * xi_a)
        s_hi = wp.sinh(strength * (F64(1.0) - xi_a))
        u = (s_lo + wp.sinh(strength * (xi - xi_a))) / (s_lo + s_hi)
        return x_min + length * u

    @wp.func
    def wp_map_inverse_1d(
        x: F64,
        x_min: F64,
        x_max: F64,
        kind: int,
        strength: F64,
        anchor: F64,
    ) -> F64:
        length = x_max - x_min
        if kind == 0 or strength <= F64(1.0e-12):
            return (x - x_min) / length
        if kind == 1:
            one_minus_u = (x_max - x) / length
            return F64(1.0) - _wp_asinh(one_minus_u * wp.sinh(strength)) / strength
        if kind == 2:
            th = wp.tanh(F64(0.5) * strength)
            s_phys = ((x - x_min) - (x_max - x)) / length
            lim = F64(1.0) - F64(1.0e-15)
            arg = wp.clamp(s_phys * th, -lim, lim)
            return F64(0.5) + _wp_atanh(arg) / strength
        xi_a = _wp_anchor_xi(strength, anchor)
        s_lo = wp.sinh(strength * xi_a)
        s_hi = wp.sinh(strength * (F64(1.0) - xi_a))
        sinh_arg = ((x - x_min) * s_hi - (x_max - x) * s_lo) / length
        return xi_a + _wp_asinh(sinh_arg) / strength

    @wp.func
    def wp_map_jacobian_1d(
        xi: F64,
        x_min: F64,
        x_max: F64,
        kind: int,
        strength: F64,
        anchor: F64,
    ) -> F64:
        length = x_max - x_min
        if kind == 0 or strength <= F64(1.0e-12):
            return length
        if kind == 1:
            return length * (strength / wp.sinh(strength)) * wp.cosh(strength * (F64(1.0) - xi))
        if kind == 2:
            scale = F64(0.5) * strength / wp.tanh(F64(0.5) * strength)
            ch = wp.cosh(strength * (xi - F64(0.5)))
            return length * scale / (ch * ch)
        xi_a = _wp_anchor_xi(strength, anchor)
        denom = wp.sinh(strength * xi_a) + wp.sinh(strength * (F64(1.0) - xi_a))
        return length * (strength / denom) * wp.cosh(strength * (xi - xi_a))

    @wp.func
    def wp_logical_coords_2d(
        r: F64,
        z: F64,
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
    ) -> wp.vec2d:
        """O(1) GPU lookup of logical coordinates ``(xi, eta)`` from physical ``(r, z)``."""

        xi = wp_map_inverse_1d(r, F64(0.0), r_max, r_kind, r_strength, r_anchor)
        eta = wp_map_inverse_1d(z, z_min, z_max, z_kind, z_strength, z_anchor)
        return wp.vec2d(xi, eta)

    @wp.func
    def wp_stretched_cell_index_1d(
        x: F64,
        x_min: F64,
        x_max: F64,
        n_cells: int,
        kind: int,
        strength: F64,
        anchor: F64,
        nodes: wp.array(dtype=F64),
    ) -> int:
        """O(1) cell index lookup with 1-step ULP guard for GPU particle kernels."""

        xi = wp_map_inverse_1d(x, x_min, x_max, kind, strength, anchor)
        idx = wp.clamp(int(wp.floor(xi * F64(n_cells))), 0, n_cells - 1)
        if idx < n_cells - 1 and x >= nodes[idx + 1]:
            idx = idx + 1
        elif idx > 0 and x < nodes[idx]:
            idx = idx - 1
        return idx


__all__ = [
    "AxisStretchSpec",
    "STRETCH_KIND_ANCHOR_CLUSTERED",
    "STRETCH_KIND_CODES",
    "STRETCH_KIND_TWO_SIDED",
    "STRETCH_KIND_UNIFORM",
    "STRETCH_KIND_WALL_CLUSTERED",
    "StretchKind",
    "StretchedGrid2D",
    "StretchedMeshConfig",
    "StretchedMeshMasks",
    "build_stretched_grid",
    "build_stretched_mesh_masks",
    "deposit_charge_stretched_cpu",
    "gather_electric_field_stretched_ec_cpu",
    "gather_field_stretched_cpu",
    "map_forward_1d",
    "map_inverse_1d",
    "map_jacobian_1d",
    "stretched_cell_index",
]

if wp is not None:
    __all__.extend(
        [
            "wp_logical_coords_2d",
            "wp_map_forward_1d",
            "wp_map_inverse_1d",
            "wp_map_jacobian_1d",
            "wp_stretched_cell_index_1d",
        ]
    )
