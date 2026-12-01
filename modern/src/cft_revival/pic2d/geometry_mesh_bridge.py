"""Production integration bridge for Tier 2.1 (Cut-Cell EB) and Tier 2.2 (Stretched Mesh).

Provides a drop-in ``MeshMasks`` factory (``build_effective_mesh_masks``) returning an
``EffectiveMeshBundle`` so every existing field solver (``Poisson2D``,
``BlockTridiagonalSolver``, ``MixedPrecisionECsimMG``, ``WarpPoisson``,
``WarpBlockThomas``, ``WarpECsimMG``) and simulation driver (``CPUBackend``,
``WarpBackend``, ``Simulation``) consumes either:

* **Standard uniform staircased mesh** (when neither feature is enabled): returns the
  exact unmodified output of ``build_mesh_masks(grid, dielectric=dielectric)`` with
  zero regression.
* **Tier 2.1 Cut-Cell / Embedded-Boundary (EB) geometry**: replaces staircased
  conductances and dual/shape node volumes with exact cylindrical sub-cell metrics
  from ``build_cut_cell_geometry`` (preserving exact plasma volume, dielectric
  series/parallel permittivity continuity, Verboncoeur axis weighting, and SPD
  operators) while exposing per-column exact wall normals ``(wall_normal_r,
  wall_normal_z)`` and frustum areas ``wall_area_m2`` for oblique Yamamura sputtering
  and SEE.
* **Tier 2.2 Non-Uniform Stretched Sheath-Refined Mesh**: wraps
  ``build_stretched_mesh_masks`` into a drop-in ``MeshMasks`` while exposing the
  ``StretchedGrid2D`` coordinate arrays (``r_nodes``, ``z_nodes``) and sheath
  resolution metrics (``min_dr_m``, ``radial_refinement_ratio``,
  ``sheath_cells_per_mm``).

Simultaneous activation of ``cut_cell`` and ``stretched_mesh`` fails closed with
``PIC2DValidationError`` because ``build_cut_cell_geometry`` assumes uniform
``Grid2D`` spacing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import atan2, degrees, isfinite, pi
from typing import Any, Literal

import numpy as np

from .cut_cell import (
    CutCellConfig,
    CutCellGeometry,
    analytic_channel_volume_m3,
    build_cut_cell_geometry,
    incidence_angle_rad_cpu,
)
from .mesh import MeshMasks, build_mesh_masks
from .models import (
    XENON_MASS_KG,
    DielectricWallConfig,
    Grid2D,
    PIC2DValidationError,
)
from .sputtering import (
    MM_PER_M,
    NM_PER_M,
    SECONDS_PER_HOUR,
    SECONDS_PER_KHOUR,
    SputterConfig,
    SputterMaterial,
    relativistic_kinetic_energy_ev,
    resolve_sputter_material,
    sputter_yield_m3_per_ion,
    yamamura_angular_factor,
)
from .stretched_mesh import (
    StretchedGrid2D,
    StretchedMeshConfig,
    StretchedMeshMasks,
    build_stretched_mesh_masks,
)

EffectiveMeshMode = Literal["standard", "cut_cell", "stretched"]


@dataclass(frozen=True, slots=True)
class EffectiveMeshBundle:
    """Bundled drop-in ``MeshMasks`` with optional Tier 2.1 / Tier 2.2 geometry metadata."""

    masks: MeshMasks
    cut_cell: CutCellGeometry | None
    stretched: StretchedGrid2D | None
    summary: dict[str, Any]
    wall_normal_r: np.ndarray
    wall_normal_z: np.ndarray
    wall_area_m2: np.ndarray
    stretched_masks: StretchedMeshMasks | None = None

    @property
    def mode(self) -> EffectiveMeshMode:
        if self.cut_cell is not None:
            return "cut_cell"
        if self.stretched is not None:
            return "stretched"
        return "standard"

    @property
    def node_volume_m3(self) -> np.ndarray:
        """Exact dual-cell cylindrical control volumes ``(nr + 1, nz + 1)``."""

        return self.masks.geometric_volume_m3

    @property
    def r_nodes(self) -> np.ndarray:
        return self.stretched.r_nodes if self.stretched is not None else self.masks.grid.r_m

    @property
    def z_nodes(self) -> np.ndarray:
        return self.stretched.z_nodes if self.stretched is not None else self.masks.grid.z_m

    @property
    def min_dr_m(self) -> float:
        return (
            float(self.stretched.min_dr_m)
            if self.stretched is not None
            else float(self.masks.grid.dr_m)
        )

    @property
    def radial_refinement_ratio(self) -> float:
        return (
            float(self.stretched.radial_refinement_ratio)
            if self.stretched is not None
            else 1.0
        )

    @property
    def sheath_cells_per_mm(self) -> float:
        return (
            float(self.stretched.sheath_cells_per_mm)
            if self.stretched is not None
            else float(1.0e-3 / self.masks.grid.dr_m)
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(self.summary)


def _cylindrical_wall_metrics(
    grid: Grid2D,
    *,
    z_nodes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return staircased cylindrical ``(wall_normal_r, wall_normal_z, wall_area_m2)`` per column."""

    z = grid.z_m if z_nodes is None else z_nodes
    nz = grid.axial_cells
    z_mid = 0.5 * (z[:-1] + z[1:])
    dz_col = np.diff(z)
    r_wall = grid.geometry.wall_radius_m(z_mid)
    wall_normal_r = np.ones(nz, dtype=np.float64)
    wall_normal_z = np.zeros(nz, dtype=np.float64)
    wall_area_m2 = 2.0 * pi * r_wall * dz_col
    return wall_normal_r, wall_normal_z, wall_area_m2


def _mesh_masks_from_cut_cell(eb: CutCellGeometry) -> MeshMasks:
    """Convert a ``CutCellGeometry`` into a drop-in SPD ``MeshMasks`` instance."""

    grid = eb.grid
    geometry = grid.geometry
    nr, nz = grid.cell_shape
    dr = grid.dr_m
    dz = grid.dz_m

    cond_r = eb.cond_r_eb.copy()
    cond_z = eb.cond_z_eb.copy()
    plasma_cond_r = eb.plasma_cond_r_eb.copy()
    plasma_cond_z = eb.plasma_cond_z_eb.copy()
    diagonal = eb.diagonal_eb.copy()

    active_node = eb.active_node_eb.copy()
    plasma_node = eb.plasma_node_eb & active_node
    if not plasma_node.any():
        raise PIC2DValidationError("cut-cell geometry produced no active plasma nodes")

    # A cell is classified as a plasma particle cell iff all four corners are active plasma nodes,
    # guaranteeing every bilinear particle deposit lands 100% on positive-volume plasma nodes and
    # every wall crossing lands in a cell touching at least one plasma node.
    plasma_cell = (
        plasma_node[:-1, :-1]
        & plasma_node[1:, :-1]
        & plasma_node[:-1, 1:]
        & plasma_node[1:, 1:]
    )
    if not plasma_cell.any():
        raise PIC2DValidationError("cut-cell geometry produced no interior plasma cell")
    if not plasma_cell[0, :].all():
        raise PIC2DValidationError("cut-cell axis cell column must be plasma everywhere")

    anode_node = np.zeros((nr + 1, nz + 1), dtype=bool)
    anode_node[:, 0] = plasma_node[:, 0]
    exit_node = np.zeros((nr + 1, nz + 1), dtype=bool)
    exit_node[:, nz] = plasma_node[:, nz]
    far_field_node = np.zeros((nr + 1, nz + 1), dtype=bool)
    body_face_node = np.zeros((nr + 1, nz + 1), dtype=bool)
    body_conductor_node = np.zeros((nr + 1, nz + 1), dtype=bool)
    plume_cell = np.zeros((nr, nz), dtype=bool)

    if geometry.has_plume:
        j_exit = int(round(geometry.channel_length_m / dz))
        i_exit = int(round(geometry.exit_radius_m / dr))
        i_body = int(round(float(geometry.body_dielectric_radius_m) / dr))
        plume_cell[:, j_exit:] = plasma_cell[:, j_exit:]
        far_field_node[:, nz] = plasma_node[:, nz]
        far_field_node[nr, j_exit:] = plasma_node[nr, j_exit:]
        body_face_node[i_exit + 1 :, j_exit] = (
            plasma_node[i_exit + 1 :, j_exit] & ~far_field_node[i_exit + 1 :, j_exit]
        )
        body_conductor_node[i_body + 1 :, j_exit] = body_face_node[i_body + 1 :, j_exit]
        exit_node = far_field_node | body_conductor_node

    dielectric_cell = np.zeros((nr, nz), dtype=bool)
    dielectric_node = np.zeros((nr + 1, nz + 1), dtype=bool)
    backing_node = np.zeros((nr + 1, nz + 1), dtype=bool)
    diel_eps_r = float(eb.dielectric_relative_permittivity)
    backing_v = float(eb.backing_potential_v)

    if eb.has_dielectric:
        has_diel_cell = eb.cell_dielectric_fraction > 0.0
        dielectric_cell = has_diel_cell & ~plasma_cell
        if not dielectric_cell.any():
            # Fallback if all dielectric volume sits strictly inside cut plasma cells.
            dielectric_cell = has_diel_cell.copy()
        for di in (0, 1):
            for dj in (0, 1):
                dielectric_node[di : nr + di, dj : nz + dj] |= has_diel_cell
        dielectric_node &= active_node
        backing_node = eb.backing_node_eb & active_node & ~(anode_node | exit_node)

    dirichlet_node = anode_node | exit_node | backing_node
    unknown_node = active_node & ~dirichlet_node
    if not unknown_node.any():
        raise PIC2DValidationError("cut-cell geometry produced no unknown Poisson nodes")
    if not np.all(diagonal[unknown_node] > 0.0) or not np.isfinite(diagonal[unknown_node]).all():
        raise PIC2DValidationError(
            "cut-cell Poisson diagonal must be finite and strictly positive on all unknowns"
        )

    axis_node = np.zeros((nr + 1, nz + 1), dtype=bool)
    axis_node[0, :] = plasma_node[0, :]

    outside_cell = ~plasma_cell
    touches_outside = np.zeros((nr + 1, nz + 1), dtype=bool)
    for di in (0, 1):
        for dj in (0, 1):
            touches_outside[di : nr + di, dj : nz + dj] |= outside_cell
    wall_node = (plasma_node & ~dirichlet_node) & touches_outside

    # Exact dual-cell cylindrical volumes (Gauss-law control volumes).
    geometric_volume = np.where(plasma_node, eb.node_volume_eb, 0.0)

    # Bilinear shape-function volumes:
    # For every full cylindrical cell, (inner_shape - inner_geom) = +(pi * dr^2 / 12) * (dz / 2)
    # and (outer_shape - outer_geom) = -(pi * dr^2 / 12) * (dz / 2), independent of r.
    # Applying this exact zero-sum shift on full cells reproduces build_mesh_masks.shape_volume_m3
    # to machine precision on straight channels, preserves Verboncoeur's exact 3/4 ratio on the
    # axis (i == 0), keeps shape_volume == geometric_volume on interior nodes, guarantees strict
    # positivity on all cut nodes, and partitions eb.plasma_volume_m3 to machine precision.
    full_cell = (eb.cell_plasma_fraction >= 1.0 - 1.0e-12) & plasma_cell
    shape_volume = geometric_volume.copy()
    delta_shape = (pi * dr * dr / 12.0) * (0.5 * dz)
    shift = full_cell.astype(np.float64) * delta_shape
    for dj in (0, 1):
        shape_volume[:-1, dj : nz + dj] += shift
        shape_volume[1:, dj : nz + dj] -= shift

    if not np.all(shape_volume[plasma_node] > 0.0):
        raise PIC2DValidationError("cut-cell shape_volume_m3 must be strictly positive on plasma nodes")

    charge_to_source = np.zeros_like(shape_volume)
    charge_to_source[plasma_node] = geometric_volume[plasma_node] / shape_volume[plasma_node]

    top_plasma_cell = np.full(nz, -1, dtype=np.int64)
    for j in range(nz):
        col = np.flatnonzero(plasma_cell[:, j])
        if col.size == 0:
            raise PIC2DValidationError(f"cut-cell column {j} has no plasma cell")
        top_plasma_cell[j] = int(col.max())
        if not plasma_cell[: top_plasma_cell[j] + 1, j].all():
            raise PIC2DValidationError("cut-cell plasma cells must be contiguous from the axis")

    plasma_volume = float(np.sum(geometric_volume))
    if not np.isclose(plasma_volume, float(np.sum(shape_volume)), rtol=1.0e-11, atol=0.0):
        raise PIC2DValidationError("cut-cell shape volumes do not partition the plasma volume")

    channel_volume = float(eb.channel_volume_m3) if geometry.has_plume else plasma_volume

    return MeshMasks(
        grid=grid,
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
        shape_volume_m3=shape_volume,
        geometric_volume_m3=geometric_volume,
        charge_to_source=charge_to_source,
        top_plasma_cell=top_plasma_cell,
        plasma_volume_m3=plasma_volume,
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


def _mesh_masks_from_stretched(sm: StretchedMeshMasks) -> MeshMasks:
    """Wrap a ``StretchedMeshMasks`` into a genuine drop-in ``MeshMasks`` instance."""

    return MeshMasks(
        grid=sm.grid,
        plasma_cell=sm.plasma_cell,
        plasma_node=sm.plasma_node,
        dirichlet_node=sm.dirichlet_node,
        anode_node=sm.anode_node,
        exit_node=sm.exit_node,
        unknown_node=sm.unknown_node,
        wall_node=sm.wall_node,
        axis_node=sm.axis_node,
        cond_r=sm.cond_r,
        cond_z=sm.cond_z,
        diagonal=sm.diagonal,
        shape_volume_m3=sm.shape_volume_m3,
        geometric_volume_m3=sm.node_volume_m3,
        charge_to_source=sm.charge_to_source,
        top_plasma_cell=sm.top_plasma_cell,
        plasma_volume_m3=sm.plasma_volume_m3,
        far_field_node=sm.far_field_node,
        body_face_node=sm.body_face_node,
        body_conductor_node=sm.body_conductor_node,
        plume_cell=sm.plume_cell,
        channel_volume_m3=sm.channel_volume_m3,
        dielectric_cell=sm.dielectric_cell,
        dielectric_node=sm.dielectric_node,
        backing_node=sm.backing_node,
        dielectric_relative_permittivity=sm.dielectric_relative_permittivity,
        backing_potential_v=sm.backing_potential_v,
        plasma_cond_r=sm.plasma_cond_r,
        plasma_cond_z=sm.plasma_cond_z,
        stretched_grid=sm.stretched_grid,
    )


def build_effective_mesh_masks(
    grid: Grid2D,
    *,
    dielectric: DielectricWallConfig | None = None,
    cut_cell: CutCellConfig | None = None,
    stretched_mesh: StretchedMeshConfig | None = None,
    wall_radius_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> EffectiveMeshBundle:
    """Build drop-in ``MeshMasks`` and geometry metadata for standard, cut-cell, or stretched meshes.

    Parameters
    ----------
    grid:
        Base axisymmetric ``Grid2D`` defining channel/plume geometry and cell counts.
    dielectric:
        Optional finite-permittivity dielectric ceramic wall configuration.
    cut_cell:
        Optional Tier 2.1 ``CutCellConfig``. When ``enabled=True``, replaces staircased
        conductances and node volumes with exact embedded-boundary sub-cell metrics.
    stretched_mesh:
        Optional Tier 2.2 ``StretchedMeshConfig``. When ``enabled=True``, builds an
        analytically stretched sheath-refined mesh and drop-in FV ``MeshMasks``.
    wall_radius_fn:
        Optional smooth callable ``z_m -> R_wall(z_m)`` passed through to
        ``build_cut_cell_geometry`` (requires ``cut_cell.enabled=True``).
    """

    if not isinstance(grid, Grid2D):
        raise PIC2DValidationError(f"grid must be a Grid2D instance, not {type(grid).__name__}")
    if dielectric is not None and not isinstance(dielectric, DielectricWallConfig):
        raise PIC2DValidationError(
            f"dielectric must be a DielectricWallConfig or None, not {type(dielectric).__name__}"
        )
    if cut_cell is not None and not isinstance(cut_cell, CutCellConfig):
        raise PIC2DValidationError(
            f"cut_cell must be a CutCellConfig or None, not {type(cut_cell).__name__}"
        )
    if stretched_mesh is not None and not isinstance(stretched_mesh, StretchedMeshConfig):
        raise PIC2DValidationError(
            f"stretched_mesh must be a StretchedMeshConfig or None, not {type(stretched_mesh).__name__}"
        )

    cut_active = cut_cell is not None and cut_cell.enabled
    stretch_active = stretched_mesh is not None and stretched_mesh.enabled

    if cut_active and stretch_active:
        raise PIC2DValidationError(
            "cut_cell and stretched_mesh cannot both be enabled simultaneously: "
            "Tier 2.1 build_cut_cell_geometry assumes uniform Grid2D spacing (dr_m, dz_m) "
            "whereas Tier 2.2 stretched_mesh uses non-uniform analytical coordinate maps; "
            "enable either cut_cell or stretched_mesh."
        )
    if wall_radius_fn is not None and not cut_active:
        raise PIC2DValidationError("wall_radius_fn requires cut_cell=CutCellConfig(enabled=True)")

    # 1. Zero-regression path: exact unmodified build_mesh_masks
    if not cut_active and not stretch_active:
        masks = build_mesh_masks(grid, dielectric=dielectric)
        wn_r, wn_z, w_area = _cylindrical_wall_metrics(grid)
        summary: dict[str, Any] = {
            "mode": "standard",
            "plasma_volume_m3": float(masks.plasma_volume_m3),
            "unknown_nodes": masks.unknown_count,
            "has_dielectric": masks.has_dielectric,
            "has_plume": masks.has_plume,
            "min_dr_m": float(grid.dr_m),
            "radial_refinement_ratio": 1.0,
            "sheath_cells_per_mm": float(1.0e-3 / grid.dr_m),
        }
        return EffectiveMeshBundle(
            masks=masks,
            cut_cell=None,
            stretched=None,
            summary=summary,
            wall_normal_r=wn_r,
            wall_normal_z=wn_z,
            wall_area_m2=w_area,
            stretched_masks=None,
        )

    # 2. Tier 2.1: Cut-Cell / Embedded-Boundary sub-cell finite-volume path
    if cut_active:
        assert cut_cell is not None
        eb = build_cut_cell_geometry(
            grid,
            dielectric=dielectric,
            config=cut_cell,
            wall_radius_fn=wall_radius_fn,
        )
        masks = _mesh_masks_from_cut_cell(eb)
        stair_masks = build_mesh_masks(grid, dielectric=dielectric)
        analytic_vol = analytic_channel_volume_m3(grid.geometry) if wall_radius_fn is None else eb.plasma_volume_m3
        vol_err_eb = abs(eb.plasma_volume_m3 - analytic_vol) / max(analytic_vol, 1.0e-30)
        vol_err_stair = abs(stair_masks.plasma_volume_m3 - analytic_vol) / max(analytic_vol, 1.0e-30)
        _, _, stair_area = _cylindrical_wall_metrics(grid)
        tilt_deg = np.degrees(np.arctan2(np.abs(eb.wall_normal_z), np.maximum(eb.wall_normal_r, 1.0e-30)))
        summary = {
            "mode": "cut_cell",
            "cut_cell": eb.to_dict(),
            "unknown_nodes": masks.unknown_count,
            "plasma_nodes": int(np.count_nonzero(masks.plasma_node)),
            "has_dielectric": masks.has_dielectric,
            "has_plume": masks.has_plume,
            "plasma_volume_m3": float(masks.plasma_volume_m3),
            "staircased_plasma_volume_m3": float(stair_masks.plasma_volume_m3),
            "analytic_plasma_volume_m3": float(analytic_vol),
            "volume_error_eb_rel": float(vol_err_eb),
            "volume_error_staircased_rel": float(vol_err_stair),
            "wall_area_eb_m2": float(np.sum(eb.wall_area_m2)),
            "wall_area_staircased_m2": float(np.sum(stair_area)),
            "max_wall_tilt_deg": float(np.max(tilt_deg)) if tilt_deg.size else 0.0,
            "min_dr_m": float(grid.dr_m),
            "radial_refinement_ratio": 1.0,
            "sheath_cells_per_mm": float(1.0e-3 / grid.dr_m),
        }
        return EffectiveMeshBundle(
            masks=masks,
            cut_cell=eb,
            stretched=None,
            summary=summary,
            wall_normal_r=eb.wall_normal_r.copy(),
            wall_normal_z=eb.wall_normal_z.copy(),
            wall_area_m2=eb.wall_area_m2.copy(),
            stretched_masks=None,
        )

    # 3. Tier 2.2: Non-uniform analytically stretched sheath-refined mesh path
    assert stretched_mesh is not None
    sm = build_stretched_mesh_masks(grid, stretched_mesh, dielectric=dielectric)
    masks = _mesh_masks_from_stretched(sm)
    sgrid = sm.stretched_grid
    wn_r, wn_z, w_area = _cylindrical_wall_metrics(grid, z_nodes=sgrid.z_nodes)
    summary = {
        "mode": "stretched",
        "stretched": sm.to_dict(),
        "unknown_nodes": masks.unknown_count,
        "plasma_nodes": int(np.count_nonzero(masks.plasma_node)),
        "has_dielectric": masks.has_dielectric,
        "has_plume": masks.has_plume,
        "plasma_volume_m3": float(masks.plasma_volume_m3),
        "min_dr_m": float(sgrid.min_dr_m),
        "max_dr_m": float(sgrid.max_dr_m),
        "radial_refinement_ratio": float(sgrid.radial_refinement_ratio),
        "radial_grading_ratio": float(sgrid.radial_grading_ratio),
        "min_dz_m": float(sgrid.min_dz_m),
        "max_dz_m": float(sgrid.max_dz_m),
        "axial_refinement_ratio": float(sgrid.axial_refinement_ratio),
        "sheath_cells_per_mm": float(sgrid.sheath_cells_per_mm),
    }
    return EffectiveMeshBundle(
        masks=masks,
        cut_cell=None,
        stretched=sgrid,
        summary=summary,
        wall_normal_r=wn_r,
        wall_normal_z=wn_z,
        wall_area_m2=w_area,
        stretched_masks=sm,
    )


def recompute_sputter_with_cut_cell_normals(
    cut_cell: CutCellGeometry,
    *,
    z_hit_m: np.ndarray,
    vr_m_per_s: np.ndarray,
    vt_m_per_s: np.ndarray,
    vz_m_per_s: np.ndarray,
    config: SputterConfig | None = None,
    material: str | SputterMaterial = "Al2O3",
    yield_multiplier: float = 1.0,
    base_weight: float = 1.0,
    weight_mult: np.ndarray | None = None,
    mass_kg: float = XENON_MASS_KG,
    elapsed_time_s: float | None = None,
    wall_thickness_m: float | None = None,
    staircased_normal_r: np.ndarray | float = 1.0,
    staircased_normal_z: np.ndarray | float = 0.0,
) -> dict[str, Any]:
    """Compare exact Yamamura oblique-incidence sputtering using cut-cell vs staircased normals.

    For each ion wall impact ``(z_hit_m, vr, vt, vz)``, evaluates:

    1. The exact impact incidence angle ``theta_eb`` from the local cut-cell wall
       outward unit normal ``(wall_normal_r[col], wall_normal_z[col])`` vs the
       staircased facet normal ``(staircased_normal_r, staircased_normal_z)``
       (defaulting to cylindrical radial normal ``(1, 0)``).
    2. Yamamura angular factors ``F(theta_eb)`` vs ``F(theta_stair)`` and volumetric
       sputter yields ``Y(E, theta)`` in ``m^3 / ion``.
    3. Per-column eroded ceramic volumes using exact slant frustum wall area
       ``cut_cell.wall_area_m2`` vs staircased cylindrical area ``2*pi*R*dz``, plus
       erosion rates and breakthrough lifetimes when ``elapsed_time_s`` is given.
    """

    if not isinstance(cut_cell, CutCellGeometry):
        raise PIC2DValidationError(
            f"cut_cell must be a CutCellGeometry, not {type(cut_cell).__name__}"
        )
    if config is not None:
        if not isinstance(config, SputterConfig):
            raise PIC2DValidationError(
                f"config must be a SputterConfig or None, not {type(config).__name__}"
            )
        mat = config.resolved_material()
        y_mult = float(config.yield_multiplier)
        thickness = float(config.wall_thickness_m) if wall_thickness_m is None else float(wall_thickness_m)
    else:
        mat = resolve_sputter_material(material)
        y_mult = float(yield_multiplier)
        thickness = 1.0e-3 if wall_thickness_m is None else float(wall_thickness_m)

    if not isfinite(base_weight) or base_weight <= 0.0:
        raise PIC2DValidationError("base_weight must be finite and positive")
    if not isfinite(mass_kg) or mass_kg <= 0.0:
        raise PIC2DValidationError("mass_kg must be finite and positive")
    if not isfinite(thickness) or thickness <= 0.0:
        raise PIC2DValidationError("wall_thickness_m must be finite and positive")
    if elapsed_time_s is not None and (not isfinite(elapsed_time_s) or elapsed_time_s < 0.0):
        raise PIC2DValidationError("elapsed_time_s must be finite and non-negative")

    z_arr = np.asarray(z_hit_m, dtype=np.float64).ravel()
    vr_arr = np.asarray(vr_m_per_s, dtype=np.float64).ravel()
    vt_arr = np.asarray(vt_m_per_s, dtype=np.float64).ravel()
    vz_arr = np.asarray(vz_m_per_s, dtype=np.float64).ravel()
    n_impacts = z_arr.size
    if not (vr_arr.size == n_impacts and vt_arr.size == n_impacts and vz_arr.size == n_impacts):
        raise PIC2DValidationError("z_hit_m, vr_m_per_s, vt_m_per_s, vz_m_per_s must have equal lengths")
    if weight_mult is None:
        w_arr = np.ones(n_impacts, dtype=np.float64)
    else:
        w_arr = np.asarray(weight_mult, dtype=np.float64).ravel()
        if w_arr.size != n_impacts:
            raise PIC2DValidationError("weight_mult must have the same length as z_hit_m")
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise PIC2DValidationError("weight_mult must be finite and non-negative")

    grid = cut_cell.grid
    nz = grid.axial_cells
    z_min = float(grid.geometry.z_min_m)
    dz = float(grid.dz_m)

    col = np.clip(np.floor((z_arr - z_min) / dz).astype(np.int64), 0, nz - 1) if n_impacts else np.zeros(0, dtype=np.int64)
    n_r_eb = cut_cell.wall_normal_r[col] if n_impacts else np.zeros(0, dtype=np.float64)
    n_z_eb = cut_cell.wall_normal_z[col] if n_impacts else np.zeros(0, dtype=np.float64)

    theta_eb_rad = np.asarray(
        incidence_angle_rad_cpu(vr_arr, vt_arr, vz_arr, n_r_eb, n_z_eb), dtype=np.float64
    )
    theta_stair_rad = np.asarray(
        incidence_angle_rad_cpu(vr_arr, vt_arr, vz_arr, staircased_normal_r, staircased_normal_z),
        dtype=np.float64,
    )
    cos_eb = np.cos(theta_eb_rad)
    cos_stair = np.cos(theta_stair_rad)

    energy_ev = np.asarray(
        relativistic_kinetic_energy_ev(vr_arr, vt_arr, vz_arr, mass_kg=mass_kg),
        dtype=np.float64,
    )
    f_eb = np.asarray(yamamura_angular_factor(cos_eb, mat), dtype=np.float64)
    f_stair = np.asarray(yamamura_angular_factor(cos_stair, mat), dtype=np.float64)
    y_eb = np.asarray(
        sputter_yield_m3_per_ion(energy_ev, cos_eb, mat, yield_multiplier=y_mult),
        dtype=np.float64,
    )
    y_stair = np.asarray(
        sputter_yield_m3_per_ion(energy_ev, cos_stair, mat, yield_multiplier=y_mult),
        dtype=np.float64,
    )

    eroded_eb_col = np.zeros(nz, dtype=np.float64)
    eroded_stair_col = np.zeros(nz, dtype=np.float64)
    if n_impacts:
        np.add.at(eroded_eb_col, col, base_weight * w_arr * y_eb)
        np.add.at(eroded_stair_col, col, base_weight * w_arr * y_stair)

    total_eb = float(np.sum(eroded_eb_col))
    total_stair = float(np.sum(eroded_stair_col))
    yield_ratio = (total_eb / total_stair) if total_stair > 0.0 else (1.0 if total_eb == 0.0 else float("inf"))

    theta_eb_deg = np.degrees(theta_eb_rad)
    theta_stair_deg = np.degrees(theta_stair_rad)
    delta_theta_deg = theta_eb_deg - theta_stair_deg
    wall_tilt_deg_col = np.array(
        [degrees(atan2(-float(cut_cell.wall_normal_z[j]), float(cut_cell.wall_normal_r[j]))) for j in range(nz)],
        dtype=np.float64,
    )

    _, _, stair_area_col = _cylindrical_wall_metrics(grid)
    eb_area_col = cut_cell.wall_area_m2.copy()

    result: dict[str, Any] = {
        "material": mat.name,
        "impact_count": int(n_impacts),
        "col_indices": col,
        "energy_ev": energy_ev,
        "theta_eb_deg": theta_eb_deg,
        "theta_stair_deg": theta_stair_deg,
        "delta_theta_deg": delta_theta_deg,
        "mean_theta_eb_deg": float(np.mean(theta_eb_deg)) if n_impacts else 0.0,
        "mean_theta_stair_deg": float(np.mean(theta_stair_deg)) if n_impacts else 0.0,
        "mean_delta_theta_deg": float(np.mean(delta_theta_deg)) if n_impacts else 0.0,
        "max_abs_delta_theta_deg": float(np.max(np.abs(delta_theta_deg))) if n_impacts else 0.0,
        "wall_tilt_deg_per_col": wall_tilt_deg_col,
        "f_angle_eb": f_eb,
        "f_angle_stair": f_stair,
        "yield_eb_m3_per_ion": y_eb,
        "yield_stair_m3_per_ion": y_stair,
        "eroded_vol_eb_m3_per_col": eroded_eb_col,
        "eroded_vol_stair_m3_per_col": eroded_stair_col,
        "total_eroded_vol_eb_m3": total_eb,
        "total_eroded_vol_stair_m3": total_stair,
        "yield_ratio_eb_over_stair": float(yield_ratio),
        "wall_area_eb_m2_per_col": eb_area_col,
        "wall_area_stair_m2_per_col": stair_area_col,
    }

    if elapsed_time_s is not None and elapsed_time_s > 0.0:
        dt_s = float(elapsed_time_s)
        rate_eb_m_s = (eroded_eb_col / eb_area_col) / dt_s
        rate_stair_m_s = (eroded_stair_col / stair_area_col) / dt_s
        peak_eb_m_s = float(np.max(rate_eb_m_s))
        peak_stair_m_s = float(np.max(rate_stair_m_s))
        result.update(
            {
                "elapsed_time_s": dt_s,
                "wall_thickness_m": thickness,
                "erosion_nm_s_eb_per_col": rate_eb_m_s * NM_PER_M,
                "erosion_nm_s_stair_per_col": rate_stair_m_s * NM_PER_M,
                "erosion_mm_khr_eb_per_col": rate_eb_m_s * (MM_PER_M * SECONDS_PER_KHOUR),
                "erosion_mm_khr_stair_per_col": rate_stair_m_s * (MM_PER_M * SECONDS_PER_KHOUR),
                "peak_erosion_mm_khr_eb": peak_eb_m_s * (MM_PER_M * SECONDS_PER_KHOUR),
                "peak_erosion_mm_khr_stair": peak_stair_m_s * (MM_PER_M * SECONDS_PER_KHOUR),
                "lifetime_hr_eb": (
                    (thickness / peak_eb_m_s) / SECONDS_PER_HOUR if peak_eb_m_s > 0.0 else float("inf")
                ),
                "lifetime_hr_stair": (
                    (thickness / peak_stair_m_s) / SECONDS_PER_HOUR if peak_stair_m_s > 0.0 else float("inf")
                ),
            }
        )

    return result


def build_simulation_with_effective_mesh(
    config: Any,
    field: Any,
    *,
    cut_cell: CutCellConfig | None = None,
    stretched_mesh: StretchedMeshConfig | None = None,
    cross_sections: Any | None = None,
    backend: Literal["cpu", "warp-cpu", "warp-cuda"] = "cpu",
    device: str = "cuda:0",
    step_graph: bool = True,
    fast_atomic_append: bool = False,
    particle_sort_interval: int = 0,
    use_cuda_smem_deposit: bool = False,
) -> tuple[Any, EffectiveMeshBundle]:
    """Construct a ``Simulation`` whose ``masks`` and backend use ``build_effective_mesh_masks``.

    This standalone factory enables end-to-end Tier 2.1 / Tier 2.2 runs without
    modifying ``simulation.py``; once merged into ``Simulation.__init__``, that
    constructor replaces ``build_mesh_masks(...)`` directly with
    ``build_effective_mesh_masks(...)``.
    """

    from .simulation import (
        CPUBackend,
        FarFieldChargeWindow,
        PLUME_GATE_MIN_ACCUMULATED_MACRO_PARTICLES_PER_NODE,
        PLUME_GATE_WINDOW_STEPS,
        PeakDebyeWindow,
        Simulation,
        seed_plasma_state,
    )
    from .neutrals import NeutralInventory, NeutralState

    bundle = build_effective_mesh_masks(
        config.grid,
        dielectric=config.dielectric,
        cut_cell=cut_cell,
        stretched_mesh=stretched_mesh,
    )
    sim = Simulation(
        config,
        field,
        cross_sections=cross_sections,
        backend=backend,
        device=device,
        step_graph=step_graph,
        fast_atomic_append=fast_atomic_append,
        particle_sort_interval=particle_sort_interval,
        use_cuda_smem_deposit=use_cuda_smem_deposit,
    )
    if bundle.mode != "standard":
        sim.masks = bundle.masks
        if backend == "cpu":
            sim.backend = CPUBackend(config, bundle.masks, field, cross_sections)
        else:
            from .warp_backend import WarpBackend

            sim.backend = WarpBackend(
                config,
                bundle.masks,
                field,
                cross_sections,
                device=("cpu" if backend == "warp-cpu" else device),
                step_graph=step_graph,
                fast_atomic_append=fast_atomic_append,
                particle_sort_interval=particle_sort_interval,
                use_cuda_smem_deposit=use_cuda_smem_deposit,
            )
        sim.backend.load_state(seed_plasma_state(config, bundle.masks))
        if config.neutral_inventory is not None and sim.neutrals is not None:
            assert config.mcc is not None
            geometry = config.grid.geometry
            sim.neutrals = NeutralInventory(
                config.neutral_inventory,
                ceiling_density_per_m3=config.mcc.neutral_density_per_m3,
                exit_area_m2=pi * geometry.exit_radius_m**2,
                temperature_k=config.mcc.neutral_temperature_k,
                volume_m3=float(
                    bundle.masks.channel_volume_m3
                    if bundle.masks.has_plume
                    else bundle.masks.plasma_volume_m3
                ),
            )
            sim.neutral_state = NeutralState.initial(
                sim.neutrals.initial_density, fast_neutral_sink=sim.ion_mcc_on
            )
            sim.backend.set_neutral_scale(sim.neutrals.scale(sim.neutral_state))
        if config.cathode is not None and config.cathode.current_rule == "continuity":
            sim.backend.set_emission_rate(config.initial_emission_rate_per_step)
        if bundle.masks.has_plume:
            gate = config.plume_boundary_gate
            sim._far_field_window = FarFieldChargeWindow(
                bundle.masks,
                config.macro_weight,
                gate.window_steps if gate is not None else PLUME_GATE_WINDOW_STEPS,
                config.series_interval_steps,
                (
                    gate.min_accumulated_macro_particles_per_node
                    if gate is not None
                    else PLUME_GATE_MIN_ACCUMULATED_MACRO_PARTICLES_PER_NODE
                ),
            )
            sim._far_field_window.reset(sim.backend.far_field_window_sums(), sim.backend.step_index)
        if config.peak_debye_gate is not None and config.peak_debye_gate.windowed:
            gate = config.peak_debye_gate
            sim._peak_debye_window = PeakDebyeWindow(
                bundle.masks,
                config,
                gate.window_steps,
                gate.window_snapshot_steps,
                float(gate.min_macro_particles_at_peak),
                gate.min_accumulated_macro_particle_steps_at_peak,
            )
            sim._peak_debye_window.reset(sim.backend.peak_window_sums(), sim.backend.step_index)
        if sim.spatial_neutrals_on:
            sim._last_neutral_sample = sim.backend.neutral_sample()

    return sim, bundle


__all__ = [
    "EffectiveMeshBundle",
    "EffectiveMeshMode",
    "build_effective_mesh_masks",
    "build_simulation_with_effective_mesh",
    "recompute_sputter_with_cut_cell_normals",
]
