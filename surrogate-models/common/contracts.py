"""Unified tensor contracts shared across all GraPHIC surrogate architectures.

Every method under ``surrogate-models/<method>/`` consumes a ``SurrogateBatch``
and returns a ``SurrogateOutput`` so grid-native operators (U-FNO-2D) and
geometry/dimension-agnostic point operators (Transolver) can be benchmarked
apples-to-apples under identical datasets, losses, and metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor

SurrogateMode = Literal["full_field", "objective_only"]

DEFAULT_INPUT_CHANNELS: tuple[str, ...] = (
    "r_norm",
    "z_norm",
    "dr_norm",
    "dz_norm",
    "sdf",
    "plasma_mask",
    "eps_r",
    "br_t",
    "bz_t",
    "b_mag_t",
    "psi_norm",
)

DEFAULT_TARGET_CHANNELS: tuple[str, ...] = (
    "phi_v",
    "log10_ne",
    "log10_ni",
    "te_ev",
    "v_ir_kms",
    "v_iz_kms",
)

DEFAULT_OBJECTIVE_NAMES: tuple[str, ...] = (
    "thrust_mn",
    "discharge_current_a",
    "isp_s",
    "divergence_deg",
    "peak_erosion_mm_khr",
    "breathing_khz",
)

DEFAULT_GLOBAL_PARAMS: tuple[str, ...] = (
    "v_discharge_v",
    "mass_flow_mg_s",
    "b_peak_mt",
    "nozzle_angle_deg",
    "wall_eps_r",
    "propellant_amu",
)


@dataclass
class SurrogateBatch:
    """Unified input/target container supporting both 2D grids and arbitrary 2D/3D point clouds.

    Grid convention (e.g. 2D-rz or 3D3V modal envelopes):
      * ``grid_inputs``: ``(B, C_in, H, W)``
      * ``plasma_mask``: ``(B, 1, H, W)`` float mask in ``{0, 1}`` (1 inside plasma domain)
      * ``target_fields``: optional ``(B, C_out, H, W)``

    Point-set / unstructured 2D or 3D convention (native for Transolver):
      * ``point_inputs``: ``(B, N, C_in)``
      * ``point_coords``: ``(B, N, D)`` where ``D`` is 2 or 3
      * ``point_mask``: ``(B, N, 1)`` float mask in ``{0, 1}``
      * ``target_points``: optional ``(B, N, C_out)``

    When ``grid_inputs`` is supplied and ``point_inputs`` is ``None``, helper
    ``as_point_tensors()`` flattens the grid into ``(B, H*W, C_in)`` with zero
    resampling so point-based models run seamlessly on structured GraPHIC grids.
    """

    global_params: Tensor
    grid_inputs: Tensor | None = None
    plasma_mask: Tensor | None = None
    target_fields: Tensor | None = None
    target_objectives: Tensor | None = None
    point_inputs: Tensor | None = None
    point_coords: Tensor | None = None
    point_mask: Tensor | None = None
    target_points: Tensor | None = None
    fidelity_id: str = "tier0_2d"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        return int(self.global_params.shape[0])

    @property
    def spatial_shape(self) -> tuple[int, int] | None:
        if self.grid_inputs is None:
            return None
        return (int(self.grid_inputs.shape[-2]), int(self.grid_inputs.shape[-1]))

    def as_point_tensors(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(point_inputs, point_coords, point_mask)`` as ``(B, N, C)``."""
        if self.point_inputs is not None:
            pts = self.point_inputs
            coords = self.point_coords if self.point_coords is not None else pts[..., :2]
            mask = (
                self.point_mask
                if self.point_mask is not None
                else torch.ones((pts.shape[0], pts.shape[1], 1), device=pts.device, dtype=pts.dtype)
            )
            return pts, coords, mask

        if self.grid_inputs is None:
            raise ValueError("SurrogateBatch requires either grid_inputs or point_inputs")

        b, c, h, w = self.grid_inputs.shape
        pts = self.grid_inputs.permute(0, 2, 3, 1).reshape(b, h * w, c)
        # First two channels are r_norm, z_norm by contract
        coords = pts[..., :2]
        if self.plasma_mask is not None:
            mask = self.plasma_mask.permute(0, 2, 3, 1).reshape(b, h * w, 1)
        else:
            mask = torch.ones((b, h * w, 1), device=pts.device, dtype=pts.dtype)
        return pts, coords, mask

    def to(self, device: torch.device | str, non_blocking: bool = False) -> "SurrogateBatch":
        def _mv(t: Tensor | None) -> Tensor | None:
            return None if t is None else t.to(device, non_blocking=non_blocking)

        return SurrogateBatch(
            global_params=self.global_params.to(device, non_blocking=non_blocking),
            grid_inputs=_mv(self.grid_inputs),
            plasma_mask=_mv(self.plasma_mask),
            target_fields=_mv(self.target_fields),
            target_objectives=_mv(self.target_objectives),
            point_inputs=_mv(self.point_inputs),
            point_coords=_mv(self.point_coords),
            point_mask=_mv(self.point_mask),
            target_points=_mv(self.target_points),
            fidelity_id=self.fidelity_id,
            metadata=self.metadata,
        )


@dataclass
class SurrogateOutput:
    """Standardized prediction output across all surrogate backbones."""

    field_mean: Tensor | None = None
    field_logvar: Tensor | None = None
    objective_mean: Tensor | None = None
    objective_logvar: Tensor | None = None
    mode: SurrogateMode = "full_field"
    metadata: dict[str, Any] = field(default_factory=dict)
