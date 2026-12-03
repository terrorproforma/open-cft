"""Transolver physics-attention surrogate for 2D grids and arbitrary 3D point clouds.

Implements Physics-Attention (Wu et al., ICML 2024 / Transolver++):
  1. Projects N mesh cells or arbitrary 2D/3D points into G learned physics
     slices via temperature-sharpened soft assignment (O(N * G)).
  2. Performs multi-head self-attention across the G latent physics states
     (O(G^2), independent of mesh size N) so global elliptic Poisson coupling,
     magnetic cusps, and wall sheaths exchange information in a single hop.
  3. Deslices updated physics states back to every physical coordinate (O(N * G)).

Dimension-agnostic by construction:
  * On 2D-(r,z) GraPHIC grid batches, flattens via ``batch.as_point_tensors()``
    and reshapes predictions back to ``(B, C_out, H, W)`` for apples-to-apples
    head-to-head comparison against ``ufno-2d``.
  * On full 3D point clouds / unstructured meshes (``point_inputs`` +
    ``point_coords`` with ``coord_dim=3``), operates natively with zero voxelization.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_SURROGATE_ROOT = Path(__file__).resolve().parent.parent
if str(_SURROGATE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SURROGATE_ROOT))

from common.contracts import SurrogateBatch, SurrogateMode, SurrogateOutput  # noqa: E402
from common.heads import DualPoolObjectiveHead, GlobalParamFiLM  # noqa: E402


@dataclass
class TransolverConfig:
    input_channels: int = 11
    output_channels: int = 6
    global_param_dim: int = 6
    num_objectives: int = 6
    coord_dim: int = 2
    hidden_dim: int = 96
    num_layers: int = 4
    num_heads: int = 4
    num_slices: int = 32
    mlp_ratio: float = 2.0
    fourier_freqs: int = 6
    objective_hidden_dim: int = 128
    dropout: float = 0.0


class FourierCoordEncoding(nn.Module):
    """Multi-scale sinusoidal coordinate encoder supporting arbitrary 2D or 3D coordinates."""

    def __init__(self, coord_dim: int, out_dim: int, num_freqs: int = 6) -> None:
        super().__init__()
        self.coord_dim = int(coord_dim)
        self.num_freqs = int(num_freqs)
        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        raw_dim = coord_dim * (1 + 2 * num_freqs)
        self.proj = nn.Sequential(
            nn.Linear(raw_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, coords: Tensor) -> Tensor:
        # coords: (B, N, D)
        if coords.shape[-1] != self.coord_dim:
            raise ValueError(
                f"Expected point_coords with last dim {self.coord_dim}, got {coords.shape[-1]}"
            )
        scaled = coords.unsqueeze(-1) * self.freqs.to(coords.dtype)  # (B, N, D, F)
        b, n, d, f = scaled.shape
        sin_f = torch.sin(scaled).reshape(b, n, d * f)
        cos_f = torch.cos(scaled).reshape(b, n, d * f)
        enc = torch.cat([coords, sin_f, cos_f], dim=-1)
        return self.proj(enc)


class PhysicsAttention(nn.Module):
    """Linear-complexity O(N * G) Physics-Attention with learnable slice temperature."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        num_slices: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.num_slices = int(num_slices)
        self.dropout = float(dropout)

        self.in_proj_x = nn.Linear(dim, dim)
        self.in_proj_fx = nn.Linear(dim, dim)
        self.slice_proj = nn.Linear(self.head_dim, self.num_slices)
        # Learnable per-head temperature (Transolver++ sharpness adaptation for thin sheaths)
        self.log_temp = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

        self.qkv = nn.Linear(self.head_dim, self.head_dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.out_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, N, C)
        b, n, c = x.shape
        h = self.num_heads
        d = self.head_dim

        # 1. Project spatial tokens into per-head representations
        x_mid = self.in_proj_x(x).view(b, n, h, d).transpose(1, 2)  # (B, H, N, D)
        fx_mid = self.in_proj_fx(x).view(b, n, h, d).transpose(1, 2)  # (B, H, N, D)

        # 2. Compute soft assignment weights to G physics slices
        temp = self.log_temp.exp().clamp(0.25, 4.0)
        slice_logits = self.slice_proj(x_mid) / temp  # (B, H, N, G)
        slice_weights = F.softmax(slice_logits, dim=-1)  # (B, H, N, G)

        # 3. Aggregate physical tokens into G slice states: O(N * G * D)
        slice_norm = slice_weights.sum(dim=2).clamp_min(1.0e-5)  # (B, H, G)
        slice_tokens = torch.einsum("bhng,bhnd->bhgd", slice_weights, fx_mid)
        slice_tokens = slice_tokens / slice_norm.unsqueeze(-1)  # (B, H, G, D)

        # 4. Self-attention across the G latent physics states: O(G^2 * D)
        q, k, v = self.qkv(slice_tokens).chunk(3, dim=-1)
        out_slices = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
        )  # (B, H, G, D)

        # 5. Deslice back to all N physical points: O(N * G * D)
        out_points = torch.einsum("bhng,bhgd->bhnd", slice_weights, out_slices)
        out_points = out_points.transpose(1, 2).contiguous().view(b, n, c)
        return self.out_drop(self.out_proj(out_points))


class TransolverBlock(nn.Module):
    """Pre-LN Physics-Attention + Global-Parameter FiLM + Feed-Forward MLP block."""

    def __init__(
        self,
        dim: int,
        global_param_dim: int,
        num_heads: int = 4,
        num_slices: int = 32,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = PhysicsAttention(
            dim=dim,
            num_heads=num_heads,
            num_slices=num_slices,
            dropout=dropout,
        )
        self.film = GlobalParamFiLM(global_param_dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(self, x: Tensor, global_params: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = self.film(x, global_params)
        x = x + self.mlp(self.norm2(x))
        return x


class TransolverSurrogate(nn.Module):
    """Dimension-agnostic Transolver plasma field + thruster objective surrogate."""

    def __init__(self, cfg: TransolverConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Sequential(
            nn.Linear(cfg.input_channels, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        self.coord_enc = FourierCoordEncoding(
            coord_dim=cfg.coord_dim,
            out_dim=cfg.hidden_dim,
            num_freqs=cfg.fourier_freqs,
        )
        self.init_film = GlobalParamFiLM(cfg.global_param_dim, cfg.hidden_dim)

        self.blocks = nn.ModuleList(
            [
                TransolverBlock(
                    dim=cfg.hidden_dim,
                    global_param_dim=cfg.global_param_dim,
                    num_heads=cfg.num_heads,
                    num_slices=cfg.num_slices,
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.hidden_dim)

        self.objective_head = DualPoolObjectiveHead(
            latent_channels=cfg.hidden_dim,
            global_param_dim=cfg.global_param_dim,
            num_objectives=cfg.num_objectives,
            hidden_dim=cfg.objective_hidden_dim,
            dropout=cfg.dropout,
        )

        self.field_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.output_channels * 2),
        )

    def forward(
        self,
        batch: SurrogateBatch,
        mode: SurrogateMode = "full_field",
    ) -> SurrogateOutput:
        pts, coords, mask = batch.as_point_tensors()
        x = self.input_proj(pts) + self.coord_enc(coords)
        x = self.init_film(x, batch.global_params)

        for block in self.blocks:
            x = block(x, batch.global_params)
        x = self.final_norm(x)

        obj_mean, obj_logvar = self.objective_head(x, batch.global_params, mask=mask)

        if mode == "objective_only":
            return SurrogateOutput(
                field_mean=None,
                field_logvar=None,
                objective_mean=obj_mean,
                objective_logvar=obj_logvar,
                mode=mode,
                metadata={"method": "transolver", "coord_dim": self.cfg.coord_dim},
            )

        raw_field = self.field_head(x)  # (B, N, 2 * C_out)
        field_mean, field_logvar = raw_field.chunk(2, dim=-1)
        field_logvar = field_logvar.clamp(-8.0, 4.0)

        # Preserve grid layout (B, C_out, H, W) when input came from a structured grid
        if batch.grid_inputs is not None and batch.point_inputs is None:
            b, _, h, w = batch.grid_inputs.shape
            c_out = self.cfg.output_channels
            field_mean = field_mean.view(b, h, w, c_out).permute(0, 3, 1, 2).contiguous()
            field_logvar = field_logvar.view(b, h, w, c_out).permute(0, 3, 1, 2).contiguous()

        return SurrogateOutput(
            field_mean=field_mean,
            field_logvar=field_logvar,
            objective_mean=obj_mean,
            objective_logvar=obj_logvar,
            mode=mode,
            metadata={"method": "transolver", "coord_dim": self.cfg.coord_dim},
        )


def build_model(
    input_channels: int = 11,
    output_channels: int = 6,
    global_param_dim: int = 6,
    num_objectives: int = 6,
    **kwargs: Any,
) -> TransolverSurrogate:
    """Standard registry factory for ``surrogate-models/transolver``."""
    cfg = TransolverConfig(
        input_channels=input_channels,
        output_channels=output_channels,
        global_param_dim=global_param_dim,
        num_objectives=num_objectives,
        **kwargs,
    )
    return TransolverSurrogate(cfg)
