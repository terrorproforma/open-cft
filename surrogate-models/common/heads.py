"""Shared conditioning and decoding heads for GraPHIC plasma surrogates.

Includes:
  * ``GlobalParamFiLM``: Operating-point FiLM modulation (V_d, mdot, B0, etc.)
  * ``DualPoolObjectiveHead``: Masked Avg + Max pooling decoder so global
    integrals (thrust, I_d, Isp) and localized spikes (peak ceramic lip
    sputtering, peak cusp T_e) are both captured accurately.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class GlobalParamFiLM(nn.Module):
    """Feature-wise linear modulation from global operating parameters."""

    def __init__(self, param_dim: int, channels: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(param_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, channels * 2),
        )
        # Zero-init final layer so initial conditioning is identity (1 + 0, + 0)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: Tensor, global_params: Tensor) -> Tensor:
        gamma_beta = self.net(global_params)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        if features.ndim == 4:
            # Grid layout (B, C, H, W)
            gamma = gamma.unsqueeze(-1).unsqueeze(-1)
            beta = beta.unsqueeze(-1).unsqueeze(-1)
        elif features.ndim == 3:
            # Point layout (B, N, C)
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        else:
            raise ValueError(f"Expected 3D or 4D feature tensor, got shape {tuple(features.shape)}")
        return features * (1.0 + gamma) + beta


class DualPoolObjectiveHead(nn.Module):
    """Masked Avg + Max pooling head for integral & localized-spike thruster objectives.

    Supports both grid features ``(B, C, H, W)`` and point features ``(B, N, C)``.
    Emits ``(objective_mean, objective_logvar)`` of shape ``(B, num_objectives)``.
    """

    def __init__(
        self,
        latent_channels: int,
        global_param_dim: int,
        num_objectives: int,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_objectives = int(num_objectives)
        in_dim = latent_channels * 2 + global_param_dim
        layers: list[nn.Module] = [
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend([
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_objectives * 2),
        ])
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        latent: Tensor,
        global_params: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if latent.ndim == 4:
            # (B, C, H, W) -> (B, N, C)
            b, c, h, w = latent.shape
            seq = latent.permute(0, 2, 3, 1).reshape(b, h * w, c)
            if mask is not None:
                m = mask.permute(0, 2, 3, 1).reshape(b, h * w, 1)
            else:
                m = None
        elif latent.ndim == 3:
            seq = latent
            m = mask
        else:
            raise ValueError(f"Expected 3D or 4D latent tensor, got shape {tuple(latent.shape)}")

        if m is not None:
            m_f = (m > 0.5).to(seq.dtype)
            denom = m_f.sum(dim=1).clamp_min(1.0)
            avg_pool = (seq * m_f).sum(dim=1) / denom
            neg_inf = torch.full_like(seq, -1.0e4)
            max_pool = torch.where(m > 0.5, seq, neg_inf).max(dim=1).values
            # Guard all-zero masks cleanly
            has_any = (m_f.sum(dim=1) > 0.0)
            max_pool = torch.where(has_any, max_pool, avg_pool)
        else:
            avg_pool = seq.mean(dim=1)
            max_pool = seq.max(dim=1).values

        fused = torch.cat([avg_pool, max_pool, global_params], dim=-1)
        out = self.mlp(fused)
        mean, logvar = out.chunk(2, dim=-1)
        logvar = logvar.clamp(-8.0, 4.0)
        return mean, logvar
