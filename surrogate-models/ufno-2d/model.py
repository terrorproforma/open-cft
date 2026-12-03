"""U-FNO-2D plasma surrogate: local multi-scale U-Net + global 2D Fourier bottleneck.

Strengths for GraPHIC plasma simulations:
  * Local convolutional encoder/decoder resolves millimeter-scale Debye sheaths,
    ceramic exit-lip sputtering gradients, and dielectric boundaries.
  * FP32-safe 2D spectral Fourier bottleneck captures global elliptic Poisson
    coupling and magnetic-cusp electron confinement across the entire domain.
  * Shared ``GlobalParamFiLM`` and ``DualPoolObjectiveHead`` ensure apples-to-apples
    comparison against ``transolver`` under identical contracts and losses.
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

# Allow direct import via importlib.util.spec_from_file_location from registry.py
_SURROGATE_ROOT = Path(__file__).resolve().parent.parent
if str(_SURROGATE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SURROGATE_ROOT))

from common.contracts import SurrogateBatch, SurrogateMode, SurrogateOutput  # noqa: E402
from common.heads import DualPoolObjectiveHead, GlobalParamFiLM  # noqa: E402


def _group_count(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


@dataclass
class UFNO2DConfig:
    input_channels: int = 11
    output_channels: int = 6
    global_param_dim: int = 6
    num_objectives: int = 6
    base_channels: int = 32
    depth: int = 3
    spectral_blocks: int = 2
    modes_h: int = 12
    modes_w: int = 12
    objective_hidden_dim: int = 128
    dropout: float = 0.0


class SpectralConv2d(nn.Module):
    """FP32-safe 2D Fourier spectral convolution with real-stored complex weights.

    Under ``bfloat16`` / ``float16`` autocast, cuFFT rejects half-precision non-power-of-two
    sizes or loses dynamic range; executing the FFT transform in ``float32`` preserves
    exact spectral stability while keeping convolution layers in fast mixed precision.
    """

    def __init__(self, in_channels: int, out_channels: int, modes_h: int, modes_w: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes_h = int(modes_h)
        self.modes_w = int(modes_w)
        scale = 1.0 / math.sqrt(max(in_channels * out_channels, 1))
        # Two vertical quadrants (positive & negative k_h) x (real, imag)
        self.weight_pos = nn.Parameter(
            scale * torch.randn(2, in_channels, out_channels, self.modes_h, self.modes_w)
        )
        self.weight_neg = nn.Parameter(
            scale * torch.randn(2, in_channels, out_channels, self.modes_h, self.modes_w)
        )

    @staticmethod
    def _complex_mul(x: Tensor, w: Tensor) -> Tensor:
        # x: (B, C_in, mh, mw) complex64, w: (2, C_in, C_out, mh, mw) float32
        wc = torch.complex(w[0].float(), w[1].float())
        return torch.einsum("bihw,iohw->bohw", x, wc)

    def forward(self, x: Tensor) -> Tensor:
        orig_dtype = x.dtype
        b, _, h, w = x.shape
        x_fp32 = x.float()
        x_ft = torch.fft.rfft2(x_fp32, norm="ortho")

        mh = min(self.modes_h, h // 2)
        mw = min(self.modes_w, x_ft.shape[-1])
        out_ft = torch.zeros(
            (b, self.out_channels, h, x_ft.shape[-1]),
            device=x.device,
            dtype=torch.complex64,
        )
        if mh > 0 and mw > 0:
            out_ft[:, :, :mh, :mw] = self._complex_mul(
                x_ft[:, :, :mh, :mw],
                self.weight_pos[:, :, :, :mh, :mw],
            )
            out_ft[:, :, -mh:, :mw] = self._complex_mul(
                x_ft[:, :, -mh:, :mw],
                self.weight_neg[:, :, :, :mh, :mw],
            )

        out = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")
        return out.to(orig_dtype)


class ConvStage2d(nn.Module):
    """Residual 2D convolutional block with GroupNorm, GELU, and global-parameter FiLM."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        global_param_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.film = GlobalParamFiLM(global_param_dim, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: Tensor, global_params: Tensor) -> Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.film(h, global_params)
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class SpectralResidualBlock2d(nn.Module):
    """Parallel global Fourier + local pointwise residual block at the U-Net bottleneck."""

    def __init__(
        self,
        channels: int,
        global_param_dim: int,
        modes_h: int,
        modes_w: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(channels, channels, modes_h=modes_h, modes_w=modes_w)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1)
        self.local_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.film = GlobalParamFiLM(global_param_dim, channels)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor, global_params: Tensor) -> Tensor:
        y = self.spectral(x) + self.pointwise(x) + self.local_conv(x)
        y = self.film(self.norm(y), global_params)
        y = self.drop(F.gelu(y))
        return x + y


class UFNO2DSurrogate(nn.Module):
    """Multi-scale 2D U-FNO plasma field + thruster objective surrogate."""

    def __init__(self, cfg: UFNO2DConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c0 = cfg.base_channels
        self.stem = nn.Conv2d(cfg.input_channels, c0, kernel_size=3, padding=1)

        # Encoder pyramid: depth levels
        enc_channels: list[int] = []
        self.enc_stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        in_c = c0
        for level in range(cfg.depth):
            out_c = c0 * (2 ** min(level, 2))
            self.enc_stages.append(
                ConvStage2d(in_c, out_c, cfg.global_param_dim, dropout=cfg.dropout)
            )
            enc_channels.append(out_c)
            if level < cfg.depth - 1:
                self.downs.append(
                    nn.Conv2d(out_c, out_c, kernel_size=3, stride=2, padding=1)
                )
            in_c = out_c

        bottleneck_c = enc_channels[-1]
        self.bottleneck = nn.ModuleList(
            [
                SpectralResidualBlock2d(
                    bottleneck_c,
                    cfg.global_param_dim,
                    modes_h=cfg.modes_h,
                    modes_w=cfg.modes_w,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.spectral_blocks)
            ]
        )

        # Objective head reads global bottleneck latent (+ mask) so objective_only skips decode
        self.objective_head = DualPoolObjectiveHead(
            latent_channels=bottleneck_c,
            global_param_dim=cfg.global_param_dim,
            num_objectives=cfg.num_objectives,
            hidden_dim=cfg.objective_hidden_dim,
            dropout=cfg.dropout,
        )

        # Decoder pyramid
        self.dec_stages = nn.ModuleList()
        cur_c = bottleneck_c
        for level in range(cfg.depth - 2, -1, -1):
            skip_c = enc_channels[level]
            self.dec_stages.append(
                ConvStage2d(cur_c + skip_c, skip_c, cfg.global_param_dim, dropout=cfg.dropout)
            )
            cur_c = skip_c

        self.field_head = nn.Sequential(
            nn.Conv2d(cur_c, cur_c, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(cur_c, cfg.output_channels * 2, kernel_size=1),
        )

    def forward(
        self,
        batch: SurrogateBatch,
        mode: SurrogateMode = "full_field",
    ) -> SurrogateOutput:
        if batch.grid_inputs is None:
            raise ValueError(
                "UFNO2DSurrogate requires grid_inputs (B, C_in, H, W). "
                "For unstructured 3D point clouds, use the 'transolver' method."
            )

        x = self.stem(batch.grid_inputs)
        skips: list[Tensor] = []
        for idx, stage in enumerate(self.enc_stages):
            x = stage(x, batch.global_params)
            if idx < len(self.downs):
                skips.append(x)
                x = self.downs[idx](x)

        for block in self.bottleneck:
            x = block(x, batch.global_params)

        bot_mask: Tensor | None = None
        if batch.plasma_mask is not None:
            bot_mask = F.interpolate(
                batch.plasma_mask.to(x.dtype),
                size=x.shape[-2:],
                mode="nearest",
            )
        obj_mean, obj_logvar = self.objective_head(x, batch.global_params, mask=bot_mask)

        if mode == "objective_only":
            return SurrogateOutput(
                field_mean=None,
                field_logvar=None,
                objective_mean=obj_mean,
                objective_logvar=obj_logvar,
                mode=mode,
                metadata={"method": "ufno-2d"},
            )

        for dec_stage, skip in zip(self.dec_stages, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = dec_stage(x, batch.global_params)

        raw_field = self.field_head(x)
        field_mean, field_logvar = raw_field.chunk(2, dim=1)
        field_logvar = field_logvar.clamp(-8.0, 4.0)

        return SurrogateOutput(
            field_mean=field_mean,
            field_logvar=field_logvar,
            objective_mean=obj_mean,
            objective_logvar=obj_logvar,
            mode=mode,
            metadata={"method": "ufno-2d"},
        )


def build_model(
    input_channels: int = 11,
    output_channels: int = 6,
    global_param_dim: int = 6,
    num_objectives: int = 6,
    **kwargs: Any,
) -> UFNO2DSurrogate:
    """Standard registry factory for ``surrogate-models/ufno-2d``."""
    cfg = UFNO2DConfig(
        input_channels=input_channels,
        output_channels=output_channels,
        global_param_dim=global_param_dim,
        num_objectives=num_objectives,
        **kwargs,
    )
    return UFNO2DSurrogate(cfg)
