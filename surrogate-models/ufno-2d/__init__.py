"""U-FNO-2D plasma surrogate architecture (local U-Net + FP32-safe 2D Fourier bottleneck)."""

from .model import (
    ConvStage2d,
    SpectralConv2d,
    SpectralResidualBlock2d,
    UFNO2DConfig,
    UFNO2DSurrogate,
    build_model,
)

__all__ = [
    "ConvStage2d",
    "SpectralConv2d",
    "SpectralResidualBlock2d",
    "UFNO2DConfig",
    "UFNO2DSurrogate",
    "build_model",
]
