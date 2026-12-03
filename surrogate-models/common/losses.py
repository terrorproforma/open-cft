"""Plasma-aware multi-task and lightweight PINO loss functions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .contracts import SurrogateBatch, SurrogateOutput


@dataclass(frozen=True)
class PlasmaLossConfig:
    field_weight: float = 1.0
    objective_weight: float = 1.0
    nll_weight: float = 0.05
    sheath_weight: float = 1.5
    quasineutral_weight: float = 0.05
    log_ne_idx: int = 1
    log_ni_idx: int = 2
    sdf_channel_idx: int = 4
    sheath_sdf_threshold: float = 0.12


class PlasmaSurrogateLoss(nn.Module):
    """Combined masked field loss + sheath emphasis + objective loss + plasma PINO terms."""

    def __init__(self, config: PlasmaLossConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or PlasmaLossConfig()

    def forward(self, pred: SurrogateOutput, batch: SurrogateBatch) -> tuple[Tensor, dict[str, float]]:
        total = torch.zeros((), device=batch.global_params.device, dtype=torch.float32)
        metrics: dict[str, float] = {}

        # 1. Field reconstruction + sheath weighting + heteroscedastic NLL
        if pred.field_mean is not None:
            if pred.field_mean.ndim == 4 and batch.target_fields is not None:
                target = batch.target_fields
                mask = (
                    batch.plasma_mask
                    if batch.plasma_mask is not None
                    else torch.ones_like(target[:, :1])
                )
                sdf = (
                    batch.grid_inputs[:, self.cfg.sdf_channel_idx : self.cfg.sdf_channel_idx + 1]
                    if batch.grid_inputs is not None and batch.grid_inputs.shape[1] > self.cfg.sdf_channel_idx
                    else None
                )
                channel_dim = 1
            elif pred.field_mean.ndim == 3:
                if batch.target_points is not None:
                    target = batch.target_points
                elif batch.target_fields is not None:
                    b, c, h, w = batch.target_fields.shape
                    target = batch.target_fields.permute(0, 2, 3, 1).reshape(b, h * w, c)
                else:
                    target = None
                pts, _, mask = batch.as_point_tensors()
                sdf = (
                    pts[..., self.cfg.sdf_channel_idx : self.cfg.sdf_channel_idx + 1]
                    if pts.shape[-1] > self.cfg.sdf_channel_idx
                    else None
                )
                channel_dim = -1
            else:
                target = None
                mask = None
                sdf = None
                channel_dim = 1

            if target is not None and mask is not None:
                weights = mask.to(pred.field_mean.dtype)
                if sdf is not None and self.cfg.sheath_weight > 1.0:
                    in_sheath = (sdf.abs() < self.cfg.sheath_sdf_threshold).to(weights.dtype)
                    weights = weights * (1.0 + (self.cfg.sheath_weight - 1.0) * in_sheath)

                denom = (weights.sum() * target.shape[channel_dim]).clamp_min(1.0)
                sq_err = (pred.field_mean - target) ** 2
                field_mse = (sq_err * weights).sum() / denom
                total = total + self.cfg.field_weight * field_mse
                metrics["field_mse"] = float(field_mse.detach())

                if pred.field_logvar is not None and self.cfg.nll_weight > 0.0:
                    lv = pred.field_logvar.clamp(-8.0, 4.0)
                    nll = 0.5 * (sq_err * torch.exp(-lv) + lv)
                    field_nll = (nll * weights).sum() / denom
                    total = total + self.cfg.nll_weight * field_nll
                    metrics["field_nll"] = float(field_nll.detach())

                # Lightweight PINO term: bulk quasi-neutrality (log10_ne ~= log10_ni away from walls)
                if (
                    self.cfg.quasineutral_weight > 0.0
                    and target.shape[channel_dim] > max(self.cfg.log_ne_idx, self.cfg.log_ni_idx)
                ):
                    bulk_mask = mask.to(pred.field_mean.dtype)
                    if sdf is not None:
                        bulk_mask = bulk_mask * (sdf.abs() >= self.cfg.sheath_sdf_threshold).to(bulk_mask.dtype)
                    if channel_dim == 1:
                        ne_p = pred.field_mean[:, self.cfg.log_ne_idx : self.cfg.log_ne_idx + 1]
                        ni_p = pred.field_mean[:, self.cfg.log_ni_idx : self.cfg.log_ni_idx + 1]
                    else:
                        ne_p = pred.field_mean[..., self.cfg.log_ne_idx : self.cfg.log_ne_idx + 1]
                        ni_p = pred.field_mean[..., self.cfg.log_ni_idx : self.cfg.log_ni_idx + 1]
                    qn = (((ne_p - ni_p) ** 2) * bulk_mask).sum() / bulk_mask.sum().clamp_min(1.0)
                    total = total + self.cfg.quasineutral_weight * qn
                    metrics["pino_quasineutral"] = float(qn.detach())

        # 2. Scalar thruster MDO objectives (thrust, current, Isp, divergence, peak erosion, breathing)
        if pred.objective_mean is not None and batch.target_objectives is not None:
            obj_loss = F.smooth_l1_loss(pred.objective_mean, batch.target_objectives)
            total = total + self.cfg.objective_weight * obj_loss
            metrics["objective_loss"] = float(obj_loss.detach())

            if pred.objective_logvar is not None and self.cfg.nll_weight > 0.0:
                lv = pred.objective_logvar.clamp(-8.0, 4.0)
                sq = (pred.objective_mean - batch.target_objectives) ** 2
                obj_nll = 0.5 * (sq * torch.exp(-lv) + lv).mean()
                total = total + self.cfg.nll_weight * obj_nll
                metrics["objective_nll"] = float(obj_nll.detach())

        metrics["total_loss"] = float(total.detach())
        return total, metrics
