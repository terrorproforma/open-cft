"""Apples-to-apples training and evaluation shootout harness across surrogate methods."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .contracts import DEFAULT_OBJECTIVE_NAMES, DEFAULT_TARGET_CHANNELS
from .dataset import NormalizationStats, collate_surrogate_batch
from .losses import PlasmaLossConfig, PlasmaSurrogateLoss
from .registry import build_method


@dataclass
class ShootoutResult:
    method: str
    device: str
    param_count: int
    epochs: int
    train_wall_s: float
    infer_ms_per_sample: float
    peak_vram_mb: float
    val_field_rmse: float
    val_sheath_rmse: float
    val_objective_mae: float
    val_quasineutral_rmse: float
    per_channel_rmse: dict[str, float]
    per_objective_mae: dict[str, float]
    final_train_loss: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _to_grid_pred(field_mean: torch.Tensor, target_fields: torch.Tensor) -> torch.Tensor:
    if field_mean.ndim == 4:
        return field_mean
    b, c, h, w = target_fields.shape
    return field_mean.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()


def train_and_evaluate_method(
    method_name: str,
    train_dataset: Dataset,
    val_dataset: Dataset,
    stats: NormalizationStats,
    *,
    device: str = "cuda",
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    weight_decay: float = 1.0e-4,
    model_kwargs: dict[str, Any] | None = None,
    loss_config: PlasmaLossConfig | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[nn.Module, ShootoutResult]:
    """Train one surrogate method and compute standardized held-out physical metrics."""
    torch.manual_seed(seed)
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(dev)

    sample0 = train_dataset[0]
    c_in = int(sample0["grid_inputs"].shape[0])
    c_out = int(sample0["target_fields"].shape[0])
    p_dim = int(sample0["global_params"].shape[0])
    o_dim = int(sample0["target_objectives"].shape[0])

    kwargs = dict(
        input_channels=c_in,
        output_channels=c_out,
        global_param_dim=p_dim,
        num_objectives=o_dim,
    )
    if model_kwargs:
        kwargs.update(model_kwargs)

    model = build_method(method_name, **kwargs).to(dev)
    criterion = PlasmaSurrogateLoss(loss_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_surrogate_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_surrogate_batch,
    )

    amp_enabled = use_cuda and torch.cuda.is_bf16_supported()
    t0 = time.perf_counter()
    last_loss = 0.0
    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            batch = batch.to(dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(batch, mode="full_field")
                loss, _ = criterion(out, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.detach())
            n_batches += 1
        scheduler.step()
        last_loss = ep_loss / max(n_batches, 1)
        if verbose and ((ep + 1) % max(epochs // 5, 1) == 0 or ep == epochs - 1):
            print(f"  [{method_name}] epoch {ep+1:3d}/{epochs} | train_loss={last_loss:.4f}", flush=True)

    if use_cuda:
        torch.cuda.synchronize(dev)
    train_wall_s = time.perf_counter() - t0

    # Held-out evaluation in physical units
    model.eval()
    t_std = stats.target_std.to(dev)[None, :, None, None]
    t_mean = stats.target_mean.to(dev)[None, :, None, None]
    o_std = stats.obj_std.to(dev)[None, :]
    o_mean = stats.obj_mean.to(dev)[None, :]

    sq_err_norm_sum = 0.0
    mask_count = 0.0
    sheath_sq_sum = 0.0
    sheath_count = 0.0
    qn_sq_sum = 0.0
    bulk_count = 0.0
    ch_sq_phys = torch.zeros(c_out, device=dev)
    obj_abs_phys = torch.zeros(o_dim, device=dev)
    obj_abs_norm = 0.0
    n_val_samples = 0

    # Warmup + timed inference latency
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                _ = model(batch, mode="full_field")
            break
        if use_cuda:
            torch.cuda.synchronize(dev)
        t_inf0 = time.perf_counter()
        for batch in val_loader:
            batch = batch.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(batch, mode="full_field")
            assert out.field_mean is not None and batch.target_fields is not None
            pred_norm = _to_grid_pred(out.field_mean.float(), batch.target_fields.float())
            targ_norm = batch.target_fields.float()
            mask = batch.plasma_mask.float() if batch.plasma_mask is not None else torch.ones_like(targ_norm[:, :1])

            diff_norm = pred_norm - targ_norm
            sq_err_norm_sum += float(((diff_norm ** 2) * mask).sum())
            mask_count += float(mask.sum() * c_out)

            # Sheath region (|sdf| < 0.12 in unnormalized space -> recompute from raw input)
            if batch.grid_inputs is not None and batch.grid_inputs.shape[1] > 4:
                sdf_raw = (
                    batch.grid_inputs[:, 4:5] * stats.input_std[4].to(dev)
                    + stats.input_mean[4].to(dev)
                )
                in_sheath = mask * (sdf_raw.abs() < 0.12).float()
                sheath_sq_sum += float(((diff_norm ** 2) * in_sheath).sum())
                sheath_count += float(in_sheath.sum() * c_out)
                in_bulk = mask * (sdf_raw.abs() >= 0.12).float()
            else:
                in_bulk = mask

            pred_phys = pred_norm * t_std + t_mean
            targ_phys = targ_norm * t_std + t_mean
            ch_sq_phys += (((pred_phys - targ_phys) ** 2) * mask).sum(dim=(0, 2, 3))

            if c_out > 2:
                qn_diff = pred_phys[:, 1:2] - pred_phys[:, 2:3]
                qn_sq_sum += float(((qn_diff ** 2) * in_bulk).sum())
                bulk_count += float(in_bulk.sum())

            if out.objective_mean is not None and batch.target_objectives is not None:
                o_pred_norm = out.objective_mean.float()
                o_targ_norm = batch.target_objectives.float()
                obj_abs_norm += float((o_pred_norm - o_targ_norm).abs().mean(dim=-1).sum())
                o_pred_phys = o_pred_norm * o_std + o_mean
                o_targ_phys = o_targ_norm * o_std + o_mean
                obj_abs_phys += (o_pred_phys - o_targ_phys).abs().sum(dim=0)

            n_val_samples += batch.batch_size

        if use_cuda:
            torch.cuda.synchronize(dev)
        infer_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(n_val_samples, 1)

    peak_vram_mb = (torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if use_cuda else 0.0
    per_cell_mask = max(mask_count / max(c_out, 1), 1.0)
    ch_names = DEFAULT_TARGET_CHANNELS[:c_out]
    obj_names = DEFAULT_OBJECTIVE_NAMES[:o_dim]

    result = ShootoutResult(
        method=method_name,
        device=str(dev),
        param_count=_count_params(model),
        epochs=epochs,
        train_wall_s=round(train_wall_s, 3),
        infer_ms_per_sample=round(infer_ms, 3),
        peak_vram_mb=round(peak_vram_mb, 1),
        val_field_rmse=round((sq_err_norm_sum / max(mask_count, 1.0)) ** 0.5, 5),
        val_sheath_rmse=round((sheath_sq_sum / max(sheath_count, 1.0)) ** 0.5, 5),
        val_objective_mae=round(obj_abs_norm / max(n_val_samples, 1), 5),
        val_quasineutral_rmse=round((qn_sq_sum / max(bulk_count, 1.0)) ** 0.5, 5),
        per_channel_rmse={
            ch_names[i]: round(float((ch_sq_phys[i] / per_cell_mask).sqrt()), 4)
            for i in range(len(ch_names))
        },
        per_objective_mae={
            obj_names[i]: round(float(obj_abs_phys[i] / max(n_val_samples, 1)), 4)
            for i in range(len(obj_names))
        },
        final_train_loss=round(last_loss, 5),
    )
    return model, result


def format_shootout_markdown(results: Sequence[ShootoutResult]) -> str:
    """Render a crisp GitHub-Markdown comparison table across benchmarked methods."""
    lines = [
        "| Method | Params | Train (s) | Infer (ms/sample) | Peak VRAM (MB) | Val Field RMSE (norm) | Val Sheath RMSE | Val Obj MAE (norm) | Bulk QN RMSE (dec) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.method}` | {r.param_count:,} | {r.train_wall_s:.2f} | {r.infer_ms_per_sample:.3f} | "
            f"{r.peak_vram_mb:.1f} | **{r.val_field_rmse:.4f}** | **{r.val_sheath_rmse:.4f}** | "
            f"**{r.val_objective_mae:.4f}** | {r.val_quasineutral_rmse:.4f} |"
        )
    return "\n".join(lines)
