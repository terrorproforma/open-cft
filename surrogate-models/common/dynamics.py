"""Macro-step dynamic rollout wrappers, datasets, and rollout stability benchmarks.

Turns any registered spatial surrogate backbone (``ufno-2d``, ``transolver``, etc.)
into a macro-step temporal plasma dynamics operator:

    state(t + dt_macro) = state(t) + f_theta(static_geom_B, state(t), state(t) - state(t - dt), u(t))

Passing the two-step finite difference ``state(t) - state(t - dt)`` makes second-order
oscillatory plasma dynamics (breathing modes, traveling ionization waves, rotating
E x B spokes) Markovian so models can distinguish rising vs. falling phases accurately.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from .contracts import SurrogateBatch, SurrogateOutput
from .registry import build_method


DYNAMIC_OBS_NAMES: tuple[str, ...] = (
    "thrust_mn",
    "discharge_current_a",
    "isp_s",
    "peak_erosion_rate",
)


@dataclass
class DynamicNormStats:
    static_mean: Tensor
    static_std: Tensor
    state_mean: Tensor
    state_std: Tensor
    control_mean: Tensor
    control_std: Tensor
    obs_mean: Tensor
    obs_std: Tensor


def fit_dynamic_normalization(samples: Sequence[dict[str, Tensor]]) -> DynamicNormStats:
    """Fit masked normalization strictly on training trajectories."""
    statics = torch.stack([s["static_grid"] for s in samples], dim=0)  # (N, Cs, H, W)
    states = torch.stack([s["state_seq"] for s in samples], dim=0)     # (N, T, Cy, H, W)
    masks = torch.stack([s["plasma_mask"] for s in samples], dim=0)    # (N, 1, H, W)
    ctrls = torch.stack([s["control_seq"] for s in samples], dim=0)    # (N, T, U)
    obs = torch.stack([s["obs_seq"] for s in samples], dim=0)          # (N, T, O)

    s_mean = statics.mean(dim=(0, 2, 3))
    s_std = statics.std(dim=(0, 2, 3)).clamp_min(1.0e-5)

    m5 = masks.unsqueeze(1)  # (N, 1, 1, H, W)
    m_sum = (m5.sum() * states.shape[1]).clamp_min(1.0)
    y_mean = (states * m5).sum(dim=(0, 1, 3, 4)) / m_sum
    y_var = (((states - y_mean[None, None, :, None, None]) ** 2) * m5).sum(dim=(0, 1, 3, 4)) / m_sum
    y_std = y_var.sqrt().clamp_min(1.0e-5)

    c_mean = ctrls.mean(dim=(0, 1))
    c_std = ctrls.std(dim=(0, 1)).clamp_min(1.0e-5)
    o_mean = obs.mean(dim=(0, 1))
    o_std = obs.std(dim=(0, 1)).clamp_min(1.0e-5)

    return DynamicNormStats(
        static_mean=s_mean,
        static_std=s_std,
        state_mean=y_mean,
        state_std=y_std,
        control_mean=c_mean,
        control_std=c_std,
        obs_mean=o_mean,
        obs_std=o_std,
    )


def apply_dynamic_normalization(sample: dict[str, Tensor], stats: DynamicNormStats) -> dict[str, Tensor]:
    return {
        "static_grid": (sample["static_grid"] - stats.static_mean[:, None, None]) / stats.static_std[:, None, None],
        "plasma_mask": sample["plasma_mask"],
        "state_seq": (sample["state_seq"] - stats.state_mean[None, :, None, None]) / stats.state_std[None, :, None, None],
        "control_seq": (sample["control_seq"] - stats.control_mean[None, :]) / stats.control_std[None, :],
        "obs_seq": (sample["obs_seq"] - stats.obs_mean[None, :]) / stats.obs_std[None, :],
    }


def collate_trajectory_batch(samples: Sequence[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {
        "static_grid": torch.stack([s["static_grid"] for s in samples], dim=0),
        "plasma_mask": torch.stack([s["plasma_mask"] for s in samples], dim=0),
        "state_seq": torch.stack([s["state_seq"] for s in samples], dim=0),
        "control_seq": torch.stack([s["control_seq"] for s in samples], dim=0),
        "obs_seq": torch.stack([s["obs_seq"] for s in samples], dim=0),
    }


class MacroStepRolloutWrapper(nn.Module):
    """Wraps any registered spatial surrogate backbone into a residual macro-step integrator."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        static_channels: int,
        state_channels: int,
        control_dim: int,
        num_obs: int,
        delta_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.static_channels = int(static_channels)
        self.state_channels = int(state_channels)
        self.control_dim = int(control_dim)
        self.num_obs = int(num_obs)
        self.delta_scale = float(delta_scale)

    def step(
        self,
        static_grid: Tensor,
        state_t: Tensor,
        state_prev: Tensor,
        control_t: Tensor,
        plasma_mask: Tensor,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Advance plasma state by one macro-step dt_macro."""
        vel_t = state_t - state_prev
        grid_in = torch.cat([static_grid, state_t, vel_t], dim=1)
        batch = SurrogateBatch(
            global_params=control_t,
            grid_inputs=grid_in,
            plasma_mask=plasma_mask,
            fidelity_id="dynamic_macro_step",
        )
        out: SurrogateOutput = self.backbone(batch, mode="full_field")
        assert out.field_mean is not None
        delta = out.field_mean * self.delta_scale
        next_state = state_t + delta * plasma_mask.to(delta.dtype)
        return next_state, out.field_logvar, out.objective_mean

    def rollout(
        self,
        static_grid: Tensor,
        init_prev: Tensor,
        init_state: Tensor,
        control_seq: Tensor,
        plasma_mask: Tensor,
        *,
        horizon: int | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Autoregressively roll out K macro-steps with zero teacher forcing.

        Args:
            static_grid: ``(B, C_static, H, W)``
            init_prev: ``(B, C_state, H, W)`` state at ``t = 0``
            init_state: ``(B, C_state, H, W)`` state at ``t = 1``
            control_seq: ``(B, K, U)`` controls for predicting ``t = 2 .. K + 1``
            plasma_mask: ``(B, 1, H, W)``
        """
        k_steps = int(horizon) if horizon is not None else int(control_seq.shape[1])
        prev = init_prev
        cur = init_state
        preds: list[Tensor] = []
        obs_preds: list[Tensor] = []
        for s in range(k_steps):
            nxt, _, obs_t = self.step(static_grid, cur, prev, control_seq[:, s], plasma_mask)
            preds.append(nxt)
            if obs_t is not None:
                obs_preds.append(obs_t)
            prev = cur
            cur = nxt
        pred_traj = torch.stack(preds, dim=1)  # (B, K, C_state, H, W)
        pred_obs = torch.stack(obs_preds, dim=1) if obs_preds else None
        return pred_traj, pred_obs


def build_dynamic_method(
    method_name: str,
    *,
    static_channels: int = 11,
    state_channels: int = 6,
    control_dim: int = 7,
    num_obs: int = 4,
    delta_scale: float = 0.25,
    model_kwargs: dict[str, Any] | None = None,
) -> MacroStepRolloutWrapper:
    """Instantiate a registered spatial backbone wrapped for macro-step dynamic rollout."""
    kwargs = dict(
        input_channels=static_channels + 2 * state_channels,
        output_channels=state_channels,
        global_param_dim=control_dim,
        num_objectives=num_obs,
    )
    if model_kwargs:
        kwargs.update(model_kwargs)
    backbone = build_method(method_name, **kwargs)
    return MacroStepRolloutWrapper(
        backbone,
        static_channels=static_channels,
        state_channels=state_channels,
        control_dim=control_dim,
        num_obs=num_obs,
        delta_scale=delta_scale,
    )


class SyntheticPlasmaDynamicsDataset(Dataset):
    """Coupled 2D-rz plasma transient & instability trajectory benchmark.

    Each trajectory spans ``num_steps`` macro-steps (default ``20`` steps x ``2.0 us`` = ``40 us``)
    with:
      * Startup / ignition ramp and a mid-run **throttle step** in ``(V_d(t), mdot(t))``
      * Nonlinear traveling **Hall/CFT breathing-mode ionization wave** (12-30 kHz)
      * Propagating **E x B drift/spoke perturbation** with velocity scaling as ``V_d / B_0``
      * Coupled potential, electron/ion densities (4 decades, bulk quasi-neutral),
        electron temperature, ion velocities, and instantaneous observables
        ``(thrust_mn, discharge_current_a, isp_s, peak_erosion_rate)``.
    """

    def __init__(
        self,
        num_trajectories: int = 64,
        *,
        num_steps: int = 20,
        dt_us: float = 2.0,
        nr: int = 24,
        nz: int = 48,
        seed: int = 123,
        stretched: bool = True,
        stats: DynamicNormStats | None = None,
    ) -> None:
        self.num_steps = int(num_steps)
        self.dt_us = float(dt_us)
        self.stats = stats
        self.raw_samples = self._generate(num_trajectories, num_steps, dt_us, nr, nz, seed, stretched)

    @staticmethod
    def _generate(
        num_trajectories: int,
        num_steps: int,
        dt_us: float,
        nr: int,
        nz: int,
        seed: int,
        stretched: bool,
    ) -> list[dict[str, Tensor]]:
        rng = np.random.default_rng(seed)

        xi = np.linspace(0.0, 1.0, nr, dtype=np.float64)
        r_1d = (np.sinh(2.2 * xi) / np.sinh(2.2)) if stretched else xi
        z_1d = np.linspace(0.0, 1.0, nz, dtype=np.float64)
        dr_1d = np.gradient(r_1d)
        dz_1d = np.gradient(z_1d)
        R, Z = np.meshgrid(r_1d, z_1d, indexing="ij")
        DR, DZ = np.meshgrid(dr_1d, dz_1d, indexing="ij")

        samples: list[dict[str, Tensor]] = []
        for _ in range(num_trajectories):
            v_d0 = float(rng.uniform(200.0, 440.0))
            v_d1 = float(np.clip(v_d0 + rng.uniform(-90.0, 90.0), 160.0, 520.0))
            mdot0 = float(rng.uniform(1.0, 5.0))
            mdot1 = float(np.clip(mdot0 + rng.uniform(-1.2, 1.2), 0.6, 6.0))
            b_peak_mt = float(rng.uniform(25.0, 110.0))
            angle_deg = float(rng.uniform(-6.0, 10.0))
            eps_r = float(rng.choice([4.5, 6.5, 9.8]))
            amu = float(rng.choice([40.0, 84.0, 131.3]))
            t_step_idx = int(rng.integers(max(4, num_steps // 3), max(6, (2 * num_steps) // 3)))
            phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
            spoke_phase0 = float(rng.uniform(0.0, 2.0 * math.pi))

            # Geometry + divergence-free magnetic flux (static over trajectory)
            flare = math.tan(math.radians(angle_deg)) * np.maximum(0.0, Z - 0.55)
            r_wall_z = np.clip(0.68 + 0.85 * flare, 0.45, 0.90)
            in_channel = Z <= 0.78
            sdf_wall = np.where(in_channel, r_wall_z - R, np.hypot(np.maximum(0.0, R - r_wall_z), Z - 0.78))
            plasma_mask = ((R <= r_wall_z) | (~in_channel)).astype(np.float32)
            eps_field = np.where(plasma_mask > 0.5, 1.0, eps_r).astype(np.float32)

            b0_t = b_peak_mt * 1.0e-3
            psi = 0.5 * b0_t * (R ** 2) * (
                0.55 * np.cos(math.pi * (Z - 0.24) / 0.42) + 0.45 * np.exp(-((Z - 0.78) / 0.18) ** 2)
            )
            r_safe = np.maximum(R, 0.02)
            br = -(1.0 / r_safe) * np.gradient(psi, z_1d, axis=1)
            bz = (1.0 / r_safe) * np.gradient(psi, r_1d, axis=0)
            b_mag = np.hypot(br, bz)
            psi_norm = psi / (np.max(np.abs(psi)) + 1.0e-9)

            static_grid = np.stack(
                [R, Z, DR, DZ, sdf_wall, plasma_mask, eps_field, br, bz, b_mag, psi_norm],
                axis=0,
            ).astype(np.float32)

            # Nonlinear breathing-mode predator-prey ODE (neutral density N_n & plasma amplitude A_p)
            # coupled with time-varying controls (V_d(t), mdot(t))
            v_scale = math.sqrt(2.0 * 1.602e-19 / (amu * 1.6605e-27)) * 1.0e-3
            omega_breath = 2.0 * math.pi * (0.015 + 0.00004 * v_d0 - 0.00005 * amu)  # rad/us (~15-30 kHz)
            v_exb = 0.025 * (v_d0 / max(b_peak_mt, 10.0))  # normalized spoke drift speed per us

            v_eff = v_d0
            m_eff = mdot0
            amp_breath = 0.22
            z_acc_base = 0.76 - 0.04 * (eps_r - 4.5) / 5.3

            state_seq = np.zeros((num_steps, 6, nr, nz), dtype=np.float32)
            control_seq = np.zeros((num_steps, 7), dtype=np.float32)
            obs_seq = np.zeros((num_steps, 4), dtype=np.float32)

            for step in range(num_steps):
                t_us = step * dt_us
                # Smooth throttle step target
                v_cmd = v_d1 if step >= t_step_idx else v_d0
                m_cmd = mdot1 if step >= t_step_idx else mdot0
                # First-order plasma/neutral relaxation lag (~4 us)
                alpha_lag = 1.0 - math.exp(-dt_us / 4.5)
                v_eff = v_eff + alpha_lag * (v_cmd - v_eff)
                m_eff = m_eff + alpha_lag * (m_cmd - m_eff)
                # Excitation of breathing mode right after a throttle step, damping slowly
                if step == t_step_idx:
                    amp_breath = min(0.42, amp_breath + 0.14 * abs(v_d1 - v_d0) / 100.0)
                else:
                    amp_breath = 0.18 + (amp_breath - 0.18) * math.exp(-dt_us / 18.0)

                # Traveling axial ionization wave + radial spoke wave
                breath_phase = phase0 + omega_breath * t_us
                breath_wave = amp_breath * np.sin(breath_phase - 4.2 * Z) * np.exp(-((Z - 0.48) / 0.30) ** 2)
                spoke_phase = spoke_phase0 + v_exb * 6.0 * t_us
                spoke_wave = (
                    0.12
                    * np.sin(spoke_phase + 5.0 * R - 2.0 * Z)
                    * np.exp(-((Z - 0.62) / 0.22) ** 2)
                    * (R / 0.8)
                )

                # Dynamic acceleration layer breathing back and forth
                z_acc = z_acc_base + 0.035 * math.sin(breath_phase)
                axial_drop = 0.5 * (1.0 - np.tanh((Z - z_acc) / (0.065 + 0.0002 * b_peak_mt)))
                sheath_drop = 18.0 * np.exp(-np.maximum(sdf_wall, 0.0) / 0.045) * in_channel
                phi = (v_eff * (0.12 + 0.88 * axial_drop + 0.06 * spoke_wave) - sheath_drop) * plasma_mask

                te = (
                    4.5
                    + 0.065 * v_eff * (1.0 + 0.45 * breath_wave) * np.exp(-((Z - z_acc) / 0.11) ** 2)
                    + 5.5 * (1.0 + 0.25 * spoke_wave) * np.exp(-((Z - 0.24) / 0.09) ** 2) * (0.6 + 0.4 * R)
                ) * plasma_mask

                n_base = 16.0 + 0.65 * math.log10(m_eff + 0.2) + 0.35 * (v_eff / 350.0)
                ioniz_peak = 1.65 * np.exp(-((Z - 0.48) / 0.24) ** 2) * np.exp(-((R / 0.52) ** 2))
                plume_decay = -2.2 * np.maximum(0.0, Z - 0.76) * (1.0 + 0.8 * R)
                log_ni = (n_base + ioniz_peak + plume_decay + 0.45 * breath_wave + 0.20 * spoke_wave) * plasma_mask
                sheath_sep = 0.22 * np.exp(-np.maximum(sdf_wall, 0.0) / 0.035) * in_channel
                log_ne = (log_ni - sheath_sep) * plasma_mask

                phi_drop = np.maximum(v_eff - phi, 0.0)
                v_iz = v_scale * np.sqrt(phi_drop) * (0.85 + 0.15 * np.exp(-R ** 2)) * plasma_mask
                v_ir = v_iz * (0.18 * R + 0.015 * angle_deg * np.maximum(0.0, Z - 0.55) + 0.04 * spoke_wave) * plasma_mask

                state_seq[step] = np.stack([phi, log_ne, log_ni, te, v_ir, v_iz], axis=0).astype(np.float32)
                control_seq[step] = np.array(
                    [v_cmd, m_cmd, b_peak_mt, angle_deg, eps_r, amu, dt_us],
                    dtype=np.float32,
                )

                # Instantaneous dynamic observables
                thrust_t = 0.028 * m_eff * float(v_iz[:, -4:].max()) * (1.0 + 0.12 * math.sin(breath_phase))
                i_d_t = 0.85 * m_eff * (v_eff / 300.0) ** 0.45 * (1.0 + 0.35 * amp_breath * math.sin(breath_phase + 0.4))
                isp_t = (thrust_t * 1.0e-3) / (m_eff * 1.0e-6 * 9.80665)
                erosion_t = (
                    0.065
                    + 0.018 * max(angle_deg, 0.0) ** 1.35
                    + 0.00025 * v_eff * (1.0 + 0.2 * math.cos(spoke_phase))
                )
                obs_seq[step] = np.array([thrust_t, i_d_t, isp_t, erosion_t], dtype=np.float32)

            samples.append({
                "static_grid": torch.from_numpy(static_grid),
                "plasma_mask": torch.from_numpy(plasma_mask[None, ...]),
                "state_seq": torch.from_numpy(state_seq),
                "control_seq": torch.from_numpy(control_seq),
                "obs_seq": torch.from_numpy(obs_seq),
            })
        return samples

    def __len__(self) -> int:
        return len(self.raw_samples)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        s = self.raw_samples[idx]
        return apply_dynamic_normalization(s, self.stats) if self.stats is not None else s


class GraphicTrajectoryDataset(Dataset):
    """Loads exported multi-step GraPHIC trajectory shards (``traj_*.npz``)."""

    def __init__(self, dataset_dir: str | Path, *, stats: DynamicNormStats | None = None) -> None:
        self.root = Path(dataset_dir)
        paths = sorted(self.root.glob("traj_*.npz"))
        if not paths:
            raise FileNotFoundError(f"No traj_*.npz files found in {self.root}")
        self.raw_samples: list[dict[str, Tensor]] = []
        for p in paths:
            z = np.load(p)
            self.raw_samples.append({
                "static_grid": torch.from_numpy(z["static_grid"]).float(),
                "plasma_mask": torch.from_numpy(z["plasma_mask"]).float(),
                "state_seq": torch.from_numpy(z["state_seq"]).float(),
                "control_seq": torch.from_numpy(z["control_seq"]).float(),
                "obs_seq": torch.from_numpy(z["obs_seq"]).float(),
            })
        self.stats = stats

    def __len__(self) -> int:
        return len(self.raw_samples)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        s = self.raw_samples[idx]
        return apply_dynamic_normalization(s, self.stats) if self.stats is not None else s


@dataclass
class DynamicShootoutResult:
    method: str
    device: str
    param_count: int
    epochs: int
    eval_horizon: int
    train_wall_s: float
    step_ms_per_sample: float
    rollout_ms_per_sample: float
    peak_vram_mb: float
    one_step_rmse: float
    rollout_rmse: float
    final_step_rmse: float
    drift_ratio: float
    obs_rollout_mae: float
    per_step_rmse: list[float]
    final_train_loss: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def train_and_evaluate_dynamic_method(
    method_name: str,
    train_dataset: Dataset,
    val_dataset: Dataset,
    stats: DynamicNormStats,
    *,
    device: str = "cuda",
    epochs: int = 30,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    weight_decay: float = 1.0e-4,
    unroll_steps: int = 4,
    noise_std: float = 0.02,
    model_kwargs: dict[str, Any] | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[MacroStepRolloutWrapper, DynamicShootoutResult]:
    """Train a dynamic macro-step surrogate with multi-step unrolled pushforward loss and evaluate full open-loop rollout."""
    torch.manual_seed(seed)
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(dev)

    s0 = train_dataset[0]
    c_static = int(s0["static_grid"].shape[0])
    t_total = int(s0["state_seq"].shape[0])
    c_state = int(s0["state_seq"].shape[1])
    u_dim = int(s0["control_seq"].shape[1])
    o_dim = int(s0["obs_seq"].shape[1])

    model = build_dynamic_method(
        method_name,
        static_channels=c_static,
        state_channels=c_state,
        control_dim=u_dim,
        num_obs=o_dim,
        model_kwargs=model_kwargs,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_trajectory_batch)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_trajectory_batch)

    amp_enabled = use_cuda and torch.cuda.is_bf16_supported()
    max_k = min(int(unroll_steps), max(t_total - 2, 1))
    t0 = time.perf_counter()
    last_loss = 0.0

    for ep in range(epochs):
        model.train()
        # Curriculum: start with 1-2 steps, ramp up to max_k autoregressive steps
        cur_k = 1 if ep < max(epochs // 5, 1) else min(max_k, 1 + (ep * max_k) // max(epochs // 2, 1))
        ep_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            static_g = batch["static_grid"].to(dev)
            mask = batch["plasma_mask"].to(dev)
            seq = batch["state_seq"].to(dev)       # (B, T, C_state, H, W)
            ctrl = batch["control_seq"].to(dev)    # (B, T, U)
            obs = batch["obs_seq"].to(dev)         # (B, T, O)

            # Sample a random window of length cur_k + 2 per batch
            max_start = max(t_total - cur_k - 2, 0)
            start = int(torch.randint(0, max_start + 1, (1,)).item())
            prev = seq[:, start]
            cur = seq[:, start + 1]
            if noise_std > 0.0:
                cur = cur + (noise_std * torch.randn_like(cur) * mask)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                loss = torch.zeros((), device=dev, dtype=torch.float32)
                m_denom = (mask.sum() * c_state).clamp_min(1.0)
                for k in range(cur_k):
                    t_tgt = start + 2 + k
                    nxt, _, obs_pred = model.step(static_g, cur, prev, ctrl[:, t_tgt], mask)
                    targ = seq[:, t_tgt]
                    step_mse = (((nxt - targ) ** 2) * mask).sum() / m_denom
                    # Also penalize bulk quasi-neutrality drift (log_ne vs log_ni)
                    qn = (((nxt[:, 1:2] - nxt[:, 2:3]) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)
                    step_loss = step_mse + 0.02 * qn
                    if obs_pred is not None:
                        step_loss = step_loss + 0.5 * F.smooth_l1_loss(obs_pred, obs[:, t_tgt])
                    loss = loss + step_loss / cur_k
                    prev = cur
                    cur = nxt

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.detach())
            n_batches += 1

        scheduler.step()
        last_loss = ep_loss / max(n_batches, 1)
        if verbose and ((ep + 1) % max(epochs // 5, 1) == 0 or ep == epochs - 1):
            print(
                f"  [{method_name} dynamic] epoch {ep+1:3d}/{epochs} (k={cur_k}) | train_loss={last_loss:.5f}",
                flush=True,
            )

    if use_cuda:
        torch.cuda.synchronize(dev)
    train_wall_s = time.perf_counter() - t0

    # Full open-loop rollout evaluation on held-out trajectories (t = 2 .. T-1)
    model.eval()
    eval_horizon = t_total - 2
    per_step_sq = torch.zeros(eval_horizon, device=dev)
    per_step_cnt = 0.0
    obs_abs_sum = 0.0
    obs_count = 0.0
    n_val = 0

    with torch.no_grad():
        # Warmup
        for batch in val_loader:
            static_g = batch["static_grid"].to(dev)
            mask = batch["plasma_mask"].to(dev)
            seq = batch["state_seq"].to(dev)
            ctrl = batch["control_seq"].to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                _ = model.rollout(static_g, seq[:, 0], seq[:, 1], ctrl[:, 2:], mask, horizon=eval_horizon)
            break

        if use_cuda:
            torch.cuda.synchronize(dev)
        t_inf0 = time.perf_counter()
        for batch in val_loader:
            static_g = batch["static_grid"].to(dev)
            mask = batch["plasma_mask"].to(dev)
            seq = batch["state_seq"].to(dev)
            ctrl = batch["control_seq"].to(dev)
            obs = batch["obs_seq"].to(dev)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                pred_traj, pred_obs = model.rollout(
                    static_g, seq[:, 0], seq[:, 1], ctrl[:, 2:], mask, horizon=eval_horizon
                )
            targ_traj = seq[:, 2:].float()
            pred_traj = pred_traj.float()
            m5 = mask.unsqueeze(1).float()  # (B, 1, 1, H, W)
            diff_sq = ((pred_traj - targ_traj) ** 2) * m5  # (B, K, C, H, W)
            per_step_sq += diff_sq.sum(dim=(0, 2, 3, 4))
            per_step_cnt += float(mask.sum() * c_state)

            if pred_obs is not None:
                obs_abs_sum += float((pred_obs.float() - obs[:, 2:].float()).abs().sum())
                obs_count += float(obs[:, 2:].numel())

            n_val += int(static_g.shape[0])

        if use_cuda:
            torch.cuda.synchronize(dev)
        rollout_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(n_val, 1)

    step_ms = rollout_ms / max(eval_horizon, 1)
    peak_vram_mb = (torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if use_cuda else 0.0
    per_step_rmse_list = [round(float((per_step_sq[k] / max(per_step_cnt, 1.0)).sqrt()), 5) for k in range(eval_horizon)]
    rollout_rmse = float((per_step_sq.sum() / max(per_step_cnt * eval_horizon, 1.0)).sqrt())
    one_step = per_step_rmse_list[0]
    final_step = per_step_rmse_list[-1]
    drift_ratio = final_step / max(one_step, 1.0e-6)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    result = DynamicShootoutResult(
        method=method_name,
        device=str(dev),
        param_count=param_count,
        epochs=epochs,
        eval_horizon=eval_horizon,
        train_wall_s=round(train_wall_s, 3),
        step_ms_per_sample=round(step_ms, 3),
        rollout_ms_per_sample=round(rollout_ms, 3),
        peak_vram_mb=round(peak_vram_mb, 1),
        one_step_rmse=round(one_step, 5),
        rollout_rmse=round(rollout_rmse, 5),
        final_step_rmse=round(final_step, 5),
        drift_ratio=round(drift_ratio, 3),
        obs_rollout_mae=round(obs_abs_sum / max(obs_count, 1.0), 5),
        per_step_rmse=per_step_rmse_list,
        final_train_loss=round(last_loss, 5),
    )
    return model, result


def format_dynamic_shootout_markdown(results: Sequence[DynamicShootoutResult]) -> str:
    """Render a GitHub-Markdown comparison table for open-loop dynamic rollouts."""
    lines = [
        "| Method | Params | Train (s) | ms / Macro-Step | Full Rollout (ms) | Peak VRAM (MB) | 1-Step RMSE | Full Rollout RMSE | Final-Step RMSE | Drift Ratio | Obs MAE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.method}` | {r.param_count:,} | {r.train_wall_s:.2f} | {r.step_ms_per_sample:.3f} | "
            f"{r.rollout_ms_per_sample:.2f} | {r.peak_vram_mb:.1f} | **{r.one_step_rmse:.4f}** | "
            f"**{r.rollout_rmse:.4f}** | **{r.final_step_rmse:.4f}** | {r.drift_ratio:.2f}x | **{r.obs_rollout_mae:.4f}** |"
        )
    return "\n".join(lines)
