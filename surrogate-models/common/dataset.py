"""Dataset loaders, masked normalization, and parametric plasma shootout generator.

Supports:
  1. ``GraphicSurrogateDataset`` — loads real GraPHIC H100/RTX5090 exported
     ``.npz`` episode bundles created by ``scripts/export_graphic_dataset.py``.
  2. ``SyntheticPlasmaBenchmarkDataset`` — physically grounded parametric
     multi-cusp / annular plasma benchmark (varying nozzle taper, cusp spacing,
     magnetic field strength, discharge voltage, mass flow, wall permittivity,
     and non-uniform wall-sheath stretching) for immediate apples-to-apples
     architecture shootouts before launching large cloud H100 data campaigns.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .contracts import (
    DEFAULT_GLOBAL_PARAMS,
    DEFAULT_INPUT_CHANNELS,
    DEFAULT_OBJECTIVE_NAMES,
    DEFAULT_TARGET_CHANNELS,
    SurrogateBatch,
)


@dataclass
class NormalizationStats:
    input_mean: Tensor
    input_std: Tensor
    target_mean: Tensor
    target_std: Tensor
    param_mean: Tensor
    param_std: Tensor
    obj_mean: Tensor
    obj_std: Tensor

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            input_mean=self.input_mean.cpu().numpy(),
            input_std=self.input_std.cpu().numpy(),
            target_mean=self.target_mean.cpu().numpy(),
            target_std=self.target_std.cpu().numpy(),
            param_mean=self.param_mean.cpu().numpy(),
            param_std=self.param_std.cpu().numpy(),
            obj_mean=self.obj_mean.cpu().numpy(),
            obj_std=self.obj_std.cpu().numpy(),
        )

    @classmethod
    def load(cls, path: str | Path) -> "NormalizationStats":
        z = np.load(path)
        return cls(**{k: torch.from_numpy(z[k]).float() for k in z.files})


def fit_normalization(samples: Sequence[dict[str, Tensor]]) -> NormalizationStats:
    """Fit masked channel normalization strictly on training samples."""
    xs = torch.stack([s["grid_inputs"] for s in samples], dim=0)
    ys = torch.stack([s["target_fields"] for s in samples], dim=0)
    ms = torch.stack([s["plasma_mask"] for s in samples], dim=0)
    ps = torch.stack([s["global_params"] for s in samples], dim=0)
    os_ = torch.stack([s["target_objectives"] for s in samples], dim=0)

    in_mean = xs.mean(dim=(0, 2, 3))
    in_std = xs.std(dim=(0, 2, 3)).clamp_min(1.0e-5)

    m_sum = ms.sum().clamp_min(1.0)
    t_mean = (ys * ms).sum(dim=(0, 2, 3)) / m_sum
    t_var = (((ys - t_mean[None, :, None, None]) ** 2) * ms).sum(dim=(0, 2, 3)) / m_sum
    t_std = t_var.sqrt().clamp_min(1.0e-5)

    p_mean = ps.mean(dim=0)
    p_std = ps.std(dim=0).clamp_min(1.0e-5)
    o_mean = os_.mean(dim=0)
    o_std = os_.std(dim=0).clamp_min(1.0e-5)

    return NormalizationStats(
        input_mean=in_mean,
        input_std=in_std,
        target_mean=t_mean,
        target_std=t_std,
        param_mean=p_mean,
        param_std=p_std,
        obj_mean=o_mean,
        obj_std=o_std,
    )


def apply_normalization(sample: dict[str, Tensor], stats: NormalizationStats) -> dict[str, Tensor]:
    return {
        "grid_inputs": (sample["grid_inputs"] - stats.input_mean[:, None, None]) / stats.input_std[:, None, None],
        "plasma_mask": sample["plasma_mask"],
        "target_fields": (sample["target_fields"] - stats.target_mean[:, None, None]) / stats.target_std[:, None, None],
        "global_params": (sample["global_params"] - stats.param_mean) / stats.param_std,
        "target_objectives": (sample["target_objectives"] - stats.obj_mean) / stats.obj_std,
    }


def collate_surrogate_batch(
    samples: Sequence[dict[str, Tensor]],
    *,
    fidelity_id: str = "tier0_2d",
) -> SurrogateBatch:
    return SurrogateBatch(
        global_params=torch.stack([s["global_params"] for s in samples], dim=0),
        grid_inputs=torch.stack([s["grid_inputs"] for s in samples], dim=0),
        plasma_mask=torch.stack([s["plasma_mask"] for s in samples], dim=0),
        target_fields=torch.stack([s["target_fields"] for s in samples], dim=0),
        target_objectives=torch.stack([s["target_objectives"] for s in samples], dim=0),
        fidelity_id=fidelity_id,
    )


class GraphicSurrogateDataset(Dataset):
    """Loads canonical GraPHIC exported ``.npz`` episode shards from a directory."""

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        indices: Sequence[int] | None = None,
        stats: NormalizationStats | None = None,
    ) -> None:
        self.root = Path(dataset_dir)
        manifest_path = self.root / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            paths = [self.root / ep["file"] for ep in manifest["episodes"]]
        else:
            paths = sorted(self.root.glob("episode_*.npz"))
        if not paths:
            raise FileNotFoundError(f"No episode_*.npz files found in {self.root}")

        if indices is not None:
            paths = [paths[i] for i in indices]

        self.raw_samples: list[dict[str, Tensor]] = []
        for p in paths:
            z = np.load(p)
            self.raw_samples.append({
                "grid_inputs": torch.from_numpy(z["grid_inputs"]).float(),
                "plasma_mask": torch.from_numpy(z["plasma_mask"]).float(),
                "target_fields": torch.from_numpy(z["target_fields"]).float(),
                "global_params": torch.from_numpy(z["global_params"]).float(),
                "target_objectives": torch.from_numpy(z["target_objectives"]).float(),
            })
        self.stats = stats

    def __len__(self) -> int:
        return len(self.raw_samples)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        s = self.raw_samples[idx]
        return apply_normalization(s, self.stats) if self.stats is not None else s


class SyntheticPlasmaBenchmarkDataset(Dataset):
    """Physically grounded parametric 2D-rz CFT / Hall plasma dataset for architecture shootouts.

    Each sample varies:
      * Discharge voltage V_d in [180, 500] V
      * Anode mass flow mdot in [0.5, 6.0] mg/s
      * Peak cusp magnetic field B_0 in [20, 120] mT
      * Exit nozzle flare angle alpha in [-8, +12] deg (tapered cut-cell wall SDF!)
      * Wall ceramic permittivity eps_r in [4.5, 9.8] (BN vs Al2O3)
      * Propellant atomic mass in {40, 84, 131} amu (Ar / Kr / Xe)

    Generates coupled, nonlinear 2D plasma fields with:
      * Exact divergence-free 2-cusp magnetic flux psi(r,z) + (Br, Bz, |B|)
      * Stretched wall-sheath coordinates (dr, dz) & tapered cone SDF
      * Potential plateau + steep exit acceleration drop + thin Debye wall sheath
      * 4-order-of-magnitude log10(n_e), log10(n_i) with cusp mirroring & sheath charge separation
      * Localized exit-lip sputtering spike sensitive to nozzle angle & eps_r
    """

    def __init__(
        self,
        num_samples: int = 96,
        *,
        nr: int = 32,
        nz: int = 64,
        seed: int = 42,
        stretched: bool = True,
        stats: NormalizationStats | None = None,
    ) -> None:
        self.nr = int(nr)
        self.nz = int(nz)
        self.stats = stats
        self.raw_samples = self._generate(num_samples, nr, nz, seed, stretched)

    @staticmethod
    def _generate(
        num_samples: int,
        nr: int,
        nz: int,
        seed: int,
        stretched: bool,
    ) -> list[dict[str, Tensor]]:
        rng = np.random.default_rng(seed)

        # Normalized logical coordinates in [0, 1]
        xi = np.linspace(0.0, 1.0, nr, dtype=np.float64)
        if stretched:
            beta = 2.2
            r_1d = np.sinh(beta * xi) / np.sinh(beta)
        else:
            r_1d = xi
        z_1d = np.linspace(0.0, 1.0, nz, dtype=np.float64)
        dr_1d = np.gradient(r_1d)
        dz_1d = np.gradient(z_1d)

        R, Z = np.meshgrid(r_1d, z_1d, indexing="ij")  # (nr, nz)
        DR, DZ = np.meshgrid(dr_1d, dz_1d, indexing="ij")

        samples: list[dict[str, Tensor]] = []
        for _ in range(num_samples):
            v_d = float(rng.uniform(180.0, 500.0))
            mdot = float(rng.uniform(0.5, 6.0))
            b_peak_mt = float(rng.uniform(20.0, 120.0))
            angle_deg = float(rng.uniform(-8.0, 12.0))
            eps_r = float(rng.choice([4.5, 6.5, 9.8]))
            amu = float(rng.choice([40.0, 84.0, 131.3]))
            cusp_z1 = float(rng.uniform(0.18, 0.30))
            cusp_z2 = float(rng.uniform(0.58, 0.72))

            # Tapered nozzle ceramic wall profile r_wall(z) for z <= 0.78 (plume beyond 0.78)
            flare = math.tan(math.radians(angle_deg)) * np.maximum(0.0, Z - 0.55)
            r_wall_z = np.clip(0.68 + 0.85 * flare, 0.45, 0.90)
            in_channel = Z <= 0.78
            sdf_wall = np.where(in_channel, r_wall_z - R, np.hypot(np.maximum(0.0, R - r_wall_z), Z - 0.78))
            plasma_mask = ((R <= r_wall_z) | (~in_channel)).astype(np.float32)
            eps_field = np.where(plasma_mask > 0.5, 1.0, eps_r).astype(np.float32)

            # Divergence-free 2-cusp magnetic streamfunction psi(r,z)
            b0_t = b_peak_mt * 1.0e-3
            k_cusp = math.pi / max(cusp_z2 - cusp_z1, 0.15)
            psi = 0.5 * b0_t * (R ** 2) * (
                0.55 * np.cos(k_cusp * (Z - cusp_z1)) + 0.45 * np.exp(-((Z - 0.78) / 0.18) ** 2)
            )
            r_safe = np.maximum(R, 0.02)
            br = -(1.0 / r_safe) * np.gradient(psi, z_1d, axis=1)
            bz = (1.0 / r_safe) * np.gradient(psi, r_1d, axis=0)
            b_mag = np.hypot(br, bz)
            psi_norm = psi / (np.max(np.abs(psi)) + 1.0e-9)

            # Coupled physical plasma fields (targets)
            # Potential plateau inside channel -> steep drop at exit cusp (z=0.78) -> wall sheath drop
            z_acc = 0.76 - 0.04 * (eps_r - 4.5) / 5.3
            axial_drop = 0.5 * (1.0 - np.tanh((Z - z_acc) / (0.065 + 0.0002 * b_peak_mt)))
            sheath_drop = 18.0 * np.exp(-np.maximum(sdf_wall, 0.0) / 0.045) * in_channel
            phi = (v_d * (0.12 + 0.88 * axial_drop) - sheath_drop) * plasma_mask

            # Electron temperature peaks at magnetic cusps and exit acceleration layer
            te = (
                4.5
                + 0.065 * v_d * np.exp(-((Z - z_acc) / 0.11) ** 2) * (0.7 + 0.3 * b_mag / (b_mag.max() + 1e-6))
                + 6.0 * np.exp(-((Z - cusp_z1) / 0.09) ** 2) * (0.6 + 0.4 * R)
                + 4.0 * np.exp(-((Z - cusp_z2) / 0.09) ** 2) * (0.6 + 0.4 * R)
            ) * plasma_mask

            # Ion & electron densities spanning ~4 orders of magnitude (log10 m^-3)
            n_base = 16.0 + 0.65 * math.log10(mdot + 0.2) + 0.35 * (v_d / 350.0)
            ioniz_peak = 1.65 * np.exp(-((Z - 0.48) / 0.24) ** 2) * np.exp(-((R / 0.52) ** 2))
            plume_decay = -2.2 * np.maximum(0.0, Z - 0.76) * (1.0 + 0.8 * R)
            cusp_trap = 0.35 * np.exp(-((Z - cusp_z1) / 0.08) ** 2) + 0.30 * np.exp(-((Z - cusp_z2) / 0.08) ** 2)
            log_ni = (n_base + ioniz_peak + plume_decay + cusp_trap) * plasma_mask
            # Slight charge separation strictly inside Debye wall sheath (bulk quasi-neutral!)
            sheath_sep = 0.22 * np.exp(-np.maximum(sdf_wall, 0.0) / 0.035) * in_channel
            log_ne = (log_ni - sheath_sep) * plasma_mask

            # Ion velocities (km/s) from electrostatic acceleration sqrt(2 e dPhi / M_i)
            phi_drop = np.maximum(v_d - phi, 0.0)
            v_scale = math.sqrt(2.0 * 1.602e-19 / (amu * 1.6605e-27)) * 1.0e-3
            v_iz = v_scale * np.sqrt(phi_drop) * (0.85 + 0.15 * np.exp(-R ** 2)) * plasma_mask
            v_ir = v_iz * (0.18 * R + 0.015 * angle_deg * np.maximum(0.0, Z - 0.55)) * plasma_mask

            # Global engineering MDO objectives
            thrust_mn = 0.028 * mdot * float(v_iz[:, -4:].max()) * (1.0 - 0.008 * max(angle_deg, 0.0))
            i_d = 0.85 * mdot * (v_d / 300.0) ** 0.45 * (1.0 + 0.04 * (9.8 - eps_r) / 5.3)
            isp_s = (thrust_mn * 1.0e-3) / (mdot * 1.0e-6 * 9.80665)
            div_deg = 56.0 - 1.35 * angle_deg - 0.12 * b_peak_mt + 0.6 * (eps_r - 4.5)
            # Sharp localized exit-lip erosion spike when nozzle flares outward
            peak_erosion = (
                0.065
                + 0.018 * max(angle_deg, 0.0) ** 1.35
                + 0.04 * (9.8 - eps_r) / 5.3
                + 0.00025 * v_d
            )
            f_breath_khz = 95.0 + 0.14 * v_d - 0.22 * amu + 1.8 * angle_deg

            grid_inputs = np.stack(
                [R, Z, DR, DZ, sdf_wall, plasma_mask, eps_field, br, bz, b_mag, psi_norm],
                axis=0,
            ).astype(np.float32)
            target_fields = np.stack(
                [phi, log_ne, log_ni, te, v_ir, v_iz],
                axis=0,
            ).astype(np.float32)
            global_params = np.array(
                [v_d, mdot, b_peak_mt, angle_deg, eps_r, amu],
                dtype=np.float32,
            )
            target_objectives = np.array(
                [thrust_mn, i_d, isp_s, div_deg, peak_erosion, f_breath_khz],
                dtype=np.float32,
            )

            samples.append({
                "grid_inputs": torch.from_numpy(grid_inputs),
                "plasma_mask": torch.from_numpy(plasma_mask[None, ...]),
                "target_fields": torch.from_numpy(target_fields),
                "global_params": torch.from_numpy(global_params),
                "target_objectives": torch.from_numpy(target_objectives),
            })
        return samples

    def __len__(self) -> int:
        return len(self.raw_samples)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        s = self.raw_samples[idx]
        return apply_normalization(s, self.stats) if self.stats is not None else s
