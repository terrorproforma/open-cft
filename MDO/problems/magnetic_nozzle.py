"""Helicon / Magnetic Nozzle 6D Plume Acceleration & Plasma Detachment MDO Problem.

Uses GraPHIC's ``MagneticNozzleSolver`` (exact AGM elliptic-integral divergence-free
solenoid field + multi-SM axial PCR/ECsim Poisson + 2D3V cylindrical Boris):
  * 6 geometric, magnetic, plasma & propellant design variables
  * 4 competing objectives: maximize total thrust, maximize magnetic thrust
    augmentation ratio, maximize downstream Mach number, minimize plume ion divergence
  * Hard physical constraint: positive inward detachment (theta_ion < theta_B)
  * Emits a canonical 2D surrogate-models/ episode (.npz) with exact (Br, Bz, |B|, psi)!
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.evaluator import EvaluationResult
from core.space import ConstraintSpec, DesignSpace, DesignVariable, ObjectiveSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PROPELLANT_AMU = {"Ar": 39.948, "Kr": 83.798, "Xe": 131.293}


def _build_surrogate_episode_nozzle(
    res: Any,
    params: dict[str, Any],
    objectives: dict[str, float],
) -> dict[str, np.ndarray]:
    r_m = np.asarray(res.r_m, dtype=np.float32)
    z_m = np.asarray(res.z_m, dtype=np.float32)
    r_norm = (r_m - r_m.min()) / max(float(r_m.max() - r_m.min()), 1.0e-9)
    z_norm = (z_m - z_m.min()) / max(float(z_m.max() - z_m.min()), 1.0e-9)
    dr_1d = np.gradient(r_norm).astype(np.float32)
    dz_1d = np.gradient(z_norm).astype(np.float32)
    R, Z = np.meshgrid(r_norm, z_norm, indexing="ij")
    DR, DZ = np.meshgrid(dr_1d, dz_1d, indexing="ij")

    plasma_mask = np.ones_like(R, dtype=np.float32)
    # SDF relative to outer simulation boundary & magnetic throat radius
    r_throat_norm = float(params["r_throat_mm"]) * 1.0e-3 / max(float(r_m.max()), 1.0e-9)
    sdf = (r_throat_norm - R).astype(np.float32)
    eps_r = np.ones_like(R, dtype=np.float32)

    br = np.asarray(res.b_r_t, dtype=np.float32)
    bz = np.asarray(res.b_z_t, dtype=np.float32)
    b_mag = np.hypot(br, bz).astype(np.float32)
    psi = np.asarray(res.psi, dtype=np.float32)
    psi_norm = psi / max(float(np.max(np.abs(psi))), 1.0e-12)

    grid_inputs = np.stack(
        [R, Z, DR, DZ, sdf, plasma_mask, eps_r, br, bz, b_mag, psi_norm],
        axis=0,
    ).astype(np.float32)

    phi = np.asarray(res.phi_v, dtype=np.float32)
    log_ne = np.log10(np.maximum(np.asarray(res.n_e_m3, dtype=np.float64), 1.0e10)).astype(np.float32)
    log_ni = np.log10(np.maximum(np.asarray(res.n_i_m3, dtype=np.float64), 1.0e10)).astype(np.float32)
    te = np.asarray(res.t_e_ev, dtype=np.float32)
    v_ir = np.asarray(res.v_ir_kms, dtype=np.float32)
    v_iz = np.asarray(res.v_iz_kms, dtype=np.float32)
    target_fields = np.stack([phi, log_ne, log_ni, te, v_ir, v_iz], axis=0).astype(np.float32)

    prop = str(params["propellant"])
    global_params = np.array(
        [
            float(params["r_throat_mm"]),
            float(params["r_coil_mm"]),
            float(params["b0_mt"]),
            float(params["te0_ev"]),
            math.log10(float(params["n0_m3"])),
            float(PROPELLANT_AMU.get(prop, 39.948)),
        ],
        dtype=np.float32,
    )
    target_objectives = np.array(
        [
            float(objectives["f_total_mn"]),
            float(objectives["thrust_augmentation_ratio"]),
            float(objectives["mach_exit"]),
            float(objectives["theta_ion_deg"]),
            float(objectives["detachment_deficit_deg"]),
            float(objectives["gamma_e_effective"]),
        ],
        dtype=np.float32,
    )
    return {
        "grid_inputs": grid_inputs,
        "plasma_mask": plasma_mask[None, ...],
        "target_fields": target_fields,
        "global_params": global_params,
        "target_objectives": target_objectives,
    }


class MagneticNozzleMDOProblem:
    """Helicon / Magnetic Nozzle 6D Plume Expansion & Detachment MDO Problem."""

    name = "magnetic_nozzle"

    def __init__(self) -> None:
        self.space = DesignSpace(
            name=self.name,
            variables=(
                DesignVariable("r_throat_mm", 10.0, 25.0, "linear", units="mm", description="Plasma throat radius"),
                DesignVariable("r_coil_mm", 22.0, 55.0, "linear", units="mm", description="Magnetic nozzle coil radius"),
                DesignVariable("b0_mt", 15.0, 80.0, "linear", units="mT", description="Peak throat axial magnetic field"),
                DesignVariable("te0_ev", 8.0, 30.0, "linear", units="eV", description="Upstream electron temperature"),
                DesignVariable("n0_m3", 5.0e15, 5.0e16, "log", units="m^-3", description="Throat plasma density"),
                DesignVariable("propellant", scale="choice", choices=("Ar", "Kr", "Xe"), description="Propellant gas"),
            ),
            objectives=(
                ObjectiveSpec("f_total_mn", "maximize", units="mN", ref_worst=0.01),
                ObjectiveSpec("thrust_augmentation_ratio", "maximize", units="ratio", ref_worst=0.95),
                ObjectiveSpec("mach_exit", "maximize", units="M", ref_worst=1.0),
                ObjectiveSpec("theta_ion_deg", "minimize", units="deg", ref_worst=55.0),
            ),
            constraints=(
                ConstraintSpec("detachment_deficit_deg", lower=0.0, units="deg"),
            ),
            metadata={"thruster": "Helicon Magnetic Nozzle", "solver": "MagneticNozzleSolver"},
        )
        self.nominal = {
            "r_throat_mm": 15.0,
            "r_coil_mm": 30.0,
            "b0_mt": 30.0,
            "te0_ev": 15.0,
            "n0_m3": 1.0e16,
            "propellant": "Ar",
        }

    def evaluate(
        self,
        design_id: str,
        params: dict[str, Any],
        *,
        fidelity: str = "tier0",
        device: str = "cuda",
        seed: int = 2010,
    ) -> EvaluationResult:
        from cft_revival.pic2d.magnetic_nozzle import MagneticNozzleConfig, MagneticNozzleSolver

        t0 = time.perf_counter()
        presets = {
            "quick": {"nr": 32, "nz": 64, "steps": 1200, "diag": 300, "ppc": 12, "prefill": True},
            "tier0": {"nr": 48, "nz": 96, "steps": 25000, "diag": 2500, "ppc": 24, "prefill": False},
            "tier1": {"nr": 64, "nz": 128, "steps": 100000, "diag": 5000, "ppc": 32, "prefill": False},
        }
        p = presets.get(fidelity, presets["tier0"])

        try:
            r_throat_m = float(params["r_throat_mm"]) * 1.0e-3
            r_coil_m = max(float(params["r_coil_mm"]) * 1.0e-3, r_throat_m + 0.006)
            prop = str(params["propellant"])
            ion_mass = PROPELLANT_AMU.get(prop, 39.948) * 1.66053906660e-27

            cfg = MagneticNozzleConfig(
                nr=p["nr"],
                nz=p["nz"],
                r_throat_m=r_throat_m,
                r_coil_m=r_coil_m,
                b0_t=float(params["b0_mt"]) * 1.0e-3,
                te0_ev=float(params["te0_ev"]),
                n0_m3=float(params["n0_m3"]),
                propellant=prop,
                ion_mass_kg=ion_mass,
                ppc_throat=p["ppc"],
                prefill_plume=bool(p.get("prefill", False)),
                use_cuda_graph=(device != "cpu"),
                seed=seed,
                device=device,
            )
            solver = MagneticNozzleSolver(cfg)
            res = solver.run(total_steps=p["steps"], diag_interval=p["diag"])
            s = res.summary

            all_obj = {
                "f_total_mn": float(s["f_total_mn"]),
                "thrust_augmentation_ratio": float(s["thrust_augmentation_ratio"]),
                "mach_exit": float(s["mach_exit"]),
                "theta_ion_deg": float(s["theta_ion_deg"]),
                "detachment_deficit_deg": float(s["detachment_deficit_deg"]),
                "gamma_e_effective": float(s["gamma_e_effective"]),
            }
            constraints = {"detachment_deficit_deg": float(s["detachment_deficit_deg"])}
            cv = self.space.total_constraint_violation(constraints)
            episode = _build_surrogate_episode_nozzle(res, params, all_obj)

            return EvaluationResult(
                design_id=design_id,
                problem=self.name,
                fidelity=fidelity,
                params=dict(params),
                objectives={k: all_obj[k] for k in ("f_total_mn", "thrust_augmentation_ratio", "mach_exit", "theta_ion_deg")},
                constraints=constraints,
                constraint_violation=cv,
                feasible=(cv <= 0.0),
                wall_time_s=time.perf_counter() - t0,
                device=res.device,
                status="ok",
                surrogate_episode=episode,
                diagnostics={"steps": res.total_steps, "steps_per_sec": res.performance["steps_per_sec"]},
            )
        except Exception as exc:
            return EvaluationResult(
                design_id=design_id,
                problem=self.name,
                fidelity=fidelity,
                params=dict(params),
                objectives={},
                constraints={},
                constraint_violation=1.0e6,
                feasible=False,
                wall_time_s=time.perf_counter() - t0,
                device=device,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )
