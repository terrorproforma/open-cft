"""NSTAR Gridded Ion Thruster (GIT) 8D Ion-Optics + CEX Erosion MDO Problem.

High-throughput kinetic MDO benchmark (~15-38 s per full design on 1x H100/A100):
  * 8 geometric & electrical design variables (aperture radii, grid gap,
    thicknesses, screen/accel voltages, upstream plasma density)
  * 4 competing objectives: maximize thrust & exhaust speed, minimize beamlet
    divergence (theta_95) and molybdenum accelerator barrel erosion
  * 2 hard engineering constraints: block electron backstreaming
    (phi_saddle_v <= -5 V) and prevent direct ion impingement (<= 1.0%)
  * Emits a canonical 2D surrogate-models/ episode (.npz) on every evaluation!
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


def _ensure_surrogate_episode_git(
    snap: Any,
    params: dict[str, Any],
    objectives: dict[str, float],
    cfg: Any,
) -> dict[str, np.ndarray]:
    r_mm = np.asarray(snap.r_mm, dtype=np.float32)
    z_mm = np.asarray(snap.z_mm, dtype=np.float32)
    r_norm = (r_mm - r_mm.min()) / max(float(r_mm.max() - r_mm.min()), 1.0e-9)
    z_norm = (z_mm - z_mm.min()) / max(float(z_mm.max() - z_mm.min()), 1.0e-9)
    dr_1d = np.gradient(r_norm).astype(np.float32)
    dz_1d = np.gradient(z_norm).astype(np.float32)
    R, Z = np.meshgrid(r_norm, z_norm, indexing="ij")
    DR, DZ = np.meshgrid(dr_1d, dz_1d, indexing="ij")

    elec = np.asarray(snap.electrode_mask, dtype=np.int32)
    plasma_mask = (elec == 0).astype(np.float32)
    # Approximate signed distance to nearest grid metal electrode (normalized)
    sdf = np.where(plasma_mask > 0.5, 1.0, -1.0).astype(np.float32)
    # Smooth proxy distance from solid mask using local distance to nearest metal node
    metal_coords = np.argwhere(elec != 0)
    if metal_coords.size > 0:
        nr, nz = elec.shape
        rr_i, zz_i = np.meshgrid(np.arange(nr), np.arange(nz), indexing="ij")
        # Fast bounding-box SDF to screen & accel plates
        s_mask = elec == 1
        a_mask = elec == 2
        d_min = np.full((nr, nz), 1.0, dtype=np.float32)
        for m in (s_mask, a_mask):
            if np.any(m):
                ri, zi = np.where(m)
                r_lo, r_hi = float(r_norm[ri.min()]), float(r_norm[ri.max()])
                z_lo, z_hi = float(z_norm[zi.min()]), float(z_norm[zi.max()])
                dr_box = np.maximum(np.maximum(r_lo - R, 0.0), R - r_hi)
                dz_box = np.maximum(np.maximum(z_lo - Z, 0.0), Z - z_hi)
                d_out = np.hypot(dr_box, dz_box)
                d_in = -np.minimum(np.minimum(R - r_lo, r_hi - R), np.minimum(Z - z_lo, z_hi - Z))
                d_plate = np.where(m, d_in, d_out)
                d_min = np.minimum(d_min, d_plate.astype(np.float32))
        sdf = d_min

    # Encode electrode potentials into eps_r channel as dimensionless boundary tag
    eps_r = np.where(elec == 1, 2.0, np.where(elec == 2, -2.0, 1.0)).astype(np.float32)
    zeros = np.zeros_like(R, dtype=np.float32)  # Electrostatic optics: B = 0

    grid_inputs = np.stack(
        [R, Z, DR, DZ, sdf, plasma_mask, eps_r, zeros, zeros, zeros, zeros],
        axis=0,
    ).astype(np.float32)

    phi = np.asarray(snap.phi_v, dtype=np.float32)
    n_i_tot = np.asarray(snap.n_i_fast_m3, dtype=np.float64) + np.asarray(snap.n_i_cex_m3, dtype=np.float64)
    n_e = np.asarray(snap.n_e_m3, dtype=np.float64)
    log_ne = np.log10(np.maximum(n_e, 1.0e10)).astype(np.float32) * plasma_mask
    log_ni = np.log10(np.maximum(n_i_tot, 1.0e10)).astype(np.float32) * plasma_mask
    # Local electron temperature (upstream vs downstream population across accel plane)
    z_accel_mid = (cfg.z_screen_start_m + cfg.t_screen_m + cfg.l_gap_m + 0.5 * cfg.t_accel_m) * 1.0e3
    te = np.where(z_mm[None, :] < z_accel_mid, cfg.te_up_ev, cfg.te_down_ev).astype(np.float32) * plasma_mask
    v_ir = np.asarray(snap.v_ir_kms, dtype=np.float32) * plasma_mask
    v_iz = np.asarray(snap.v_iz_kms, dtype=np.float32) * plasma_mask

    target_fields = np.stack([phi, log_ne, log_ni, te, v_ir, v_iz], axis=0).astype(np.float32)

    global_params = np.array(
        [
            float(params["v_screen_v"]),
            float(params["v_accel_v"]),
            float(params["r_screen_mm"]),
            float(params["r_accel_mm"]),
            float(params["l_gap_mm"]),
            float(params["t_screen_mm"]),
            float(params["t_accel_mm"]),
            math.log10(float(params["n0_m3"])),
        ],
        dtype=np.float32,
    )
    target_objectives = np.array(
        [
            float(objectives["thruster_thrust_mn"]),
            float(objectives["exit_v_iz_kms"]),
            float(objectives["theta_95_deg"]),
            float(objectives["accel_barrel_erosion_mm_khr"]),
            float(objectives["phi_saddle_v"]),
            float(objectives["direct_impingement_pct"]),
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


class GITOpticsMDOProblem:
    """NSTAR Gridded Ion Thruster 8D Ion-Optics + CEX Sputtering MDO Problem."""

    name = "git_optics"

    def __init__(self) -> None:
        self.space = DesignSpace(
            name=self.name,
            variables=(
                DesignVariable("v_screen_v", 700.0, 1600.0, "linear", units="V", description="Screen grid potential"),
                DesignVariable("v_accel_v", -350.0, -80.0, "linear", units="V", description="Accelerator grid negative potential"),
                DesignVariable("r_screen_mm", 0.72, 1.02, "linear", units="mm", description="Screen aperture radius"),
                DesignVariable("r_accel_mm", 0.42, 0.74, "linear", units="mm", description="Accelerator aperture radius"),
                DesignVariable("l_gap_mm", 0.45, 1.10, "linear", units="mm", description="Inter-grid acceleration gap"),
                DesignVariable("t_screen_mm", 0.25, 0.55, "linear", units="mm", description="Screen grid thickness"),
                DesignVariable("t_accel_mm", 0.35, 0.75, "linear", units="mm", description="Accelerator grid thickness"),
                DesignVariable("n0_m3", 8.0e16, 4.5e17, "log", units="m^-3", description="Upstream discharge plasma density"),
            ),
            objectives=(
                ObjectiveSpec("thruster_thrust_mn", "maximize", units="mN", ref_worst=5.0),
                ObjectiveSpec("exit_v_iz_kms", "maximize", units="km/s", ref_worst=20.0),
                ObjectiveSpec("theta_95_deg", "minimize", units="deg", ref_worst=45.0),
                ObjectiveSpec("accel_barrel_erosion_mm_khr", "minimize", units="mm/khr", ref_worst=0.25),
            ),
            constraints=(
                ConstraintSpec("phi_saddle_v", upper=-5.0, units="V"),
                ConstraintSpec("direct_impingement_pct", upper=1.0, units="%"),
            ),
            metadata={"thruster": "NSTAR 30cm GIT Optics + CEX", "solver": "NSTAROpticsSolver"},
        )
        self.nominal = {
            "v_screen_v": 1100.0,
            "v_accel_v": -180.0,
            "r_screen_mm": 0.955,
            "r_accel_mm": 0.570,
            "l_gap_mm": 0.660,
            "t_screen_mm": 0.380,
            "t_accel_mm": 0.510,
            "n0_m3": 2.0e17,
        }

    def evaluate(
        self,
        design_id: str,
        params: dict[str, Any],
        *,
        fidelity: str = "tier0",
        device: str = "cuda",
        seed: int = 1999,
    ) -> EvaluationResult:
        from cft_revival.pic2d.git_ion_optics import (
            NSTAR_APERTURE_COUNT,
            NSTAROpticsConfig,
            NSTAROpticsSolver,
        )
        from cft_revival.pic2d.models import ELEMENTARY_CHARGE_C, XENON_MASS_KG

        t0 = time.perf_counter()
        # Fidelity presets: quick (smoke ~2s, 0.6 us transit), tier0 (MDO screening ~10-15s), tier1 (full 4us ~38s)
        presets = {
            "quick": {"nr": 24, "nz": 128, "steps": 3000, "diag": 1000, "inject": 16},
            "tier0": {"nr": 32, "nz": 192, "steps": 8000, "diag": 1000, "inject": 20},
            "tier1": {"nr": 48, "nz": 322, "steps": 20000, "diag": 2000, "inject": 24},
        }
        p = presets.get(fidelity, presets["tier0"])

        try:
            r_screen_m = float(params["r_screen_mm"]) * 1.0e-3
            r_accel_m = float(params["r_accel_mm"]) * 1.0e-3
            r_max_m = max(1.11e-3, max(r_screen_m, r_accel_m) + 0.14e-3)

            cfg = NSTAROpticsConfig(
                nr=p["nr"],
                nz=p["nz"],
                r_max_m=r_max_m,
                t_screen_m=float(params["t_screen_mm"]) * 1.0e-3,
                r_screen_m=r_screen_m,
                l_gap_m=float(params["l_gap_mm"]) * 1.0e-3,
                t_accel_m=float(params["t_accel_mm"]) * 1.0e-3,
                r_accel_m=r_accel_m,
                v_screen_v=float(params["v_screen_v"]),
                v_accel_v=float(params["v_accel_v"]),
                n0_m3=float(params["n0_m3"]),
                inject_per_step=p["inject"],
                use_cuda_graph=(device != "cpu"),
                seed=seed,
                device=device,
            )
            solver = NSTAROpticsSolver(cfg)
            res = solver.run(total_steps=p["steps"], diag_interval=p["diag"])
            s = res.summary

            # Full 30cm thruster thrust scaled from beamlet current & exhaust speed
            i_beam_a = float(s["i_beam_ma"]) * 1.0e-3
            v_ex_m_s = float(s["exit_v_iz_km_s"]) * 1.0e3
            theta_rad = math.radians(float(s["theta_95_deg"]))
            thrust_beamlet_n = (i_beam_a / ELEMENTARY_CHARGE_C) * XENON_MASS_KG * v_ex_m_s * math.cos(0.5 * theta_rad)
            thruster_thrust_mn = thrust_beamlet_n * NSTAR_APERTURE_COUNT * 1.0e3

            objectives = {
                "thruster_thrust_mn": float(thruster_thrust_mn),
                "exit_v_iz_kms": float(s["exit_v_iz_km_s"]),
                "theta_95_deg": float(s["theta_95_deg"]),
                "accel_barrel_erosion_mm_khr": float(s["accel_barrel_erosion_mm_per_khr"]),
                "phi_saddle_v": float(s["phi_saddle_v"]),
                "direct_impingement_pct": float(s["direct_impingement_pct"]),
            }
            constraints = {
                "phi_saddle_v": float(s["phi_saddle_v"]),
                "direct_impingement_pct": float(s["direct_impingement_pct"]),
            }
            cv = self.space.total_constraint_violation(constraints)
            episode = _ensure_surrogate_episode_git(res.snapshot_2d, params, objectives, cfg)

            return EvaluationResult(
                design_id=design_id,
                problem=self.name,
                fidelity=fidelity,
                params=dict(params),
                objectives={k: objectives[k] for k in ("thruster_thrust_mn", "exit_v_iz_kms", "theta_95_deg", "accel_barrel_erosion_mm_khr")},
                constraints=constraints,
                constraint_violation=cv,
                feasible=(cv <= 0.0),
                wall_time_s=time.perf_counter() - t0,
                device=res.device,
                status="ok",
                surrogate_episode=episode,
                diagnostics={"steps": res.total_steps, "steps_per_sec": res.steps_per_sec},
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
