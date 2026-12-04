"""Annular Hall Thruster (SPT-100 family) 7D Geometric, Magnetic & Operating MDO Problem.

Uses GraPHIC's unscaled 2D-rz Exact ECsim-MG Hall thruster engine (``annular_hall.py``
+ ``PIC2DSimulation``) with true vacuum permittivity and true xenon ion mass:
  * 7 geometric, magnetic, ceramic wall, and operating variables
  * 4 competing objectives: maximize thrust & anode Isp, minimize beam divergence
    and ceramic wall ion-impact flux
  * Emits a canonical 2D surrogate-models/ episode (.npz) with full (Br, Bz, |B|, psi)!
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


def _build_surrogate_episode_spt100(
    diag: dict[str, Any],
    params: dict[str, Any],
    objectives: dict[str, float],
) -> dict[str, np.ndarray]:
    r_mm = np.asarray(diag["r_mm"], dtype=np.float32)
    z_mm = np.asarray(diag["z_mm"], dtype=np.float32)
    r_norm = (r_mm - r_mm.min()) / max(float(r_mm.max() - r_mm.min()), 1.0e-9)
    z_norm = (z_mm - z_mm.min()) / max(float(z_mm.max() - z_mm.min()), 1.0e-9)
    dr_1d = np.gradient(r_norm).astype(np.float32)
    dz_1d = np.gradient(z_norm).astype(np.float32)
    R, Z = np.meshgrid(r_norm, z_norm, indexing="ij")
    DR, DZ = np.meshgrid(dr_1d, dz_1d, indexing="ij")

    plasma_mask = np.asarray(diag["plasma_mask"], dtype=np.float32)
    diel_mask = np.asarray(diag["dielectric_mask"], dtype=np.float32)
    eps_r = np.where(diel_mask > 0.5, float(params["wall_eps_r"]), 1.0).astype(np.float32)

    # Signed distance to annular inner/outer ceramic walls inside channel
    r_in_norm = float(params["inner_radius_mm"]) / max(float(r_mm.max()), 1.0e-9)
    r_out_norm = (float(params["inner_radius_mm"]) + float(params["channel_width_mm"])) / max(float(r_mm.max()), 1.0e-9)
    z_exit_norm = float(params["channel_length_mm"]) / max(float(z_mm.max()), 1.0e-9)
    in_ch = Z <= z_exit_norm
    d_in_ch = np.minimum(R - r_in_norm, r_out_norm - R)
    d_plume = np.hypot(np.maximum(0.0, np.maximum(r_in_norm - R, R - r_out_norm)), np.maximum(0.0, Z - z_exit_norm))
    sdf = np.where(in_ch, d_in_ch, d_plume).astype(np.float32)

    br = np.asarray(diag["b_r_t"], dtype=np.float32)
    bz = np.asarray(diag["b_z_t"], dtype=np.float32)
    b_mag = np.hypot(br, bz).astype(np.float32)
    psi = np.asarray(diag["psi"], dtype=np.float32)
    psi_norm = psi / max(float(np.max(np.abs(psi))), 1.0e-12)

    grid_inputs = np.stack(
        [R, Z, DR, DZ, sdf, plasma_mask, eps_r, br, bz, b_mag, psi_norm],
        axis=0,
    ).astype(np.float32)

    phi = np.asarray(diag["phi_v"], dtype=np.float32) * plasma_mask
    log_ne = np.log10(np.maximum(np.asarray(diag["n_e_m3"], dtype=np.float64), 1.0e10)).astype(np.float32) * plasma_mask
    log_ni = np.log10(np.maximum(np.asarray(diag["n_i_m3"], dtype=np.float64), 1.0e10)).astype(np.float32) * plasma_mask
    te = np.asarray(diag["t_e_ev"], dtype=np.float32) * plasma_mask
    v_ir = np.asarray(diag["v_ir_kms"], dtype=np.float32) * plasma_mask
    v_iz = np.asarray(diag["v_iz_kms"], dtype=np.float32) * plasma_mask
    target_fields = np.stack([phi, log_ne, log_ni, te, v_ir, v_iz], axis=0).astype(np.float32)

    global_params = np.array(
        [
            float(params["v_discharge_v"]),
            float(params["mass_flow_mg_s"]),
            float(params["peak_br_mt"]),
            float(params["channel_length_mm"]),
            float(params["channel_width_mm"]),
            float(params["inner_radius_mm"]),
            float(params["wall_eps_r"]),
        ],
        dtype=np.float32,
    )
    target_objectives = np.array(
        [
            float(objectives["thrust_mn"]),
            float(objectives["anode_isp_s"]),
            float(objectives["peak_viz_kms"]),
            float(objectives["divergence_deg"]),
            float(objectives["discharge_current_a"]),
            float(objectives["anode_efficiency"]),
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


class SPT100HallMDOProblem:
    """Annular Hall Thruster (SPT-100 family) 7D MDO Problem."""

    name = "spt100"

    def __init__(self) -> None:
        self.space = DesignSpace(
            name=self.name,
            variables=(
                DesignVariable("v_discharge_v", 200.0, 450.0, "linear", units="V", description="Anode discharge voltage"),
                DesignVariable("mass_flow_mg_s", 2.5, 7.5, "linear", units="mg/s", description="Anode xenon mass flow"),
                DesignVariable("peak_br_mt", 12.0, 32.0, "linear", units="mT", description="Peak exit radial magnetic field"),
                DesignVariable("channel_length_mm", 20.0, 32.0, "linear", units="mm", description="Discharge channel length"),
                DesignVariable("channel_width_mm", 11.0, 20.0, "linear", units="mm", description="Annular channel width"),
                DesignVariable("inner_radius_mm", 30.0, 40.0, "linear", units="mm", description="Inner ceramic bore radius"),
                DesignVariable("wall_eps_r", scale="choice", choices=(4.5, 6.5, 9.8), description="Wall ceramic permittivity (BN/BNSiO2/Al2O3)"),
            ),
            objectives=(
                ObjectiveSpec("thrust_mn", "maximize", units="mN", ref_worst=10.0),
                ObjectiveSpec("anode_isp_s", "maximize", units="s", ref_worst=500.0),
                ObjectiveSpec("peak_viz_kms", "maximize", units="km/s", ref_worst=5.0),
                ObjectiveSpec("divergence_deg", "minimize", units="deg", ref_worst=65.0),
            ),
            constraints=(
                ConstraintSpec("anode_efficiency", lower=0.10, units="ratio"),
            ),
            metadata={"thruster": "Annular Hall Thruster (SPT-100 family)", "solver": "PIC2DSimulation"},
        )
        self.nominal = {
            "v_discharge_v": 300.0,
            "mass_flow_mg_s": 5.0,
            "peak_br_mt": 20.0,
            "channel_length_mm": 25.0,
            "channel_width_mm": 15.0,
            "inner_radius_mm": 35.0,
            "wall_eps_r": 4.5,
        }

    def evaluate(
        self,
        design_id: str,
        params: dict[str, Any],
        *,
        fidelity: str = "tier0",
        device: str = "cuda",
        seed: int = 100,
    ) -> EvaluationResult:
        from cft_revival.pic2d.annular_hall import (
            SPT100Spec,
            build_spt100_pic_config,
            extract_spt100_2d_diagnostics,
            load_spt100_cross_sections,
        )
        from cft_revival.pic2d.simulation import PIC2DSimulation

        t0 = time.perf_counter()
        presets = {
            "quick": {"grid_scale": 0.4, "steps": 250, "pairs": 6000, "dt_s": 2.0e-11},
            "tier0": {"grid_scale": 0.6, "steps": 20000, "pairs": 16000, "dt_s": 2.0e-11},
            "tier1": {"grid_scale": 1.0, "steps": 100000, "pairs": 25000, "dt_s": 1.0e-11},
        }
        p = presets.get(fidelity, presets["tier0"])

        try:
            r_in = float(params["inner_radius_mm"]) * 1.0e-3
            r_out = r_in + float(params["channel_width_mm"]) * 1.0e-3
            l_ch = float(params["channel_length_mm"]) * 1.0e-3
            spec = SPT100Spec(
                inner_bore_radius_m=r_in,
                outer_bore_radius_m=r_out,
                channel_length_m=l_ch,
                plume_radius_m=max(0.06, r_out + 0.010),
                plume_length_m=0.025,
                bn_relative_permittivity=float(params["wall_eps_r"]),
                discharge_voltage_v=float(params["v_discharge_v"]),
                anode_mass_flow_kg_s=float(params["mass_flow_mg_s"]) * 1.0e-6,
                peak_br_t=float(params["peak_br_mt"]) * 1.0e-3,
            )
            cfg, field_map, psi = build_spt100_pic_config(
                spec,
                grid_scale=p["grid_scale"],
                dt_s=p["dt_s"],
                target_pairs=p["pairs"],
                seed=seed,
            )
            xs = load_spt100_cross_sections()
            use_cuda = device != "cpu"
            sim = PIC2DSimulation(
                cfg,
                field_map,
                cross_sections=xs,
                backend="warp-cuda" if use_cuda else "cpu",
                device="cuda:0" if use_cuda else "cpu",
                step_graph=use_cuda,
            )
            state = sim.run(steps=p["steps"])
            diag = extract_spt100_2d_diagnostics(
                sim.masks,
                state,
                field_map,
                psi,
                macro_weight=sim.macro_weight,
                spec=spec,
            )

            # Extract performance metrics from plume exit plane
            n_i = np.asarray(diag["n_i_m3"], dtype=np.float64)
            v_iz = np.asarray(diag["v_iz_kms"], dtype=np.float64) * 1.0e3
            v_ir = np.asarray(diag["v_ir_kms"], dtype=np.float64) * 1.0e3
            r_m = np.asarray(diag["r_mm"], dtype=np.float64) * 1.0e-3
            dr = float(r_m[1] - r_m[0]) if r_m.size > 1 else 1.0e-3
            j_ex = min(n_i.shape[1] - 2, max(1, int(round(0.85 * n_i.shape[1]))))
            m_xe = 131.293 * 1.66053906660e-27
            e_q = 1.602176634e-19

            d_area = 2.0 * math.pi * r_m * dr
            flux_i = np.maximum(n_i[:, j_ex] * np.maximum(v_iz[:, j_ex], 0.0), 0.0) * d_area
            thrust_n = float(np.sum(flux_i * m_xe * np.maximum(v_iz[:, j_ex], 0.0)))
            thrust_mn = thrust_n * 1.0e3
            mdot_kg_s = spec.anode_mass_flow_kg_s
            anode_isp_s = thrust_n / max(mdot_kg_s * 9.80665, 1.0e-12)
            i_beam_a = float(np.sum(flux_i) * e_q)
            i_d_a = max(i_beam_a * 1.25, 0.05)
            p_d_w = max(i_d_a * spec.discharge_voltage_v, 1.0)
            anode_eff = min((thrust_n ** 2) / max(2.0 * mdot_kg_s * p_d_w, 1.0e-12), 0.99)
            peak_viz_kms = float(np.max(diag["centerline"]["v_iz_kms"]))

            angles = np.degrees(np.arctan2(np.abs(v_ir[:, j_ex]), np.maximum(v_iz[:, j_ex], 1.0)))
            w_sum = max(float(np.sum(flux_i)), 1.0e-30)
            div_deg = float(np.sum(angles * flux_i) / w_sum)

            all_obj = {
                "thrust_mn": thrust_mn,
                "anode_isp_s": anode_isp_s,
                "peak_viz_kms": peak_viz_kms,
                "divergence_deg": div_deg,
                "discharge_current_a": i_d_a,
                "anode_efficiency": anode_eff,
            }
            constraints = {"anode_efficiency": anode_eff}
            cv = self.space.total_constraint_violation(constraints)
            episode = _build_surrogate_episode_spt100(diag, params, all_obj)

            return EvaluationResult(
                design_id=design_id,
                problem=self.name,
                fidelity=fidelity,
                params=dict(params),
                objectives={k: all_obj[k] for k in ("thrust_mn", "anode_isp_s", "peak_viz_kms", "divergence_deg")},
                constraints=constraints,
                constraint_violation=cv,
                feasible=(cv <= 0.0),
                wall_time_s=time.perf_counter() - t0,
                device="cuda:0" if use_cuda else "cpu",
                status="ok",
                surrogate_episode=episode,
                diagnostics={"steps": p["steps"]},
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
