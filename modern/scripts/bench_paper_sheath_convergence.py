#!/usr/bin/env python3
"""Paper benchmark for T2.2: Stretched-Mesh GPU Particle Consistency & Wall-Sheath Convergence.

Compares cylindrical plasma wall-sheath potential profiles across:
  - Coarse uniform grid (nr=51, beta=0.0)
  - Wall-clustered stretched grids (nr=51, beta=2.5 [and 3.5])
  - Fine uniform reference grid (nr=201, beta=0.0)

Runs two complementary studies:
  1. Nonlinear cylindrical Poisson-Boltzmann wall-sheath PDE convergence using the exact
     radial finite-volume operator (``cond_r``, ``geometric_volume_m3``) from ``StretchedMeshMasks``.
  2. Self-consistent 2D axisymmetric PIC wall-sheath formation on ``WarpBackend`` (with CUDA
     step-graph capture when running on CUDA), verifying exact total charge conservation,
     zero post-warmup graph recaptures, and wall-sheath accuracy.

Emits both structured JSON and a publication-ready Markdown summary table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np

# Allow direct invocation without installing editable package
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cft_revival.pic2d.fields import zero_field_map
from cft_revival.pic2d.geometry_mesh_bridge import build_effective_mesh_masks
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    FieldSchemeConfig,
    Grid2D,
    ParticleArrays,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.simulation import (
    PIC2DConfig,
    Simulation,
    SimulationState,
    empty_cumulative,
)
from cft_revival.pic2d.stretched_mesh import AxisStretchSpec, StretchedMeshConfig
from cft_revival.pic2d.warp_backend import WarpBackend, device_available


def _straight_channel(radius_m: float, length_m: float) -> ChannelGeometry:
    return ChannelGeometry(
        bore_radius_m=radius_m,
        z_min_m=0.0,
        z_max_m=length_m,
        cone_start_z_m=length_m,
        exit_radius_m=radius_m,
    )


def _debye_length_m(n0_m3: float, t_e_ev: float) -> float:
    return sqrt(EPSILON_0_F_PER_M * t_e_ev * EV_J / (n0_m3 * ELEMENTARY_CHARGE_C**2))


def _solve_cylindrical_boltzmann_sheath(
    nr: int,
    *,
    beta_r: float = 0.0,
    radius_m: float = 2.0e-3,
    n0_m3: float = 1.5e17,
    t_e_ev: float = 2.0,
    phi_wall_v: float = -8.0,
) -> dict[str, Any]:
    """Solve 1D cylindrical nonlinear Poisson-Boltzmann wall sheath on exact FV stretched masks."""
    geom = _straight_channel(radius_m=radius_m, length_m=1.0e-3)
    grid = Grid2D(geom, radial_cells=nr, axial_cells=4)
    stretch = (
        StretchedMeshConfig(enabled=True, radial=AxisStretchSpec("wall_clustered", beta_r))
        if beta_r > 0.0
        else None
    )
    bundle = build_effective_mesh_masks(grid, stretched_mesh=stretch)
    masks = bundle.masks
    r_nodes = bundle.r_nodes

    j_mid = 2
    c_r = masks.cond_r[:, j_mid]
    vol = masks.geometric_volume_m3[:, j_mid]

    phi = np.zeros(nr + 1, dtype=np.float64)
    phi[-1] = phi_wall_v

    iters = 0
    for it in range(1, 51):
        iters = it
        a_phi = np.zeros(nr, dtype=np.float64)
        a_phi[0] = c_r[0] * (phi[0] - phi[1])
        a_phi[1:] = c_r[:-1] * (phi[1:nr] - phi[: nr - 1]) + c_r[1:] * (phi[1:nr] - phi[2:])

        exp_term = np.exp(np.clip(phi[:nr] / t_e_ev, -40.0, 40.0))
        q_node = vol[:nr] * ELEMENTARY_CHARGE_C * n0_m3 * (1.0 - exp_term)
        res = a_phi - q_node
        if float(np.max(np.abs(res))) < 1.0e-14 * max(float(np.max(np.abs(q_node))), 1.0e-30):
            break

        dq_dphi = vol[:nr] * ELEMENTARY_CHARGE_C * n0_m3 * exp_term / t_e_ev
        jac = np.zeros((nr, nr), dtype=np.float64)
        diag = np.zeros(nr, dtype=np.float64)
        diag[0] = c_r[0] + dq_dphi[0]
        diag[1:] = c_r[:-1] + c_r[1:] + dq_dphi[1:]
        np.fill_diagonal(jac, diag)
        idx = np.arange(nr - 1)
        jac[idx, idx + 1] = -c_r[:-1]
        jac[idx + 1, idx] = -c_r[:-1]
        delta = np.linalg.solve(jac, -res)
        phi[:nr] += delta
        if float(np.max(np.abs(delta))) < 1.0e-13:
            break

    dr_cells = np.diff(r_nodes)
    # 2nd-order one-sided wall electric field E_r(R) = -dphi/dr|_{r=R}
    h1 = float(r_nodes[-1] - r_nodes[-2])
    h2 = float(r_nodes[-2] - r_nodes[-3])
    e_wall_v_per_m = -(
        ((2.0 * h1 + h2) / (h1 * (h1 + h2))) * (phi[-1] - phi[-2])
        - (h1 / (h2 * (h1 + h2))) * (phi[-2] - phi[-3])
    )
    return {
        "r_nodes": r_nodes,
        "phi_v": phi,
        "min_dr_m": float(np.min(dr_cells)),
        "max_dr_m": float(np.max(dr_cells)),
        "wall_dr_m": float(dr_cells[-1]),
        "e_wall_v_per_m": float(e_wall_v_per_m),
        "newton_iters": iters,
    }


def run_boltzmann_sheath_suite(
    betas: list[float],
    *,
    nr_coarse: int = 51,
    nr_ref: int = 201,
    radius_m: float = 2.0e-3,
    n0_m3: float = 1.5e17,
    t_e_ev: float = 2.0,
    phi_wall_v: float = -8.0,
) -> dict[str, Any]:
    """Run deterministic nonlinear Poisson-Boltzmann cylindrical wall-sheath convergence suite."""
    debye_m = _debye_length_m(n0_m3, t_e_ev)
    # High-resolution reference (nr_ref, plus verify against nr=401 if desired; prompt specifies nr=201)
    ref = _solve_cylindrical_boltzmann_sheath(
        nr_ref,
        beta_r=0.0,
        radius_m=radius_m,
        n0_m3=n0_m3,
        t_e_ev=t_e_ev,
        phi_wall_v=phi_wall_v,
    )
    r_eval = np.linspace(radius_m - 6.0 * debye_m, radius_m, 400)
    phi_ref_eval = np.interp(r_eval, ref["r_nodes"], ref["phi_v"])

    cases = [("coarse_uniform", nr_coarse, 0.0)]
    for beta in betas:
        cases.append((f"stretched_beta_{beta:.1f}", nr_coarse, beta))
    cases.append(("medium_uniform", 101, 0.0))
    cases.append(("fine_uniform_ref", nr_ref, 0.0))

    rows: list[dict[str, Any]] = []
    coarse_l2 = None
    uniform_dr = radius_m / nr_coarse

    for label, nr, beta in cases:
        res = _solve_cylindrical_boltzmann_sheath(
            nr,
            beta_r=beta,
            radius_m=radius_m,
            n0_m3=n0_m3,
            t_e_ev=t_e_ev,
            phi_wall_v=phi_wall_v,
        )
        phi_interp = np.interp(r_eval, res["r_nodes"], res["phi_v"])
        diff = phi_interp - phi_ref_eval
        l2_err = float(np.sqrt(np.mean(diff**2)))
        linf_err = float(np.max(np.abs(diff)))
        ewall_rel_err_pct = 100.0 * abs(res["e_wall_v_per_m"] - ref["e_wall_v_per_m"]) / max(
            abs(ref["e_wall_v_per_m"]), 1.0
        )
        if label == "coarse_uniform":
            coarse_l2 = l2_err
        reduction = (coarse_l2 / l2_err) if (coarse_l2 is not None and l2_err > 1.0e-15) else None
        rows.append(
            {
                "case": label,
                "nr": nr,
                "beta_r": beta,
                "wall_dr_um": res["wall_dr_m"] * 1.0e6,
                "min_dr_um": res["min_dr_m"] * 1.0e6,
                "wall_refinement_vs_coarse": uniform_dr / res["wall_dr_m"],
                "wall_dr_over_debye": res["wall_dr_m"] / debye_m,
                "sheath_l2_err_v": l2_err,
                "sheath_linf_err_v": linf_err,
                "error_reduction_vs_coarse": reduction,
                "wall_efield_v_per_m": res["e_wall_v_per_m"],
                "wall_efield_rel_err_pct": ewall_rel_err_pct,
                "newton_iters": res["newton_iters"],
            }
        )

    return {
        "params": {
            "radius_mm": radius_m * 1.0e3,
            "n0_m3": n0_m3,
            "t_e_ev": t_e_ev,
            "phi_wall_v": phi_wall_v,
            "debye_um": debye_m * 1.0e6,
            "sheath_eval_window_debye": 6.0,
        },
        "rows": rows,
    }


def _run_single_pic_sheath(
    label: str,
    nr: int,
    *,
    beta_r: float,
    device: str,
    steps: int,
    n_particles: int,
    radius_m: float = 2.0e-3,
    length_m: float = 4.0e-3,
    nz: int = 8,
    n0_m3: float = 8.0e16,
    t_e_ev: float = 2.0,
    dt_s: float = 0.8e-12,
) -> dict[str, Any]:
    """Run quiet-start 2D axisymmetric cylindrical PIC wall-sheath formation on WarpBackend."""
    geom = _straight_channel(radius_m=radius_m, length_m=length_m)
    grid = Grid2D(geom, radial_cells=nr, axial_cells=nz)
    stretch = (
        StretchedMeshConfig(enabled=True, radial=AxisStretchSpec("wall_clustered", beta_r))
        if beta_r > 0.0
        else None
    )
    bundle = build_effective_mesh_masks(grid, stretched_mesh=stretch)
    masks = bundle.masks
    r_nodes = bundle.r_nodes
    dr_cells = np.diff(r_nodes)
    debye_m = _debye_length_m(n0_m3, t_e_ev)

    macro_weight = n0_m3 * masks.plasma_volume_m3 / n_particles

    # Identical quiet-start stratified particle distribution across all grids
    rng = np.random.default_rng(31415)
    u_r = (np.arange(n_particles, dtype=np.float64) + 0.5) / n_particles
    r_init = radius_m * np.sqrt(u_r)
    z_init = length_m * rng.permutation((np.arange(n_particles, dtype=np.float64) + 0.5) / n_particles)
    v_th_e = sqrt(t_e_ev * EV_J / ELECTRON_MASS_KG)
    v_th_i = sqrt(0.1 * EV_J / XENON_MASS_KG)
    vr_e = rng.normal(0.0, v_th_e, size=n_particles)
    vt_e = rng.normal(0.0, v_th_e, size=n_particles)
    vz_e = rng.normal(0.0, v_th_e, size=n_particles)
    vr_i = rng.normal(0.0, v_th_i, size=n_particles)
    vt_i = rng.normal(0.0, v_th_i, size=n_particles)
    vz_i = rng.normal(0.0, v_th_i, size=n_particles)

    state0 = SimulationState(
        step=0,
        time_s=0.0,
        electrons=ParticleArrays(r_init, z_init, vr_e, vt_e, vz_e),
        ions=ParticleArrays(r_init.copy(), z_init.copy(), vr_i, vt_i, vz_i),
        surface_charge_c=np.zeros(grid.node_shape, dtype=np.float64),
        phi_v=np.zeros(grid.node_shape, dtype=np.float64),
        injection_carry=0.0,
        cumulative=empty_cumulative(),
    )

    sync_interval = 20
    accumulate_from_step = sync_interval
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=0.0, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=macro_weight,
        seed=42,
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-10),
        field_scheme=FieldSchemeConfig(gather="ec"),
        stretched_mesh=stretch,
        limits=StabilityLimits(
            max_omega_pe_dt=1.0,
            max_omega_ce_dt=1.0,
            max_cell_debye_ratio=20.0,
            max_particle_courant=2.0,
        ),
        reference_density_per_m3=n0_m3,
        reference_electron_temperature_ev=t_e_ev,
        series_interval_steps=sync_interval,
        runtime_stability_check_steps=sync_interval,
        device_sync_steps=sync_interval,
        ion_subcycle=1,
    )

    use_cuda = device.startswith("cuda")
    sim = Simulation(
        cfg,
        zero_field_map(grid),
        backend=("warp-cuda" if use_cuda else "warp-cpu"),
        device=device,
        step_graph=use_cuda,
    )
    sim.load_state(state0)

    # Warmup covers both accumulate=False and accumulate=True step-graph variants
    warmup_steps = min(2 * sync_interval, steps)
    remaining_steps = steps - warmup_steps

    t0 = time.perf_counter()
    sim.advance(warmup_steps, accumulate_from_step=accumulate_from_step)
    be: WarpBackend = sim.backend
    captures_after_warmup = be.graph_captures
    if remaining_steps > 0:
        sim.advance(remaining_steps, accumulate_from_step=accumulate_from_step)
    elapsed_s = time.perf_counter() - t0
    recaptures_post_warmup = be.graph_captures - captures_after_warmup

    st = sim.export_state()
    diag = be.diagnostic_arrays()
    phi_radial = np.mean(diag["phi_v"][:, 2 : nz - 1], axis=1)

    # Verify exact total charge conservation on final particle state using stretched node deposition
    be._deposit(be.species["e"], 0, be.acc_e, be.q_e, be.electron.charge_c * macro_weight, redo=True)
    be._deposit(be.species["i"], 1, be.acc_i, be.q_i, be.ion.charge_c * macro_weight, redo=True)
    qe_gpu, qi_gpu = be.charge_maps()
    node_vol = masks.geometric_volume_m3
    rho_e = np.where(node_vol > 0.0, qe_gpu / np.where(node_vol > 0.0, node_vol, 1.0), 0.0)
    rho_i = np.where(node_vol > 0.0, qi_gpu / np.where(node_vol > 0.0, node_vol, 1.0), 0.0)
    q_grid_e = float(np.sum(rho_e * node_vol))
    q_part_e = -ELEMENTARY_CHARGE_C * macro_weight * st.electrons.count
    q_grid_i = float(np.sum(rho_i * node_vol))
    q_part_i = ELEMENTARY_CHARGE_C * macro_weight * st.ions.count
    rel_q_err = max(
        abs(q_grid_e - q_part_e) / max(abs(q_part_e), 1.0e-30),
        abs(q_grid_i - q_part_i) / max(abs(q_part_i), 1.0e-30),
    )

    sheath_edge_r = radius_m - 6.0 * debye_m
    phi_edge = float(np.interp(sheath_edge_r, r_nodes, phi_radial))

    return {
        "case": label,
        "nr": nr,
        "nz": nz,
        "beta_r": beta_r,
        "r_nodes": r_nodes,
        "phi_radial_v": phi_radial,
        "wall_dr_um": float(dr_cells[-1]) * 1.0e6,
        "min_dr_um": float(np.min(dr_cells)) * 1.0e6,
        "wall_dr_over_debye": float(dr_cells[-1]) / debye_m,
        "sheath_drop_v": float(phi_edge - phi_radial[-1]),
        "electrons_remaining": int(st.electrons.count),
        "ions_remaining": int(st.ions.count),
        "rel_charge_conservation_err": float(rel_q_err),
        "step_graph_active": bool(be.step_graph_active),
        "graph_captures": int(be.graph_captures),
        "graph_recaptures_post_warmup": int(recaptures_post_warmup),
        "wall_time_s": float(elapsed_s),
        "us_per_step": float(elapsed_s * 1.0e6 / max(steps, 1)),
    }


def run_pic_sheath_suite(
    betas: list[float],
    *,
    device: str,
    steps: int,
    n_particles: int,
    nr_coarse: int = 51,
    nr_ref: int = 201,
    radius_m: float = 2.0e-3,
    n0_m3: float = 8.0e16,
    t_e_ev: float = 2.0,
) -> dict[str, Any]:
    """Run self-consistent 2D axisymmetric GPU PIC wall-sheath comparison."""
    debye_m = _debye_length_m(n0_m3, t_e_ev)
    r_eval = np.linspace(radius_m - 6.0 * debye_m, radius_m, 200)

    ref = _run_single_pic_sheath(
        "fine_uniform_ref",
        nr_ref,
        beta_r=0.0,
        device=device,
        steps=steps,
        n_particles=n_particles,
        radius_m=radius_m,
        n0_m3=n0_m3,
        t_e_ev=t_e_ev,
    )
    phi_ref_eval = np.interp(r_eval, ref["r_nodes"], ref["phi_radial_v"])
    # Shift by bulk potential to compare sheath profile drop directly
    phi_ref_rel = phi_ref_eval - phi_ref_eval[0]

    cases = [("coarse_uniform", nr_coarse, 0.0)]
    for beta in betas:
        cases.append((f"stretched_beta_{beta:.1f}", nr_coarse, beta))

    raw_results = [
        _run_single_pic_sheath(
            label,
            nr,
            beta_r=beta,
            device=device,
            steps=steps,
            n_particles=n_particles,
            radius_m=radius_m,
            n0_m3=n0_m3,
            t_e_ev=t_e_ev,
        )
        for label, nr, beta in cases
    ]
    raw_results.append(ref)

    rows: list[dict[str, Any]] = []
    coarse_l2 = None
    for item in raw_results:
        phi_eval = np.interp(r_eval, item["r_nodes"], item["phi_radial_v"])
        l2_abs = float(np.sqrt(np.mean((phi_eval - phi_ref_eval) ** 2)))
        phi_rel = phi_eval - phi_eval[0]
        l2_profile = float(np.sqrt(np.mean((phi_rel - phi_ref_rel) ** 2)))
        if item["case"] == "coarse_uniform":
            coarse_l2 = l2_abs
        reduction = (coarse_l2 / l2_abs) if (coarse_l2 is not None and l2_abs > 1.0e-15) else None
        rows.append(
            {
                "case": item["case"],
                "nr": item["nr"],
                "nz": item["nz"],
                "beta_r": item["beta_r"],
                "wall_dr_um": item["wall_dr_um"],
                "min_dr_um": item["min_dr_um"],
                "wall_dr_over_debye": item["wall_dr_over_debye"],
                "sheath_drop_v": item["sheath_drop_v"],
                "sheath_l2_err_v": l2_abs,
                "sheath_profile_l2_err_v": l2_profile,
                "error_reduction_vs_coarse": reduction,
                "rel_charge_conservation_err": item["rel_charge_conservation_err"],
                "step_graph_active": item["step_graph_active"],
                "graph_captures": item["graph_captures"],
                "graph_recaptures_post_warmup": item["graph_recaptures_post_warmup"],
                "wall_time_s": item["wall_time_s"],
                "us_per_step": item["us_per_step"],
            }
        )

    return {
        "params": {
            "device": device,
            "steps": steps,
            "n_particles": n_particles,
            "radius_mm": radius_m * 1.0e3,
            "n0_m3": n0_m3,
            "t_e_ev": t_e_ev,
            "debye_um": debye_m * 1.0e6,
            "sheath_eval_window_debye": 6.0,
        },
        "rows": rows,
    }


def format_markdown(report: dict[str, Any]) -> str:
    """Format benchmark report as publication-ready Markdown tables."""
    lines: list[str] = []
    pb = report["poisson_boltzmann_sheath"]
    pb_p = pb["params"]
    lines.append("# T2.2 Stretched-Mesh Wall-Sheath Convergence Benchmark")
    lines.append("")
    lines.append(
        f"**Suite A: Nonlinear Cylindrical Poisson-Boltzmann Sheath** "
        f"(`R = {pb_p['radius_mm']:.1f} mm`, `n0 = {pb_p['n0_m3']:.2e} m^-3`, "
        f"`Te = {pb_p['t_e_ev']:.1f} eV`, `lambda_D = {pb_p['debye_um']:.1f} um`, "
        f"`phi_wall = {pb_p['phi_wall_v']:.1f} V`)"
    )
    lines.append("")
    lines.append(
        "| Case | `nr` | `beta_r` | Wall `dr` (um) | `dr_wall / lambda_D` | "
        "Sheath L2 Err (V) | Sheath Linf Err (V) | L2 Reduction vs Coarse | Wall `E_r` Err (%) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in pb["rows"]:
        red = f"{row['error_reduction_vs_coarse']:.2f}x" if row["error_reduction_vs_coarse"] is not None else "ref"
        lines.append(
            f"| `{row['case']}` | {row['nr']} | {row['beta_r']:.1f} | "
            f"{row['wall_dr_um']:.2f} | {row['wall_dr_over_debye']:.2f} | "
            f"{row['sheath_l2_err_v']:.4e} | {row['sheath_linf_err_v']:.4e} | "
            f"{red} | {row['wall_efield_rel_err_pct']:.3f}% |"
        )

    pic = report["pic2d_gpu_sheath"]
    pic_p = pic["params"]
    lines.append("")
    lines.append(
        f"**Suite B: 2D Axisymmetric GPU PIC Wall-Sheath Formation (`WarpBackend`)** "
        f"(`device = {pic_p['device']}`, `steps = {pic_p['steps']}`, "
        f"`N_p = {pic_p['n_particles']}`, `lambda_D = {pic_p['debye_um']:.1f} um`)"
    )
    lines.append("")
    lines.append(
        "| Case | `nr` | `beta_r` | Wall `dr` (um) | `dr_wall / lambda_D` | "
        "Sheath Drop (V) | Sheath L2 Err (V) | L2 Reduction | `|dQ/Q|` | Graph Recaptures | Wall Time (s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in pic["rows"]:
        red = f"{row['error_reduction_vs_coarse']:.2f}x" if row["error_reduction_vs_coarse"] is not None else "ref"
        lines.append(
            f"| `{row['case']}` | {row['nr']} | {row['beta_r']:.1f} | "
            f"{row['wall_dr_um']:.2f} | {row['wall_dr_over_debye']:.2f} | "
            f"{row['sheath_drop_v']:.4f} | {row['sheath_l2_err_v']:.4e} | "
            f"{red} | {row['rel_charge_conservation_err']:.2e} | "
            f"{row['graph_recaptures_post_warmup']} (tot {row['graph_captures']}) | "
            f"{row['wall_time_s']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if device_available("cuda:0"):
        return "cuda:0"
    if device_available("cpu"):
        return "cpu"
    raise RuntimeError("NVIDIA Warp is required for bench_paper_sheath_convergence.py")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark cylindrical wall-sheath convergence on stretched vs uniform meshes."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast paper/CI configuration (120 PIC steps, 32768 particles, beta=2.5).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Warp execution device: auto, cuda:0, or cpu (default: auto).",
    )
    parser.add_argument(
        "--betas",
        default="",
        help="Comma-separated radial stretch strengths (default: '2.5,3.5' full, '2.5' quick).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path for structured JSON results.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional output path for Markdown summary table.",
    )
    args = parser.parse_args()

    device = _select_device(args.device)
    if args.betas.strip():
        betas = [float(x.strip()) for x in args.betas.split(",") if x.strip()]
    else:
        betas = [2.5] if args.quick else [2.5, 3.5]

    pb_betas = sorted(set(betas + [2.5, 3.5]))
    steps = 120 if args.quick else 240
    n_particles = 32768 if args.quick else 65536

    t_start = time.perf_counter()
    pb_suite = run_boltzmann_sheath_suite(pb_betas)
    pic_suite = run_pic_sheath_suite(
        betas,
        device=device,
        steps=steps,
        n_particles=n_particles,
    )
    total_s = time.perf_counter() - t_start

    report: dict[str, Any] = {
        "benchmark": "t2_2_stretched_mesh_sheath_convergence",
        "mode": "quick" if args.quick else "full",
        "device": device,
        "total_wall_time_s": total_s,
        "poisson_boltzmann_sheath": pb_suite,
        "pic2d_gpu_sheath": pic_suite,
    }
    md_text = format_markdown(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text + "\n", encoding="utf-8")

    print(md_text)
    print("```json")
    print(json.dumps(report, indent=2))
    print("```")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
