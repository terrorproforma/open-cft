"""Benchmark H2: SPT-100 Annular Hall Thruster Axisymmetric 2D-rz PIC-MCC / Exact ECsim-MG CLI.

Runs the nominal Fakel SPT-100 operating point (300 V, 5.0 mg/s Xe, BN ceramic inner
and outer channel walls, B_r,max = 20 mT radial magnetic lens) natively on Open-CFT's
full GPU/CPU PIC-MCC + Exact ECsim-MG + TSC + Spatial Neutrals + BN Dielectric +
SCL SEE + Local ECDI + Sputtering stack, and compares against published experimental
LIF axial Xe+ velocity and global thrust/current/Isp data (Sankovic et al. 1993;
Hargus & Cappelli 2001; MacDonald-Tenenbaum et al. 2019).

Exports:
  * ``--output-json``: Full machine-readable benchmark telemetry & LIF comparison
  * ``--output-md``:   Publication-grade Markdown summary & experimental comparison table
  * ``--output-snapshot``: Full 2D ``(nr+1, nz+1)`` ``.npz`` arrays + centerline LIF profiles
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODERN_DIR = REPO_ROOT / "modern"
if str(MODERN_DIR / "src") not in sys.path:
    sys.path.insert(0, str(MODERN_DIR / "src"))
if str(MODERN_DIR) not in sys.path:
    sys.path.insert(0, str(MODERN_DIR))

from cft_revival.pic2d.annular_hall import (  # noqa: E402
    DEFAULT_SPT100_SPEC,
    SPT100_EXPERIMENTAL_REF,
    SPT100_LIF_VIZ_KM_S,
    SPT100_LIF_Z_MM,
    SPT100Spec,
    build_spt100_pic_config,
    compare_global_performance,
    compare_lif_axial_profile,
    extract_spt100_2d_diagnostics,
    load_spt100_cross_sections,
    normalize_annular_neutral_feed,
    verify_divergence_free,
)
from cft_revival.pic2d.poisson import (  # noqa: E402
    apply_operator,
    induced_backing_charge_c,
    induced_electrode_charge_c,
)
from cft_revival.pic2d.simulation import Simulation  # noqa: E402

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional in CPU-only environments
    wp = None  # type: ignore[assignment]

SCHEMA_VERSION = "open-cft.paper-spt100-annular.v1"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _collect_hardware_metadata(device: str) -> dict[str, Any]:
    git_sha = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_sha = None
    gpu_name = None
    warp_version = None
    cuda_available = False
    if wp is not None:
        warp_version = getattr(wp, "__version__", None)
        try:
            wp.init()
            cuda_available = bool(wp.is_cuda_available())
            if cuda_available:
                gpu_name = str(wp.get_cuda_device().name)
        except Exception:
            cuda_available = False
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_sha": git_sha,
        "warp_version": warp_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "requested_device": device,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _check_particle_confinement(sim: Simulation, state: Any, spec: SPT100Spec) -> dict[str, Any]:
    """Verify every live electron and ion lies strictly inside ``masks.plasma_cell``."""

    grid = sim.config.grid
    masks = sim.masks
    tol = 1.0e-9
    out: dict[str, Any] = {}
    for label, p in (("electrons", state.electrons), ("ions", state.ions)):
        if p.count == 0:
            out[label] = {"count": 0, "outside_plasma_cells": 0, "channel_inner_violations": 0}
            continue
        i = np.clip(np.floor(p.r_m / grid.dr_m).astype(np.int64), 0, grid.radial_cells - 1)
        j = np.clip(np.floor((p.z_m - grid.geometry.z_min_m) / grid.dz_m).astype(np.int64), 0, grid.axial_cells - 1)
        in_plasma = masks.plasma_cell[i, j]
        in_channel = p.z_m < (spec.channel_length_m - tol)
        inner_viol = in_channel & (p.r_m < spec.inner_bore_radius_m - tol)
        out[label] = {
            "count": int(p.count),
            "outside_plasma_cells": int(np.count_nonzero(~in_plasma)),
            "channel_inner_violations": int(np.count_nonzero(inner_viol)),
            "r_min_mm": float(np.min(p.r_m) * 1.0e3),
            "r_max_mm": float(np.max(p.r_m) * 1.0e3),
            "z_min_mm": float(np.min(p.z_m) * 1.0e3),
            "z_max_mm": float(np.max(p.z_m) * 1.0e3),
        }
    return out


def _render_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    perf = report["performance"]
    g = report["global_comparison"]
    lif = report["lif_comparison"]
    walls = report["wall_telemetry"]
    mag = report["magnetic_field"]

    lines = [
        "# Open-CFT Benchmark H2: SPT-100 Annular Hall Thruster (2D-rz)",
        "",
        f"- **Timestamp (UTC):** `{hw['timestamp_utc']}`",
        f"- **Device:** `{report['run']['backend']}` ({hw.get('gpu_name') or hw['platform']})",
        f"- **Mesh:** `{report['grid']['radial_cells']} x {report['grid']['axial_cells']}` "
        f"(`dr = dz = {report['grid']['dr_mm']:.3f} mm`, annular `R_in = 35 mm`, `R_out = 50 mm`, `L_ch = 25 mm`, BN `eps_r = 4.5`)",
        f"- **Duration:** `{report['run']['duration_us']:.3f} us` (`{report['run']['total_steps']}` steps @ `dt = {report['run']['dt_ps']:.1f} ps`)",
        f"- **Throughput (post-warmup):** `{perf['measured_steps_per_sec']:.1f} steps/s` "
        f"(`{perf['ms_per_step']:.3f} ms/step`, `{perf['particles_steps_per_sec']:.3e} particle-steps/s`, "
        f"`{perf['post_warmup_graph_recaptures']}` post-warmup CUDA graph recaptures)",
        "",
        "## Global Performance vs Published SPT-100 Data (300 V, 5.0 mg/s Xe)",
        "",
        "| Metric | Open-CFT (SPT-100) | Published Exp. | Published Range |",
        "| --- | ---: | ---: | --- |",
        f"| Thrust, Exit Flux (mN) | {g['sim_thrust_mn']:.2f} | {g['exp_thrust_mn']:.1f} | {g['exp_thrust_range_mn'][0]:.0f}--{g['exp_thrust_range_mn'][1]:.0f} mN |",
        f"| Thrust, JxB Balance (mN) | {g.get('sim_thrust_balance_mn', 0.0):.2f} | {g['exp_thrust_mn']:.1f} | {g['exp_thrust_range_mn'][0]:.0f}--{g['exp_thrust_range_mn'][1]:.0f} mN |",
        f"| Discharge Current (A) | {g['sim_discharge_current_a']:.2f} | {g['exp_discharge_current_a']:.2f} | {g['exp_discharge_current_range_a'][0]:.1f}--{g['exp_discharge_current_range_a'][1]:.1f} A |",
        f"| Anode Isp (s) | {g['sim_anode_isp_s']:.1f} | {g['exp_anode_isp_s']:.0f} | {g['exp_anode_isp_range_s'][0]:.0f}--{g['exp_anode_isp_range_s'][1]:.0f} s |",
        f"| Anode Efficiency | {g['sim_anode_efficiency'] * 100.0:.1f}% | {g['exp_anode_efficiency'] * 100.0:.1f}% | 45--52% |",
        f"| Exit-Plane `v_iz` (km/s) | {lif['exit_plane_v_iz_km_s']:.2f} | {lif['exp_exit_plane_v_iz_km_s']:.1f} | Hargus & Cappelli (2001) |",
        f"| Plume `v_iz` @ 45 mm (km/s) | {lif['plume_v_iz_km_s']:.2f} | {lif['exp_plume_v_iz_km_s']:.1f} | MacDonald-Tenenbaum (2019) |",
        f"| Effective Accel. Voltage (V) | {lif['effective_accel_voltage_v']:.1f} | ~200 | `0.5 m_Xe v_iz^2 / e` |",
        "",
        "## Centerline Axial Xe+ Velocity vs Experimental LIF (`r = 42.5 mm`)",
        "",
        "| `z` (mm) | Exp. LIF `v_iz` (km/s) | Open-CFT `v_iz` (km/s) | Diff (km/s) |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for st in lif["stations"]:
        lines.append(
            f"| {st['z_mm']:.1f} | {st['exp_v_iz_km_s']:.2f} | {st['sim_v_iz_km_s']:.2f} | {st['diff_km_s']:+.2f} |"
        )
    lines.extend(
        [
            "",
            f"- **LIF RMSE:** `{lif['rmse_km_s']:.2f} km/s`, **MAE:** `{lif['mae_km_s']:.2f} km/s`, **Peak `v_iz`:** `{lif['peak_v_iz_km_s']:.2f} km/s`",
            "",
            "## Annular BN Dielectric Wall & Verification Checks",
            "",
            f"- **Magnetic `div(B)` Stokes Flux Relative Error:** `{mag['divergence_check']['max_stokes_flux_rel']:.3e}`",
            f"- **Inner BN Wall (`r = 35 mm`):** `Q = {walls['inner_wall_total_charge_c']:.3e} C` "
            f"(`{walls['inner_wall_nonzero_nodes']}` charged nodes, mean `phi = {walls['inner_wall_mean_phi_v']:.1f} V`)",
            f"- **Outer BN Wall (`r = 50 mm`):** `Q = {walls['outer_wall_total_charge_c']:.3e} C` "
            f"(`{walls['outer_wall_nonzero_nodes']}` charged nodes, mean `phi = {walls['outer_wall_mean_phi_v']:.1f} V`)",
            f"- **Gauss Law Closure Relative Residual:** `{report['verification']['gauss_law_rel_residual']:.3e}`",
            f"- **Backing & Grounded Conductor Max `|phi|`:** `{report['verification']['backing_max_abs_v']:.3e} V`",
            f"- **Particle Confinement Violations:** `e = {report['verification']['confinement']['electrons']['outside_plasma_cells']}`, "
            f"`Xe+ = {report['verification']['confinement']['ions']['outside_plasma_cells']}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_spt100_benchmark(
    *,
    duration_us: float = 10.0,
    dt_ps: float = 10.0,
    grid_scale: float = 2.0,
    target_pairs: int = 200_000,
    device: str = "cuda",
    seed: int = 100,
    series_interval_steps: int = 200,
    device_sync_steps: int = 50,
    step_graph: bool = True,
    shape_order: int = 2,
    enable_see: bool = True,
    enable_local_ecdi: bool = True,
    enable_sputtering: bool = True,
    enable_spatial_neutrals: bool = True,
    neutral_time_acceleration: float = 50.0,
    enable_resampling: bool = False,
    resampling_interval_steps: int = 2000,
    resampling_target_ppc_max: int = 128,
    output_json: Path | None = None,
    output_md: Path | None = None,
    output_snapshot: Path | None = None,
    spec: SPT100Spec = DEFAULT_SPT100_SPEC,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the SPT-100 axisymmetric 2D-rz benchmark and optionally write artifacts."""

    if device not in ("cuda", "cpu"):
        raise ValueError("device must be 'cuda' or 'cpu'")
    backend_name = "warp-cuda" if device == "cuda" else "cpu"
    dt_s = float(dt_ps) * 1.0e-12
    total_steps = max(series_interval_steps, int(round(duration_us * 1.0e-6 / dt_s)))
    # Round total_steps to a multiple of series_interval_steps for clean cadence alignment
    if total_steps % series_interval_steps != 0:
        total_steps = ((total_steps // series_interval_steps) + 1) * series_interval_steps

    warmup_steps = min(max(4 * series_interval_steps, 400), max(series_interval_steps, total_steps // 2))
    if warmup_steps >= total_steps:
        warmup_steps = min(series_interval_steps, total_steps // 2)
    measured_steps = total_steps - warmup_steps

    cfg, field_map, psi = build_spt100_pic_config(
        spec,
        grid_scale=grid_scale,
        dt_s=dt_s,
        target_pairs=target_pairs,
        seed=seed,
        series_interval_steps=series_interval_steps,
        device_sync_steps=device_sync_steps,
        use_exact_ecsim=True,
        shape_order=shape_order,
        enable_spatial_neutrals=enable_spatial_neutrals,
        neutral_time_acceleration=neutral_time_acceleration,
        enable_see=enable_see,
        enable_local_ecdi=enable_local_ecdi,
        enable_sputtering=enable_sputtering,
        enable_resampling=enable_resampling,
        resampling_interval_steps=resampling_interval_steps,
        resampling_target_ppc_max=resampling_target_ppc_max,
    )
    div_check = verify_divergence_free(cfg.grid, psi, field_map.b_r_t, field_map.b_z_t)
    xs_e = load_spt100_cross_sections()

    sim = Simulation(
        cfg,
        field_map,
        cross_sections=xs_e,
        backend=backend_name,  # type: ignore[arg-type]
        step_graph=bool(step_graph and device == "cuda"),
    )
    orig_feed_sum = normalize_annular_neutral_feed(sim)

    if verbose:
        print(
            f"[SPT-100] backend={backend_name} grid={cfg.grid.radial_cells}x{cfg.grid.axial_cells} "
            f"(dr={cfg.grid.dr_m*1e3:.3f}mm) dt={dt_ps:.1f}ps total_steps={total_steps} "
            f"({total_steps*dt_s*1e6:.3f} us) target_pairs={target_pairs} "
            f"macro_weight={cfg.macro_weight:.3e} orig_feed_share_sum={orig_feed_sum:.4f}",
            flush=True,
        )

    # Phase 1: Warmup (triggers CUDA graph capture & initial plasma relaxation)
    t_warm0 = time.perf_counter()
    if warmup_steps > 0:
        sim.run(warmup_steps)
    t_warm_s = time.perf_counter() - t_warm0
    captures_after_warmup = int(getattr(sim.backend, "graph_captures", 0))

    # Phase 2: Measured production stepping (chunked for progress logging & late-window averaging)
    chunk_steps = max(series_interval_steps, min(5000, max(series_interval_steps, measured_steps // 8)))
    if chunk_steps % series_interval_steps != 0:
        chunk_steps = ((chunk_steps // series_interval_steps) + 1) * series_interval_steps
    remaining = measured_steps
    accum_start = warmup_steps + int(0.6 * measured_steps)

    # Time-average 2D velocity/potential snapshots across the final 30% of chunks for clean LIF stats
    snap_accum_count = 0
    snap_viz_accum = np.zeros(cfg.grid.node_shape, dtype=np.float64)
    snap_ni_accum = np.zeros(cfg.grid.node_shape, dtype=np.float64)
    snap_phi_accum = np.zeros(cfg.grid.node_shape, dtype=np.float64)
    snap_ne_accum = np.zeros(cfg.grid.node_shape, dtype=np.float64)
    snap_te_accum = np.zeros(cfg.grid.node_shape, dtype=np.float64)

    t_meas0 = time.perf_counter()
    state = sim.state
    while remaining > 0:
        step_batch = min(chunk_steps, remaining)
        state = sim.run(step_batch)
        remaining -= step_batch

        diag_cur = extract_spt100_2d_diagnostics(
            sim.masks, state, field_map, psi, macro_weight=cfg.macro_weight, spec=spec
        )
        if state.step >= accum_start or remaining == 0:
            snap_accum_count += 1
            snap_phi_accum += diag_cur["phi_v"]
            snap_ne_accum += diag_cur["n_e_m3"]
            snap_ni_accum += diag_cur["n_i_m3"]
            snap_te_accum += diag_cur["t_e_ev"]
            snap_viz_accum += diag_cur["n_i_m3"] * diag_cur["v_iz_kms"]

        if verbose:
            rec = sim.series[-1]
            cl = diag_cur["centerline"]
            phi_exit = float(np.interp(25.0, cl["z_mm"], cl["phi_v"]))
            phi_plume = float(np.interp(45.0, cl["z_mm"], cl["phi_v"]))
            viz_exit = float(np.interp(25.0, cl["z_mm"], cl["v_iz_kms"]))
            viz_plume = float(np.interp(45.0, cl["z_mm"], cl["v_iz_kms"]))
            id_a = float(rec.currents_a.get("discharge_a", 0.0))
            f_mn = float(rec.momentum.get("thrust_total_n", 0.0) * 1.0e3) if rec.momentum else 0.0
            print(
                f"  step={state.step:6d} t={state.time_s*1e6:6.3f}us "
                f"e={state.electrons.count:6d} i={state.ions.count:6d} "
                f"Id={id_a:5.2f}A F={f_mn:5.1f}mN "
                f"phi(25/45)={phi_exit:5.1f}/{phi_plume:5.1f}V "
                f"viz(25/45)={viz_exit:4.1f}/{viz_plume:4.1f}km/s",
                flush=True,
            )

    t_meas_s = time.perf_counter() - t_meas0
    captures_final = int(getattr(sim.backend, "graph_captures", 0))
    post_warmup_recaptures = max(0, captures_final - captures_after_warmup)

    # Final 2D diagnostics (blending averaged late-window moments when multiple late samples exist)
    diag = extract_spt100_2d_diagnostics(
        sim.masks, state, field_map, psi, macro_weight=cfg.macro_weight, spec=spec
    )
    if snap_accum_count > 1:
        avg_phi = snap_phi_accum / float(snap_accum_count)
        avg_ne = snap_ne_accum / float(snap_accum_count)
        avg_ni = snap_ni_accum / float(snap_accum_count)
        avg_te = snap_te_accum / float(snap_accum_count)
        with np.errstate(divide="ignore", invalid="ignore"):
            avg_viz = np.where(snap_ni_accum > 0.0, snap_viz_accum / np.where(snap_ni_accum > 0.0, snap_ni_accum, 1.0), 0.0)
        diag["phi_v"] = avg_phi
        diag["n_e_m3"] = avg_ne
        diag["n_i_m3"] = avg_ni
        diag["t_e_ev"] = avg_te
        diag["v_iz_kms"] = avg_viz

        i_in = int(round(spec.inner_bore_radius_m / cfg.grid.dr_m))
        i_out = int(round(spec.outer_bore_radius_m / cfg.grid.dr_m))
        i_mid = int(round(spec.midline_radius_m / cfg.grid.dr_m))
        band = slice(max(i_in + 1, i_mid - 1), min(i_out - 1, i_mid + 1) + 1)
        ni_b = avg_ni[band, :]
        ni_bsum = np.sum(ni_b, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            cl_viz = np.where(
                ni_bsum > 0.0,
                np.sum(ni_b * avg_viz[band, :], axis=0) / np.where(ni_bsum > 0.0, ni_bsum, 1.0),
                0.0,
            )
        diag["centerline"]["phi_v"] = np.mean(avg_phi[band, :], axis=0)
        diag["centerline"]["e_z_v_m"] = -np.gradient(diag["centerline"]["phi_v"], cfg.grid.dz_m)
        diag["centerline"]["n_e_m3"] = np.mean(avg_ne[band, :], axis=0)
        diag["centerline"]["n_i_m3"] = np.mean(avg_ni[band, :], axis=0)
        diag["centerline"]["t_e_ev"] = np.mean(avg_te[band, :], axis=0)
        diag["centerline"]["v_iz_kms"] = cl_viz

    # Late-window averaged global metrics from series records
    late_records = [r for r in sim.series if r.step >= accum_start] or sim.series[-max(1, len(sim.series) // 4) :]
    mean_id_a = float(np.mean([r.currents_a.get("discharge_a", 0.0) for r in late_records]))
    mean_beam_a = float(np.mean([r.currents_a.get("exit_ion_beam_a", 0.0) for r in late_records]))
    mean_see_y = float(
        np.mean([r.see.get("interval_effective_yield", 0.0) for r in late_records if r.see is not None])
    ) if any(r.see is not None for r in late_records) else 0.0
    thrust_samples_mn = [
        float(r.momentum.get("thrust_total_n", 0.0) * 1.0e3)
        for r in late_records
        if r.momentum is not None
    ]
    thrust_bal_samples_mn = [
        float(r.momentum.get("thrust_balance_n", 0.0) * 1.0e3)
        for r in late_records
        if r.momentum is not None
    ]
    mean_thrust_mn = float(np.mean(thrust_samples_mn)) if thrust_samples_mn else 0.0
    mean_thrust_bal_mn = float(np.mean(thrust_bal_samples_mn)) if thrust_bal_samples_mn else 0.0

    # Verification checks on final state
    confinement = _check_particle_confinement(sim, state, spec)
    phi_live = np.asarray(state.phi_v, dtype=np.float64)
    q_anode, q_exit = induced_electrode_charge_c(sim.masks, phi_live)
    q_back = induced_backing_charge_c(sim.masks, phi_live)
    flux_all = apply_operator(sim.masks, phi_live)
    q_unknown_from_field = float(flux_all[sim.masks.unknown_node].sum())
    gauss_scale = max(abs(q_anode), abs(q_exit), abs(q_back), abs(q_unknown_from_field), 1.0e-30)
    gauss_rel_res = abs(q_unknown_from_field + q_anode + q_exit + q_back) / gauss_scale
    backing_max_v = float(np.max(np.abs(phi_live[sim.masks.backing_node]))) if sim.masks.backing_node.any() else 0.0
    anode_err_v = float(np.max(np.abs(phi_live[sim.masks.anode_node] - spec.discharge_voltage_v)))
    exit_max_v = float(np.max(np.abs(phi_live[sim.masks.exit_node])))

    lif_cmp = compare_lif_axial_profile(diag["centerline"]["z_mm"], diag["centerline"]["v_iz_kms"])
    global_cmp = compare_global_performance(
        thrust_mn=mean_thrust_mn,
        discharge_current_a=mean_id_a,
        anode_mass_flow_kg_s=spec.anode_mass_flow_kg_s,
        discharge_voltage_v=spec.discharge_voltage_v,
    )
    global_cmp["sim_thrust_balance_mn"] = mean_thrust_bal_mn
    global_cmp["sim_exit_ion_beam_a"] = mean_beam_a
    global_cmp["sim_see_effective_yield"] = mean_see_y

    total_particles_final = int(state.electrons.count + state.ions.count)
    steps_per_sec = float(measured_steps) / max(t_meas_s, 1.0e-9)
    ms_per_step = 1.0e3 / max(steps_per_sec, 1.0e-9)
    psteps_per_sec = steps_per_sec * float(max(total_particles_final, 1))

    walls = diag["walls"]
    wall_telemetry = {
        "inner_wall_total_charge_c": walls["inner_wall_total_charge_c"],
        "outer_wall_total_charge_c": walls["outer_wall_total_charge_c"],
        "inner_wall_nonzero_nodes": walls["inner_wall_nonzero_nodes"],
        "outer_wall_nonzero_nodes": walls["outer_wall_nonzero_nodes"],
        "inner_wall_mean_phi_v": float(np.mean(walls["inner_wall_phi_v"])),
        "outer_wall_mean_phi_v": float(np.mean(walls["outer_wall_phi_v"])),
        "inner_wall_min_phi_v": float(np.min(walls["inner_wall_phi_v"])),
        "outer_wall_min_phi_v": float(np.min(walls["outer_wall_phi_v"])),
    }

    neutral_residuals = [
        abs(float(r.neutral.get("interval_ledger_residual_atoms", 0.0)))
        for r in sim.series
        if r.neutral is not None
    ]
    max_neutral_res = max(neutral_residuals) if neutral_residuals else 0.0
    neutral_atoms_final = (
        float(sim.series[-1].neutral.get("atoms_ground", 0.0))
        if sim.series and sim.series[-1].neutral is not None
        else 0.0
    )

    series_summary = [
        {
            "step": int(r.step),
            "time_us": float(r.time_s * 1.0e6),
            "electrons": int(r.electrons),
            "ions": int(r.ions),
            "discharge_a": float(r.currents_a.get("discharge_a", 0.0)),
            "exit_ion_beam_a": float(r.currents_a.get("exit_ion_beam_a", 0.0)),
            "thrust_mn": float(r.momentum.get("thrust_total_n", 0.0) * 1.0e3) if r.momentum else 0.0,
            "thrust_balance_mn": float(r.momentum.get("thrust_balance_n", 0.0) * 1.0e3) if r.momentum else 0.0,
            "phi_min_v": float(r.phi_min_v),
            "phi_max_v": float(r.phi_max_v),
        }
        for r in sim.series
    ]

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "hardware": _collect_hardware_metadata(device),
        "spec": spec.to_dict(),
        "experimental_reference": SPT100_EXPERIMENTAL_REF,
        "grid": {
            "radial_cells": cfg.grid.radial_cells,
            "axial_cells": cfg.grid.axial_cells,
            "dr_mm": cfg.grid.dr_m * 1.0e3,
            "dz_mm": cfg.grid.dz_m * 1.0e3,
            "plasma_cells": int(np.count_nonzero(sim.masks.plasma_cell)),
            "dielectric_cells": int(np.count_nonzero(sim.masks.dielectric_cell)),
            "unknown_nodes": sim.masks.unknown_count,
            "channel_volume_m3": sim.masks.channel_volume_m3,
            "plasma_volume_m3": sim.masks.plasma_volume_m3,
        },
        "magnetic_field": {
            "peak_br_t": float(spec.peak_br_t),
            "max_b_domain_t": field_map.max_b_t,
            "divergence_check": div_check,
        },
        "run": {
            "backend": backend_name,
            "duration_us": float(state.time_s * 1.0e6),
            "dt_ps": float(dt_ps),
            "total_steps": int(state.step),
            "warmup_steps": int(warmup_steps),
            "measured_steps": int(measured_steps),
            "seed": int(seed),
            "macro_weight": float(cfg.macro_weight),
            "shape_order": int(shape_order),
            "exact_ecsim": True,
            "see_enabled": bool(enable_see),
            "local_ecdi_enabled": bool(enable_local_ecdi),
            "sputtering_enabled": bool(enable_sputtering),
            "spatial_neutrals_enabled": bool(enable_spatial_neutrals),
            "orig_annular_feed_share_sum": float(orig_feed_sum),
            "final_electrons": int(state.electrons.count),
            "final_ions": int(state.ions.count),
            "final_total_particles": total_particles_final,
        },
        "performance": {
            "warmup_wall_s": float(t_warm_s),
            "measured_wall_s": float(t_meas_s),
            "total_wall_s": float(t_warm_s + t_meas_s),
            "measured_steps_per_sec": steps_per_sec,
            "ms_per_step": ms_per_step,
            "particles_steps_per_sec": psteps_per_sec,
            "ns_per_particle_step": 1.0e9 / max(psteps_per_sec, 1.0),
            "graph_captures_after_warmup": captures_after_warmup,
            "graph_captures_final": captures_final,
            "post_warmup_graph_recaptures": post_warmup_recaptures,
        },
        "global_comparison": global_cmp,
        "lif_comparison": lif_cmp,
        "wall_telemetry": wall_telemetry,
        "centerline_profiles": {
            "z_mm": diag["centerline"]["z_mm"].tolist(),
            "phi_v": diag["centerline"]["phi_v"].tolist(),
            "e_z_v_m": diag["centerline"]["e_z_v_m"].tolist(),
            "n_e_m3": diag["centerline"]["n_e_m3"].tolist(),
            "n_i_m3": diag["centerline"]["n_i_m3"].tolist(),
            "t_e_ev": diag["centerline"]["t_e_ev"].tolist(),
            "v_iz_kms": diag["centerline"]["v_iz_kms"].tolist(),
            "b_r_t": diag["centerline"]["b_r_t"].tolist(),
        },
        "verification": {
            "all_finite": bool(
                np.isfinite(phi_live).all()
                and np.isfinite(diag["n_e_m3"]).all()
                and np.isfinite(diag["n_i_m3"]).all()
                and np.isfinite(diag["v_iz_kms"]).all()
            ),
            "gauss_law_rel_residual": float(gauss_rel_res),
            "backing_max_abs_v": backing_max_v,
            "anode_max_err_v": anode_err_v,
            "exit_max_abs_v": exit_max_v,
            "max_neutral_ledger_residual_atoms": max_neutral_res,
            "neutral_ledger_rel_residual": max_neutral_res / max(neutral_atoms_final, 1.0),
            "confinement": confinement,
        },
        "series": series_summary,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(_render_markdown(report), encoding="utf-8")
    if output_snapshot is not None:
        output_snapshot.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_snapshot,
            r_mm=diag["r_mm"],
            z_mm=diag["z_mm"],
            phi_v=diag["phi_v"],
            n_e_m3=diag["n_e_m3"],
            n_i_m3=diag["n_i_m3"],
            t_e_ev=diag["t_e_ev"],
            v_iz_kms=diag["v_iz_kms"],
            v_ir_kms=diag["v_ir_kms"],
            b_r_t=diag["b_r_t"],
            b_z_t=diag["b_z_t"],
            psi=diag["psi"],
            plasma_mask=diag["plasma_mask"],
            dielectric_mask=diag["dielectric_mask"],
            centerline_z_mm=diag["centerline"]["z_mm"],
            centerline_phi_v=diag["centerline"]["phi_v"],
            centerline_ez_v_m=diag["centerline"]["e_z_v_m"],
            centerline_ne_m3=diag["centerline"]["n_e_m3"],
            centerline_ni_m3=diag["centerline"]["n_i_m3"],
            centerline_te_ev=diag["centerline"]["t_e_ev"],
            centerline_viz_kms=diag["centerline"]["v_iz_kms"],
            centerline_br_t=diag["centerline"]["b_r_t"],
            lif_z_mm=SPT100_LIF_Z_MM,
            lif_viz_kms=SPT100_LIF_VIZ_KM_S,
            wall_z_channel_mm=walls["z_channel_mm"],
            inner_wall_phi_v=walls["inner_wall_phi_v"],
            outer_wall_phi_v=walls["outer_wall_phi_v"],
            inner_wall_charge_c=walls["inner_wall_charge_c"],
            outer_wall_charge_c=walls["outer_wall_charge_c"],
        )

    if verbose:
        print(
            f"[SPT-100 DONE] {steps_per_sec:.1f} steps/s ({ms_per_step:.3f} ms/step, "
            f"{psteps_per_sec:.2e} p-steps/s) | recaptures={post_warmup_recaptures} | "
            f"Gauss rel={gauss_rel_res:.2e} | inner/outer Q="
            f"{walls['inner_wall_total_charge_c']:.2e}/{walls['outer_wall_total_charge_c']:.2e} C | "
            f"v_iz(25/45 mm)={lif_cmp['exit_plane_v_iz_km_s']:.2f}/{lif_cmp['plume_v_iz_km_s']:.2f} km/s "
            f"(peak {lif_cmp['peak_v_iz_km_s']:.2f} km/s)",
            flush=True,
        )
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open-CFT Benchmark H2: SPT-100 Annular Hall Thruster 2D-rz PIC-MCC / Exact ECsim-MG",
    )
    parser.add_argument("--duration-us", type=float, default=None, help="Simulated duration in microseconds (default: 10.0, or 1.2 with --quick)")
    parser.add_argument("--dt-ps", type=float, default=10.0, help="Timestep in picoseconds (default: 10.0)")
    parser.add_argument("--grid-scale", type=float, default=None, help="Mesh scale relative to 1 mm (1.0=60x50, 2.0=120x100; default: 2.0, or 1.0 with --quick)")
    parser.add_argument("--target-pairs", type=int, default=None, help="Initial macro-particle pairs (default: 200000, or 25000 with --quick)")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Execution backend (default: cuda)")
    parser.add_argument("--quick", action="store_true", help="Fast smoke preset (60x50 mesh, ~50k particles, 1.2 us)")
    parser.add_argument("--seed", type=int, default=100, help="Deterministic RNG seed (default: 100)")
    parser.add_argument("--series-interval", type=int, default=200, help="Diagnostics cadence in steps (default: 200)")
    parser.add_argument("--device-sync", type=int, default=50, help="Device sync/compaction cadence in steps (default: 50)")
    parser.add_argument("--shape-order", type=int, choices=(1, 2), default=2, help="Particle shape order: 1=CIC, 2=TSC (default: 2)")
    parser.add_argument("--neutral-accel", type=float, default=50.0, help="Spatial neutral time acceleration factor (default: 50.0)")
    parser.add_argument("--resampling", action="store_true", help="Enable conservative N-to-2 particle merging / splitting")
    parser.add_argument("--resampling-interval", type=int, default=2000, help="Resampling cadence in steps when --resampling is set (default: 2000)")
    parser.add_argument("--resampling-ppc-max", type=int, default=128, help="Maximum particles per cell before conservative N-to-2 merging (default: 128)")
    parser.add_argument("--no-step-graph", action="store_true", help="Disable CUDA step graph capture")
    parser.add_argument("--no-see", action="store_true", help="Disable BN secondary electron emission")
    parser.add_argument("--no-ecdi", action="store_true", help="Disable local ECDI anomalous transport closure")
    parser.add_argument("--no-sputtering", action="store_true", help="Disable BN ceramic wall sputtering")
    parser.add_argument("--no-spatial-neutrals", action="store_true", help="Disable DSMC spatial neutrals (use static MCC background)")
    parser.add_argument("--output-json", type=Path, default=None, help="Path to write JSON benchmark report")
    parser.add_argument("--output-md", type=Path, default=None, help="Path to write Markdown summary table")
    parser.add_argument("--output-snapshot", type=Path, default=None, help="Path to write 2D .npz field/plasma snapshot")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress logs")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    duration_us = args.duration_us if args.duration_us is not None else (1.2 if args.quick else 10.0)
    grid_scale = args.grid_scale if args.grid_scale is not None else (1.0 if args.quick else 2.0)
    target_pairs = args.target_pairs if args.target_pairs is not None else (25_000 if args.quick else 200_000)

    run_spt100_benchmark(
        duration_us=duration_us,
        dt_ps=args.dt_ps,
        grid_scale=grid_scale,
        target_pairs=target_pairs,
        device=args.device,
        seed=args.seed,
        series_interval_steps=args.series_interval,
        device_sync_steps=args.device_sync,
        step_graph=not args.no_step_graph,
        shape_order=args.shape_order,
        enable_see=not args.no_see,
        enable_local_ecdi=not args.no_ecdi,
        enable_sputtering=not args.no_sputtering,
        enable_spatial_neutrals=not args.no_spatial_neutrals,
        neutral_time_acceleration=args.neutral_accel,
        enable_resampling=args.resampling,
        resampling_interval_steps=args.resampling_interval,
        resampling_target_ppc_max=args.resampling_ppc_max,
        output_json=args.output_json,
        output_md=args.output_md,
        output_snapshot=args.output_snapshot,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
