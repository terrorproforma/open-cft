"""Publication Benchmark & GCP H100 Campaign CLI for H1:
Charoy et al. (2019) PSST 28, 105010 LANDMARK 2D Axial-Azimuthal Hall Thruster PIC.

Runs Open-CFT's GPU-accelerated NVIDIA Warp engine
(:class:`~cft_revival.pic2d.landmark_hall_2d.LandmarkHall2DSolver`) on the
standardized Charoy et al. (2019) 2D3V Hall-thruster benchmark and compares
head-to-head against:

1. **7-Code LANDMARK Steady-State Consensus** (Charoy et al. 2019, PSST 28,
   105010, Figs. 5-7 & Table 2, averaged over ``t = 16-20 us``):
   - Peak ion density ``n_i ~ 3.7e17 m^-3`` at ``x ~ 0.65 cm``
   - Peak axial electric field ``E_x ~ 52-58 kV/m`` at ``x ~ 0.75 cm``
   - Peak electron temperature ``T_e ~ 52-58 eV``
   - Exit ion axial velocity ``v_ix ~ 16.5 km/s``
   - Discharge / anode electron current ``J_d ~ 315-345 A/m^2`` and cathode
     ion current ``J_{i,cath} ~ 260-290 A/m^2``
   - Spontaneous Electron Cyclotron Drift Instability (ECDI) azimuthal waves
     ``E_y,rms``
2. **Marks & Gorodetsky (2025) WarpX Single-GPU H100 Runtime**:
   - ``43.2 h`` standard (``36.0 h`` resampled) on 1x H100 for ``20 us``
     (``4,000,000`` steps at ``500 x 256``, ``dt = 5 ps``).

Supports both exact Charoy Table 1 ``--scheme explicit_cic`` and semi-implicit
``--scheme ecsim`` (larger ``--dt-ps`` / coarser grids).

Usage
-----
Fast GPU verification (~10-25 s on RTX 5090 / H100):
    python modern/scripts/bench_paper_charoy2019.py \\
        --device cuda --quick \\
        --output-json scratch/charoy2019_quick.json \\
        --output-md scratch/charoy2019_quick.md \\
        --output-snapshot scratch/charoy2019_quick.npz

Full 20 us LANDMARK production campaign on GCP H100:
    python modern/scripts/bench_paper_charoy2019.py \\
        --device cuda --nx 500 --ny 256 --ppc 100 \\
        --dt-ps 5.0 --duration-us 20.0 --scheme explicit_cic \\
        --output-json scratch/charoy2019_h100_20us.json \\
        --output-md scratch/charoy2019_h100_20us.md \\
        --output-snapshot scratch/charoy2019_h100_20us.npz
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Ensure ``modern/src`` is importable when invoked directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODERN_SRC = _REPO_ROOT / "modern" / "src"
if str(_MODERN_SRC) not in sys.path:
    sys.path.insert(0, str(_MODERN_SRC))

from cft_revival.pic2d.landmark_hall_2d import (
    CHAROY_2019_REF,
    LandmarkHall2DConfig,
    LandmarkHall2DSolver,
    LandmarkRunResult,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Charoy et al. (2019) PSST 28, 105010 LANDMARK 2D Hall Thruster PIC Benchmark (Open-CFT Warp GPU)."
    )
    parser.add_argument("--device", default="auto", help="Execution device: cuda, cpu, or auto (default: auto).")
    parser.add_argument("--nx", type=int, default=500, help="Axial cells Nx (default: 500, Charoy Table 1).")
    parser.add_argument("--ny", type=int, default=256, help="Azimuthal periodic cells Ny (default: 256, Charoy Table 1).")
    parser.add_argument("--ppc", type=int, default=100, help="Initial macro-particles per cell per species (default: 100).")
    parser.add_argument("--dt-ps", type=float, default=5.0, help="Time step in picoseconds (default: 5.0 ps).")
    parser.add_argument("--duration-us", type=float, default=20.0, help="Physical simulation duration in us (default: 20.0 us).")
    parser.add_argument("--steps", type=int, default=None, help="Explicit step count override (overrides --duration-us).")
    parser.add_argument(
        "--scheme",
        choices=("explicit_cic", "ecsim"),
        default="explicit_cic",
        help="Time-integration / field scheme: explicit_cic (Charoy Table 1) or ecsim (semi-implicit).",
    )
    parser.add_argument(
        "--injection-mode",
        choices=("charoy_anode", "quasi_neutral"),
        default="charoy_anode",
        help="Cathode electron injection balance rule (default: charoy_anode, Charoy 2019 Sec. 2.2).",
    )
    parser.add_argument("--ecsim-theta", type=float, default=0.5, help="ECsim implicitness theta in (0, 1] (default: 0.5).")
    parser.add_argument("--ecsim-pcg-iters", type=int, default=10, help="Fixed GPU PCG iterations per step for ecsim (default: 10).")
    parser.add_argument("--magnetize-ions", action="store_true", help="Include B_z Lorentz rotation on ions (default: unmagnetized per Charoy 2019 Sec. 2.1).")
    parser.add_argument("--diag-interval", type=int, default=None, help="Steps between diagnostic records (default: auto ~20-100 samples).")
    parser.add_argument("--compact-interval", type=int, default=256, help="Steps between GPU lazy-compaction / batch syncs (default: 256).")
    parser.add_argument("--capacity-factor", type=float, default=4.5, help="Initial particle buffer capacity multiplier (default: 4.5).")
    parser.add_argument("--avg-window-us", type=float, default=None, help="Steady-state averaging window at end of run in us (default: last 20%% of run).")
    parser.add_argument("--seed", type=int, default=2019, help="RNG seed (default: 2019).")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable whole-step CUDA Graph capture.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast GPU smoke/verification preset (nx=200, ny=64, ppc=32, dt=5 ps, 0.25 us = 50,000 steps on CUDA; 2,000 steps on CPU).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON telemetry report.")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional path to write Markdown comparison report.")
    parser.add_argument("--output-snapshot", type=Path, default=None, help="Optional path to write NPZ 2D snapshot + 1D axial profiles + history.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-interval progress lines.")
    return parser


def _detect_gpu_name(device_str: str) -> str:
    if not device_str.startswith("cuda"):
        return platform.processor() or "CPU"
    try:
        import warp as wp

        wp.init()
        dev = wp.get_device(device_str)
        return str(getattr(dev, "name", device_str))
    except (ImportError, RuntimeError, ValueError):
        return device_str


def _build_comparison_table(res: LandmarkRunResult) -> dict[str, Any]:
    ref = CHAROY_2019_REF["consensus_steady_state_16_20us"]
    s = res.summary

    def _in_range(val: float, lo_hi: list[float]) -> bool:
        return float(lo_hi[0]) <= float(val) <= float(lo_hi[1])

    return {
        "peak_ni_m3": {
            "open_cft": s["peak_ni_m3"],
            "charoy_2019_mean": ref["peak_ni_m3"],
            "charoy_2019_range": ref["peak_ni_range_m3"],
            "within_7code_band": _in_range(s["peak_ni_m3"], ref["peak_ni_range_m3"]),
        },
        "peak_ni_x_m": {
            "open_cft": s["peak_ni_x_m"],
            "charoy_2019_mean": ref["peak_ni_x_m"],
            "charoy_2019_range": ref["peak_ni_x_range_m"],
            "within_7code_band": _in_range(s["peak_ni_x_m"], ref["peak_ni_x_range_m"]),
        },
        "peak_ex_v_per_m": {
            "open_cft": s["peak_ex_v_per_m"],
            "charoy_2019_mean": ref["peak_ex_v_per_m"],
            "charoy_2019_range": ref["peak_ex_range_v_per_m"],
            "within_7code_band": _in_range(s["peak_ex_v_per_m"], ref["peak_ex_range_v_per_m"]),
        },
        "peak_ex_x_m": {
            "open_cft": s["peak_ex_x_m"],
            "charoy_2019_mean": ref["peak_ex_x_m"],
            "charoy_2019_range": ref["peak_ex_x_range_m"],
            "within_7code_band": _in_range(s["peak_ex_x_m"], ref["peak_ex_x_range_m"]),
        },
        "peak_te_ev": {
            "open_cft": s["peak_te_ev"],
            "charoy_2019_mean": ref["peak_te_ev"],
            "charoy_2019_range": ref["peak_te_range_ev"],
            "within_7code_band": _in_range(s["peak_te_ev"], ref["peak_te_range_ev"]),
        },
        "exit_vix_m_per_s": {
            "open_cft": s["exit_vix_m_per_s"],
            "charoy_2019_mean": ref["exit_vix_m_per_s"],
            "charoy_2019_range": ref["exit_vix_range_m_per_s"],
            "within_7code_band": _in_range(s["exit_vix_m_per_s"], ref["exit_vix_range_m_per_s"]),
        },
        "j_discharge_a_per_m2": {
            "open_cft": s["j_discharge_a_per_m2"],
            "charoy_2019_mean": ref["j_discharge_a_per_m2"],
            "charoy_2019_range": ref["j_discharge_range_a_per_m2"],
            "within_7code_band": _in_range(s["j_discharge_a_per_m2"], ref["j_discharge_range_a_per_m2"]),
        },
        "j_i_cath_a_per_m2": {
            "open_cft": s["j_i_cath_a_per_m2"],
            "charoy_2019_mean": ref["j_i_cath_a_per_m2"],
            "charoy_2019_range": ref["j_i_cath_range_a_per_m2"],
            "within_7code_band": _in_range(s["j_i_cath_a_per_m2"], ref["j_i_cath_range_a_per_m2"]),
        },
        "ey_rms_accel_v_per_m": {
            "open_cft": s["ey_rms_accel_v_per_m"],
            "charoy_2019_range": ref["ecdi_ey_rms_accel_range_v_per_m"],
            "within_7code_band": _in_range(s["ey_rms_accel_v_per_m"], ref["ecdi_ey_rms_accel_range_v_per_m"]),
        },
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    cfg = payload["config"]
    perf = payload["performance"]
    s = payload["summary"]
    ref = CHAROY_2019_REF["consensus_steady_state_16_20us"]
    wx = CHAROY_2019_REF["warpx_marks2025"]

    is_full_steady = float(perf["duration_us"]) >= 16.0 and int(cfg["nx"]) == 500 and int(cfg["ny"]) == 256
    regime_note = (
        "Full LANDMARK Table 1 steady-state run (t >= 16 us)."
        if is_full_steady
        else (
            f"Transient / reduced-scale run ({perf['duration_us']:.3f} us on "
            f"{cfg['nx']}x{cfg['ny']}, ppc={cfg['ppc']}); steady-state consensus "
            "requires ~16-20 us on 500x256."
        )
    )

    lines = [
        "# H1: Charoy et al. (2019) LANDMARK 2D Axial-Azimuthal Hall Thruster PIC Benchmark",
        "",
        f"- **Timestamp (UTC)**: `{payload['timestamp_utc']}`",
        f"- **Host / Hardware**: `{payload['hostname']}` — `{payload['hardware']}` (`{payload['device']}`)",
        f"- **Scheme**: `{cfg['scheme']}` | **Injection**: `{cfg['injection_mode']}` | **Grid**: `{cfg['nx']} x {cfg['ny']}` (`dx = {cfg['dx_m']*1e6:.1f} um`, `dy = {cfg['dy_m']*1e6:.1f} um`)",
        f"- **Parameters**: `ppc = {cfg['ppc']}`, `dt = {cfg['dt_s']*1e12:.2f} ps`, `steps = {perf['total_steps']:,}`, `duration = {perf['duration_us']:.3f} us`",
        f"- **Regime Note**: {regime_note}",
        "",
        "## Performance vs Marks & Gorodetsky (2025) WarpX H100",
        "",
        "| Metric | Open-CFT (NVIDIA Warp) | WarpX (Marks & Gorodetsky 2025, H100) |",
        "| --- | ---: | ---: |",
        f"| Wall-clock elapsed | {perf['elapsed_s']:.2f} s ({perf['elapsed_s']/3600.0:.4f} h) | {wx['h100_wall_time_hours']:.1f} h (20 us) / {wx['h100_resampled_wall_time_hours']:.1f} h (resampled) |",
        f"| Throughput | {perf['steps_per_sec']:,.1f} steps/s ({1e3/max(perf['steps_per_sec'],1e-9):.3f} ms/step) | ~25.7 steps/s (~38.9 ms/step) |",
        f"| Mean active macro-particles | {perf['mean_total_particles']/1e6:.3f} M | ~70-140 M (500x256 steady state) |",
        f"| Cost per particle-step | **{perf['ns_per_particle_step']:.3f} ns/p-step** | ~0.3-0.6 ns/p-step (order) |",
        f"| Projected 20 us wall time (at run config) | **{perf['projected_20us_hours']:.2f} h** | {wx['h100_wall_time_hours']:.1f} h |",
        f"| Speedup vs WarpX H100 (43.2 h) | **{perf['speedup_vs_warpx_h100']:.2f}x** | 1.00x |",
        f"| CUDA Graph captures / GPU compactions | {perf['graph_captures']} / {perf['compactions']} | — |",
        "",
        "## Physics Observables vs Charoy et al. (2019) 7-Code LANDMARK Consensus (16-20 us)",
        "",
        "| Observable | Open-CFT (avg window) | Charoy et al. (2019) 7-Code Consensus |",
        "| --- | ---: | ---: |",
        f"| Peak ion density `n_i,max` | {s['peak_ni_m3']:.3e} m^-3 @ x = {s['peak_ni_x_m']*100:.2f} cm | {ref['peak_ni_m3']:.2e} m^-3 ({ref['peak_ni_range_m3'][0]:.1e}–{ref['peak_ni_range_m3'][1]:.1e}) @ ~0.65 cm |",
        f"| Peak axial E-field `E_x,max` | {s['peak_ex_v_per_m']/1e3:.2f} kV/m @ x = {s['peak_ex_x_m']*100:.2f} cm | {ref['peak_ex_v_per_m']/1e3:.1f} kV/m ({ref['peak_ex_range_v_per_m'][0]/1e3:.0f}–{ref['peak_ex_range_v_per_m'][1]/1e3:.0f} kV/m) @ ~0.75 cm |",
        f"| Peak electron temperature `T_e,max` | {s['peak_te_ev']:.2f} eV @ x = {s['peak_te_x_m']*100:.2f} cm | {ref['peak_te_ev']:.1f} eV ({ref['peak_te_range_ev'][0]:.0f}–{ref['peak_te_range_ev'][1]:.0f} eV) |",
        f"| Exit ion axial velocity `v_ix` | {s['exit_vix_m_per_s']/1e3:.2f} km/s | {ref['exit_vix_m_per_s']/1e3:.2f} km/s ({ref['exit_vix_range_m_per_s'][0]/1e3:.1f}–{ref['exit_vix_range_m_per_s'][1]/1e3:.1f} km/s) |",
        f"| Azimuthal ECDI `E_y,rms` (accel zone) | {s['ey_rms_accel_v_per_m']/1e3:.2f} kV/m | {ref['ecdi_ey_rms_accel_range_v_per_m'][0]/1e3:.1f}–{ref['ecdi_ey_rms_accel_range_v_per_m'][1]/1e3:.1f} kV/m |",
        f"| Discharge current `J_d = J_e,a - J_i,a` | {s['j_discharge_a_per_m2']:.1f} A/m^2 | {ref['j_discharge_a_per_m2']:.0f} A/m^2 ({ref['j_discharge_range_a_per_m2'][0]:.0f}–{ref['j_discharge_range_a_per_m2'][1]:.0f} A/m^2) |",
        f"| Anode electron current `J_e,anode` | {s['j_e_anode_a_per_m2']:.1f} A/m^2 | — |",
        f"| Anode ion current `J_i,anode` | {s['j_i_anode_a_per_m2']:.1f} A/m^2 | {ref['j_i_anode_a_per_m2']:.0f} A/m^2 ({ref['j_i_anode_range_a_per_m2'][0]:.0f}–{ref['j_i_anode_range_a_per_m2'][1]:.0f} A/m^2) |",
        f"| Cathode ion current `J_i,cath` | {s['j_i_cath_a_per_m2']:.1f} A/m^2 | {ref['j_i_cath_a_per_m2']:.0f} A/m^2 ({ref['j_i_cath_range_a_per_m2'][0]:.0f}–{ref['j_i_cath_range_a_per_m2'][1]:.0f} A/m^2) |",
        f"| Cathode electron current `J_e,cath` | {s['j_e_cath_a_per_m2']:.1f} A/m^2 | ~J_i,cath (neutral exhaust) |",
        f"| Cathode injected current `J_cath,inj` | {s['j_cath_inj_a_per_m2']:.1f} A/m^2 | = J_d (current continuity) |",
        f"| Prescribed ionization `J_M` | {s['j_ionization_a_per_m2']:.1f} A/m^2 | 400.0 A/m^2 (exact) |",
        "",
    ]
    return "\n".join(lines)


def save_snapshot_npz(path: Path, res: LandmarkRunResult) -> None:
    """Save 2D ``(nx + 1, ny)`` snapshot arrays, time-averaged 1D profiles, and history."""
    path.parent.mkdir(parents=True, exist_ok=True)
    snap = res.final_snapshot_2d
    prof = res.avg_profiles_1d

    arrays: dict[str, np.ndarray] = {
        # 2D (nx + 1, ny) final snapshot arrays
        "phi_xy": snap.phi_xy,
        "e_x_xy": snap.e_x_xy,
        "e_y_xy": snap.e_y_xy,
        "ne_xy": snap.ne_xy,
        "ni_xy": snap.ni_xy,
        "te_xy": snap.te_xy,
        "vix_xy": snap.vix_xy,
        "y_m": snap.y_m,
        # Time-averaged 1D axial profiles (length nx + 1)
        "x_m": prof.x_m,
        "ni_x": prof.ni_x,
        "ne_x": prof.ne_x,
        "ex_x": prof.ex_x,
        "ey_rms_x": prof.ey_rms_x,
        "phi_x": prof.phi_x,
        "te_x": prof.te_x,
        "vix_x": prof.vix_x,
    }

    # Pack history time-series columns as 1D float64 arrays
    if res.history:
        keys = list(res.history[0].keys())
        for k in keys:
            arrays[f"history_{k}"] = np.array([row[k] for row in res.history], dtype=np.float64)

    np.savez_compressed(path, **arrays)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    nx = args.nx
    ny = args.ny
    ppc = args.ppc
    dt_s = float(args.dt_ps) * 1.0e-12
    duration_us = float(args.duration_us)
    steps_override = args.steps

    if args.quick:
        # Check if user explicitly requested CPU vs CUDA
        is_cpu = str(args.device).strip().lower() == "cpu"
        nx = 100 if is_cpu else 200
        ny = 32 if is_cpu else 64
        ppc = 8 if is_cpu else 32
        if steps_override is None:
            duration_us = 0.01 if is_cpu else 0.25  # 2,000 steps CPU / 50,000 steps CUDA (~15s on RTX 5090)

    total_steps = int(steps_override) if steps_override is not None else max(1, round((duration_us * 1.0e-6) / dt_s))
    if args.diag_interval is not None:
        diag_interval = max(1, int(args.diag_interval))
    else:
        diag_interval = max(1, total_steps // 20)

    if args.avg_window_us is not None:
        avg_steps = max(1, round((float(args.avg_window_us) * 1.0e-6) / dt_s))
        avg_start_step = max(1, total_steps - avg_steps)
    else:
        avg_start_step = max(1, int(0.8 * total_steps))

    cfg = LandmarkHall2DConfig(
        nx=nx,
        ny=ny,
        ppc=ppc,
        dt_s=dt_s,
        scheme=args.scheme,
        injection_mode=args.injection_mode,
        ecsim_theta=args.ecsim_theta,
        ecsim_pcg_iters=args.ecsim_pcg_iters,
        magnetize_ions=bool(args.magnetize_ions),
        capacity_factor=float(args.capacity_factor),
        compact_interval=int(args.compact_interval),
        use_cuda_graph=not bool(args.no_cuda_graph),
        seed=int(args.seed),
        device=args.device,
    )

    solver = LandmarkHall2DSolver(cfg)
    hardware = _detect_gpu_name(str(solver.device))

    if not args.quiet:
        print(
            f"[Charoy2019] device={solver.device} ({hardware}) | scheme={cfg.scheme} | "
            f"grid={cfg.nx}x{cfg.ny} | ppc={cfg.ppc} (N0={2*cfg.initial_particles_per_species/1e6:.2f}M) | "
            f"dt={cfg.dt_s*1e12:.2f}ps | steps={total_steps:,} ({total_steps*cfg.dt_s*1e6:.3f} us)",
            flush=True,
        )

    def _progress(d: dict[str, float], el: float) -> None:
        if args.quiet:
            return
        print(
            f"  step={int(d['step']):7d} | t={d['time_us']:6.3f}us | "
            f"N={d['total_particles']/1e6:5.2f}M | "
            f"ni_pk={d['peak_ni_m3']:.2e}@{d['peak_ni_x_m']*100:.2f}cm | "
            f"Ex_pk={d['peak_ex_v_per_m']/1e3:5.1f}kV/m | "
            f"Te_pk={d['peak_te_ev']:4.1f}eV | "
            f"vix={d['exit_vix_m_per_s']/1e3:5.2f}km/s | "
            f"Ey_rms={d['ey_rms_accel_v_per_m']/1e3:4.2f}kV/m | "
            f"Jd={d['j_discharge_a_per_m2']:5.1f} Jic={d['j_i_cath_a_per_m2']:5.1f} | "
            f"{el:6.1f}s",
            flush=True,
        )

    res = solver.run(
        total_steps,
        diag_interval=diag_interval,
        avg_start_step=avg_start_step,
        progress_cb=_progress,
    )

    payload: dict[str, Any] = {
        "schema": "open-cft.landmark-charoy2019.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "device": res.device,
        "hardware": hardware,
        "config": res.config,
        "performance": {
            "total_steps": res.total_steps,
            "duration_s": res.duration_s,
            "duration_us": res.duration_s * 1.0e6,
            "elapsed_s": res.elapsed_s,
            "steps_per_sec": res.steps_per_sec,
            "ms_per_step": 1.0e3 / max(res.steps_per_sec, 1.0e-30),
            "mean_total_particles": res.mean_total_particles,
            "ns_per_particle_step": res.ns_per_particle_step,
            "projected_20us_hours": res.projected_20us_hours,
            "speedup_vs_warpx_h100": res.speedup_vs_warpx_h100,
            "compactions": res.compactions,
            "graph_captures": res.graph_captures,
        },
        "summary": res.summary,
        "comparison_vs_charoy2019": _build_comparison_table(res),
        "reference": CHAROY_2019_REF,
        "history": res.history,
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown_report(payload), encoding="utf-8")
    if args.output_snapshot is not None:
        save_snapshot_npz(args.output_snapshot, res)

    if not args.quiet:
        print(
            f"[Charoy2019] DONE in {res.elapsed_s:.2f}s | {res.steps_per_sec:,.1f} steps/s | "
            f"{res.ns_per_particle_step:.3f} ns/p-step | proj_20us={res.projected_20us_hours:.2f}h "
            f"({res.speedup_vs_warpx_h100:.2f}x vs WarpX H100)",
            flush=True,
        )

    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
