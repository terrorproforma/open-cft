"""Publication Benchmark & GPU Campaign CLI for P6:
LANDMARK 2D Radial-Azimuthal Penning Crossed-Field Spoke Benchmark
(Villafana et al. 2021, PSST 30, 075002; Carlsson et al. 2018; Powis et al. 2025).

Runs Open-CFT's GPU-accelerated NVIDIA Warp engine
(:class:`~cft_revival.pic2d.landmark_penning_2d.LandmarkPenning2DSolver`) on the
2D3V Cartesian square grounded conducting Penning cavity (``L = 5.0 cm``,
``B_z = 10.0 mT``, central Gaussian beam ionization ``r_0 = 0.5 cm``, Xe+ ions)
and compares spontaneous ``m = 1`` rotating spoke formation, rotation frequency,
phase velocity vs ``E x B`` drift, potential structure, and anomalous cross-field
electron transport against published Penning spoke references.

Usage
-----
Fast GPU verification (~10-20 s on RTX 5090 / H100):
    python modern/scripts/bench_paper_penning_spoke.py \\
        --device cuda --quick \\
        --output-json scratch/penning_quick.json \\
        --output-md scratch/penning_quick.md \\
        --output-snapshot scratch/penning_quick.npz

Full multi-spoke production run:
    python modern/scripts/bench_paper_penning_spoke.py \\
        --device cuda --nx 256 --ppc 32 --dt-ps 20.0 --duration-us 60.0 \\
        --b-mt 10.0 \\
        --output-json scratch/penning_prod.json \\
        --output-md scratch/penning_prod.md \\
        --output-snapshot scratch/penning_prod.npz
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

from cft_revival.pic2d.landmark_penning_2d import (
    VILLAFANA_PENNING_REF,
    LandmarkPenning2DConfig,
    LandmarkPenning2DSolver,
    PenningRunResult,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark P6: LANDMARK 2D Radial-Azimuthal Penning Crossed-Field Spoke PIC "
            "(Villafana et al. 2021 / Carlsson et al. 2018 / Powis et al. 2025)."
        )
    )
    parser.add_argument("--device", default="auto", help="Execution device: cuda, cpu, or auto (default: auto).")
    parser.add_argument("--nx", type=int, default=None, help="Grid cells in x (and y unless --ny set; default: 256).")
    parser.add_argument("--ny", type=int, default=None, help="Optional grid cells in y (default: same as --nx).")
    parser.add_argument("--ppc", type=int, default=None, help="Initial macro-particles per cell per species (default: 32).")
    parser.add_argument("--dt-ps", type=float, default=None, help="Time step in picoseconds (default: 20.0 ps).")
    parser.add_argument(
        "--duration-us", type=float, default=None, help="Physical simulation duration in us (default: 40.0 us)."
    )
    parser.add_argument("--steps", type=int, default=None, help="Explicit step count override (overrides --duration-us).")
    parser.add_argument("--b-mt", type=float, default=10.0, help="Uniform axial magnetic field B_z in mT (default: 10.0).")
    parser.add_argument("--n0", type=float, default=1.0e15, help="Initial plasma density scale n_0 in m^-3 (default: 1e15).")
    parser.add_argument(
        "--s0", type=float, default=5.0e21, help="Peak central Gaussian ionization rate S_0 in m^-3 s^-1 (default: 5.0e21)."
    )
    parser.add_argument(
        "--beam-ratio",
        type=float,
        default=0.50,
        help="Primary cathode-beam electron ratio relative to ionization pairs (default: 0.50).",
    )
    parser.add_argument(
        "--nu-en-mhz",
        type=float,
        default=1.0,
        help="Electron-neutral elastic collision frequency nu_en in MHz (default: 1.0; 0 disables).",
    )
    parser.add_argument(
        "--init-profile",
        choices=("gaussian", "uniform"),
        default="gaussian",
        help="Axisymmetric initial plasma density profile (default: gaussian).",
    )
    parser.add_argument("--unmagnetized-ions", action="store_true", help="Disable Boris rotation on Xe+ ions.")
    parser.add_argument("--diag-interval", type=int, default=None, help="Steps between diagnostic records (default: auto ~40-120 samples).")
    parser.add_argument("--compact-interval", type=int, default=256, help="Steps between GPU lazy-compaction / syncs (default: 256).")
    parser.add_argument("--capacity-factor", type=float, default=4.5, help="Initial particle buffer capacity multiplier (default: 4.5).")
    parser.add_argument("--avg-window-us", type=float, default=None, help="Analysis averaging window at end of run in us (default: last 50%%).")
    parser.add_argument("--seed", type=int, default=2021, help="RNG seed (default: 2021).")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable whole-step CUDA Graph capture.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast GPU/CPU verification preset (nx=128, ppc=16, dt=25 ps, 5.0 us on CUDA; nx=64, ppc=8, 0.25 us on CPU).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON telemetry report.")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional path to write Markdown report.")
    parser.add_argument("--output-snapshot", type=Path, default=None, help="Optional path to write NPZ 2D snapshot + mode series + radial profiles.")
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


def _build_comparison_table(res: PenningRunResult) -> dict[str, Any]:
    ref = VILLAFANA_PENNING_REF["spoke_observables"]
    s = res.summary

    def _in_range(val: float, lo_hi: list[float]) -> bool:
        return float(lo_hi[0]) <= float(val) <= float(lo_hi[1])

    m_amps = [s["m1_amp_mean"], s["m2_amp_mean"], s["m3_amp_mean"], s["m4_amp_mean"]]
    dominant_m = 1 + int(np.argmax(m_amps))

    return {
        "dominant_azimuthal_mode": {
            "open_cft": dominant_m,
            "ref_expected": ref["dominant_mode"],
            "matches_m1": dominant_m == 1,
        },
        "m1_spoke_amp_mean": {
            "open_cft": s["m1_amp_mean"],
            "m1_amp_max": s["m1_amp_max"],
            "m1_amp_initial": s["m1_amp_initial"],
            "growth_factor": s["m1_amp_max"] / max(s["m1_amp_initial"], 1.0e-12),
            "above_threshold": s["m1_amp_max"] >= float(ref["m1_relative_amp_threshold"]),
        },
        "f_spoke_khz": {
            "open_cft": s["f_spoke_khz"],
            "open_cft_signed_khz": s["f_spoke_signed_khz"],
            "open_cft_fft_khz": s["f_spoke_fft_khz"],
            "ref_range_khz": ref["f_spoke_khz_range"],
            "within_ref_band": _in_range(s["f_spoke_khz"], ref["f_spoke_khz_range"]),
        },
        "v_spoke_m_per_s": {
            "open_cft": s["v_spoke_m_per_s"],
            "v_exb_ring_m_per_s": s["v_exb_ring_m_per_s"],
            "v_spoke_over_v_exb": s["v_spoke_over_v_exb"],
            "ref_ratio_range": ref["v_spoke_over_v_exb_range"],
            "within_ref_band": _in_range(s["v_spoke_over_v_exb"], ref["v_spoke_over_v_exb_range"]),
        },
        "phi_center_v": {
            "open_cft": s["phi_center_v"],
            "phi_center_peak_abs_v": s["phi_center_peak_abs_v"],
            "ref_abs_range_v": ref["phi_center_abs_v_range"],
            "within_ref_band": _in_range(s["phi_center_peak_abs_v"], ref["phi_center_abs_v_range"]),
        },
        "effective_hall_param": {
            "open_cft": s["effective_hall_param"],
            "classical_hall_param": s["classical_hall_param"],
            "bohm_ref": ref["bohm_hall_parameter_ref"],
        },
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    cfg = payload["config"]
    perf = payload["performance"]
    s = payload["summary"]
    ref = VILLAFANA_PENNING_REF["spoke_observables"]

    lines = [
        "# P6: LANDMARK 2D Radial-Azimuthal Penning Crossed-Field Spoke PIC Benchmark",
        "",
        f"- **References**: {VILLAFANA_PENNING_REF['citation']}",
        f"- **Timestamp (UTC)**: `{payload['timestamp_utc']}`",
        f"- **Host / Hardware**: `{payload['hostname']}` — `{payload['hardware']}` (`{payload['device']}`)",
        f"- **Domain & B-Field**: `L = {cfg['l_m']*100:.2f} cm` square grounded cavity (`phi = 0 V` on all 4 walls), `B_z = {cfg['b_z_t']*1e3:.2f} mT`",
        f"- **Grid & Particles**: `{cfg['nx']} x {cfg['ny']}` (`dx = {cfg['dx_m']*1e6:.1f} um`), `ppc = {cfg['ppc']}`, `dt = {cfg['dt_s']*1e12:.2f} ps`, `steps = {perf['total_steps']:,}` (`{perf['duration_us']:.3f} us`)",
        f"- **Source & Collisions**: Gaussian `r_0 = {cfg['r0_m']*100:.2f} cm`, `S_0 = {cfg['s0_m3_per_s']:.2e} m^-3 s^-1`, `nu_en = {cfg['nu_en_hz']*1e-6:.2f} MHz`",
        "",
        "## Performance Telemetry",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Wall-clock elapsed | {perf['elapsed_s']:.2f} s |",
        f"| Throughput | {perf['steps_per_sec']:,.1f} steps/s ({perf['ms_per_step']:.3f} ms/step) |",
        f"| Mean active macro-particles | {perf['mean_total_particles']/1e6:.3f} M |",
        f"| Cost per particle-step | **{perf['ns_per_particle_step']:.3f} ns/p-step** |",
        f"| CUDA Graph captures / GPU compactions | {perf['graph_captures']} / {perf['compactions']} |",
        "",
        "## Spoke & Cross-Field Transport Observables vs Published Reference",
        "",
        "| Observable | Open-CFT (NVIDIA Warp) | Published Reference (Villafana 2021 / Carlsson 2018 / Powis 2025) |",
        "| --- | ---: | ---: |",
        f"| `m = 1` spoke amp `dn_1 / <n>` (mean / max) | {s['m1_amp_mean']:.3f} / {s['m1_amp_max']:.3f} (init {s['m1_amp_initial']:.4f}) | Spontaneous growth > {ref['m1_relative_amp_threshold']:.2f} |",
        f"| Higher modes `m = 2 / 3 / 4` mean amp | {s['m2_amp_mean']:.3f} / {s['m3_amp_mean']:.3f} / {s['m4_amp_mean']:.3f} | Sub-dominant to `m = 1` |",
        f"| Spoke rotation frequency `f_spoke` | {s['f_spoke_khz']:.2f} kHz (signed {s['f_spoke_signed_khz']:+.2f} kHz; FFT {s['f_spoke_fft_khz']:.2f} kHz) | {ref['f_spoke_khz_range'][0]:.0f}–{ref['f_spoke_khz_range'][1]:.0f} kHz |",
        f"| Spoke phase speed `v_spoke` | {s['v_spoke_m_per_s']/1e3:.2f} km/s | {ref['v_spoke_m_per_s_range'][0]/1e3:.1f}–{ref['v_spoke_m_per_s_range'][1]/1e3:.1f} km/s |",
        f"| Annular `E x B` drift speed `v_ExB` | {s['v_exb_ring_m_per_s']/1e3:.2f} km/s (`v_spoke/v_ExB = {s['v_spoke_over_v_exb']:.3f}`) | `v_spoke / v_ExB` in {ref['v_spoke_over_v_exb_range'][0]:.2f}–{ref['v_spoke_over_v_exb_range'][1]:.2f} |",
        f"| Central plasma potential `phi_0` (avg / peak |phi|) | {s['phi_center_v']:+.2f} V / {s['phi_center_peak_abs_v']:.2f} V | |phi_0| ~ {ref['phi_center_abs_v_range'][0]:.0f}–{ref['phi_center_abs_v_range'][1]:.0f} V |",
        f"| Central / peak ion density `n_i` | {s['ni_center_m3']:.3e} / {s['ni_peak_m3']:.3e} m^-3 | ~1e15–1e16 m^-3 |",
        f"| Mean electron temperature `T_e` | {s['te_mean_ev']:.2f} eV | ~3–10 eV |",
        f"| Anomalous cross-field electron flux `Gamma_e,anom` | {s['gamma_e_anom_m2s']:.3e} m^-2 s^-1 (wall {s['gamma_e_wall_m2s']:.3e}) | Enhanced over classical |",
        f"| Effective Hall parameter `beta_eff` (classical) | {s['effective_hall_param']:.1f} ({s['classical_hall_param']:.1f}) | Bohm limit ~{ref['bohm_hall_parameter_ref']:.0f} |",
        "",
    ]
    return "\n".join(lines)


def save_snapshot_npz(path: Path, res: PenningRunResult) -> None:
    """Save full 2D ``(nx + 1, ny + 1)`` fields, azimuthal mode time series, and radial profiles."""
    path.parent.mkdir(parents=True, exist_ok=True)
    snap = res.final_snapshot_2d
    rad = res.avg_radial_profile

    arrays: dict[str, np.ndarray] = {
        # Full 2D (nx + 1, ny + 1) snapshot arrays (exact requested contract keys)
        "x_cm": snap.x_m * 100.0,
        "y_cm": snap.y_m * 100.0,
        "phi_v": snap.phi_xy,
        "n_i_m3": snap.ni_xy,
        "n_e_m3": snap.ne_xy,
        "e_x_vm": snap.e_x_xy,
        "e_y_vm": snap.e_y_xy,
        "t_e_ev": snap.te_xy,
        # Time-averaged radial profiles
        "r_cm": rad.r_m * 100.0,
        "ni_r_m3": rad.ni_r,
        "ne_r_m3": rad.ne_r,
        "phi_r_v": rad.phi_r,
        "er_r_vm": rad.er_r,
        "te_r_ev": rad.te_r,
        "v_exb_r_ms": rad.v_exb_r,
    }

    if res.history:
        # Top-level azimuthal mode & central potential time series (exact requested keys)
        arrays["t_us"] = np.array([h["time_us"] for h in res.history], dtype=np.float64)
        arrays["m1_amp"] = np.array([h["m1_amp"] for h in res.history], dtype=np.float64)
        arrays["m1_phase_rad"] = np.array([h["m1_phase_rad"] for h in res.history], dtype=np.float64)
        arrays["m2_amp"] = np.array([h["m2_amp"] for h in res.history], dtype=np.float64)
        arrays["m2_phase_rad"] = np.array([h["m2_phase_rad"] for h in res.history], dtype=np.float64)
        arrays["m3_amp"] = np.array([h["m3_amp"] for h in res.history], dtype=np.float64)
        arrays["m4_amp"] = np.array([h["m4_amp"] for h in res.history], dtype=np.float64)
        arrays["phi_center_v"] = np.array([h["phi_center_v"] for h in res.history], dtype=np.float64)

        for k in res.history[0]:
            arrays[f"history_{k}"] = np.array([row[k] for row in res.history], dtype=np.float64)

    np.savez_compressed(path, **arrays)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    is_cpu = str(args.device).strip().lower() == "cpu"
    if args.quick:
        default_nx = 64 if is_cpu else 128
        default_ppc = 8 if is_cpu else 16
        default_dt_ps = 25.0
        default_duration_us = 0.25 if is_cpu else 3.0
    else:
        default_nx = 256
        default_ppc = 32
        default_dt_ps = 20.0
        default_duration_us = 40.0

    nx = int(args.nx) if args.nx is not None else default_nx
    ny = int(args.ny) if args.ny is not None else nx
    ppc = int(args.ppc) if args.ppc is not None else default_ppc
    dt_s = (float(args.dt_ps) if args.dt_ps is not None else default_dt_ps) * 1.0e-12
    duration_us = float(args.duration_us) if args.duration_us is not None else default_duration_us
    steps_override = args.steps

    total_steps = int(steps_override) if steps_override is not None else max(1, round((duration_us * 1.0e-6) / dt_s))
    if args.diag_interval is not None:
        diag_interval = max(1, int(args.diag_interval))
    else:
        diag_interval = max(1, total_steps // 40)

    if args.avg_window_us is not None:
        avg_steps = max(1, round((float(args.avg_window_us) * 1.0e-6) / dt_s))
        avg_start_step = max(1, total_steps - avg_steps)
    else:
        avg_start_step = max(1, int(0.5 * total_steps))

    cfg = LandmarkPenning2DConfig(
        nx=nx,
        ny=ny,
        b_z_t=float(args.b_mt) * 1.0e-3,
        n0_m3=float(args.n0),
        s0_m3_per_s=float(args.s0),
        beam_electron_ratio=float(args.beam_ratio),
        nu_en_hz=float(args.nu_en_mhz) * 1.0e6,
        ppc=ppc,
        dt_s=dt_s,
        magnetize_ions=not bool(args.unmagnetized_ions),
        init_profile=args.init_profile,
        capacity_factor=float(args.capacity_factor),
        compact_interval=int(args.compact_interval),
        use_cuda_graph=not bool(args.no_cuda_graph),
        seed=int(args.seed),
        device=args.device,
    )

    solver = LandmarkPenning2DSolver(cfg)
    hardware = _detect_gpu_name(str(solver.device))

    if not args.quiet:
        print(
            f"[Penning2D] device={solver.device} ({hardware}) | grid={cfg.nx}x{cfg.ny} | "
            f"ppc={cfg.ppc} (N0={2*cfg.initial_particles_per_species/1e6:.2f}M) | "
            f"Bz={cfg.b_z_t*1e3:.1f}mT | dt={cfg.dt_s*1e12:.1f}ps | "
            f"steps={total_steps:,} ({total_steps*cfg.dt_s*1e6:.3f} us)",
            flush=True,
        )

    def _progress(d: dict[str, float], el: float) -> None:
        if args.quiet:
            return
        print(
            f"  step={int(d['step']):7d} | t={d['time_us']:6.3f}us | "
            f"N={d['total_particles']/1e6:5.2f}M | "
            f"phi0={d['phi_center_v']:+6.1f}V | "
            f"ni0={d['ni_center_m3']:.2e} | "
            f"m1={d['m1_amp']:.3f} (th={d['m1_phase_rad']:+.2f}) | "
            f"m2={d['m2_amp']:.3f} | "
            f"Te={d['te_mean_ev']:4.1f}eV | "
            f"beta={d['effective_hall_param']:5.1f} | {el:5.1f}s",
            flush=True,
        )

    res = solver.run(
        total_steps,
        diag_interval=diag_interval,
        avg_start_step=avg_start_step,
        progress_cb=_progress,
    )

    payload: dict[str, Any] = {
        "schema": "open-cft.landmark-penning2d.v1",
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
            "compactions": res.compactions,
            "graph_captures": res.graph_captures,
        },
        "summary": res.summary,
        "comparison_vs_villafana_penning": _build_comparison_table(res),
        "reference": VILLAFANA_PENNING_REF,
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
        s = res.summary
        print(
            f"[Penning2D] DONE in {res.elapsed_s:.2f}s | {res.steps_per_sec:,.1f} steps/s | "
            f"{res.ns_per_particle_step:.3f} ns/p-step | "
            f"m1_max={s['m1_amp_max']:.3f} | f_spoke={s['f_spoke_khz']:.2f} kHz | "
            f"phi0={s['phi_center_v']:+.1f} V | beta_eff={s['effective_hall_param']:.1f}",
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
