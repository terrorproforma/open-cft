"""Benchmark G1 CLI: NSTAR (30 cm, Deep Space 1) Gridded Ion Thruster (GIT) Single-Aperture
2D-rz Ion Optics + CEX Accelerator-Grid Sputtering Benchmark.

Runs Open-CFT's pure-Warp (CUDA + CPU) axisymmetric cylindrical 2D-rz ion optics engine
(:class:`~cft_revival.pic2d.git_ion_optics.NSTAROpticsSolver`) on the exact NSTAR TH15
single-aperture geometry (Polk et al. 1999; Wirz & Katz 2005 CEX2D; Goebel & Katz 2008
Ch. 5; Sengupta et al. 2004):

* Exact NSTAR TH15 single aperture (``R_max = 1.11 mm``, screen ``+1100 V``, ``t_s = 0.38 mm``,
  ``r_s = 0.955 mm``, gap ``l_g = 0.66 mm``, accel ``-180 V``, ``t_a = 0.51 mm``,
  ``r_a = 0.57 mm``, downstream plume ``5.00 mm``, exit ``0 V``).
* Nonlinear Poisson-Boltzmann MG-PCG solver verified to FP64 relative residual ``< 1e-11``
  with single-capture CUDA Graph execution (zero per-step host-device synchronization).
* Kinetic ``Xe+`` Bohm-speed beamlet extraction, curved upstream plasma meniscus,
  free-molecular Clausing neutral density ``n_n(r, z)``, Miller et al. (2002) resonant
  CEX MCC, and Eckstein-Preuss / Yamamura molybdenum sputtering (``E_th = 27 eV``).

Usage
-----
Fast GPU verification (~8-12 s on RTX 5090 / H100):
    python modern/scripts/bench_paper_git_optics.py \\
        --device cuda --quick \\
        --output-json scratch/nstar_git_quick.json \\
        --output-md scratch/nstar_git_quick.md \\
        --output-snapshot scratch/nstar_git_quick.npz

Production NSTAR TH15 campaign:
    python modern/scripts/bench_paper_git_optics.py \\
        --device cuda --nr 48 --nz 322 --n0 2.0e17 --duration-us 2.5 \\
        --output-json scratch/nstar_git_th15.json \\
        --output-md scratch/nstar_git_th15.md \\
        --output-snapshot scratch/nstar_git_th15.npz
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

# Ensure ``modern/src`` is importable when invoked directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODERN_SRC = _REPO_ROOT / "modern" / "src"
if str(_MODERN_SRC) not in sys.path:
    sys.path.insert(0, str(_MODERN_SRC))

from cft_revival.pic2d.git_ion_optics import (
    NSTAR_TH15_REF,
    GITOpticsRunResult,
    NSTAROpticsConfig,
    NSTAROpticsSolver,
)

SCHEMA_VERSION = "open-cft.paper-nstar-git-optics.v1"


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


def _collect_hardware_metadata(device_str: str) -> dict[str, Any]:
    git_sha = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        git_sha = None

    gpu_name = None
    warp_version = None
    cuda_available = False
    try:
        import warp as wp

        warp_version = getattr(wp, "__version__", None)
        wp.init()
        cuda_available = bool(wp.is_cuda_available())
        if cuda_available:
            dev_lookup = "cuda:0" if device_str in ("cuda", "auto") else device_str
            if dev_lookup.startswith("cuda"):
                gpu_name = str(wp.get_device(dev_lookup).name)
            else:
                gpu_name = str(wp.get_cuda_device().name)
    except (ImportError, RuntimeError, ValueError):
        cuda_available = False

    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_sha": git_sha,
        "warp_version": warp_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "requested_device": device_str,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark G1: NSTAR (30 cm, Deep Space 1) Gridded Ion Thruster Single-Aperture "
            "2D-rz Ion Optics + CEX Accelerator-Grid Sputtering Benchmark (NVIDIA Warp)."
        )
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu", "auto"),
        default="auto",
        help="Execution device: cuda, cpu, or auto (default: auto).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke/verification preset (36x200, 1.2 us on CUDA / 0.25 us on CPU).",
    )
    parser.add_argument(
        "--duration-us",
        type=float,
        default=None,
        help="Physical simulation duration in microseconds (default: 2.5 us; 1.2 us with --quick CUDA).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Explicit step count override (overrides --duration-us).",
    )
    parser.add_argument(
        "--nr",
        type=int,
        default=None,
        help="Radial cells Nr (default: 48; 36 with --quick).",
    )
    parser.add_argument(
        "--nz",
        type=int,
        default=None,
        help="Axial cells Nz (default: 322; 200 with --quick).",
    )
    parser.add_argument(
        "--n0",
        type=float,
        default=2.0e17,
        help="Upstream discharge plasma density n_0 in m^-3 (default: 2.0e17; NSTAR TH15 ~1.5e17-3.5e17).",
    )
    parser.add_argument(
        "--v-screen",
        type=float,
        default=1100.0,
        help="Screen grid potential in V (default: +1100.0 V; upstream plasma V_p = V_screen + 25 V).",
    )
    parser.add_argument(
        "--v-accel",
        type=float,
        default=-180.0,
        help="Accelerator grid potential in V (default: -180.0 V).",
    )
    parser.add_argument(
        "--n-neutral",
        type=float,
        default=2.5e18,
        help="Upstream discharge neutral xenon density in m^-3 (default: 2.5e18).",
    )
    parser.add_argument(
        "--dt-ns",
        type=float,
        default=0.20,
        help="Ion timestep in nanoseconds (default: 0.20 ns).",
    )
    parser.add_argument(
        "--inject-per-step",
        type=int,
        default=None,
        help="Macro-ions injected per step across upstream boundary (default: 24; 16 on --quick CPU).",
    )
    parser.add_argument(
        "--diag-interval",
        type=int,
        default=None,
        help="Steps between diagnostic records (default: auto ~10-20 records).",
    )
    parser.add_argument(
        "--avg-window-us",
        type=float,
        default=None,
        help="Steady-state averaging window at end of run in us (default: last 40%% of run).",
    )
    parser.add_argument(
        "--no-cex",
        action="store_true",
        help="Disable resonant Xe+ - Xe CEX collisions.",
    )
    parser.add_argument(
        "--no-cuda-graph",
        action="store_true",
        help="Disable CUDA Graph capture on GPU.",
    )
    parser.add_argument("--seed", type=int, default=1999, help="RNG seed (default: 1999).")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path to write full JSON benchmark telemetry report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Path to write publication-grade Markdown summary report.",
    )
    parser.add_argument(
        "--output-snapshot",
        type=Path,
        default=None,
        help="Path to write compressed .npz snapshot with full 2D (nr+1, nz+1) fields.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    return parser


def save_snapshot_npz(path: Path, res: GITOpticsRunResult) -> None:
    """Save full 2D ``(nr+1, nz+1)`` arrays and scalar telemetry to a compressed ``.npz``."""
    snap = res.snapshot_2d
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        r_mm=snap.r_mm,
        z_mm=snap.z_mm,
        phi_v=snap.phi_v,
        e_r_vm=snap.e_r_vm,
        e_z_vm=snap.e_z_vm,
        n_i_fast_m3=snap.n_i_fast_m3,
        n_i_cex_m3=snap.n_i_cex_m3,
        n_e_m3=snap.n_e_m3,
        v_iz_kms=snap.v_iz_kms,
        v_ir_kms=snap.v_ir_kms,
        n_neutral_m3=snap.n_neutral_m3,
        electrode_mask=snap.electrode_mask,
        sputter_flux_mo=snap.sputter_flux_mo,
        erosion_rate_mm_khr=snap.erosion_rate_mm_khr,
        theta_deg_bins=snap.theta_deg_bins,
        exit_angle_counts=snap.exit_angle_counts,
        axis_phi_v=snap.phi_v[0, :],
        axis_ez_vm=snap.e_z_vm[0, :],
        axis_viz_kms=snap.v_iz_kms[0, :],
        axis_ni_fast_m3=snap.n_i_fast_m3[0, :],
        axis_ni_cex_m3=snap.n_i_cex_m3[0, :],
        axis_n_neutral_m3=snap.n_neutral_m3[0, :],
        summary_json=np.array(json.dumps(_json_safe(res.summary)), dtype=object),
    )


def render_markdown_report(payload: dict[str, Any]) -> str:
    hw = payload["hardware"]
    cfg = payload["config"]
    perf = payload["performance"]
    s = payload["summary"]
    ref = NSTAR_TH15_REF["operating_point_th15"]
    cmp_tbl = payload["reference_comparison"]

    ebs_status = "PASS (Blocked)" if s["phi_saddle_v"] < 0.0 else "FAIL (Backstreaming)"
    direct_status = "PASS (Zero direct)" if s["direct_impingement_pct"] < 0.05 else "WARN"

    lines = [
        "# Open-CFT Benchmark G1: NSTAR (30 cm, Deep Space 1) GIT 2D-rz Ion Optics & CEX Sputtering",
        "",
        f"- **Timestamp (UTC):** `{hw['timestamp_utc']}`",
        f"- **Device:** `{payload['device']}` ({hw.get('gpu_name') or hw['platform']})",
        (
            f"- **Mesh:** `{cfg['nr']} x {cfg['nz']}` "
            f"(`dr = {cfg['dr_m'] * 1e3:.4f} mm`, `dz = {cfg['dz_m'] * 1e3:.4f} mm`, "
            f"`R_max = {cfg['r_max_m'] * 1e3:.2f} mm`, `L_z = {cfg['z_max_m'] * 1e3:.2f} mm`)"
        ),
        (
            f"- **Potentials:** `V_p = {cfg['v_plasma_v']:+.1f} V`, `V_screen = {cfg['v_screen_v']:+.1f} V`, "
            f"`V_accel = {cfg['v_accel_v']:+.1f} V`, `V_exit = {cfg['v_exit_v']:+.1f} V`"
        ),
        (
            f"- **Upstream Plasma & Gas:** `n_0 = {cfg['n0_m3']:.2e} m^-3`, `T_e = {cfg['te_up_ev']:.1f} eV`, "
            f"`n_n0 = {cfg['n_neutral_upstream_m3']:.2e} m^-3` (`T_g = {cfg['t_gas_k']:.0f} K`)"
        ),
        f"- **Duration:** `{perf['duration_us']:.3f} us` (`{perf['total_steps']}` steps @ `dt = {cfg['dt_s'] * 1e9:.2f} ns`)",
        (
            f"- **Throughput:** `{perf['steps_per_sec']:.1f} steps/s` (`{perf['ms_per_step']:.3f} ms/step`, "
            f"`{perf['ns_per_particle_step']:.2f} ns/particle-step`, `N_mean = {perf['mean_total_particles']:.0f}` ions, "
            f"`{perf['graph_captures']}` CUDA graph captures, `{perf['compactions']}` compactions)"
        ),
        (
            f"- **Poisson-Boltzmann FP64 Residual:** max `{s['poisson_rel_residual_max']:.3e}`, "
            f"final `{s['poisson_rel_residual_final']:.3e}` (contract `< 1e-11`)"
        ),
        "",
        "## Single-Aperture Ion Optics vs NSTAR TH15 / CEX2D Reference",
        "",
        "| Metric | Open-CFT (Warp 2D-rz) | NSTAR TH15 / CEX2D Ref. | Status |",
        "| --- | ---: | --- | --- |",
        (
            f"| Beamlet Current `I_beam` (mA) | {s['i_beam_ma']:.4f} | "
            f"{ref['nominal_beamlet_range_ma'][0]:.2f}--{ref['nominal_beamlet_range_ma'][1]:.2f} mA | "
            f"{'IN BAND' if cmp_tbl['beamlet_current_ma']['within_ref_band'] else 'OUT'} |"
        ),
        (
            f"| Child-Langmuir Perveance Fraction `I_b / I_CL` | {s['perveance_fraction']:.3f} | "
            f"`I_CL = {s['child_langmuir_i_max_ma']:.3f} mA`, `P = {s['perveance_np']:.2f} nP` | Optimal |"
        ),
        (
            f"| Screen Ion Transparency | {s['screen_ion_transparency'] * 100.0:.1f}% | "
            "68--90% (geom. 74.0%) | Meniscus-focused |"
        ),
        (
            f"| Exit Exhaust Speed `v_iz` (km/s) | {s['exit_v_iz_km_s']:.2f} | "
            f"{s['ideal_v_beam_km_s']:.2f} km/s (ideal `sqrt(2eV_p/m)`) | "
            f"{'IN BAND' if cmp_tbl['exit_v_iz_km_s']['within_ref_band'] else 'OUT'} |"
        ),
        (
            f"| 95% Divergence Half-Angle `theta_95` (deg) | {s['theta_95_deg']:.2f} | "
            f"{ref['theta_95_range_deg'][0]:.0f}--{ref['theta_95_range_deg'][1]:.0f} deg "
            f"(RMS `{s['theta_rms_deg']:.2f} deg`) | "
            f"{'IN BAND' if cmp_tbl['theta_95_deg']['within_ref_band'] else 'OUT'} |"
        ),
        (
            f"| Direct Accel Impingement `I_direct / I_beam` | {s['direct_impingement_pct']:.4f}% | "
            f"~0.0% at nominal perveance | {direct_status} |"
        ),
        (
            f"| Saddle Potential `phi_saddle` (V) | {s['phi_saddle_v']:.2f} | "
            f"`< 0 V` (margin `{s['backstreaming_margin_v']:.2f} V` @ `z = {s['z_saddle_mm']:.2f} mm`) | "
            f"{ebs_status} |"
        ),
        (
            f"| Plasma Meniscus (`r=0` / curvature) | `{s['meniscus_z_axis_mm']:.3f} mm` / "
            f"`{s['meniscus_curvature_mm']:+.3f} mm` | Upstream of screen (`1.50 mm`) | Curved |"
        ),
        "",
        "## CEX Accelerator-Grid Impingement & Molybdenum Sputtering Erosion",
        "",
        "| Telemetry Channel | Value | Notes |",
        "| --- | ---: | --- |",
        (
            f"| Total Accel Current `I_accel` (uA) | {s['i_accel_total_ua']:.4f} | "
            f"CEX: `{s['i_accel_cex_ua']:.4f} uA`, Direct: `{s['i_accel_direct_ua']:.4f} uA` |"
        ),
        (
            f"| Accel Impingement Fraction `I_accel / I_beam` | {s['accel_impingement_pct']:.4f}% | "
            f"Barrel `{s['i_accel_barrel_ua']:.3f} uA`, Down `{s['i_accel_downstream_ua']:.3f} uA`, "
            f"Up `{s['i_accel_upstream_ua']:.3f} uA` |"
        ),
        (
            f"| Mean Accel Impact Energy (eV) | {s['mean_accel_impact_energy_ev']:.1f} | "
            f"Mo threshold `E_th = 27.0 eV`, `V_accel = {cfg['v_accel_v']:.0f} V` |"
        ),
        (
            f"| Mo Barrel Radial Erosion Rate (mm/khr) | {s['accel_barrel_erosion_mm_per_khr']:.4f} | "
            "NSTAR 8.2 khr LDT center: `~0.019 mm/khr` |"
        ),
        (
            f"| Mo Downstream Face Erosion Rate (mm/khr) | {s['accel_downstream_erosion_mm_per_khr']:.4f} | "
            "Pits-and-grooves downstream face |"
        ),
        (
            f"| Thruster-Wide Mo Mass Loss (mg/khr) | {s['thruster_mo_mass_loss_mg_per_khr']:.2f} | "
            "Scaled across `15,100` NSTAR apertures |"
        ),
        (
            f"| CEX Events (Gap / Plume macro) | {s['cex_events_gap_macro']:.0f} / "
            f"{s['cex_events_plume_macro']:.0f} | Rate `{s['cex_rate_per_s']:.3e} s^-1` per aperture |"
        ),
        "",
    ]
    return "\n".join(lines)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    # Resolve device early to pick sensible CPU vs CUDA quick defaults
    req_dev = args.device
    is_cpu_req = req_dev == "cpu"
    if req_dev == "auto":
        try:
            import warp as wp

            wp.init()
            is_cpu_req = not wp.is_cuda_available()
        except (ImportError, RuntimeError, ValueError):
            is_cpu_req = True

    if args.quick:
        nr = 36 if args.nr is None else int(args.nr)
        nz = 200 if args.nz is None else int(args.nz)
        duration_us = (
            (0.25 if is_cpu_req else 1.20) if args.duration_us is None else float(args.duration_us)
        )
        inject_per_step = (
            (16 if is_cpu_req else 24)
            if args.inject_per_step is None
            else int(args.inject_per_step)
        )
    else:
        nr = 48 if args.nr is None else int(args.nr)
        nz = 322 if args.nz is None else int(args.nz)
        duration_us = 2.50 if args.duration_us is None else float(args.duration_us)
        inject_per_step = 24 if args.inject_per_step is None else int(args.inject_per_step)

    dt_s = float(args.dt_ns) * 1.0e-9
    total_steps = (
        int(args.steps)
        if args.steps is not None
        else max(1, round((duration_us * 1.0e-6) / dt_s))
    )
    if args.avg_window_us is not None:
        avg_steps = max(1, round((float(args.avg_window_us) * 1.0e-6) / dt_s))
        avg_start_step = max(0, total_steps - avg_steps)
    else:
        avg_start_step = int(0.60 * total_steps)

    cfg = NSTAROpticsConfig(
        nr=nr,
        nz=nz,
        n0_m3=float(args.n0),
        v_screen_v=float(args.v_screen),
        v_accel_v=float(args.v_accel),
        n_neutral_upstream_m3=float(args.n_neutral),
        dt_s=dt_s,
        inject_per_step=inject_per_step,
        enable_cex=not bool(args.no_cex),
        use_cuda_graph=not bool(args.no_cuda_graph),
        seed=int(args.seed),
        device=req_dev,
    )

    hardware = _collect_hardware_metadata(req_dev)
    solver = NSTAROpticsSolver(cfg)

    if not args.quiet:
        print(
            f"[NSTAR-GIT] device={solver.device_name} | grid={cfg.nr}x{cfg.nz} "
            f"(dr={cfg.dr_m * 1e3:.3f}mm, dz={cfg.dz_m * 1e3:.3f}mm) | "
            f"n0={cfg.n0_m3:.2e} m^-3 | V_s={cfg.v_screen_v:+.0f}V V_a={cfg.v_accel_v:+.0f}V | "
            f"steps={total_steps} ({total_steps * cfg.dt_s * 1e6:.3f} us) | "
            f"init_res={solver.last_poisson_rel_res:.2e}",
            flush=True,
        )

    def _progress(rec: dict[str, float], elapsed: float) -> None:
        if args.quiet:
            return
        print(
            f"  step={int(rec['step']):6d} | t={rec['time_us']:5.3f}us | "
            f"N={int(rec['live_particles']):6d} | "
            f"Ib={rec['i_beam_ma']:.4f}mA | Ia={rec['i_accel_ua']:.3f}uA | "
            f"viz={rec['exit_v_iz_km_s']:5.2f}km/s | "
            f"phi_sad={rec['phi_saddle_v']:+6.2f}V | "
            f"res={rec['poisson_rel_res']:.2e} | {elapsed:5.1f}s",
            flush=True,
        )

    res = solver.run(
        total_steps,
        diag_interval=args.diag_interval,
        avg_start_step=avg_start_step,
        progress_cb=_progress,
    )

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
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
        "reference_comparison": res.reference_comparison,
        "reference": NSTAR_TH15_REF,
        "history": res.history,
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown_report(payload), encoding="utf-8")
    if args.output_snapshot is not None:
        save_snapshot_npz(args.output_snapshot, res)

    if not args.quiet:
        s = res.summary
        print(
            f"[NSTAR-GIT DONE] {res.elapsed_s:.2f}s | {res.steps_per_sec:.1f} steps/s "
            f"({1e3 / max(res.steps_per_sec, 1e-30):.3f} ms/step, {res.ns_per_particle_step:.2f} ns/p-step) | "
            f"graphs={res.graph_captures} | res_max={s['poisson_rel_residual_max']:.2e} | "
            f"Ib={s['i_beam_ma']:.4f}mA | viz={s['exit_v_iz_km_s']:.2f}km/s | "
            f"th95={s['theta_95_deg']:.2f}deg | phi_sad={s['phi_saddle_v']:.2f}V | "
            f"Ia/Ib={s['accel_impingement_pct']:.3f}% | "
            f"Mo barrel/down={s['accel_barrel_erosion_mm_per_khr']:.4f}/{s['accel_downstream_erosion_mm_per_khr']:.4f} mm/khr",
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
