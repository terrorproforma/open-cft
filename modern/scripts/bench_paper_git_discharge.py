"""Benchmark G2: NSTAR 30 cm Ring-Cusp Gridded Ion Thruster (GIT) 2D-rz Discharge Chamber CLI.

Runs the canonical unscaled NASA NSTAR 30 cm ring-cusp cylindrical 2D-rz discharge chamber
benchmark (Wirz & Katz 2005, J. Propuls. Power 21(4), 638-647; Goebel & Katz 2008 Ch. 4)
natively on NVIDIA Warp (CUDA + CPU fallback, whole-step CUDA Graph capture, zero per-step
host synchronization) and compares against published NSTAR TH15 validation observables:

  * Discharge loss ``eta_d = (I_d * V_d) / I_beam`` (ref: ``185-210 eV/ion``)
  * Propellant utilization efficiency ``eta_u = I_beam / (e * Q_feed)`` (ref: ``0.85-0.90``)
  * Double-to-single ion current ratio ``I(Xe2+) / I(Xe+)`` (ref: ``0.10-0.18``)
  * Radial beam flatness ``F_r = <J_i> / J_i,max`` at screen grid (ref: ``0.45-0.65``)
  * Electron primary confinement & cusp leak width vs hybrid Larmor ``2 sqrt(r_Le * r_Li)``

Exports:
  * ``--output-json``: Full machine-readable benchmark telemetry & NSTAR TH15 comparison
  * ``--output-md``:   Publication-grade Markdown summary & NSTAR TH15 validation table
  * ``--output-snapshot``: Full 2D ``(nr+1, nz+1)`` ``.npz`` arrays: ``r_mm``, ``z_mm``,
    ``phi_v``, ``n_e_m3``, ``n_xe1_m3``, ``n_xe2_m3``, ``t_e_ev``, ``b_r_t``, ``b_z_t``,
    ``psi``, ``j_beam_r``, ``n_n_m3``, ``j_e_wall_z``, plus time-series history.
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

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODERN_SRC = _REPO_ROOT / "modern" / "src"
if str(_MODERN_SRC) not in sys.path:
    sys.path.insert(0, str(_MODERN_SRC))

from cft_revival.pic2d.git_discharge import (
    DEFAULT_NSTAR_SPEC,
    NSTAR_TH15_REF,
    GITDischargeConfig,
    GITDischargeSolver,
    GITRunResult,
)

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

SCHEMA_VERSION = "open-cft.paper-nstar-git-discharge.v1"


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


def _collect_hardware_metadata(requested_device: str) -> dict[str, Any]:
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
    if wp is not None:
        warp_version = getattr(wp, "__version__", None)
        try:
            wp.init()
            cuda_available = bool(wp.is_cuda_available())
            if cuda_available:
                gpu_name = str(wp.get_cuda_device().name)
        except (RuntimeError, ValueError, OSError):
            cuda_available = False

    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_sha": git_sha,
        "warp_version": warp_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "requested_device": requested_device,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_nstar_comparison(res: GITRunResult) -> dict[str, Any]:
    """Compare simulated observables against published NSTAR TH15 reference ranges."""
    ref = NSTAR_TH15_REF["validation_observables"]
    op = NSTAR_TH15_REF["operating_point"]
    s = res.summary
    mag = res.magnetic_verification

    def _in_band(val: float, band: list[float]) -> bool:
        return isfinite(val) and float(band[0]) <= float(val) <= float(band[1])

    cusp_mt = [
        mag["backplate_cusp_b_t"] * 1.0e3,
        mag["mid_wall_cusp_b_t"] * 1.0e3,
        mag["front_wall_cusp_b_t"] * 1.0e3,
    ]
    return {
        "discharge_loss_ev_per_ion": {
            "open_cft": s["discharge_loss_ev_per_ion"],
            "nstar_th15_ref": ref["discharge_loss_ev_per_ion"],
            "nstar_th15_range": ref["discharge_loss_range_ev_per_ion"],
            "within_ref_band": _in_band(
                s["discharge_loss_ev_per_ion"], ref["discharge_loss_range_ev_per_ion"]
            ),
        },
        "propellant_utilization": {
            "open_cft": s["propellant_utilization"],
            "nstar_th15_ref": ref["propellant_utilization"],
            "nstar_th15_range": ref["propellant_utilization_range"],
            "within_ref_band": _in_band(
                s["propellant_utilization"], ref["propellant_utilization_range"]
            ),
        },
        "double_to_single_ratio": {
            "open_cft_beam": s["double_to_single_beam_ratio"],
            "open_cft_volume": s["double_to_single_volume_ratio"],
            "nstar_th15_ref": ref["double_to_single_ratio"],
            "nstar_th15_range": ref["double_to_single_range"],
            "within_ref_band": _in_band(
                s["double_to_single_beam_ratio"], ref["double_to_single_range"]
            ),
        },
        "beam_flatness": {
            "open_cft": s["beam_flatness"],
            "nstar_th15_ref": ref["beam_flatness"],
            "nstar_th15_range": ref["beam_flatness_range"],
            "within_ref_band": _in_band(s["beam_flatness"], ref["beam_flatness_range"]),
        },
        "beam_current_a": {
            "open_cft": s["beam_current_a"],
            "nstar_th15_ref": op["beam_current_a"],
        },
        "discharge_current_a": {
            "open_cft": s["discharge_current_a"],
            "nstar_th15_ref": op["discharge_current_a"],
        },
        "wall_cusp_fields_mt": {
            "open_cft": cusp_mt,
            "ref_range_mt": op["wall_cusp_b_range_mt"],
            "all_within_band": all(_in_band(v, op["wall_cusp_b_range_mt"]) for v in cusp_mt),
        },
        "axis_bucket_b_max_mt": {
            "open_cft": mag["axis_max_b_t"] * 1.0e3,
            "ref_max_mt": op["axis_bucket_b_max_mt"],
            "below_5mt_bucket": bool(mag["axis_max_b_t"] * 1.0e3 < op["axis_bucket_b_max_mt"]),
        },
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render publication-grade Markdown summary and NSTAR TH15 validation table."""
    hw = payload["hardware"]
    cfg = payload["config"]
    perf = payload["performance"]
    s = payload["summary"]
    mag = payload["magnetic_verification"]
    ref = NSTAR_TH15_REF["validation_observables"]
    op = NSTAR_TH15_REF["operating_point"]

    eta_d_str = (
        f"{s['discharge_loss_ev_per_ion']:.1f} eV/ion"
        if s["discharge_loss_ev_per_ion"] is not None
        else "N/A"
    )
    prim_conf_str = (
        f"{s['primary_confinement_ratio']:.2f}x ballistic"
        if s["primary_confinement_ratio"] is not None
        else "inf (0 wall losses)"
    )

    lines = [
        "# Benchmark G2: NSTAR 30 cm Ring-Cusp Gridded Ion Thruster (GIT) 2D-rz Discharge Chamber",
        "",
        f"- **Timestamp (UTC):** `{hw['timestamp_utc']}`",
        f"- **Host / Hardware:** `{hw['hostname']}` — `{hw.get('gpu_name') or hw['platform']}` (`{payload['device']}`)",
        f"- **Warp Version:** `{hw['warp_version']}` | **Git SHA:** `{hw['git_sha']}`",
        (
            f"- **Chamber Geometry:** True unscaled NSTAR `R_ch = 15.0 cm`, `L_ch = 16.0 cm` (`30 cm` dia), "
            f"mesh `{cfg['nr']} x {cfg['nz']}` (`dr = {cfg['dr_m'] * 1e3:.2f} mm`, `dz = {cfg['dz_m'] * 1e3:.2f} mm`)"
        ),
        (
            f"- **Run Parameters:** `target_pairs = {cfg['target_pairs']:,}`, `dt = {cfg['dt_s'] * 1e12:.1f} ps`, "
            f"`steps = {perf['total_steps']:,}`, `duration = {perf['duration_us']:.3f} us`"
        ),
        "",
        "## Performance & GPU Execution Telemetry",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Wall-clock elapsed (post-warmup) | `{perf['elapsed_s']:.3f} s` |",
        f"| Throughput | `{perf['steps_per_sec']:,.1f} steps/s` (`{perf['ms_per_step']:.3f} ms/step`) |",
        f"| Mean live macro-particles | `{perf['mean_total_particles']:,.0f}` |",
        f"| Particle-step throughput | `{perf['particle_steps_per_sec']:.3e} p-steps/s` (`{perf['ns_per_particle_step']:.2f} ns/p-step`) |",
        f"| CUDA Graph captures / compactions | `{perf['graph_captures']}` / `{perf['compactions']}` |",
        f"| Final FP64 Poisson relative residual | `{s['poisson_rel_residual']:.3e}` |",
        f"| Exact `int64` fixed-point charge error | `{s['charge_conservation']['err_net_q_fp_ulps']} ULPs` |",
        "",
        "## NSTAR TH15 Validation Observables (Wirz & Katz 2005; Goebel & Katz 2008 Ch. 4)",
        "",
        "| Observable | Open-CFT (Warp 2D-rz) | NSTAR TH15 Ref. | Ref. Band |",
        "| --- | ---: | ---: | --- |",
        f"| Discharge Loss `eta_d = (I_d V_d) / I_beam` | {eta_d_str} | {ref['discharge_loss_ev_per_ion']:.0f} eV/ion | {ref['discharge_loss_range_ev_per_ion'][0]:.0f}--{ref['discharge_loss_range_ev_per_ion'][1]:.0f} eV/ion |",
        f"| Propellant Utilization `eta_u = I_beam / (e Q_feed)` | {s['propellant_utilization']:.3f} | {ref['propellant_utilization']:.2f} | {ref['propellant_utilization_range'][0]:.2f}--{ref['propellant_utilization_range'][1]:.2f} |",
        f"| Double-to-Single Current Ratio `I(Xe2+) / I(Xe+)` | {s['double_to_single_beam_ratio']:.4f} (vol: {s['double_to_single_volume_ratio']:.4f}) | {ref['double_to_single_ratio']:.2f} | {ref['double_to_single_range'][0]:.2f}--{ref['double_to_single_range'][1]:.2f} |",
        f"| Radial Beam Flatness `F_r = <J_i> / J_i,max` | {s['beam_flatness']:.3f} | {ref['beam_flatness']:.2f} | {ref['beam_flatness_range'][0]:.2f}--{ref['beam_flatness_range'][1]:.2f} |",
        f"| Extracted Ion Beam Current `I_beam` | {s['beam_current_a']:.3f} A (`Xe+`: {s['beam_current_xe1_a']:.3f} A, `Xe2+`: {s['beam_current_xe2_a']:.3f} A) | {op['beam_current_a']:.2f} A | `T_s = 0.67` |",
        f"| Discharge Current `I_d` | {s['discharge_current_a']:.3f} A (cathode emit: {s['cathode_emission_current_a']:.2f} A) | {op['discharge_current_a']:.1f} A | `V_d = 25 V` |",
        f"| Bulk Bucket `T_e` / `n_e` / `phi_p` | `{s['bulk_te_ev']:.2f} eV` / `{s['bulk_ne_m3']:.2e} m^-3` / `{s['bulk_phi_v']:.2f} V` | `~4.5 eV` / `~2e17 m^-3` / `~28 V` | Goebel & Katz Ch. 4 |",
        "",
        "## 3-Ring-Cusp Magnetic Bucket & Primary Electron Confinement",
        "",
        f"- **Stokes `div(B)` Flux Relative Residual:** `{mag['max_stokes_flux_rel']:.3e}` (strict `< 1e-14`)",
        (
            f"- **Wall Cusp Magnitudes (Backplate / Mid-Wall / Front-Wall):** "
            f"`{mag['backplate_cusp_b_t'] * 1e3:.1f} mT` / `{mag['mid_wall_cusp_b_t'] * 1e3:.1f} mT` / "
            f"`{mag['front_wall_cusp_b_t'] * 1e3:.1f} mT` "
            f"(alternating polarities: `{mag['alternating_polarities']}`)"
        ),
        (
            f"- **Interior Field-Free Magnetic Bucket:** axis max `|B| = {mag['axis_max_b_t'] * 1e3:.2f} mT` (`< 5 mT`), "
            f"bucket mean `|B| = {mag['bucket_mean_b_t'] * 1e3:.2f} mT`"
        ),
        (
            f"- **Hybrid Larmor Leak Width:** `2 sqrt(r_Le * r_Li) = {s['hybrid_larmor_half_width_mm']:.2f} mm` "
            f"(full `4 r_h = {s['hybrid_larmor_full_width_mm']:.2f} mm`, `r_Le = {s['r_le_mm']:.3f} mm`, "
            f"`r_Li = {s['r_li_mm']:.2f} mm`)"
        ),
        (
            f"- **Measured Wall Cusp Electron Leak FWHM:** `{s['measured_cusp_fwhm_mm']:.2f} mm` "
            f"(`{s['cusp_wall_localization_fraction'] * 100.0:.1f}%` of wall electron flux localized within `+/-20 mm` of cusps)"
        ),
        (
            f"- **Primary Electron Confinement:** `{prim_conf_str}` (`{s['n_primary_electrons_live']}` live primaries, "
            f"`{s['primary_inelastic_collisions']}` inelastic bucket events, `{s['primary_wall_losses']}` wall losses)"
        ),
        (
            f"- **Biagi-v7.1 + Xe2+ MCC Tallies:** elastic `{s['mcc_elastic_events']:,}`, "
            f"excitation `{s['mcc_excitation_events']:,}`, "
            f"`Xe -> Xe+` `{s['mcc_iz1_events']:,}`, direct `Xe -> Xe2+` `{s['mcc_iz2_direct_events']:,}`, "
            f"stepwise `Xe+ -> Xe2+` `{s['mcc_iz2_stepwise_events']:,}`"
        ),
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark G2: NSTAR 30 cm Ring-Cusp GIT 2D-rz Discharge Chamber (NVIDIA Warp GPU/CPU)."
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
        help="Fast verification preset (nr=30, nz=32, target_pairs=25000, dt=200 ps, 0.50 us on CUDA / 0.05 us on CPU).",
    )
    parser.add_argument(
        "--duration-us",
        type=float,
        default=None,
        help="Physical simulation duration in microseconds (default: 2.0 us; 0.50 us CUDA / 0.05 us CPU in --quick).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Explicit step count override (overrides --duration-us).",
    )
    parser.add_argument(
        "--dt-ps",
        type=float,
        default=None,
        help="Time step in picoseconds (default: 200.0 ps).",
    )
    parser.add_argument("--nr", type=int, default=None, help="Radial cells nr (default: 60; 30 in --quick).")
    parser.add_argument("--nz", type=int, default=None, help="Axial cells nz (default: 64; 32 in --quick).")
    parser.add_argument(
        "--target-pairs",
        type=int,
        default=None,
        help="Initial macro-particle ion/electron pairs (default: 60000; 25000 in --quick).",
    )
    parser.add_argument("--seed", type=int, default=2005, help="Deterministic RNG seed (default: 2005).")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture.")
    parser.add_argument("--output-json", type=Path, default=None, help="Path to write JSON telemetry report.")
    parser.add_argument("--output-md", type=Path, default=None, help="Path to write Markdown summary report.")
    parser.add_argument("--output-snapshot", type=Path, default=None, help="Path to write NPZ 2D snapshot.")
    parser.add_argument("--quiet", action="store_true", help="Suppress console summary output.")
    return parser


def run_cli(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)

    is_cpu = args.device == "cpu"
    if args.quick:
        nr = args.nr if args.nr is not None else 30
        nz = args.nz if args.nz is not None else 32
        target_pairs = args.target_pairs if args.target_pairs is not None else (8_000 if is_cpu else 25_000)
        dt_ps = args.dt_ps if args.dt_ps is not None else 200.0
        duration_us = args.duration_us if args.duration_us is not None else (0.05 if is_cpu else 0.50)
    else:
        nr = args.nr if args.nr is not None else 60
        nz = args.nz if args.nz is not None else 64
        target_pairs = args.target_pairs if args.target_pairs is not None else 60_000
        dt_ps = args.dt_ps if args.dt_ps is not None else 200.0
        duration_us = args.duration_us if args.duration_us is not None else 2.0

    cfg = GITDischargeConfig(
        nr=nr,
        nz=nz,
        dt_s=float(dt_ps) * 1.0e-12,
        target_pairs=target_pairs,
        use_cuda_graph=not args.no_cuda_graph,
        seed=args.seed,
        device=args.device,
        spec=DEFAULT_NSTAR_SPEC,
    )
    solver = GITDischargeSolver(cfg)
    result = solver.run(steps=args.steps, duration_us=None if args.steps is not None else duration_us)

    payload: dict[str, Any] = _json_safe(
        {
            "schema_version": SCHEMA_VERSION,
            "hardware": _collect_hardware_metadata(args.device),
            "device": result.device,
            "config": result.config,
            "magnetic_verification": result.magnetic_verification,
            "summary": result.summary,
            "nstar_comparison": build_nstar_comparison(result),
            "nstar_reference": NSTAR_TH15_REF,
            "performance": result.performance,
            "history": result.history,
        }
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown_report(payload), encoding="utf-8")

    if args.output_snapshot is not None:
        args.output_snapshot.parent.mkdir(parents=True, exist_ok=True)
        hist_t = np.array([h["time_us"] for h in result.history], dtype=np.float64)
        hist_ib = np.array([h["i_beam_a"] for h in result.history], dtype=np.float64)
        hist_id = np.array([h["i_discharge_a"] for h in result.history], dtype=np.float64)
        hist_ne = np.array([h["n_e"] for h in result.history], dtype=np.float64)
        hist_xe1 = np.array([h["n_xe1"] for h in result.history], dtype=np.float64)
        hist_xe2 = np.array([h["n_xe2"] for h in result.history], dtype=np.float64)
        np.savez_compressed(
            args.output_snapshot,
            r_mm=result.r_mm,
            z_mm=result.z_mm,
            phi_v=result.phi_v,
            n_e_m3=result.n_e_m3,
            n_xe1_m3=result.n_xe1_m3,
            n_xe2_m3=result.n_xe2_m3,
            t_e_ev=result.t_e_ev,
            b_r_t=result.b_r_t,
            b_z_t=result.b_z_t,
            psi=result.psi,
            n_n_m3=result.n_n_m3,
            j_beam_r=result.j_beam_r,
            j_e_wall_z=result.j_e_wall_z,
            history_time_us=hist_t,
            history_i_beam_a=hist_ib,
            history_i_discharge_a=hist_id,
            history_n_e=hist_ne,
            history_n_xe1=hist_xe1,
            history_n_xe2=hist_xe2,
        )

    if not args.quiet:
        print(render_markdown_report(payload))

    return payload


def main(argv: Sequence[str] | None = None) -> int:
    run_cli(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
