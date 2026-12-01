"""Benchmark E4: Electrospray / Ionic Liquid Ion Source (ILIS -- MIT iEPS / Busek BET-300)
Hybrid GPU P3M (Particle-Particle Particle-Mesh) Multi-Species Fragmenting Plume &
Time-of-Flight (ToF) Mass Spectrometry CLI.

Runs the canonical EMI-BF4 positive-mode single-emitter ILIS benchmark natively on NVIDIA
Warp (CUDA + CPU) with:
  * Exact emitter-tip (``z_tip = 80 um, r_tip = 5 um, V_emit = +1,500 V``) + extractor grid
    (``z_ext = 230 um, t_ext = 30 um, r_ap = 125 um, V_ext = 0 V``) Laplace + self-consistent
    axisymmetric space-charge Poisson field solved to FP64 residual ``< 1e-11``.
  * Native Warp 3D short-range Particle-Particle (PP) Coulomb repulsion with smooth Ewald
    splitting ``erfc(r / (sqrt(2) r_s))`` (toggleable via ``--no-pp`` for PM-only ablation).
  * Multi-species EMI-BF4 monomer/dimer/trimer emission and field-assisted metastable dimer
    and trimer fragmentation ``k_frag(|E|) = k_0 * exp(gamma * sqrt(|E|))`` conserving exact
    mass, charge, and momentum while tracking ballistic neutral fragments ``[EMI-BF4]^0``.
  * Virtual Time-of-Flight (ToF) Faraday-cup mass spectrometer at ``L_ToF = 0.50 m`` and
    single-emitter / 480-emitter MIT iEPS propulsion metrics compared against published data.

Exports:
  * ``--output-json``: Full machine-readable benchmark telemetry, propulsion & ToF report
  * ``--output-md``:   Publication-grade Markdown summary & experimental reference table
  * ``--output-snapshot``: Compressed ``.npz`` containing 3D particle snapshot
    ``(x_um, y_um, z_um, vx, vy, vz, species_id, fragmented_flag)``, 2D ``(r, z)`` potential
    and space-charge/beam density maps, and full synthetic ToF curve ``(t_tof_us, i_norm)``.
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
from typing import Any, Literal

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODERN_DIR = REPO_ROOT / "modern"
if str(MODERN_DIR / "src") not in sys.path:
    sys.path.insert(0, str(MODERN_DIR / "src"))
if str(MODERN_DIR) not in sys.path:
    sys.path.insert(0, str(MODERN_DIR))

from cft_revival.pic2d.electrospray_p3m import (
    ILIS_EXPERIMENTAL_REF,
    ElectrosprayConfig,
    ElectrosprayGeometry,
    ElectrosprayP3MSimulation,
    EMIBF4SpeciesConfig,
    P3MConfig,
)

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

SCHEMA_VERSION = "open-cft.paper-electrospray-p3m.v1"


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
        except (RuntimeError, OSError):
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


def _render_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    cfg = report["config"]
    fv = report["field_verification"]
    pr = report["propulsion"]
    tof = report["tof_summary"]
    pf = report["performance"]
    cnt = report["counters"]
    ref = ILIS_EXPERIMENTAL_REF["performance_reference"]
    mode_label = "Hybrid P3M (PM + Exact 3D PP)" if cfg["p3m"]["enable_pp"] else "PM-Only Ablation (--no-pp)"

    lines = [
        "# Open-CFT Benchmark E4: Electrospray ILIS Hybrid GPU P3M (EMI-BF4 Positive Mode)",
        "",
        f"- **Timestamp (UTC):** `{hw['timestamp_utc']}`",
        f"- **Device:** `{report['run']['backend']}` ({hw.get('gpu_name') or hw['platform']})",
        f"- **Force Mode:** `{mode_label}`",
        (f"- **Operating Point:** `V_emit = +{cfg['geometry']['v_emit_v']:.0f} V`, "
        f"`I_emit = {cfg['current_na']:.1f} nA`, `macro_weight = {cfg['macro_weight']:.1f}`"),
        (f"- **PM Mesh:** `{cfg['p3m']['nr']} x {cfg['p3m']['nz']}` "
        f"(`r in [0, 250] um`, `z in [0, 600] um`, `z_tip = 80 um`, `r_tip = 5 um`, "
        f"`z_ext = 230 um`, `r_ap = 125 um`)"),
        (f"- **Duration:** `{cfg['duration_ns']:.1f} ns` (`{cnt['total_steps']}` steps @ "
        f"`dt = {cfg['dt_ps']:.1f} ps`, steady window from `{cfg['steady_start_ns']:.1f} ns`)"),
        (f"- **Throughput:** `{pf['steps_per_sec']:.1f} steps/s` (`{pf['ms_per_step']:.3f} ms/step`, "
        f"`{pf['particle_steps_per_sec']:.3e} particle-steps/s`, wall `{pf['wall_s']:.2f} s`)"),
        "",
        "## Propulsion & Plume Performance vs Published MIT iEPS / BET-300 Reference",
        "",
        "| Metric | Open-CFT E4 | Published Ref. | Source / Note |",
        "| --- | ---: | ---: | --- |",
        f"| Tip Electric Field `E_tip` (V/m) | `{fv['tip_electric_field_v_m']:.3e}` | `> 1.0e8` | Taylor-cone apex (`r_tip = 5 um`) |",
        f"| Laplace / SC Poisson Residual | `{fv['laplace_rel_residual']:.2e}` / `{fv['last_sc_rel_residual']:.2e}` | `< 1.0e-11` | FP64 axisymmetric FVM |",
        f"| Single-Emitter Thrust `F_1` (uN) | `{pr['thrust_single_un']:.4f}` | -- | Steady exit-plane momentum flux |",
        f"| 480-Emitter Array Thrust `F_480` (uN) | `{pr['thrust_array_480_un']:.2f}` | `{ref['array_480_thrust_range_un'][0]:.0f}--{ref['array_480_thrust_range_un'][1]:.0f}` | MIT iEPS 480-emitter scaling |",
        f"| Specific Impulse `I_sp` (s) | `{pr['isp_s']:.1f}` | `{ref['isp_range_s'][0]:.0f}--{ref['isp_range_s'][1]:.0f}` | EMI-BF4 positive mode |",
        f"| Polydispersive Efficiency `eta_p` | `{pr['polydispersive_efficiency']:.4f}` | `{ref['polydispersive_efficiency_range'][0]:.2f}--{ref['polydispersive_efficiency_range'][1]:.2f}` | `F^2 / (2 m_dot P_beam)` |",
        f"| Beam Divergence Half-Angle `theta_95` (deg) | `{pr['theta_95_deg']:.2f}` | `{ref['theta_95_range_deg'][0]:.0f}--{ref['theta_95_range_deg'][1]:.0f}` | Current-weighted 95% half-angle |",
        f"| Extractor Intercepted Current (%) | `{pr['extractor_interception_frac'] * 100.0:.3f}%` | `< 1.0%` | `z in [230, 260] um, r >= 125 um` |",
        "",
        "## Synthetic Time-of-Flight (ToF) Mass Spectrometry (`L_ToF = 0.50 m`)",
        "",
        "| ToF Feature | Value | Analytical `t_ToF` (us) |",
        "| --- | ---: | ---: |",
        f"| Monomer `EMI+` (`111.17 amu`) Step Drop | `{tof['monomer_step_drop']:.3f}` | `{tof['t_monomer_theory_us']:.2f}` |",
        f"| Acceleration-Zone Fragmentation Ramp Drop | `{tof['frag_ramp_drop']:.3f}` | `{tof['t_monomer_theory_us']:.2f}--{tof['t_dimer_theory_us']:.2f}` |",
        f"| Dimer `[EMI-BF4]EMI+` (`309.02 amu`) Step Drop | `{tof['dimer_step_drop']:.3f}` | `{tof['t_dimer_theory_us']:.2f}` |",
        f"| Trimer `[EMI-BF4]2 EMI+` (`506.87 amu`) Step Drop | `{tof['trimer_step_drop']:.3f}` | `{tof['t_trimer_theory_us']:.2f}` |",
        "",
        (f"- **Total Metastable Fragmentations:** `{cnt['total_fragmentations']}` "
        f"(`{pr['fragmented_ion_fraction'] * 100.0:.1f}%` of exiting charged ions fragmented in flight)"),
        (f"- **Steady Exit Samples:** `{cnt['exit_plane_steady_count']}` "
        f"(`{pr['n_charged_exit_steady']}` charged + `{pr['n_neutral_exit_steady']}` ballistic neutrals)"),
        "",
    ]
    return "\n".join(lines)


def run_electrospray_benchmark(
    *,
    device: Literal["cuda", "cpu"] = "cuda",
    quick: bool = False,
    duration_ns: float | None = None,
    steady_start_ns: float | None = None,
    dt_ps: float = 8.0,
    current_na: float = 1600.0,
    v_emit: float = 1500.0,
    macro_weight: float | None = None,
    enable_pp: bool = True,
    enable_pm_space_charge: bool = True,
    enable_fragmentation: bool = True,
    pm_solver: Literal["direct_lu", "warp_pcg"] = "direct_lu",
    seed: int = 42,
    output_json: Path | None = None,
    output_md: Path | None = None,
    output_snapshot: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Benchmark E4 and optionally write JSON, Markdown, and NPZ snapshot artifacts."""
    nr, nz = (150, 360) if quick else (200, 480)
    dur_ns = duration_ns if duration_ns is not None else (42.0 if quick else 56.0)
    if steady_start_ns is not None:
        ss_ns = steady_start_ns
    else:
        ss_ns = min(22.0 if quick else 24.0, 0.55 * dur_ns)
    w_macro = macro_weight if macro_weight is not None else (12.0 if quick else 8.0)

    cfg = ElectrosprayConfig(
        geometry=ElectrosprayGeometry(v_emit_v=float(v_emit)),
        species=EMIBF4SpeciesConfig(enable_fragmentation=bool(enable_fragmentation)),
        p3m=P3MConfig(
            nr=nr,
            nz=nz,
            enable_pp=bool(enable_pp),
            enable_pm_space_charge=bool(enable_pm_space_charge),
            pm_solver=pm_solver,
        ),
        current_na=float(current_na),
        dt_ps=float(dt_ps),
        duration_ns=float(dur_ns),
        steady_start_ns=float(ss_ns),
        macro_weight=float(w_macro),
        device=device,
        seed=int(seed),
    )

    sim = ElectrosprayP3MSimulation(cfg)
    raw = sim.run(verbose=verbose)
    hw = _collect_hardware_metadata(device)

    tof = raw["tof"]
    tof_summary = {
        "n_charged_samples": int(tof["n_charged_samples"]),
        "t_monomer_theory_us": float(tof["t_monomer_theory_us"]),
        "t_dimer_theory_us": float(tof["t_dimer_theory_us"]),
        "t_trimer_theory_us": float(tof["t_trimer_theory_us"]),
        "monomer_step_drop": float(tof["monomer_step_drop"]),
        "frag_ramp_drop": float(tof["frag_ramp_drop"]),
        "dimer_step_drop": float(tof["dimer_step_drop"]),
        "trimer_step_drop": float(tof["trimer_step_drop"]),
    }

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "hardware": hw,
        "run": {
            "backend": "warp-cuda" if device == "cuda" else "warp-cpu",
            "quick": bool(quick),
            "enable_pp": bool(enable_pp),
            "enable_pm_space_charge": bool(enable_pm_space_charge),
            "enable_fragmentation": bool(enable_fragmentation),
        },
        "config": raw["config"],
        "experimental_reference": ILIS_EXPERIMENTAL_REF,
        "field_verification": raw["field_verification"],
        "propulsion": raw["propulsion"],
        "tof_summary": tof_summary,
        "tof_curve": {
            "t_tof_us": tof["t_tof_us"].tolist(),
            "i_norm": tof["i_norm"].tolist(),
        },
        "counters": raw["counters"],
        "performance": raw["performance"],
        "series": raw["series"],
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(_render_markdown(report), encoding="utf-8")
    if output_snapshot is not None:
        output_snapshot.parent.mkdir(parents=True, exist_ok=True)
        p3d = raw["particles_3d"]
        f2d = raw["fields_2d"]
        np.savez_compressed(
            output_snapshot,
            # Full 3D particle snapshot
            x_um=p3d["x_um"],
            y_um=p3d["y_um"],
            z_um=p3d["z_um"],
            vx=p3d["vx"],
            vy=p3d["vy"],
            vz=p3d["vz"],
            species_id=p3d["species_id"],
            fragmented_flag=p3d["fragmented_flag"],
            # 2D (r, z) potential & space-charge / beam density maps
            r_um=f2d["r_um"],
            z_um_grid=f2d["z_um"],
            phi_v=f2d["phi_v"],
            phi_laplace_v=f2d["phi_laplace_v"],
            phi_sc_v=f2d["phi_sc_v"],
            er_v_m=f2d["er_v_m"],
            ez_v_m=f2d["ez_v_m"],
            emag_v_m=f2d["emag_v_m"],
            rho_c_m3=f2d["rho_c_m3"],
            beam_density_m3=f2d["beam_density_m3"],
            emitter_mask=f2d["emitter_mask"],
            extractor_mask=f2d["extractor_mask"],
            # Full synthetic ToF mass spectrometry curve
            t_tof_us=tof["t_tof_us"],
            i_norm=tof["i_norm"],
            didt_norm=tof["didt_norm"],
        )

    if verbose:
        pr = raw["propulsion"]
        fv = raw["field_verification"]
        pf = raw["performance"]
        print(
            f"[E4 DONE] {'P3M' if enable_pp else 'PM-only'} | "
            f"{pf['steps_per_sec']:.1f} steps/s ({pf['ms_per_step']:.3f} ms/step, "
            f"{pf['particle_steps_per_sec']:.2e} p-steps/s) | "
            f"E_tip={fv['tip_electric_field_v_m']:.2e} V/m | "
            f"F1={pr['thrust_single_un']:.4f} uN (F480={pr['thrust_array_480_un']:.1f} uN) | "
            f"Isp={pr['isp_s']:.1f} s | eta_p={pr['polydispersive_efficiency']:.3f} | "
            f"theta_95={pr['theta_95_deg']:.2f} deg | "
            f"ext={pr['extractor_interception_frac'] * 100.0:.3f}% | "
            f"ToF(M/R/D/T)={tof_summary['monomer_step_drop']:.2f}/"
            f"{tof_summary['frag_ramp_drop']:.2f}/"
            f"{tof_summary['dimer_step_drop']:.2f}/"
            f"{tof_summary['trimer_step_drop']:.2f}",
            flush=True,
        )
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Open-CFT Benchmark E4: Electrospray ILIS (MIT iEPS / Busek BET-300) "
            "Hybrid GPU P3M Multi-Species Fragmenting Plume & ToF Mass Spectrometry"
        ),
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Execution backend (default: cuda)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke preset (150x360 PM mesh, 42 ns, macro_weight=12)",
    )
    parser.add_argument(
        "--duration-ns",
        type=float,
        default=None,
        help="Simulated duration in nanoseconds (default: 56.0, or 42.0 with --quick)",
    )
    parser.add_argument(
        "--steady-start-ns",
        type=float,
        default=None,
        help="Start of steady-state accumulation window in ns",
    )
    parser.add_argument(
        "--dt-ps",
        type=float,
        default=8.0,
        help="Timestep in picoseconds (default: 8.0)",
    )
    parser.add_argument(
        "--current-na",
        type=float,
        default=1600.0,
        help="Single-emitter emission current in nanoamperes (default: 1600.0)",
    )
    parser.add_argument(
        "--v-emit",
        type=float,
        default=1500.0,
        help="Emitter bias voltage in Volts (default: 1500.0)",
    )
    parser.add_argument(
        "--macro-weight",
        type=float,
        default=None,
        help="Real ions per computational particle (default: 8.0, or 12.0 with --quick)",
    )
    parser.add_argument(
        "--no-pp",
        action="store_true",
        help="Disable short-range 3D PP Coulomb kernel (PM-only ablation)",
    )
    parser.add_argument(
        "--no-pm-space-charge",
        action="store_true",
        help="Disable self-consistent axisymmetric PM space-charge Poisson solve",
    )
    parser.add_argument(
        "--no-fragmentation",
        action="store_true",
        help="Disable metastable dimer/trimer field-assisted fragmentation",
    )
    parser.add_argument(
        "--pm-solver",
        choices=("direct_lu", "warp_pcg"),
        default="direct_lu",
        help="Axisymmetric PM Poisson linear solver (default: direct_lu)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--output-json", type=Path, default=None, help="Write JSON telemetry report")
    parser.add_argument("--output-md", type=Path, default=None, help="Write Markdown summary report")
    parser.add_argument(
        "--output-snapshot",
        type=Path,
        default=None,
        help="Write compressed .npz (3D particles, 2D r-z maps, and ToF curve)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress logs")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_electrospray_benchmark(
        device=args.device,
        quick=args.quick,
        duration_ns=args.duration_ns,
        steady_start_ns=args.steady_start_ns,
        dt_ps=args.dt_ps,
        current_na=args.current_na,
        v_emit=args.v_emit,
        macro_weight=args.macro_weight,
        enable_pp=not args.no_pp,
        enable_pm_space_charge=not args.no_pm_space_charge,
        enable_fragmentation=not args.no_fragmentation,
        pm_solver=args.pm_solver,
        seed=args.seed,
        output_json=args.output_json,
        output_md=args.output_md,
        output_snapshot=args.output_snapshot,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
