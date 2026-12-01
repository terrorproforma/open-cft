"""Publication Benchmark CLI for M1: Axisymmetric 2D-rz Magnetic Nozzle /
Helicon Plume Expansion & Plasma Detachment Benchmark (NVIDIA Warp CUDA + CPU).

Runs Open-CFT's native NVIDIA Warp 2D3V axisymmetric magnetic nozzle PIC-ECsim
engine (:class:`~cft_revival.pic2d.magnetic_nozzle.MagneticNozzleSolver`) and
compares quantitatively against:

  * **E. Ahedo & M. Merino (2010)**, *Phys. Plasmas* 17, 073501 — 2D supersonic
    ambipolar acceleration (``M_0 = 1 -> M > 2.5-3.5``), azimuthal diamagnetic
    electron current ``J_theta(r, z)``, positive magnetic-nozzle thrust
    augmentation ``F_mag = integral(-J_theta * B_r * 2 pi r dr dz) > 0``, and
    downstream inertial plasma detachment (``theta_ion < theta_B``).
  * **K. Takahashi et al. (2011/2019)**, *PRL* 107, 235001; *Rev. Mod. Plasma
    Phys.* 3, 3; **M. Martinez-Sanchez et al. (2015)**, *Phys. Plasmas* 22,
    053501 — adiabatic magnetic-mirror electron cooling and effective polytropic
    law ``gamma_e in [1.1, 1.4]`` in a current-free expanding helicon plume.

Exports:
  * ``--output-json``: Full machine-readable benchmark telemetry & comparison
  * ``--output-md``:   Publication-grade Markdown summary report
  * ``--output-snapshot``: Full 2D ``(nr+1, nz+1)`` ``.npz`` arrays (``r_mm``,
    ``z_mm``, ``phi_v``, ``n_e_m3``, ``n_i_m3``, ``t_e_ev``, ``v_iz_kms``,
    ``v_ir_kms``, ``j_theta_a_m2``, ``b_r_t``, ``b_z_t``, ``psi``) plus
    centerline Mach / potential / polytropic / detachment profiles and history.

Usage
-----
Fast GPU verification on RTX 5090 / H100:
    python modern/scripts/bench_paper_magnetic_nozzle.py \\
        --device cuda --quick \\
        --output-json scratch/magnozzle_quick.json \\
        --output-md scratch/magnozzle_quick.md \\
        --output-snapshot scratch/magnozzle_quick.npz

Full production 2D-rz magnetic nozzle run:
    python modern/scripts/bench_paper_magnetic_nozzle.py \\
        --device cuda --nr 64 --nz 128 --duration-us 16.0 \\
        --b0-mt 30.0 --te0-ev 15.0 \\
        --output-json scratch/magnozzle_prod.json \\
        --output-md scratch/magnozzle_prod.md \\
        --output-snapshot scratch/magnozzle_prod.npz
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

from cft_revival.pic2d.magnetic_nozzle import (
    MAGNOZZLE_ANALYTICAL_REF,
    MagneticNozzleConfig,
    MagneticNozzleResult,
    MagneticNozzleSolver,
)

SCHEMA_VERSION = "open-cft.paper-magnetic-nozzle.v1"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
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
        if cuda_available and device_str.startswith("cuda"):
            gpu_name = str(wp.get_device(device_str).name)
    except (ImportError, RuntimeError, ValueError, OSError):
        cuda_available = False

    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_sha": git_sha,
        "warp_version": warp_version,
        "cuda_available": cuda_available,
        "hardware": gpu_name if gpu_name else (platform.processor() or "CPU"),
        "device": device_str,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark M1: Axisymmetric 2D-rz Magnetic Nozzle / Helicon Plume "
            "Expansion & Plasma Detachment (Ahedo & Merino 2010; Takahashi)."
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
        help="Fast smoke/verification preset (32x64, dt=150 ps, 11.0 us on CUDA; 24x48, 0.8 us on CPU).",
    )
    parser.add_argument(
        "--duration-us",
        type=float,
        default=14.0,
        help="Physical simulation duration in microseconds (default: 14.0 us).",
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
        default=80.0,
        help="Time step in picoseconds (default: 80.0 ps).",
    )
    parser.add_argument(
        "--nr",
        type=int,
        default=64,
        help="Radial cells nr over [0, 8.0 cm] (default: 64).",
    )
    parser.add_argument(
        "--nz",
        type=int,
        default=128,
        help="Axial cells nz over [0, 16.0 cm] (default: 128).",
    )
    parser.add_argument(
        "--b0-mt",
        type=float,
        default=30.0,
        help="Peak throat magnetic field B_0 in mT (default: 30.0 mT).",
    )
    parser.add_argument(
        "--te0-ev",
        type=float,
        default=15.0,
        help="Throat isotropic Maxwellian electron temperature T_e0 in eV (default: 15.0 eV).",
    )
    parser.add_argument(
        "--n0-m3",
        type=float,
        default=5.0e15,
        help="Peak throat plasma density n_0 in m^-3 (default: 5.0e15 m^-3).",
    )
    parser.add_argument(
        "--propellant",
        choices=("Ar", "Xe"),
        default="Ar",
        help="Ion species: Ar (Takahashi Tohoku nozzle, default) or Xe.",
    )
    parser.add_argument(
        "--ppc",
        type=int,
        default=48,
        help="Target throat macro-particles per cell per species (default: 48).",
    )
    parser.add_argument(
        "--scheme",
        choices=("ecsim", "explicit_cic"),
        default="ecsim",
        help="Field solver scheme: ecsim (implicit-dielectric-screened, default) or explicit_cic.",
    )
    parser.add_argument(
        "--ecsim-pcg-iters",
        type=int,
        default=14,
        help="Fixed FP64 GPU PCG iterations per step for ecsim (default: 14).",
    )
    parser.add_argument(
        "--diag-interval",
        type=int,
        default=None,
        help="Steps between diagnostic records (default: auto ~15-25 samples).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2010,
        help="RNG seed (default: 2010).",
    )
    parser.add_argument(
        "--no-cuda-graph",
        action="store_true",
        help="Disable whole-step CUDA Graph capture.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON telemetry & analytical comparison report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown comparison report.",
    )
    parser.add_argument(
        "--output-snapshot",
        type=Path,
        default=None,
        help="Optional path to write NPZ full 2D (nr+1, nz+1) snapshot & centerline diagnostics.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-interval progress output.",
    )
    return parser


def _build_analytical_comparison(res: MagneticNozzleResult) -> dict[str, Any]:
    s = res.summary
    mag = res.magnetic_divergence
    ref = MAGNOZZLE_ANALYTICAL_REF["theory_targets"]
    prop = str(s["propellant"])
    theory_drop_norm = (
        ref["ambipolar_drop_norm_ar"] if prop == "Ar" else ref["ambipolar_drop_norm_xe"]
    )
    theory_mach = float(np.sqrt(1.0 + 2.0 * theory_drop_norm))
    gamma_lo, gamma_hi = ref["effective_polytropic_gamma_e_range"]
    mach_lo, mach_hi = ref["downstream_mach_range"]

    return {
        "magnetic_field_div_free": bool(mag["max_stokes_flux_rel"] < 1.0e-14),
        "magnetic_field_decay_gt_10x": bool(
            mag["axial_decay_factor"] > ref["b_decay_factor_min"]
            and mag["b_exit_axis_t"] * 1.0e3 < ref["b_exit_max_mt"]
        ),
        "poisson_residual_lt_1e11": bool(s["poisson_residual_rel"] < 1.0e-11),
        "exact_charge_conservation": bool(
            s["charge_conservation_e_rel"] < 1.0e-13 and s["charge_conservation_i_rel"] < 1.0e-13
        ),
        "supersonic_acceleration": bool(s["mach_exit"] > 1.8),
        "mach_exit_in_canonical_band": bool(mach_lo <= s["mach_exit"] <= mach_hi),
        "theory_current_free_drop_norm": float(theory_drop_norm),
        "theory_current_free_mach": theory_mach,
        "polytropic_gamma_in_band": bool(gamma_lo <= s["gamma_e_effective"] <= gamma_hi),
        "diamagnetic_thrust_positive": bool(s["f_mag_mn"] > 0.0 and s["thrust_augmentation_ratio"] > 1.0),
        "inertial_detachment_verified": bool(s["theta_ion_deg"] < s["theta_b_deg"]),
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    hw = payload["hardware"]
    cfg = payload["config"]
    perf = payload["performance"]
    s = payload["summary"]
    mag = payload["magnetic_divergence"]
    cmp_d = payload["analytical_comparison"]

    lines = [
        "# Benchmark M1: Axisymmetric 2D-rz Magnetic Nozzle / Helicon Plume Expansion",
        "",
        f"- **Timestamp (UTC):** `{hw['timestamp_utc']}`",
        f"- **Host / Hardware:** `{hw['hostname']}` — `{hw['hardware']}` (`{hw['device']}`, Warp `{hw.get('warp_version')}`)",
        f"- **Scheme & Propellant:** `{cfg['scheme']}` | `{cfg['propellant']}+` (`c_s0 = {s['bohm_speed_kms']:.2f} km/s`)",
        (
            f"- **Domain & Mesh:** `r in [0, {cfg['r_max_m']*100:.1f} cm]`, `z in [0, {cfg['l_z_m']*100:.1f} cm]`, "
            f"throat `R_0 = {cfg['r_throat_m']*100:.2f} cm`, coil `R_coil = {cfg['r_coil_m']*100:.1f} cm` | "
            f"`{cfg['nr']} x {cfg['nz']}` (`dr = {cfg['dr_m']*1e3:.3f} mm`, `dz = {cfg['dz_m']*1e3:.3f} mm`)"
        ),
        f"- **Duration:** `{perf['duration_us']:.3f} us` (`{perf['total_steps']:,}` steps @ `dt = {cfg['dt_s']*1e12:.1f} ps`)",
        (
            f"- **Throughput:** `{perf['steps_per_sec']:,.1f} steps/s` (`{perf['ms_per_step']:.3f} ms/step`, "
            f"`{perf['mean_total_particles']:,.0f}` mean particles, `{perf['ns_per_particle_step']:.2f} ns/p-step`, "
            f"`{perf['graph_captures']}` CUDA graph captures, `{perf['compactions']}` compactions)"
        ),
        "",
        "## Ahedo & Merino (2010) / Takahashi Quantitative Physics Diagnostics",
        "",
        "| Observable | Open-CFT (Warp 2D3V) | Analytical / Literature Reference |",
        "| --- | ---: | --- |",
        f"| Throat peak magnetic field `B_z(0, 0)` | {mag['b0_throat_t']*1e3:.2f} mT | {cfg['b0_t']*1e3:.1f} mT (exact) |",
        f"| Downstream axis field `B_z(0, L_z)` | {mag['b_exit_axis_t']*1e3:.3f} mT ({mag['axial_decay_factor']:.1f}x decay) | < 2.5 mT (> 10x decay) |",
        f"| Magnetic `div(B)` Stokes flux rel. error | `{mag['max_stokes_flux_rel']:.2e}` | `< 1e-15` (exact Biot-Savart curl) |",
        f"| Floating throat potential `phi(0, 0)` | {s['phi_throat_v']:.2f} V | ~{cmp_d['theory_current_free_drop_norm']*cfg['te0_ev']:.1f} V (`{cmp_d['theory_current_free_drop_norm']:.2f} T_e0/e`) |",
        f"| Ambipolar potential drop `Delta_phi` (exit) | {s['delta_phi_exit_v']:.2f} V (`{s['norm_delta_phi_exit']:.2f} T_e0/e`) | Monotonic drop along nozzle |",
        f"| Ion Mach number `M_throat -> M_exit` | `{s['mach_throat']:.2f} -> {s['mach_exit']:.2f}` (peak `{s['mach_peak']:.2f}`) | `1.0 -> 2.5-3.5` (supersonic) |",
        f"| Downstream ion velocity `v_iz,exit` | {s['v_iz_exit_kms']:.2f} km/s | `M * c_s0` (`c_s0 = {s['bohm_speed_kms']:.2f} km/s`) |",
        f"| Electron cooling `T_e(throat -> exit)` | {s['t_e_throat_ev']:.2f} -> {s['t_e_exit_ev']:.2f} eV (`T_perp`: {s['t_e_perp_throat_ev']:.2f} -> {s['t_e_perp_exit_ev']:.2f} eV) | Adiabatic magnetic-mirror cooling |",
        f"| Effective polytropic index `gamma_e` | `{s['gamma_e_effective']:.3f}` (temp: `{s['gamma_e_temp_fit']:.3f}`, phi: `{s['gamma_e_potential_fit']:.3f}`) | `1.10 - 1.40` (Takahashi / Martinez-Sanchez) |",
        f"| Peak diamagnetic current `J_theta,min` | {s['j_theta_min_a_m2']:.1f} A/m^2 | `< 0` (diamagnetic electron drift) |",
        f"| Throat pressure+momentum thrust `F_0` | {s['f0_throat_mn']:.4f} mN | Baseline sonic throat thrust |",
        f"| Magnetic Lorentz thrust `F_mag` | **{s['f_mag_mn']:+.4f} mN** | `> 0` (`integral(-J_theta B_r dV)`) |",
        f"| Total nozzle thrust `F_total = F_0 + F_mag` | **{s['f_total_mn']:.4f} mN** (`{s['thrust_augmentation_ratio']:.3f}x F_0`) | `> F_0` (Ahedo & Merino 2010) |",
        f"| Inertial plasma detachment `theta_ion` vs `theta_B` | **{s['theta_ion_deg']:.2f} deg** vs **{s['theta_b_deg']:.2f} deg** (`Delta = {s['detachment_deficit_deg']:+.2f} deg`) | `theta_ion < theta_B` (detached) |",
        f"| Downstream current balance `I_e,out / I_i,out` | `{s['current_balance_ratio']:.3f}` (`{s['i_e_out_a']*1e3:.2f}` / `{s['i_i_out_a']*1e3:.2f}` mA) | `~1.0` (current-free plume) |",
        f"| Axisymmetric Poisson FP64 relative residual | `{s['poisson_residual_rel']:.2e}` | `< 1e-11` |",
        f"| Exact `int64` charge conservation rel. error | `e={s['charge_conservation_e_rel']:.1e}`, `i={s['charge_conservation_i_rel']:.1e}` | `0.0` (bit-exact) |",
        "",
    ]
    return "\n".join(lines)


def save_snapshot_npz(path: Path, res: MagneticNozzleResult) -> None:
    """Save full 2D ``(nr+1, nz+1)`` arrays plus centerline and time-history diagnostics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cl = res.centerline
    hist = res.history
    s = res.summary
    np.savez_compressed(
        path,
        # Required 2D (nr+1, nz+1) snapshot fields and coordinate axes
        r_mm=res.r_m * 1.0e3,
        z_mm=res.z_m * 1.0e3,
        phi_v=res.phi_v,
        n_e_m3=res.n_e_m3,
        n_i_m3=res.n_i_m3,
        t_e_ev=res.t_e_ev,
        t_e_perp_ev=res.t_e_perp_ev,
        t_e_par_ev=res.t_e_par_ev,
        v_iz_kms=res.v_iz_kms,
        v_ir_kms=res.v_ir_kms,
        j_theta_a_m2=res.j_theta_a_m2,
        b_r_t=res.b_r_t,
        b_z_t=res.b_z_t,
        psi=res.psi,
        # Centerline 1D profiles (length nz+1)
        cl_z_mm=cl["z_mm"],
        cl_phi_v=cl["phi_v"],
        cl_delta_phi_v=cl["delta_phi_v"],
        cl_norm_delta_phi=cl["norm_delta_phi"],
        cl_n_e_m3=cl["n_e_m3"],
        cl_n_i_m3=cl["n_i_m3"],
        cl_ln_n0_over_n=cl["ln_n0_over_n"],
        cl_v_iz_kms=cl["v_iz_kms"],
        cl_mach=cl["mach"],
        cl_t_e_ev=cl["t_e_ev"],
        cl_t_e_perp_ev=cl["t_e_perp_ev"],
        cl_t_e_par_ev=cl["t_e_par_ev"],
        cl_mu_j_per_t=cl["mu_j_per_t"],
        cl_b_z_mt=cl["b_z_mt"],
        # Scalar polytropic, thrust & detachment diagnostics
        gamma_e_effective=np.float64(s["gamma_e_effective"]),
        gamma_e_temp_fit=np.float64(s["gamma_e_temp_fit"]),
        gamma_e_potential_fit=np.float64(s["gamma_e_potential_fit"]),
        f0_throat_mn=np.float64(s["f0_throat_mn"]),
        f_mag_mn=np.float64(s["f_mag_mn"]),
        f_total_mn=np.float64(s["f_total_mn"]),
        theta_ion_deg=np.float64(s["theta_ion_deg"]),
        theta_b_deg=np.float64(s["theta_b_deg"]),
        detachment_deficit_deg=np.float64(s["detachment_deficit_deg"]),
        # Time-series history
        hist_time_s=hist["time_s"],
        hist_phi_throat_v=hist["phi_throat_v"],
        hist_n_e_particles=hist["n_e_particles"],
        hist_n_i_particles=hist["n_i_particles"],
        hist_i_e_out_a=hist["i_e_out_a"],
        hist_i_i_out_a=hist["i_i_out_a"],
        hist_mach_exit=hist["mach_exit"],
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    nr = int(args.nr)
    nz = int(args.nz)
    dt_ps = float(args.dt_ps)
    duration_us = float(args.duration_us)
    ppc = int(args.ppc)
    ecsim_pcg_iters = int(args.ecsim_pcg_iters)

    # Resolve quick preset cleanly while allowing explicit user overrides
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    def _passed(flag: str) -> bool:
        return any(tok == flag or tok.startswith(flag + "=") for tok in raw_argv)

    if args.quick:
        is_cpu_req = args.device == "cpu"
        if not _passed("--nr"):
            nr = 24 if is_cpu_req else 32
        if not _passed("--nz"):
            nz = 48 if is_cpu_req else 64
        if not _passed("--dt-ps"):
            dt_ps = 150.0 if is_cpu_req else 160.0
        if not _passed("--duration-us") and args.steps is None:
            duration_us = 0.6 if is_cpu_req else 11.2
        if not _passed("--ppc"):
            ppc = 16 if is_cpu_req else 64
        if not _passed("--ecsim-pcg-iters"):
            ecsim_pcg_iters = 14

    dt_s = dt_ps * 1.0e-12
    total_steps = (
        int(args.steps)
        if args.steps is not None
        else max(1, round((duration_us * 1.0e-6) / dt_s))
    )

    cfg = MagneticNozzleConfig(
        nr=nr,
        nz=nz,
        b0_t=float(args.b0_mt) * 1.0e-3,
        te0_ev=float(args.te0_ev),
        n0_m3=float(args.n0_m3),
        propellant=args.propellant,
        dt_s=dt_s,
        ppc_throat=ppc,
        scheme=args.scheme,
        ecsim_pcg_iters=ecsim_pcg_iters,
        prefill_plume=False,
        use_cuda_graph=not bool(args.no_cuda_graph),
        seed=int(args.seed),
        device=args.device,
    )

    solver = MagneticNozzleSolver(cfg)
    diag_interval = (
        int(args.diag_interval)
        if args.diag_interval is not None
        else max(1, total_steps // 14)
    )
    res = solver.run(
        total_steps=total_steps,
        diag_interval=diag_interval,
        verbose=not bool(args.quiet),
    )

    hw = _collect_hardware_metadata(res.device)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "hardware": hw,
        "config": cfg.to_dict(),
        "reference": MAGNOZZLE_ANALYTICAL_REF,
        "magnetic_divergence": res.magnetic_divergence,
        "summary": res.summary,
        "analytical_comparison": _build_analytical_comparison(res),
        "performance": res.performance,
        "centerline": {k: v.tolist() for k, v in res.centerline.items()},
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(_json_safe(payload), indent=2) + "\n",
            encoding="utf-8",
        )

    md_text = render_markdown_report(payload)
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text + "\n", encoding="utf-8")

    if args.output_snapshot is not None:
        save_snapshot_npz(args.output_snapshot, res)

    if not args.quiet:
        print("\n" + md_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
