"""Command-line interface for the standalone GraPHIC Python package.

Entrypoints:
    graphic info
    graphic list
    graphic run <preset> [--quick] [--device cuda|cpu] [--steps N] [--output-json PATH]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

from . import __version__

PRESETS: dict[str, str] = {
    "git-optics": "NSTAR single-aperture gridded ion optics + CEX erosion (2D-rz)",
    "git-discharge": "Unscaled 30 cm NSTAR ring-cusp gridded-ion discharge chamber (2D-rz)",
    "charoy2019": "Charoy et al. (2019) 2D axial-azimuthal Hall thruster ECDI benchmark",
    "spt100": "SPT-100 annular Hall thruster Exact ECsim-MG + SEE + ECDI (2D-rz)",
    "penning-spoke": "LANDMARK 2D crossed-field Penning spoke instability benchmark",
    "magnetic-nozzle": "Axisymmetric 2D-rz magnetic nozzle / helicon plume detachment",
    "electrospray": "Electrospray / ILIS hybrid 3D GPU P3M + fragmentation + ToF",
}


def _cmd_info(args: argparse.Namespace) -> int:
    import numpy as np

    from cft_revival.pic2d import mcc
    from cft_revival.pic2d.annular_hall import load_spt100_cross_sections

    warp_version = "not installed"
    devices: list[str] = []
    try:
        import warp as wp

        wp.init()
        warp_version = getattr(wp, "__version__", "unknown")
        devices = [str(d) for d in wp.get_devices()]
    except Exception as exc:
        warp_version = f"unavailable ({exc})"

    xs = load_spt100_cross_sections()
    cu_dir = Path(mcc.__file__).resolve().parent / "cuda"
    cu_files = sorted(p.name for p in cu_dir.glob("*.cu")) if cu_dir.is_dir() else []

    payload = {
        "graphic_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "warp": warp_version,
        "devices": devices,
        "spec_dir": str(mcc.SPEC_DIR),
        "xenon_xs_verified": bool(xs is not None),
        "bundled_cuda_sources": cu_files,
        "presets": list(PRESETS.keys()),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"GraPHIC v{payload['graphic_version']}")
        print(f"  Python / NumPy : {payload['python']} / {payload['numpy']}")
        print(f"  NVIDIA Warp    : {payload['warp']}")
        print(f"  Devices        : {', '.join(devices) if devices else 'none'}")
        print(f"  Spec data dir  : {payload['spec_dir']} (Xenon SHA-256 verified)")
        print(f"  CUDA .cu files : {', '.join(cu_files) if cu_files else 'none'}")
        print(f"  CLI presets    : {', '.join(PRESETS.keys())}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps(PRESETS, indent=2))
        return 0
    print("Available GraPHIC simulation presets:\n")
    for name, desc in PRESETS.items():
        print(f"  {name:18s} {desc}")
    print("\nExample:\n  graphic run git-optics --quick --device cuda")
    return 0


def _to_jsonable(obj: Any) -> Any:
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _cmd_run(args: argparse.Namespace) -> int:
    preset = args.preset
    device = args.device
    quick = bool(args.quick)
    seed = int(args.seed)

    result_payload: dict[str, Any]
    if preset == "git-optics":
        from cft_revival.pic2d.git_ion_optics import NSTAROpticsConfig, NSTAROpticsSolver

        steps = args.steps or (200 if quick else 4000)
        cfg = NSTAROpticsConfig(
            nr=32 if quick else 48,
            nz=160 if quick else 322,
            device=device,
            use_cuda_graph=(device == "cuda" and not args.no_cuda_graph),
            seed=seed,
        )
        res = NSTAROpticsSolver(cfg).run(total_steps=steps, diag_interval=max(steps // 4, 1))
        result_payload = {
            "preset": preset,
            "device": res.device,
            "total_steps": res.total_steps,
            "elapsed_s": res.elapsed_s,
            "steps_per_sec": res.steps_per_sec,
            "ns_per_particle_step": res.ns_per_particle_step,
            "summary": res.summary,
        }
    elif preset == "git-discharge":
        from cft_revival.pic2d.git_discharge import GITDischargeConfig, GITDischargeSolver

        steps = args.steps or (200 if quick else 33334)
        cfg = GITDischargeConfig(
            nr=30 if quick else 60,
            nz=32 if quick else 64,
            target_pairs=4000 if quick else 60000,
            device=device,
            use_cuda_graph=(device == "cuda" and not args.no_cuda_graph),
            seed=seed,
        )
        res = GITDischargeSolver(cfg).run(steps=steps)
        result_payload = {
            "preset": preset,
            "device": res.device,
            "performance": res.performance,
            "magnetic_verification": res.magnetic_verification,
            "summary": res.summary,
        }
    elif preset == "charoy2019":
        from cft_revival.pic2d.landmark_hall_2d import LandmarkHall2DConfig, LandmarkHall2DSolver

        steps = args.steps or (400 if quick else 400000)
        cfg = LandmarkHall2DConfig(
            nx=128 if quick else 500,
            ny=64 if quick else 256,
            ppc=16 if quick else 100,
            device=device,
            use_cuda_graph=(device == "cuda" and not args.no_cuda_graph),
            seed=seed,
        )
        res = LandmarkHall2DSolver(cfg).run(n_steps=steps, diag_interval=max(steps // 4, 1))
        result_payload = {
            "preset": preset,
            "device": res.device,
            "total_steps": res.total_steps,
            "elapsed_s": res.elapsed_s,
            "steps_per_sec": res.steps_per_sec,
            "ns_per_particle_step": res.ns_per_particle_step,
            "summary": res.summary,
        }
    elif preset == "penning-spoke":
        from cft_revival.pic2d.landmark_penning_2d import (
            LandmarkPenning2DConfig,
            LandmarkPenning2DSolver,
        )

        steps = args.steps or (400 if quick else 200000)
        cfg = LandmarkPenning2DConfig(
            nx=64 if quick else 256,
            ny=64 if quick else 256,
            ppc=16 if quick else 112,
            device=device,
            seed=seed,
        )
        res = LandmarkPenning2DSolver(cfg).run(n_steps=steps, diag_interval=max(steps // 4, 1))
        result_payload = {
            "preset": preset,
            "device": res.device,
            "total_steps": res.total_steps,
            "elapsed_s": res.elapsed_s,
            "steps_per_sec": res.steps_per_sec,
            "ns_per_particle_step": res.ns_per_particle_step,
            "summary": res.summary,
        }
    elif preset == "magnetic-nozzle":
        from cft_revival.pic2d.magnetic_nozzle import MagneticNozzleConfig, MagneticNozzleSolver

        steps = args.steps or (300 if quick else 200000)
        cfg = MagneticNozzleConfig(
            nr=32 if quick else 64,
            nz=64 if quick else 128,
            ppc_throat=12 if quick else 32,
            device=device,
            use_cuda_graph=(device == "cuda" and not args.no_cuda_graph),
            seed=seed,
        )
        res = MagneticNozzleSolver(cfg).run(total_steps=steps, diag_interval=max(steps // 4, 1))
        result_payload = {
            "preset": preset,
            "device": res.device,
            "total_steps": res.total_steps,
            "elapsed_s": res.elapsed_s,
            "magnetic_divergence": res.magnetic_divergence,
            "performance": res.performance,
            "summary": res.summary,
        }
    elif preset == "electrospray":
        from cft_revival.pic2d.electrospray_p3m import (
            ElectrosprayConfig,
            ElectrosprayP3MSimulation,
            P3MConfig,
        )

        cfg = ElectrosprayConfig(
            p3m=P3MConfig(nr=100 if quick else 200, nz=240 if quick else 480, enable_pp=True),
            duration_ns=5.0 if quick else 100.0,
            steady_start_ns=2.5 if quick else 50.0,
            macro_weight=4.0 if quick else 1.0,
            device=device,
            seed=seed,
        )
        out = ElectrosprayP3MSimulation(cfg).run(verbose=False)
        result_payload = {
            "preset": preset,
            "device": device,
            "performance": out.get("performance", {}),
            "propulsion": out.get("propulsion", {}),
            "field_verification": out.get("field_verification", {}),
        }
    elif preset == "spt100":
        from cft_revival.pic2d.annular_hall import (
            SPT100Spec,
            build_spt100_pic_config,
            load_spt100_cross_sections,
        )
        from cft_revival.pic2d.simulation import PIC2DSimulation

        steps = args.steps or (100 if quick else 100000)
        cfg, field_map, _ = build_spt100_pic_config(
            SPT100Spec(),
            grid_scale=1.0,
            target_pairs=8000 if quick else 25000,
            seed=seed,
        )
        backend = "warp-cuda" if device == "cuda" else "warp-cpu"
        sim = PIC2DSimulation(
            cfg,
            field_map,
            cross_sections=load_spt100_cross_sections(),
            backend=backend,
            device="cuda:0" if device == "cuda" else "cpu",
            step_graph=(device == "cuda" and not args.no_cuda_graph),
        )
        state = sim.run(steps=steps)
        result_payload = {
            "preset": preset,
            "device": device,
            "steps": steps,
            "time_ns": float(state.time_s * 1e9),
            "n_electrons": int(len(state.electrons.r_m)),
            "n_ions": int(len(state.ions.r_m)),
            "phi_max_v": float(state.phi_v.max()),
        }
    else:
        print(f"Unknown preset: {preset}", file=sys.stderr)
        return 2

    clean = _to_jsonable(result_payload)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_path}")
    print(json.dumps(clean, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="graphic",
        description="GraPHIC: GPU-native kinetic plasma simulator for electric propulsion.",
    )
    parser.add_argument("--version", action="version", version=f"graphic-pic {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show version, GPU devices, and cross-section integrity.")
    p_info.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_info.set_defaults(func=_cmd_info)

    p_list = sub.add_parser("list", help="List built-in thruster simulation presets.")
    p_list.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_list.set_defaults(func=_cmd_list)

    p_run = sub.add_parser("run", help="Run a built-in thruster simulation preset.")
    p_run.add_argument("preset", choices=sorted(PRESETS.keys()), help="Thruster preset name.")
    p_run.add_argument("--quick", action="store_true", help="Run a fast reduced-grid smoke test.")
    p_run.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="Compute device.")
    p_run.add_argument("--steps", type=int, default=None, help="Override total simulation steps.")
    p_run.add_argument("--seed", type=int, default=42, help="RNG seed.")
    p_run.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA graph capture.")
    p_run.add_argument("--output-json", type=str, default=None, help="Write JSON output to file.")
    p_run.set_defaults(func=_cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
