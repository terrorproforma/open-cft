"""Exact Powis et al. (2025) (arXiv:2510.21261) 500 us Collisionless He-4 Penning Benchmark CLI.

Runs the exact Table 1 specification:
    256x256, 5 cm x 5 cm grounded square, B_z = 100 G (0.01 T),
    He-4 (m_i = 7291.712 m_e), collisionless, empty t=0,
    R_inj = 5 mm, I_e = -20 mA/m (15 eV), I_i = +8 mA/m (0.025 eV), W = 1e5,
    dt = 40 ps, N_t = 12,500,000 (500 us), N_print = 1,250, avg 200-500 us.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_MODERN = Path(__file__).resolve().parents[1]
if str(_MODERN / "src") not in sys.path:
    sys.path.insert(0, str(_MODERN / "src"))

import numpy as np

from cft_revival.pic2d.powis2025_penning import (
    POWIS2025_REFERENCE,
    Powis2025Config,
    Powis2025MultiGPUSolver,
    Powis2025Solver,
)
from cft_revival.pic2d.powis2025_tile import (
    Powis2025TileMultiGPUSolver,
    Powis2025TileSolver,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Exact Powis et al. (2025) 500 us Penning Benchmark")
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpus", type=int, default=1, help="Number of CUDA GPUs (1, 2, 4, or 8 via NVLink P2P)")
    p.add_argument("--tile-smem", action="store_true", help="Use Load-Balanced 32x32 Tile-SMEM + GPU 64-bin sort + side-stream inject engine")
    p.add_argument("--e-sort-every", type=int, default=125)
    p.add_argument("--i-sort-every", type=int, default=1250)
    p.add_argument("--duration-us", type=float, default=500.0)
    p.add_argument("--avg-start-us", type=float, default=200.0)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="Run 10 us smoke (250k steps)")
    p.add_argument("--graph-substeps", type=int, default=25)
    p.add_argument("--compact-interval", type=int, default=10000)
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--checkpoint-every-steps", type=int, default=1_250_000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--progress-every-steps", type=int, default=250_000)
    p.add_argument("--output-json", type=str, default=None)
    p.add_argument("--output-snapshot", type=str, default=None)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    dur_us = 10.0 if args.quick else float(args.duration_us)
    avg_start_us = 5.0 if args.quick else float(args.avg_start_us)
    total_steps = args.steps if args.steps is not None else int(round(dur_us / 0.000040))
    # Round to multiple of 1250
    total_steps = max(1250, (total_steps // 1250) * 1250)
    prog_every = 25_000 if args.quick else int(args.progress_every_steps)

    cfg = Powis2025Config(
        avg_start_us=avg_start_us,
        graph_substeps=int(args.graph_substeps),
        compact_interval_steps=int(args.compact_interval),
        use_cuda_graph=not args.no_cuda_graph,
        seed=int(args.seed),
        device=str(args.device),
    )
    if args.tile_smem:
        if int(args.gpus) > 1:
            solver = Powis2025TileMultiGPUSolver(
                cfg,
                n_gpus=int(args.gpus),
                e_sort_every=int(args.e_sort_every),
                i_sort_every=int(args.i_sort_every),
            )
            res = solver.run(
                total_steps=total_steps,
                progress_every_steps=prog_every,
                verbose=not args.quiet,
            )
        else:
            solver = Powis2025TileSolver(
                cfg,
                e_sort_every=int(args.e_sort_every),
                i_sort_every=int(args.i_sort_every),
            )
            res = solver.run(
                total_steps=total_steps,
                progress_every_steps=prog_every,
                verbose=not args.quiet,
            )
    elif int(args.gpus) > 1:
        solver = Powis2025MultiGPUSolver(cfg, n_gpus=int(args.gpus))
        res = solver.run(
            total_steps=total_steps,
            progress_every_steps=prog_every,
            verbose=not args.quiet,
        )
    else:
        solver = Powis2025Solver(cfg)
        res = solver.run(
            total_steps=total_steps,
            checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
            checkpoint_every_steps=int(args.checkpoint_every_steps),
            resume=bool(args.resume),
            progress_every_steps=prog_every,
            verbose=not args.quiet,
        )

    payload = {
        "benchmark": "Powis2025_LANDMARK_Penning_2D",
        "reference": POWIS2025_REFERENCE,
        "config": res.config,
        "device": res.device,
        "total_steps": res.total_steps,
        "duration_us": res.duration_us,
        "summary": res.summary,
        "spoke": res.spoke,
        "half_profiles": {
            "x_m": res.x_half_m.tolist(),
            "ni_m3": res.ni_half_m3.tolist(),
            "phi_v": res.phi_half_v.tolist(),
            "te_type1_ev": res.te_type1_half_ev.tolist(),
            "te_type1_valid_ev": res.te_type1_valid_half_ev.tolist(),
            "te_type2_ev": res.te_type2_half_ev.tolist(),
        },
    }

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"[Powis2025] Wrote JSON report to {out}", flush=True)

    if args.output_snapshot:
        snap = Path(args.output_snapshot)
        snap.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            snap,
            x_half_m=res.x_half_m,
            ni_half_m3=res.ni_half_m3,
            phi_half_v=res.phi_half_v,
            te_type1_half_ev=res.te_type1_half_ev,
            te_type1_valid_half_ev=res.te_type1_valid_half_ev,
            te_type2_half_ev=res.te_type2_half_ev,
            probe_time_us=res.probe_time_us,
            probe_ni_m3=res.probe_ni_m3,
            total_ions_real=res.total_ions_real,
            total_electrons_real=res.total_electrons_real,
            final_ni_2d_m3=res.final_ni_2d_m3,
            final_phi_2d_v=res.final_phi_2d_v,
        )
        if not args.quiet:
            print(f"[Powis2025] Wrote snapshot archive to {snap}", flush=True)

    if not args.quiet:
        print("\n=== Powis et al. (2025) Summary ===", flush=True)
        print(json.dumps(res.summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
