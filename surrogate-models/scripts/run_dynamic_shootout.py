#!/usr/bin/env python3
"""Head-to-head macro-step dynamic rollout shootout comparing GraPHIC surrogate methods.

Benchmarks open-loop autoregressive plasma evolution (breathing-mode ionization waves,
rotating E x B spoke perturbations, and mid-run throttle steps) across all discovered
methods (e.g. ``ufno-2d`` vs. ``transolver``).

Examples:
  # Quick dynamic shootout on RTX 5090
  python surrogate-models/scripts/run_dynamic_shootout.py --quick --device cuda

  # Full 18-step (36 us) open-loop rollout comparison with JSON + Markdown reports
  python surrogate-models/scripts/run_dynamic_shootout.py \
      --methods ufno-2d transolver \
      --num-trajectories 96 --num-steps 20 --epochs 40 --device cuda \
      --output-json scratch/dynamic_shootout.json \
      --output-md scratch/dynamic_shootout.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

SURROGATE_ROOT = Path(__file__).resolve().parent.parent
if str(SURROGATE_ROOT) not in sys.path:
    sys.path.insert(0, str(SURROGATE_ROOT))

from common.dynamics import (  # noqa: E402
    DynamicShootoutResult,
    GraphicTrajectoryDataset,
    SyntheticPlasmaDynamicsDataset,
    apply_dynamic_normalization,
    fit_dynamic_normalization,
    format_dynamic_shootout_markdown,
    train_and_evaluate_dynamic_method,
)
from common.registry import available_methods  # noqa: E402


class _TrajSubsetView(torch.utils.data.Dataset):
    def __init__(self, samples: list[dict[str, torch.Tensor]], stats: Any) -> None:
        self._samples = samples
        self._stats = stats

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return apply_dynamic_normalization(self._samples[idx], self._stats)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apples-to-apples macro-step dynamic rollout shootout across surrogate methods."
    )
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--dataset", type=str, default=None, help="Directory of traj_*.npz files.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--unroll-steps", type=int, default=4)
    parser.add_argument("--num-trajectories", type=int, default=96)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--dt-us", type=float, default=2.0)
    parser.add_argument("--nr", type=int, default=24)
    parser.add_argument("--nz", type=int, default=48)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.quick:
        args.epochs = min(args.epochs, 15)
        args.num_trajectories = min(args.num_trajectories, 40)
        args.num_steps = min(args.num_steps, 14)

    methods = tuple(args.methods) if args.methods else available_methods()
    if not methods:
        raise RuntimeError(f"No surrogate methods discovered under {SURROGATE_ROOT}")

    if args.dataset:
        full = GraphicTrajectoryDataset(args.dataset)
        raw = full.raw_samples
        dataset_desc = f"GraphicTrajectoryDataset({args.dataset}, N={len(raw)})"
    else:
        full = SyntheticPlasmaDynamicsDataset(
            num_trajectories=args.num_trajectories,
            num_steps=args.num_steps,
            dt_us=args.dt_us,
            nr=args.nr,
            nz=args.nz,
            seed=args.seed,
        )
        raw = full.raw_samples
        total_us = args.num_steps * args.dt_us
        dataset_desc = (
            f"SyntheticPlasmaDynamicsDataset(N={len(raw)}, {args.num_steps}x{args.dt_us:.1f}us={total_us:.0f}us, "
            f"{args.nr}x{args.nz})"
        )

    n = len(raw)
    n_val = max(2, int(round(n * args.val_fraction)))
    n_train = n - n_val
    stats = fit_dynamic_normalization(raw[:n_train])
    train_ds = _TrajSubsetView(raw[:n_train], stats)
    val_ds = _TrajSubsetView(raw[n_train:], stats)

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    dev_label = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    if not args.quiet:
        print("=" * 92)
        print(f"GraPHIC Dynamic Macro-Step Rollout Shootout | {dataset_desc}")
        print(
            f"Methods: {', '.join(methods)} | Device: {dev_label} | "
            f"Train={len(train_ds)}, Val={len(val_ds)}, Epochs={args.epochs}, UnrollK={args.unroll_steps}"
        )
        print("=" * 92, flush=True)

    results: list[DynamicShootoutResult] = []
    for method in methods:
        if not args.quiet:
            print(f"\n>>> Benchmarking dynamic rollout: {method}", flush=True)
        _, res = train_and_evaluate_dynamic_method(
            method,
            train_ds,
            val_ds,
            stats,
            device=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            unroll_steps=args.unroll_steps,
            seed=args.seed,
            verbose=not args.quiet,
        )
        results.append(res)

    md_table = format_dynamic_shootout_markdown(results)

    # Per-horizon rollout error table
    horizon_lines = ["", "## Open-Loop Rollout RMSE vs. Macro-Step Horizon", ""]
    if results:
        h_len = len(results[0].per_step_rmse)
        pick = sorted(set([0, min(3, h_len - 1), min(7, h_len - 1), min(11, h_len - 1), h_len - 1]))
        hdr = " | ".join(f"Step {i+1} ({(i+1)*args.dt_us:.0f} us)" for i in pick)
        horizon_lines.append(f"| Method | {hdr} |")
        horizon_lines.append("| :--- | " + " | ".join(["---:"] * len(pick)) + " |")
        for r in results:
            vals = " | ".join(f"{r.per_step_rmse[i]:.4f}" for i in pick)
            horizon_lines.append(f"| `{r.method}` | {vals} |")

    full_md = (
        f"# GraPHIC Dynamic Macro-Step Rollout Shootout\n\n"
        f"- **Dataset**: `{dataset_desc}`\n"
        f"- **Device**: `{dev_label}`\n"
        f"- **Split**: `{len(train_ds)}` train / `{len(val_ds)}` val, `{args.epochs}` epochs (curriculum unroll `K={args.unroll_steps}`)\n\n"
        f"{md_table}\n"
        + "\n".join(horizon_lines)
        + "\n"
    )

    print("\n" + md_table + "\n" + "\n".join(horizon_lines) + "\n", flush=True)

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": dataset_desc,
            "device": dev_label,
            "epochs": args.epochs,
            "unroll_steps": args.unroll_steps,
            "dt_us": args.dt_us,
            "train_trajectories": len(train_ds),
            "val_trajectories": len(val_ds),
            "results": [r.to_dict() for r in results],
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"Wrote JSON dynamic shootout report -> {out_p}")

    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(full_md, encoding="utf-8")
        if not args.quiet:
            print(f"Wrote Markdown dynamic shootout report -> {out_m}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
