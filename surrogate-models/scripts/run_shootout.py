#!/usr/bin/env python3
"""Head-to-head shootout runner comparing GraPHIC surrogate methods.

Examples:
  # Quick smoke shootout (ufno-2d vs transolver on parametric 2D-rz plasma benchmark)
  python surrogate-models/scripts/run_shootout.py --quick --device cuda

  # Full shootout on an exported GraPHIC dataset directory
  python surrogate-models/scripts/run_shootout.py --dataset out/graphic_surrogate_ds --epochs 60 --device cuda --output-json out/shootout.json --output-md out/shootout.md

  # Compare a specific subset of methods
  python surrogate-models/scripts/run_shootout.py --methods ufno-2d transolver --epochs 30 --device cuda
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

from common.benchmark import (  # noqa: E402
    ShootoutResult,
    format_shootout_markdown,
    train_and_evaluate_method,
)
from common.dataset import (  # noqa: E402
    GraphicSurrogateDataset,
    SyntheticPlasmaBenchmarkDataset,
    fit_normalization,
)
from common.registry import available_methods  # noqa: E402


class _SubsetView(torch.utils.data.Dataset):
    """Index-sliced view sharing a single NormalizationStats object."""

    def __init__(self, samples: list[dict[str, torch.Tensor]], stats: Any) -> None:
        from common.dataset import apply_normalization

        self._samples = samples
        self._stats = stats
        self._apply = apply_normalization

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._apply(self._samples[idx], self._stats)


def _load_splits(args: argparse.Namespace):
    if args.dataset:
        full = GraphicSurrogateDataset(args.dataset)
        raw = full.raw_samples
        dataset_desc = f"GraphicSurrogateDataset({args.dataset}, N={len(raw)})"
    else:
        n_total = args.num_samples
        full = SyntheticPlasmaBenchmarkDataset(
            num_samples=n_total,
            nr=args.nr,
            nz=args.nz,
            seed=args.seed,
            stretched=not args.uniform_grid,
        )
        raw = full.raw_samples
        grid_kind = "uniform" if args.uniform_grid else "wall-stretched"
        dataset_desc = f"SyntheticPlasmaBenchmarkDataset(N={len(raw)}, {args.nr}x{args.nz}, {grid_kind})"

    n = len(raw)
    if n < 4:
        raise ValueError(f"Need at least 4 samples for train/val split, got {n}")
    n_val = max(2, int(round(n * args.val_fraction)))
    n_train = n - n_val
    train_raw = raw[:n_train]
    val_raw = raw[n_train:]

    stats = fit_normalization(train_raw)
    return _SubsetView(train_raw, stats), _SubsetView(val_raw, stats), stats, dataset_desc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apples-to-apples shootout across surrogate-models/<method>/ architectures."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Method folder names to compare (default: all discovered methods).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to exported GraPHIC dataset directory (omit for built-in parametric benchmark).",
    )
    parser.add_argument("--quick", action="store_true", help="Fast smoke shootout preset.")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--num-samples", type=int, default=96)
    parser.add_argument("--nr", type=int, default=32)
    parser.add_argument("--nz", type=int, default=64)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--uniform-grid", action="store_true", help="Disable radial wall stretching.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.quick:
        args.epochs = min(args.epochs, 12)
        args.num_samples = min(args.num_samples, 48)
        args.nr = min(args.nr, 24)
        args.nz = min(args.nz, 48)

    methods = tuple(args.methods) if args.methods else available_methods()
    if not methods:
        raise RuntimeError(f"No surrogate methods discovered under {SURROGATE_ROOT}")

    train_ds, val_ds, stats, dataset_desc = _load_splits(args)
    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    dev_label = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    if not args.quiet:
        print("=" * 84)
        print(f"GraPHIC Surrogate Shootout | {dataset_desc}")
        print(
            f"Methods: {', '.join(methods)} | Device: {dev_label} | "
            f"Train={len(train_ds)}, Val={len(val_ds)}, Epochs={args.epochs}"
        )
        print("=" * 84, flush=True)

    results: list[ShootoutResult] = []
    for method in methods:
        if not args.quiet:
            print(f"\n>>> Benchmarking method: {method}", flush=True)
        _, res = train_and_evaluate_method(
            method,
            train_ds,
            val_ds,
            stats,
            device=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            verbose=not args.quiet,
        )
        results.append(res)

    md_table = format_shootout_markdown(results)
    detail_lines = ["", "## Physical-Unit Per-Channel RMSE (Held-Out Validation)", ""]
    if results:
        ch_keys = list(results[0].per_channel_rmse.keys())
        detail_lines.append("| Method | " + " | ".join(ch_keys) + " |")
        detail_lines.append("| :--- | " + " | ".join(["---:"] * len(ch_keys)) + " |")
        for r in results:
            vals = " | ".join(f"{r.per_channel_rmse[k]:.4f}" for k in ch_keys)
            detail_lines.append(f"| `{r.method}` | {vals} |")

        obj_keys = list(results[0].per_objective_mae.keys())
        detail_lines.extend(["", "## Physical-Unit Thruster Objective MAE (Held-Out Validation)", ""])
        detail_lines.append("| Method | " + " | ".join(obj_keys) + " |")
        detail_lines.append("| :--- | " + " | ".join(["---:"] * len(obj_keys)) + " |")
        for r in results:
            vals = " | ".join(f"{r.per_objective_mae[k]:.4f}" for k in obj_keys)
            detail_lines.append(f"| `{r.method}` | {vals} |")

    full_md = (
        f"# GraPHIC Surrogate Shootout\n\n"
        f"- **Dataset**: `{dataset_desc}`\n"
        f"- **Device**: `{dev_label}`\n"
        f"- **Split**: `{len(train_ds)}` train / `{len(val_ds)}` val, `{args.epochs}` epochs\n\n"
        f"{md_table}\n"
        + "\n".join(detail_lines)
        + "\n"
    )

    print("\n" + md_table + "\n", flush=True)

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": dataset_desc,
            "device": dev_label,
            "epochs": args.epochs,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "results": [r.to_dict() for r in results],
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"Wrote JSON shootout report -> {out_p}")

    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(full_md, encoding="utf-8")
        if not args.quiet:
            print(f"Wrote Markdown shootout report -> {out_m}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
