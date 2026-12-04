#!/usr/bin/env python3
"""Run a local GraPHIC MDO campaign wave sequentially on GPU or CPU.

Supports either:
  1. Executing a pre-generated ``plan.json`` (from ``plan_campaign.py``), OR
  2. Quick ad-hoc local sweeps via ``--problem <name> --n <int> --fidelity quick --device cuda|cpu``.

Writes preemption-safe per-design artifacts matching the GCP Spot worker layout:
  * ``plan.json``
  * ``results/<design_id>.json``
  * ``episodes/episode_<design_id>.npz``
  * ``episodes/manifest.json``
  * ``previews/<design_id>.json`` (downsampled <= 32x48 2D ``phi_v``, ``log10_ne``, ``te_ev``, ``v_iz_kms``)
  * ``status/shard_00.json`` (live heartbeat)
  * ``ledger.csv``

Examples:
  # Run a planned campaign with automatic resume
  python MDO/scripts/run_local_mdo.py --plan MDO/campaigns/git_tier0_v1/plan.json --device cuda --resume

  # Quick ad-hoc 4-design smoke sweep on GPU or CPU
  python MDO/scripts/run_local_mdo.py --problem git_optics --n 4 --fidelity quick --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

MDO_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MDO_ROOT.parent
for _p in (MDO_ROOT, REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core.evaluator import EvaluationResult  # noqa: E402
from core.ledger import (  # noqa: E402
    SURROGATE_TARGET_CHANNELS,
    CampaignLedger,
    export_surrogate_dataset_manifest,
)
from problems.registry import available_problems, get_problem  # noqa: E402
from scripts.plan_campaign import build_doe_plan  # noqa: E402

PREVIEW_FIELDS: tuple[str, ...] = ("phi_v", "log10_ne", "te_ev", "v_iz_kms")
MAX_PREVIEW_NR = 32
MAX_PREVIEW_NZ = 48


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _downsample_2d(arr: np.ndarray, max_r: int = MAX_PREVIEW_NR, max_z: int = MAX_PREVIEW_NZ) -> np.ndarray:
    """Downsample a 2D (nr, nz) array to at most (max_r, max_z) preserving endpoints."""
    a = np.asarray(arr, dtype=np.float32)
    nr, nz = a.shape
    r_idx = np.linspace(0, nr - 1, min(nr, max_r)).round().astype(np.int64)
    z_idx = np.linspace(0, nz - 1, min(nz, max_z)).round().astype(np.int64)
    return a[np.ix_(r_idx, z_idx)]


def build_field_preview(res: EvaluationResult) -> dict[str, Any] | None:
    """Build a compact <= 32x48 JSON preview payload for the live MDO web viewer."""
    ep = res.surrogate_episode
    if ep is None or res.status != "ok":
        return None
    target_fields = ep.get("target_fields")
    if target_fields is None or target_fields.ndim != 3:
        return None

    _, orig_nr, orig_nz = target_fields.shape
    chan_map = {name: idx for idx, name in enumerate(SURROGATE_TARGET_CHANNELS)}

    fields_out: dict[str, list[list[float]]] = {}
    ranges_out: dict[str, list[float]] = {}
    out_nr, out_nz = orig_nr, orig_nz

    for fname in PREVIEW_FIELDS:
        if fname not in chan_map or chan_map[fname] >= target_fields.shape[0]:
            continue
        raw_2d = np.nan_to_num(target_fields[chan_map[fname]], nan=0.0, posinf=0.0, neginf=0.0)
        ds = _downsample_2d(raw_2d)
        out_nr, out_nz = ds.shape
        fields_out[fname] = np.round(ds, 3).tolist()
        ranges_out[fname] = [round(float(np.min(ds)), 4), round(float(np.max(ds)), 4)]

    mask_out: list[list[int]] | None = None
    plasma_mask = ep.get("plasma_mask")
    if plasma_mask is not None:
        mask_2d = plasma_mask[0] if plasma_mask.ndim == 3 else plasma_mask
        mask_ds = _downsample_2d(mask_2d)
        mask_out = (mask_ds > 0.5).astype(np.int32).tolist()

    payload: dict[str, Any] = {
        "design_id": res.design_id,
        "problem": res.problem,
        "fidelity": res.fidelity,
        "nr": int(out_nr),
        "nz": int(out_nz),
        "shape": [int(out_nr), int(out_nz)],
        "original_shape": [int(orig_nr), int(orig_nz)],
        "fields": fields_out,
        "ranges": ranges_out,
    }
    if mask_out is not None:
        payload["plasma_mask"] = mask_out
    return payload


def _write_heartbeat(
    status_path: Path,
    *,
    shard_index: int,
    num_shards: int,
    campaign_id: str,
    problem_name: str,
    fidelity: str,
    device: str,
    state: str,
    current_design_id: str | None,
    completed_in_shard: int,
    total_in_shard: int,
    skipped_in_shard: int,
    ok_count: int,
    error_count: int,
    wall_times: list[float],
    t_start: float,
) -> None:
    mean_wall = float(np.mean(wall_times)) if wall_times else 0.0
    remaining = max(0, int(total_in_shard) - int(completed_in_shard))
    eta_s = round(remaining * mean_wall, 1) if (mean_wall > 0.0 and state != "completed") else 0.0
    now_iso = _utc_now_iso()
    payload = {
        "shard_id": int(shard_index),
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "campaign_id": campaign_id,
        "problem": problem_name,
        "fidelity": fidelity,
        "device": device,
        "gpu_name": device,
        "state": state,
        "current_design_id": current_design_id,
        "completed_count": int(completed_in_shard),
        "completed_in_shard": int(completed_in_shard),
        "total_assigned": int(total_in_shard),
        "total_in_shard": int(total_in_shard),
        "skipped_in_shard": int(skipped_in_shard),
        "ok_count": int(ok_count),
        "error_count": int(error_count),
        "mean_wall_time_s": round(mean_wall, 3),
        "eta_s": eta_s,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "updated_at": now_iso,
        "updated_at_utc": now_iso,
    }
    _atomic_write_json(status_path, payload)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute a GraPHIC MDO campaign locally (from plan.json or ad-hoc sweep)."
    )
    parser.add_argument(
        "--plan",
        type=str,
        default=None,
        help="Path to an existing plan.json created by plan_campaign.py.",
    )
    parser.add_argument(
        "--problem",
        choices=available_problems(),
        default=None,
        help="Thruster problem for ad-hoc execution when --plan is omitted.",
    )
    parser.add_argument(
        "--campaign-id",
        type=str,
        default=None,
        help="Campaign identifier (for ad-hoc mode; default auto-generated).",
    )
    parser.add_argument(
        "--campaign-dir",
        type=str,
        default=None,
        help="Campaign output directory (default: parent of --plan, or MDO/campaigns/<campaign_id>).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=4,
        help="Number of designs for ad-hoc mode when --plan is omitted (default: 4).",
    )
    parser.add_argument(
        "--fidelity",
        choices=("quick", "tier0", "tier1"),
        default=None,
        help="Simulation fidelity override (default: plan fidelity, or 'quick' in ad-hoc mode).",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Compute device passed to GraPHIC solver (default: cuda).",
    )
    parser.add_argument(
        "--doe-method",
        choices=("sobol", "lhs", "halton"),
        default="sobol",
        help="DoE sampler for ad-hoc mode (default: sobol).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base seed for ad-hoc mode (default: 42).")
    parser.add_argument(
        "--include-nominal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include nominal baseline at index 0 in ad-hoc mode (default: True).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip design IDs already completed in <campaign-dir>/results/ (default: True).",
    )
    parser.add_argument(
        "--wave",
        type=int,
        default=None,
        help="Optional wave filter: execute only designs belonging to this wave number.",
    )
    parser.add_argument(
        "--max-designs",
        type=int,
        default=None,
        help="Optional cap on number of new designs to evaluate in this run.",
    )
    parser.add_argument("--shard-index", type=int, default=0, help="Shard index for partitioned runs (default: 0).")
    parser.add_argument("--num-shards", type=int, default=1, help="Total shard count (default: 1).")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-design progress prints.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise SystemExit(
            f"error: invalid shard configuration shard_index={args.shard_index}, num_shards={args.num_shards}"
        )

    if args.plan:
        plan_path = Path(args.plan)
        if not plan_path.is_file():
            raise SystemExit(f"error: plan file not found: {plan_path}")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        problem_name = str(plan["problem"])
        problem = get_problem(problem_name)
        campaign_id = str(plan.get("campaign_id") or plan_path.parent.name)
        fidelity = str(args.fidelity or plan.get("fidelity") or "tier0")
        campaign_dir = Path(args.campaign_dir) if args.campaign_dir else plan_path.parent
    else:
        if not args.problem:
            raise SystemExit("error: provide either --plan <plan.json> or --problem <name>")
        problem = get_problem(args.problem)
        fidelity = str(args.fidelity or "quick")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        campaign_id = args.campaign_id or f"{problem.name}_{fidelity}_{stamp}"
        campaign_dir = Path(args.campaign_dir) if args.campaign_dir else (MDO_ROOT / "campaigns" / campaign_id)
        plan = build_doe_plan(
            problem,
            campaign_id=campaign_id,
            fidelity=fidelity,
            n=args.n,
            doe_method=args.doe_method,
            seed=args.seed,
            include_nominal=bool(args.include_nominal),
        )

    campaign_dir.mkdir(parents=True, exist_ok=True)
    local_plan_path = campaign_dir / "plan.json"
    if not local_plan_path.is_file() or (args.plan and Path(args.plan).resolve() != local_plan_path.resolve()):
        _atomic_write_json(local_plan_path, plan)

    ledger = CampaignLedger(campaign_dir)
    previews_dir = campaign_dir / "previews"
    status_dir = campaign_dir / "status"
    previews_dir.mkdir(parents=True, exist_ok=True)
    status_dir.mkdir(parents=True, exist_ok=True)
    status_path = status_dir / f"shard_{args.shard_index:02d}.json"

    all_designs: list[dict[str, Any]] = list(plan.get("designs", []))
    if args.wave is not None:
        all_designs = [d for d in all_designs if int(d.get("wave", 0)) == int(args.wave)]

    shard_designs = [d for i, d in enumerate(all_designs) if (i % args.num_shards) == args.shard_index]
    completed_ids = ledger.completed_ids() if args.resume else set()

    total_in_shard = len(shard_designs)
    skipped_in_shard = 0
    completed_in_shard = 0
    ok_count = 0
    error_count = 0
    evaluated_this_run = 0
    wall_times: list[float] = []
    t_start = time.perf_counter()

    if not args.quiet:
        print(
            f"[run_local_mdo] campaign={campaign_id} problem={problem.name} fidelity={fidelity} "
            f"device={args.device} shard={args.shard_index}/{args.num_shards} "
            f"designs={total_in_shard} (already_done={len(completed_ids) if args.resume else 0})"
        )

    _write_heartbeat(
        status_path,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        campaign_id=campaign_id,
        problem_name=problem.name,
        fidelity=fidelity,
        device=args.device,
        state="running",
        current_design_id=None,
        completed_in_shard=0,
        total_in_shard=total_in_shard,
        skipped_in_shard=0,
        ok_count=0,
        error_count=0,
        wall_times=wall_times,
        t_start=t_start,
    )

    for idx, entry in enumerate(shard_designs, start=1):
        design_id = str(entry["design_id"])
        if args.resume and design_id in completed_ids:
            skipped_in_shard += 1
            completed_in_shard += 1
            continue

        if args.max_designs is not None and evaluated_this_run >= args.max_designs:
            break

        _write_heartbeat(
            status_path,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            campaign_id=campaign_id,
            problem_name=problem.name,
            fidelity=fidelity,
            device=args.device,
            state="running",
            current_design_id=design_id,
            completed_in_shard=completed_in_shard,
            total_in_shard=total_in_shard,
            skipped_in_shard=skipped_in_shard,
            ok_count=ok_count,
            error_count=error_count,
            wall_times=wall_times,
            t_start=t_start,
        )

        design_seed = int(entry.get("seed", args.seed + idx))
        res = problem.evaluate(
            design_id,
            dict(entry["params"]),
            fidelity=fidelity,
            device=args.device,
            seed=design_seed,
        )
        ledger.record(res)

        preview = build_field_preview(res)
        if preview is not None:
            _atomic_write_json(previews_dir / f"{design_id}.json", preview)

        evaluated_this_run += 1
        completed_in_shard += 1
        wall_times.append(float(res.wall_time_s))
        if res.status == "ok":
            ok_count += 1
        else:
            error_count += 1

        # Keep ledger.csv, episodes/manifest.json, and shard heartbeat continuously up to date
        ledger.write_summary_csv()
        export_surrogate_dataset_manifest(campaign_dir, fidelity_id=f"{fidelity}_2d")
        _write_heartbeat(
            status_path,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            campaign_id=campaign_id,
            problem_name=problem.name,
            fidelity=fidelity,
            device=args.device,
            state="running",
            current_design_id=design_id,
            completed_in_shard=completed_in_shard,
            total_in_shard=total_in_shard,
            skipped_in_shard=skipped_in_shard,
            ok_count=ok_count,
            error_count=error_count,
            wall_times=wall_times,
            t_start=t_start,
        )

        if not args.quiet:
            if res.status == "ok":
                obj_preview = " ".join(f"{k}={v:.3g}" for k, v in list(res.objectives.items())[:3])
                print(
                    f"  [{idx}/{total_in_shard}] {design_id} ok feasible={res.feasible} "
                    f"cv={res.constraint_violation:.3g} wall={res.wall_time_s:.2f}s | {obj_preview}"
                )
            else:
                print(
                    f"  [{idx}/{total_in_shard}] {design_id} ERROR wall={res.wall_time_s:.2f}s | {res.error}"
                )

    # Finalize summary CSV, surrogate manifest, and completed heartbeat
    csv_path = ledger.write_summary_csv()
    manifest_path = export_surrogate_dataset_manifest(campaign_dir, fidelity_id=f"{fidelity}_2d")
    _write_heartbeat(
        status_path,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        campaign_id=campaign_id,
        problem_name=problem.name,
        fidelity=fidelity,
        device=args.device,
        state="completed",
        current_design_id=None,
        completed_in_shard=completed_in_shard,
        total_in_shard=total_in_shard,
        skipped_in_shard=skipped_in_shard,
        ok_count=ok_count,
        error_count=error_count,
        wall_times=wall_times,
        t_start=t_start,
    )

    if not args.quiet:
        elapsed = time.perf_counter() - t_start
        print(
            f"[run_local_mdo] Done in {elapsed:.1f}s | evaluated={evaluated_this_run} "
            f"(ok={ok_count}, err={error_count}, skipped={skipped_in_shard}) | "
            f"csv={csv_path} manifest={manifest_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
