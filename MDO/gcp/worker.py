"""Preemption-safe GCP Spot GPU / local shard worker for GraPHIC MDO campaigns.

Executes a deterministic slice (``idx % num_shards == shard_index``) of designs from
``plan.json``, writing per-design ledger JSONs, canonical ``surrogate-models/`` ``.npz``
episodes, lightweight downsampled 2D web-viewer previews, and live shard heartbeats,
syncing immediately to GCS FUSE (``--gcs-sync-dir``) after every design.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

MDO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MDO_ROOT.parent
for _p in (MDO_ROOT, REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from core.evaluator import EvaluationResult
from core.ledger import SURROGATE_TARGET_CHANNELS, CampaignLedger
from problems.registry import get_problem

PREVIEW_MAX_R = 32
PREVIEW_MAX_Z = 48
PREVIEW_CHANNELS: tuple[str, ...] = ("phi_v", "log10_ne", "te_ev", "v_iz_kms")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _sync_file(local_path: Path, gcs_dst: Path, *, retries: int = 3) -> bool:
    """Copy a local file to GCS FUSE (or local mirror) without relying on gcsfuse rename."""
    if not local_path.is_file():
        return False
    try:
        if gcs_dst.exists() and local_path.resolve() == gcs_dst.resolve():
            return True
    except OSError:
        pass
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            gcs_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local_path, gcs_dst)
            return True
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))
    print(f"[worker][warn] Failed to sync {local_path} -> {gcs_dst}: {last_exc}", flush=True)
    return False


def _detect_gpu_name(device: str) -> str:
    if str(device).lower().startswith("cpu"):
        return "cpu"
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    try:
        import warp as wp

        dev = wp.get_device(device)
        name = getattr(dev, "name", None)
        if name:
            return str(name)
    except Exception:
        pass
    return str(device)


def downsample_2d(
    arr: np.ndarray,
    *,
    max_r: int = PREVIEW_MAX_R,
    max_z: int = PREVIEW_MAX_Z,
    decimals: int = 4,
) -> list[list[float]]:
    """Downsample a 2D ``(nr, nz)`` array to at most ``(max_r, max_z)`` as JSON-safe nested lists."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or a.size == 0:
        return []
    nr, nz = a.shape
    out_r = min(nr, max(1, int(max_r)))
    out_z = min(nz, max(1, int(max_z)))
    r_idx = np.linspace(0, nr - 1, out_r).round().astype(int)
    z_idx = np.linspace(0, nz - 1, out_z).round().astype(int)
    sub = a[np.ix_(r_idx, z_idx)]
    sub = np.nan_to_num(sub, nan=0.0, posinf=0.0, neginf=0.0)
    return np.round(sub, decimals).tolist()


def build_preview_payload(
    res: EvaluationResult,
    *,
    wave: Any = None,
    source: Any = None,
    max_r: int = PREVIEW_MAX_R,
    max_z: int = PREVIEW_MAX_Z,
) -> dict[str, Any]:
    """Build lightweight downsampled preview JSON for instant web viewer rendering."""
    fields: dict[str, list[list[float]]] = {ch: [] for ch in PREVIEW_CHANNELS}
    orig_shape: list[int] = [0, 0]
    preview_shape: list[int] = [0, 0]
    plasma_mask_ds: list[list[float]] = []

    ep = res.surrogate_episode
    if ep is not None and "target_fields" in ep:
        tf = np.asarray(ep["target_fields"])
        if tf.ndim == 3:
            orig_shape = [int(tf.shape[1]), int(tf.shape[2])]
            ch_map = {name: idx for idx, name in enumerate(SURROGATE_TARGET_CHANNELS)}
            for ch in PREVIEW_CHANNELS:
                idx = ch_map.get(ch)
                if idx is not None and idx < tf.shape[0]:
                    ds = downsample_2d(tf[idx], max_r=max_r, max_z=max_z)
                    fields[ch] = ds
                    if ds and preview_shape == [0, 0]:
                        preview_shape = [len(ds), len(ds[0])]
        if "plasma_mask" in ep:
            pm = np.asarray(ep["plasma_mask"])
            if pm.ndim == 3 and pm.shape[0] >= 1:
                pm = pm[0]
            if pm.ndim == 2:
                plasma_mask_ds = downsample_2d(pm, max_r=max_r, max_z=max_z, decimals=2)

    return {
        "design_id": res.design_id,
        "problem": res.problem,
        "fidelity": res.fidelity,
        "status": res.status,
        "error": res.error,
        "feasible": bool(res.feasible),
        "constraint_violation": float(res.constraint_violation),
        "wall_time_s": round(float(res.wall_time_s), 3),
        "wave": wave,
        "source": source,
        "shape": preview_shape,
        "orig_shape": orig_shape,
        "params": dict(res.params),
        "objectives": {k: float(v) for k, v in res.objectives.items()},
        "constraints": {k: float(v) for k, v in res.constraints.items()},
        "phi_v": fields["phi_v"],
        "log10_ne": fields["log10_ne"],
        "te_ev": fields["te_ev"],
        "v_iz_kms": fields["v_iz_kms"],
        "plasma_mask": plasma_mask_ds,
    }


def _existing_result_status(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
        return str(rec.get("status", "ok"))
    except Exception:
        return "ok"


def _write_heartbeat(
    *,
    work_dir: Path,
    gcs_sync_dir: Path | None,
    shard_index: int,
    campaign_id: str,
    problem: str,
    fidelity: str,
    state: str,
    current_design_id: str | None,
    current_params: dict[str, Any] | None,
    completed_ids: list[str],
    failed_ids: list[str],
    assigned_ids: list[str],
    gpu_name: str,
    started_at: float,
    wall_samples: list[float],
) -> dict[str, Any]:
    total_assigned = len(assigned_ids)
    done_count = len(completed_ids) + len(failed_ids)
    remaining = max(0, total_assigned - done_count)
    mean_wall_s: float | None = (
        round(sum(wall_samples) / len(wall_samples), 3) if wall_samples else None
    )
    if remaining == 0:
        eta_s: float | None = 0.0
    elif mean_wall_s is not None:
        eta_s = round(mean_wall_s * remaining, 3)
    else:
        eta_s = None

    shard_id = f"shard_{shard_index:02d}"
    payload: dict[str, Any] = {
        "shard_id": shard_id,
        "campaign_id": campaign_id,
        "problem": problem,
        "fidelity": fidelity,
        "state": state,
        "current_design_id": current_design_id,
        "current_params": current_params,
        "completed_ids": list(completed_ids),
        "failed_ids": list(failed_ids),
        "assigned_ids": list(assigned_ids),
        "completed_count": len(completed_ids),
        "total_assigned": total_assigned,
        "gpu_name": gpu_name,
        "started_at": round(started_at, 3),
        "updated_at": round(time.time(), 3),
        "mean_wall_s": mean_wall_s,
        "eta_s": eta_s,
    }

    local_hb = work_dir / "status" / f"{shard_id}.json"
    _atomic_write_json(local_hb, payload)
    if gcs_sync_dir is not None:
        _sync_file(local_hb, gcs_sync_dir / "status" / f"{shard_id}.json")
    return payload


def run_shard(
    *,
    plan_path: str | Path,
    shard_index: int = 0,
    num_shards: int = 1,
    work_dir: str | Path = "/tmp/mdo_work",
    gcs_sync_dir: str | Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Execute one deterministic shard of an MDO campaign plan."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index {shard_index} out of range [0, {num_shards})")

    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    campaign_id = str(plan["campaign_id"])
    problem_name = str(plan["problem"])
    fidelity = str(plan.get("fidelity", "tier0"))
    all_designs: list[dict[str, Any]] = list(plan.get("designs", []))

    assigned: list[dict[str, Any]] = [
        d for idx, d in enumerate(all_designs) if idx % num_shards == shard_index
    ]
    assigned_ids = [str(d["design_id"]) for d in assigned]

    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    previews_dir = work_path / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    (work_path / "status").mkdir(parents=True, exist_ok=True)

    gcs_path = Path(gcs_sync_dir) if gcs_sync_dir else None
    if gcs_path is not None:
        for sub in ("results", "episodes", "previews", "status"):
            try:
                (gcs_path / sub).mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                print(f"[worker][warn] Could not pre-create {gcs_path / sub}: {exc}", flush=True)

    ledger = CampaignLedger(work_path)
    gpu_name = _detect_gpu_name(device)
    started_at = time.time()

    completed_ids: list[str] = []
    failed_ids: list[str] = []
    wall_samples: list[float] = []

    print(
        f"[worker] campaign={campaign_id} problem={problem_name} fidelity={fidelity} "
        f"shard={shard_index:02d}/{num_shards:02d} assigned={len(assigned)} "
        f"device={device} gpu={gpu_name!r}",
        flush=True,
    )

    problem = get_problem(problem_name)

    # Initial heartbeat before entering the design loop
    _write_heartbeat(
        work_dir=work_path,
        gcs_sync_dir=gcs_path,
        shard_index=shard_index,
        campaign_id=campaign_id,
        problem=problem_name,
        fidelity=fidelity,
        state="running",
        current_design_id=None,
        current_params=None,
        completed_ids=completed_ids,
        failed_ids=failed_ids,
        assigned_ids=assigned_ids,
        gpu_name=gpu_name,
        started_at=started_at,
        wall_samples=wall_samples,
    )

    for design in assigned:
        design_id = str(design["design_id"])
        params = dict(design.get("params", {}))
        seed = int(design.get("seed", 42))
        wave = design.get("wave")
        source = design.get("source")

        # Preemption/resume check: skip if already recorded in GCS sync dir or local work dir
        existing_status: str | None = None
        if gcs_path is not None:
            existing_status = _existing_result_status(gcs_path / "results" / f"{design_id}.json")
        if existing_status is None:
            existing_status = _existing_result_status(work_path / "results" / f"{design_id}.json")
        if existing_status is not None:
            print(f"[worker] skip existing design_id={design_id} (status={existing_status})", flush=True)
            if existing_status == "ok":
                completed_ids.append(design_id)
            else:
                failed_ids.append(design_id)
            continue

        # Live heartbeat BEFORE starting this design
        _write_heartbeat(
            work_dir=work_path,
            gcs_sync_dir=gcs_path,
            shard_index=shard_index,
            campaign_id=campaign_id,
            problem=problem_name,
            fidelity=fidelity,
            state="running",
            current_design_id=design_id,
            current_params=params,
            completed_ids=completed_ids,
            failed_ids=failed_ids,
            assigned_ids=assigned_ids,
            gpu_name=gpu_name,
            started_at=started_at,
            wall_samples=wall_samples,
        )

        t0 = time.perf_counter()
        try:
            res = problem.evaluate(
                design_id,
                params,
                fidelity=fidelity,
                device=device,
                seed=seed,
            )
        except Exception as exc:
            tb_tail = traceback.format_exc().strip().splitlines()[-1]
            print(f"[worker][error] design_id={design_id} raised {type(exc).__name__}: {exc}", flush=True)
            res = EvaluationResult(
                design_id=design_id,
                problem=problem_name,
                fidelity=fidelity,
                params=params,
                objectives={},
                constraints={},
                constraint_violation=float("inf"),
                feasible=False,
                wall_time_s=time.perf_counter() - t0,
                device=device,
                status="error",
                error=f"{type(exc).__name__}: {exc} ({tb_tail})",
                surrogate_episode=None,
            )

        elapsed = float(res.wall_time_s) if res.wall_time_s > 0 else (time.perf_counter() - t0)
        wall_samples.append(elapsed)

        # 1 & 2. Write results/<design_id>.json and episodes/episode_<design_id>.npz via CampaignLedger
        result_path = ledger.record(res)
        episode_path = work_path / "episodes" / f"episode_{design_id}.npz"

        # 3. Write lightweight downsampled preview JSON
        preview_payload = build_preview_payload(res, wave=wave, source=source)
        preview_path = previews_dir / f"{design_id}.json"
        _atomic_write_json(preview_path, preview_payload)

        if res.status == "ok":
            completed_ids.append(design_id)
        else:
            failed_ids.append(design_id)

        # Immediately sync all 3 artifacts to GCS FUSE
        if gcs_path is not None:
            _sync_file(result_path, gcs_path / "results" / result_path.name)
            if episode_path.is_file():
                _sync_file(episode_path, gcs_path / "episodes" / episode_path.name)
            _sync_file(preview_path, gcs_path / "previews" / preview_path.name)

        print(
            f"[worker] finished design_id={design_id} status={res.status} "
            f"feasible={res.feasible} wall={elapsed:.2f}s "
            f"({len(completed_ids)} ok, {len(failed_ids)} failed / {len(assigned)} assigned)",
            flush=True,
        )

        # Updated heartbeat after design finishes
        _write_heartbeat(
            work_dir=work_path,
            gcs_sync_dir=gcs_path,
            shard_index=shard_index,
            campaign_id=campaign_id,
            problem=problem_name,
            fidelity=fidelity,
            state="running",
            current_design_id=None,
            current_params=None,
            completed_ids=completed_ids,
            failed_ids=failed_ids,
            assigned_ids=assigned_ids,
            gpu_name=gpu_name,
            started_at=started_at,
            wall_samples=wall_samples,
        )
        # Reclaim Warp device buffers & CUDA graphs cleanly between designs
        del res, preview_payload
        gc.collect()

    final_state = "failed" if (len(assigned) > 0 and len(completed_ids) == 0 and len(failed_ids) == len(assigned)) else "completed"
    final_hb = _write_heartbeat(
        work_dir=work_path,
        gcs_sync_dir=gcs_path,
        shard_index=shard_index,
        campaign_id=campaign_id,
        problem=problem_name,
        fidelity=fidelity,
        state=final_state,
        current_design_id=None,
        current_params=None,
        completed_ids=completed_ids,
        failed_ids=failed_ids,
        assigned_ids=assigned_ids,
        gpu_name=gpu_name,
        started_at=started_at,
        wall_samples=wall_samples,
    )
    print(
        f"[worker] shard_{shard_index:02d} {final_state}: "
        f"{len(completed_ids)} completed, {len(failed_ids)} failed / {len(assigned)} assigned",
        flush=True,
    )
    return final_hb


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GraPHIC MDO shard worker (GCP Spot GPU / local)")
    parser.add_argument("--plan", required=True, help="Path to campaign plan.json")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based shard index")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of shards")
    parser.add_argument("--work-dir", default="/tmp/mdo_work", help="Local fast scratch directory")
    parser.add_argument(
        "--gcs-sync-dir",
        default=None,
        help="GCS FUSE mount directory (e.g. /gcs/opencft-runs-853160588996/mdo/<campaign_id>)",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Execution device")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_shard(
        plan_path=args.plan,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        work_dir=args.work_dir,
        gcs_sync_dir=args.gcs_sync_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
