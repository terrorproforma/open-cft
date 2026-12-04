#!/usr/bin/env python3
"""Build a GraPHIC MDO campaign viewer snapshot JSON (and optional standalone HTML).

Aggregates ``plan.json``, live worker heartbeats in ``status/shard_*.json``,
per-design records in ``results/*.json``, and preview/episode availability into
a single schema-validated JSON payload consumed by ``MDO/viewer/mdo_dashboard.html``
and ``MDO/scripts/serve_viewer.py``.

Usage:
  python MDO/scripts/build_viewer_snapshot.py ^
      --campaign-dir out/mdo/spt100_wave1 ^
      --output-json out/mdo/spt100_wave1/snapshot.json ^
      --output-html out/mdo/spt100_wave1/dashboard.html
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

MDO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MDO_ROOT.parent
DEFAULT_TEMPLATE_HTML = MDO_ROOT / "viewer" / "mdo_dashboard.html"
EMBED_MARKER = "<!-- __MDO_EMBED_DATA__ -->"

if str(MDO_ROOT) not in sys.path:
    sys.path.insert(0, str(MDO_ROOT))

from core.pareto import fast_non_dominated_sort, hypervolume_mc  # noqa: E402

ACTIVE_SHARD_STATES: frozenset[str] = frozenset(
    {"running", "active", "working", "evaluating", "starting", "busy", "in_progress"}
)

# Per-GPU Spot hourly rates (USD/hr), aligned with modern/scripts/gcp_fanout.py
_GPU_SPOT_RATES_USD_HR: tuple[tuple[str, float], ...] = (
    ("b200", 13.75),
    ("h200", 10.25),
    ("h100_mega", 8.50),
    ("h100mega", 8.50),
    ("h100", 8.18),
    ("a100", 2.63),
    ("l40", 1.15),
    ("l4", 0.70),
    ("v100", 0.74),
    ("t4", 0.35),
)


def _iso_utc(ts: float | None = None) -> str:
    t = time.time() if ts is None else float(ts)
    return dt.datetime.fromtimestamp(t, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_timestamp(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) and v > 0.0 else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            v = float(s)
            return v if math.isfinite(v) and v > 0.0 else None
        except ValueError:
            pass
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            parsed = dt.datetime.fromisoformat(s)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            return parsed.timestamp()
        except ValueError:
            return None
    return None


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _safe_read_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _infer_spot_rate_usd_hr(gpu_names: list[str], plan: dict[str, Any]) -> float:
    for name in gpu_names:
        low = str(name or "").lower().replace("-", "_").replace(" ", "_")
        for token, rate in _GPU_SPOT_RATES_USD_HR:
            if token in low:
                return rate
    for key in ("gpu_spot_rate_usd_hr", "spot_rate_usd_hr"):
        val = plan.get(key)
        if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0.0:
            return float(val)
    gpu_hint = str(plan.get("gpu") or plan.get("gpu_type") or plan.get("accelerator") or "").lower()
    for token, rate in _GPU_SPOT_RATES_USD_HR:
        if token in gpu_hint:
            return rate
    return 2.63  # A100 Spot baseline


def _resolve_space(
    plan: dict[str, Any],
    problem_name: str,
    results: list[dict[str, Any]],
    planned_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    plan_space = plan.get("space")
    if isinstance(plan_space, dict) and (plan_space.get("objectives") or plan_space.get("variables")):
        return {
            "name": str(plan_space.get("name") or problem_name),
            "variables": list(plan_space.get("variables") or []),
            "objectives": list(plan_space.get("objectives") or []),
            "constraints": list(plan_space.get("constraints") or []),
            "metadata": dict(plan_space.get("metadata") or {}),
        }

    # Try problem registry in MDO/problems/registry.py
    if problem_name and problem_name != "unknown":
        try:
            from problems.registry import get_problem

            prob = get_problem(problem_name)
            return prob.space.to_dict()
        except Exception:
            pass

    # Fallback: infer minimal space from observed results & plan
    param_keys: list[str] = []
    obj_keys: list[str] = []
    con_keys: list[str] = []
    seen_p: set[str] = set()
    seen_o: set[str] = set()
    seen_c: set[str] = set()

    for entry in planned_entries:
        for k in (entry.get("params") or {}).keys():
            if k not in seen_p:
                seen_p.add(k)
                param_keys.append(str(k))
    for r in results:
        for k in (r.get("params") or {}).keys():
            if k not in seen_p:
                seen_p.add(k)
                param_keys.append(str(k))
        for k in (r.get("objectives") or {}).keys():
            if k not in seen_o:
                seen_o.add(k)
                obj_keys.append(str(k))
        for k in (r.get("constraints") or {}).keys():
            if k not in seen_c:
                seen_c.add(k)
                con_keys.append(str(k))

    def _guess_sense(obj_name: str) -> str:
        low = obj_name.lower()
        if any(tok in low for tok in ("div", "theta", "erosion", "loss", "impinge", "flux", "cost", "mass", "error")):
            return "minimize"
        return "maximize"

    return {
        "name": problem_name or "unknown",
        "variables": [{"name": k, "scale": "linear", "units": "", "description": ""} for k in param_keys],
        "objectives": [
            {"name": k, "sense": _guess_sense(k), "units": "", "ref_worst": None} for k in obj_keys
        ],
        "constraints": [{"name": k, "lower": None, "upper": None, "units": ""} for k in con_keys],
        "metadata": {},
    }


def _extract_planned_entries(plan: dict[str, Any]) -> list[dict[str, Any]]:
    raw = plan.get("designs")
    if isinstance(raw, list):
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            did = str(item.get("design_id") or item.get("id") or f"d{idx:04d}")
            out.append(
                {
                    "design_id": did,
                    "wave": int(item.get("wave", 0) or 0),
                    "source": str(item.get("source") or item.get("method") or "plan"),
                    "params": dict(item.get("params") or {}),
                }
            )
        return out
    if isinstance(raw, dict):
        out = []
        for did, item in raw.items():
            if isinstance(item, dict):
                out.append(
                    {
                        "design_id": str(item.get("design_id") or did),
                        "wave": int(item.get("wave", 0) or 0),
                        "source": str(item.get("source") or item.get("method") or "plan"),
                        "params": dict(item.get("params") or {}),
                    }
                )
        return out
    return []


def _load_shards(campaign_dir: Path, now_ts: float) -> list[dict[str, Any]]:
    status_dir = campaign_dir / "status"
    if not status_dir.is_dir():
        return []

    shard_files = sorted(status_dir.glob("shard_*.json"))
    if not shard_files:
        shard_files = sorted(
            p for p in status_dir.glob("*.json") if not p.name.endswith(".tmp.json") and p.name != "plan.json"
        )

    shards: list[dict[str, Any]] = []
    for p in shard_files:
        if p.name.endswith(".tmp.json"):
            continue
        raw = _safe_read_json(p)
        if not isinstance(raw, dict):
            continue

        shard_id: Any = raw.get("shard_id")
        if shard_id is None:
            stem = p.stem
            if stem.startswith("shard_"):
                suffix = stem[len("shard_") :]
                shard_id = int(suffix) if suffix.isdigit() else suffix
            else:
                shard_id = stem

        ts_parsed = _parse_timestamp(raw.get("updated_at") or raw.get("timestamp") or raw.get("heartbeat_at"))
        if ts_parsed is None:
            try:
                ts_parsed = p.stat().st_mtime
            except OSError:
                ts_parsed = None

        heartbeat_age_s: float | None = None
        if ts_parsed is not None:
            heartbeat_age_s = round(max(0.0, now_ts - ts_parsed), 1)

        completed_count = int(raw.get("completed_count", raw.get("completed", 0)) or 0)
        total_assigned = int(raw.get("total_assigned", raw.get("assigned", raw.get("total", 0))) or 0)

        eta_raw = raw.get("eta_s")
        eta_s: float | None = None
        if isinstance(eta_raw, (int, float)) and math.isfinite(float(eta_raw)):
            eta_s = round(max(0.0, float(eta_raw)), 1)

        cur_did = raw.get("current_design_id") or raw.get("current_design")
        cur_did_str = str(cur_did) if cur_did else None

        state = str(raw.get("state") or raw.get("status") or ("running" if cur_did_str else "idle")).lower()
        if state in ACTIVE_SHARD_STATES and total_assigned > 0 and completed_count >= total_assigned and not cur_did_str:
            state = "completed"

        shards.append(
            {
                "shard_id": shard_id,
                "state": state,
                "gpu_name": str(raw.get("gpu_name") or raw.get("gpu") or raw.get("device") or "unknown"),
                "current_design_id": cur_did_str,
                "completed_count": completed_count,
                "total_assigned": total_assigned,
                "eta_s": eta_s,
                "updated_at": _iso_utc(ts_parsed) if ts_parsed is not None else None,
                "heartbeat_age_s": heartbeat_age_s,
            }
        )

    def _shard_sort_key(s: dict[str, Any]) -> tuple[int, str]:
        sid = s.get("shard_id")
        if isinstance(sid, int):
            return (0, f"{sid:06d}")
        if isinstance(sid, str) and sid.isdigit():
            return (0, f"{int(sid):06d}")
        return (1, str(sid))

    shards.sort(key=_shard_sort_key)
    return shards


def _downsample_2d(arr: np.ndarray, max_dim: int = 64) -> list[list[float]]:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {a.shape}")
    nr, nz = a.shape
    sr = max(1, int(math.ceil(nr / max_dim)))
    sz = max(1, int(math.ceil(nz / max_dim)))
    sub = np.nan_to_num(a[::sr, ::sz], nan=0.0, posinf=0.0, neginf=0.0)
    return np.round(sub.astype(np.float64), 4).tolist()


def is_safe_design_id(design_id: str) -> bool:
    if not design_id or len(design_id) > 128:
        return False
    if "/" in design_id or "\\" in design_id or ".." in design_id or "\x00" in design_id:
        return False
    return True


def load_design_preview(campaign_dir: str | Path, design_id: str) -> dict[str, Any] | None:
    """Load ``previews/<design_id>.json`` or dynamically downsample ``episodes/episode_<design_id>.npz``."""
    if not is_safe_design_id(design_id):
        return None
    root = Path(campaign_dir)
    preview_path = root / "previews" / f"{design_id}.json"
    result_rec = _safe_read_json(root / "results" / f"{design_id}.json")
    result_dict = result_rec if isinstance(result_rec, dict) else {}

    raw = _safe_read_json(preview_path)
    if isinstance(raw, dict):
        nested = raw.get("fields") if isinstance(raw.get("fields"), dict) else {}
        out: dict[str, Any] = {
            "design_id": str(raw.get("design_id") or design_id),
            "params": dict(raw.get("params") or result_dict.get("params") or {}),
            "objectives": dict(raw.get("objectives") or result_dict.get("objectives") or {}),
            "constraints": dict(raw.get("constraints") or result_dict.get("constraints") or {}),
        }
        for key in ("phi_v", "log10_ne", "te_ev", "v_iz_kms", "r_mm", "z_mm", "plasma_mask"):
            if key in raw and raw[key] is not None:
                out[key] = raw[key]
            elif key in nested and nested[key] is not None:
                out[key] = nested[key]
        return _sanitize_json(out)

    # Dynamic fallback from canonical surrogate .npz episode when running locally
    ep_path = root / "episodes" / f"episode_{design_id}.npz"
    if not ep_path.is_file():
        ep_file = result_dict.get("episode_file")
        if isinstance(ep_file, str) and ep_file:
            cand = root / "episodes" / Path(ep_file).name
            if cand.is_file():
                ep_path = cand
    if not ep_path.is_file():
        return None

    try:
        with np.load(ep_path) as z:
            if "target_fields" not in z:
                return None
            tf = np.asarray(z["target_fields"], dtype=np.float32)
            if tf.ndim != 3 or tf.shape[0] < 6:
                return None
            # SURROGATE_TARGET_CHANNELS = ("phi_v", "log10_ne", "log10_ni", "te_ev", "v_ir_kms", "v_iz_kms")
            payload: dict[str, Any] = {
                "design_id": design_id,
                "phi_v": _downsample_2d(tf[0]),
                "log10_ne": _downsample_2d(tf[1]),
                "te_ev": _downsample_2d(tf[3]),
                "v_iz_kms": _downsample_2d(tf[5]),
                "params": dict(result_dict.get("params") or {}),
                "objectives": dict(result_dict.get("objectives") or {}),
                "constraints": dict(result_dict.get("constraints") or {}),
            }
            if "grid_inputs" in z:
                gi = np.asarray(z["grid_inputs"], dtype=np.float32)
                if gi.ndim == 3 and gi.shape[0] >= 6:
                    payload["plasma_mask"] = _downsample_2d(gi[5])
            return _sanitize_json(payload)
    except Exception:
        return None


def build_campaign_snapshot(
    campaign_dir: str | Path,
    *,
    campaign_id: str | None = None,
    source: str = "local",
    gcs_uri: str = "",
    gpu_rate_usd_hr: float | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Assemble the complete campaign viewer snapshot dictionary from a local or synced directory."""
    root = Path(campaign_dir)
    now = time.time() if now_ts is None else float(now_ts)

    plan_raw = _safe_read_json(root / "plan.json")
    plan: dict[str, Any] = plan_raw if isinstance(plan_raw, dict) else {}

    resolved_id = str(campaign_id or plan.get("campaign_id") or root.name)
    resolved_gcs = str(gcs_uri or plan.get("gcs_uri") or "")

    planned_entries = _extract_planned_entries(plan)
    planned_by_id: dict[str, dict[str, Any]] = {e["design_id"]: e for e in planned_entries}

    # Load all results/*.json
    results_dir = root / "results"
    results_by_id: dict[str, dict[str, Any]] = {}
    if results_dir.is_dir():
        for p in sorted(results_dir.glob("*.json")):
            if p.name.endswith(".tmp.json"):
                continue
            rec = _safe_read_json(p)
            if isinstance(rec, dict):
                did = str(rec.get("design_id") or p.stem)
                results_by_id[did] = rec

    # Load live shard heartbeats
    shards = _load_shards(root, now)
    active_shard_design_ids: set[str] = set()
    for sh in shards:
        did = sh.get("current_design_id")
        state = str(sh.get("state") or "").lower()
        age = sh.get("heartbeat_age_s")
        # Treat heartbeat as actively running unless explicitly finished or stale (> 15 min)
        if did and state in ACTIVE_SHARD_STATES and (age is None or age < 900.0):
            active_shard_design_ids.add(did)

    # Preview & episode availability sets
    previews_dir = root / "previews"
    preview_ids: set[str] = set()
    if previews_dir.is_dir():
        for p in previews_dir.glob("*.json"):
            if not p.name.endswith(".tmp.json"):
                preview_ids.add(p.stem)

    episodes_dir = root / "episodes"
    episode_design_ids: set[str] = set()
    if episodes_dir.is_dir():
        for p in episodes_dir.glob("*.npz"):
            if p.name.endswith(".tmp.npz"):
                continue
            stem = p.stem
            if stem.startswith("episode_"):
                episode_design_ids.add(stem[len("episode_") :])
            else:
                episode_design_ids.add(stem)

    # Determine problem & fidelity
    first_res = next(iter(results_by_id.values()), {})
    problem_name = str(plan.get("problem") or first_res.get("problem") or "unknown")
    fidelity = str(plan.get("fidelity") or first_res.get("fidelity") or "tier0")

    space = _resolve_space(plan, problem_name, list(results_by_id.values()), planned_entries)
    obj_specs: list[dict[str, Any]] = list(space.get("objectives") or [])

    # Merge ordered list of all design IDs
    ordered_ids: list[str] = []
    seen_ids: set[str] = set()
    for e in planned_entries:
        did = e["design_id"]
        if did not in seen_ids:
            seen_ids.add(did)
            ordered_ids.append(did)
    for did in sorted(results_by_id.keys()):
        if did not in seen_ids:
            seen_ids.add(did)
            ordered_ids.append(did)
    for did in sorted(active_shard_design_ids):
        if did not in seen_ids:
            seen_ids.add(did)
            ordered_ids.append(did)

    designs: list[dict[str, Any]] = []
    ok_indices: list[int] = []
    ok_obj_rows: list[list[float]] = []
    ok_cvs: list[float] = []

    completed_ok = 0
    completed_error = 0
    in_progress = 0
    queued = 0
    feasible_count = 0
    surrogate_episodes_from_results = 0
    wall_times: list[float] = []

    for did in ordered_ids:
        plan_e = planned_by_id.get(did, {})
        res = results_by_id.get(did)

        wave = int(plan_e.get("wave", 0) or 0)
        d_source = str(plan_e.get("source") or "plan")
        params: dict[str, Any] = dict(plan_e.get("params") or {})
        objectives: dict[str, float] = {}
        constraints: dict[str, float] = {}
        feasible: bool | None = None
        constraint_violation: float | None = None
        wall_time_s: float | None = None
        error_msg: str | None = None
        device_str: str | None = None

        if res is not None:
            if res.get("params"):
                params = dict(res["params"])
            raw_status = str(res.get("status") or "ok").lower()
            wall_raw = res.get("wall_time_s")
            if isinstance(wall_raw, (int, float)) and math.isfinite(float(wall_raw)):
                wall_time_s = round(float(wall_raw), 3)
            device_str = str(res.get("device")) if res.get("device") else None

            if raw_status == "ok":
                status = "completed"
                completed_ok += 1
                if wall_time_s is not None:
                    wall_times.append(wall_time_s)
                objectives = {
                    str(k): float(v)
                    for k, v in (res.get("objectives") or {}).items()
                    if isinstance(v, (int, float)) and math.isfinite(float(v))
                }
                constraints = {
                    str(k): float(v)
                    for k, v in (res.get("constraints") or {}).items()
                    if isinstance(v, (int, float)) and math.isfinite(float(v))
                }
                feasible = bool(res.get("feasible", True))
                cv_raw = res.get("constraint_violation", 0.0 if feasible else 1.0)
                constraint_violation = float(cv_raw) if isinstance(cv_raw, (int, float)) and math.isfinite(float(cv_raw)) else (0.0 if feasible else 1.0)
                if feasible:
                    feasible_count += 1
                if res.get("episode_file") or did in episode_design_ids:
                    surrogate_episodes_from_results += 1
            else:
                status = "error"
                completed_error += 1
                feasible = False
                error_msg = str(res.get("error") or raw_status)
        elif did in active_shard_design_ids:
            status = "in_progress"
            in_progress += 1
        else:
            status = "queued"
            queued += 1

        has_preview = (did in preview_ids) or (did in episode_design_ids)
        entry_idx = len(designs)
        designs.append(
            {
                "design_id": did,
                "wave": wave,
                "source": d_source,
                "status": status,
                "feasible": feasible,
                "pareto_rank": None,
                "constraint_violation": constraint_violation,
                "params": params,
                "objectives": objectives,
                "constraints": constraints,
                "wall_time_s": wall_time_s,
                "has_preview": has_preview,
                "device": device_str,
                "error": error_msg,
            }
        )

        # Collect for Pareto sorting & hypervolume if all objectives are present
        if status == "completed" and obj_specs:
            vec: list[float] = []
            complete_objs = True
            for spec in obj_specs:
                name = str(spec["name"])
                if name not in objectives:
                    complete_objs = False
                    break
                val = float(objectives[name])
                vec.append(-val if spec.get("sense") == "maximize" else val)
            if complete_objs:
                ok_indices.append(entry_idx)
                ok_obj_rows.append(vec)
                cv_val = 0.0 if feasible else max(float(constraint_violation or 0.0), 1.0e-6)
                ok_cvs.append(cv_val)

    # Constrained non-dominated sorting and dominated hypervolume
    hypervolume = 0.0
    pareto_count = 0
    if ok_obj_rows:
        obj_mat = np.asarray(ok_obj_rows, dtype=np.float64)
        cv_arr = np.asarray(ok_cvs, dtype=np.float64)
        fronts = fast_non_dominated_sort(obj_mat, cv_arr)
        for rank_idx, front in enumerate(fronts):
            for local_i in front:
                d_idx = ok_indices[local_i]
                designs[d_idx]["pareto_rank"] = int(rank_idx)
                if rank_idx == 0 and designs[d_idx]["feasible"]:
                    pareto_count += 1

        # Build minimization reference point for hypervolume
        ref_vals: list[float] = []
        has_explicit_ref = all(spec.get("ref_worst") is not None for spec in obj_specs)
        if has_explicit_ref:
            for spec in obj_specs:
                rw = float(spec["ref_worst"])
                ref_vals.append(-rw if spec.get("sense") == "maximize" else rw)
        else:
            # Fallback nadir + 10% margin over feasible points
            feas_mask = cv_arr <= 0.0
            sub_pts = obj_mat[feas_mask] if np.any(feas_mask) else obj_mat
            lo = np.min(sub_pts, axis=0)
            hi = np.max(sub_pts, axis=0)
            span = np.maximum(hi - lo, 1.0)
            ref_vals = (hi + 0.1 * span).tolist()

        hypervolume = round(
            float(
                hypervolume_mc(
                    obj_mat,
                    np.asarray(ref_vals, dtype=np.float64),
                    constraint_violations=cv_arr,
                    n_samples=12000,
                    seed=42,
                )
            ),
            6,
        )

    mean_wall_s = round(float(np.mean(wall_times)), 2) if wall_times else 0.0
    total_wall_s = float(np.sum(wall_times)) if wall_times else 0.0

    # Estimate Spot GPU spend from total GPU compute seconds + spot rate
    spot_rate = (
        float(gpu_rate_usd_hr)
        if gpu_rate_usd_hr is not None
        else _infer_spot_rate_usd_hr([str(s.get("gpu_name") or "") for s in shards], plan)
    )
    est_spot_usd = round((total_wall_s / 3600.0) * spot_rate, 4)

    surrogate_episodes = max(surrogate_episodes_from_results, len(episode_design_ids))
    total_planned = len(designs)

    snapshot = {
        "schema_version": 1,
        "campaign_id": resolved_id,
        "source": source,
        "gcs_uri": resolved_gcs,
        "updated_at": _iso_utc(now),
        "problem": problem_name,
        "fidelity": fidelity,
        "space": space,
        "counts": {
            "total_planned": total_planned,
            "completed_ok": completed_ok,
            "completed_error": completed_error,
            "in_progress": in_progress,
            "queued": queued,
            "feasible": feasible_count,
            "pareto_count": pareto_count,
            "surrogate_episodes": surrogate_episodes,
        },
        "hypervolume": hypervolume,
        "mean_wall_s": mean_wall_s,
        "est_spot_usd": est_spot_usd,
        "spot_rate_usd_hr": round(spot_rate, 3),
        "shards": shards,
        "designs": designs,
    }
    return _sanitize_json(snapshot)


def embed_snapshot_html(
    snapshot: dict[str, Any],
    *,
    template_html: str | Path | None = None,
    previews: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Embed a snapshot (and optional preview payloads) into a zero-server standalone HTML dashboard."""
    tpl_path = Path(template_html) if template_html is not None else DEFAULT_TEMPLATE_HTML
    html_text = tpl_path.read_text(encoding="utf-8")

    snap_json = json.dumps(_sanitize_json(snapshot), separators=(",", ":")).replace("</", "<\\/")
    prev_json = json.dumps(_sanitize_json(previews or {}), separators=(",", ":")).replace("</", "<\\/")
    inject = (
        "<script>\n"
        f"window.__MDO_STANDALONE_SNAPSHOT__ = {snap_json};\n"
        f"window.__MDO_STANDALONE_PREVIEWS__ = {prev_json};\n"
        "</script>"
    )
    if EMBED_MARKER in html_text:
        return html_text.replace(EMBED_MARKER, inject, 1)
    if "</head>" in html_text:
        return html_text.replace("</head>", f"{inject}\n</head>", 1)
    return inject + "\n" + html_text


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a GraPHIC MDO campaign viewer snapshot JSON and optional standalone HTML."
    )
    parser.add_argument(
        "--campaign-dir",
        type=Path,
        required=True,
        help="Path to the MDO campaign directory containing plan.json, status/, results/, previews/.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Destination path for the generated snapshot.json.",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=None,
        help="Optional path to write a self-contained offline standalone HTML dashboard.",
    )
    parser.add_argument(
        "--campaign-id",
        type=str,
        default=None,
        help="Override campaign_id (defaults to plan.json campaign_id or directory name).",
    )
    parser.add_argument(
        "--source",
        choices=("local", "gcs"),
        default="local",
        help="Campaign origin tag written into snapshot.json (default: local).",
    )
    parser.add_argument(
        "--gcs-uri",
        type=str,
        default="",
        help="Optional GCS URI (e.g. gs://opencft-runs-853160588996/mdo/<campaign_id>).",
    )
    parser.add_argument(
        "--gpu-rate-usd-hr",
        type=float,
        default=None,
        help="Optional per-GPU Spot hourly rate override (USD/hr) for est_spot_usd.",
    )
    parser.add_argument(
        "--max-embed-previews",
        type=int,
        default=64,
        help="Maximum number of design 2D previews embedded into --output-html (default: 64; 0 to disable).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    campaign_dir = args.campaign_dir.resolve()
    if not campaign_dir.exists():
        raise SystemExit(f"Error: campaign directory does not exist: {campaign_dir}")

    snapshot = build_campaign_snapshot(
        campaign_dir,
        campaign_id=args.campaign_id,
        source=args.source,
        gcs_uri=args.gcs_uri,
        gpu_rate_usd_hr=args.gpu_rate_usd_hr,
    )

    out_json = args.output_json.resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".tmp.json")
    tmp_json.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    tmp_json.replace(out_json)

    counts = snapshot["counts"]
    print(
        f"[mdo-snapshot] {snapshot['campaign_id']} ({snapshot['problem']} / {snapshot['fidelity']}): "
        f"{counts['completed_ok']}/{counts['total_planned']} ok, "
        f"{counts['in_progress']} running, {counts['pareto_count']} pareto, "
        f"HV={snapshot['hypervolume']:.4g} -> {out_json}"
    )

    if args.output_html is not None:
        embedded_previews: dict[str, dict[str, Any]] = {}
        limit = max(0, int(args.max_embed_previews))
        if limit > 0:
            # Prioritize rank-0 Pareto designs, then remaining completed designs with previews
            candidates = sorted(
                (d for d in snapshot["designs"] if d.get("has_preview")),
                key=lambda d: (
                    0 if d.get("pareto_rank") == 0 and d.get("feasible") else 1,
                    d.get("pareto_rank") if d.get("pareto_rank") is not None else 9999,
                    d["design_id"],
                ),
            )
            for d in candidates[:limit]:
                prev = load_design_preview(campaign_dir, d["design_id"])
                if prev is not None:
                    embedded_previews[d["design_id"]] = prev

        html_out = embed_snapshot_html(snapshot, previews=embedded_previews)
        out_html = args.output_html.resolve()
        out_html.parent.mkdir(parents=True, exist_ok=True)
        tmp_html = out_html.with_suffix(".tmp.html")
        tmp_html.write_text(html_out, encoding="utf-8")
        tmp_html.replace(out_html)
        print(
            f"[mdo-snapshot] wrote standalone HTML ({len(embedded_previews)} embedded previews) -> {out_html}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
