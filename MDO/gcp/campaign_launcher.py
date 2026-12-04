"""Isolated GCP Vertex AI Spot GPU fan-out launcher for GraPHIC MDO campaigns.

Mirrors the exact GCP project, GCS bucket, container image digest, Spot scheduling,
and Windows ``gcloud.cmd`` safety conventions of ``modern/scripts/gcp_fanout.py``:
  * Dedicated bucket: ``gs://opencft-runs-853160588996/mdo/<campaign_id>/``
  * Vertex AI Spot CustomJobs: ``strategy=SPOT``, ``disableRetries=True``,
    explicit ``scheduling.timeout``, ``WARP_CACHE_PATH=/tmp/warp_cache``,
    labels ``venue=opencft,project=opencft,kind=mdo``
  * Self-contained code bundle containing ``modern/src``, ``modern/spec``,
    ``modern/pyproject.toml``, ``MDO/``, and ``surrogate-models/``
  * Preemption-safe resume, live GCS heartbeats, instant web-viewer previews,
    and automatic ``ledger.csv`` + ``episodes/manifest.json`` generation on fetch.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

MDO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MDO_ROOT.parent
for _p in (MDO_ROOT, REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from core.ledger import CampaignLedger, export_surrogate_dataset_manifest

_DEFAULT_WIN_GCLOUD = Path(r"F:/weldsim-gu/tools/gcloud/google-cloud-sdk/bin/gcloud.cmd")
GCLOUD_CMD: Path = (
    _DEFAULT_WIN_GCLOUD
    if (os.name == "nt" or _DEFAULT_WIN_GCLOUD.exists())
    else Path(shutil.which("gcloud") or "gcloud")
)
GCP_PROJECT = "airy-semiotics-515102-i1"
GCS_BUCKET = "opencft-runs-853160588996"
IMAGE_DIGEST = "sha256:71e6d4af22ed20bc4ae8ac57ece543a45cdb0fcf83462a4890fbe52fded2f7b3"
VERTEX_LABELS = "venue=opencft,project=opencft,kind=mdo"
VERTEX_LABELS_DICT: dict[str, str] = {
    "venue": "opencft",
    "project": "opencft",
    "kind": "mdo",
}

GPU_SPECS: dict[str, dict[str, Any]] = {
    "a100": {
        "machineType": "a2-highgpu-1g",
        "acceleratorType": "NVIDIA_TESLA_A100",
        "acceleratorCount": 1,
        "spot_rate_usd_hr": 2.63,
        "regions": ("us-central1", "europe-west4", "asia-southeast1"),
    },
    "a100x4": {
        "machineType": "a2-highgpu-4g",
        "acceleratorType": "NVIDIA_TESLA_A100",
        "acceleratorCount": 4,
        "spot_rate_usd_hr": 10.52,
        "regions": ("us-central1", "europe-west4", "asia-southeast1"),
    },
    "a100x8": {
        "machineType": "a2-highgpu-8g",
        "acceleratorType": "NVIDIA_TESLA_A100",
        "acceleratorCount": 8,
        "spot_rate_usd_hr": 21.04,
        "regions": ("us-central1", "europe-west4", "asia-southeast1"),
    },
    "h100": {
        "machineType": "a3-highgpu-1g",
        "acceleratorType": "NVIDIA_H100_80GB",
        "acceleratorCount": 1,
        "spot_rate_usd_hr": 8.18,
        "regions": ("us-central1", "europe-west4"),
    },
    "h100x2": {
        "machineType": "a3-highgpu-2g",
        "acceleratorType": "NVIDIA_H100_80GB",
        "acceleratorCount": 2,
        "spot_rate_usd_hr": 16.36,
        "regions": ("us-central1", "europe-west4"),
    },
    "h100x4": {
        "machineType": "a3-highgpu-4g",
        "acceleratorType": "NVIDIA_H100_80GB",
        "acceleratorCount": 4,
        "spot_rate_usd_hr": 32.72,
        "regions": ("us-central1", "europe-west4"),
    },
    "h100x8": {
        "machineType": "a3-highgpu-8g",
        "acceleratorType": "NVIDIA_H100_80GB",
        "acceleratorCount": 8,
        "spot_rate_usd_hr": 65.44,
        "regions": ("us-central1", "europe-west4"),
    },
    "h100mega8": {
        "machineType": "a3-megagpu-8g",
        "acceleratorType": "NVIDIA_H100_MEGA_80GB",
        "acceleratorCount": 8,
        "spot_rate_usd_hr": 68.00,
        "regions": ("us-central1", "europe-west4"),
    },
}

BUNDLE_INCLUDE_PATHS: tuple[str, ...] = (
    "modern/pyproject.toml",
    "modern/src",
    "modern/spec",
    "MDO",
    "surrogate-models",
)
BUNDLE_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".git",
        "scratch",
        "runs",
        "checkpoints",
        "results",
        "episodes",
        "previews",
        "campaigns",
    }
)
BUNDLE_EXCLUDE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo"})


def _resolve_gcloud_cmd() -> str:
    if GCLOUD_CMD.exists():
        return str(GCLOUD_CMD)
    found = shutil.which("gcloud")
    if found:
        return found
    return str(GCLOUD_CMD)


def _gcloud_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    env["CLOUDSDK_STORAGE_PROCESS_COUNT"] = "1"
    env["CLOUDSDK_STORAGE_THREAD_COUNT"] = "2"
    return env


def _run_gcloud(args: list[str], *, timeout_s: int = 180) -> str:
    cmd = [_resolve_gcloud_cmd(), *args]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_gcloud_env(),
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            proc.kill()
            proc.communicate()
        raise RuntimeError(f"gcloud timed out after {timeout_s}s: {' '.join(args)}") from None
    if proc.returncode != 0:
        raise RuntimeError(f"gcloud failed (rc={proc.returncode}): {' '.join(args)}\nSTDERR:\n{stderr.strip()}")
    return stdout.strip()


def _git_short_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short=10", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        sha = res.stdout.strip()
        if sha:
            return sha
    except Exception:
        pass
    return "nogit"


def build_code_tarball(
    tar_path: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Build the MDO code tarball containing modern/src, modern/spec, modern/pyproject.toml, MDO/, surrogate-models/."""
    out_path = Path(tar_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    added_arcs: list[str] = []
    seen: set[str] = set()

    with tarfile.open(out_path, "w:gz") as tf:
        for rel in BUNDLE_INCLUDE_PATHS:
            full = repo_root / rel
            if not full.exists():
                continue
            if full.is_file():
                arc = full.relative_to(repo_root).as_posix()
                if arc not in seen:
                    tf.add(full, arcname=arc)
                    seen.add(arc)
                    added_arcs.append(arc)
                continue
            for path in sorted(full.rglob("*")):
                if not path.is_file():
                    continue
                if path.suffix.lower() in BUNDLE_EXCLUDE_SUFFIXES:
                    continue
                rel_parts = path.relative_to(repo_root).parts
                if any(part in BUNDLE_EXCLUDE_DIRS for part in rel_parts[:-1]):
                    continue
                arc = path.relative_to(repo_root).as_posix()
                if arc not in seen:
                    tf.add(path, arcname=arc)
                    seen.add(arc)
                    added_arcs.append(arc)
    return added_arcs


def package_and_upload_code(*, dry_run: bool = False) -> tuple[str, str]:
    """Pack GraPHIC + MDO + surrogate-models into a tarball and upload to GCS."""
    sha = _git_short_sha()
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    bundle_name = f"opencft_mdo_{sha}_{ts}.tar.gz"
    gcs_uri = f"gs://{GCS_BUCKET}/code/{bundle_name}"
    if dry_run:
        return gcs_uri, bundle_name

    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / bundle_name
        files = build_code_tarball(tar_path, repo_root=REPO_ROOT)
        size_mb = tar_path.stat().st_size / (1024 * 1024)
        print(
            f"[bundle] Packed {tar_path.name} ({len(files)} files, {size_mb:.2f} MiB) -> {gcs_uri}",
            flush=True,
        )
        _run_gcloud(["storage", "cp", str(tar_path), gcs_uri, f"--project={GCP_PROJECT}"], timeout_s=300)
    return gcs_uri, bundle_name


def _build_vertex_job_spec(
    *,
    gpu_info: dict[str, Any],
    image_uri: str,
    cmd: list[str],
    cmd_args: list[str],
    timeout_s: int,
) -> dict[str, Any]:
    return {
        "workerPoolSpecs": [
            {
                "machineSpec": {
                    "machineType": gpu_info["machineType"],
                    "acceleratorType": gpu_info["acceleratorType"],
                    "acceleratorCount": gpu_info["acceleratorCount"],
                },
                "replicaCount": 1,
                "diskSpec": {
                    "bootDiskType": gpu_info.get("bootDiskType", "pd-ssd"),
                    "bootDiskSizeGb": 200,
                },
                "containerSpec": {
                    "imageUri": image_uri,
                    "command": cmd,
                    "args": cmd_args,
                    "env": [
                        {"name": "WARP_CACHE_PATH", "value": "/tmp/warp_cache"},
                        {"name": "PYTHONUNBUFFERED", "value": "1"},
                    ],
                },
            }
        ],
        "scheduling": {
            "timeout": f"{int(timeout_s)}s",
            "strategy": "SPOT",
            "disableRetries": True,
        },
    }


def _build_mdo_shard_cmd(
    *,
    bundle_name: str,
    campaign_id: str,
    shard_index: int,
    num_shards: int,
    device: str = "cuda",
) -> tuple[list[str], list[str]]:
    gcs_bundle = f"/gcs/{GCS_BUCKET}/code/{bundle_name}"
    gcs_campaign_dir = f"/gcs/{GCS_BUCKET}/mdo/{campaign_id}"
    gcs_plan = f"{gcs_campaign_dir}/plan.json"
    shard_tag = f"shard_{shard_index:02d}"
    local_log = f"/tmp/mdo_work/{shard_tag}.log"
    gcs_log = f"{gcs_campaign_dir}/status/{shard_tag}.log"

    worker_args = [
        "--plan", gcs_plan,
        "--shard-index", str(int(shard_index)),
        "--num-shards", str(int(num_shards)),
        "--work-dir", "/tmp/mdo_work",
        "--gcs-sync-dir", gcs_campaign_dir,
        "--device", str(device),
    ]
    quoted_worker_args = " ".join(json.dumps(a) for a in worker_args)

    bash_script = (
        "set -euo pipefail; "
        'export PATH="/usr/local/nvidia/bin:${PATH:-/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}"; '
        'export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"; '
        'export PYTHONPATH="/tmp/opencft_work/modern/src:/tmp/opencft_work/modern:/tmp/opencft_work/MDO:/tmp/opencft_work:${PYTHONPATH:-}"; '
        "mkdir -p /tmp/opencft_work /tmp/mdo_work /tmp/warp_cache; "
        f"mkdir -p {json.dumps(f'{gcs_campaign_dir}/status')}; "
        f"tar -xzf {json.dumps(gcs_bundle)} -C /tmp/opencft_work; "
        "cd /tmp/opencft_work; "
        "if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true; fi; "
        "set +e; "
        f"python3 -u MDO/gcp/worker.py {quoted_worker_args} 2>&1 | tee {json.dumps(local_log)}; "
        'rc=${PIPESTATUS[0]}; '
        "set -e; "
        f"if [ -f {json.dumps(local_log)} ]; then cp -f {json.dumps(local_log)} {json.dumps(gcs_log)} || true; fi; "
        'exit "$rc"'
    )
    return ["bash", "-lc"], [bash_script]


def _sanitize_display_part(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9-]+", "-", text.replace("_", "-")).strip("-")
    return cleaned.lower() or "campaign"


def submit_campaign(args: argparse.Namespace) -> dict[str, Any]:
    """Upload plan + code bundle and launch parallel Vertex AI Spot GPU shards."""
    plan_path = Path(args.plan)
    if not plan_path.is_file():
        raise SystemExit(f"Plan file not found: {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    campaign_id = str(plan["campaign_id"])
    problem = str(plan["problem"])
    fidelity = str(plan.get("fidelity", "tier0"))
    designs: list[dict[str, Any]] = list(plan.get("designs", []))
    if not designs:
        raise SystemExit(f"Plan {plan_path} contains zero designs")

    gpu_key = str(args.gpu)
    if gpu_key not in GPU_SPECS:
        raise SystemExit(f"Unknown GPU {gpu_key!r}. Supported: {tuple(GPU_SPECS.keys())}")
    gpu_info = GPU_SPECS[gpu_key]
    region = str(args.region)
    if region not in gpu_info["regions"]:
        raise SystemExit(f"GPU '{gpu_key}' is available in {gpu_info['regions']}, not '{region}'")

    requested_shards = int(args.shards)
    if requested_shards < 1:
        raise SystemExit(f"--shards must be >= 1, got {requested_shards}")
    actual_shards = min(requested_shards, len(designs))
    timeout_s = int(args.timeout_s)
    if timeout_s < 60:
        raise SystemExit(f"--timeout-s must be >= 60, got {timeout_s}")

    dry_run = bool(getattr(args, "dry_run", False))
    image_uri = f"{region}-docker.pkg.dev/{GCP_PROJECT}/gu/gu-base@{IMAGE_DIGEST}"
    campaign_gcs_dir = f"gs://{GCS_BUCKET}/mdo/{campaign_id}"
    plan_gcs_uri = f"{campaign_gcs_dir}/plan.json"

    if not dry_run:
        print(f"[plan] Uploading {plan_path} -> {plan_gcs_uri}", flush=True)
        _run_gcloud(["storage", "cp", str(plan_path), plan_gcs_uri, f"--project={GCP_PROJECT}"], timeout_s=180)

    gcs_bundle_uri, bundle_name = package_and_upload_code(dry_run=dry_run)

    max_est_usd = actual_shards * float(gpu_info["spot_rate_usd_hr"]) * (timeout_s / 3600.0)
    mode_tag = "[dry-run]" if dry_run else "[submit]"
    print(
        f"{mode_tag} MDO campaign={campaign_id} problem={problem} fidelity={fidelity} | "
        f"{len(designs)} designs across {actual_shards} parallel {gpu_key.upper()} SPOT shard(s) ({region}) | "
        f"timeout={timeout_s}s | worst-case Spot cap=${max_est_usd:.2f} USD",
        flush=True,
    )

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    safe_cid = _sanitize_display_part(campaign_id)[:28]
    jobs: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for shard_idx in range(actual_shards):
            shard_id = f"shard_{shard_idx:02d}"
            assigned_ids = [
                str(d["design_id"])
                for idx, d in enumerate(designs)
                if idx % actual_shards == shard_idx
            ]
            cmd, cmd_args = _build_mdo_shard_cmd(
                bundle_name=bundle_name,
                campaign_id=campaign_id,
                shard_index=shard_idx,
                num_shards=actual_shards,
                device="cuda",
            )
            spec = _build_vertex_job_spec(
                gpu_info=gpu_info,
                image_uri=image_uri,
                cmd=cmd,
                cmd_args=cmd_args,
                timeout_s=timeout_s,
            )
            display_name = f"opencft-mdo-{safe_cid}-s{shard_idx:02d}-{stamp}"[:63]
            status_gcs_uri = f"{campaign_gcs_dir}/status/{shard_id}.json"

            if dry_run:
                job_name = f"dryrun/{region}/{display_name}"
                print(
                    f"  [dry-run] {shard_id} ({len(assigned_ids)} designs) -> {display_name}",
                    flush=True,
                )
            else:
                spec_path = Path(tmpdir) / f"{shard_id}.spec.json"
                spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
                job_name = _run_gcloud(
                    [
                        "ai", "custom-jobs", "create",
                        f"--project={GCP_PROJECT}",
                        f"--region={region}",
                        f"--display-name={display_name}",
                        f"--labels={VERTEX_LABELS}",
                        f"--config={spec_path}",
                        "--format=value(name)",
                    ],
                    timeout_s=180,
                )
                print(
                    f"  [launched] {shard_id} ({len(assigned_ids)} designs) -> {job_name}",
                    flush=True,
                )

            job_entry: dict[str, Any] = {
                "id": shard_id,
                "shard_index": shard_idx,
                "num_shards": actual_shards,
                "assigned_count": len(assigned_ids),
                "assigned_ids": assigned_ids,
                "display_name": display_name,
                "job_name": job_name,
                "region": region,
                "gpu": gpu_key,
                "spot_rate_usd_hr": gpu_info["spot_rate_usd_hr"],
                "labels": dict(VERTEX_LABELS_DICT),
                "gcs_dir": campaign_gcs_dir,
                "status_gcs_uri": status_gcs_uri,
                "submitted_at": round(time.time(), 3),
            }
            if dry_run:
                job_entry["spec"] = spec
            jobs.append(job_entry)

    manifest: dict[str, Any] = {
        "mode": "mdo",
        "dry_run": dry_run,
        "campaign_id": campaign_id,
        "problem": problem,
        "fidelity": fidelity,
        "total_designs": len(designs),
        "num_shards": actual_shards,
        "project": GCP_PROJECT,
        "bucket": GCS_BUCKET,
        "region": region,
        "gpu": gpu_key,
        "timeout_s": timeout_s,
        "max_est_usd": round(max_est_usd, 4),
        "labels": dict(VERTEX_LABELS_DICT),
        "plan_local_path": str(plan_path.resolve()),
        "plan_gcs_uri": plan_gcs_uri,
        "campaign_gcs_dir": campaign_gcs_dir,
        "bundle_uri": gcs_bundle_uri,
        "created_at": round(time.time(), 3),
        "jobs": jobs,
    }

    manifest_arg = getattr(args, "manifest", None)
    manifest_path = (
        Path(manifest_arg)
        if manifest_arg
        else (plan_path.parent / f"{campaign_id}_gcp_manifest.json")
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[manifest] Wrote {manifest_path}", flush=True)
    return manifest


def check_status(args: argparse.Namespace) -> dict[str, Any]:
    """Query Vertex AI job states, GCS shard heartbeats, and completed result counts."""
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    campaign_id = str(manifest["campaign_id"])
    campaign_gcs_dir = str(manifest["campaign_gcs_dir"])
    total_designs = int(manifest.get("total_designs", 0))
    is_dry_run = bool(manifest.get("dry_run", False))

    print(
        f"[status] campaign={campaign_id} problem={manifest.get('problem')} "
        f"fidelity={manifest.get('fidelity')} ({total_designs} designs, {len(manifest.get('jobs', []))} shards)",
        flush=True,
    )

    shard_reports: list[dict[str, Any]] = []
    total_est_usd = 0.0

    for job in manifest.get("jobs", []):
        if is_dry_run:
            vertex_state = "DRY_RUN"
            info: dict[str, Any] = {}
        else:
            raw = _run_gcloud(
                [
                    "ai", "custom-jobs", "describe", job["job_name"],
                    f"--project={GCP_PROJECT}",
                    f"--region={job['region']}",
                    "--format=json(state,createTime,startTime,endTime,error)",
                ],
                timeout_s=120,
            )
            info = json.loads(raw) if raw else {}
            vertex_state = str(info.get("state", "UNKNOWN"))

        err = info.get("error", {}).get("message", "") if isinstance(info.get("error"), dict) else ""
        print(
            f"  {job['id']:10s} | vertex={vertex_state:22s} | "
            f"start={info.get('startTime', '-')} | end={info.get('endTime', '-')}",
            flush=True,
        )
        if err:
            print(f"    error: {err}", flush=True)

        hb: dict[str, Any] | None = None
        if not is_dry_run:
            status_uri = job.get("status_gcs_uri") or f"{campaign_gcs_dir}/status/{job['id']}.json"
            try:
                hb_raw = _run_gcloud(
                    ["storage", "cat", status_uri, f"--project={GCP_PROJECT}"],
                    timeout_s=60,
                )
                hb = json.loads(hb_raw)
            except Exception:
                hb = None

        if hb is not None:
            completed_cnt = int(hb.get("completed_count", len(hb.get("completed_ids", []))))
            failed_cnt = len(hb.get("failed_ids", []))
            assigned_cnt = int(hb.get("total_assigned", job.get("assigned_count", 0)))
            mean_w = hb.get("mean_wall_s")
            eta_s = hb.get("eta_s")
            cur_id = hb.get("current_design_id") or "-"
            mean_str = f"{float(mean_w):.1f}s" if mean_w is not None else "-"
            eta_str = f"{float(eta_s):.0f}s" if eta_s is not None else "-"
            print(
                f"    heartbeat: state={hb.get('state')} ok={completed_cnt}/{assigned_cnt} "
                f"fail={failed_cnt} current={cur_id} mean={mean_str} eta={eta_str} gpu={hb.get('gpu_name', '-')}",
                flush=True,
            )
            started_at = hb.get("started_at")
            updated_at = hb.get("updated_at")
            if started_at is not None and updated_at is not None:
                elapsed_s = max(0.0, float(updated_at) - float(started_at))
                total_est_usd += float(job["spot_rate_usd_hr"]) * (elapsed_s / 3600.0)

        shard_reports.append(
            {
                "shard_id": job["id"],
                "vertex_state": vertex_state,
                "error": err,
                "heartbeat": hb,
            }
        )

    gcs_result_count = 0
    if not is_dry_run:
        try:
            ls_raw = _run_gcloud(
                ["storage", "ls", f"{campaign_gcs_dir}/results/*.json", f"--project={GCP_PROJECT}"],
                timeout_s=60,
            )
            gcs_result_count = len([ln for ln in ls_raw.splitlines() if ln.strip().endswith(".json")])
        except Exception:
            gcs_result_count = 0

    print(
        f"\n[summary] GCS completed results: {gcs_result_count}/{total_designs} | "
        f"estimated Spot burn: ~${total_est_usd:.2f} USD",
        flush=True,
    )
    return {
        "campaign_id": campaign_id,
        "total_designs": total_designs,
        "gcs_result_count": gcs_result_count,
        "estimated_spend_usd": round(total_est_usd, 4),
        "shards": shard_reports,
    }


def fetch_campaign(args: argparse.Namespace) -> dict[str, Any]:
    """Download campaign artifacts from GCS and generate ledger.csv + episodes/manifest.json."""
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    campaign_id = str(manifest["campaign_id"])
    campaign_gcs_dir = str(manifest["campaign_gcs_dir"])
    fidelity = str(manifest.get("fidelity", "tier0"))
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Download plan.json
    try:
        _run_gcloud(
            ["storage", "cp", f"{campaign_gcs_dir}/plan.json", str(out_root / "plan.json"), f"--project={GCP_PROJECT}"],
            timeout_s=120,
        )
        print(f"  [fetched] plan.json -> {out_root / 'plan.json'}", flush=True)
    except Exception as exc:
        print(f"  [warn] plan.json fetch skipped: {exc}", flush=True)

    # Download subdirectories
    for subdir in ("status", "results", "episodes", "previews"):
        dst = out_root / subdir
        dst.mkdir(parents=True, exist_ok=True)
        try:
            _run_gcloud(
                ["storage", "cp", "-r", f"{campaign_gcs_dir}/{subdir}/*", str(dst), f"--project={GCP_PROJECT}"],
                timeout_s=300,
            )
            n_files = sum(1 for p in dst.iterdir() if p.is_file())
            print(f"  [fetched] {subdir}/ ({n_files} files) -> {dst}", flush=True)
        except Exception as exc:
            print(f"  [warn] {subdir}/ fetch skipped or empty: {exc}", flush=True)

    ledger = CampaignLedger(out_root)
    ledger_csv = ledger.write_summary_csv()
    episode_manifest = export_surrogate_dataset_manifest(out_root, fidelity_id=fidelity)

    num_results = len(list((out_root / "results").glob("*.json")))
    num_episodes = len(list((out_root / "episodes").glob("episode_*.npz")))
    num_previews = len(list((out_root / "previews").glob("*.json")))

    print(
        f"\n[fetch] campaign={campaign_id} ready in {out_root}\n"
        f"  results={num_results} episodes={num_episodes} previews={num_previews}\n"
        f"  ledger_csv={ledger_csv}\n"
        f"  surrogate_manifest={episode_manifest}",
        flush=True,
    )
    return {
        "campaign_id": campaign_id,
        "out_dir": str(out_root),
        "ledger_csv": str(ledger_csv),
        "episode_manifest": str(episode_manifest),
        "num_results": num_results,
        "num_episodes": num_episodes,
        "num_previews": num_previews,
    }


def cancel_campaign(args: argparse.Namespace) -> None:
    """Cancel all Vertex AI CustomJobs listed in a campaign manifest."""
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    for job in manifest.get("jobs", []):
        try:
            _run_gcloud(
                [
                    "ai", "custom-jobs", "cancel", job["job_name"],
                    f"--project={GCP_PROJECT}",
                    f"--region={job['region']}",
                ],
                timeout_s=120,
            )
            print(f"  [cancelled] {job['id']}", flush=True)
        except Exception as exc:
            print(f"  [skip] {job['id']}: {exc}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GCP Vertex AI Spot GPU fan-out launcher for GraPHIC MDO campaigns",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("submit", help="Upload plan + code bundle and submit parallel Spot GPU shards")
    p_sub.add_argument("--plan", required=True, help="Path to MDO campaign plan.json")
    p_sub.add_argument("--gpu", choices=tuple(GPU_SPECS.keys()), default="a100", help="Vertex AI GPU spec")
    p_sub.add_argument("--shards", type=int, default=8, help="Number of parallel Spot GPU shards")
    p_sub.add_argument("--region", default="us-central1", help="GCP region")
    p_sub.add_argument("--timeout-s", type=int, default=7200, help="Per-shard hard timeout in seconds")
    p_sub.add_argument("--dry-run", action="store_true", help="Build full job specs offline without invoking gcloud")
    p_sub.add_argument("--manifest", default=None, help="Output manifest JSON path")

    p_st = sub.add_parser("status", help="Query Vertex AI job states and GCS shard heartbeats")
    p_st.add_argument("--manifest", required=True, help="Path to campaign GCP manifest JSON")

    p_ft = sub.add_parser("fetch", help="Download campaign results/episodes/previews and build ledger + manifest")
    p_ft.add_argument("--manifest", required=True, help="Path to campaign GCP manifest JSON")
    p_ft.add_argument("--out-dir", required=True, help="Local output directory")

    p_cn = sub.add_parser("cancel", help="Cancel all Vertex AI jobs in a campaign manifest")
    p_cn.add_argument("--manifest", required=True, help="Path to campaign GCP manifest JSON")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.cmd == "submit":
        submit_campaign(args)
    elif args.cmd == "status":
        check_status(args)
    elif args.cmd == "fetch":
        fetch_campaign(args)
    elif args.cmd == "cancel":
        cancel_campaign(args)


if __name__ == "__main__":
    main()
