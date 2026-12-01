"""Isolated Vertex AI CustomJobs parallel-GPU fan-out launcher for open-cft.

Strict isolation from Weldsim:
  * Dedicated GCS bucket: ``gs://opencft-runs-853160588996`` (never touches ``weldsim-gu-*``)
  * Distinct job names & labels: ``opencft-...``, ``venue=opencft,project=opencft``
  * Uses the pre-replicated ``gu/gu-base`` NVIDIA Warp 1.14.0 container image read-only
  * Writes checkpoints & ``WARP_CACHE_PATH`` strictly to local SSD ``/tmp``, syncing
    telemetry/status/checkpoints to ``gs://opencft-runs-853160588996/runs/<case_id>/``
    periodically and on exit (avoiding GCS FUSE write/rename issues)
  * Always sets ``disableRetries=true`` and explicit ``scheduling.timeout`` caps
  * Enforces mandatory Windows ``gcloud.cmd`` env vars and bounded subprocess timeouts

Usage:
  python modern/scripts/gcp_fanout.py submit --gpu a100 --region us-central1 --cases all
  python modern/scripts/gcp_fanout.py status --manifest <path>
  python modern/scripts/gcp_fanout.py fetch  --manifest <path> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GCLOUD_CMD = Path(r"F:/weldsim-gu/tools/gcloud/google-cloud-sdk/bin/gcloud.cmd")
GCP_PROJECT = "airy-semiotics-515102-i1"
GCS_BUCKET = "opencft-runs-853160588996"
IMAGE_DIGEST = "sha256:71e6d4af22ed20bc4ae8ac57ece543a45cdb0fcf83462a4890fbe52fded2f7b3"

GPU_SPECS: dict[str, dict[str, Any]] = {
    "a100": {
        "machineType": "a2-highgpu-1g",
        "acceleratorType": "NVIDIA_TESLA_A100",
        "acceleratorCount": 1,
        "spot_rate_usd_hr": 2.63,
        "regions": ("us-central1", "europe-west4", "asia-southeast1"),
    },
    "h100": {
        "machineType": "a3-highgpu-1g",
        "acceleratorType": "NVIDIA_H100_80GB",
        "acceleratorCount": 1,
        "spot_rate_usd_hr": 8.18,
        "regions": ("us-central1", "europe-west4"),
    },
}

DEFAULT_ECSIM_SWEEP: list[dict[str, Any]] = [
    {
        "id": "ecsim_straight_ecdi_1us",
        "label": "ECsim-MG (C=0.5): Straight 1.5mm + 1st-Principles Axial alpha_ECDI(z) (dt=3ps, 1us)",
        "design": "brandt2016",
        "dt_ps": 3.0,
        "target_us": 1.0,
        "extra_args": ["--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json", "--ecsim-c", "0.5", "--ecsim-solver", "mg"],
    },
    {
        "id": "ecsim_diverging_ecdi_1us",
        "label": "ECsim-MG (C=0.5): Diverging +8.1deg + Axial alpha_ECDI(z) (dt=3ps, 1us)",
        "design": "brandt2016-divergent",
        "dt_ps": 3.0,
        "target_us": 1.0,
        "extra_args": ["--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json", "--ecsim-c", "0.5", "--ecsim-solver", "mg"],
    },
    {
        "id": "ecsim_converging_ecdi_1us",
        "label": "ECsim-MG (C=0.5): Converging -6.1deg + Axial alpha_ECDI(z) (dt=3ps, 1us)",
        "design": "brandt2016-converging",
        "dt_ps": 3.0,
        "target_us": 1.0,
        "extra_args": ["--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json", "--ecsim-c", "0.5", "--ecsim-solver", "mg"],
    },
    {
        "id": "ecsim_straight_ecdi_2us_dt6ps",
        "label": "ECsim-MG (C=0.5): Straight 1.5mm + Axial alpha_ECDI(z) Large-Step (dt=6ps, 2us)",
        "design": "brandt2016",
        "dt_ps": 6.0,
        "target_us": 2.0,
        "extra_args": ["--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json", "--ecsim-c", "0.5", "--ecsim-solver", "mg"],
    },
    {
        "id": "ecsim_straight_ecdi_5us",
        "label": "5us Steady-State ECsim-MG: Straight 1.5mm + Axial alpha_ECDI(z) (dt=6ps)",
        "design": "brandt2016",
        "dt_ps": 6.0,
        "target_us": 5.0,
        "extra_args": ["--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json", "--ecsim-c", "0.5", "--ecsim-solver", "mg"],
    },
    {
        "id": "ecsim_diverging_ecdi_5us",
        "label": "5us Steady-State ECsim-MG: Diverging +8.1deg + Axial alpha_ECDI(z) (dt=6ps)",
        "design": "brandt2016-divergent",
        "dt_ps": 6.0,
        "target_us": 5.0,
        "extra_args": ["--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json", "--ecsim-c", "0.5", "--ecsim-solver", "mg"],
    },
    {
        "id": "ecsim_converging_ecdi_5us",
        "label": "5us Steady-State ECsim-MG: Converging -6.1deg + Axial alpha_ECDI(z) (dt=6ps)",
        "design": "brandt2016-converging",
        "dt_ps": 6.0,
        "target_us": 5.0,
        "extra_args": ["--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json", "--ecsim-c", "0.5", "--ecsim-solver", "mg"],
    },
    {
        "id": "ecsim_diverging_bohm_5us",
        "label": "5us Steady-State ECsim-MG: Diverging +8.1deg + Empirical Bohm alpha (dt=6ps)",
        "design": "brandt2016-divergent",
        "dt_ps": 6.0,
        "target_us": 5.0,
        "extra_args": ["--ecsim-c", "0.5", "--ecsim-solver", "mg"],
    },
    {
        "id": "all6_straight_ecdi_5us",
        "label": "ALL 6/6 Stack (5us): Straight + Axial alpha_ECDI(z) + ECsim-MG + FP32-Fused + TSC + ExactAngle + Resampling + AtomicAppend (dt=6ps)",
        "design": "brandt2016",
        "dt_ps": 6.0,
        "target_us": 5.0,
        "extra_args": [
            "--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json",
            "--ecsim-c", "0.5", "--ecsim-solver", "mg",
            "--shape-order", "2",
            "--pusher-mode", "exact_angle",
            "--mixed-precision",
            "--resample-interval", "500", "--resample-ppc-min", "4", "--resample-ppc-max", "96",
            "--fast-atomic-append", "--particle-sort-interval", "100",
        ],
    },
    {
        "id": "all6_diverging_ecdi_5us",
        "label": "ALL 6/6 Stack (5us): Diverging +8.1deg + Axial alpha_ECDI(z) + ECsim-MG + FP32-Fused + TSC + ExactAngle + Resampling + AtomicAppend (dt=6ps)",
        "design": "brandt2016-divergent",
        "dt_ps": 6.0,
        "target_us": 5.0,
        "extra_args": [
            "--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json",
            "--ecsim-c", "0.5", "--ecsim-solver", "mg",
            "--shape-order", "2",
            "--pusher-mode", "exact_angle",
            "--mixed-precision",
            "--resample-interval", "500", "--resample-ppc-min", "4", "--resample-ppc-max", "96",
            "--fast-atomic-append", "--particle-sort-interval", "100",
        ],
    },
    {
        "id": "fast5_straight_ecdi_5us",
        "label": "5us Accelerated Stack (#1+#2+#3+#5+#6): Straight + Axial alpha_ECDI(z) + ECsim-MG + FP32-Fused + ExactAngle + Resampling + AtomicAppend/Sort (dt=6ps)",
        "design": "brandt2016",
        "dt_ps": 6.0,
        "target_us": 5.0,
        "extra_args": [
            "--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json",
            "--ecsim-c", "0.5", "--ecsim-solver", "mg",
            "--shape-order", "1",
            "--pusher-mode", "exact_angle",
            "--mixed-precision",
            "--resample-interval", "500", "--resample-ppc-min", "4", "--resample-ppc-max", "96",
            "--fast-atomic-append", "--particle-sort-interval", "100",
        ],
    },
    {
        "id": "fast5_diverging_ecdi_5us",
        "label": "5us Accelerated Stack (#1+#2+#3+#5+#6): Diverging +8.1deg + Axial alpha_ECDI(z) + ECsim-MG + FP32-Fused + ExactAngle + Resampling + AtomicAppend/Sort (dt=6ps)",
        "design": "brandt2016-divergent",
        "dt_ps": 6.0,
        "target_us": 5.0,
        "extra_args": [
            "--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json",
            "--ecsim-c", "0.5", "--ecsim-solver", "mg",
            "--shape-order", "1",
            "--pusher-mode", "exact_angle",
            "--mixed-precision",
            "--resample-interval", "500", "--resample-ppc-min", "4", "--resample-ppc-max", "96",
            "--fast-atomic-append", "--particle-sort-interval", "100",
        ],
    },
    {
        "id": "all6_tsc_diverging_metal_5us",
        "label": "5us Full 6/6 Stack (+TSC #4): Diverging +8.1deg + Axial alpha_ECDI(z) + ECsim-MG + FP32-Fused + TSC + ExactAngle + Resampling + AtomicAppend/Sort (dt=6ps)",
        "design": "brandt2016-divergent",
        "dt_ps": 6.0,
        "target_us": 5.0,
        "dielectric_epsr": 0.0,
        "extra_args": [
            "--alpha-z-json", "modern/scripts/brandt_ecdi_axial_scan.json",
            "--ecsim-c", "0.5", "--ecsim-solver", "mg",
            "--shape-order", "2",
            "--pusher-mode", "exact_angle",
            "--mixed-precision",
            "--resample-interval", "500", "--resample-ppc-min", "4", "--resample-ppc-max", "96",
            "--fast-atomic-append", "--particle-sort-interval", "100",
        ],
    },
    {
        "id": "sota_straight_10us",
        "label": "SOTA Full-Stack (10us, A1-A7+B1-B3): Straight 1.5mm Al2O3 + Local ECDI + Sputtering + RLC + DSMC + Floating Ceramic (dt=4ps)",
        "design": "brandt2016",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 2,
        "dt_ps": 4.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 9.8,
        "target_us": 10.0,
        "batch_steps": 4000,
        "frame_every": 100000,
        "ckpt_every": 200000,
        "extra_args": [
            "--ecsim-c", "0.5", "--ecsim-solver", "mg",
            "--shape-order", "2", "--pusher-mode", "exact_angle",
            "--mixed-precision", "--fast-atomic-append",
            "--particle-sort-interval", "200", "--cuda-smem-deposit",
            "--resample-interval", "500",
            "--enforce-scl-see", "--dsmc-nn",
            "--local-ecdi", "--ecdi-c", "2.0", "--ecdi-alpha-min", "0.25", "--ecdi-interval", "10",
            "--sputtering", "--sputter-material", "Al2O3", "--wall-thickness-mm", "1.0",
            "--rlc-circuit", "--rlc-r", "10.0", "--rlc-l-uh", "100.0", "--rlc-c-uf", "0.1",
            "--keeper-v", "15.0", "--keeper-r", "2.0",
        ],
    },
    {
        "id": "sota_diverging_10us",
        "label": "SOTA Full-Stack (10us, A1-A7+B1-B3): Diverging +8.1deg Al2O3 + Local ECDI + Sputtering + RLC + DSMC + Floating Ceramic (dt=4ps)",
        "design": "brandt2016-divergent",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 2,
        "dt_ps": 4.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 9.8,
        "target_us": 10.0,
        "batch_steps": 4000,
        "frame_every": 100000,
        "ckpt_every": 200000,
        "extra_args": [
            "--ecsim-c", "0.5", "--ecsim-solver", "mg",
            "--shape-order", "2", "--pusher-mode", "exact_angle",
            "--mixed-precision", "--fast-atomic-append",
            "--particle-sort-interval", "200", "--cuda-smem-deposit",
            "--resample-interval", "500",
            "--enforce-scl-see", "--dsmc-nn",
            "--local-ecdi", "--ecdi-c", "2.0", "--ecdi-alpha-min", "0.25", "--ecdi-interval", "10",
            "--sputtering", "--sputter-material", "Al2O3", "--wall-thickness-mm", "1.0",
            "--rlc-circuit", "--rlc-r", "10.0", "--rlc-l-uh", "100.0", "--rlc-c-uf", "0.1",
            "--keeper-v", "15.0", "--keeper-r", "2.0",
        ],
    },
    {
        "id": "sota_converging_10us",
        "label": "SOTA Full-Stack (10us, A1-A7+B1-B3): Converging -6.1deg Al2O3 + Local ECDI + Sputtering + RLC + DSMC + Floating Ceramic (dt=4ps)",
        "design": "brandt2016-converging",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 2,
        "dt_ps": 4.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 9.8,
        "target_us": 10.0,
        "batch_steps": 4000,
        "frame_every": 100000,
        "ckpt_every": 200000,
        "extra_args": [
            "--ecsim-c", "0.5", "--ecsim-solver", "mg",
            "--shape-order", "2", "--pusher-mode", "exact_angle",
            "--mixed-precision", "--fast-atomic-append",
            "--particle-sort-interval", "200", "--cuda-smem-deposit",
            "--resample-interval", "500",
            "--enforce-scl-see", "--dsmc-nn",
            "--local-ecdi", "--ecdi-c", "2.0", "--ecdi-alpha-min", "0.25", "--ecdi-interval", "10",
            "--sputtering", "--sputter-material", "Al2O3", "--wall-thickness-mm", "1.0",
            "--rlc-circuit", "--rlc-r", "10.0", "--rlc-l-uh", "100.0", "--rlc-c-uf", "0.1",
            "--keeper-v", "15.0", "--keeper-r", "2.0",
        ],
    },
    {
        "id": "sota_diverging_bn_10us",
        "label": "SOTA Full-Stack (10us, A1-A7+B1-B3): Diverging +8.1deg BN Ceramic (eps_r=4.5) + Local ECDI + BN Sputtering + RLC + DSMC (dt=4ps)",
        "design": "brandt2016-divergent",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 2,
        "dt_ps": 4.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 4.5,
        "target_us": 10.0,
        "batch_steps": 4000,
        "frame_every": 100000,
        "ckpt_every": 200000,
        "extra_args": [
            "--ecsim-c", "0.5", "--ecsim-solver", "mg",
            "--shape-order", "2", "--pusher-mode", "exact_angle",
            "--mixed-precision", "--fast-atomic-append",
            "--particle-sort-interval", "200", "--cuda-smem-deposit",
            "--resample-interval", "500",
            "--see-material", "BN", "--enforce-scl-see", "--dsmc-nn",
            "--local-ecdi", "--ecdi-c", "2.0", "--ecdi-alpha-min", "0.25", "--ecdi-interval", "10",
            "--sputtering", "--sputter-material", "BN", "--wall-thickness-mm", "1.0",
            "--rlc-circuit", "--rlc-r", "10.0", "--rlc-l-uh", "100.0", "--rlc-c-uf", "0.1",
            "--keeper-v", "15.0", "--keeper-r", "2.0",
        ],
    },
    {
        "id": "sota_fine50um_straight_5us",
        "label": "SOTA Full-Stack Uncoarsened 50um (5us, A1-A8+B1-B3): Straight 1.5mm Al2O3 102x410 (dt=4ps)",
        "design": "brandt2016",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 1,
        "dt_ps": 4.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 9.8,
        "target_us": 5.0,
        "batch_steps": 4000,
        "frame_every": 100000,
        "ckpt_every": 200000,
        "extra_args": [
            "--ecsim-c", "0.5", "--ecsim-solver", "mg",
            "--shape-order", "2", "--pusher-mode", "exact_angle",
            "--mixed-precision", "--fast-atomic-append",
            "--particle-sort-interval", "200", "--cuda-smem-deposit",
            "--resample-interval", "500",
            "--enforce-scl-see", "--dsmc-nn",
            "--local-ecdi", "--ecdi-c", "2.0", "--ecdi-alpha-min", "0.25", "--ecdi-interval", "10",
            "--sputtering", "--sputter-material", "Al2O3", "--wall-thickness-mm", "1.0",
            "--rlc-circuit", "--rlc-r", "10.0", "--rlc-l-uh", "100.0", "--rlc-c-uf", "0.1",
            "--keeper-v", "15.0", "--keeper-r", "2.0",
        ],
    },
]


def _gcloud_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    env["CLOUDSDK_STORAGE_PROCESS_COUNT"] = "1"
    env["CLOUDSDK_STORAGE_THREAD_COUNT"] = "2"
    return env


def _run_gcloud(args: list[str], *, timeout_s: int = 180) -> str:
    cmd = [str(GCLOUD_CMD), *args]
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
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False)
        raise RuntimeError(f"gcloud timed out after {timeout_s}s: {' '.join(args)}") from None
    if proc.returncode != 0:
        raise RuntimeError(f"gcloud failed (rc={proc.returncode}): {' '.join(args)}\nSTDERR:\n{stderr.strip()}")
    return stdout.strip()


def _git_short_sha() -> str:
    res = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def package_and_upload_code() -> tuple[str, str]:
    """Pack minimal open-cft source + Brandt field data into a tarball and upload to GCS."""

    sha = _git_short_sha()
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    bundle_name = f"opencft_{sha}_{ts}.tar.gz"
    gcs_uri = f"gs://{GCS_BUCKET}/code/{bundle_name}"
    include_paths = [
        "modern/pyproject.toml",
        "modern/src",
        "modern/spec",
        "modern/config",
        "modern/scripts",
        "modern/experiments/__init__.py",
        "modern/experiments/pic2d_external_validation_v0",
        "modern/data",
    ]
    exclude_parts = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "runs", "checkpoints"}

    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / bundle_name
        with tarfile.open(tar_path, "w:gz") as tf:
            for rel in include_paths:
                full = REPO_ROOT / rel
                if not full.exists():
                    continue
                if full.is_file():
                    tf.add(full, arcname=full.relative_to(REPO_ROOT).as_posix())
                    continue
                for path in full.rglob("*"):
                    if any(part in exclude_parts for part in path.parts):
                        continue
                    if path.is_file():
                        arc = path.relative_to(REPO_ROOT).as_posix()
                        tf.add(path, arcname=arc)
        size_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"[bundle] Packed {tar_path.name} ({size_mb:.2f} MiB) -> {gcs_uri}", flush=True)
        _run_gcloud(["storage", "cp", str(tar_path), gcs_uri, f"--project={GCP_PROJECT}"], timeout_s=180)
    return gcs_uri, bundle_name


def _build_remote_bootstrap_cmd(
    bundle_name: str,
    case: dict[str, Any],
    run_prefix: str,
) -> tuple[list[str], list[str]]:
    case_id = case["id"]
    gcs_run_dir = f"/gcs/{GCS_BUCKET}/{run_prefix}/{case_id}"
    gcs_bundle = f"/gcs/{GCS_BUCKET}/code/{bundle_name}"
    runner_args = [
        "--run-dir", "/tmp/opencft_run",
        "--gcs-sync-dir", gcs_run_dir,
        "--design", str(case["design"]),
        "--cathode-preset", str(case.get("cathode_preset", "side-external")),
        "--grid-scale", str(case.get("grid_scale", 2)),
        "--dt-ps", str(case.get("dt_ps", 3.0)),
        "--macro-weight", str(case.get("macro_weight", "1.5e5")),
        "--gather-scheme", str(case.get("gather_scheme", "ec")),
        "--dielectric-epsr", str(case.get("dielectric_epsr", 9.8)),
        "--spatial-neutrals",
        "--neutral-weight-mult", str(case.get("neutral_weight_mult", "150")),
        "--target-us", str(case.get("target_us", 1.0)),
        "--batch-steps", str(case.get("batch_steps", 4000)),
        "--frame-every", str(case.get("frame_every", 20000)),
        "--ckpt-every", str(case.get("ckpt_every", 40000)),
        "--case-label", str(case["label"]),
        "--exit-on-complete",
        *[str(x) for x in case.get("extra_args", [])],
    ]
    quoted_args = " ".join(json.dumps(a) for a in runner_args)
    bash_script = (
        "set -euo pipefail; "
        'export PATH="/usr/local/nvidia/bin:${PATH:-/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}"; '
        'export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"; '
        "mkdir -p /tmp/opencft_work /tmp/opencft_run /tmp/warp_cache; "
        f"tar -xzf {json.dumps(gcs_bundle)} -C /tmp/opencft_work; "
        "cd /tmp/opencft_work; "
        "if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true; fi; "
        f"python3 -u modern/scripts/brandt2016_live_runner.py {quoted_args}"
    )
    return ["bash", "-lc"], [bash_script]


def submit_sweep(args: argparse.Namespace) -> None:
    gpu_info = GPU_SPECS[args.gpu]
    region = args.region
    if region not in gpu_info["regions"]:
        raise SystemExit(f"GPU '{args.gpu}' is available in {gpu_info['regions']}, not '{region}'")
    image_uri = f"{region}-docker.pkg.dev/{GCP_PROJECT}/gu/gu-base@{IMAGE_DIGEST}"

    selected_ids = None if args.cases == "all" else {s.strip() for s in args.cases.split(",") if s.strip()}
    cases = [c for c in DEFAULT_ECSIM_SWEEP if selected_ids is None or c["id"] in selected_ids]
    if not cases:
        raise SystemExit(f"No matching cases for --cases={args.cases!r}")

    gcs_bundle_uri, bundle_name = package_and_upload_code()
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    run_prefix = f"runs/ecsim_{stamp}"
    timeout_s = int(args.timeout_s)
    max_est_usd = len(cases) * gpu_info["spot_rate_usd_hr"] * (timeout_s / 3600.0)
    print(
        f"[submit] Launching {len(cases)} parallel Vertex AI SPOT jobs on {args.gpu.upper()} ({region}) | "
        f"timeout={timeout_s}s | worst-case cap=${max_est_usd:.2f} USD",
        flush=True,
    )

    jobs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for case in cases:
            cmd, cmd_args = _build_remote_bootstrap_cmd(bundle_name, case, run_prefix)
            spec = {
                "workerPoolSpecs": [
                    {
                        "machineSpec": {
                            "machineType": gpu_info["machineType"],
                            "acceleratorType": gpu_info["acceleratorType"],
                            "acceleratorCount": gpu_info["acceleratorCount"],
                        },
                        "replicaCount": 1,
                        "diskSpec": {
                            "bootDiskType": "pd-ssd",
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
                    "timeout": f"{timeout_s}s",
                    "strategy": "SPOT",
                    "disableRetries": True,
                },
            }
            spec_path = Path(tmpdir) / f"{case['id']}.spec.json"
            spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
            display_name = f"opencft-{case['id'].replace('_', '-')}-{stamp}"[:63]
            job_name = _run_gcloud(
                [
                    "ai", "custom-jobs", "create",
                    f"--project={GCP_PROJECT}",
                    f"--region={region}",
                    f"--display-name={display_name}",
                    "--labels=venue=opencft,project=opencft",
                    f"--config={spec_path}",
                    "--format=value(name)",
                ],
                timeout_s=180,
            )
            print(f"  [launched] {case['id']} -> {job_name}", flush=True)
            jobs.append({
                "id": case["id"],
                "label": case["label"],
                "job_name": job_name,
                "region": region,
                "gpu": args.gpu,
                "spot_rate_usd_hr": gpu_info["spot_rate_usd_hr"],
                "gcs_dir": f"gs://{GCS_BUCKET}/{run_prefix}/{case['id']}",
                "submitted_at": time.time(),
            })

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "project": GCP_PROJECT,
        "bucket": GCS_BUCKET,
        "bundle_uri": gcs_bundle_uri,
        "run_prefix": run_prefix,
        "created_at": time.time(),
        "jobs": jobs,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[manifest] Wrote {manifest_path}", flush=True)


def check_status(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    total_est_usd = 0.0
    for job in manifest["jobs"]:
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
        state = info.get("state", "UNKNOWN")
        err = info.get("error", {}).get("message", "")
        print(f"  {job['id']:30s} | {state:22s} | start={info.get('startTime', '-')} | end={info.get('endTime', '-')}", flush=True)
        if err:
            print(f"    error: {err}", flush=True)
        # Try reading live status.json from GCS if present
        try:
            st_raw = _run_gcloud(
                ["storage", "cat", f"{job['gcs_dir']}/status.json", f"--project={GCP_PROJECT}"],
                timeout_s=60,
            )
            st = json.loads(st_raw)
            print(
                f"    progress: state={st.get('state')} step={st.get('step', 0):,} "
                f"t={st.get('time_ns', 0.0):.1f}/{st.get('target_ns', 0.0):.0f} ns "
                f"({st.get('progress_pct', 0.0):.1f}%) rate={st.get('steps_per_s', 0.0):.1f} st/s "
                f"wall={st.get('wall_s', 0.0):.1f}s",
                flush=True,
            )
            total_est_usd += float(job["spot_rate_usd_hr"]) * (float(st.get("wall_s", 0.0)) / 3600.0)
        except Exception:
            pass
    print(f"\n[spend] Estimated active/completed burn across sweep: ~${total_est_usd:.2f} USD", flush=True)


def fetch_results(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for job in manifest["jobs"]:
        dst = out_root / job["id"]
        dst.mkdir(parents=True, exist_ok=True)
        for fname in ("status.json", "telemetry.jsonl", "latest_snapshot.json", "latest_frame.json"):
            try:
                _run_gcloud(
                    ["storage", "cp", f"{job['gcs_dir']}/{fname}", str(dst / fname), f"--project={GCP_PROJECT}"],
                    timeout_s=120,
                )
            except Exception:
                pass
        print(f"  [fetched] {job['id']} -> {dst}", flush=True)


def cancel_jobs(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    for job in manifest["jobs"]:
        try:
            _run_gcloud(
                ["ai", "custom-jobs", "cancel", job["job_name"], f"--project={GCP_PROJECT}", f"--region={job['region']}"],
                timeout_s=120,
            )
            print(f"  [cancelled] {job['id']}", flush=True)
        except Exception as exc:
            print(f"  [skip] {job['id']}: {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Vertex AI parallel-GPU launcher for open-cft")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("submit", help="Package code and submit parallel GPU jobs")
    p_sub.add_argument("--gpu", choices=("a100", "h100"), default="a100")
    p_sub.add_argument("--region", default="us-central1")
    p_sub.add_argument("--cases", default="all", help="'all' or comma-separated case IDs")
    p_sub.add_argument("--timeout-s", type=int, default=3600)
    p_sub.add_argument("--manifest", required=True)

    p_st = sub.add_parser("status", help="Inspect Vertex AI job states and live GCS progress")
    p_st.add_argument("--manifest", required=True)

    p_ft = sub.add_parser("fetch", help="Download status/telemetry/latest_frame from GCS")
    p_ft.add_argument("--manifest", required=True)
    p_ft.add_argument("--out-dir", required=True)

    p_cn = sub.add_parser("cancel", help="Cancel all jobs in a manifest")
    p_cn.add_argument("--manifest", required=True)

    args = parser.parse_args()
    if args.cmd == "submit":
        submit_sweep(args)
    elif args.cmd == "status":
        check_status(args)
    elif args.cmd == "fetch":
        fetch_results(args)
    elif args.cmd == "cancel":
        cancel_jobs(args)


if __name__ == "__main__":
    main()
