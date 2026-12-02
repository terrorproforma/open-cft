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
  python modern/scripts/gcp_fanout.py submit   --gpu a100 --region us-central1 --cases all --manifest <path> [--dry-run]
  python modern/scripts/gcp_fanout.py test-gpu --gpu a100 --region us-central1 --shards 4 [--manifest <path>] [--dry-run]
  python modern/scripts/gcp_fanout.py status   --manifest <path>
  python modern/scripts/gcp_fanout.py fetch    --manifest <path> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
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
    "h200x8": {
        "machineType": "a3-ultragpu-8g",
        "acceleratorType": "NVIDIA_H200_141GB",
        "acceleratorCount": 8,
        "bootDiskType": "hyperdisk-balanced",
        "spot_rate_usd_hr": 82.00,
        "regions": ("us-central1", "europe-west4"),
    },
    "b200x8": {
        "machineType": "a4-highgpu-8g",
        "acceleratorType": "NVIDIA_B200",
        "acceleratorCount": 8,
        "bootDiskType": "hyperdisk-balanced",
        "spot_rate_usd_hr": 110.00,
        "regions": ("us-central1",),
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
    {
        "id": "t1_speed_diverging_1us",
        "label": "Tier 1 Speed Benchmark (1us, T1.1+T1.3): Diverging +8.1deg Al2O3 + AsyncSync(250) (dt=4ps)",
        "design": "brandt2016-divergent",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 2,
        "dt_ps": 4.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 9.8,
        "target_us": 1.0,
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
            "--async-sync", "--device-sync-steps", "250",
        ],
    },
    {
        "id": "t1_speed_straight_1us",
        "label": "Tier 1 Speed Benchmark (1us, T1.1+T1.3): Straight 0deg Al2O3 + AsyncSync(250) (dt=4ps)",
        "design": "brandt2016",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 2,
        "dt_ps": 4.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 9.8,
        "target_us": 1.0,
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
            "--async-sync", "--device-sync-steps", "250",
        ],
    },
    {
        "id": "t1_super_diverging_1us",
        "label": "Tier 1 Full Speed Benchmark (1us, T1.1+T1.2+T1.3): Diverging +8.1deg Al2O3 + CudaSuperParticle + AsyncSync(250) (dt=4ps)",
        "design": "brandt2016-divergent",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 2,
        "dt_ps": 4.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 9.8,
        "target_us": 1.0,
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
            "--cuda-super-particle", "--async-sync", "--device-sync-steps", "250",
        ],
    },
    {
        "id": "t2_cutcell_diverging_1us",
        "label": "Tier 2.1 Smooth Cut-Cell (1us): Diverging +8.1deg Al2O3 + Cut-Cell + AsyncSync(250) (dt=4ps)",
        "design": "brandt2016-divergent",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 2,
        "dt_ps": 4.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 9.8,
        "target_us": 1.0,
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
            "--cut-cell", "--async-sync", "--device-sync-steps", "250",
        ],
    },
    {
        "id": "t2_stretched_straight_1us",
        "label": "Tier 2.2 Sheath-Stretched Mesh (1us): Straight 0deg Al2O3 + Stretch(beta=2.5) + AsyncSync(250) (dt=2ps CFL-safe)",
        "design": "brandt2016",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 2,
        "dt_ps": 2.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 9.8,
        "target_us": 1.0,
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
            "--stretched-mesh", "--stretch-r-beta", "2.5", "--async-sync", "--device-sync-steps", "50",
        ],
    },
    {
        "id": "t2_darwin_em_straight_1us",
        "label": "Tier 2.3 Darwin Magneto-Inductive EM (1us): Straight 0deg Al2O3 + Darwin-EM + AsyncSync(250) (dt=4ps)",
        "design": "brandt2016",
        "cathode_preset": "brandt-farfield",
        "grid_scale": 2,
        "dt_ps": 4.0,
        "macro_weight": "4.5e4",
        "neutral_weight_mult": "500",
        "dielectric_epsr": 9.8,
        "target_us": 1.0,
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
            "--darwin-em", "--async-sync", "--device-sync-steps", "250",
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


def package_and_upload_code(*, include_tests: bool = False) -> tuple[str, str]:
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
    if include_tests:
        include_paths.append("modern/tests")
    py_only_dirs = ["modern/experiments", "modern/visualization"] if include_tests else []
    exclude_parts = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "runs", "checkpoints", "results"}

    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / bundle_name
        with tarfile.open(tar_path, "w:gz") as tf:
            added_arcs: set[str] = set()
            for rel in include_paths:
                full = REPO_ROOT / rel
                if not full.exists():
                    continue
                if full.is_file():
                    arc = full.relative_to(REPO_ROOT).as_posix()
                    if arc not in added_arcs:
                        tf.add(full, arcname=arc)
                        added_arcs.add(arc)
                    continue
                for path in full.rglob("*"):
                    if any(part in exclude_parts for part in path.parts):
                        continue
                    if path.is_file():
                        arc = path.relative_to(REPO_ROOT).as_posix()
                        if arc not in added_arcs:
                            tf.add(path, arcname=arc)
                            added_arcs.add(arc)
            for rel in py_only_dirs:
                full = REPO_ROOT / rel
                if not full.exists():
                    continue
                for pattern in ("*.py", "*.json"):
                    for path in full.rglob(pattern):
                        if any(part in exclude_parts for part in path.parts):
                            continue
                        if path.is_file() and path.stat().st_size <= 2_000_000:
                            arc = path.relative_to(REPO_ROOT).as_posix()
                            if arc not in added_arcs:
                                tf.add(path, arcname=arc)
                                added_arcs.add(arc)
        size_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"[bundle] Packed {tar_path.name} ({size_mb:.2f} MiB) -> {gcs_uri}", flush=True)
        _run_gcloud(["storage", "cp", str(tar_path), gcs_uri, f"--project={GCP_PROJECT}"], timeout_s=300)
    return gcs_uri, bundle_name


def discover_pic2d_test_files(
    tests_dir: Path | None = None,
    repo_root: Path | None = None,
) -> list[str]:
    """Discover and deterministically sort PIC2D pytest modules as POSIX paths relative to repo_root."""

    root = (repo_root if repo_root is not None else REPO_ROOT).resolve()
    tdir = (tests_dir if tests_dir is not None else (root / "modern" / "tests" / "pic2d")).resolve()
    if not tdir.exists():
        raise FileNotFoundError(f"Tests directory not found: {tdir}")
    return sorted(
        p.relative_to(root).as_posix()
        for p in tdir.rglob("test_*.py")
        if p.is_file()
    )


def shard_test_files(test_files: list[str], num_shards: int) -> list[list[str]]:
    """Deterministically partition ``test_files`` into ``num_shards`` disjoint, balanced shards."""

    if isinstance(num_shards, bool) or int(num_shards) < 1:
        raise ValueError(f"num_shards must be a positive integer, got {num_shards!r}")
    n = int(num_shards)
    ordered = sorted(str(f) for f in test_files)
    if len(set(ordered)) != len(ordered):
        raise ValueError("Duplicate test file entries found in test_files")
    shards: list[list[str]] = [[] for _ in range(n)]
    for idx, rel_path in enumerate(ordered):
        shards[idx % n].append(rel_path)
    return shards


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


def _build_pytest_shard_cmd(
    bundle_name: str,
    shard_index: int,
    num_shards: int,
    shard_files: list[str],
    run_prefix: str,
    extra_pytest_args: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    shard_id = f"shard_{shard_index:02d}_of_{num_shards:02d}"
    gcs_shard_dir = f"/gcs/{GCS_BUCKET}/{run_prefix}/{shard_id}"
    gcs_bundle = f"/gcs/{GCS_BUCKET}/code/{bundle_name}"
    pytest_args = [
        "-c", "modern/pyproject.toml",
        "--junitxml=/tmp/pytest_out/junit.xml",
        "-o", "cache_dir=/tmp/pytest_cache",
        "-v",
        *(extra_pytest_args or []),
        *shard_files,
    ]
    quoted_pytest = " ".join(json.dumps(a) for a in pytest_args)
    summary_py = (
        "import json, pathlib, sys, xml.etree.ElementTree as ET\n"
        "p = pathlib.Path('/tmp/pytest_out/junit.xml')\n"
        "rc = int(sys.argv[1])\n"
        "wall_s = float(sys.argv[2])\n"
        "tests = failures = errors = skipped = 0\n"
        "time_s = 0.0\n"
        "if p.exists():\n"
        "    root = ET.parse(p).getroot()\n"
        "    suites = [root] if root.tag == 'testsuite' else list(root.findall('testsuite'))\n"
        "    for s in suites:\n"
        "        tests += int(s.attrib.get('tests', 0))\n"
        "        failures += int(s.attrib.get('failures', 0))\n"
        "        errors += int(s.attrib.get('errors', 0))\n"
        "        skipped += int(s.attrib.get('skipped', 0))\n"
        "        time_s += float(s.attrib.get('time', 0.0))\n"
        "out = {\n"
        f"    'shard_index': {int(shard_index)},\n"
        f"    'num_shards': {int(num_shards)},\n"
        f"    'shard_id': {shard_id!r},\n"
        f"    'test_files': {list(shard_files)!r},\n"
        "    'returncode': rc,\n"
        "    'tests': tests,\n"
        "    'passed': max(0, tests - failures - errors - skipped),\n"
        "    'failures': failures,\n"
        "    'errors': errors,\n"
        "    'skipped': skipped,\n"
        "    'junit_time_s': round(time_s, 3),\n"
        "    'wall_s': round(wall_s, 3),\n"
        "}\n"
        "pathlib.Path('/tmp/pytest_out/summary.json').write_text(json.dumps(out, indent=2), encoding='utf-8')\n"
    )
    bash_script = (
        "set -euo pipefail; "
        'export PATH="/usr/local/nvidia/bin:${PATH:-/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}"; '
        'export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"; '
        'export PYTHONPATH="/tmp/opencft_work/modern/src:/tmp/opencft_work/modern:${PYTHONPATH:-}"; '
        "mkdir -p /tmp/opencft_work /tmp/pytest_out /tmp/pytest_cache /tmp/warp_cache; "
        f"tar -xzf {json.dumps(gcs_bundle)} -C /tmp/opencft_work; "
        "cd /tmp/opencft_work; "
        "if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true; fi; "
        "t0=$(date +%s); "
        "set +e; "
        f"python3 -m pytest {quoted_pytest} 2>&1 | tee /tmp/pytest_out/pytest.log; "
        'rc=${PIPESTATUS[0]}; '
        "set -e; "
        "t1=$(date +%s); wall_s=$((t1 - t0)); "
        f"python3 -c {shlex.quote(summary_py)} \"$rc\" \"$wall_s\"; "
        f"mkdir -p {json.dumps(gcs_shard_dir)}; "
        f"for f in junit.xml summary.json pytest.log; do "
        f"  if [ -f \"/tmp/pytest_out/$f\" ]; then cp \"/tmp/pytest_out/$f\" {json.dumps(gcs_shard_dir)}/\"$f\"; fi; "
        "done; "
        'exit "$rc"'
    )
    return ["bash", "-lc"], [bash_script]


def _build_bench_job_cmd(
    bundle_name: str,
    job_id: str,
    script: str,
    script_args: list[str],
    run_prefix: str,
) -> tuple[list[str], list[str]]:
    """Build remote container command for an arbitrary GPU benchmark script."""

    gcs_job_dir = f"/gcs/{GCS_BUCKET}/{run_prefix}/{job_id}"
    gcs_bundle = f"/gcs/{GCS_BUCKET}/code/{bundle_name}"
    expanded_args = [a.replace("{out_dir}", "/tmp/bench_out") for a in script_args]
    quoted_cmd = " ".join(json.dumps(x) for x in [script, *expanded_args])
    summary_py = (
        "import json, pathlib, sys\n"
        "rc = int(sys.argv[1])\n"
        "wall_s = float(sys.argv[2])\n"
        "out_dir = pathlib.Path('/tmp/bench_out')\n"
        "files = sorted(p.name for p in out_dir.iterdir() if p.is_file()) if out_dir.exists() else []\n"
        "out = {\n"
        f"    'job_id': {job_id!r},\n"
        f"    'script': {script!r},\n"
        f"    'args': {expanded_args!r},\n"
        "    'returncode': rc,\n"
        "    'wall_s': round(wall_s, 3),\n"
        "    'files': files,\n"
        "}\n"
        "out_dir.mkdir(parents=True, exist_ok=True)\n"
        "(out_dir / 'summary.json').write_text(json.dumps(out, indent=2), encoding='utf-8')\n"
    )
    bash_script = (
        "set -euo pipefail; "
        'export PATH="/usr/local/nvidia/bin:${PATH:-/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}"; '
        'export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"; '
        'export PYTHONPATH="/tmp/opencft_work/modern/src:/tmp/opencft_work/modern:${PYTHONPATH:-}"; '
        "mkdir -p /tmp/opencft_work /tmp/bench_out /tmp/warp_cache; "
        f"mkdir -p {json.dumps(gcs_job_dir)}; "
        f"tar -xzf {json.dumps(gcs_bundle)} -C /tmp/opencft_work; "
        "cd /tmp/opencft_work; "
        "if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true; fi; "
        f"(while true; do sleep 120; "
        f"  for f in /tmp/bench_out/*; do "
        f"    case \"$f\" in *.tmp*|*\\*) continue ;; esac; "
        f"    [ -f \"$f\" ] && cp -f \"$f\" {json.dumps(gcs_job_dir)}/ || true; "
        f"  done; "
        f"done) & SYNC_PID=$!; "
        "t0=$(date +%s); "
        "set +e; "
        f"python3 -u {quoted_cmd} 2>&1 | tee /tmp/bench_out/run.log; "
        'rc=${PIPESTATUS[0]}; '
        "set -e; "
        'kill "$SYNC_PID" 2>/dev/null || true; wait "$SYNC_PID" 2>/dev/null || true; '
        "t1=$(date +%s); wall_s=$((t1 - t0)); "
        f"python3 -c {shlex.quote(summary_py)} \"$rc\" \"$wall_s\"; "
        f"mkdir -p {json.dumps(gcs_job_dir)}; "
        f"cp -r /tmp/bench_out/. {json.dumps(gcs_job_dir)}/; "
        'exit "$rc"'
    )
    return ["bash", "-lc"], [bash_script]


def submit_sweep(args: argparse.Namespace) -> dict[str, Any]:
    gpu_info = GPU_SPECS[args.gpu]
    region = args.region
    if region not in gpu_info["regions"]:
        raise SystemExit(f"GPU '{args.gpu}' is available in {gpu_info['regions']}, not '{region}'")
    image_uri = f"{region}-docker.pkg.dev/{GCP_PROJECT}/gu/gu-base@{IMAGE_DIGEST}"

    selected_ids = None if args.cases == "all" else {s.strip() for s in args.cases.split(",") if s.strip()}
    cases = [c for c in DEFAULT_ECSIM_SWEEP if selected_ids is None or c["id"] in selected_ids]
    if not cases:
        raise SystemExit(f"No matching cases for --cases={args.cases!r}")

    dry_run = bool(getattr(args, "dry_run", False))
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    if dry_run:
        bundle_name = f"opencft_dryrun_{stamp}.tar.gz"
        gcs_bundle_uri = f"gs://{GCS_BUCKET}/code/{bundle_name}"
    else:
        gcs_bundle_uri, bundle_name = package_and_upload_code()

    run_prefix = f"runs/ecsim_{stamp}"
    timeout_s = int(args.timeout_s)
    max_est_usd = len(cases) * gpu_info["spot_rate_usd_hr"] * (timeout_s / 3600.0)
    mode_tag = "[dry-run]" if dry_run else "[submit]"
    print(
        f"{mode_tag} Launching {len(cases)} parallel Vertex AI SPOT jobs on {args.gpu.upper()} ({region}) | "
        f"timeout={timeout_s}s | worst-case cap=${max_est_usd:.2f} USD",
        flush=True,
    )

    jobs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for case in cases:
            cmd, cmd_args = _build_remote_bootstrap_cmd(bundle_name, case, run_prefix)
            spec = _build_vertex_job_spec(
                gpu_info=gpu_info,
                image_uri=image_uri,
                cmd=cmd,
                cmd_args=cmd_args,
                timeout_s=timeout_s,
            )
            display_name = f"opencft-{case['id'].replace('_', '-')}-{stamp}"[:63]
            if dry_run:
                job_name = f"dryrun/{region}/{display_name}"
                print(f"  [dry-run] {case['id']} -> {display_name} (gs://{GCS_BUCKET}/{run_prefix}/{case['id']})", flush=True)
            else:
                spec_path = Path(tmpdir) / f"{case['id']}.spec.json"
                spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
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
            job_entry: dict[str, Any] = {
                "id": case["id"],
                "label": case["label"],
                "job_name": job_name,
                "region": region,
                "gpu": args.gpu,
                "spot_rate_usd_hr": gpu_info["spot_rate_usd_hr"],
                "gcs_dir": f"gs://{GCS_BUCKET}/{run_prefix}/{case['id']}",
                "submitted_at": time.time(),
            }
            if dry_run:
                job_entry["spec"] = spec
            jobs.append(job_entry)

    manifest: dict[str, Any] = {
        "mode": "sim",
        "dry_run": dry_run,
        "project": GCP_PROJECT,
        "bucket": GCS_BUCKET,
        "bundle_uri": gcs_bundle_uri,
        "run_prefix": run_prefix,
        "created_at": time.time(),
        "jobs": jobs,
    }
    if getattr(args, "manifest", None):
        manifest_path = Path(args.manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\n[manifest] Wrote {manifest_path}", flush=True)
    return manifest


def submit_test_gpu(args: argparse.Namespace) -> dict[str, Any]:
    """Launch N parallel GPU Vertex AI jobs running disjoint deterministic pytest shards."""

    gpu_info = GPU_SPECS[args.gpu]
    region = args.region
    if region not in gpu_info["regions"]:
        raise SystemExit(f"GPU '{args.gpu}' is available in {gpu_info['regions']}, not '{region}'")
    image_uri = f"{region}-docker.pkg.dev/{GCP_PROJECT}/gu/gu-base@{IMAGE_DIGEST}"

    num_shards = int(args.shards)
    if num_shards < 1:
        raise SystemExit(f"--shards must be >= 1, got {num_shards}")

    tests_dir = Path(args.tests_dir)
    if not tests_dir.is_absolute():
        tests_dir = REPO_ROOT / tests_dir
    test_files = discover_pic2d_test_files(tests_dir=tests_dir, repo_root=REPO_ROOT)
    if not test_files:
        raise SystemExit(f"No test_*.py files found under {tests_dir}")

    shards = [s for s in shard_test_files(test_files, num_shards) if s]
    actual_shards = len(shards)
    extra_pytest_args = shlex.split(args.pytest_args) if getattr(args, "pytest_args", "") else []

    dry_run = bool(getattr(args, "dry_run", False))
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    run_id = str(getattr(args, "run_id", "") or f"pytest_{stamp}")
    run_prefix = f"pytest-runs/{run_id}"

    if dry_run:
        bundle_name = f"opencft_pytest_dryrun_{stamp}.tar.gz"
        gcs_bundle_uri = f"gs://{GCS_BUCKET}/code/{bundle_name}"
    else:
        gcs_bundle_uri, bundle_name = package_and_upload_code(include_tests=True)

    timeout_s = int(args.timeout_s)
    max_est_usd = actual_shards * gpu_info["spot_rate_usd_hr"] * (timeout_s / 3600.0)
    mode_tag = "[dry-run]" if dry_run else "[test-gpu]"
    print(
        f"{mode_tag} Launching {actual_shards} parallel GPU pytest shards ({len(test_files)} test files) "
        f"on {args.gpu.upper()} ({region}) | timeout={timeout_s}s | worst-case cap=${max_est_usd:.2f} USD",
        flush=True,
    )

    jobs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for shard_idx, shard_files in enumerate(shards):
            shard_id = f"shard_{shard_idx:02d}_of_{actual_shards:02d}"
            cmd, cmd_args = _build_pytest_shard_cmd(
                bundle_name=bundle_name,
                shard_index=shard_idx,
                num_shards=actual_shards,
                shard_files=shard_files,
                run_prefix=run_prefix,
                extra_pytest_args=extra_pytest_args,
            )
            spec = _build_vertex_job_spec(
                gpu_info=gpu_info,
                image_uri=image_uri,
                cmd=cmd,
                cmd_args=cmd_args,
                timeout_s=timeout_s,
            )
            display_name = f"opencft-pytest-{shard_idx:02d}of{actual_shards:02d}-{stamp}"[:63]
            gcs_dir = f"gs://{GCS_BUCKET}/{run_prefix}/{shard_id}"
            if dry_run:
                job_name = f"dryrun/{region}/{display_name}"
                print(f"  [dry-run] {shard_id} ({len(shard_files)} files) -> {gcs_dir}", flush=True)
            else:
                spec_path = Path(tmpdir) / f"{shard_id}.spec.json"
                spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
                job_name = _run_gcloud(
                    [
                        "ai", "custom-jobs", "create",
                        f"--project={GCP_PROJECT}",
                        f"--region={region}",
                        f"--display-name={display_name}",
                        "--labels=venue=opencft,project=opencft,kind=pytest",
                        f"--config={spec_path}",
                        "--format=value(name)",
                    ],
                    timeout_s=180,
                )
                print(f"  [launched] {shard_id} ({len(shard_files)} files) -> {job_name}", flush=True)
            job_entry: dict[str, Any] = {
                "id": shard_id,
                "label": f"GPU pytest shard {shard_idx + 1}/{actual_shards} ({len(shard_files)} files)",
                "shard_index": shard_idx,
                "num_shards": actual_shards,
                "test_files": shard_files,
                "job_name": job_name,
                "region": region,
                "gpu": args.gpu,
                "spot_rate_usd_hr": gpu_info["spot_rate_usd_hr"],
                "gcs_dir": gcs_dir,
                "submitted_at": time.time(),
            }
            if dry_run:
                job_entry["spec"] = spec
            jobs.append(job_entry)

    manifest: dict[str, Any] = {
        "mode": "pytest",
        "dry_run": dry_run,
        "run_id": run_id,
        "project": GCP_PROJECT,
        "bucket": GCS_BUCKET,
        "bundle_uri": gcs_bundle_uri,
        "run_prefix": run_prefix,
        "total_test_files": len(test_files),
        "created_at": time.time(),
        "jobs": jobs,
    }
    if getattr(args, "manifest", None):
        manifest_path = Path(args.manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\n[manifest] Wrote {manifest_path}", flush=True)
    return manifest


def submit_bench(args: argparse.Namespace) -> dict[str, Any]:
    """Launch parallel arbitrary GPU benchmark scripts from --jobs-json or --job specs."""

    raw_specs: list[dict[str, Any]] = []
    if getattr(args, "jobs_json", None):
        loaded = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise SystemExit("--jobs-json must contain a JSON list of job objects")
        raw_specs.extend(loaded)
    for item in getattr(args, "job", None) or []:
        if "::" not in item:
            raise SystemExit(f"--job must be formatted 'id::script [args...]', got {item!r}")
        jid, cmd_str = item.split("::", 1)
        parts = shlex.split(cmd_str)
        if not parts:
            raise SystemExit(f"Empty command in --job {item!r}")
        raw_specs.append({"id": jid.strip(), "script": parts[0], "args": parts[1:]})
    if not raw_specs:
        raise SystemExit("run-bench requires at least one --job or --jobs-json entry")

    dry_run = bool(getattr(args, "dry_run", False))
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    run_id = str(getattr(args, "run_id", "") or f"bench_{stamp}")
    run_prefix = f"bench-runs/{run_id}"

    if dry_run:
        bundle_name = f"opencft_bench_dryrun_{stamp}.tar.gz"
        gcs_bundle_uri = f"gs://{GCS_BUCKET}/code/{bundle_name}"
    else:
        gcs_bundle_uri, bundle_name = package_and_upload_code(include_tests=False)

    timeout_s = int(args.timeout_s)
    jobs: list[dict[str, Any]] = []
    total_cap_usd = 0.0
    with tempfile.TemporaryDirectory() as tmpdir:
        for spec_in in raw_specs:
            job_id = str(spec_in["id"])
            gpu_key = str(spec_in.get("gpu", args.gpu))
            region = str(spec_in.get("region", args.region))
            job_timeout = int(spec_in.get("timeout_s", timeout_s))
            gpu_info = GPU_SPECS[gpu_key]
            if region not in gpu_info["regions"]:
                raise SystemExit(f"GPU '{gpu_key}' is available in {gpu_info['regions']}, not '{region}'")
            image_uri = f"{region}-docker.pkg.dev/{GCP_PROJECT}/gu/gu-base@{IMAGE_DIGEST}"
            total_cap_usd += gpu_info["spot_rate_usd_hr"] * (job_timeout / 3600.0)

            cmd, cmd_args = _build_bench_job_cmd(
                bundle_name=bundle_name,
                job_id=job_id,
                script=str(spec_in["script"]),
                script_args=[str(x) for x in spec_in.get("args", [])],
                run_prefix=run_prefix,
            )
            spec = _build_vertex_job_spec(
                gpu_info=gpu_info,
                image_uri=image_uri,
                cmd=cmd,
                cmd_args=cmd_args,
                timeout_s=job_timeout,
            )
            safe_id = job_id.replace("_", "-")
            display_name = f"opencft-bench-{safe_id}-{stamp}"[:63]
            gcs_dir = f"gs://{GCS_BUCKET}/{run_prefix}/{job_id}"
            if dry_run:
                job_name = f"dryrun/{region}/{display_name}"
                print(f"  [dry-run] {job_id} ({gpu_key.upper()}) -> {gcs_dir}", flush=True)
            else:
                spec_path = Path(tmpdir) / f"{job_id}.spec.json"
                spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
                job_name = _run_gcloud(
                    [
                        "ai", "custom-jobs", "create",
                        f"--project={GCP_PROJECT}",
                        f"--region={region}",
                        f"--display-name={display_name}",
                        "--labels=venue=opencft,project=opencft,kind=bench",
                        f"--config={spec_path}",
                        "--format=value(name)",
                    ],
                    timeout_s=180,
                )
                print(f"  [launched] {job_id} ({gpu_key.upper()}) -> {job_name}", flush=True)
            job_entry: dict[str, Any] = {
                "id": job_id,
                "label": str(spec_in.get("label", job_id)),
                "script": str(spec_in["script"]),
                "args": [str(x) for x in spec_in.get("args", [])],
                "job_name": job_name,
                "region": region,
                "gpu": gpu_key,
                "spot_rate_usd_hr": gpu_info["spot_rate_usd_hr"],
                "gcs_dir": gcs_dir,
                "submitted_at": time.time(),
            }
            if dry_run:
                job_entry["spec"] = spec
            jobs.append(job_entry)

    mode_tag = "[dry-run]" if dry_run else "[run-bench]"
    print(f"{mode_tag} Submitted {len(jobs)} parallel GPU benchmark jobs | worst-case cap=${total_cap_usd:.2f} USD", flush=True)
    manifest: dict[str, Any] = {
        "mode": "bench",
        "dry_run": dry_run,
        "run_id": run_id,
        "project": GCP_PROJECT,
        "bucket": GCS_BUCKET,
        "bundle_uri": gcs_bundle_uri,
        "run_prefix": run_prefix,
        "created_at": time.time(),
        "jobs": jobs,
    }
    if getattr(args, "manifest", None):
        manifest_path = Path(args.manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\n[manifest] Wrote {manifest_path}", flush=True)
    return manifest


def check_status(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    mode = manifest.get("mode", "sim")
    is_pytest = mode == "pytest"
    is_bench = mode == "bench"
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
        if is_pytest:
            try:
                sm_raw = _run_gcloud(
                    ["storage", "cat", f"{job['gcs_dir']}/summary.json", f"--project={GCP_PROJECT}"],
                    timeout_s=60,
                )
                sm = json.loads(sm_raw)
                print(
                    f"    pytest: rc={sm.get('returncode')} passed={sm.get('passed', 0)}/{sm.get('tests', 0)} "
                    f"failed={sm.get('failures', 0)} errors={sm.get('errors', 0)} "
                    f"skipped={sm.get('skipped', 0)} wall={sm.get('wall_s', 0.0):.1f}s",
                    flush=True,
                )
                total_est_usd += float(job["spot_rate_usd_hr"]) * (float(sm.get("wall_s", 0.0)) / 3600.0)
            except Exception:
                pass
        elif is_bench:
            try:
                sm_raw = _run_gcloud(
                    ["storage", "cat", f"{job['gcs_dir']}/summary.json", f"--project={GCP_PROJECT}"],
                    timeout_s=60,
                )
                sm = json.loads(sm_raw)
                print(
                    f"    bench: rc={sm.get('returncode')} wall={sm.get('wall_s', 0.0):.1f}s "
                    f"files={sm.get('files', [])}",
                    flush=True,
                )
                total_est_usd += float(job["spot_rate_usd_hr"]) * (float(sm.get("wall_s", 0.0)) / 3600.0)
            except Exception:
                try:
                    log_raw = _run_gcloud(
                        ["storage", "cat", f"{job['gcs_dir']}/run.log", f"--project={GCP_PROJECT}"],
                        timeout_s=60,
                    )
                    lines = [ln.strip() for ln in log_raw.splitlines() if ln.strip()]
                    if lines:
                        print(f"    live: {lines[-1]}", flush=True)
                except Exception:
                    pass
        else:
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
    mode = manifest.get("mode", "sim")
    if mode == "bench":
        for job in manifest["jobs"]:
            dst = out_root / job["id"]
            dst.mkdir(parents=True, exist_ok=True)
            try:
                _run_gcloud(
                    ["storage", "cp", "-r", f"{job['gcs_dir']}/*", str(dst), f"--project={GCP_PROJECT}"],
                    timeout_s=180,
                )
            except Exception:
                pass
            print(f"  [fetched] {job['id']} -> {dst}", flush=True)
        return
    fnames = (
        ("junit.xml", "summary.json", "pytest.log")
        if mode == "pytest"
        else ("status.json", "telemetry.jsonl", "latest_snapshot.json", "latest_frame.json")
    )
    for job in manifest["jobs"]:
        dst = out_root / job["id"]
        dst.mkdir(parents=True, exist_ok=True)
        for fname in fnames:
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Isolated Vertex AI parallel-GPU launcher for open-cft")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("submit", help="Package code and submit parallel GPU jobs")
    p_sub.add_argument("--gpu", choices=("a100", "h100"), default="a100")
    p_sub.add_argument("--region", default="us-central1")
    p_sub.add_argument("--cases", default="all", help="'all' or comma-separated case IDs")
    p_sub.add_argument("--timeout-s", type=int, default=3600)
    p_sub.add_argument("--manifest", default=None, help="Output manifest JSON path (required unless --dry-run)")
    p_sub.add_argument("--dry-run", action="store_true", help="Build job specs offline without invoking gcloud")

    p_tst = sub.add_parser("test-gpu", help="Launch N parallel GPU pytest shards and upload JUnit + summary JSON to GCS")
    p_tst.add_argument("--gpu", choices=("a100", "h100"), default="a100")
    p_tst.add_argument("--region", default="us-central1")
    p_tst.add_argument("--shards", type=int, default=4, help="Number of parallel deterministic pytest shards")
    p_tst.add_argument("--tests-dir", default="modern/tests/pic2d", help="Directory containing pytest modules to shard")
    p_tst.add_argument("--pytest-args", default="", help="Optional extra arguments passed to pytest")
    p_tst.add_argument("--run-id", default="", help="Optional run identifier under gs://<bucket>/pytest-runs/<run_id>/")
    p_tst.add_argument("--timeout-s", type=int, default=1800)
    p_tst.add_argument("--manifest", default=None, help="Output manifest JSON path (required unless --dry-run)")
    p_tst.add_argument("--dry-run", action="store_true", help="Build shard specs offline without invoking gcloud")

    p_bn = sub.add_parser("run-bench", help="Launch parallel arbitrary GPU benchmark scripts on A100/H100")
    p_bn.add_argument("--gpu", choices=tuple(GPU_SPECS.keys()), default="h100")
    p_bn.add_argument("--region", default="us-central1")
    p_bn.add_argument("--jobs-json", default=None, help="JSON file with list of {id, script, args, gpu?, timeout_s?}")
    p_bn.add_argument("--job", action="append", default=[], help="Repeatable 'id::script [args...]' ({out_dir} expands to /tmp/bench_out)")
    p_bn.add_argument("--run-id", default="", help="Optional run identifier under gs://<bucket>/bench-runs/<run_id>/")
    p_bn.add_argument("--timeout-s", type=int, default=3600)
    p_bn.add_argument("--manifest", default=None, help="Output manifest JSON path (required unless --dry-run)")
    p_bn.add_argument("--dry-run", action="store_true", help="Build job specs offline without invoking gcloud")

    p_st = sub.add_parser("status", help="Inspect Vertex AI job states and live GCS progress")
    p_st.add_argument("--manifest", required=True)

    p_ft = sub.add_parser("fetch", help="Download status/telemetry/latest_frame (or junit/summary) from GCS")
    p_ft.add_argument("--manifest", required=True)
    p_ft.add_argument("--out-dir", required=True)

    p_cn = sub.add_parser("cancel", help="Cancel all jobs in a manifest")
    p_cn.add_argument("--manifest", required=True)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.cmd == "submit":
        if not args.dry_run and not args.manifest:
            parser.error("submit requires --manifest unless --dry-run is set")
        submit_sweep(args)
    elif args.cmd == "test-gpu":
        if not args.dry_run and not args.manifest:
            parser.error("test-gpu requires --manifest unless --dry-run is set")
        submit_test_gpu(args)
    elif args.cmd == "run-bench":
        if not args.dry_run and not args.manifest:
            parser.error("run-bench requires --manifest unless --dry-run is set")
        submit_bench(args)
    elif args.cmd == "status":
        check_status(args)
    elif args.cmd == "fetch":
        fetch_results(args)
    elif args.cmd == "cancel":
        cancel_jobs(args)


if __name__ == "__main__":
    main()
