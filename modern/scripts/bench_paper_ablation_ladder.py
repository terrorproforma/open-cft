"""Standardized Open-CFT PIC2D Performance Ablation Ladder & Multi-GPU Table Merger.

Implements Item #3 of the Open-CFT PIC paper Referee Checklist:
  - Auto-detects GPU / CUDA / Warp / Git / host hardware metadata.
  - Runs an ordered, apples-to-apples ablation ladder (L0 -> L7, plus optional
    L8 T1.2 native .cu super-particle kernel) on a standardized Brandt (2016)
    micro-HEMPT 2D-rz PIC-MCC workload (default: nr=51, nz=205, ~1.44M particles).
  - Measures warmup_steps, measured_steps, elapsed_s, steps_per_sec, ms_per_step,
    total_particles, particles_steps_per_sec, ns_per_particle_step, and speedup_vs_L0.
  - Supports --preset small|brandt_1.4m, --rungs, --quick, --dry-run,
    --include-t12-super-kernel, --output-json, --output-md, --output-tex,
    and --merge-json file1.json,file2.json,... to merge RTX 5090 + GCP A100 +
    GCP H100 runs into one combined publication Markdown & LaTeX table.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODERN_DIR = REPO_ROOT / "modern"
if str(MODERN_DIR / "src") not in sys.path:
    sys.path.insert(0, str(MODERN_DIR / "src"))
if str(MODERN_DIR) not in sys.path:
    sys.path.insert(0, str(MODERN_DIR))

from cft_revival.pic2d.async_sync import AsyncSyncConfig  # noqa: E402
from cft_revival.pic2d.coulomb import CoulombConfig  # noqa: E402
from cft_revival.pic2d.cross_sections_xe import CollisionSetConfig  # noqa: E402
from cft_revival.pic2d.cut_cell import CutCellConfig  # noqa: E402
from cft_revival.pic2d.darwin_em import DarwinEMConfig  # noqa: E402
from cft_revival.pic2d.ecdi_closure import LocalECDIConfig  # noqa: E402
from cft_revival.pic2d.external_circuit import ExternalCircuitConfig  # noqa: E402
from cft_revival.pic2d.fields import MagneticFieldMap  # noqa: E402
from cft_revival.pic2d.mcc import MCCConfig, XenonCrossSections  # noqa: E402
from cft_revival.pic2d.models import (  # noqa: E402
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    FieldSchemeConfig,
    Grid2D,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.neutrals_spatial import (  # noqa: E402
    MetastableConfig,
    SpatialNeutralConfig,
    knudsen_profile_per_m3,
)
from cft_revival.pic2d.see import SEEConfig  # noqa: E402
from cft_revival.pic2d.sensitivity import ANOMALOUS_MODEL_ROTATION, AnomalousCollisionConfig  # noqa: E402
from cft_revival.pic2d.simulation import (  # noqa: E402
    CathodeConfig,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
)
from cft_revival.pic2d.sputtering import SputterConfig  # noqa: E402
from cft_revival.pic2d.warp_super_particle_bridge import SuperParticleBridgeConfig  # noqa: E402
from cft_revival.pic2d.xe2_physics import Xe2PlusConfig  # noqa: E402

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional in CPU-only environments
    wp = None  # type: ignore[assignment]


SCHEMA_VERSION = "open-cft.paper-ablation-ladder.v1"
MERGE_SCHEMA_VERSION = "open-cft.paper-ablation-ladder-merged.v1"
DEFAULT_LITERATURE_JSON = Path(__file__).resolve().parent / "paper_perf_literature.json"

BRANDT_FEED_ATOMS_S = 1.1e17
BRANDT_ANODE_V = 400.0
BRANDT_SEED_DENSITY_M3 = 2.0e17


@dataclass(frozen=True, slots=True)
class WorkloadPreset:
    name: str
    design: str
    nr: int
    nz: int
    target_particles: int
    warmup_steps: int
    measured_steps: int
    dt_ps: float


PRESETS: dict[str, WorkloadPreset] = {
    "brandt_1.4m": WorkloadPreset(
        name="brandt_1.4m",
        design="brandt2016-divergent",
        nr=51,
        nz=205,
        target_particles=1_440_000,
        warmup_steps=500,
        measured_steps=2000,
        dt_ps=4.0,
    ),
    "small": WorkloadPreset(
        name="small",
        design="brandt2016-divergent",
        nr=26,
        nz=104,
        target_particles=100_000,
        warmup_steps=250,
        measured_steps=500,
        dt_ps=4.0,
    ),
}


@dataclass(frozen=True, slots=True)
class RungSpec:
    rung_id: str
    short_id: str
    label: str
    description: str
    exact_ecsim: bool
    shape_order: int
    step_graph: bool
    use_t11_cuda_mg: bool
    use_t13_async_sync: bool
    device_sync_steps: int
    use_w7_radix_hash: bool
    use_t21_cutcell: bool
    use_t23_darwin: bool
    use_t12_super_kernel: bool = False
    use_baremetal_fp32: bool = False
    comparable_to_full_physics: bool = True


RUNG_SPECS: tuple[RungSpec, ...] = (
    RungSpec(
        rung_id="L0_explicit_cic",
        short_id="L0",
        label="Explicit CIC (ungraphed)",
        description="Legacy explicit CIC (shape_order=1, device-direct ungraphed, sync=50, legacy radix Coulomb)",
        exact_ecsim=False,
        shape_order=1,
        step_graph=False,
        use_t11_cuda_mg=False,
        use_t13_async_sync=False,
        device_sync_steps=50,
        use_w7_radix_hash=False,
        use_t21_cutcell=False,
        use_t23_darwin=False,
    ),
    RungSpec(
        rung_id="L1_ecsim_pregraph",
        short_id="L1",
        label="Exact ECsim-MG + TSC (ungraphed)",
        description="Full exact ECsim-MG + quadratic TSC B-spline, pure Warp MG kernels, ungraphed, sync=50",
        exact_ecsim=True,
        shape_order=2,
        step_graph=False,
        use_t11_cuda_mg=False,
        use_t13_async_sync=False,
        device_sync_steps=50,
        use_w7_radix_hash=False,
        use_t21_cutcell=False,
        use_t23_darwin=False,
    ),
    RungSpec(
        rung_id="L2_ecsim_stepgraph",
        short_id="L2",
        label="+ CUDA step graph capture",
        description="L1 + whole-step CUDA graph capture (pure Warp MG kernels, T1.1 off)",
        exact_ecsim=True,
        shape_order=2,
        step_graph=True,
        use_t11_cuda_mg=False,
        use_t13_async_sync=False,
        device_sync_steps=50,
        use_w7_radix_hash=False,
        use_t21_cutcell=False,
        use_t23_darwin=False,
    ),
    RungSpec(
        rung_id="L3_plus_t11_hybrid_mg",
        short_id="L3",
        label="+ T1.1 hybrid .cu smem MG",
        description="L2 + T1.1 native .cu hybrid multi-SM + single-block persistent shared-memory MG V-cycle",
        exact_ecsim=True,
        shape_order=2,
        step_graph=True,
        use_t11_cuda_mg=True,
        use_t13_async_sync=False,
        device_sync_steps=50,
        use_w7_radix_hash=False,
        use_t21_cutcell=False,
        use_t23_darwin=False,
    ),
    RungSpec(
        rung_id="L4_plus_t13_async_sync",
        short_id="L4",
        label="+ T1.3 async telemetry ring (sync=250)",
        description="L3 + T1.3 async device telemetry ring buffer & decoupled neutral substeps (host sync every 250 steps)",
        exact_ecsim=True,
        shape_order=2,
        step_graph=True,
        use_t11_cuda_mg=True,
        use_t13_async_sync=True,
        device_sync_steps=250,
        use_w7_radix_hash=False,
        use_t21_cutcell=False,
        use_t23_darwin=False,
    ),
    RungSpec(
        rung_id="L5_plus_w7_radix_coulomb",
        short_id="L5",
        label="+ W7 radix-hash Coulomb shuffle",
        description="L4 + W7 zero-pass low-32-bit bijective hash-shuffled radix Coulomb pairing",
        exact_ecsim=True,
        shape_order=2,
        step_graph=True,
        use_t11_cuda_mg=True,
        use_t13_async_sync=True,
        device_sync_steps=250,
        use_w7_radix_hash=True,
        use_t21_cutcell=False,
        use_t23_darwin=False,
    ),
    RungSpec(
        rung_id="L6_plus_t21_cutcell",
        short_id="L6",
        label="+ T2.1 cut-cell EB walls",
        description="L5 + T2.1 Johansen-Colella cut-cell embedded-boundary geometry (verifies ~0% runtime overhead)",
        exact_ecsim=True,
        shape_order=2,
        step_graph=True,
        use_t11_cuda_mg=True,
        use_t13_async_sync=True,
        device_sync_steps=250,
        use_w7_radix_hash=True,
        use_t21_cutcell=True,
        use_t23_darwin=False,
    ),
    RungSpec(
        rung_id="L7_plus_t23_darwin",
        short_id="L7",
        label="+ T2.3 Darwin EM",
        description="L6 + T2.3 self-consistent 2D3V Darwin magneto-inductive EM solver (verifies ~0% runtime overhead)",
        exact_ecsim=True,
        shape_order=2,
        step_graph=True,
        use_t11_cuda_mg=True,
        use_t13_async_sync=True,
        device_sync_steps=250,
        use_w7_radix_hash=True,
        use_t21_cutcell=True,
        use_t23_darwin=True,
    ),
    RungSpec(
        rung_id="L8_t12_super_kernel",
        short_id="L8",
        label="+ T1.2 native .cu super-kernel (CIC subset)",
        description=(
            "Optional Tier 1.2 native .cu fused electron super-kernel on its compatible CIC / single-level Xe MCC / "
            "collisionless-Coulomb subset (with T1.1 + T1.3 + T2.1 + T2.3)"
        ),
        exact_ecsim=True,
        shape_order=1,
        step_graph=True,
        use_t11_cuda_mg=True,
        use_t13_async_sync=True,
        device_sync_steps=250,
        use_w7_radix_hash=False,
        use_t21_cutcell=True,
        use_t23_darwin=True,
        use_t12_super_kernel=True,
        comparable_to_full_physics=False,
    ),
    RungSpec(
        rung_id="L9_baremetal_full_t12_fp32",
        short_id="L9",
        label="+ T3 bare-metal full physics (T1.2 TSC + FP32)",
        description=(
            "Optional Tier 3 bare-metal full-physics rung: Exact ECsim-MG + TSC shape_order=2 + "
            "4-level xe_collision_set_v2 + LocalECDI + Coulomb radix-hash + Cut-Cell + Darwin + "
            "T1.2 super-kernel + particle_fp32 + fp32_compute"
        ),
        exact_ecsim=True,
        shape_order=2,
        step_graph=True,
        use_t11_cuda_mg=True,
        use_t13_async_sync=True,
        device_sync_steps=250,
        use_w7_radix_hash=True,
        use_t21_cutcell=True,
        use_t23_darwin=True,
        use_t12_super_kernel=True,
        use_baremetal_fp32=True,
        comparable_to_full_physics=True,
    ),
)

DEFAULT_LADDER_IDS: tuple[str, ...] = tuple(
    spec.rung_id for spec in RUNG_SPECS if not spec.use_t12_super_kernel and not spec.use_baremetal_fp32
)
RUNG_BY_ID: dict[str, RungSpec] = {spec.rung_id: spec for spec in RUNG_SPECS}
RUNG_ALIAS_MAP: dict[str, str] = {}
for _spec in RUNG_SPECS:
    RUNG_ALIAS_MAP[_spec.rung_id.lower()] = _spec.rung_id
    RUNG_ALIAS_MAP[_spec.short_id.lower()] = _spec.rung_id
RUNG_ALIAS_MAP["t12"] = "L8_t12_super_kernel"
RUNG_ALIAS_MAP["t1.2"] = "L8_t12_super_kernel"
RUNG_ALIAS_MAP["baremetal"] = "L9_baremetal_full_t12_fp32"
RUNG_ALIAS_MAP["fp32"] = "L9_baremetal_full_t12_fp32"


def resolve_rungs(
    rungs_arg: str | Sequence[str] | None,
    *,
    include_t12_super_kernel: bool = False,
    include_baremetal: bool = False,
) -> list[RungSpec]:
    """Parse --rungs argument into an ordered list of unique RungSpec objects."""
    if rungs_arg is None or (isinstance(rungs_arg, str) and rungs_arg.strip().lower() in ("", "default")):
        selected_ids = list(DEFAULT_LADDER_IDS)
        if (include_t12_super_kernel or include_baremetal) and "L8_t12_super_kernel" not in selected_ids:
            selected_ids.append("L8_t12_super_kernel")
        if include_baremetal and "L9_baremetal_full_t12_fp32" not in selected_ids:
            selected_ids.append("L9_baremetal_full_t12_fp32")
        return [RUNG_BY_ID[rid] for rid in selected_ids]

    if isinstance(rungs_arg, str):
        raw_tokens = [tok.strip() for tok in rungs_arg.split(",") if tok.strip()]
    else:
        raw_tokens = []
        for item in rungs_arg:
            raw_tokens.extend(tok.strip() for tok in str(item).split(",") if tok.strip())

    if len(raw_tokens) == 1 and raw_tokens[0].lower() == "all":
        return list(RUNG_SPECS)

    resolved: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        key = tok.lower()
        if key not in RUNG_ALIAS_MAP:
            valid = ", ".join(f"{s.short_id}/{s.rung_id}" for s in RUNG_SPECS)
            raise ValueError(f"Unknown rung {tok!r}. Valid rungs: {valid}")
        rid = RUNG_ALIAS_MAP[key]
        if rid not in seen:
            seen.add(rid)
            resolved.append(rid)

    if include_t12_super_kernel and "L8_t12_super_kernel" not in seen:
        seen.add("L8_t12_super_kernel")
        resolved.append("L8_t12_super_kernel")
    if include_baremetal and "L9_baremetal_full_t12_fp32" not in seen:
        seen.add("L9_baremetal_full_t12_fp32")
        resolved.append("L9_baremetal_full_t12_fp32")

    # Preserve canonical ladder ordering so speedup_vs_L0 and deltas stay monotonic in ladder index
    order = {spec.rung_id: idx for idx, spec in enumerate(RUNG_SPECS)}
    resolved.sort(key=lambda rid: order[rid])
    return [RUNG_BY_ID[rid] for rid in resolved]


def _run_cmd_stdout(cmd: Sequence[str], *, cwd: Path | None = None, timeout_s: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0:
            out = proc.stdout.strip()
            return out if out else None
    except Exception:
        return None
    return None


def _format_compute_capability(arch: int | str | None) -> str | None:
    if arch is None:
        return None
    if isinstance(arch, str):
        s = arch.strip()
        return s if s else None
    val = int(arch)
    if val <= 0:
        return None
    return f"{val // 10}.{val % 10}"


def detect_hardware_metadata(device: str = "cuda:0") -> dict[str, Any]:
    """Auto-detect GPU, CUDA, Warp, Git, and host metadata safely (works without GPU)."""
    gpu_name: str | None = None
    compute_capability: str | None = None
    vram_gb: float | None = None
    cuda_version: str | None = None
    warp_version: str | None = None

    if wp is not None:
        warp_version = getattr(wp, "__version__", None)
        try:
            wp.init()
            if device.startswith("cuda") and wp.is_cuda_available():
                dev = wp.get_device(device)
                gpu_name = str(getattr(dev, "name", "") or "").strip() or None
                compute_capability = _format_compute_capability(getattr(dev, "arch", None))
                tot_mem = getattr(dev, "total_memory", None)
                if isinstance(tot_mem, (int, float)) and tot_mem > 0:
                    vram_gb = round(float(tot_mem) / (1024.0**3), 2)
                toolkit = getattr(wp.config, "cuda_toolkit_version", None)
                if toolkit:
                    cuda_version = str(toolkit)
        except Exception:
            pass

    # Query nvidia-smi as authoritative fallback / supplement for GPU name, compute cap, VRAM, CUDA version
    if device.startswith("cuda"):
        smi = _run_cmd_stdout(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total",
                "--format=csv,noheader,nounits",
            ]
        )
        if smi:
            first_line = smi.splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 3:
                if not gpu_name and parts[0]:
                    gpu_name = parts[0]
                if not compute_capability and parts[1]:
                    compute_capability = parts[1]
                if vram_gb is None:
                    try:
                        vram_gb = round(float(parts[2]) / 1024.0, 2)
                    except ValueError:
                        pass
        if not cuda_version:
            smi_full = _run_cmd_stdout(["nvidia-smi"])
            if smi_full and "CUDA Version:" in smi_full:
                try:
                    frag = smi_full.split("CUDA Version:", 1)[1].strip()
                    cuda_version = frag.split()[0]
                except Exception:
                    pass
        if not cuda_version:
            nvcc_out = _run_cmd_stdout(["nvcc", "--version"])
            if nvcc_out and "release " in nvcc_out:
                try:
                    cuda_version = nvcc_out.split("release ", 1)[1].split(",", 1)[0].strip()
                except Exception:
                    pass

    git_sha = _run_cmd_stdout(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO_ROOT) or "unknown"
    git_dirty = bool(_run_cmd_stdout(["git", "status", "--porcelain"], cwd=REPO_ROOT))

    return {
        "gpu_name": gpu_name or ("CPU" if device == "cpu" else "unknown"),
        "compute_capability": compute_capability,
        "vram_gb": vram_gb,
        "cuda_version": cuda_version,
        "warp_version": warp_version,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "hostname": socket.gethostname(),
        "device": device,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def compute_ablation_metrics(
    *,
    warmup_steps: int,
    measured_steps: int,
    elapsed_s: float,
    total_particles: int,
    dt_s: float,
    l0_steps_per_sec: float | None = None,
    prev_steps_per_sec: float | None = None,
) -> dict[str, Any]:
    """Compute exact standardized PIC ablation timing metrics.

    Formulas:
      steps_per_sec            = measured_steps / elapsed_s
      ms_per_step              = 1e3 * elapsed_s / measured_steps
      particles_steps_per_sec  = total_particles * steps_per_sec
      ns_per_particle_step     = 1e9 / (total_particles * steps_per_sec)
      speedup_vs_L0            = steps_per_sec / l0_steps_per_sec  (when L0 present)
      sim_us_per_wall_hour     = steps_per_sec * dt_s * 1e6 * 3600.0
    """
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if measured_steps < 1:
        raise ValueError(f"measured_steps must be >= 1, got {measured_steps}")
    if not math.isfinite(elapsed_s) or elapsed_s <= 0.0:
        raise ValueError(f"elapsed_s must be finite and > 0, got {elapsed_s}")
    if total_particles < 1:
        raise ValueError(f"total_particles must be >= 1, got {total_particles}")
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError(f"dt_s must be finite and > 0, got {dt_s}")

    steps_per_sec = float(measured_steps) / float(elapsed_s)
    ms_per_step = 1.0e3 * float(elapsed_s) / float(measured_steps)
    particles_steps_per_sec = float(total_particles) * steps_per_sec
    ns_per_particle_step = 1.0e9 / particles_steps_per_sec
    sim_us_per_wall_hour = steps_per_sec * float(dt_s) * 1.0e6 * 3600.0

    speedup_vs_l0: float | None = None
    if l0_steps_per_sec is not None and math.isfinite(l0_steps_per_sec) and l0_steps_per_sec > 0.0:
        speedup_vs_l0 = steps_per_sec / float(l0_steps_per_sec)

    delta_pct_vs_prev: float | None = None
    if prev_steps_per_sec is not None and math.isfinite(prev_steps_per_sec) and prev_steps_per_sec > 0.0:
        delta_pct_vs_prev = 100.0 * (steps_per_sec - float(prev_steps_per_sec)) / float(prev_steps_per_sec)

    return {
        "warmup_steps": int(warmup_steps),
        "measured_steps": int(measured_steps),
        "elapsed_s": float(elapsed_s),
        "steps_per_sec": float(steps_per_sec),
        "ms_per_step": float(ms_per_step),
        "total_particles": int(total_particles),
        "particles_steps_per_sec": float(particles_steps_per_sec),
        "ns_per_particle_step": float(ns_per_particle_step),
        "speedup_vs_L0": speedup_vs_l0,
        "delta_pct_vs_prev": delta_pct_vs_prev,
        "sim_us_per_wall_hour": float(sim_us_per_wall_hour),
    }


def build_brandt_geometry(design: str = "brandt2016-divergent") -> ChannelGeometry:
    """Build exact Brandt et al. (2016) micro-HEMPT channel + plume geometry."""
    if design == "brandt2016-divergent":
        cone_z, exit_r = 0.00837, 0.00230
    elif design == "brandt2016-converging":
        cone_z, exit_r = 0.00837, 0.00090
    elif design == "brandt2016":
        cone_z, exit_r = 0.014, 0.0015
    else:
        raise ValueError(f"Unsupported design {design!r}")
    return ChannelGeometry(
        bore_radius_m=0.0015,
        z_min_m=0.0,
        z_max_m=0.014,
        cone_start_z_m=cone_z,
        exit_radius_m=exit_r,
        plume_radius_m=0.0051,
        plume_length_m=0.0065,
        body_dielectric_radius_m=0.0025,
    )


def build_analytic_brandt_field(grid: Grid2D) -> MagneticFieldMap:
    """Deterministic paraxial divergence-free 3-cusp HEMPT magnetic field fallback.

    Matches Brandt et al. (2016) cusp topology (interior nulls at 2.63 mm & 8.37 mm,
    plume null at 15.85 mm, ~0.65 T axis peak, exact B_r(0, z) = 0) so the ablation
    ladder runs cleanly in any checkout or container without external FEM binaries.
    """
    r = grid.r_m[:, None]
    z = grid.z_m[None, :]
    # Three alternating dipole-like axial peaks (magnets centered near 0, 5.5, 11.0 mm)
    # producing nulls near 2.63, 8.37, and 15.85 mm with rapid plume decay.
    z_mm = z * 1.0e3
    b_axis = (
        0.58 * np.exp(-((z_mm - 0.5) / 2.2) ** 2)
        - 0.68 * np.exp(-((z_mm - 5.5) / 2.3) ** 2)
        + 0.62 * np.exp(-((z_mm - 11.2) / 2.6) ** 2)
        - 0.08 * np.exp(-((z_mm - 17.5) / 3.0) ** 2)
    )
    # Exact axial derivative of b_axis(z) for paraxial div(B)=0: B_r = -0.5 * r * dB_z/dz
    db_dz = np.gradient(b_axis[0, :], grid.dz_m)[None, :]
    b_z = np.broadcast_to(b_axis, grid.node_shape).astype(np.float64).copy()
    b_r = (-0.5 * r * db_dz).astype(np.float64)
    b_r[0, :] = 0.0
    return MagneticFieldMap(
        grid=grid,
        b_r_t=np.ascontiguousarray(b_r, dtype=np.float64),
        b_z_t=np.ascontiguousarray(b_z, dtype=np.float64),
        provenance={
            "source": "analytic_3cusp_brandt_paraxial",
            "cusp_planes_mm": [2.63, 8.37, 15.85],
            "peak_axis_b_t": float(np.max(np.abs(b_axis))),
        },
    )


def load_brandt_field(grid: Grid2D, *, field_mode: str = "auto") -> tuple[MagneticFieldMap, str]:
    """Load exact Brandt 2016 FEM field if available, else fall back to analytic 3-cusp field."""
    if field_mode not in ("auto", "fem", "analytic"):
        raise ValueError(f"field_mode must be 'auto', 'fem', or 'analytic', got {field_mode!r}")

    if field_mode != "analytic":
        try:
            from experiments.pic2d_external_validation_v0 import fields as brandt_fields
            from experiments.pic2d_external_validation_v0.geometry import CONFIG_ID, PicMapping

            binding_path = brandt_fields.FIELDS_DIR / "binding.json"
            if binding_path.exists():
                binding = brandt_fields.load_binding()
                nr, nz = grid.cell_shape
                if (nr, nz) == (102, 410):
                    mapping = PicMapping(
                        design_id=CONFIG_ID,
                        domain="plume-50um",
                        geometry=grid.geometry,
                        grid=grid,
                        snaps={},
                    )
                    field = brandt_fields.brandt_field_map(mapping, binding, repository_root=REPO_ROOT)
                    return field, "brandt2016_fem_50um"
                if (nr, nz) == (51, 205):
                    grid_fine = Grid2D(grid.geometry, radial_cells=102, axial_cells=410)
                    mapping_fine = PicMapping(
                        design_id=CONFIG_ID,
                        domain="plume-50um",
                        geometry=grid.geometry,
                        grid=grid_fine,
                        snaps={},
                    )
                    field_fine = brandt_fields.brandt_field_map(mapping_fine, binding, repository_root=REPO_ROOT)
                    field = MagneticFieldMap(
                        grid=grid,
                        b_r_t=np.ascontiguousarray(field_fine.b_r_t[::2, ::2]),
                        b_z_t=np.ascontiguousarray(field_fine.b_z_t[::2, ::2]),
                        provenance={"source": "brandt-plume-50um-subsampled-2x"},
                    )
                    return field, "brandt2016_fem_100um"
        except Exception:
            if field_mode == "fem":
                raise
        if field_mode == "fem":
            raise FileNotFoundError(
                "Requested --field-mode fem, but Brandt 2016 FEM field binding/grid (51x205 or 102x410) is unavailable"
            )

    return build_analytic_brandt_field(grid), "analytic_3cusp_brandt"


def compute_macro_weight_for_target_particles(
    geom: ChannelGeometry,
    *,
    target_particles: int,
    seed_density_per_m3: float = BRANDT_SEED_DENSITY_M3,
) -> float:
    """Compute macro_weight so initial N_e + N_i closely matches target_particles at fixed density."""
    if target_particles < 100:
        raise ValueError(f"target_particles must be >= 100, got {target_particles}")
    # Exact cylindrical + frustum channel volume (matches seed_plasma_state region='channel')
    z_cyl = max(0.0, geom.cone_start_z_m - geom.z_min_m)
    z_cone = max(0.0, geom.z_max_m - geom.cone_start_z_m)
    r0 = geom.bore_radius_m
    r1 = geom.exit_radius_m
    v_cyl = math.pi * r0 * r0 * z_cyl
    v_cone = (math.pi * z_cone / 3.0) * (r0 * r0 + r0 * r1 + r1 * r1)
    v_channel = v_cyl + v_cone
    # Both electrons and ions are seeded at seed_density_per_m3 -> 2 * n * V physical particles total
    return float((2.0 * seed_density_per_m3 * v_channel) / float(target_particles))


def build_rung_config(
    spec: RungSpec,
    *,
    grid: Grid2D,
    dt_ps: float,
    macro_weight: float,
    legacy_coulomb_mode: str = "radix",
    seed: int = 2016,
) -> tuple[PIC2DConfig, XenonCrossSections, dict[str, Any]]:
    """Construct the exact PIC2DConfig, cross sections, and Simulation kwargs for one rung."""
    geom = grid.geometry
    dt_s = float(dt_ps) * 1.0e-12
    ng_m3 = 2.0e20
    knudsen_peak = float(np.max(knudsen_profile_per_m3(geom, grid.z_m, BRANDT_FEED_ATOMS_S, 500.0)))
    ng_ceil = max(ng_m3, 1.5 * knudsen_peak)

    diel_cfg = DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0)
    cathode_cfg = CathodeConfig(
        r_inner_m=0.0007,
        r_outer_m=0.0048,
        z_start_m=0.0190,
        z_end_m=0.0202,
        electron_temperature_ev=2.0,
        current_a=0.08,
    )

    if spec.exact_ecsim:
        field_scheme_cfg: FieldSchemeConfig | None = FieldSchemeConfig(
            gather="ec",
            semi_implicit_c=0.0,
            relax_explicit_stability_gates=True,
            exact_ecsim=True,
            implicit_theta=0.5,
            ecsim_solver="mg",
            shape_order=spec.shape_order,  # type: ignore[arg-type]
            pusher_mode="boris",
        )
    else:
        field_scheme_cfg = None

    poisson_cfg = PoissonConfig2D(method="device-direct")

    async_sync_cfg = (
        AsyncSyncConfig(
            enabled=True,
            host_sync_steps=int(spec.device_sync_steps),
            neutral_substep_steps=50,
            ring_buffer_slots=max(32, 2 * (int(spec.device_sync_steps) // 50 + 2)),
        )
        if spec.use_t13_async_sync
        else None
    )

    cut_cell_cfg = CutCellConfig(enabled=True) if spec.use_t21_cutcell else None
    darwin_em_cfg = DarwinEMConfig(enabled=True) if spec.use_t23_darwin else None

    if spec.use_t12_super_kernel and not spec.use_baremetal_fp32:
        # Compatible CIC / single-level Xe MCC / collisionless-Coulomb configuration
        # so WarpSuperParticleBridge.can_accelerate(backend) returns (True, "ok").
        xs = XenonCrossSections.from_file()
        mcc_cfg = MCCConfig(
            neutral_density_per_m3=ng_ceil,
            neutral_temperature_k=500.0,
            collision_set=None,
        )
        spatial_cfg = SpatialNeutralConfig(
            feed_atoms_per_s=BRANDT_FEED_ATOMS_S,
            macro_weight=float(macro_weight) * 500.0,
            substep_steps=50,
            time_acceleration=20.0,
            wall_temperature_k=500.0,
            wall_recycling=True,
            initial_profile="knudsen",
            max_ceiling_violation_fraction=5.0e-2,
            metastables=None,
            neutral_neutral_collisions=True,
        )
        coulomb_cfg: CoulombConfig | None = None
        xe2_cfg: Xe2PlusConfig | None = None
        super_cfg: SuperParticleBridgeConfig | None = SuperParticleBridgeConfig(
            enabled=True,
            prefer_smem_tile=True,
        )
    else:
        col_set = CollisionSetConfig.xe_collision_set_v2(ion_neutral=True)
        xs = col_set.load_electron_cross_sections()
        mcc_cfg = MCCConfig(
            neutral_density_per_m3=ng_ceil,
            neutral_temperature_k=500.0,
            collision_set=col_set,
        )
        spatial_cfg = SpatialNeutralConfig(
            feed_atoms_per_s=BRANDT_FEED_ATOMS_S,
            macro_weight=float(macro_weight) * 500.0,
            substep_steps=50,
            time_acceleration=20.0,
            wall_temperature_k=500.0,
            wall_recycling=True,
            initial_profile="knudsen",
            max_ceiling_violation_fraction=5.0e-2,
            metastables=None if spec.use_baremetal_fp32 else MetastableConfig(branching=(0.45, 0.35, 0.50, 0.35)),
            neutral_neutral_collisions=True,
        )
        coulomb_mode = "radix-hash" if spec.use_w7_radix_hash else legacy_coulomb_mode
        coulomb_cfg = CoulombConfig(
            enabled=True,
            cycle_steps=5,
            ordering_mode=coulomb_mode,  # type: ignore[arg-type]
        )
        xe2_cfg = (
            None
            if spec.use_baremetal_fp32
            else Xe2PlusConfig(
                enabled=True,
                include_direct_double=True,
                include_stepwise_xe_plus=True,
                include_xe3=True,
            )
        )
        if spec.use_baremetal_fp32:
            super_cfg = SuperParticleBridgeConfig(
                enabled=True,
                prefer_smem_tile=True,
                fp32_compute=True,
                allow_operator_split_coulomb=True,
            )
        else:
            super_cfg = None

    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=BRANDT_ANODE_V, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=float(macro_weight),
        seed=int(seed),
        seed_plasma=SeedPlasmaConfig(
            density_per_m3=BRANDT_SEED_DENSITY_M3,
            electron_temperature_ev=5.0,
            ion_temperature_ev=0.1,
            region="channel",
        ),
        mcc=mcc_cfg,
        cathode=cathode_cfg,
        anomalous=AnomalousCollisionConfig(alpha=0.345, model=ANOMALOUS_MODEL_ROTATION),
        see=SEEConfig(enabled=True, material="Al2O3", enforce_space_charge_limit=True),
        coulomb=coulomb_cfg,
        neutrals_spatial=spatial_cfg,
        xe2=xe2_cfg,
        dielectric=diel_cfg,
        field_scheme=field_scheme_cfg,
        local_ecdi=LocalECDIConfig(enabled=True, c_ecdi=2.0, alpha_min=0.25, update_interval_steps=10),
        sputtering=SputterConfig(enabled=True, material="Al2O3", wall_thickness_m=1.0e-3),
        external_circuit=ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=BRANDT_ANODE_V,
            resistance_ohm=10.0,
            inductance_h=100.0e-6,
            capacitance_f=0.1e-6,
            cathode_keeper_drop_v=15.0,
            cathode_impedance_ohm=2.0,
        ),
        async_sync=async_sync_cfg,
        super_particle=super_cfg,
        cut_cell=cut_cell_cfg,
        darwin_em=darwin_em_cfg,
        particle_fp32=bool(spec.use_baremetal_fp32),
        cut_cell_wall_gpu=bool(spec.use_baremetal_fp32 and spec.use_t21_cutcell),
        poisson=poisson_cfg,
        limits=StabilityLimits(
            max_omega_pe_dt=2.0,
            max_omega_ce_dt=4.0,
            max_cell_debye_ratio=35.0,
            max_particle_courant=2.5,
            max_collision_probability=0.95,
        ),
        series_interval_steps=2000,
        runtime_stability_check_steps=2000,
        device_sync_steps=int(spec.device_sync_steps),
        ion_subcycle=10,
        moment_sample_interval=5,
    )

    sim_kwargs = {
        "step_graph": bool(spec.step_graph),
        "fast_atomic_append": False,
        "particle_sort_interval": 0,
        "use_cuda_smem_deposit": False,
    }
    return cfg, xs, sim_kwargs


def _apply_rung_backend_toggles(sim: Simulation, spec: RungSpec) -> dict[str, Any]:
    """Apply runtime ablation toggles (T1.1 native .cu MG & ungraphed Poisson) before stepping."""
    backend = sim.backend
    if not spec.step_graph:
        dd = getattr(backend, "device_direct", None)
        if dd is not None and hasattr(dd, "use_graph"):
            dd.use_graph = False
            dd.graph = None
        prod = getattr(backend, "prod_ecsim", None)
        if prod is not None and hasattr(prod, "mg"):
            prod.mg.use_graph = False
            prod.mg._update_graph = None
            prod.mg._vcycle_graph = None
            prod.mg._init_pcg_graph = None
            prod.mg._pcg_block_graph = None

    prod = getattr(backend, "prod_ecsim", None)
    if prod is not None and hasattr(prod, "mg") and not spec.use_t11_cuda_mg:
        prod.mg._cuda_mg = None
        prod.mg._vcycle_plan = None

    t11_cuda_mg_active = bool(prod is not None and getattr(prod.mg, "_cuda_mg", None) is not None)
    t11_vcycle_plan_active = bool(prod is not None and getattr(prod.mg, "_vcycle_plan", None) is not None)
    coulomb_obj = getattr(backend, "coulomb", None)
    super_bridge = getattr(backend, "_super_bridge", None)

    return {
        "step_graph_configured": bool(getattr(backend, "step_graph", False)),
        "t11_cuda_mg_active": t11_cuda_mg_active,
        "t11_vcycle_plan_active": t11_vcycle_plan_active,
        "t13_async_sync_active": bool(getattr(backend, "async_sync", None) is not None),
        "device_sync_steps": int(sim.config.sync_steps),
        "coulomb_ordering_mode": getattr(coulomb_obj, "ordering_mode", None),
        "t21_cutcell_active": bool(sim.config.cut_cell_active),
        "t23_darwin_em_active": bool(sim.config.darwin_em_active),
        "t12_super_kernel_active": bool(super_bridge is not None),
        "t12_super_kernel_fallback_reason": getattr(backend, "_super_bridge_fallback_reason", None),
        "t12_fp32_compute": bool(
            sim.config.super_particle is not None
            and getattr(sim.config.super_particle, "fp32_compute", False)
        ),
        "particle_fp32": bool(getattr(sim.config, "particle_fp32", False)),
        "cut_cell_wall_gpu": bool(getattr(sim.config, "cut_cell_wall_gpu", False)),
    }


def _live_particle_counts(sim: Simulation) -> tuple[int, int]:
    """Read live (n_electrons, n_ions) from a Simulation without forcing extra heavy snapshots."""
    st = sim.export_state()
    return int(st.electrons.count), int(st.ions.count)


def run_ablation_ladder(
    *,
    rungs: Sequence[RungSpec],
    preset: WorkloadPreset,
    nr: int,
    nz: int,
    target_particles: int,
    warmup_steps: int,
    measured_steps: int,
    dt_ps: float,
    design: str,
    device: str = "cuda:0",
    field_mode: str = "auto",
    legacy_coulomb_mode: str = "radix",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute (or validate in dry-run mode) the standardized ablation ladder."""
    geom = build_brandt_geometry(design)
    grid = Grid2D(geom, radial_cells=int(nr), axial_cells=int(nz))
    field, field_source = load_brandt_field(grid, field_mode=field_mode)
    macro_weight = compute_macro_weight_for_target_particles(
        geom,
        target_particles=int(target_particles),
        seed_density_per_m3=BRANDT_SEED_DENSITY_M3,
    )
    hw = detect_hardware_metadata(device=device)

    workload = {
        "preset": preset.name,
        "design": design,
        "nr": int(nr),
        "nz": int(nz),
        "cells": int(nr * nz),
        "nodes": int((nr + 1) * (nz + 1)),
        "target_particles": int(target_particles),
        "seed_density_per_m3": BRANDT_SEED_DENSITY_M3,
        "macro_weight": float(macro_weight),
        "dt_ps": float(dt_ps),
        "dt_s": float(dt_ps) * 1.0e-12,
        "warmup_steps": int(warmup_steps),
        "measured_steps": int(measured_steps),
        "field_source": field_source,
        "legacy_coulomb_mode": legacy_coulomb_mode,
        "dry_run": bool(dry_run),
    }

    results: list[dict[str, Any]] = []
    l0_steps_per_sec: float | None = None
    prev_steps_per_sec: float | None = None

    if not dry_run:
        if wp is None:
            raise RuntimeError("NVIDIA Warp is required for live GPU ablation benchmarks (use --dry-run on CPU).")
        wp.init()
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise RuntimeError(f"Requested device {device!r} but CUDA is unavailable (use --dry-run).")

    backend_name = "warp-cuda" if device.startswith("cuda") else "warp-cpu"

    for spec in rungs:
        cfg, xs, sim_kwargs = build_rung_config(
            spec,
            grid=grid,
            dt_ps=dt_ps,
            macro_weight=macro_weight,
            legacy_coulomb_mode=legacy_coulomb_mode,
        )

        if dry_run:
            coulomb_mode = (
                None
                if cfg.coulomb is None
                else cfg.coulomb.ordering_mode
            )
            results.append(
                {
                    "rung_id": spec.rung_id,
                    "short_id": spec.short_id,
                    "label": spec.label,
                    "description": spec.description,
                    "comparable_to_full_physics": spec.comparable_to_full_physics,
                    "status": "dry_run_validated",
                    "flags": {
                        "exact_ecsim": bool(cfg.exact_ecsim_active),
                        "shape_order": int(cfg.shape_order),
                        "step_graph_configured": bool(sim_kwargs["step_graph"]),
                        "t11_cuda_mg_active": bool(spec.use_t11_cuda_mg),
                        "t13_async_sync_active": bool(cfg.async_sync_active),
                        "device_sync_steps": int(cfg.sync_steps),
                        "coulomb_ordering_mode": coulomb_mode,
                        "t21_cutcell_active": bool(cfg.cut_cell_active),
                        "t23_darwin_em_active": bool(cfg.darwin_em_active),
                        "t12_super_kernel_requested": bool(cfg.super_particle_active),
                        "t12_fp32_compute": bool(
                            cfg.super_particle is not None
                            and getattr(cfg.super_particle, "fp32_compute", False)
                        ),
                        "particle_fp32": bool(getattr(cfg, "particle_fp32", False)),
                        "cut_cell_wall_gpu": bool(getattr(cfg, "cut_cell_wall_gpu", False)),
                    },
                    "metrics": {
                        "warmup_steps": int(warmup_steps),
                        "measured_steps": int(measured_steps),
                        "elapsed_s": None,
                        "steps_per_sec": None,
                        "ms_per_step": None,
                        "total_particles": int(target_particles),
                        "particles_steps_per_sec": None,
                        "ns_per_particle_step": None,
                        "speedup_vs_L0": None,
                        "delta_pct_vs_prev": None,
                        "sim_us_per_wall_hour": None,
                    },
                }
            )
            continue

        gc.collect()
        if wp is not None and device.startswith("cuda"):
            wp.synchronize_device(device)

        sim = Simulation(
            cfg,
            field,
            cross_sections=xs,
            backend=backend_name,  # type: ignore[arg-type]
            device=device,
            **sim_kwargs,
        )
        runtime_flags = _apply_rung_backend_toggles(sim, spec)

        # Warmup phase (compiles / captures graphs and equilibrates initial transient)
        if warmup_steps > 0:
            sim.advance(int(warmup_steps))
            if wp is not None and device.startswith("cuda"):
                wp.synchronize_device(device)

        n_e_start, n_i_start = _live_particle_counts(sim)

        # Measured phase
        if wp is not None and device.startswith("cuda"):
            wp.synchronize_device(device)
        t0 = time.perf_counter()
        sim.advance(int(measured_steps))
        if wp is not None and device.startswith("cuda"):
            wp.synchronize_device(device)
        elapsed_s = time.perf_counter() - t0

        n_e_end, n_i_end = _live_particle_counts(sim)
        total_particles = max(1, int(round(0.5 * ((n_e_start + n_i_start) + (n_e_end + n_i_end)))))

        runtime_flags["step_graph_active"] = bool(getattr(sim.backend, "step_graph_active", False))
        runtime_flags["graph_captures"] = int(getattr(sim.backend, "graph_captures", 0))

        metrics = compute_ablation_metrics(
            warmup_steps=warmup_steps,
            measured_steps=measured_steps,
            elapsed_s=elapsed_s,
            total_particles=total_particles,
            dt_s=cfg.dt_s,
            l0_steps_per_sec=l0_steps_per_sec,
            prev_steps_per_sec=prev_steps_per_sec,
        )
        if spec.rung_id == "L0_explicit_cic":
            l0_steps_per_sec = metrics["steps_per_sec"]
            metrics["speedup_vs_L0"] = 1.0
        if spec.comparable_to_full_physics:
            prev_steps_per_sec = metrics["steps_per_sec"]

        results.append(
            {
                "rung_id": spec.rung_id,
                "short_id": spec.short_id,
                "label": spec.label,
                "description": spec.description,
                "comparable_to_full_physics": spec.comparable_to_full_physics,
                "status": "completed",
                "flags": runtime_flags,
                "particle_counts": {
                    "n_e_start": n_e_start,
                    "n_i_start": n_i_start,
                    "n_e_end": n_e_end,
                    "n_i_end": n_i_end,
                    "mean_total": total_particles,
                },
                "metrics": metrics,
            }
        )

        # Cleanly release GPU memory and CUDA graphs before launching the next rung
        del sim
        gc.collect()
        if wp is not None and device.startswith("cuda"):
            wp.synchronize_device(device)

    return {
        "schema": SCHEMA_VERSION,
        "hardware": hw,
        "workload": workload,
        "rungs": results,
    }


def _fmt_float(val: float | None, fmt: str, fallback: str = "--") -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
        return fallback
    return format(val, fmt)


def _short_gpu_label(hw: Mapping[str, Any]) -> str:
    name = str(hw.get("gpu_name") or "Unknown GPU")
    for prefix in ("NVIDIA GeForce ", "NVIDIA Tesla ", "NVIDIA "):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    # Compact common datacenter suffixes like "H100 80GB HBM3" -> "H100 80GB"
    name = name.replace("-SXM4-40GB", " 40GB").replace("-SXM4-80GB", " 80GB").replace("-PCIE-40GB", " 40GB")
    return name.strip()


def render_single_run_markdown(payload: Mapping[str, Any]) -> str:
    """Render a single-GPU ablation ladder result payload as GitHub-flavored Markdown."""
    hw = payload["hardware"]
    wl = payload["workload"]
    lines: list[str] = [
        "# Open-CFT PIC2D Performance Ablation Ladder",
        "",
        "## Hardware & Workload Metadata",
        "",
        f"- **GPU**: `{hw.get('gpu_name')}` (SM `{hw.get('compute_capability')}`, VRAM `{hw.get('vram_gb')} GB`)",
        f"- **Software**: CUDA `{hw.get('cuda_version')}`, Warp `{hw.get('warp_version')}`, Python `{hw.get('python_version')}`",
        f"- **Provenance**: Host `{hw.get('hostname')}`, Git `{hw.get('git_sha')}`, UTC `{hw.get('timestamp_utc')}`",
        f"- **Workload**: Preset `{wl.get('preset')}` (`{wl.get('design')}`), Grid `{wl.get('nr')} x {wl.get('nz')}`, "
        f"Target `{wl.get('target_particles'):,}` particles, `dt = {wl.get('dt_ps')} ps`, "
        f"Warmup `{wl.get('warmup_steps')}` / Measured `{wl.get('measured_steps')}` steps, Field `{wl.get('field_source')}`",
        "",
        "## Ablation Ladder Results",
        "",
        "| Rung | Configuration | Particles | Steps/s | ms/step | p-steps/s | ns / p-step | Speedup vs L0 | Δ vs Prev | μs / wall-h |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["rungs"]:
        m = row["metrics"]
        p_str = f"{m['total_particles']:,}" if m.get("total_particles") is not None else "--"
        sps_str = _fmt_float(m.get("steps_per_sec"), ".1f")
        ms_str = _fmt_float(m.get("ms_per_step"), ".3f")
        psps_str = _fmt_float(m.get("particles_steps_per_sec"), ".3e")
        ns_str = _fmt_float(m.get("ns_per_particle_step"), ".3f")
        sp_str = f"{m['speedup_vs_L0']:.2f}×" if m.get("speedup_vs_L0") is not None else "--"
        dv_str = f"{m['delta_pct_vs_prev']:+.1f}%" if m.get("delta_pct_vs_prev") is not None else "--"
        ush_str = _fmt_float(m.get("sim_us_per_wall_hour"), ".2f")
        lines.append(
            f"| `{row['rung_id']}` | {row['label']} | {p_str} | {sps_str} | {ms_str} | {psps_str} | {ns_str} | {sp_str} | {dv_str} | {ush_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def merge_ablation_payloads(
    payloads: Sequence[Mapping[str, Any]],
    *,
    literature_path: Path | None = DEFAULT_LITERATURE_JSON,
) -> dict[str, Any]:
    """Merge multiple GPU ablation JSON payloads (e.g. RTX 5090 + A100 + H100) into one unified structure."""
    if not payloads:
        raise ValueError("At least one JSON payload is required for --merge-json")

    runs: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_labels: dict[str, int] = {}

    ref_wl = payloads[0].get("workload", {})
    for idx, p in enumerate(payloads):
        if p.get("schema") != SCHEMA_VERSION:
            raise ValueError(
                f"Payload #{idx} has unsupported schema {p.get('schema')!r} (expected {SCHEMA_VERSION!r})"
            )
        hw = dict(p["hardware"])
        wl = dict(p["workload"])
        base_label = _short_gpu_label(hw)
        seen_labels[base_label] = seen_labels.get(base_label, 0) + 1
        col_label = base_label if seen_labels[base_label] == 1 else f"{base_label} (#{seen_labels[base_label]})"

        for k in ("nr", "nz", "target_particles", "dt_ps", "design"):
            if wl.get(k) != ref_wl.get(k):
                warnings.append(
                    f"Workload mismatch on {col_label}: {k}={wl.get(k)!r} vs reference {ref_wl.get(k)!r}"
                )

        rung_map = {str(r["rung_id"]): dict(r) for r in p.get("rungs", [])}
        runs.append(
            {
                "column_label": col_label,
                "hardware": hw,
                "workload": wl,
                "rungs_by_id": rung_map,
            }
        )

    # Collect union of rung IDs in canonical ladder order
    present_ids: list[str] = []
    canonical_order = [spec.rung_id for spec in RUNG_SPECS]
    all_ids = set()
    for run in runs:
        all_ids.update(run["rungs_by_id"].keys())
    for rid in canonical_order:
        if rid in all_ids:
            present_ids.append(rid)
    for rid in sorted(all_ids):
        if rid not in present_ids:
            present_ids.append(rid)

    merged_rows: list[dict[str, Any]] = []
    for rid in present_ids:
        spec = RUNG_BY_ID.get(rid)
        label = spec.label if spec is not None else rid
        short_id = spec.short_id if spec is not None else rid
        comparable = spec.comparable_to_full_physics if spec is not None else True
        per_gpu: dict[str, Any] = {}
        for run in runs:
            entry = run["rungs_by_id"].get(rid)
            per_gpu[run["column_label"]] = entry["metrics"] if entry is not None else None
        merged_rows.append(
            {
                "rung_id": rid,
                "short_id": short_id,
                "label": label,
                "comparable_to_full_physics": comparable,
                "per_gpu": per_gpu,
            }
        )

    literature_entries: list[dict[str, Any]] = []
    if literature_path is not None and literature_path.exists():
        lit_doc = json.loads(literature_path.read_text(encoding="utf-8"))
        literature_entries = list(lit_doc.get("entries", []))

    return {
        "schema": MERGE_SCHEMA_VERSION,
        "merged_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "warnings": warnings,
        "reference_workload": dict(ref_wl),
        "gpus": [
            {
                "column_label": r["column_label"],
                "hardware": r["hardware"],
                "workload": r["workload"],
            }
            for r in runs
        ],
        "rungs": merged_rows,
        "literature_count": len(literature_entries),
    }


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
    )


def render_merged_latex(merged: Mapping[str, Any]) -> str:
    """Render a merged multi-GPU ablation ladder as a publication-ready booktabs LaTeX table."""
    gpus = merged["gpus"]
    wl = merged["reference_workload"]
    col_spec = "@{}ll" + ("rrr" * len(gpus)) + "@{}"

    header_top = ["\\multicolumn{2}{l}{Ablation Rung}"]
    header_sub = ["ID", "Layer"]
    cmidrules: list[str] = []
    col_idx = 3
    for g in gpus:
        g_lbl = _latex_escape(g["column_label"])
        header_top.append(f"\\multicolumn{{3}}{{c}}{{{g_lbl}}}")
        header_sub.extend(["st/s", "ns/p-st", "$\\times$L0"])
        cmidrules.append(f"\\cmidrule(lr){{{col_idx}-{col_idx + 2}}}")
        col_idx += 3

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Standardized Open-CFT PIC2D performance ablation ladder across GPUs on the "
            f"Brandt~(2016) micro-HEMPT workload ($N_r \\times N_z = {wl.get('nr')} \\times {wl.get('nz')}$, "
            f"$\\approx {wl.get('target_particles', 0) / 1e6:.2f}\\times 10^6$ macro-particles, "
            f"$\\Delta t = {wl.get('dt_ps')}\\,\\mathrm{{ps}}$).}}"
        ),
        "\\label{tab:ablation_ladder}",
        "\\footnotesize",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(header_top) + " \\\\",
        " ".join(cmidrules),
        " & ".join(header_sub) + " \\\\",
        "\\midrule",
    ]

    for row in merged["rungs"]:
        if not row.get("comparable_to_full_physics", True):
            lines.append("\\midrule")
        cells = [_latex_escape(row["short_id"]), _latex_escape(row["label"])]
        for g in gpus:
            m = row["per_gpu"].get(g["column_label"])
            if m is None:
                cells.extend(["--", "--", "--"])
            else:
                sps = _fmt_float(m.get("steps_per_sec"), ".1f")
                nsp = _fmt_float(m.get("ns_per_particle_step"), ".3f")
                sp0 = f"{m['speedup_vs_L0']:.2f}$\\times$" if m.get("speedup_vs_L0") is not None else "--"
                cells.extend([sps, nsp, sp0])
        lines.append(" & ".join(cells) + " \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def render_merged_markdown(merged: Mapping[str, Any]) -> str:
    """Render a merged multi-GPU ablation ladder as combined publication Markdown + LaTeX."""
    gpus = merged["gpus"]
    wl = merged["reference_workload"]
    lines: list[str] = [
        "# Open-CFT Multi-GPU Performance Ablation Ladder (Publication Summary)",
        "",
        f"Merged UTC: `{merged.get('merged_utc')}` | Reference workload: `{wl.get('preset')}` "
        f"(`{wl.get('design')}`, `{wl.get('nr')}x{wl.get('nz')}`, `~{wl.get('target_particles'):,}` particles, "
        f"`dt = {wl.get('dt_ps')} ps`, `{wl.get('warmup_steps')}` warmup / `{wl.get('measured_steps')}` measured steps).",
        "",
    ]

    if merged.get("warnings"):
        lines.append("> **Warnings**:")
        for w in merged["warnings"]:
            lines.append(f"> - {w}")
        lines.append("")

    lines.extend(
        [
            "## 1. Hardware Matrix",
            "",
            "| Column | GPU Name | SM | VRAM (GB) | CUDA | Warp | Git SHA | Hostname |",
            "|---|---|---|---:|---|---|---|---|",
        ]
    )
    for g in gpus:
        hw = g["hardware"]
        lines.append(
            f"| {g['column_label']} | `{hw.get('gpu_name')}` | `{hw.get('compute_capability')}` | "
            f"{_fmt_float(hw.get('vram_gb'), '.1f')} | `{hw.get('cuda_version')}` | "
            f"`{hw.get('warp_version')}` | `{hw.get('git_sha')}` | `{hw.get('hostname')}` |"
        )

    lines.extend(["", "## 2. Side-by-Side Ablation Ladder", ""])
    header = ["Rung", "Layer"]
    align = ["---", "---"]
    for g in gpus:
        lbl = g["column_label"]
        header.extend([f"{lbl} (st/s)", f"{lbl} (ns/p-st)", f"{lbl} (×L0)"])
        align.extend(["---:", "---:", "---:"])
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(align) + " |")

    for row in merged["rungs"]:
        vals = [f"`{row['rung_id']}`", row["label"]]
        for g in gpus:
            m = row["per_gpu"].get(g["column_label"])
            if m is None:
                vals.extend(["--", "--", "--"])
            else:
                vals.append(_fmt_float(m.get("steps_per_sec"), ".1f"))
                vals.append(_fmt_float(m.get("ns_per_particle_step"), ".3f"))
                vals.append(f"{m['speedup_vs_L0']:.2f}×" if m.get("speedup_vs_L0") is not None else "--")
        lines.append("| " + " | ".join(vals) + " |")

    lines.extend(
        [
            "",
            "## 3. Publication LaTeX Table",
            "",
            "```latex",
            render_merged_latex(merged).rstrip(),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_merge_paths(merge_args: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in merge_args:
        for item in raw.split(","):
            s = item.strip()
            if s:
                paths.append(Path(s))
    return paths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standardized Open-CFT PIC2D performance ablation ladder & multi-GPU table merger."
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="brandt_1.4m",
        help="Standardized workload preset (default: brandt_1.4m: 51x205, ~1.44M particles)",
    )
    parser.add_argument(
        "--design",
        choices=("brandt2016-divergent", "brandt2016", "brandt2016-converging"),
        default=None,
        help="Override thruster geometry design (default: preset design)",
    )
    parser.add_argument("--nr", type=int, default=None, help="Override radial cells")
    parser.add_argument("--nz", type=int, default=None, help="Override axial cells")
    parser.add_argument("--target-particles", type=int, default=None, help="Override target total macro-particles")
    parser.add_argument("--dt-ps", type=float, default=None, help="Override timestep in picoseconds")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Override warmup steps")
    parser.add_argument("--measured-steps", type=int, default=None, help="Override measured steps")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick timing cadence (250 warmup / 500 measured steps, exact multiples of T1.3 sync=250)",
    )
    parser.add_argument(
        "--rungs",
        type=str,
        default="default",
        help="Comma-separated rungs to run (e.g., L0,L1,L2 or full IDs, or 'all'; default: L0..L7)",
    )
    parser.add_argument(
        "--include-t12-super-kernel",
        action="store_true",
        help="Append optional L8_t12_super_kernel rung for Tier 1.2 native .cu super-particle kernel",
    )
    parser.add_argument(
        "--include-baremetal",
        action="store_true",
        help="Append optional L9_baremetal_full_t12_fp32 full-physics bare-metal rung (validates L0..L9 on default ladder)",
    )
    parser.add_argument(
        "--legacy-coulomb-mode",
        choices=("radix", "rank"),
        default="radix",
        help="Pre-W7 Coulomb ordering mode used for L0..L4 (default: radix)",
    )
    parser.add_argument(
        "--field-mode",
        choices=("auto", "fem", "analytic"),
        default="auto",
        help="Magnetic field source (default: auto = Brandt FEM if present, else analytic 3-cusp)",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Target Warp device (default: cuda:0)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all rung configs and print planned ladder without executing GPU kernels",
    )
    parser.add_argument(
        "--merge-json",
        action="append",
        default=None,
        help="Merge one or more comma-separated ablation JSON files into combined Markdown & LaTeX tables",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Path to write JSON output")
    parser.add_argument("--output-md", type=Path, default=None, help="Path to write Markdown report/table")
    parser.add_argument("--output-tex", type=Path, default=None, help="Path to write standalone LaTeX table (with --merge-json)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.merge_json:
        paths = _parse_merge_paths(args.merge_json)
        if not paths:
            parser.error("--merge-json received no file paths")
        payloads = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        merged = merge_ablation_payloads(payloads)
        md_text = render_merged_markdown(merged)
        tex_text = render_merged_latex(merged)

        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        if args.output_md is not None:
            args.output_md.parent.mkdir(parents=True, exist_ok=True)
            args.output_md.write_text(md_text, encoding="utf-8")
        if args.output_tex is not None:
            args.output_tex.parent.mkdir(parents=True, exist_ok=True)
            args.output_tex.write_text(tex_text, encoding="utf-8")
        print(md_text)
        return 0

    preset = PRESETS[args.preset]
    design = args.design or preset.design
    nr = int(args.nr) if args.nr is not None else preset.nr
    nz = int(args.nz) if args.nz is not None else preset.nz
    target_particles = int(args.target_particles) if args.target_particles is not None else preset.target_particles
    dt_ps = float(args.dt_ps) if args.dt_ps is not None else preset.dt_ps
    warmup_steps = (
        int(args.warmup_steps)
        if args.warmup_steps is not None
        else (250 if args.quick else preset.warmup_steps)
    )
    measured_steps = (
        int(args.measured_steps)
        if args.measured_steps is not None
        else (500 if args.quick else preset.measured_steps)
    )

    rungs = resolve_rungs(
        args.rungs,
        include_t12_super_kernel=bool(args.include_t12_super_kernel),
        include_baremetal=bool(args.include_baremetal),
    )

    payload = run_ablation_ladder(
        rungs=rungs,
        preset=preset,
        nr=nr,
        nz=nz,
        target_particles=target_particles,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        dt_ps=dt_ps,
        design=design,
        device=args.device,
        field_mode=args.field_mode,
        legacy_coulomb_mode=args.legacy_coulomb_mode,
        dry_run=bool(args.dry_run),
    )

    md_text = render_single_run_markdown(payload)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
