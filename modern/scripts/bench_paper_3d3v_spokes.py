"""Publication Benchmark & GCP H100 Campaign Script for Open Edge #3 (E3):
3D3V Azimuthal-Spoke & First-Principles Emergent Anomalous Transport
(``alpha_eff`` vs 2D Local Lafleur-Baalrud-Chabert ECDI Closure).

Executes a self-consistent 3D3V cylindrical magnetized ExB plasma discharge
(azimuthal Fourier harmonics ``m = 0 .. M_max``, default ``M_max = 4``) using
Open-CFT's GPU-accelerated :class:`~cft_revival.pic2d.warp_azimuthal_3d.WarpAzimuthal3DEngine`
with whole-step CUDA Graph capture (``use_cuda_graph=True``, zero recaptures)
and ZERO prescribed anomalous Bohm parameter ``alpha``.

Physics & Observables
---------------------
1. **Modal Electrostatic Energy Spectrum** ``W_m(t)`` for ``m = 0 .. M_max``
   (exact 3D cylindrical Parseval decomposition) and dominant rotating spoke
   mode ``m* = argmax_{m >= 1} W_m``.
2. **Spoke Rotation Frequency & Azimuthal Phase Velocity**:
   ``f_spoke`` (kHz / MHz) from complex modal inner-product phase tracking and
   energy-weighted phase speed ``v_phase = 2 * pi * f_spoke * r_spoke / m*_eff``
   compared side-by-side against the electron ``E x B`` drift speed ``v_ExB``.
3. **Azimuthal Electric Field Fluctuations**:
   Spatially and temporally resolved ``E_theta_rms(r, z, t)`` and peak ``|E_theta|``.
4. **First-Principles Emergent Cross-Field Transport (Zero Prescribed Alpha)**:
   Fluctuation-induced cross-field electron flux
   ``Gamma_fluc(r, z) = <delta n_e * delta E_theta>_theta / B`` and emergent
   effective Bohm parameter ``alpha_eff(r, z)`` + effective Hall parameter
   ``1 / alpha_eff``.
5. **Direct Comparison Against 2D Local ECDI Closure**:
   Evaluates the Lafleur-Baalrud-Chabert (2016) local ECDI closure
   :func:`~cft_revival.pic2d.ecdi_closure.compute_local_ecdi_alpha_cpu`
   (``alpha_ecdi(r, z)``) on the EXACT same self-consistent 2D plasma moments
   ``(n_e(r, z), T_e(r, z), E_r(r, z), E_z(r, z), B_r(r, z), B_z(r, z))``
   extracted from the 3D3V simulation.
6. **Canonical Angular Momentum & Energy Ledger Checks**:
   Tracks kinetic + 3D electrostatic field energy ``E_tot(t) = K_e + K_i + W_ES``
   and exact axisymmetric canonical angular momentum
   ``P_theta = sum_p w_p (gamma m r v_theta + q psi(r, z))`` for electrons,
   ions, and total plasma.
7. **GCP H100 & 4x H100 NCCL Readiness**:
   Supports single-GPU CUDA-graphed execution as well as multi-GPU SPMD
   ensemble/sweep runs and distributed 3D modal Poisson parity verification via
   :mod:`cft_revival.pic2d.domain_decomp` (``torchrun --nproc_per_node=4``).

Usage
-----
Fast local verification (~2-6 s on GPU or CPU):
    python modern/scripts/bench_paper_3d3v_spokes.py \\
        --device cuda --quick \\
        --output-json scratch/e3_spokes_quick.json \\
        --output-md scratch/e3_spokes_quick.md \\
        --output-snapshot scratch/e3_spokes_quick.npz

Full GCP H100 production campaign:
    python modern/scripts/bench_paper_3d3v_spokes.py \\
        --device cuda --nr 32 --nz 64 --max-mode 4 \\
        --particles 128000 --steps 20000 --dt-ps 5.0 \\
        --b-tesla 0.05 --e-axial-v-m 15000 \\
        --boundary-mode cathode_replenish \\
        --output-json scratch/e3_spokes_h100.json \\
        --output-md scratch/e3_spokes_h100.md \\
        --output-snapshot scratch/e3_spokes_h100.npz

Multi-GPU 4x H100 NCCL ensemble + distributed 3D modal parity check:
    torchrun --nproc_per_node=4 modern/scripts/bench_paper_3d3v_spokes.py \\
        --device cuda --ranks 4 --comm-backend nccl --nccl-parity-check \\
        --nr 32 --nz 64 --max-mode 4 --particles 128000 --steps 20000 \\
        --output-json scratch/e3_spokes_4xh100.json \\
        --output-md scratch/e3_spokes_4xh100.md
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from typing import Any, Literal

import numpy as np

# Ensure ``modern/src`` is importable when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODERN_SRC = _REPO_ROOT / "modern" / "src"
if str(_MODERN_SRC) not in sys.path:
    sys.path.insert(0, str(_MODERN_SRC))

from cft_revival.pic2d.azimuthal_3d import AzimuthalModeConfig  # noqa: E402
from cft_revival.pic2d.domain_decomp import (  # noqa: E402
    AxialDomainDecomposition,
    DistributedAzimuthalPoisson3D,
    DomainDecompConfig,
    create_communicator,
    discover_comm_backends,
)
from cft_revival.pic2d.ecdi_closure import (  # noqa: E402
    LocalECDIConfig,
    compute_local_ecdi_alpha_cpu,
)
from cft_revival.pic2d.mesh import MeshMasks, build_mesh_masks  # noqa: E402
from cft_revival.pic2d.models import (  # noqa: E402
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    LIGHT_SPEED_M_PER_S,
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
)
from cft_revival.pic2d.warp_azimuthal_3d import (  # noqa: E402
    WarpAzimuthal3DConfig,
    WarpAzimuthal3DEngine,
    WarpAzimuthal3DStepResult,
)

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


SCHEMA_VERSION = "open-cft.paper-3d3v-spokes.v1"
_INV_C2 = 1.0 / (LIGHT_SPEED_M_PER_S**2)
_C2 = LIGHT_SPEED_M_PER_S**2


@dataclass(frozen=True, slots=True)
class SpokesCampaignConfig:
    """Validated runtime parameters for the 3D3V azimuthal-spoke campaign."""

    nr: int = 24
    nz: int = 48
    max_mode: int = 4
    particles: int = 48_000
    steps: int = 2_000
    dt_ps: float = 5.0
    b_tesla: float = 0.05
    e_axial_v_m: float = 15_000.0
    radius_mm: float = 4.0
    length_mm: float = 8.0
    density_m3: float = 5.0e16
    te_ev: float = 10.0
    ti_ev: float = 0.5
    seed_perturbation: float = 0.03
    b_topology: Literal["cusp", "uniform_bz"] = "cusp"
    boundary_mode: Literal["reflecting", "cathode_replenish", "absorbing"] = "reflecting"
    shape_order: Literal[1, 2] = 1
    sector_fraction: float = 1.0
    diagnostics_every: int = 0
    pcg_iters: int = 0
    poisson_rtol: float = 1.0e-11
    use_cuda_graph: bool = True
    mcc_freq_hz: float = 0.0
    device: str = "auto"
    seed: int = 42
    quick: bool = False
    ranks: int = 1
    comm_backend: Literal["auto", "nccl", "gloo", "local", "cupy_nccl"] = "auto"
    nccl_parity_check: bool = False


# ---------------------------------------------------------------------------
# Hardware & Git Metadata
# ---------------------------------------------------------------------------


def _git_metadata() -> dict[str, str]:
    info: dict[str, str] = {"commit": "unknown", "branch": "unknown"}
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if sha:
            info["commit"] = sha
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if branch:
            info["branch"] = branch
    except Exception:
        pass
    return info


def collect_hardware_metadata(resolved_device: str) -> dict[str, Any]:
    cuda_available = False
    cuda_device_count = 0
    gpu_name = "cpu"
    warp_version = "unavailable"
    if wp is not None:
        wp.init()
        warp_version = str(getattr(wp, "__version__", "unknown"))
        cuda_available = bool(wp.is_cuda_available())
        if cuda_available:
            cuda_device_count = int(wp.get_cuda_device_count())
            if resolved_device.startswith("cuda"):
                try:
                    dev_obj = wp.get_device(resolved_device)
                    gpu_name = str(getattr(dev_obj, "name", resolved_device))
                except Exception:
                    gpu_name = resolved_device
            else:
                gpu_name = "cpu"
    git_meta = _git_metadata()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "warp": warp_version,
        "resolved_device": resolved_device,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "gpu_name": gpu_name,
        "git_commit": git_meta["commit"],
        "git_branch": git_meta["branch"],
    }


# ---------------------------------------------------------------------------
# Magnetic Field Topology, Initial Quasineutral Plasma & Moment Diagnostics
# ---------------------------------------------------------------------------


def build_magnetic_field_and_flux(
    grid: Grid2D,
    *,
    b_tesla: float,
    topology: Literal["cusp", "uniform_bz"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact divergence-free axisymmetric ``(B_r, B_z)`` and flux ``psi(r, z)``.

    For ``topology == "cusp"`` (CFT / HEMP single magnetic cusp):
        ``psi(r, z) = 0.5 * B0 * r^2 * cos(pi * (z - z_min) / L)``
        ``B_z(r, z) = B0 * cos(pi * (z - z_min) / L)``
        ``B_r(r, z) = (pi * B0 / (2 * L)) * r * sin(pi * (z - z_min) / L)``
    satisfying ``div(B) == 0`` analytically everywhere, ``B_r(0, z) == 0`` on axis,
    purely radial ``B_r`` across the cusp midplane ``z = L/2`` (driving strong
    azimuthal ``E_z x B_r`` drift), and parallel ``E || B`` cusp throats at
    ``z -> 0, L`` (naturally testing ECDI cusp-mirror suppression).

    For ``topology == "uniform_bz"`` (Penning / diocotron discharge):
        ``psi(r, z) = 0.5 * B0 * r^2``, ``B_z = B0``, ``B_r = 0``.
    """

    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    z_min = float(grid.geometry.z_min_m)
    length = float(grid.geometry.length_m)

    if topology == "cusp":
        phase = math.pi * (zz - z_min) / length
        b_z = b_tesla * np.cos(phase)
        b_r = (0.5 * math.pi * b_tesla / length) * rr * np.sin(phase)
        psi = 0.5 * b_z * (rr * rr)
    else:
        b_r = np.zeros_like(rr)
        b_z = np.full_like(rr, b_tesla)
        psi = 0.5 * b_tesla * (rr * rr)

    return (
        np.ascontiguousarray(b_r, dtype=np.float64),
        np.ascontiguousarray(b_z, dtype=np.float64),
        np.ascontiguousarray(psi, dtype=np.float64),
    )


def evaluate_flux_at_particles(
    r_m: np.ndarray,
    z_m: np.ndarray,
    *,
    b_tesla: float,
    z_min_m: float,
    length_m: float,
    topology: Literal["cusp", "uniform_bz"],
) -> np.ndarray:
    """Evaluate exact analytic magnetic flux function ``psi(r, z)`` at particle positions."""

    if topology == "cusp":
        bz_p = b_tesla * np.cos(math.pi * (z_m - z_min_m) / length_m)
        return 0.5 * bz_p * (r_m * r_m)
    return 0.5 * b_tesla * (r_m * r_m)


def compute_electron_temperature_2d(
    grid: Grid2D,
    masks: MeshMasks,
    particles: dict[str, np.ndarray],
    *,
    fallback_te_ev: float,
) -> tuple[np.ndarray, float]:
    """Deposit exact local 2D isotropic electron temperature ``T_e(r, z)`` [eV] via CIC."""

    alive = particles["alive"] != 0
    if not np.any(alive):
        return np.full(grid.node_shape, fallback_te_ev, dtype=np.float64), float(fallback_te_ev)

    r = particles["r"][alive]
    z = particles["z"][alive]
    vr = particles["vr"][alive]
    vt = particles["vt"][alive]
    vz = particles["vz"][alive]
    w = particles["w"][alive]

    nr = grid.radial_cells
    nz = grid.axial_cells
    stride = nz + 1
    n_nodes = (nr + 1) * stride

    fr = np.clip(r / grid.dr_m, 0.0, float(nr))
    fz = np.clip((z - grid.geometry.z_min_m) / grid.dz_m, 0.0, float(nz))
    i = np.clip(np.floor(fr).astype(np.int64), 0, nr - 1)
    j = np.clip(np.floor(fz).astype(np.int64), 0, nz - 1)
    s = fr - i
    t = fz - j

    base = i * stride + j
    corners = (base, base + stride, base + 1, base + stride + 1)
    weights = (
        w * (1.0 - s) * (1.0 - t),
        w * s * (1.0 - t),
        w * (1.0 - s) * t,
        w * s * t,
    )

    v2 = vr * vr + vt * vt + vz * vz
    w_sum = np.zeros(n_nodes, dtype=np.float64)
    vr_sum = np.zeros(n_nodes, dtype=np.float64)
    vt_sum = np.zeros(n_nodes, dtype=np.float64)
    vz_sum = np.zeros(n_nodes, dtype=np.float64)
    v2_sum = np.zeros(n_nodes, dtype=np.float64)

    for idx, wt in zip(corners, weights, strict=True):
        w_sum += np.bincount(idx, weights=wt, minlength=n_nodes)
        vr_sum += np.bincount(idx, weights=wt * vr, minlength=n_nodes)
        vt_sum += np.bincount(idx, weights=wt * vt, minlength=n_nodes)
        vz_sum += np.bincount(idx, weights=wt * vz, minlength=n_nodes)
        v2_sum += np.bincount(idx, weights=wt * v2, minlength=n_nodes)

    w_tot = float(np.sum(w))
    u_r_g = float(np.sum(w * vr) / w_tot)
    u_t_g = float(np.sum(w * vt) / w_tot)
    u_z_g = float(np.sum(w * vz) / w_tot)
    var_g = max(float(np.sum(w * v2) / w_tot) - (u_r_g**2 + u_t_g**2 + u_z_g**2), 0.0)
    te_mean_ev = max((ELECTRON_MASS_KG / (3.0 * EV_J)) * var_g, 0.5)

    valid = w_sum > 1.0e-12
    safe_w = np.where(valid, w_sum, 1.0)
    ur = vr_sum / safe_w
    ut = vt_sum / safe_w
    uz = vz_sum / safe_w
    v2_m = v2_sum / safe_w
    var_loc = np.maximum(v2_m - (ur * ur + ut * ut + uz * uz), 0.0)
    te_flat = np.where(valid, (ELECTRON_MASS_KG / (3.0 * EV_J)) * var_loc, te_mean_ev)
    te_2d = np.maximum(te_flat.reshape(grid.node_shape), 0.5)
    te_2d = np.where(masks.plasma_node, te_2d, te_mean_ev)
    return te_2d, float(te_mean_ev)


def compute_species_energy_and_p_theta(
    particles: dict[str, np.ndarray],
    *,
    charge_c: float,
    mass_kg: float,
    macro_weight: float,
    b_tesla: float,
    z_min_m: float,
    length_m: float,
    topology: Literal["cusp", "uniform_bz"],
    relativistic: bool = True,
) -> tuple[float, float, int]:
    """Compute species kinetic energy [J], canonical angular momentum [kg m^2/s], and alive count."""

    alive = particles["alive"] != 0
    n_alive = int(np.count_nonzero(alive))
    if n_alive == 0:
        return 0.0, 0.0, 0

    r = particles["r"][alive]
    z = particles["z"][alive]
    vr = particles["vr"][alive]
    vt = particles["vt"][alive]
    vz = particles["vz"][alive]
    w_eff = particles["w"][alive] * macro_weight

    v2 = vr * vr + vt * vt + vz * vz
    if relativistic:
        gamma = 1.0 / np.sqrt(np.maximum(1.0 - v2 * _INV_C2, 1.0e-15))
        # Numerically stable relativistic kinetic energy: (gamma - 1) m c^2 = (gamma^2 / (gamma + 1)) m v^2
        ke_j = float(np.sum(w_eff * (gamma * gamma / (gamma + 1.0)) * mass_kg * v2))
    else:
        gamma = np.ones_like(v2)
        ke_j = float(np.sum(w_eff * 0.5 * mass_kg * v2))

    psi = evaluate_flux_at_particles(
        r,
        z,
        b_tesla=b_tesla,
        z_min_m=z_min_m,
        length_m=length_m,
        topology=topology,
    )
    p_theta = float(np.sum(w_eff * (gamma * mass_kg * r * vt + charge_c * psi)))
    return ke_j, p_theta, n_alive


def _weighted_stats(
    values: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    valid = mask & np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(valid):
        return {"mean": 0.0, "weighted_mean": 0.0, "p95": 0.0, "max": 0.0, "min": 0.0}
    v = values[valid]
    w = weights[valid]
    w_sum = float(np.sum(w))
    w_mean = float(np.sum(w * v) / w_sum) if w_sum > 0.0 else float(np.mean(v))
    return {
        "mean": float(np.mean(v)),
        "weighted_mean": w_mean,
        "p95": float(np.percentile(v, 95.0)),
        "max": float(np.max(v)),
        "min": float(np.min(v)),
    }


def _pearson_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(a) & np.isfinite(b)
    if int(np.count_nonzero(valid)) < 3:
        return 0.0
    x = a[valid] - float(np.mean(a[valid]))
    y = b[valid] - float(np.mean(b[valid]))
    denom = math.sqrt(float(np.sum(x * x) * np.sum(y * y)))
    if denom <= 1.0e-30:
        return 0.0
    return float(np.clip(np.sum(x * y) / denom, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Engine Construction & Initial Quasineutral ExB Plasma Loading
# ---------------------------------------------------------------------------


def build_discharge_engine(
    cfg: SpokesCampaignConfig,
    *,
    resolved_device: str,
    rank_seed_offset: int = 0,
) -> tuple[
    WarpAzimuthal3DEngine,
    Grid2D,
    MeshMasks,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    """Construct :class:`WarpAzimuthal3DEngine` and load initial quasineutral 3D3V plasma."""

    r_max = cfg.radius_mm * 1.0e-3
    length = cfg.length_mm * 1.0e-3
    geom = ChannelGeometry(
        bore_radius_m=r_max,
        z_min_m=0.0,
        z_max_m=length,
        cone_start_z_m=length,
        exit_radius_m=r_max,
    )
    grid = Grid2D(geom, cfg.nr, cfg.nz)
    masks = build_mesh_masks(grid)

    b_r, b_z, psi = build_magnetic_field_and_flux(
        grid, b_tesla=cfg.b_tesla, topology=cfg.b_topology
    )

    v_anode = cfg.e_axial_v_m * length
    rr, _ = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")

    dirichlet_mask: np.ndarray | None = None
    potentials: BoundaryPotentials | None = None
    bc_cos: np.ndarray | None = None
    bc_sin: np.ndarray | None = None
    if cfg.b_topology == "cusp":
        potentials = BoundaryPotentials(anode_v=v_anode, exit_v=0.0)
    else:
        # Uniform B_z Penning/diocotron discharge: radial parabolic potential + axial drop
        dirichlet_mask = masks.dirichlet_node.copy()
        dirichlet_mask[-1, :] = True
        bc_cos = np.zeros((cfg.max_mode + 1, *grid.node_shape), dtype=np.float64)
        bc_sin = np.zeros((cfg.max_mode + 1, *grid.node_shape), dtype=np.float64)
        v_rad = max(0.5 * v_anode, 40.0)
        bc_cos[0] = v_rad * (1.0 - (rr / r_max) ** 2)

    vol_sector = math.pi * (r_max**2) * length * cfg.sector_fraction
    macro_weight = max(cfg.density_m3 * vol_sector / max(cfg.particles, 1), 1.0)

    is_cuda_dev = resolved_device.startswith("cuda")
    use_graph = bool(cfg.use_cuda_graph and is_cuda_dev)
    poisson_solver: Literal["direct", "gpu_pcg"] = "gpu_pcg" if (is_cuda_dev or use_graph) else "direct"
    # Conservative PCG budget for <1e-11 modal residual inside fixed CUDA graphs
    pcg_iters = cfg.pcg_iters if cfg.pcg_iters > 0 else max(180, 6 * (cfg.nr + cfg.nz))

    is_cathode_rep = cfg.boundary_mode == "cathode_replenish"
    engine_bmode: Literal["absorbing", "reflecting"] = (
        "reflecting" if cfg.boundary_mode == "reflecting" else "absorbing"
    )

    eng_cfg = WarpAzimuthal3DConfig(
        max_mode=cfg.max_mode,
        sector_fraction=cfg.sector_fraction,
        shape_order=cfg.shape_order,
        field_gather="nodal",
        poisson_solver=poisson_solver,
        poisson_relative_tolerance=cfg.poisson_rtol,
        pcg_max_iters=pcg_iters,
        use_cuda_graph=use_graph,
        dt_s=cfg.dt_ps * 1.0e-12,
        macro_weight=macro_weight,
        ion_subcycle=1,
        relativistic=True,
        boundary_mode=engine_bmode,
        dielectric_wall_charging=False,
        cathode_replenish=is_cathode_rep,
        replenish_te_ev=max(0.5 * cfg.te_ev, 2.0),
        replenish_ti_ev=cfg.ti_ev,
        ionization_z_frac_min=0.15,
        ionization_z_frac_max=0.45,
        mcc_collision_freq_hz=cfg.mcc_freq_hz,
        seed=cfg.seed + rank_seed_offset,
    )

    engine = WarpAzimuthal3DEngine(
        masks,
        eng_cfg,
        potentials=potentials,
        boundary_phi_cos=bc_cos,
        boundary_phi_sin=bc_sin,
        dirichlet_mask=dirichlet_mask,
        b_r_t=b_r,
        b_z_t=b_z,
        device=resolved_device,
    )

    # Load strictly quasineutral 3D3V plasma (identical electron & ion positions/weights at t=0)
    rng = np.random.default_rng(cfg.seed + rank_seed_offset)
    n_p = cfg.particles
    r_inner = max(0.08 * r_max, 0.5 * grid.dr_m)
    r_outer = min(0.92 * r_max, r_max - 0.5 * grid.dr_m)
    u_r = rng.uniform(0.0, 1.0, size=n_p)
    r_p = np.sqrt(r_inner**2 + u_r * (r_outer**2 - r_inner**2))
    z_p = rng.uniform(grid.dz_m, length - grid.dz_m, size=n_p)
    theta_span = 2.0 * math.pi * cfg.sector_fraction
    th_p = rng.uniform(0.0, theta_span, size=n_p)

    # Small quasineutral multi-mode azimuthal perturbation (n_e == n_i at t=0 -> rho_m(0) == 0!)
    w_p = np.ones(n_p, dtype=np.float64)
    if cfg.seed_perturbation > 0.0 and cfg.max_mode >= 1:
        amp_per_mode = cfg.seed_perturbation / math.sqrt(float(cfg.max_mode))
        for m in range(1, cfg.max_mode + 1):
            phase_m = float(rng.uniform(0.0, 2.0 * math.pi))
            m_eff = float(m) / cfg.sector_fraction
            w_p += amp_per_mode * np.cos(m_eff * th_p + phase_m)
        w_p = np.maximum(w_p, 0.1)

    # Thermal Maxwellian velocities + initial magnetized ExB equilibrium azimuthal drift
    v_th_e = math.sqrt(EV_J * cfg.te_ev / ELECTRON_MASS_KG)
    v_th_i = math.sqrt(EV_J * cfg.ti_ev / XENON_MASS_KG)

    e_vr = rng.normal(0.0, v_th_e, size=n_p)
    e_vt = rng.normal(0.0, v_th_e, size=n_p)
    e_vz = rng.normal(0.0, v_th_e, size=n_p)

    if cfg.b_topology == "cusp":
        phase_p = math.pi * z_p / length
        bz_p = cfg.b_tesla * np.cos(phase_p)
        br_p = (0.5 * math.pi * cfg.b_tesla / length) * r_p * np.sin(phase_p)
        b2_safe = br_p * br_p + bz_p * bz_p + (0.15 * cfg.b_tesla) ** 2
        v_exb_th = (cfg.e_axial_v_m * br_p) / b2_safe
    else:
        v_rad = max(0.5 * v_anode, 40.0)
        er_p = 2.0 * v_rad * r_p / (r_max**2)
        v_exb_th = -er_p / max(cfg.b_tesla, 1.0e-6)

    v_exb_th = np.clip(v_exb_th, -0.05 * LIGHT_SPEED_M_PER_S, 0.05 * LIGHT_SPEED_M_PER_S)
    e_vt = e_vt + v_exb_th

    i_vr = rng.normal(0.0, v_th_i, size=n_p)
    i_vt = rng.normal(0.0, v_th_i, size=n_p)
    i_vz = rng.normal(0.0, v_th_i, size=n_p)

    engine.load_particles(
        r_p,
        th_p,
        z_p,
        e_vr,
        e_vt,
        e_vz,
        e_w=w_p,
        i_r=r_p,
        i_theta=th_p,
        i_z=z_p,
        i_vr=i_vr,
        i_vt=i_vt,
        i_vz=i_vz,
        i_w=w_p,
    )

    return engine, grid, masks, b_r, b_z, psi, macro_weight


# ---------------------------------------------------------------------------
# Optional Multi-GPU Distributed 3D Azimuthal Poisson Parity Probe
# ---------------------------------------------------------------------------


def run_distributed_modal_parity_probe(
    masks: MeshMasks,
    *,
    max_mode: int,
    sector_fraction: float,
    rho_cos: np.ndarray,
    rho_sin: np.ndarray,
    potentials: BoundaryPotentials,
    num_ranks: int,
    comm_backend: Literal["auto", "nccl", "gloo", "local", "cupy_nccl"],
    communicator: Any | None = None,
) -> dict[str, Any]:
    """Verify distributed 3D modal Poisson solve across axial slabs via :mod:`domain_decomp`."""

    comm = communicator if communicator is not None else create_communicator(comm_backend, world_size=num_ranks)
    p = comm.num_ranks
    n_theta = max(2 * max_mode + 2, 16)
    az_cfg = AzimuthalModeConfig(
        enabled=(max_mode > 0),
        n_theta=n_theta,
        max_mode=max_mode,
        sector_fraction=sector_fraction,
    )
    decomp = AxialDomainDecomposition(
        masks.grid,
        DomainDecompConfig(num_ranks=p, halo_cells=2),
        communicator=comm,
    )
    dist_solver = DistributedAzimuthalPoisson3D(
        masks,
        az_cfg,
        decomp,
        method="schur",
        relative_tolerance=1.0e-11,
    )

    # Reconstruct 3D charge density from modal coefficients on n_theta samples
    theta = az_cfg.theta_rad
    rho_3d = np.broadcast_to(rho_cos[0, :, :, None], (*masks.grid.node_shape, n_theta)).copy()
    for m in range(1, max_mode + 1):
        m_eff = az_cfg.effective_mode_number(m)
        rho_3d += rho_cos[m, :, :, None] * np.cos(m_eff * theta)[None, None, :]
        rho_3d += rho_sin[m, :, :, None] * np.sin(m_eff * theta)[None, None, :]

    t0 = time.perf_counter()
    if comm.is_spmd:
        slab = decomp.slab(comm.rank)
        local_rho = np.ascontiguousarray(rho_3d[:, slab.global_local_slice, :])
        dist_res = dist_solver.solve(local_rho, potentials)
    else:
        local_rhos = [
            np.ascontiguousarray(rho_3d[:, decomp.slab(r).global_local_slice, :])
            for r in range(p)
        ]
        dist_res = dist_solver.solve(local_rhos, potentials)
    elapsed_ms = (time.perf_counter() - t0) * 1.0e3

    return {
        "backend": comm.backend_name,
        "num_ranks": p,
        "is_spmd": bool(comm.is_spmd),
        "method": dist_res.method,
        "converged": bool(dist_res.converged),
        "max_mode_residual_l2": float(dist_res.max_mode_residual_l2),
        "solve_ms": float(elapsed_ms),
        "comm_bytes": int(dist_res.comm_bytes),
    }


# ---------------------------------------------------------------------------
# Main Campaign Execution
# ---------------------------------------------------------------------------


def resolve_device_name(requested: str) -> str:
    req = requested.strip().lower()
    if wp is None:
        return "cpu"
    wp.init()
    if req == "auto":
        return "cuda:0" if wp.is_cuda_available() else "cpu"
    if req == "cuda":
        return "cuda:0"
    return req


def run_spokes_campaign(
    cfg: SpokesCampaignConfig,
    *,
    snapshot_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the full 3D3V azimuthal-spoke & emergent-transport campaign."""

    # Multi-GPU / SPMD environment awareness (torchrun --nproc_per_node=4)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    global_rank = int(os.environ.get("RANK", "0"))
    eff_ranks = max(cfg.ranks, world_size)

    comm = None
    if world_size > 1:
        comm = create_communicator(
            cfg.comm_backend,
            world_size=world_size,
            init_process_group=True,
        )

    resolved_dev = resolve_device_name(cfg.device)
    if resolved_dev.startswith("cuda") and wp is not None and wp.is_cuda_available():
        n_gpus = max(1, int(wp.get_cuda_device_count()))
        resolved_dev = f"cuda:{local_rank % n_gpus}"

    engine, grid, masks, b_r, b_z, _psi, macro_weight = build_discharge_engine(
        cfg,
        resolved_device=resolved_dev,
        rank_seed_offset=1009 * global_rank,
    )

    ecdi_cfg = LocalECDIConfig(
        enabled=True,
        c_ecdi=0.08,
        mach_saturation=0.1,
        alpha_min=1.0e-3,
        alpha_max=0.50,
        min_density_per_m3=max(1.0e-3 * cfg.density_m3, 1.0e14),
        min_b_t=max(1.0e-2 * cfg.b_tesla, 1.0e-3),
        cusp_mirror_suppression=1.0,
        reference_te_ev=cfg.te_ev,
        relaxation_factor=1.0,  # instantaneous comparison on exact same moments
        update_interval_steps=1,
    )

    b_mag = np.sqrt(b_r * b_r + b_z * b_z)
    b_safe = np.maximum(b_mag, ecdi_cfg.min_b_t)
    geom_vol = np.where(masks.plasma_node, masks.geometric_volume_m3, 0.0)
    r_grid_2d = np.broadcast_to(grid.r_m[:, None], grid.node_shape)
    z_min_m = float(grid.geometry.z_min_m)
    length_m = float(grid.geometry.length_m)

    # Diagnostic cadence: keep ~25-40 samples, never skipping >20 steps in quick mode
    if cfg.diagnostics_every > 0:
        diag_every = cfg.diagnostics_every
    else:
        diag_every = max(1, cfg.steps // 25)

    # Capture initial (t = 0) energy & canonical angular momentum ledger before stepping
    engine.deposit_modal_charge()
    phi_c0, phi_s0, er_c0, _er_s0, et_c0, et_s0, ez_c0, _ez_s0, _ = engine.solve_modal_poisson()
    w_modes_0 = engine.poisson_3d.mode_energies_from_modal_potentials(phi_c0, phi_s0)
    w_es_0 = float(np.sum(w_modes_0))
    e_p0 = engine.get_particles("electrons")
    i_p0 = engine.get_particles("ions")
    ke_e0, pth_e0, n_e0 = compute_species_energy_and_p_theta(
        e_p0,
        charge_c=-ELEMENTARY_CHARGE_C,
        mass_kg=ELECTRON_MASS_KG,
        macro_weight=macro_weight,
        b_tesla=cfg.b_tesla,
        z_min_m=z_min_m,
        length_m=length_m,
        topology=cfg.b_topology,
        relativistic=True,
    )
    ke_i0, pth_i0, n_i0 = compute_species_energy_and_p_theta(
        i_p0,
        charge_c=+ELEMENTARY_CHARGE_C,
        mass_kg=XENON_MASS_KG,
        macro_weight=macro_weight,
        b_tesla=cfg.b_tesla,
        z_min_m=z_min_m,
        length_m=length_m,
        topology=cfg.b_topology,
        relativistic=True,
    )
    e_tot_0 = ke_e0 + ke_i0 + w_es_0
    pth_tot_0 = pth_e0 + pth_i0

    # Explicit pre-capture of CUDA graph so capture happens exactly once before timing
    if engine.config.use_cuda_graph and engine.is_cuda:
        engine.capture_step_graph()
        if wp is not None:
            wp.synchronize_device(engine.device)

    history: list[dict[str, Any]] = []
    max_poisson_res = 0.0
    cum_abs_e = {"anode": 0, "exit": 0, "wall": 0}
    cum_abs_i = {"anode": 0, "exit": 0, "wall": 0}

    # Accumulators for late-window (second half) time-averaged spatial fields & unwrapped phase rotation
    half_step = max(1, cfg.steps // 2)
    late_count = 0
    late_alpha_eff_sum = np.zeros(grid.node_shape, dtype=np.float64)
    late_alpha_ecdi_sum = np.zeros(grid.node_shape, dtype=np.float64)
    late_et_rms_sq_sum = np.zeros(grid.node_shape, dtype=np.float64)
    late_flux_fluc_sum = np.zeros(grid.node_shape, dtype=np.float64)
    late_ne_sum = np.zeros(grid.node_shape, dtype=np.float64)
    late_phase_delta = np.zeros(cfg.max_mode + 1, dtype=np.float64)
    late_phase_time_s = 0.0
    prev_late_phi_c: np.ndarray | None = None
    prev_late_phi_s: np.ndarray | None = None
    prev_late_time_s: float | None = None

    last_step_res: WarpAzimuthal3DStepResult | None = None
    last_te_2d = np.full(grid.node_shape, cfg.te_ev, dtype=np.float64)
    last_alpha_ecdi_2d = np.full(grid.node_shape, ecdi_cfg.alpha_min, dtype=np.float64)
    last_flux_fluc_2d = np.zeros(grid.node_shape, dtype=np.float64)
    last_et_rms_2d = np.zeros(grid.node_shape, dtype=np.float64)
    last_ne_2d = np.zeros(grid.node_shape, dtype=np.float64)

    t_start = time.perf_counter()
    for step_idx in range(1, cfg.steps + 1):
        do_diag = (step_idx == 1) or (step_idx % diag_every == 0) or (step_idx == cfg.steps)
        res = engine.step(compute_diagnostics=do_diag)
        if not do_diag:
            continue

        assert res.diagnostics is not None
        diag = res.diagnostics
        last_step_res = res
        max_poisson_res = max(max_poisson_res, float(res.max_mode_residual_l2))
        for k in ("anode", "exit", "wall"):
            cum_abs_e[k] += int(res.absorbed_electrons[k])
            cum_abs_i[k] += int(res.absorbed_ions[k])

        # Exact 2D plasma moments on the same step
        ne_2d = engine.get_electron_density_2d()
        et_rms_2d = engine.get_e_theta_rms_2d(
            e_theta_cos=res.e_theta_cos, e_theta_sin=res.e_theta_sin
        )
        e_parts = engine.get_particles("electrons")
        i_parts = engine.get_particles("ions")
        te_2d, te_mean_ev = compute_electron_temperature_2d(
            grid, masks, e_parts, fallback_te_ev=cfg.te_ev
        )

        # Evaluate 2D Lafleur-Baalrud-Chabert Local ECDI closure on identical moments
        alpha_ecdi_2d = compute_local_ecdi_alpha_cpu(
            ne_2d,
            res.e_r_cos[0],
            res.e_z_cos[0],
            b_r,
            b_z,
            config=ecdi_cfg,
            ion_mass_kg=XENON_MASS_KG,
            t_e_ev=te_2d,
        )

        # Fluctuation-induced cross-field electron flux <delta n_e * delta E_theta>_theta / B
        flux_fluc_2d = np.where(
            masks.plasma_node & (b_mag >= ecdi_cfg.min_b_t),
            diag.ne_et_corr_2d / b_safe,
            0.0,
        )

        # Characteristic ExB drift speed and azimuthal spoke phase speed
        active_mag = masks.plasma_node & (ne_2d >= ecdi_cfg.min_density_per_m3) & (b_mag >= ecdi_cfg.min_b_t)
        if not np.any(active_mag):
            active_mag = masks.plasma_node & (ne_2d > 0.0) & (b_mag >= 1.0e-6)
        ne_vol_w = np.where(active_mag, geom_vol * ne_2d, 0.0)
        w_sum = float(np.sum(ne_vol_w))

        e_perp_2d = np.abs(res.e_r_cos[0] * b_z - res.e_z_cos[0] * b_r) / b_safe
        v_exb_mag_2d = e_perp_2d / b_safe
        v_exb_signed_2d = (res.e_z_cos[0] * b_r - res.e_r_cos[0] * b_z) / (b_safe * b_safe)
        v_exb_mean = (
            float(np.sum(ne_vol_w * v_exb_mag_2d) / w_sum)
            if w_sum > 0.0
            else float(np.mean(v_exb_mag_2d[masks.plasma_node]))
        )
        v_exb_signed_mean = (
            float(np.sum(ne_vol_w * v_exb_signed_2d) / w_sum)
            if w_sum > 0.0
            else 0.0
        )

        dom_m = int(diag.dominant_spoke_mode)
        if dom_m >= 1:
            mode_w_2d = geom_vol * (res.phi_cos[dom_m] ** 2 + res.phi_sin[dom_m] ** 2)
            mw_tot = float(np.sum(mode_w_2d))
            r_spoke = float(np.sum(mode_w_2d * r_grid_2d) / mw_tot) if mw_tot > 0.0 else 0.5 * grid.geometry.bore_radius_m
            m_eff_dom = float(dom_m) / cfg.sector_fraction
            v_phase = (2.0 * math.pi * float(diag.spoke_freq_hz) * r_spoke) / m_eff_dom
        else:
            r_spoke = 0.5 * grid.geometry.bore_radius_m
            v_phase = 0.0
        v_phase_over_exb = (abs(v_phase) / v_exb_mean) if v_exb_mean > 1.0e-6 else 0.0

        # Statistics of alpha_eff vs alpha_ecdi on the exact same active magnetized region
        alpha_eff_stats = _weighted_stats(diag.alpha_eff_2d, ne_vol_w, active_mag)
        alpha_ecdi_stats = _weighted_stats(alpha_ecdi_2d, ne_vol_w, active_mag)
        flux_abs_stats = _weighted_stats(np.abs(flux_fluc_2d), geom_vol, active_mag)
        flux_signed_mean = (
            float(np.sum(geom_vol * flux_fluc_2d) / max(float(np.sum(geom_vol)), 1.0e-30))
        )

        # Energy & canonical angular momentum ledger
        ke_e, pth_e, n_e_alive = compute_species_energy_and_p_theta(
            e_parts,
            charge_c=-ELEMENTARY_CHARGE_C,
            mass_kg=ELECTRON_MASS_KG,
            macro_weight=macro_weight,
            b_tesla=cfg.b_tesla,
            z_min_m=z_min_m,
            length_m=length_m,
            topology=cfg.b_topology,
            relativistic=True,
        )
        ke_i, pth_i, n_i_alive = compute_species_energy_and_p_theta(
            i_parts,
            charge_c=+ELEMENTARY_CHARGE_C,
            mass_kg=XENON_MASS_KG,
            macro_weight=macro_weight,
            b_tesla=cfg.b_tesla,
            z_min_m=z_min_m,
            length_m=length_m,
            topology=cfg.b_topology,
            relativistic=True,
        )
        w_es = float(np.sum(diag.mode_energies_j))
        e_tot = ke_e + ke_i + w_es
        pth_tot = pth_e + pth_i

        if step_idx >= half_step:
            late_count += 1
            late_alpha_eff_sum += diag.alpha_eff_2d
            late_alpha_ecdi_sum += alpha_ecdi_2d
            late_et_rms_sq_sum += et_rms_2d * et_rms_2d
            late_flux_fluc_sum += flux_fluc_2d
            late_ne_sum += ne_2d
            if prev_late_phi_c is not None and prev_late_phi_s is not None and prev_late_time_s is not None:
                dt_win = res.time_s - prev_late_time_s
                if dt_win > 0.0:
                    late_phase_time_s += dt_win
                    for m_idx in range(1, cfg.max_mode + 1):
                        c0 = prev_late_phi_c[m_idx]
                        s0 = prev_late_phi_s[m_idx]
                        c1 = res.phi_cos[m_idx]
                        s1 = res.phi_sin[m_idx]
                        re_ip = float(np.sum(geom_vol * (c0 * c1 + s0 * s1)))
                        im_ip = float(np.sum(geom_vol * (c0 * s1 - s0 * c1)))
                        if re_ip * re_ip + im_ip * im_ip > 1.0e-60:
                            late_phase_delta[m_idx] += float(np.arctan2(im_ip, re_ip))
            prev_late_phi_c = res.phi_cos.copy()
            prev_late_phi_s = res.phi_sin.copy()
            prev_late_time_s = float(res.time_s)

        last_te_2d = te_2d
        last_alpha_ecdi_2d = alpha_ecdi_2d
        last_flux_fluc_2d = flux_fluc_2d
        last_et_rms_2d = et_rms_2d
        last_ne_2d = ne_2d

        history.append(
            {
                "step": int(res.step),
                "time_ns": float(res.time_s * 1.0e9),
                "mode_energies_j": [float(v) for v in diag.mode_energies_j],
                "mode_power_l2": [float(v) for v in diag.mode_power_l2],
                "dominant_spoke_mode": dom_m,
                "spoke_energy_fraction": float(diag.spoke_energy_fraction),
                "spoke_freq_hz": float(diag.spoke_freq_hz),
                "mode_freq_hz": [float(v) for v in diag.mode_freq_hz],
                "r_spoke_m": float(r_spoke),
                "v_phase_m_per_s": float(v_phase),
                "v_exb_m_per_s": float(v_exb_mean),
                "v_exb_signed_m_per_s": float(v_exb_signed_mean),
                "v_phase_over_v_exb": float(v_phase_over_exb),
                "e_theta_rms_v_per_m": float(diag.e_theta_rms_v_per_m),
                "e_theta_max_v_per_m": float(diag.e_theta_max_v_per_m),
                "flux_fluc_signed_m2_s": float(flux_signed_mean),
                "flux_fluc_abs_mean_m2_s": float(flux_abs_stats["weighted_mean"]),
                "alpha_eff_mean": float(diag.alpha_eff_mean),
                "alpha_eff_p95": float(alpha_eff_stats["p95"]),
                "alpha_eff_max": float(alpha_eff_stats["max"]),
                "hall_param_eff": float(diag.hall_param_eff) if math.isfinite(diag.hall_param_eff) else None,
                "alpha_ecdi_mean": float(alpha_ecdi_stats["weighted_mean"]),
                "alpha_ecdi_p95": float(alpha_ecdi_stats["p95"]),
                "alpha_ecdi_max": float(alpha_ecdi_stats["max"]),
                "te_mean_ev": float(te_mean_ev),
                "ke_e_j": float(ke_e),
                "ke_i_j": float(ke_i),
                "w_es_j": float(w_es),
                "e_tot_j": float(e_tot),
                "p_theta_e": float(pth_e),
                "p_theta_i": float(pth_i),
                "p_theta_total": float(pth_tot),
                "electron_count": int(n_e_alive),
                "ion_count": int(n_i_alive),
                "max_poisson_residual_l2": float(res.max_mode_residual_l2),
            }
        )

    if wp is not None and engine.is_cuda:
        wp.synchronize_device(engine.device)
    elapsed_s = max(time.perf_counter() - t_start, 1.0e-9)

    assert last_step_res is not None and last_step_res.diagnostics is not None
    final_rec = history[-1]
    late_records = [h for h in history if h["step"] >= half_step] or history

    if late_count > 0:
        alpha_eff_late_2d = late_alpha_eff_sum / late_count
        alpha_ecdi_late_2d = late_alpha_ecdi_sum / late_count
        et_rms_late_2d = np.sqrt(late_et_rms_sq_sum / late_count)
        flux_fluc_late_2d = late_flux_fluc_sum / late_count
        ne_late_2d = late_ne_sum / late_count
    else:
        alpha_eff_late_2d = last_step_res.diagnostics.alpha_eff_2d
        alpha_ecdi_late_2d = last_alpha_ecdi_2d
        et_rms_late_2d = last_et_rms_2d
        flux_fluc_late_2d = last_flux_fluc_2d
        ne_late_2d = last_ne_2d

    active_late = masks.plasma_node & (ne_late_2d >= ecdi_cfg.min_density_per_m3) & (b_mag >= ecdi_cfg.min_b_t)
    if not np.any(active_late):
        active_late = masks.plasma_node & (ne_late_2d > 0.0) & (b_mag >= 1.0e-6)
    w_late = np.where(active_late, geom_vol * ne_late_2d, 0.0)

    late_eff_stats = _weighted_stats(alpha_eff_late_2d, w_late, active_late)
    late_ecdi_stats = _weighted_stats(alpha_ecdi_late_2d, w_late, active_late)
    spatial_pearson_r = _pearson_corr(alpha_eff_late_2d, alpha_ecdi_late_2d, active_late)
    alpha_mae = float(np.mean(np.abs(alpha_eff_late_2d[active_late] - alpha_ecdi_late_2d[active_late]))) if np.any(active_late) else 0.0

    # Aggregate modal energies and spoke metrics over the late window
    mode_energies_late = np.mean([h["mode_energies_j"] for h in late_records], axis=0)
    dom_mode_late = int(np.argmax(mode_energies_late[1:])) + 1 if cfg.max_mode >= 1 and float(np.max(mode_energies_late[1:])) > 0.0 else 0
    et_rms_series = [h["e_theta_rms_v_per_m"] for h in history]
    alpha_eff_series = [h["alpha_eff_mean"] for h in history]
    alpha_ecdi_series = [h["alpha_ecdi_mean"] for h in history]

    et_rms_init = float(et_rms_series[0])
    et_rms_peak = float(np.max(et_rms_series))
    et_rms_late = float(np.mean([h["e_theta_rms_v_per_m"] for h in late_records]))
    alpha_eff_late_mean = float(np.mean([h["alpha_eff_mean"] for h in late_records]))
    alpha_ecdi_late_mean = float(np.mean([h["alpha_ecdi_mean"] for h in late_records]))
    alpha_ratio = alpha_eff_late_mean / max(alpha_ecdi_late_mean, 1.0e-30)

    # Late-window unwrapped modal phase rotation frequency (avoids t=0 quasineutral phase jump)
    mode_freq_late_hz = np.zeros(cfg.max_mode + 1, dtype=np.float64)
    if late_phase_time_s > 0.0:
        for m_idx in range(1, cfg.max_mode + 1):
            mode_freq_late_hz[m_idx] = late_phase_delta[m_idx] / (2.0 * math.pi * late_phase_time_s)
        spoke_freq_hz = float(mode_freq_late_hz[dom_mode_late]) if dom_mode_late >= 1 else 0.0
    else:
        spoke_freq_hz = float(final_rec["spoke_freq_hz"])
        mode_freq_late_hz = np.asarray(final_rec["mode_freq_hz"], dtype=np.float64)

    r_spoke_late = float(np.mean([h["r_spoke_m"] for h in late_records]))
    if dom_mode_late >= 1:
        m_eff_late = float(dom_mode_late) / cfg.sector_fraction
        v_phase_late = (2.0 * math.pi * spoke_freq_hz * r_spoke_late) / m_eff_late
    else:
        v_phase_late = 0.0
    v_exb_late = float(np.mean([h["v_exb_m_per_s"] for h in late_records]))
    v_phase_over_exb_late = abs(v_phase_late) / max(v_exb_late, 1.0e-6)

    # Energy & canonical angular momentum ledger summary
    e_rel_change = (final_rec["e_tot_j"] - e_tot_0) / max(abs(e_tot_0), 1.0e-30)
    pth_scale = max(abs(pth_e0) + abs(pth_i0), 1.0e-30)
    pth_tot_rel_drift = (final_rec["p_theta_total"] - pth_tot_0) / pth_scale
    pth_e_transfer = final_rec["p_theta_e"] - pth_e0
    pth_i_transfer = final_rec["p_theta_i"] - pth_i0

    total_macro_particles = 2 * cfg.particles
    steps_per_sec = cfg.steps / elapsed_s
    ms_per_step = (elapsed_s / max(cfg.steps, 1)) * 1.0e3
    particle_steps_per_sec = (total_macro_particles * cfg.steps) / elapsed_s
    ns_per_particle_step = (elapsed_s * 1.0e9) / max(total_macro_particles * cfg.steps, 1)

    # Optional multi-GPU NCCL ensemble reduction + distributed 3D modal parity check
    multigpu_info: dict[str, Any] = {
        "requested_ranks": eff_ranks,
        "world_size": world_size,
        "rank": global_rank,
        "available_backends": discover_comm_backends(),
    }
    if comm is not None and world_size > 1:
        local_vec = np.array(
            [alpha_eff_late_mean, alpha_ecdi_late_mean, et_rms_late, abs(spoke_freq_hz)],
            dtype=np.float64,
        )
        reduced = comm.allreduce_sum(local_vec) / float(world_size)
        multigpu_info["comm_backend"] = comm.backend_name
        multigpu_info["ensemble_mean_alpha_eff"] = float(reduced[0])
        multigpu_info["ensemble_mean_alpha_ecdi"] = float(reduced[1])
        multigpu_info["ensemble_mean_e_theta_rms_v_per_m"] = float(reduced[2])
        multigpu_info["ensemble_mean_abs_spoke_freq_hz"] = float(reduced[3])
    if cfg.nccl_parity_check or eff_ranks > 1:
        rho_c_now, rho_s_now, _, _ = engine.deposit_modal_charge()
        multigpu_info["distributed_poisson_3d"] = run_distributed_modal_parity_probe(
            masks,
            max_mode=cfg.max_mode,
            sector_fraction=cfg.sector_fraction,
            rho_cos=rho_c_now,
            rho_sin=rho_s_now,
            potentials=BoundaryPotentials(anode_v=cfg.e_axial_v_m * length_m, exit_v=0.0),
            num_ranks=max(eff_ranks, 2) if cfg.nccl_parity_check else eff_ranks,
            comm_backend=cfg.comm_backend,
            communicator=comm,
        )

    # Optional 2D/3D modal field snapshot (.npz) for paper figure generation
    snapshot_saved: str | None = None
    if snapshot_path is not None and global_rank == 0:
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            snapshot_path,
            r_m=grid.r_m,
            z_m=grid.z_m,
            b_r_t=b_r,
            b_z_t=b_z,
            phi_cos=last_step_res.phi_cos,
            phi_sin=last_step_res.phi_sin,
            e_r_cos=last_step_res.e_r_cos,
            e_theta_cos=last_step_res.e_theta_cos,
            e_theta_sin=last_step_res.e_theta_sin,
            e_z_cos=last_step_res.e_z_cos,
            e_theta_rms_rz=et_rms_late_2d,
            ne_rz=ne_late_2d,
            te_ev_rz=last_te_2d,
            flux_fluc_rz=flux_fluc_late_2d,
            alpha_eff_rz=alpha_eff_late_2d,
            alpha_ecdi_rz=alpha_ecdi_late_2d,
            mode_energies_j=last_step_res.diagnostics.mode_energies_j,
            plasma_node=masks.plasma_node.astype(np.int8),
        )
        snapshot_saved = str(snapshot_path)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "hardware": collect_hardware_metadata(resolved_dev),
        "config": asdict(cfg),
        "derived_plasma_params": {
            "macro_weight": float(macro_weight),
            "v_anode_v": float(cfg.e_axial_v_m * length_m),
            "dr_mm": float(grid.dr_m * 1.0e3),
            "dz_mm": float(grid.dz_m * 1.0e3),
            "lambda_debye_mm": float(
                math.sqrt(EPSILON_0_F_PER_M * cfg.te_ev / (cfg.density_m3 * ELEMENTARY_CHARGE_C)) * 1.0e3
            ),
            "omega_pe_dt": float(
                math.sqrt(cfg.density_m3 * ELEMENTARY_CHARGE_C**2 / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG))
                * (cfg.dt_ps * 1.0e-12)
            ),
            "omega_ce_dt": float(
                (ELEMENTARY_CHARGE_C * cfg.b_tesla / ELECTRON_MASS_KG) * (cfg.dt_ps * 1.0e-12)
            ),
            "c_s_xe_m_per_s": float(math.sqrt(EV_J * cfg.te_ev / XENON_MASS_KG)),
            "total_time_ns": float(cfg.steps * cfg.dt_ps * 1.0e-3),
            "diagnostics_every": int(diag_every),
            "poisson_solver": engine.resolved_poisson_solver,
            "pcg_iters": int(engine._pcg_iters),
        },
        "cuda_graph": {
            "enabled": bool(engine.config.use_cuda_graph and engine.is_cuda),
            "captured": bool(engine.graph_captured),
            "capture_count": int(engine.graph_capture_count),
            "recapture_count": int(engine.graph_recapture_count),
            "launch_count": int(engine.graph_launch_count),
        },
        "performance": {
            "elapsed_s": float(elapsed_s),
            "steps": int(cfg.steps),
            "total_particles": int(total_macro_particles),
            "steps_per_sec": float(steps_per_sec),
            "ms_per_step": float(ms_per_step),
            "particle_steps_per_sec": float(particle_steps_per_sec),
            "ns_per_particle_step": float(ns_per_particle_step),
            "max_poisson_residual_l2": float(max_poisson_res),
        },
        "summary": {
            "prescribed_alpha": 0.0,
            "dominant_spoke_mode": int(dom_mode_late),
            "mode_energies_late_j": [float(v) for v in mode_energies_late],
            "mode_energies_final_j": list(final_rec["mode_energies_j"]),
            "spoke_energy_fraction_final": float(final_rec["spoke_energy_fraction"]),
            "spoke_freq_hz": float(spoke_freq_hz),
            "spoke_freq_khz": float(spoke_freq_hz * 1.0e-3),
            "spoke_freq_mhz": float(spoke_freq_hz * 1.0e-6),
            "mode_freq_late_hz": [float(v) for v in mode_freq_late_hz],
            "r_spoke_late_m": float(r_spoke_late),
            "v_phase_m_per_s": float(v_phase_late),
            "v_exb_m_per_s": float(v_exb_late),
            "v_phase_over_v_exb": float(v_phase_over_exb_late),
            "e_theta_rms_init_v_per_m": float(et_rms_init),
            "e_theta_rms_peak_v_per_m": float(et_rms_peak),
            "e_theta_rms_late_v_per_m": float(et_rms_late),
            "e_theta_rms_final_v_per_m": float(final_rec["e_theta_rms_v_per_m"]),
            "e_theta_growth_ratio": float(et_rms_peak / max(et_rms_init, 1.0e-12)),
            "flux_fluc_signed_final_m2_s": float(final_rec["flux_fluc_signed_m2_s"]),
            "flux_fluc_abs_mean_late_m2_s": float(
                np.mean([h["flux_fluc_abs_mean_m2_s"] for h in late_records])
            ),
            "alpha_eff_late_mean": float(alpha_eff_late_mean),
            "alpha_eff_final_mean": float(final_rec["alpha_eff_mean"]),
            "alpha_eff_peak": float(np.max(alpha_eff_series)),
            "alpha_eff_spatial_stats": late_eff_stats,
            "hall_param_eff_late": (
                float(1.0 / alpha_eff_late_mean) if alpha_eff_late_mean > 0.0 else None
            ),
            "alpha_ecdi_late_mean": float(alpha_ecdi_late_mean),
            "alpha_ecdi_final_mean": float(final_rec["alpha_ecdi_mean"]),
            "alpha_ecdi_spatial_stats": late_ecdi_stats,
            "alpha_ratio_eff_over_ecdi": float(alpha_ratio),
            "alpha_spatial_pearson_r": float(spatial_pearson_r),
            "alpha_spatial_mae": float(alpha_mae),
            "te_final_ev": float(final_rec["te_mean_ev"]),
            "absorbed_electrons_cumulative": cum_abs_e,
            "absorbed_ions_cumulative": cum_abs_i,
        },
        "ledger": {
            "e_tot_init_j": float(e_tot_0),
            "e_tot_final_j": float(final_rec["e_tot_j"]),
            "ke_e_init_j": float(ke_e0),
            "ke_e_final_j": float(final_rec["ke_e_j"]),
            "ke_i_init_j": float(ke_i0),
            "ke_i_final_j": float(final_rec["ke_i_j"]),
            "w_es_init_j": float(w_es_0),
            "w_es_final_j": float(final_rec["w_es_j"]),
            "e_tot_rel_change": float(e_rel_change),
            "p_theta_e_init": float(pth_e0),
            "p_theta_e_final": float(final_rec["p_theta_e"]),
            "p_theta_e_transfer": float(pth_e_transfer),
            "p_theta_i_init": float(pth_i0),
            "p_theta_i_final": float(final_rec["p_theta_i"]),
            "p_theta_i_transfer": float(pth_i_transfer),
            "p_theta_total_init": float(pth_tot_0),
            "p_theta_total_final": float(final_rec["p_theta_total"]),
            "p_theta_total_rel_drift": float(pth_tot_rel_drift),
            "electron_count_init": int(n_e0),
            "electron_count_final": int(final_rec["electron_count"]),
            "ion_count_init": int(n_i0),
            "ion_count_final": int(final_rec["ion_count"]),
        },
        "multigpu": multigpu_info,
        "snapshot_path": snapshot_saved,
        "history": history,
    }
    return payload


# ---------------------------------------------------------------------------
# Publication-Ready Markdown Report Formatter
# ---------------------------------------------------------------------------


def format_markdown_report(payload: dict[str, Any]) -> str:
    """Render a publication-grade Markdown summary of the 3D3V spokes campaign."""

    hw = payload["hardware"]
    cfg = payload["config"]
    derived = payload["derived_plasma_params"]
    cg = payload["cuda_graph"]
    perf = payload["performance"]
    s = payload["summary"]
    led = payload["ledger"]

    lines: list[str] = [
        "# Open-CFT 3D3V Azimuthal-Spoke & First-Principles Emergent Anomalous Transport Benchmark (E3)",
        "",
        f"- **Schema**: `{payload['schema_version']}`",
        f"- **Device / GPU**: `{hw['resolved_device']}` (`{hw['gpu_name']}`), Warp `{hw['warp']}`",
        f"- **Git**: `{hw['git_branch']}@{hw['git_commit']}` | **Timestamp (UTC)**: `{hw['timestamp_utc']}`",
        f"- **Grid / Modes**: `nr={cfg['nr']}`, `nz={cfg['nz']}`, `m = 0..{cfg['max_mode']}` "
        f"(`sector={cfg['sector_fraction']}`, shape order `{cfg['shape_order']}`)",
        f"- **Discharge**: `B0={cfg['b_tesla']:.4g} T` (`{cfg['b_topology']}`), "
        f"`E_z={cfg['e_axial_v_m']:.1f} V/m` (`V_a={derived['v_anode_v']:.1f} V`), "
        f"`n_0={cfg['density_m3']:.2e} m^-3`, `T_e0={cfg['te_ev']:.1f} eV`, "
        f"boundary=`{cfg['boundary_mode']}`, prescribed `alpha = 0` (first-principles 3D3V)",
        f"- **Resolution**: `N_p={perf['total_particles']:,}` (`{cfg['particles']:,}` e/i pairs), "
        f"`steps={cfg['steps']:,}`, `dt={cfg['dt_ps']:.2f} ps` (`T={derived['total_time_ns']:.3f} ns`), "
        f"`omega_pe*dt={derived['omega_pe_dt']:.3f}`, `omega_ce*dt={derived['omega_ce_dt']:.3f}`",
        "",
        "## 1. First-Principles 3D3V Emergent Transport (`alpha_eff`) vs 2D Local ECDI (`alpha_ecdi`)",
        "",
        "| Observable | 3D3V First-Principles (`alpha_eff`, 0 tunable) | 2D Local ECDI (`alpha_ecdi`, Lafleur 2016) | Comparison / Notes |",
        "|---|---:|---:|---|",
        f"| Late-window mean `alpha` | `{s['alpha_eff_late_mean']:.4e}` | `{s['alpha_ecdi_late_mean']:.4e}` | Ratio `alpha_eff / alpha_ecdi = {s['alpha_ratio_eff_over_ecdi']:.3f}` |",
        f"| Spatial p95 `alpha(r, z)` | `{s['alpha_eff_spatial_stats']['p95']:.4e}` | `{s['alpha_ecdi_spatial_stats']['p95']:.4e}` | Spatial Pearson `r = {s['alpha_spatial_pearson_r']:+.3f}` |",
        f"| Spatial max `alpha(r, z)` | `{s['alpha_eff_spatial_stats']['max']:.4e}` | `{s['alpha_ecdi_spatial_stats']['max']:.4e}` | Spatial MAE `= {s['alpha_spatial_mae']:.4e}` |",
        f"| Effective Hall parameter `1 / alpha` | `{s['hall_param_eff_late']:.2f}` | `{(1.0 / max(s['alpha_ecdi_late_mean'], 1e-30)):.2f}` | `T_e(end) = {s['te_final_ev']:.2f} eV` |",
        "",
        "## 2. Azimuthal Spoke Spectrum, Rotation Frequency & Fluctuation Flux",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Dominant spoke mode `m*` | `m = {s['dominant_spoke_mode']}` |",
        f"| Spoke rotation frequency `f_spoke` | `{s['spoke_freq_mhz']:+.4f} MHz` (`{s['spoke_freq_khz']:+.2f} kHz`) |",
        f"| Azimuthal phase velocity `v_phase` | `{s['v_phase_m_per_s']:+.3e} m/s` |",
        f"| Characteristic `E x B` drift speed `v_ExB` | `{s['v_exb_m_per_s']:.3e} m/s` (`|v_phase| / v_ExB = {s['v_phase_over_v_exb']:.3f}`) |",
        f"| `E_theta_rms` (init -> peak -> late) | `{s['e_theta_rms_init_v_per_m']:.3e}` -> `{s['e_theta_rms_peak_v_per_m']:.3e}` -> `{s['e_theta_rms_late_v_per_m']:.3e} V/m` |",
        f"| Spoke electrostatic energy fraction `W_{{m>=1}}/W_tot` | `{s['spoke_energy_fraction_final']:.4e}` |",
        f"| Fluctuation flux `|<dn_e dE_theta>/B|` (late mean) | `{s['flux_fluc_abs_mean_late_m2_s']:.3e} m^-2 s^-1` |",
        "",
        "### Modal Electrostatic Energy Spectrum `W_m` (Late-Window Mean vs Final)",
        "",
        "| Azimuthal Mode `m` | Late-Window Mean `W_m` [J] | Final `W_m` [J] | Fraction of Total `W_ES` |",
        "|---:|---:|---:|---:|",
    ]
    w_tot_late = max(float(sum(s["mode_energies_late_j"])), 1.0e-30)
    for m_idx, (w_l, w_f) in enumerate(zip(s["mode_energies_late_j"], s["mode_energies_final_j"], strict=True)):
        lines.append(f"| `m = {m_idx}` | `{w_l:.4e}` | `{w_f:.4e}` | `{100.0 * w_l / w_tot_late:.3f}%` |")

    lines.extend(
        [
            "",
            "## 3. Canonical Angular Momentum, Energy Ledger & CUDA Graph Telemetry",
            "",
            "| Check / Metric | Value |",
            "|---|---:|",
            f"| Total energy `E_tot` (init -> final) | `{led['e_tot_init_j']:.4e}` -> `{led['e_tot_final_j']:.4e} J` (`rel_change = {led['e_tot_rel_change']:+.3e}`) |",
            f"| Electron `P_theta` transfer (wave torque) | `{led['p_theta_e_transfer']:+.4e} kg m^2/s` |",
            f"| Total plasma `P_theta` relative drift | `{led['p_theta_total_rel_drift']:+.4e}` |",
            f"| Alive particles (e / i, final) | `{led['electron_count_final']:,}` / `{led['ion_count_final']:,}` |",
            f"| CUDA Graph capture / recaptures / launches | `{cg['capture_count']}` / `{cg['recapture_count']}` / `{cg['launch_count']}` (enabled=`{cg['enabled']}`) |",
            f"| Throughput | `{perf['steps_per_sec']:.2f} steps/s` (`{perf['ms_per_step']:.3f} ms/step`, `{perf['ns_per_particle_step']:.2f} ns/p-step`) |",
            f"| Max 3D modal Poisson L2 residual | `{perf['max_poisson_residual_l2']:.3e}` |",
            "",
        ]
    )
    if payload["snapshot_path"]:
        lines.append(f"- **2D/3D Modal Field Snapshot**: `{payload['snapshot_path']}`")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Open-CFT Paper Benchmark E3: GPU 3D3V Azimuthal-Spoke & First-Principles "
            "Emergent Anomalous Transport (alpha_eff vs 2D Local ECDI)"
        )
    )
    parser.add_argument("--nr", type=int, default=None, help="Radial cells (default: 24, --quick: 12)")
    parser.add_argument("--nz", type=int, default=None, help="Axial cells (default: 48, --quick: 24)")
    parser.add_argument("--max-mode", type=int, default=4, help="Max azimuthal Fourier mode M_max (default: 4)")
    parser.add_argument(
        "--particles",
        type=int,
        default=None,
        help="Number of electron-ion macro-particle pairs (default: 48000, --quick: 4096)",
    )
    parser.add_argument("--steps", type=int, default=None, help="Time steps (default: 2000, --quick: 80)")
    parser.add_argument("--dt-ps", type=float, default=5.0, help="Time step in picoseconds (default: 5.0)")
    parser.add_argument("--b-tesla", type=float, default=0.05, help="Peak magnetic field B0 in Tesla (default: 0.05)")
    parser.add_argument(
        "--e-axial-v-m",
        type=float,
        default=15_000.0,
        help="Applied axial electric field E_z in V/m (default: 15000.0)",
    )
    parser.add_argument("--radius-mm", type=float, default=4.0, help="Channel bore radius in mm (default: 4.0)")
    parser.add_argument("--length-mm", type=float, default=8.0, help="Channel length in mm (default: 8.0)")
    parser.add_argument("--density-m3", type=float, default=5.0e16, help="Initial plasma density in m^-3")
    parser.add_argument("--te-ev", type=float, default=10.0, help="Initial electron temperature in eV")
    parser.add_argument("--ti-ev", type=float, default=0.5, help="Initial Xenon ion temperature in eV")
    parser.add_argument(
        "--seed-perturbation",
        type=float,
        default=0.03,
        help="Small quasineutral multi-mode density seed amplitude (default: 0.03; 0.0 for pure PIC shot noise)",
    )
    parser.add_argument(
        "--b-topology",
        choices=["cusp", "uniform_bz"],
        default="cusp",
        help="Axisymmetric magnetic topology (default: cusp)",
    )
    parser.add_argument(
        "--boundary-mode",
        choices=["reflecting", "cathode_replenish", "absorbing"],
        default="reflecting",
        help="Particle boundary condition (default: reflecting; use cathode_replenish for long open discharges)",
    )
    parser.add_argument("--shape-order", type=int, choices=[1, 2], default=1, help="CIC (1) or TSC (2)")
    parser.add_argument("--sector-fraction", type=float, default=1.0, help="Azimuthal sector fraction in (0, 1]")
    parser.add_argument("--diagnostics-every", type=int, default=0, help="Diagnostic interval (0 = auto)")
    parser.add_argument("--pcg-iters", type=int, default=0, help="Fixed GPU PCG iterations (0 = auto)")
    parser.add_argument("--poisson-rtol", type=float, default=1.0e-11, help="Modal Poisson relative residual tolerance")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture")
    parser.add_argument("--mcc-freq-hz", type=float, default=0.0, help="Optional isotropic electron-neutral MCC freq [Hz]")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--quick", action="store_true", help="Fast verification preset (<10 s on GPU/CPU)")
    parser.add_argument("--ranks", type=int, default=1, help="Number of ranks for multi-GPU / NCCL runs")
    parser.add_argument(
        "--comm-backend",
        choices=["auto", "nccl", "gloo", "local", "cupy_nccl"],
        default="auto",
        help="Communicator backend for multi-GPU runs",
    )
    parser.add_argument(
        "--nccl-parity-check",
        action="store_true",
        help="Run DistributedAzimuthalPoisson3D parity check across axial slabs",
    )
    parser.add_argument("--output-json", type=str, default=None, help="Path to write structured JSON report")
    parser.add_argument("--output-md", type=str, default=None, help="Path to write publication Markdown table")
    parser.add_argument(
        "--output-snapshot",
        type=str,
        default=None,
        help="Optional .npz path to save 2D/3D modal field & alpha_eff/alpha_ecdi snapshots",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> SpokesCampaignConfig:
    if args.quick:
        nr = 12 if args.nr is None else int(args.nr)
        nz = 24 if args.nz is None else int(args.nz)
        particles = 4_096 if args.particles is None else int(args.particles)
        steps = 80 if args.steps is None else int(args.steps)
    else:
        nr = 24 if args.nr is None else int(args.nr)
        nz = 48 if args.nz is None else int(args.nz)
        particles = 48_000 if args.particles is None else int(args.particles)
        steps = 2_000 if args.steps is None else int(args.steps)

    return SpokesCampaignConfig(
        nr=nr,
        nz=nz,
        max_mode=int(args.max_mode),
        particles=particles,
        steps=steps,
        dt_ps=float(args.dt_ps),
        b_tesla=float(args.b_tesla),
        e_axial_v_m=float(args.e_axial_v_m),
        radius_mm=float(args.radius_mm),
        length_mm=float(args.length_mm),
        density_m3=float(args.density_m3),
        te_ev=float(args.te_ev),
        ti_ev=float(args.ti_ev),
        seed_perturbation=float(args.seed_perturbation),
        b_topology=args.b_topology,
        boundary_mode=args.boundary_mode,
        shape_order=args.shape_order,
        sector_fraction=float(args.sector_fraction),
        diagnostics_every=int(args.diagnostics_every),
        pcg_iters=int(args.pcg_iters),
        poisson_rtol=float(args.poisson_rtol),
        use_cuda_graph=not bool(args.no_cuda_graph),
        mcc_freq_hz=float(args.mcc_freq_hz),
        device=str(args.device),
        seed=int(args.seed),
        quick=bool(args.quick),
        ranks=int(args.ranks),
        comm_backend=args.comm_backend,
        nccl_parity_check=bool(args.nccl_parity_check),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    snap_path = Path(args.output_snapshot) if args.output_snapshot else None

    payload = run_spokes_campaign(cfg, snapshot_path=snap_path)
    md_text = format_markdown_report(payload)

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        if args.output_json:
            out_json = Path(args.output_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if args.output_md:
            out_md = Path(args.output_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(md_text, encoding="utf-8")
        print(md_text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
