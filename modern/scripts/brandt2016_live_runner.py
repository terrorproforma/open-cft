"""Resumable, checkpointed, live-telemetry RTX 5090 runner for Brandt et al. (2016)
micro-HEMPT full-physics L-shaped free-space plume with self-consistent GPU Xe+/Xe2+/Xe3+.

Supports:
  - Fresh start or seamless resume (--resume) from any atomic checkpoint (.npz)
  - Live Pause / Resume / Stop / Save-Checkpoint / Extend target_us via control.json
  - Real-time engineering telemetry (thrust, Isp, Id, eta_a, theta_90, Xe+/Xe2+/Xe3+ shares)
  - Periodic 2D field & velocity snapshots for the live ANSYS/COMSOL-grade workbench UI
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional in CPU-only environments
    wp = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
MODERN = REPO_ROOT / "modern"
sys.path.insert(0, str(MODERN / "src"))
sys.path.insert(0, str(MODERN))

from cft_revival.pic2d.coulomb import CoulombConfig  # noqa: E402
from cft_revival.pic2d.cross_sections_xe import CollisionSetConfig  # noqa: E402
from cft_revival.pic2d.mesh import build_mesh_masks  # noqa: E402
from cft_revival.pic2d.models import (  # noqa: E402
    ELEMENTARY_CHARGE_C,
    EV_J,
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    FieldSchemeConfig,
    Grid2D,
    ParticleArrays,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.neutrals_spatial import (  # noqa: E402
    MetastableConfig,
    NeutralParticles,
    SpatialNeutralConfig,
    SpatialNeutralState,
    knudsen_profile_per_m3,
)
from cft_revival.pic2d.see import SEEConfig  # noqa: E402
from cft_revival.pic2d.sensitivity import ANOMALOUS_MODEL_ROTATION, AnomalousCollisionConfig  # noqa: E402
from cft_revival.pic2d.simulation import (  # noqa: E402
    CathodeConfig,
    MCCConfig,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
    SimulationState,
)
from cft_revival.pic2d.xe2_physics import Xe2PlusConfig  # noqa: E402
from experiments.pic2d_external_validation_v0 import fields as brandt_fields  # noqa: E402
from experiments.pic2d_external_validation_v0.geometry import CONFIG_ID, PicMapping  # noqa: E402

MU0 = 4.0e-7 * np.pi
G0 = 9.80665

# Brandt et al. (2016) published reference anchors (400 V anode, 14x1.5 mm Al2O3, 0.35 sccm Xe)
BRANDT_ANCHORS_PHI = [
    {"z_mm": 0.0, "phi_v": 400.0},
    {"z_mm": 2.63, "phi_v": 398.0},
    {"z_mm": 4.5, "phi_v": 397.0},
    {"z_mm": 8.37, "phi_v": 395.0},
    {"z_mm": 10.5, "phi_v": 388.0},
    {"z_mm": 14.0, "phi_v": 352.0},
    {"z_mm": 16.3, "phi_v": 52.0},
    {"z_mm": 20.0, "phi_v": 0.0},
]
# Brandt et al. (2016) exact Xe mass flow: 0.27 sccm = 1.1e17 atoms/s = 2.40e-8 kg/s (17.62 mA eq.)
BRANDT_MDOT_KG_S = 1.1e17 * XENON_MASS_KG
BRANDT_FEED_A = 1.1e17 * ELEMENTARY_CHARGE_C
ANODE_V = 400.0


def _json_safe(obj: Any) -> Any:
    """Recursively replace non-finite floats with None for strict JSON output."""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_safe(payload), separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _ds(arr: np.ndarray, sr: int = 1, sz: int = 2, sci: bool = False) -> list[list[float]]:
    sub = np.asarray(arr[::sr, ::sz], dtype=np.float64)
    sub = np.where(np.isfinite(sub), sub, 0.0)
    if sci:
        return [[float(f"{v:.4g}") for v in row] for row in sub]
    return [[round(float(v), 3) for v in row] for row in sub]


def _psi_from_bz(grid: Grid2D, bz: np.ndarray) -> np.ndarray:
    r_col = grid.r_m[:, None]
    bz_r = bz * r_col
    psi = np.zeros_like(bz)
    psi[1:, :] = np.cumsum(0.5 * (bz_r[:-1, :] + bz_r[1:, :]) * grid.dr_m, axis=0)
    return psi


def _save_checkpoint(ckpt_dir: Path, state: SimulationState, b1_b3: dict[str, Any] | None = None) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out = ckpt_dir / f"ckpt_step_{state.step:07d}.npz"
    tmp = ckpt_dir / f"ckpt_step_{state.step:07d}.tmp.npz"
    e = state.electrons
    i = state.ions
    q = np.ones(i.count, dtype=np.int32) if i.charge_state is None else i.charge_state
    payload: dict[str, Any] = {
        "step": np.int64(state.step),
        "time_s": np.float64(state.time_s),
        "injection_carry": np.float64(state.injection_carry),
        "cumulative_json": np.array(json.dumps(state.cumulative)),
        "e_r": e.r_m, "e_z": e.z_m, "e_vr": e.vr_m_per_s, "e_vt": e.vt_m_per_s, "e_vz": e.vz_m_per_s,
        "i_r": i.r_m, "i_z": i.z_m, "i_vr": i.vr_m_per_s, "i_vt": i.vt_m_per_s, "i_vz": i.vz_m_per_s,
        "i_q": q,
        "surface_charge": state.surface_charge_c,
        "phi": state.phi_v,
    }
    if e.weight_mult is not None:
        payload["e_w"] = e.weight_mult
    if i.weight_mult is not None:
        payload["i_w"] = i.weight_mult
    if b1_b3:
        if "ecdi_alpha_node" in b1_b3:
            payload["ecdi_alpha_node"] = np.asarray(b1_b3["ecdi_alpha_node"], dtype=np.float64)
        if "sputter_eroded_vol_col" in b1_b3:
            payload["sputter_eroded_vol_col"] = np.asarray(b1_b3["sputter_eroded_vol_col"], dtype=np.float64)
        if "sputter_impacts_col" in b1_b3:
            payload["sputter_impacts_col"] = np.asarray(b1_b3["sputter_impacts_col"], dtype=np.float64)
        if "sputter_start_time_s" in b1_b3:
            payload["sputter_start_time_s"] = np.float64(b1_b3["sputter_start_time_s"])
        if "external_circuit_state" in b1_b3:
            payload["external_circuit_json"] = np.array(json.dumps(b1_b3["external_circuit_state"]))
        if "cathode_plume_state" in b1_b3:
            payload["cathode_plume_json"] = np.array(json.dumps(_json_safe(b1_b3["cathode_plume_state"])))
        if "wall_surface_state" in b1_b3:
            payload["wall_surface_json"] = np.array(json.dumps(_json_safe(b1_b3["wall_surface_state"])))
    if state.neutral_particles is not None:
        ns = state.neutral_particles
        np_p = ns.particles
        payload["has_spatial_neutrals"] = np.int8(1)
        payload["n_r"] = np_p.r_m
        payload["n_z"] = np_p.z_m
        payload["n_vr"] = np_p.vr_m_per_s
        payload["n_vt"] = np_p.vt_m_per_s
        payload["n_vz"] = np_p.vz_m_per_s
        payload["n_w"] = np_p.weight
        payload["n_state"] = np_p.state
        for key, arr in zip(SpatialNeutralState.CELL_ARRAY_KEYS, ns.cell_arrays()):
            payload[f"nc_{key}"] = arr
        payload["n_time_s"] = np.float64(ns.neutral_time_s)
        payload["n_substeps"] = np.int64(ns.substeps)
    np.savez(tmp, **payload)
    os.replace(tmp, out)
    # Keep last 8 full particle checkpoints + every 100k milestone to avoid filling disk
    ckpts = sorted(ckpt_dir.glob("ckpt_step_*.npz"))
    if len(ckpts) > 10:
        for old in ckpts[:-8]:
            try:
                step_num = int(old.stem.split("_")[-1])
                if step_num % 100_000 != 0:
                    old.unlink(missing_ok=True)
            except Exception:
                pass
    return out


def _load_latest_checkpoint(ckpt_dir: Path) -> tuple[SimulationState, Path, dict[str, Any]] | None:
    if not ckpt_dir.exists():
        return None
    ckpts = sorted(ckpt_dir.glob("ckpt_step_*.npz"))
    if not ckpts:
        return None
    latest = ckpts[-1]
    d = np.load(latest, allow_pickle=False)
    e_w = d["e_w"] if "e_w" in d else None
    i_w = d["i_w"] if "i_w" in d else None
    electrons = ParticleArrays(d["e_r"], d["e_z"], d["e_vr"], d["e_vt"], d["e_vz"], weight_mult=e_w)
    ions = ParticleArrays(d["i_r"], d["i_z"], d["i_vr"], d["i_vt"], d["i_vz"], charge_state=d["i_q"], weight_mult=i_w)
    cum = json.loads(str(d["cumulative_json"].item()))
    ns_state = None
    if "has_spatial_neutrals" in d and int(d["has_spatial_neutrals"].item()) == 1:
        n_parts = NeutralParticles(d["n_r"], d["n_z"], d["n_vr"], d["n_vt"], d["n_vz"], d["n_w"], d["n_state"])
        cell_arrs = [np.asarray(d[f"nc_{key}"], dtype=np.float64) for key in SpatialNeutralState.CELL_ARRAY_KEYS]
        ns_state = SpatialNeutralState(
            n_parts, *cell_arrs,
            neutral_time_s=float(d["n_time_s"].item()),
            substeps=int(d["n_substeps"].item()),
        )
    st = SimulationState(
        step=int(d["step"].item()),
        time_s=float(d["time_s"].item()),
        electrons=electrons,
        ions=ions,
        surface_charge_c=np.asarray(d["surface_charge"], dtype=np.float64),
        phi_v=np.asarray(d["phi"], dtype=np.float64),
        injection_carry=float(d["injection_carry"].item()),
        cumulative={str(k): float(v) for k, v in cum.items()},
        neutral_particles=ns_state,
    )
    b1_b3: dict[str, Any] = {}
    if "ecdi_alpha_node" in d:
        b1_b3["ecdi_alpha_node"] = np.asarray(d["ecdi_alpha_node"], dtype=np.float64)
    if "sputter_eroded_vol_col" in d:
        b1_b3["sputter_eroded_vol_col"] = np.asarray(d["sputter_eroded_vol_col"], dtype=np.float64)
    if "sputter_impacts_col" in d:
        b1_b3["sputter_impacts_col"] = np.asarray(d["sputter_impacts_col"], dtype=np.float64)
    if "sputter_start_time_s" in d:
        b1_b3["sputter_start_time_s"] = float(d["sputter_start_time_s"].item())
    if "external_circuit_json" in d:
        b1_b3["external_circuit_state"] = json.loads(str(d["external_circuit_json"].item()))
    if "cathode_plume_json" in d:
        b1_b3["cathode_plume_state"] = json.loads(str(d["cathode_plume_json"].item()))
    if "wall_surface_json" in d:
        b1_b3["wall_surface_state"] = json.loads(str(d["wall_surface_json"].item()))
    return st, latest, b1_b3


def _read_control(ctrl_path: Path, default_target_us: float) -> dict[str, Any]:
    if not ctrl_path.exists():
        data = {"command": "run", "target_us": default_target_us}
        _atomic_write_json(ctrl_path, data)
        return data
    try:
        data = json.loads(ctrl_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"command": "run", "target_us": default_target_us}
        data.setdefault("command", "run")
        data.setdefault("target_us", default_target_us)
        return data
    except Exception:
        return {"command": "run", "target_us": default_target_us}


def _compute_snapshot_and_metrics(
    *,
    grid: Grid2D,
    masks: Any,
    b_r: np.ndarray,
    b_z: np.ndarray,
    b_mag: np.ndarray,
    psi: np.ndarray,
    state: SimulationState,
    diag: dict[str, np.ndarray],
    macro_weight: float,
    prev_cum: dict[str, float],
    prev_time_s: float,
    steps_per_s: float,
    ms_per_step: float,
    omega_pe_dt: float,
    cathode_box: dict[str, Any],
    anode_v: float,
    mdot_kg_s: float,
    feed_a: float,
    cusp_planes_mm: list[float],
    cusp_labels: list[str],
    sr: int = 1,
    sz: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract live propulsion metrics, multi-species GPU distributions, and 2D field snapshot."""
    geom = grid.geometry
    phi = np.asarray(diag["phi_v"], dtype=np.float64)
    n_e = np.asarray(diag["n_e_per_m3"], dtype=np.float64)
    n_i_tot = np.asarray(diag["n_i_per_m3"], dtype=np.float64)
    t_e = np.asarray(diag["t_e_ev"], dtype=np.float64)
    s_iz = np.asarray(diag["ionization_rate_per_m3_s"], dtype=np.float64)
    er = -np.gradient(phi, grid.dr_m, axis=0)
    ez = -np.gradient(phi, grid.dz_m, axis=1)
    e_mag_kvm = np.hypot(er, ez) * 1e-3
    # Plasma beta = n_e k T_e / (B^2 / 2 mu0)
    p_th = n_e * np.maximum(t_e, 0.0) * EV_J
    p_mag = np.maximum(b_mag * b_mag / (2.0 * MU0), 1e-12)
    beta_plasma = np.where(masks.plasma_node, p_th / p_mag, 0.0)

    ions = state.ions
    q_arr = np.ones(ions.count, dtype=np.int32) if ions.charge_state is None else ions.charge_state
    w_i = np.ones(ions.count, dtype=np.float64) if ions.weight_mult is None else np.asarray(ions.weight_mult, dtype=np.float64)
    n_xe1 = int(round(float(np.sum(w_i[q_arr == 1]))))
    n_xe2 = int(round(float(np.sum(w_i[q_arr == 2]))))
    n_xe3 = int(round(float(np.sum(w_i[q_arr >= 3]))))
    w_i_sum = float(np.sum(w_i))
    n_i_live = max(w_i_sum, 1.0)
    mean_q = float(np.sum(q_arr * w_i) / w_i_sum) if w_i_sum > 0.0 else 1.0

    # 2D per-species density maps (n_xe1, n_xe2, n_xe3) directly from live GPU ion coordinates!
    nr, nz = grid.cell_shape
    r_edges = grid.r_m
    cell_vol = np.broadcast_to((np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2) * grid.dz_m)[:, None], (nr, nz))
    n_sp = {1: np.zeros((nr, nz), dtype=np.float64), 2: np.zeros((nr, nz), dtype=np.float64), 3: np.zeros((nr, nz), dtype=np.float64)}
    if ions.count > 0:
        ir_c = np.clip((ions.r_m / grid.dr_m).astype(np.int32), 0, nr - 1)
        iz_c = np.clip(((ions.z_m - geom.z_min_m) / grid.dz_m).astype(np.int32), 0, nz - 1)
        for qv in (1, 2, 3):
            m = (q_arr == qv) if qv < 3 else (q_arr >= 3)
            if np.any(m):
                np.add.at(n_sp[qv], (ir_c[m], iz_c[m]), macro_weight * w_i[m])
                n_sp[qv] /= np.maximum(cell_vol, 1e-30)

    # Pad cell-centered species densities to node shape for uniform viewer indexing
    def _cell_to_node(c_arr: np.ndarray) -> np.ndarray:
        out = np.zeros(grid.node_shape, dtype=np.float64)
        out[:-1, :-1] = c_arr
        out[-1, :-1] = c_arr[-1, :]
        out[:, -1] = out[:, -2]
        return np.where(masks.plasma_node, out, 0.0)

    n_xe1_map = _cell_to_node(n_sp[1])
    n_xe2_map = _cell_to_node(n_sp[2])
    n_xe3_map = _cell_to_node(n_sp[3])

    # 2D live ion velocity vector field (vz, vr, |v|) directly from live GPU ion macro-particles
    v_nr, v_nz = 34, 102
    sum_vz = np.zeros((v_nr, v_nz), dtype=np.float64)
    sum_vr = np.zeros((v_nr, v_nz), dtype=np.float64)
    sum_spd = np.zeros((v_nr, v_nz), dtype=np.float64)
    sum_q = np.zeros((v_nr, v_nz), dtype=np.float64)
    cnt_v = np.zeros((v_nr, v_nz), dtype=np.int64)
    spd_i = np.zeros(ions.count, dtype=np.float64)
    if ions.count > 0:
        spd_i = np.sqrt(ions.vr_m_per_s**2 + ions.vt_m_per_s**2 + ions.vz_m_per_s**2)
        ir_v = np.clip((ions.r_m / geom.max_radius_m * v_nr).astype(np.int32), 0, v_nr - 1)
        iz_v = np.clip(((ions.z_m - geom.z_min_m) / geom.length_m * v_nz).astype(np.int32), 0, v_nz - 1)
        np.add.at(sum_vz, (ir_v, iz_v), ions.vz_m_per_s)
        np.add.at(sum_vr, (ir_v, iz_v), ions.vr_m_per_s)
        np.add.at(sum_spd, (ir_v, iz_v), spd_i)
        np.add.at(sum_q, (ir_v, iz_v), q_arr)
        np.add.at(cnt_v, (ir_v, iz_v), 1)
    mean_vz_kms = np.where(cnt_v >= 2, sum_vz / np.maximum(cnt_v, 1) * 1e-3, 0.0)
    mean_vr_kms = np.where(cnt_v >= 2, sum_vr / np.maximum(cnt_v, 1) * 1e-3, 0.0)
    mean_spd_kms = np.where(cnt_v >= 2, sum_spd / np.maximum(cnt_v, 1) * 1e-3, 0.0)
    mean_q_v = np.where(cnt_v >= 2, sum_q / np.maximum(cnt_v, 1), 1.0)
    r_v_grid = (np.arange(v_nr) + 0.5) / v_nr * geom.max_radius_m
    z_v_grid = geom.z_min_m + (np.arange(v_nz) + 0.5) / v_nz * geom.length_m

    # Upsample ion speed to node grid for smooth heatmap overlay
    ir_map = np.clip((grid.r_m / geom.max_radius_m * v_nr).astype(np.int32), 0, v_nr - 1)
    iz_map = np.clip(((grid.z_m - geom.z_min_m) / geom.length_m * v_nz).astype(np.int32), 0, v_nz - 1)
    ion_speed_node = np.where(masks.plasma_node, mean_spd_kms[np.ix_(ir_map, iz_map)], 0.0)

    # Quiver arrows (11 x 26 visual grid, upper half; UI mirrors to -r)
    q_r_idx = np.linspace(1, v_nr - 2, 11).astype(int)
    q_z_idx = np.linspace(2, v_nz - 2, 26).astype(int)
    quiver = []
    for ir in q_r_idx:
        for iz in q_z_idx:
            if cnt_v[ir, iz] >= 2 and mean_spd_kms[ir, iz] > 0.2:
                if z_v_grid[iz] <= geom.z_max_m and r_v_grid[ir] > geom.wall_radius_m(float(z_v_grid[iz])):
                    continue
                quiver.append({
                    "z": round(float(z_v_grid[iz] * 1e3), 2),
                    "r": round(float(r_v_grid[ir] * 1e3), 2),
                    "vz": round(float(mean_vz_kms[ir, iz]), 2),
                    "vr": round(float(mean_vr_kms[ir, iz]), 2),
                    "s": round(float(mean_spd_kms[ir, iz]), 2),
                    "q": round(float(mean_q_v[ir, iz]), 2),
                })

    # Live GPU propulsion metrics from recent interval ledger + plume ion momentum flux
    dt_win = max(state.time_s - prev_time_s, 1e-15)
    cum = state.cumulative
    d_anode_e = max(0.0, cum.get("anode_electrons", 0.0) - prev_cum.get("anode_electrons", 0.0))
    d_anode_i = max(0.0, cum.get("anode_ions", 0.0) - prev_cum.get("anode_ions", 0.0))
    i_anode_a = max((d_anode_e - d_anode_i) * ELEMENTARY_CHARGE_C * macro_weight / dt_win, 0.0)
    d_exit_i = max(0.0, cum.get("exit_ions", 0.0) - prev_cum.get("exit_ions", 0.0))
    d_pz_exit_i = max(0.0, cum.get("pz_exit_ions", 0.0) - prev_cum.get("pz_exit_ions", 0.0))
    # Exit-boundary thrust (exact momentum flux exiting far-field boundary during interval)
    thrust_boundary_n = d_pz_exit_i / dt_win

    # Also compute instantaneous plume cross-section thrust flux downstream of exit plane
    z_plume_len = geom.domain_z_max_m - geom.z_max_m
    slab_z0 = geom.z_max_m + 0.35 * z_plume_len
    slab_z1 = geom.z_max_m + 0.85 * z_plume_len
    slab_dz = max(slab_z1 - slab_z0, 1e-4)
    in_slab = (ions.z_m >= slab_z0) & (ions.z_m <= slab_z1) & (ions.vz_m_per_s > 0.0)
    thrust_slab_sp = {1: 0.0, 2: 0.0, 3: 0.0}
    curr_slab_sp = {1: 0.0, 2: 0.0, 3: 0.0}
    for qv in (1, 2, 3):
        m = in_slab & ((q_arr == qv) if qv < 3 else (q_arr >= 3))
        if np.any(m):
            vz_m = ions.vz_m_per_s[m]
            wm = w_i[m]
            # Axial momentum flux integral over slab dz: (m W / dz) * sum(w_i * vz^2)
            thrust_slab_sp[qv] = float(XENON_MASS_KG * macro_weight / slab_dz * np.sum(wm * vz_m * vz_m))
            curr_slab_sp[qv] = float(qv * ELEMENTARY_CHARGE_C * macro_weight / slab_dz * np.sum(wm * vz_m))
    thrust_slab_n = sum(thrust_slab_sp.values())
    thrust_n = thrust_boundary_n if d_exit_i >= 50 else max(thrust_boundary_n, thrust_slab_n)
    i_beam_a = sum(curr_slab_sp.values())
    isp_s = thrust_n / (mdot_kg_s * G0)
    mass_util_pct = min(100.0, 100.0 * i_beam_a / feed_a)
    power_w = max(anode_v * i_anode_a, 1e-9)
    anode_eff_pct = min(100.0, 100.0 * (thrust_n * thrust_n) / (2.0 * mdot_kg_s * power_w)) if i_anode_a > 1e-6 else 0.0

    # Live GPU species exit speed distributions (plume ions past exit + 20% plume length)
    plume_m = (ions.z_m > geom.z_max_m + 0.22 * z_plume_len) & (ions.vz_m_per_s > 0.0)
    beam_isp_s = float(np.sum(w_i[plume_m] * ions.vz_m_per_s[plume_m]) / max(float(np.sum(w_i[plume_m])), 1e-30) / G0) if np.any(plume_m) else 0.0
    sp_vel = {}
    for qv in (1, 2, 3):
        m = plume_m & ((q_arr == qv) if qv < 3 else (q_arr >= 3))
        sp_kms = spd_i[m] * 1e-3 if np.any(m) else np.zeros(0, dtype=np.float64)
        ang_deg = np.degrees(np.arctan2(np.hypot(ions.vr_m_per_s[m], ions.vt_m_per_s[m]), np.maximum(ions.vz_m_per_s[m], 1e-30))) if np.any(m) else np.zeros(0)
        h_cnt, h_edges = np.histogram(sp_kms, bins=50, range=(0.0, 50.0))
        sp_vel[f"Xe{qv}+"] = {
            "count_total": int(n_xe1 if qv == 1 else (n_xe2 if qv == 2 else n_xe3)),
            "count_plume": int(sp_kms.size),
            "mean_speed_kms": round(float(sp_kms.mean()), 2) if sp_kms.size else 0.0,
            "p95_speed_kms": round(float(np.percentile(sp_kms, 95)), 2) if sp_kms.size else 0.0,
            "mean_energy_ev": round(float(0.5 * XENON_MASS_KG * np.mean((sp_kms * 1e3) ** 2) / EV_J), 1) if sp_kms.size else 0.0,
            "mean_angle_deg": round(float(ang_deg.mean()), 1) if ang_deg.size else 0.0,
            "bins_kms": [round(float(0.5 * (h_edges[k] + h_edges[k + 1])), 1) for k in range(len(h_cnt))],
            "counts": [int(c) for c in h_cnt],
        }

    # Live plume divergence angle (theta_90 containing 90% of plume ion axial current) & angular profile
    ang_bins = np.linspace(0.0, 90.0, 37)
    ang_curr = np.zeros(36, dtype=np.float64)
    div90_deg = 0.0
    if np.any(plume_m):
        pm_ang = np.degrees(np.arctan2(np.hypot(ions.vr_m_per_s[plume_m], ions.vt_m_per_s[plume_m]), np.maximum(ions.vz_m_per_s[plume_m], 1e-30)))
        pm_w = w_i[plume_m] * q_arr[plume_m].astype(np.float64) * ions.vz_m_per_s[plume_m]
        order = np.argsort(pm_ang)
        cdf = np.cumsum(pm_w[order]) / max(float(np.sum(pm_w)), 1e-30)
        idx90 = int(np.searchsorted(cdf, 0.90))
        div90_deg = float(pm_ang[order[min(idx90, order.size - 1)]])
        ang_curr, _ = np.histogram(pm_ang, bins=ang_bins, weights=pm_w)
        if ang_curr.max() > 0:
            ang_curr = ang_curr / ang_curr.max()

    # Live plume IEDF (0..1300 eV in 52 bins)
    iedf_edges = np.linspace(0.0, 1300.0, 53)
    iedf_cnt = np.zeros(52, dtype=np.float64)
    if np.any(plume_m):
        ke_ev = 0.5 * XENON_MASS_KG * (spd_i[plume_m] ** 2) / EV_J
        iedf_cnt, _ = np.histogram(ke_ev, bins=iedf_edges)

    # Axial potential anchor values
    def _phi_at(z_mm: float) -> float:
        j = min(max(int(round(z_mm / (geom.length_m * 1e3) * grid.axial_cells)), 0), grid.axial_cells)
        return float(phi[0, j])

    wall_ir = int(round(geom.bore_radius_m / grid.dr_m))
    telemetry_row = {
        "step": int(state.step),
        "time_ns": round(float(state.time_s * 1e9), 2),
        "n_e": int(state.electrons.count),
        "n_i": int(ions.count),
        "n_xe1": n_xe1,
        "n_xe2": n_xe2,
        "n_xe3": n_xe3,
        "f_xe2_pct": round(100.0 * n_xe2 / n_i_live, 3),
        "f_xe3_pct": round(100.0 * n_xe3 / n_i_live, 4),
        "mean_q": round(mean_q, 4),
        "i_anode_ma": round(i_anode_a * 1e3, 3),
        "i_beam_ma": round(sum(curr_slab_sp.values()) * 1e3, 3),
        "thrust_mn": round(thrust_n * 1e3, 4),
        "thrust_boundary_mn": round(thrust_boundary_n * 1e3, 4),
        "thrust_xe1_mn": round(thrust_slab_sp[1] * 1e3, 4),
        "thrust_xe2_mn": round(thrust_slab_sp[2] * 1e3, 4),
        "thrust_xe3_mn": round(thrust_slab_sp[3] * 1e3, 4),
        "isp_s": round(isp_s, 1),
        "beam_isp_s": round(beam_isp_s, 1),
        "mass_util_pct": round(mass_util_pct, 2),
        "anode_eff_pct": round(anode_eff_pct, 2),
        "div90_deg": round(div90_deg, 1),
        "phi_c1_v": round(_phi_at(cusp_planes_mm[0]), 1),
        "phi_c2_v": round(_phi_at(cusp_planes_mm[1]), 1),
        "phi_exit_v": round(_phi_at(geom.z_max_m * 1e3), 1),
        "phi_null_v": round(_phi_at(cusp_planes_mm[-1]), 1),
        "peak_te_ev": round(float(np.percentile(t_e[masks.plasma_node], 99)), 1) if np.any(masks.plasma_node) else 0.0,
        "omega_pe_dt": round(float(omega_pe_dt), 4),
        "steps_per_s": round(float(steps_per_s), 1),
        "ms_per_step": round(float(ms_per_step), 3),
        "direct_xe2": int(cum.get("direct_xe2_ionizations", 0.0)),
        "direct_xe3": int(cum.get("direct_xe3_ionizations", 0.0)),
        "stepwise_xe2": int(cum.get("stepwise_xe2_ionizations", 0.0)),
        "stepwise_xe3": int(cum.get("stepwise_xe3_ionizations", 0.0)),
    }

    snapshot = {
        "step": int(state.step),
        "time_ns": round(float(state.time_s * 1e9), 2),
        "telemetry": telemetry_row,
        "geometry": {
            "r_mm": [round(float(x * 1e3), 4) for x in grid.r_m[::sr]],
            "z_mm": [round(float(x * 1e3), 4) for x in grid.z_m[::sz]],
            "bore_r_mm": round(geom.bore_radius_m * 1e3, 3),
            "cone_start_z_mm": round(geom.cone_start_z_m * 1e3, 3),
            "exit_r_mm": round(geom.exit_radius_m * 1e3, 3),
            "z_exit_mm": round(geom.z_max_m * 1e3, 3),
            "body_dielectric_r_mm": round(float(geom.body_dielectric_radius_m) * 1e3, 3),
            "cusp_planes_mm": cusp_planes_mm,
            "cusp_labels": cusp_labels,
            "cathode_box": cathode_box,
            "plasma_mask": [[int(v) for v in row] for row in masks.plasma_node[::sr, ::sz]],
        },
        "fields": {
            "phi_v": _ds(phi, sr, sz),
            "e_mag_kvm": _ds(e_mag_kvm, sr, sz),
            "ion_speed_kms": _ds(ion_speed_node, sr, sz),
            "n_e_m3": _ds(n_e, sr, sz, sci=True),
            "n_i_m3": _ds(n_i_tot, sr, sz, sci=True),
            "n_xe1_m3": _ds(n_xe1_map, sr, sz, sci=True),
            "n_xe2_m3": _ds(n_xe2_map, sr, sz, sci=True),
            "n_xe3_m3": _ds(n_xe3_map, sr, sz, sci=True),
            "t_e_ev": _ds(t_e, sr, sz),
            "s_iz": _ds(s_iz, sr, sz, sci=True),
            "b_mag_t": _ds(b_mag, sr, sz),
            "psi": _ds(psi, sr, sz, sci=True),
            "beta_plasma": _ds(beta_plasma, sr, sz, sci=True),
        },
        "quiver": quiver,
        "axial_profiles": {
            "z_mm": [round(float(x * 1e3), 3) for x in grid.z_m[::sz]],
            "phi_axis_v": [round(float(v), 2) for v in phi[0, ::sz]],
            "phi_wall_v": [round(float(v), 2) for v in phi[wall_ir, ::sz]],
            "te_axis_ev": [round(float(v), 2) for v in t_e[0, ::sz]],
            "ne_axis_m3": [float(f"{v:.4g}") for v in n_e[0, ::sz]],
            "brandt_anchors_phi": BRANDT_ANCHORS_PHI,
        },
        "species_velocity": sp_vel,
        "plume_diagnostics": {
            "theta_bins_deg": [round(float(0.5 * (ang_bins[k] + ang_bins[k + 1])), 1) for k in range(36)],
            "theta_norm_curr": [round(float(v), 4) for v in ang_curr],
            "iedf_bins_ev": [round(float(0.5 * (iedf_edges[k] + iedf_edges[k + 1])), 1) for k in range(52)],
            "iedf_counts": [int(c) for c in iedf_cnt],
        },
    }
    return snapshot, telemetry_row


def _attach_t3_diagnostics(
    sim: Simulation,
    row: dict[str, Any],
    snap: dict[str, Any],
) -> dict[str, Any]:
    """Attach Tier 3.1/3.2/3.5/3.6/3.7 live diagnostics to telemetry row, snapshot, and status extras."""
    status_extra: dict[str, Any] = {}
    cp_tel = sim.cathode_plume_telemetry()
    if cp_tel is not None:
        cp_safe = _json_safe(cp_tel)
        row["V_coupling_V"] = round(float(cp_tel["V_coupling_V"]), 3)
        row["V_plume_exit_V"] = round(float(cp_tel["V_plume_exit_V"]), 3)
        row["R_plume_ohm"] = round(float(cp_tel["R_plume_ohm"]), 3)
        row["I_cathode_ma"] = round(float(cp_tel["I_cathode_A"]) * 1e3, 3)
        row["breathing_phase_lag_deg"] = round(float(cp_tel["breathing_phase_lag_deg"]), 2)
        snap["cathode_plume"] = _json_safe(sim.cathode_plume_summary())
        status_extra["cathode_plume"] = cp_safe

    ws_tel = sim.wall_surface_telemetry()
    if ws_tel is not None:
        ws_safe = _json_safe(ws_tel)
        row["wall_material"] = str(ws_tel["material"])
        row["gross_erosion_mm_khr"] = round(float(ws_tel["gross_erosion_mm_khr"]), 4)
        row["net_erosion_mm_khr"] = round(float(ws_tel["net_erosion_mm_khr"]), 4)
        row["redeposition_fraction"] = round(float(ws_tel["redeposition_fraction"]), 4)
        row["T_wall_max_K"] = round(float(ws_tel["T_wall_max_K"]), 2)
        row["T_wall_mean_K"] = round(float(ws_tel["T_wall_mean_K"]), 2)
        row["f_see_mean"] = round(float(ws_tel["f_see_mean"]), 4)
        row["alpha_E_mean"] = round(float(ws_tel["alpha_E_mean"]), 4)
        row["net_lifetime_hr"] = (
            round(float(ws_tel["net_lifetime_hr"]), 1)
            if np.isfinite(ws_tel["net_lifetime_hr"])
            else None
        )
        snap["wall_surface"] = _json_safe(sim.wall_surface_summary())
        status_extra["wall_surface"] = ws_safe

    dsmc_sum = sim.cuda_dsmc_summary()
    if dsmc_sum is not None:
        row["cuda_dsmc_active"] = bool(dsmc_sum["active"])
        row["cuda_dsmc_collisions"] = int(dsmc_sum["collisions"])
        snap["cuda_dsmc"] = dsmc_sum
        status_extra["cuda_dsmc"] = dsmc_sum

    particle_fp32 = bool(getattr(sim.config, "particle_fp32", False))
    cut_cell_wall_gpu = bool(getattr(sim.config, "cut_cell_wall_gpu", False))
    if particle_fp32 or cut_cell_wall_gpu:
        t3_flags = {
            "particle_fp32": particle_fp32,
            "cut_cell_wall_gpu": cut_cell_wall_gpu,
        }
        if particle_fp32:
            row["particle_fp32"] = True
        if cut_cell_wall_gpu:
            row["cut_cell_wall_gpu"] = True
        snap["t3_runtime_flags"] = t3_flags
        status_extra["t3_runtime_flags"] = t3_flags

    return status_extra


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resumable Brandt 2016 1 us GPU multi-species PIC runner")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--target-us", type=float, default=1.0)
    parser.add_argument("--batch-steps", type=int, default=2000)
    parser.add_argument("--frame-every", type=int, default=10_000)
    parser.add_argument("--ckpt-every", type=int, default=20_000)
    parser.add_argument("--design", choices=("brandt2016", "brandt2016-divergent", "brandt2016-converging", "p2-divergent"), default="brandt2016")
    parser.add_argument("--cathode-preset", choices=("brandt-farfield", "side-external"), default="brandt-farfield")
    parser.add_argument("--seed-density", type=float, default=2.0e17)
    parser.add_argument("--macro-weight", type=float, default=4.5e4)
    parser.add_argument("--spatial-neutrals", action="store_true", help="Enable v2.5 self-consistent 2D spatial neutrals + metastables")
    parser.add_argument("--neutral-accel", type=float, default=20.0, help="Spatial neutral time acceleration factor F")
    parser.add_argument("--neutral-weight-mult", type=float, default=500.0, help="Neutral macro-weight multiplier relative to plasma weight")
    parser.add_argument("--grid-scale", type=int, choices=(1, 2), default=1, help="Grid coarsening factor (1=50um, 2=100um for EC-PIC)")
    parser.add_argument("--dielectric-epsr", type=float, default=0.0, help="Finite dielectric permittivity (>0 enables grounded-backing ceramic solver, e.g. 9.8 Al2O3)")
    parser.add_argument("--gather-scheme", choices=("mc", "ec"), default="mc", help="Field gather scheme: mc (legacy) or ec (Lewis 1970 energy-conserving)")
    parser.add_argument("--ecsim-c", type=float, default=0.0, help="Barnes/ECsim semi-implicit modified-Poisson weight C (e.g. 0.5)")
    parser.add_argument("--exact-ecsim", action="store_true", help="Enable Full Exact Energy-Conserving Implicit-Midpoint ECsim")
    parser.add_argument("--implicit-theta", type=float, default=0.5, help="Implicitness theta in [0.5, 1.0] for --exact-ecsim")
    parser.add_argument("--ecsim-solver", choices=("auto", "pcg", "mg", "mass-matrix"), default="auto", help="Linear solver for ECsim")
    parser.add_argument("--shape-order", type=int, choices=(1, 2), default=1, help="Particle shape order: 1=CIC, 2=TSC quadratic B-spline (Impact #4)")
    parser.add_argument("--pusher-mode", choices=("boris", "exact_angle", "subcycled"), default="boris", help="Magnetized pusher mode (Impact #5)")
    parser.add_argument("--max-sub-omega-ce-dt", type=float, default=0.2, help="Subcycle omega_ce*dt ceiling for --pusher-mode subcycled")
    parser.add_argument("--max-substeps", type=int, default=16, help="Max substeps per particle for --pusher-mode subcycled")
    parser.add_argument("--mixed-precision", action="store_true", help="Enable FP32-compute + fused push-deposit (Impact #3)")
    parser.add_argument("--resample-interval", type=int, default=0, help="Steps between conservative N-to-2/1-to-2 resampling (Impact #6; 0=off)")
    parser.add_argument("--resample-ppc-min", type=int, default=4, help="Sparse-cell split target PPC (Impact #6)")
    parser.add_argument("--resample-ppc-max", type=int, default=128, help="Dense-cell merge cap PPC (Impact #6)")
    parser.add_argument("--fast-atomic-append", action="store_true", help="Enable atomic-append SEE/spawn (Impact #1)")
    parser.add_argument("--particle-sort-interval", type=int, default=0, help="GPU cell-sort interval (Impact #1; 0=off)")
    parser.add_argument("--cuda-smem-deposit", action="store_true", help="Enable native .cu warp-aggregated / shared-memory int64 depositor")
    parser.add_argument("--dsmc-nn", action="store_true", help="Enable 2D GPU DSMC VHS neutral-neutral elastic collisions")
    parser.add_argument("--cuda-dsmc", action="store_true", help="Enable Tier 3.2 native .cu 2D DSMC VHS neutral-neutral collision driver")
    parser.add_argument("--enforce-scl-see", action="store_true", help="Enable coarse-grid retarding-sheath Hobbs-Wesson SCL SEE clamping")
    parser.add_argument("--see-material", choices=("auto", "BN", "Al2O3"), default="auto", help="Dielectric wall SEE material (auto = preset default)")
    parser.add_argument("--local-ecdi", action="store_true", help="Enable Section B1 self-consistent local ECDI alpha(r, z, t) closure")
    parser.add_argument("--ecdi-c", type=float, default=0.08, help="Local ECDI kinetic saturation prefactor c_ecdi")
    parser.add_argument("--ecdi-alpha-min", type=float, default=1.0e-3, help="Local ECDI minimum baseline alpha floor")
    parser.add_argument("--ecdi-interval", type=int, default=10, help="Steps between GPU local ECDI alpha(r, z) updates")
    parser.add_argument("--sputtering", action="store_true", help="Enable Section B2 ceramic channel sputtering erosion & lifetime tally")
    parser.add_argument("--sputter-material", choices=("auto", "BN", "Al2O3"), default="auto", help="Ceramic wall sputtering material")
    parser.add_argument("--wall-thickness-mm", type=float, default=1.0, help="Ceramic channel wall thickness in mm for lifetime estimate")
    parser.add_argument("--rlc-circuit", action="store_true", help="Enable Section B3 anode RLC PPU filter + cathode keeper circuit")
    parser.add_argument("--rlc-r", type=float, default=10.0, help="External circuit ballast resistance R in ohms")
    parser.add_argument("--rlc-l-uh", type=float, default=100.0, help="External circuit filter inductance L in uH")
    parser.add_argument("--rlc-c-uf", type=float, default=0.1, help="External circuit shunt capacitance C in uF")
    parser.add_argument("--keeper-v", type=float, default=0.0, help="Hollow cathode keeper voltage offset V_k0 in V")
    parser.add_argument("--keeper-r", type=float, default=0.0, help="Hollow cathode keeper impedance R_k in ohms")
    parser.add_argument("--async-sync", action="store_true", help="Enable Tier 1.3 async device-resident telemetry ring & decoupled neutral substeps")
    parser.add_argument("--device-sync-steps", type=int, default=0, help="Override host device_sync_steps cadence (0 = auto; with --async-sync defaults to 250)")
    parser.add_argument("--cuda-super-particle", action="store_true", help="Enable Tier 1.2 native .cu fused electron super-kernel bridge (when compatible)")
    parser.add_argument("--cut-cell", action="store_true", help="Enable Tier 2.1 Johansen-Colella cut-cell embedded-boundary geometry")
    parser.add_argument("--stretched-mesh", action="store_true", help="Enable Tier 2.2 non-uniform sheath-refined stretched mesh")
    parser.add_argument("--stretch-r-beta", type=float, default=2.5, help="Radial wall-clustering stretch strength beta for --stretched-mesh")
    parser.add_argument("--darwin-em", action="store_true", help="Enable Tier 2.3 self-consistent 2D3V Darwin magneto-inductive EM solver")
    parser.add_argument("--cathode-plume", action="store_true", help="Enable Tier 3.6 self-consistent external hollow-cathode plume bridge coupler")
    parser.add_argument("--wall-surface", action="store_true", help="Enable Tier 3.7 coupled ceramic wall thermal, roughness, SEE, and redeposition evolution")
    parser.add_argument("--particle-fp32", action="store_true", help="Enable Tier 3.1/3.5 FP32 particle storage for bandwidth-optimized GPU stepping")
    parser.add_argument("--cut-cell-wall-gpu", action="store_true", help="Enable Tier 3.1/3.5 GPU cut-cell embedded-boundary wall kernels")
    parser.add_argument("--gcs-sync-dir", type=Path, default=None, help="Optional /gcs/... mirror directory (copied cleanly from local SSD)")
    parser.add_argument("--alpha", type=float, default=0.0, help="Override Bohm anomalous parameter alpha (0 = preset default)")
    parser.add_argument("--alpha-z-json", type=Path, default=None, help="Path to Pillar 3 ECDI axial scan JSON for spatially-resolved alpha(z)")
    parser.add_argument("--dt-ps", type=float, default=1.5, help="Timestep in picoseconds (default 1.5)")
    parser.add_argument("--case-label", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exit-on-complete", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if wp is None:
        raise RuntimeError("NVIDIA Warp is required to execute brandt2016_live_runner.py")

    run_dir: Path = args.run_dir
    ckpt_dir = run_dir / "checkpoints"
    frames_dir = run_dir / "frames"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    status_path = run_dir / "status.json"
    ctrl_path = run_dir / "control.json"
    telem_path = run_dir / "telemetry.jsonl"
    latest_snap_path = run_dir / "latest_snapshot.json"

    wp.init()
    dev = wp.get_device("cuda:0")
    gpu_name = dev.name

    col_set = CollisionSetConfig.xe_collision_set_v2(ion_neutral=True)
    xs_v2 = col_set.load_electron_cross_sections()
    dt_s = float(args.dt_ps) * 1.0e-12

    if args.design == "p2-divergent":
        # P2 4-Cusp Divergent-Exit CFT: 24 mm channel (18-24 mm cone r=2->3 mm) + 12x12 mm plume at 50 um exact
        geom = ChannelGeometry(
            bore_radius_m=0.002,
            z_min_m=0.0,
            z_max_m=0.024,
            cone_start_z_m=0.018,
            exit_radius_m=0.003,
            plume_radius_m=0.012,
            plume_length_m=0.012,
            body_dielectric_radius_m=0.0044,
        )
        grid = Grid2D(geom, radial_cells=240, axial_cells=720)
        anode_v = 300.0
        ng_m3 = 8.0e19
        # P2 nominal ~0.5 sccm Xe (~2.0e17 atoms/s)
        mdot_kg_s = 2.0e17 * XENON_MASS_KG
        feed_a = 2.0e17 * ELEMENTARY_CHARGE_C
        cusp_planes_mm = [6.0, 12.0, 18.0, 24.0]
        cusp_labels = ["C1", "C2", "C3", "Exit"]
        see_mat = "BN"
        bohm_alpha = 0.25
        poisson_cfg = PoissonConfig2D(method="device-mg", mg_cycles=14, mg_batch_cycles=2, relative_tolerance=1e-4)
        cathode_cfg = CathodeConfig(
            r_inner_m=0.0082,
            r_outer_m=0.0112,
            z_start_m=0.0250,
            z_end_m=0.0285,
            electron_temperature_ev=2.0,
            current_a=0.10,
        )
        cathode_box = {"z_min_mm": 25.0, "z_max_mm": 28.5, "r_min_mm": 8.2, "r_max_mm": 11.2, "label": "Side External Cathode"}
        snap_sr, snap_sz = 2, 4
    else:
        # Exact Brandt et al. (2016) domain at 50 um: straight bore, diverging cone (r=1.5->2.3 mm), or converging nozzle (r=1.5->0.9 mm) from C2 (8.37 mm)
        is_brandt_div = args.design == "brandt2016-divergent"
        is_brandt_conv = args.design == "brandt2016-converging"
        cone_z = 0.00837 if (is_brandt_div or is_brandt_conv) else 0.014
        exit_r = 0.00230 if is_brandt_div else (0.00090 if is_brandt_conv else 0.0015)
        geom = ChannelGeometry(
            bore_radius_m=0.0015,
            z_min_m=0.0,
            z_max_m=0.014,
            cone_start_z_m=cone_z,
            exit_radius_m=exit_r,
            plume_radius_m=0.0051,
            plume_length_m=0.0065,
            body_dielectric_radius_m=0.0025,
        )
        grid = Grid2D(geom, radial_cells=102 // args.grid_scale, axial_cells=410 // args.grid_scale)
        anode_v = ANODE_V
        ng_m3 = 2.0e20
        mdot_kg_s = BRANDT_MDOT_KG_S
        feed_a = BRANDT_FEED_A
        cusp_planes_mm = [2.63, 8.37, 15.85]
        cusp_labels = ["C1", "C2", "Null"]
        see_mat = "Al2O3"
        bohm_alpha = 0.345
        poisson_cfg = PoissonConfig2D(method="device-direct")
        if args.cathode_preset == "side-external":
            cathode_cfg = CathodeConfig(
                r_inner_m=0.0038,
                r_outer_m=0.0049,
                z_start_m=0.0145,
                z_end_m=0.0165,
                electron_temperature_ev=2.0,
                current_a=0.08,
            )
            cathode_box = {"z_min_mm": 14.5, "z_max_mm": 16.5, "r_min_mm": 3.8, "r_max_mm": 4.9, "label": "Side-Mounted Cathode"}
        else:
            cathode_cfg = CathodeConfig(
                r_inner_m=0.0007,
                r_outer_m=0.0048,
                z_start_m=0.0190,
                z_end_m=0.0202,
                electron_temperature_ev=2.0,
                current_a=0.08,
            )
            cathode_box = {"z_min_mm": 19.0, "z_max_mm": 20.2, "r_min_mm": 0.7, "r_max_mm": 4.8, "label": "Far-Field Cathode (Brandt BC)"}
        snap_sr, snap_sz = 1, 2

    if args.alpha > 0.0:
        bohm_alpha = float(args.alpha)
    if args.see_material != "auto":
        see_mat = str(args.see_material)
    an_profile = None
    if args.alpha_z_json is not None and args.alpha_z_json.exists():
        ecdi_data = json.loads(args.alpha_z_json.read_text(encoding="utf-8"))
        prof = ecdi_data.get("anomalous_config", {}).get("alpha_z_profile")
        if prof:
            an_profile = tuple((float(z), float(a)) for z, a in prof)

    diel_cfg = (
        DielectricWallConfig(enabled=True, relative_permittivity=float(args.dielectric_epsr), backing_potential_v=0.0)
        if args.dielectric_epsr > 0.0
        else None
    )
    has_field_scheme = (
        args.gather_scheme != "mc"
        or args.ecsim_c > 0.0
        or args.exact_ecsim
        or args.shape_order != 1
        or args.pusher_mode != "boris"
    )
    field_scheme_cfg = (
        FieldSchemeConfig(
            gather=("ec" if args.exact_ecsim else args.gather_scheme),
            semi_implicit_c=float(args.ecsim_c),
            relax_explicit_stability_gates=(
                args.gather_scheme == "ec"
                or args.ecsim_c > 0.0
                or args.exact_ecsim
                or args.shape_order == 2
                or args.pusher_mode != "boris"
            ),
            exact_ecsim=bool(args.exact_ecsim),
            implicit_theta=float(args.implicit_theta),
            ecsim_solver=args.ecsim_solver,
            shape_order=int(args.shape_order),  # type: ignore[arg-type]
            pusher_mode=args.pusher_mode,
            max_sub_omega_ce_dt=float(args.max_sub_omega_ce_dt),
            max_substeps=int(args.max_substeps),
        )
        if has_field_scheme
        else None
    )
    resampling_cfg = None
    if args.resample_interval > 0:
        from cft_revival.pic2d.particle_resampling import ResamplingConfig

        resampling_cfg = ResamplingConfig(
            target_ppc_min=int(args.resample_ppc_min),
            target_ppc_max=int(args.resample_ppc_max),
            min_weight=0.25,
            max_weight_ratio=64.0,
            velocity_bins_per_axis=2,
        )
    mp_cfg = None
    if args.mixed_precision:
        from cft_revival.pic2d.warp_mixed_precision import MixedPrecisionConfig

        mp_cfg = MixedPrecisionConfig(enabled=True)
    local_ecdi_cfg = None
    if args.local_ecdi:
        from cft_revival.pic2d.ecdi_closure import LocalECDIConfig

        local_ecdi_cfg = LocalECDIConfig(
            enabled=True,
            c_ecdi=float(args.ecdi_c),
            alpha_min=float(args.ecdi_alpha_min),
            update_interval_steps=int(args.ecdi_interval),
        )
    sputter_cfg = None
    if args.sputtering:
        from cft_revival.pic2d.sputtering import SputterConfig

        sput_mat = see_mat if args.sputter_material == "auto" else args.sputter_material
        sputter_cfg = SputterConfig(
            enabled=True,
            material=sput_mat,
            wall_thickness_m=float(args.wall_thickness_mm) * 1.0e-3,
        )
    ext_ckt_cfg = None
    if args.rlc_circuit:
        from cft_revival.pic2d.external_circuit import ExternalCircuitConfig

        ext_ckt_cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=float(anode_v),
            resistance_ohm=float(args.rlc_r),
            inductance_h=float(args.rlc_l_uh) * 1.0e-6,
            capacitance_f=float(args.rlc_c_uf) * 1.0e-6,
            cathode_keeper_drop_v=float(args.keeper_v),
            cathode_impedance_ohm=float(args.keeper_r),
        )
    spatial_cfg = None
    if args.spatial_neutrals:
        # Self-consistent 2D Knudsen-initialized test-particle neutrals + Xe(6s) metastables
        feed_atoms_s = float(mdot_kg_s / XENON_MASS_KG)
        knudsen_peak = float(np.max(knudsen_profile_per_m3(geom, grid.z_m, feed_atoms_s, 500.0)))
        ng_m3 = max(ng_m3, 1.5 * knudsen_peak)  # null-collision ceiling above anode Knudsen peak
        spatial_cfg = SpatialNeutralConfig(
            feed_atoms_per_s=feed_atoms_s,
            macro_weight=float(args.macro_weight) * float(args.neutral_weight_mult),
            substep_steps=50,
            time_acceleration=float(args.neutral_accel),
            wall_temperature_k=500.0,
            wall_recycling=True,
            initial_profile="knudsen",
            max_ceiling_violation_fraction=5.0e-2,
            metastables=MetastableConfig(branching=(0.45, 0.35, 0.50, 0.35)),
            neutral_neutral_collisions=bool(args.dsmc_nn),
        )

    masks = build_mesh_masks(grid, dielectric=diel_cfg)

    async_sync_cfg = None
    sync_steps_val = (
        int(args.device_sync_steps)
        if int(args.device_sync_steps) > 0
        else (
            250
            if args.async_sync
            else (50 if (args.spatial_neutrals and args.dt_ps > 2.0) else (100 if args.spatial_neutrals else 500))
        )
    )
    if args.async_sync:
        from cft_revival.pic2d.async_sync import AsyncSyncConfig

        async_sync_cfg = AsyncSyncConfig(
            enabled=True,
            host_sync_steps=sync_steps_val,
            neutral_substep_steps=(50 if args.spatial_neutrals else sync_steps_val),
            ring_buffer_slots=max(32, 2 * (sync_steps_val // 50 + 2)),
        )
    super_particle_cfg = None
    if args.cuda_super_particle:
        from cft_revival.pic2d.warp_super_particle_bridge import SuperParticleBridgeConfig

        super_particle_cfg = SuperParticleBridgeConfig(enabled=True, prefer_smem_tile=True)
    cut_cell_cfg = None
    if args.cut_cell:
        from cft_revival.pic2d.cut_cell import CutCellConfig

        cut_cell_cfg = CutCellConfig(enabled=True)
    stretched_cfg = None
    if args.stretched_mesh:
        from cft_revival.pic2d.stretched_mesh import AxisStretchSpec, StretchedMeshConfig

        stretched_cfg = StretchedMeshConfig(
            enabled=True,
            radial=AxisStretchSpec(kind="wall_clustered", strength=float(args.stretch_r_beta)),
        )
    darwin_em_cfg = None
    if args.darwin_em:
        from cft_revival.pic2d.darwin_em import DarwinEMConfig

        darwin_em_cfg = DarwinEMConfig(enabled=True)
    cathode_plume_cfg = None
    if args.cathode_plume:
        from cft_revival.pic2d.cathode_plume import CathodePlumeConfig

        cathode_plume_cfg = CathodePlumeConfig.from_cathode_and_geometry(
            cathode_cfg,
            geom,
            v_keeper_v=(float(args.keeper_v) if float(args.keeper_v) > 0.0 else 10.0),
        )
    wall_surface_cfg = None
    if args.wall_surface:
        from cft_revival.pic2d.wall_surface_evolution import WallSurfaceConfig

        ws_mat = see_mat if args.sputter_material == "auto" else args.sputter_material
        wall_surface_cfg = WallSurfaceConfig(
            material=ws_mat,
            wall_thickness_m=float(args.wall_thickness_mm) * 1.0e-3,
        )

    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=anode_v, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=float(args.macro_weight),
        seed=2016,
        seed_plasma=SeedPlasmaConfig(
            density_per_m3=float(args.seed_density),
            electron_temperature_ev=5.0,
            ion_temperature_ev=0.1,
            region="channel",
        ),
        mcc=MCCConfig(
            neutral_density_per_m3=ng_m3,
            neutral_temperature_k=500.0,
            collision_set=col_set,
        ),
        cathode=cathode_cfg,
        anomalous=AnomalousCollisionConfig(alpha=bohm_alpha, model=ANOMALOUS_MODEL_ROTATION, alpha_z_profile=an_profile),
        see=SEEConfig(enabled=True, material=see_mat, enforce_space_charge_limit=bool(args.enforce_scl_see)),
        coulomb=CoulombConfig(enabled=True, cycle_steps=5, ordering_mode="radix-hash"),
        neutrals_spatial=spatial_cfg,
        xe2=Xe2PlusConfig(
            enabled=True,
            include_direct_double=True,
            include_stepwise_xe_plus=True,
            include_xe3=True,
        ),
        dielectric=diel_cfg,
        field_scheme=field_scheme_cfg,
        resampling=resampling_cfg,
        resampling_interval_steps=int(args.resample_interval),
        mixed_precision=mp_cfg,
        local_ecdi=local_ecdi_cfg,
        sputtering=sputter_cfg,
        external_circuit=ext_ckt_cfg,
        async_sync=async_sync_cfg,
        super_particle=super_particle_cfg,
        cut_cell=cut_cell_cfg,
        stretched_mesh=stretched_cfg,
        darwin_em=darwin_em_cfg,
        cathode_plume=cathode_plume_cfg,
        wall_surface=wall_surface_cfg,
        use_cuda_dsmc=bool(args.cuda_dsmc),
        particle_fp32=bool(args.particle_fp32),
        cut_cell_wall_gpu=bool(args.cut_cell_wall_gpu),
        poisson=poisson_cfg,
        limits=StabilityLimits(
            max_omega_pe_dt=0.55,
            max_omega_ce_dt=(4.0 if (args.exact_ecsim or args.ecsim_c > 0.0) else 0.65),
            max_cell_debye_ratio=35.0,
            max_particle_courant=(2.5 if (args.exact_ecsim or args.ecsim_c > 0.0) else 1.0),
            max_collision_probability=(0.85 if (args.exact_ecsim or args.ecsim_c > 0.0) else 0.55),
        ),
        series_interval_steps=2000,
        runtime_stability_check_steps=2000,
        device_sync_steps=sync_steps_val,
        ion_subcycle=10,
        moment_sample_interval=5,
    )

    _atomic_write_json(status_path, {
        "state": "initializing",
        "gpu": gpu_name,
        "step": 0,
        "target_steps": int(round(args.target_us * 1e-6 / dt_s)),
        "time_ns": 0.0,
        "target_ns": args.target_us * 1e3,
        "progress_pct": 0.0,
        "message": f"Loading {args.design} P2 FEM field & initializing CUDA solver...",
        "updated_at": time.time(),
    })

    if args.design == "p2-divergent":
        from cft_revival.pic2d.fields import MagneticFieldMap, p2_plume_field_map

        fcache = run_dir / "p2_field_cache.npz"
        if fcache.exists():
            fc = np.load(fcache)
            field = MagneticFieldMap(grid=grid, b_r_t=fc["b_r"], b_z_t=fc["b_z"], provenance={"source": "p2-plume-cache"})
        else:
            field = p2_plume_field_map(REPO_ROOT, grid)
            np.savez(fcache, b_r=field.b_r_t, b_z=field.b_z_t)
    else:
        from cft_revival.pic2d.fields import MagneticFieldMap

        binding = brandt_fields.load_binding()
        if args.grid_scale == 1:
            mapping = PicMapping(design_id=CONFIG_ID, domain="plume-50um", geometry=geom, grid=grid, snaps={})
            field = brandt_fields.brandt_field_map(mapping, binding, repository_root=REPO_ROOT)
        else:
            # Slice the exact cached 50 um FEM field onto the 2x coarsened 100 um nodes instantaneously
            grid_fine = Grid2D(geom, radial_cells=102, axial_cells=410)
            mapping_fine = PicMapping(design_id=CONFIG_ID, domain="plume-50um", geometry=geom, grid=grid_fine, snaps={})
            field_fine = brandt_fields.brandt_field_map(mapping_fine, binding, repository_root=REPO_ROOT)
            s = args.grid_scale
            field = MagneticFieldMap(
                grid=grid,
                b_r_t=np.ascontiguousarray(field_fine.b_r_t[::s, ::s]),
                b_z_t=np.ascontiguousarray(field_fine.b_z_t[::s, ::s]),
                provenance={"source": f"brandt-plume-50um-subsampled-{s}x"},
            )
            snap_sr, snap_sz = 1, 1
    b_r_arr = np.asarray(field.b_r_t, dtype=np.float64)
    b_z_arr = np.asarray(field.b_z_t, dtype=np.float64)
    b_mag = np.hypot(b_r_arr, b_z_arr)
    psi = _psi_from_bz(grid, b_z_arr)

    sim = Simulation(
        cfg,
        field,
        cross_sections=xs_v2,
        backend="warp-cuda",
        step_graph=(args.ecsim_solver != "mass-matrix"),
        fast_atomic_append=bool(args.fast_atomic_append),
        particle_sort_interval=int(args.particle_sort_interval),
        use_cuda_smem_deposit=bool(args.cuda_smem_deposit),
    )

    def _sync_to_gcs(include_ckpt: Path | None = None) -> None:
        if args.gcs_sync_dir is None:
            return
        try:
            args.gcs_sync_dir.mkdir(parents=True, exist_ok=True)
            for p in (status_path, telem_path, latest_snap_path):
                if p.exists():
                    shutil.copyfile(p, args.gcs_sync_dir / p.name)
            if include_ckpt is not None and include_ckpt.exists():
                ck_dst = args.gcs_sync_dir / "checkpoints"
                ck_dst.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(include_ckpt, ck_dst / include_ckpt.name)
        except Exception as sync_exc:
            print(f"[gcs-sync-warn] {sync_exc}", flush=True)

    loaded_ckpt = _load_latest_checkpoint(ckpt_dir) if args.resume else None
    if loaded_ckpt is not None:
        st_loaded, ckpt_path, b1_b3_loaded = loaded_ckpt
        sim.load_state(st_loaded)
        if b1_b3_loaded:
            sim.load_b1_b3_state(b1_b3_loaded)
        print(f"[RESUMED] Loaded checkpoint {ckpt_path.name} at step {st_loaded.step:,} ({st_loaded.time_s*1e9:.2f} ns)")
    else:
        if not args.resume:
            telem_path.write_text("", encoding="utf-8")
            _atomic_write_json(ctrl_path, {"command": "run", "target_us": args.target_us})

    st0 = sim.export_state()
    prev_cum = dict(st0.cumulative)
    prev_time_s = float(st0.time_s)
    last_ckpt_step = st0.step
    last_frame_step = st0.step
    ema_sps = 0.0
    t_wall_start = time.perf_counter()

    def _list_ckpts() -> list[dict[str, Any]]:
        out = []
        for p in sorted(ckpt_dir.glob("ckpt_step_*.npz")):
            s = int(p.stem.split("_")[-1])
            out.append({"name": p.name, "step": s, "time_ns": round(s * dt_s * 1e9, 2), "size_mb": round(p.stat().st_size / 1e6, 2)})
        return out

    def _list_frames() -> list[dict[str, Any]]:
        out = []
        for p in sorted(frames_dir.glob("frame_*.json")):
            s = int(p.stem.split("_")[-1])
            out.append({"name": p.name, "step": s, "time_ns": round(s * dt_s * 1e9, 2)})
        return out

    try:
        while True:
            ctrl = _read_control(ctrl_path, args.target_us)
            cmd = str(ctrl.get("command", "run")).lower()
            target_us = max(0.05, float(ctrl.get("target_us", args.target_us)))
            target_steps = int(round(target_us * 1e-6 / dt_s))
            cur_step = sim.backend.step_index

            if cmd == "stop":
                st = sim.export_state()
                cp = _save_checkpoint(ckpt_dir, st, sim.export_b1_b3_state())
                _atomic_write_json(status_path, {
                    "state": "stopped",
                    "gpu": gpu_name,
                    "step": st.step,
                    "target_steps": target_steps,
                    "time_ns": round(st.time_s * 1e9, 2),
                    "target_ns": round(target_us * 1e3, 1),
                    "progress_pct": round(min(100.0, 100.0 * st.step / max(target_steps, 1)), 2),
                    "steps_per_s": round(ema_sps, 1),
                    "ms_per_step": round(1000.0 / max(ema_sps, 1e-6), 3) if ema_sps > 0 else 0.0,
                    "eta_s": 0.0,
                    "checkpoints": _list_ckpts(),
                    "frames": _list_frames(),
                    "message": f"Stopped cleanly & saved {cp.name}. Use Resume to continue.",
                    "updated_at": time.time(),
                })
                print(f"[STOPPED] Saved {cp.name} at step {st.step:,}")
                break

            if cmd == "pause":
                st = sim.export_state()
                if st.step != last_ckpt_step:
                    cp = _save_checkpoint(ckpt_dir, st, sim.export_b1_b3_state())
                    last_ckpt_step = st.step
                    msg = f"Paused at step {st.step:,} ({st.time_s*1e9:.1f} ns) — saved {cp.name}"
                else:
                    msg = f"Paused at step {st.step:,} ({st.time_s*1e9:.1f} ns)"
                _atomic_write_json(status_path, {
                    "state": "paused",
                    "gpu": gpu_name,
                    "step": st.step,
                    "target_steps": target_steps,
                    "time_ns": round(st.time_s * 1e9, 2),
                    "target_ns": round(target_us * 1e3, 1),
                    "progress_pct": round(min(100.0, 100.0 * st.step / max(target_steps, 1)), 2),
                    "steps_per_s": round(ema_sps, 1),
                    "ms_per_step": round(1000.0 / max(ema_sps, 1e-6), 3) if ema_sps > 0 else 0.0,
                    "eta_s": 0.0,
                    "checkpoints": _list_ckpts(),
                    "frames": _list_frames(),
                    "message": msg,
                    "updated_at": time.time(),
                })
                time.sleep(0.75)
                continue

            if cmd == "checkpoint":
                st = sim.export_state()
                cp = _save_checkpoint(ckpt_dir, st, sim.export_b1_b3_state())
                last_ckpt_step = st.step
                ctrl["command"] = "run"
                _atomic_write_json(ctrl_path, ctrl)
                print(f"[CHECKPOINT] Manual save {cp.name}")

            if cur_step >= target_steps:
                st = sim.export_state()
                saved_cp: Path | None = None
                if st.step != last_ckpt_step:
                    saved_cp = _save_checkpoint(ckpt_dir, st, sim.export_b1_b3_state())
                    last_ckpt_step = st.step
                    print(f"[COMPLETED-CKPT] {saved_cp.name} at step {st.step:,} ({st.time_s*1e9:.1f} ns)", flush=True)
                _atomic_write_json(status_path, {
                    "state": "completed",
                    "gpu": gpu_name,
                    "step": st.step,
                    "target_steps": target_steps,
                    "time_ns": round(st.time_s * 1e9, 2),
                    "target_ns": round(target_us * 1e3, 1),
                    "progress_pct": 100.0,
                    "steps_per_s": round(ema_sps, 1),
                    "ms_per_step": round(1000.0 / max(ema_sps, 1e-6), 3) if ema_sps > 0 else 0.0,
                    "eta_s": 0.0,
                    "wall_s": round(time.perf_counter() - t_wall_start, 1),
                    "checkpoints": _list_ckpts(),
                    "frames": _list_frames(),
                    "message": f"Completed {target_us:.2f} us ({st.step:,} steps)! Increase target_us to continue.",
                    "updated_at": time.time(),
                })
                _sync_to_gcs(include_ckpt=saved_cp)
                if args.exit_on_complete:
                    print(f"[DONE] Exited cleanly after completing {target_us:.2f} us ({st.step:,} steps).", flush=True)
                    break
                time.sleep(1.0)
                continue

            # Advance one live telemetry batch on the RTX 5090
            batch = min(args.batch_steps, target_steps - cur_step)
            # Round batch up to sync_interval if needed
            sync_n = cfg.sync_steps
            if batch < sync_n:
                batch = sync_n
            sim.backend.reset_diagnostics()
            t0 = time.perf_counter()
            sim.advance(batch, accumulate_from_step=cur_step)
            wp.synchronize_device("cuda:0")
            dt_batch = time.perf_counter() - t0
            sps = batch / max(dt_batch, 1e-9)
            ema_sps = sps if ema_sps <= 0.0 else (0.35 * sps + 0.65 * ema_sps)
            ms_step = 1000.0 / max(ema_sps, 1e-9)

            st = sim.export_state()
            diag = sim.diagnostic_arrays()
            omega_pe_dt = float(sim.backend.last_tally.max_omega_pe_dt) if sim.backend.last_tally is not None else 0.0

            ckt_sum = sim.external_circuit_summary()
            live_anode_v = float(ckt_sum["v_anode_v"]) if ckt_sum is not None else anode_v
            snap, row = _compute_snapshot_and_metrics(
                grid=grid, masks=masks, b_r=b_r_arr, b_z=b_z_arr, b_mag=b_mag, psi=psi,
                state=st, diag=diag, macro_weight=cfg.macro_weight,
                prev_cum=prev_cum, prev_time_s=prev_time_s,
                steps_per_s=ema_sps, ms_per_step=ms_step, omega_pe_dt=omega_pe_dt,
                cathode_box=cathode_box,
                anode_v=live_anode_v, mdot_kg_s=mdot_kg_s, feed_a=feed_a,
                cusp_planes_mm=cusp_planes_mm, cusp_labels=cusp_labels,
                sr=snap_sr, sz=snap_sz,
            )
            ecdi_sum = sim.local_ecdi_summary()
            if ecdi_sum is not None:
                row["ecdi_alpha_mean"] = round(float(ecdi_sum["alpha_mean"]), 5)
                row["ecdi_alpha_max"] = round(float(ecdi_sum["alpha_max"]), 5)
                row["ecdi_alpha_p95"] = round(float(ecdi_sum["alpha_p95"]), 5)
                snap["ecdi"] = ecdi_sum
            sput_sum = sim.erosion_summary()
            if sput_sum is not None:
                peak_col = int(sput_sum["peak_col"])
                peak_z_mm = float((grid.geometry.z_min_m + (peak_col + 0.5) * grid.dz_m) * 1e3)
                life_hr = float(sput_sum["lifetime_hr"])
                row["sputter_material"] = str(sput_sum["material"])
                row["peak_erosion_nm_s"] = round(float(sput_sum["peak_erosion_nm_s"]), 4)
                row["peak_erosion_mm_khr"] = round(float(sput_sum["peak_erosion_mm_khr"]), 4)
                row["mean_erosion_mm_khr"] = round(float(sput_sum["mean_erosion_mm_khr"]), 4)
                row["peak_erosion_z_mm"] = round(peak_z_mm, 3)
                row["lifetime_hr"] = round(life_hr, 1) if np.isfinite(life_hr) else None
                snap["sputtering"] = {
                    "material": str(sput_sum["material"]),
                    "peak_erosion_mm_khr": float(sput_sum["peak_erosion_mm_khr"]),
                    "peak_erosion_z_mm": peak_z_mm,
                    "lifetime_hr": life_hr if np.isfinite(life_hr) else None,
                    "erosion_mm_khr_per_col": [round(float(v), 4) for v in sput_sum["erosion_mm_khr_per_col"]],
                }
            if ckt_sum is not None:
                row["v_anode_v"] = round(float(ckt_sum["v_anode_v"]), 3)
                row["v_cap_v"] = round(float(ckt_sum["v_cap_v"]), 3)
                row["i_supply_ma"] = round(float(ckt_sum["i_supply_a"]) * 1e3, 3)
                row["v_cathode_drop_v"] = round(float(ckt_sum["v_cathode_drop_v"]), 3)
                snap["external_circuit"] = ckt_sum
            if sim.darwin_coupler is not None and sim.last_darwin_result is not None:
                d_tel = sim.darwin_coupler.telemetry_dict(sim.last_darwin_result)
                row.update(d_tel)
                snap["darwin_em"] = d_tel
            t3_status_extra = _attach_t3_diagnostics(sim, row, snap)
            prev_cum = dict(st.cumulative)
            prev_time_s = float(st.time_s)

            with telem_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(_json_safe(row), separators=(",", ":")) + "\n")
            _atomic_write_json(latest_snap_path, snap)

            if st.step - last_frame_step >= args.frame_every or st.step <= args.batch_steps:
                _atomic_write_json(frames_dir / f"frame_{st.step:07d}.json", snap)
                last_frame_step = st.step

            batch_cp: Path | None = None
            if st.step - last_ckpt_step >= args.ckpt_every:
                batch_cp = _save_checkpoint(ckpt_dir, st, sim.export_b1_b3_state())
                last_ckpt_step = st.step
                print(f"[CKPT] {batch_cp.name} | t={row['time_ns']:.1f} ns | {ema_sps:.0f} steps/s | T={row['thrust_mn']:.3f} mN | Xe2+={row['n_xe2']} Xe3+={row['n_xe3']}")

            rem_steps = max(0, target_steps - st.step)
            eta_s = rem_steps / max(ema_sps, 1e-6)
            status_payload: dict[str, Any] = {
                "state": "running",
                "gpu": gpu_name,
                "step": st.step,
                "target_steps": target_steps,
                "time_ns": row["time_ns"],
                "target_ns": round(target_us * 1e3, 1),
                "progress_pct": round(min(100.0, 100.0 * st.step / max(target_steps, 1)), 2),
                "steps_per_s": round(ema_sps, 1),
                "ms_per_step": round(ms_step, 3),
                "eta_s": round(eta_s, 1),
                "wall_s": round(time.perf_counter() - t_wall_start, 1),
                "latest": row,
                "checkpoints": _list_ckpts(),
                "frames": _list_frames(),
                "message": f"Running live on {gpu_name} · {ema_sps:.0f} steps/s ({ms_step:.2f} ms/step)",
                "updated_at": time.time(),
            }
            status_payload.update(t3_status_extra)
            _atomic_write_json(status_path, status_payload)
            _sync_to_gcs(include_ckpt=batch_cp)
            print(
                f"step={st.step:7d}/{target_steps} ({row['time_ns']:6.1f} ns) | "
                f"{ema_sps:5.1f} steps/s | Ne={row['n_e']:6d} Xe1={row['n_xe1']:6d} Xe2={row['n_xe2']:4d} Xe3={row['n_xe3']:3d} | "
                f"T={row['thrust_mn']:.3f} mN Isp={row['isp_s']:.0f}s Id={row['i_anode_ma']:.1f}mA div90={row['div90_deg']:.1f}deg",
                flush=True,
            )
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        print(tb, flush=True)
        _atomic_write_json(status_path, {
            "state": "error",
            "gpu": gpu_name,
            "step": sim.backend.step_index,
            "message": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
            "updated_at": time.time(),
        })
        _sync_to_gcs()
        raise


if __name__ == "__main__":
    main()
