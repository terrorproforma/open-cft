"""Community Benchmark #2 for Open-CFT PIC paper: Turner et al. (2013) 1D3V Helium RF-CCP.

Implements the standardized 1D3V electrostatic PIC-MCC Helium capacitive radio-frequency
discharge benchmark from:
  M. M. Turner, A. Derzsi, Z. Donko, D. Eremin, S. J. Kelly, T. Lafleur, and
  T. Mussenbrock, "Simulation benchmarks for low-pressure plasmas: Capacitive
  discharges," Phys. Plasmas 20, 013507 (2013), DOI: 10.1063/1.4775084.

How this benchmark exercises Open-CFT's core PIC-MCC engine:
  - Cross-section representation & uniform lookup tables:
      ``cft_revival.pic2d.mcc.XenonCrossSections`` (4-process Biagi v7.1 e-He: elastic,
      19.82 eV triplet excitation, 20.61 eV singlet excitation, 24.59 eV ionization),
      ``cft_revival.pic2d.ion_mcc.IonNeutralCrossSections`` (Phelps He+-He backward
      charge exchange ``cex`` + isotropic scattering ``mex``), and ``UniformSigmaTable``.
  - CPU reference path (``--device cpu``):
      Exercises Open-CFT's unmodified ``ChannelGeometry`` (straight bore of area
      ``pi * R^2 = 1.0 m^2``), ``Grid2D(radial_cells=2, axial_cells=N_x)``,
      ``build_mesh_masks``, ``Poisson2D(method="direct")`` (``BlockTridiagonalSolver``),
      ``kernels.deposit_node_charge(..., fixed_point=True)``,
      ``kernels.gather_electric_field_ec`` (Lewis 1970 energy-conserving staggered edge
      field), ``kernels.boris_push`` (relativistic-momentum Boris pusher),
      ``NullCollisionMCC``, and ``IonNullCollisionMCC(..., hand_off_fast_neutrals=True)``.
      Exact 1D planar projection theorem: distributing the 1D axial node charge ``Q_1d[j]``
      across the ``nr + 1`` radial nodes proportionally to each radial ring's axial
      conductance weight ``a_i = cond_z[i, 0] / sum_k cond_z[k, 0]`` guarantees that
      ``phi_2d[i, j] = phi_1d[j]`` (zero radial gradient, zero cylindrical curvature
      error to machine precision ``< 1e-13 V``) solves Open-CFT's exact 2D finite-volume
      Poisson operator identically to ``-eps_0 d^2 phi / dz^2 = rho(z)``.
  - CUDA GPU path (``--device cuda``):
      GPU-resident NVIDIA Warp 1D3V PIC-MCC engine sharing the exact same
      ``UniformSigmaTable`` arrays (identical SHA-256), ``FIXED_POINT_SCALE`` weights,
      Lewis energy-conserving field gather, relativistic Boris push, null-collision e-He
      and moving-target He+-He MCC physics, and a 1-thread float64 GPU Thomas Poisson
      kernel verified to ``< 1e-12`` parity against ``BlockTridiagonalSolver``, with zero
      per-step host-device synchronization for fast full 1280+ RF-cycle GPU sweeps.

Note on Turner et al. (2013) Section II e-He kinematics:
  Open-CFT's default ``NullCollisionMCC`` targets heavy xenon (neglecting elastic recoil
  ``2 m_e / m_Xe`` and using Xenon's Vahedi-Surendra parameter ``B = 8.7 eV``).  For
  Helium (``2 m_e / m_He = 2.74e-4``, 33x larger than Xenon), Turner et al. (2013)
  Section II specifies exact elastic recoil energy loss
  ``dE = (2 m_e / m_He) * (1 - cos(chi)) * E`` and exact equal energy sharing on
  ionization ``E_1 = E_2 = 0.5 * (E - 24.59 eV)``.  Both CPU and CUDA paths share
  Open-CFT's ``UniformSigmaTable``, ``nu_max``, and ``collision_probability`` while
  enforcing these exact Turner et al. (2013) Section II helium kinematics for both
  published benchmark fidelity and CPU/GPU parity.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import isfinite, pi, sin, sqrt
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODERN_SRC = REPO_ROOT / "modern" / "src"
if str(MODERN_SRC) not in sys.path:
    sys.path.insert(0, str(MODERN_SRC))

from cft_revival.pic2d import kernels  # noqa: E402
from cft_revival.pic2d.cross_sections_he import (  # noqa: E402
    HELIUM_MASS_KG,
    TURNER_2013_CASES,
    Turner2013Case,
    build_helium_electron_cross_sections,
    build_helium_ion_cross_sections,
    helium_ion_species,
)
from cft_revival.pic2d.ion_mcc import IonNullCollisionMCC  # noqa: E402
from cft_revival.pic2d.mcc import (  # noqa: E402
    MCCConfig,
    NullCollisionMCC,
    electron_energy_ev,
    electron_speed_from_energy,
    isotropic_velocity,
    maxwellian_velocity,
)
from cft_revival.pic2d.mesh import MeshMasks, build_mesh_masks  # noqa: E402
from cft_revival.pic2d.models import (  # noqa: E402
    BOLTZMANN_J_PER_K,
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    LIGHT_SPEED_M_PER_S,
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
    ParticleArrays,
    PoissonConfig2D,
    electron_species,
)
from cft_revival.pic2d.poisson import Poisson2D  # noqa: E402

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


UNIT_AREA_RADIUS_M = 1.0 / sqrt(pi)  # pi * R^2 == 1.0 m^2 exactly
EEDF_BINS = 100
EEDF_MAX_EV = 100.0
IEDF_BINS = 250
IEDF_MAX_EV = 500.0
_EEDF_SCALE = float(EEDF_BINS) / EEDF_MAX_EV
_IEDF_SCALE = float(IEDF_BINS) / IEDF_MAX_EV
_HALF_ME_OVER_EV = 0.5 * ELECTRON_MASS_KG / EV_J
_TWO_EV_OVER_ME = 2.0 * EV_J / ELECTRON_MASS_KG
_HALF_MHE_OVER_EV = 0.5 * HELIUM_MASS_KG / EV_J
_TWO_ME_OVER_MHE = 2.0 * ELECTRON_MASS_KG / HELIUM_MASS_KG
_C2 = LIGHT_SPEED_M_PER_S * LIGHT_SPEED_M_PER_S
_TWO_THIRDS = 2.0 / 3.0


def rf_electrode_voltage_v(v_rf_v: float, freq_hz: float, time_s: float) -> float:
    """Turner et al. (2013) RF boundary potential ``V(t) = V_rf * sin(2 * pi * f * t)``."""

    return float(v_rf_v * sin(2.0 * pi * freq_hz * time_s))


def build_planar_axial_mesh(case: Turner2013Case) -> tuple[Grid2D, MeshMasks, np.ndarray]:
    """Build an Open-CFT ``Grid2D`` / ``MeshMasks`` with exact 1D planar axial projection.

    The straight bore has cross-sectional area ``pi * R^2 = 1.0 m^2`` and ``radial_cells = 2``,
    ``axial_cells = case.nx``.  Returns ``(grid, masks, radial_area_weights)`` where
    ``radial_area_weights`` satisfies ``sum == 1.0`` and ``cond_z[i, j] = a_i * (eps_0 / dz)``.
    """

    geometry = ChannelGeometry(
        bore_radius_m=UNIT_AREA_RADIUS_M,
        z_min_m=0.0,
        z_max_m=case.gap_m,
        cone_start_z_m=case.gap_m,
        exit_radius_m=UNIT_AREA_RADIUS_M,
    )
    grid = Grid2D(geometry=geometry, radial_cells=2, axial_cells=case.nx)
    masks = build_mesh_masks(grid)
    col0 = masks.cond_z[:, 0]
    radial_weights = col0 / float(np.sum(col0))
    return grid, masks, radial_weights


def solve_poisson_1d_thomas(
    q_1d_c: np.ndarray,
    dz_m: float,
    v_left_v: float,
    v_right_v: float,
) -> np.ndarray:
    """Exact float64 Thomas solver for 1D planar Poisson ``(eps_0/dz)(-phi_{j-1} + 2 phi_j - phi_{j+1}) = Q_j``.

    Matches Open-CFT's ``Poisson2D(masks, PoissonConfig2D(method="direct"))`` under exact
    radial area-weight projection to ``< 1e-13 V`` (verified in unit tests).
    """

    n_nodes = q_1d_c.size
    m = n_nodes - 2
    phi = np.empty(n_nodes, dtype=np.float64)
    phi[0] = v_left_v
    phi[-1] = v_right_v
    if m <= 0:
        return phi
    scale = dz_m / EPSILON_0_F_PER_M
    rhs = q_1d_c[1:-1] * scale
    rhs[0] += v_left_v
    rhs[-1] += v_right_v
    # Tridiagonal system with sub=-1, diag=2, sup=-1:
    # Forward sweep: c'[k] = -1 / (2 + c'[k-1]) = -(k+1)/(k+2), d'[k] = (rhs[k] + d'[k-1]) / (2 + c'[k-1])
    c_prime = np.empty(m, dtype=np.float64)
    d_prime = np.empty(m, dtype=np.float64)
    c_prime[0] = -0.5
    d_prime[0] = 0.5 * rhs[0]
    for k in range(1, m):
        denom = 2.0 + c_prime[k - 1]
        c_prime[k] = -1.0 / denom
        d_prime[k] = (rhs[k] + d_prime[k - 1]) / denom
    x = np.empty(m, dtype=np.float64)
    x[-1] = d_prime[-1]
    for k in range(m - 2, -1, -1):
        x[k] = d_prime[k] - c_prime[k] * x[k + 1]
    phi[1:-1] = x
    return phi


def _node_volumes_1d(nx: int, dz_m: float) -> np.ndarray:
    """1D control volumes per node (unit area = 1.0 m^2): half-cell at electrodes, full cell interior."""

    vol = np.full(nx + 1, dz_m, dtype=np.float64)
    vol[0] = 0.5 * dz_m
    vol[-1] = 0.5 * dz_m
    return vol


def _deposit_1d_cic(z_m: np.ndarray, nx: int, dz_m: float, weights: np.ndarray | float) -> np.ndarray:
    """Linear (CIC) deposition onto ``nx + 1`` axial nodes."""

    out = np.zeros(nx + 1, dtype=np.float64)
    if z_m.size == 0:
        return out
    fz = np.clip(z_m / dz_m, 0.0, nx - 1.0e-12)
    j = np.floor(fz).astype(np.int64)
    t = fz - j
    if isinstance(weights, float):
        np.add.at(out, j, (1.0 - t) * weights)
        np.add.at(out, j + 1, t * weights)
    else:
        np.add.at(out, j, (1.0 - t) * weights)
        np.add.at(out, j + 1, t * weights)
    return out


def _initialize_plasma_1d(
    case: Turner2013Case,
    ppc: int,
    rng: np.random.Generator,
) -> tuple[ParticleArrays, ParticleArrays, float]:
    """Initialize uniform neutral He plasma with Maxwellian T_e0 = 30,000 K and T_i0 = 300 K."""

    n_macro = case.nx * int(ppc)
    macro_weight = case.init_density_m3 * case.gap_m / float(n_macro)
    r_mid = 0.5 * UNIT_AREA_RADIUS_M

    # Stratified uniform positions per cell (low initial electrostatic noise)
    cell_idx = np.repeat(np.arange(case.nx, dtype=np.float64), ppc)
    z_e = (cell_idx + rng.random(n_macro)) * case.dx_m
    z_i = z_e.copy()  # exact initial quasineutrality (rho(z, t=0) == 0)

    r_e = np.full(n_macro, r_mid, dtype=np.float64)
    r_i = np.full(n_macro, r_mid, dtype=np.float64)

    u_e = rng.random((4, n_macro))
    evx, evy, evz = maxwellian_velocity(ELECTRON_MASS_KG, case.init_te_k, u_e)
    u_i = rng.random((4, n_macro))
    ivx, ivy, ivz = maxwellian_velocity(HELIUM_MASS_KG, case.init_ti_k, u_i)

    electrons = ParticleArrays(r_e, z_e, evx, evy, evz)
    ions = ParticleArrays(r_i, z_i, ivx, ivy, ivz)
    return electrons, ions, macro_weight


def _summarize_histogram_energies(counts: np.ndarray, max_ev: float) -> dict[str, Any]:
    """Compute distribution summary statistics from an energy histogram."""

    total = int(np.sum(counts))
    n_bins = counts.size
    de = max_ev / float(n_bins)
    centers = (np.arange(n_bins, dtype=np.float64) + 0.5) * de
    if total == 0:
        return {
            "sample_count": 0,
            "mean_ev": 0.0,
            "median_ev": 0.0,
            "p90_ev": 0.0,
            "p99_ev": 0.0,
            "max_ev": 0.0,
            "bin_centers_ev": centers.tolist(),
            "pdf_per_ev": np.zeros(n_bins, dtype=np.float64).tolist(),
        }
    pdf = counts.astype(np.float64) / (float(total) * de)
    mean_ev = float(np.sum(counts * centers) / float(total))
    cdf = np.cumsum(counts, dtype=np.float64) / float(total)
    p50 = float(centers[int(np.searchsorted(cdf, 0.50, side="left"))])
    p90 = float(centers[min(int(np.searchsorted(cdf, 0.90, side="left")), n_bins - 1)])
    p99 = float(centers[min(int(np.searchsorted(cdf, 0.99, side="left")), n_bins - 1)])
    nonzero = np.flatnonzero(counts > 0)
    max_obs = float(centers[int(nonzero[-1])] + 0.5 * de)
    return {
        "sample_count": total,
        "mean_ev": mean_ev,
        "median_ev": p50,
        "p90_ev": p90,
        "p99_ev": p99,
        "max_ev": max_obs,
        "bin_centers_ev": centers.tolist(),
        "pdf_per_ev": pdf.tolist(),
    }


def _build_case_result(
    case: Turner2013Case,
    *,
    device: str,
    quick: bool,
    rf_cycles: int,
    avg_cycles: int,
    init_ppc: int,
    macro_weight: float,
    wall_time_s: float,
    ne_avg: np.ndarray,
    ni_avg: np.ndarray,
    phi_avg: np.ndarray,
    te_avg: np.ndarray,
    eedf_counts: np.ndarray,
    iedf_counts: np.ndarray,
    bookkeeping: dict[str, Any],
    collision_tallies: dict[str, int],
    max_poisson_radial_spread_v: float,
    electron_table_sha256: str,
    ion_table_sha256: str,
) -> dict[str, Any]:
    mid = case.nx // 2
    ne_mid = float(ne_avg[mid])
    ni_mid = float(ni_avg[mid])
    phi_mid = float(phi_avg[mid])
    te_mid = float(te_avg[mid])
    ref_n = case.ref_midplane_density_m3
    rel_dev_ne_pct = 100.0 * (ne_mid - ref_n) / ref_n
    rel_dev_ni_pct = 100.0 * (ni_mid - ref_n) / ref_n
    within_band = bool(case.ref_band_low_m3 <= ni_mid <= case.ref_band_high_m3)
    within_10pct = bool(abs(rel_dev_ni_pct) <= 10.0)

    eedf_summary = _summarize_histogram_energies(eedf_counts, EEDF_MAX_EV)
    eedf_total = max(int(np.sum(eedf_counts)), 1)
    de_e = EEDF_MAX_EV / float(EEDF_BINS)
    centers_e = (np.arange(EEDF_BINS, dtype=np.float64) + 0.5) * de_e
    eedf_summary["t_eff_ev"] = (2.0 / 3.0) * eedf_summary["mean_ev"]
    eedf_summary["tail_above_19p82ev_frac"] = float(np.sum(eedf_counts[centers_e >= 19.82]) / float(eedf_total))
    eedf_summary["tail_above_24p59ev_frac"] = float(np.sum(eedf_counts[centers_e >= 24.59]) / float(eedf_total))

    iedf_summary = _summarize_histogram_energies(iedf_counts, IEDF_MAX_EV)

    x_m = np.linspace(0.0, case.gap_m, case.nx + 1, dtype=np.float64)
    total_steps = rf_cycles * case.steps_per_cycle
    return {
        "case": case.to_dict(),
        "run_config": {
            "device": device,
            "quick": bool(quick),
            "rf_cycles": int(rf_cycles),
            "avg_cycles": int(avg_cycles),
            "total_steps": int(total_steps),
            "init_ppc": int(init_ppc),
            "init_macro_particles_per_species": int(case.nx * init_ppc),
            "macro_weight_m2": float(macro_weight),
            "wall_time_s": float(wall_time_s),
            "steps_per_second": float(total_steps / max(wall_time_s, 1.0e-9)),
            "electron_table_sha256": electron_table_sha256,
            "ion_table_sha256": ion_table_sha256,
            "max_poisson_radial_spread_v": float(max_poisson_radial_spread_v),
        },
        "midplane_metrics": {
            "x_mid_m": float(x_m[mid]),
            "ne_midplane_m3": ne_mid,
            "ni_midplane_m3": ni_mid,
            "phi_midplane_v": phi_mid,
            "te_midplane_ev": te_mid,
            "ne_peak_m3": float(np.max(ne_avg)),
            "ni_peak_m3": float(np.max(ni_avg)),
            "ref_midplane_density_m3": ref_n,
            "ref_band_low_m3": case.ref_band_low_m3,
            "ref_band_high_m3": case.ref_band_high_m3,
            "rel_dev_ne_pct": float(rel_dev_ne_pct),
            "rel_dev_ni_pct": float(rel_dev_ni_pct),
            "within_published_band": within_band,
            "within_10pct": within_10pct,
            "paper_reference": f"M. M. Turner et al., Phys. Plasmas 20, 013507 (2013), {case.paper_table}, {case.paper_figure}",
        },
        "profiles": {
            "x_m": x_m.tolist(),
            "ne_m3": ne_avg.tolist(),
            "ni_m3": ni_avg.tolist(),
            "phi_v": phi_avg.tolist(),
            "te_ev": te_avg.tolist(),
        },
        "eedf_midplane": eedf_summary,
        "iedf_electrodes": iedf_summary,
        "bookkeeping": bookkeeping,
        "collision_tallies": collision_tallies,
    }


def _apply_turner_electron_mcc_cpu(
    electrons: ParticleArrays,
    e_mcc: NullCollisionMCC,
    dt_s: float,
    rng: np.random.Generator,
    r_mid: float,
) -> tuple[ParticleArrays, ParticleArrays, ParticleArrays, int, int, int, int]:
    """Null-collision e-He MCC step using Open-CFT's ``UniformSigmaTable`` with Turner et al. (2013) Sec. II kinematics.

    Kinematics match Turner et al. (2013) Section II exactly:
      - Elastic: isotropic direction with ``dE = (2 m_e / M_He) * (1 - cos(chi)) * E`` recoil loss.
      - Triplet (19.82 eV) and singlet (20.61 eV) excitation: threshold loss, isotropic scattering.
      - Ionization (24.59 eV): equal energy sharing ``E_pri = E_sec = 0.5 * (E - 24.59 eV)``,
        isotropic scattering of both electrons, ion born with 300 K Maxwellian neutral velocity.
    """

    count = electrons.count
    prob = e_mcc.collision_probability(dt_s)
    if count == 0 or prob <= 0.0:
        empty = ParticleArrays.empty()
        return electrons, empty, empty, 0, 0, 0, 0

    cand = rng.random(count) < prob
    idx = np.flatnonzero(cand)
    if idx.size == 0:
        empty = ParticleArrays.empty()
        return electrons, empty, empty, 0, 0, 0, 0

    vx = electrons.vr_m_per_s.copy()
    vy = electrons.vt_m_per_s.copy()
    vz = electrons.vz_m_per_s.copy()

    vx_c = vx[idx]
    vy_c = vy[idx]
    vz_c = vz[idx]
    v2 = vx_c * vx_c + vy_c * vy_c + vz_c * vz_c
    speed = np.sqrt(v2)
    energy = electron_energy_ev(vx_c, vy_c, vz_c)

    sigma = e_mcc.table.lookup(energy)  # (4, n_cand): elastic, exc1, exc2, ionization
    n_g = e_mcc.neutral_density_per_m3
    nu = n_g * sigma * speed[None, :]
    c0 = nu[0]
    c1 = c0 + nu[1]
    c2 = c1 + nu[2]
    c3 = c2 + nu[3]
    sel = rng.random(idx.size) * e_mcc.nu_max

    is_el = sel < c0
    is_ex1 = (~is_el) & (sel < c1)
    is_ex2 = (~is_el) & (~is_ex1) & (sel < c2)
    is_iz = (~is_el) & (~is_ex1) & (~is_ex2) & (sel < c3)

    thresholds = e_mcc.table.thresholds_ev
    n_el = int(np.count_nonzero(is_el))
    n_ex1 = int(np.count_nonzero(is_ex1))
    n_ex2 = int(np.count_nonzero(is_ex2))
    n_iz = int(np.count_nonzero(is_iz))

    if n_el:
        el_i = idx[is_el]
        u1 = rng.random(n_el)
        u2 = rng.random(n_el)
        nx_d, ny_d, nz_d = isotropic_velocity(np.ones(n_el, dtype=np.float64), u1, u2)
        spd_el = speed[is_el]
        inv_spd = np.where(spd_el > 0.0, 1.0 / np.maximum(spd_el, 1.0e-30), 0.0)
        cos_sc = (vx_c[is_el] * nx_d + vy_c[is_el] * ny_d + vz_c[is_el] * nz_d) * inv_spd
        e_new = np.maximum(energy[is_el] * (1.0 - _TWO_ME_OVER_MHE * (1.0 - cos_sc)), 0.0)
        spd_new = electron_speed_from_energy(e_new)
        vx[el_i] = spd_new * nx_d
        vy[el_i] = spd_new * ny_d
        vz[el_i] = spd_new * nz_d

    if n_ex1:
        ex1_i = idx[is_ex1]
        rem = np.maximum(energy[is_ex1] - thresholds[1], 0.0)
        spd_new = electron_speed_from_energy(rem)
        nvx, nvy, nvz = isotropic_velocity(spd_new, rng.random(n_ex1), rng.random(n_ex1))
        vx[ex1_i], vy[ex1_i], vz[ex1_i] = nvx, nvy, nvz

    if n_ex2:
        ex2_i = idx[is_ex2]
        rem = np.maximum(energy[is_ex2] - thresholds[2], 0.0)
        spd_new = electron_speed_from_energy(rem)
        nvx, nvy, nvz = isotropic_velocity(spd_new, rng.random(n_ex2), rng.random(n_ex2))
        vx[ex2_i], vy[ex2_i], vz[ex2_i] = nvx, nvy, nvz

    new_e = ParticleArrays.empty()
    new_i = ParticleArrays.empty()
    if n_iz:
        iz_i = idx[is_iz]
        avail = np.maximum(energy[is_iz] - thresholds[3], 0.0)
        half_e = 0.5 * avail
        spd_half = electron_speed_from_energy(half_e)
        pvx, pvy, pvz = isotropic_velocity(spd_half, rng.random(n_iz), rng.random(n_iz))
        vx[iz_i], vy[iz_i], vz[iz_i] = pvx, pvy, pvz
        svx, svy, svz = isotropic_velocity(spd_half, rng.random(n_iz), rng.random(n_iz))
        ivx, ivy, ivz = maxwellian_velocity(
            e_mcc.ion_species.mass_kg, e_mcc.config.neutral_temperature_k, rng.random((4, n_iz))
        )
        b_z = electrons.z_m[iz_i].copy()
        b_r = np.full(n_iz, r_mid, dtype=np.float64)
        new_e = ParticleArrays(b_r.copy(), b_z.copy(), svx, svy, svz)
        new_i = ParticleArrays(b_r, b_z, ivx, ivy, ivz)

    updated = ParticleArrays(electrons.r_m, electrons.z_m, vx, vy, vz)
    return updated, new_e, new_i, n_el, n_ex1, n_ex2, n_iz


def run_case_cpu(
    case: Turner2013Case,
    *,
    rf_cycles: int,
    avg_cycles: int,
    init_ppc: int,
    seed: int,
    quick: bool,
) -> dict[str, Any]:
    """Run one Turner et al. (2013) case on CPU using Open-CFT's core PIC2D components directly."""

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + case.case_id * 1009)
    grid, masks, radial_weights = build_planar_axial_mesh(case)
    poisson = Poisson2D(masks, PoissonConfig2D(method="direct"))

    electrons, ions, macro_weight = _initialize_plasma_1d(case, init_ppc, rng)
    elec_sp = electron_species(macro_weight)
    ion_sp = helium_ion_species(macro_weight)

    he_e_xs = build_helium_electron_cross_sections()
    he_i_xs, he_i_cfg = build_helium_ion_cross_sections()
    mcc_cfg = MCCConfig(
        neutral_density_per_m3=case.neutral_density_m3,
        neutral_temperature_k=case.gas_temp_k,
        energy_step_ev=0.1,
        energy_max_ev=2000.0,
    )
    e_mcc = NullCollisionMCC(he_e_xs, mcc_cfg, ion_sp)
    i_mcc = IonNullCollisionMCC(he_i_xs, mcc_cfg, he_i_cfg, ion_sp, masks)

    dt = case.dt_s
    dz = case.dx_m
    nx = case.nx
    node_vol = _node_volumes_1d(nx, dz)
    r_mid = 0.5 * UNIT_AREA_RADIUS_M

    total_steps = rf_cycles * case.steps_per_cycle
    avg_start_step = max(0, total_steps - avg_cycles * case.steps_per_cycle)

    # Initial -dt/2 leapfrog rewind using Open-CFT Poisson + EC gather + Boris push
    def _solve_phi_and_ez(e_arr: ParticleArrays, i_arr: ParticleArrays, v_left: float) -> tuple[np.ndarray, float]:
        q_e = kernels.deposit_node_charge(masks, elec_sp, e_arr, fixed_point=True) if e_arr.count else np.zeros(grid.node_shape)
        q_i = kernels.deposit_node_charge(masks, ion_sp, i_arr, fixed_point=True) if i_arr.count else np.zeros(grid.node_shape)
        q_1d = (q_e + q_i).sum(axis=0)
        q_2d = radial_weights[:, None] * q_1d[None, :]
        res = poisson.solve(q_2d, BoundaryPotentials(anode_v=v_left, exit_v=0.0))
        spread = float(np.max(np.abs(res.phi_v - res.phi_v[0:1, :])))
        return res.phi_v, spread

    phi_0, max_radial_spread = _solve_phi_and_ez(electrons, ions, rf_electrode_voltage_v(case.v_rf_v, case.freq_hz, 0.0))
    if electrons.count:
        _, ez_e = kernels.gather_electric_field_ec(grid, phi_0, electrons.r_m, electrons.z_m)
        z0 = np.zeros(electrons.count, dtype=np.float64)
        evr, evt, evz = kernels.boris_push(
            electrons.vr_m_per_s, electrons.vt_m_per_s, electrons.vz_m_per_s,
            z0, ez_e, z0, z0, elec_sp.charge_c, elec_sp.mass_kg, -0.5 * dt,
        )
        electrons = ParticleArrays(electrons.r_m, electrons.z_m, evr, evt, evz)
    if ions.count:
        _, ez_i = kernels.gather_electric_field_ec(grid, phi_0, ions.r_m, ions.z_m)
        z0 = np.zeros(ions.count, dtype=np.float64)
        ivr, ivt, ivz = kernels.boris_push(
            ions.vr_m_per_s, ions.vt_m_per_s, ions.vz_m_per_s,
            z0, ez_i, z0, z0, ion_sp.charge_c, ion_sp.mass_kg, -0.5 * dt,
        )
        ions = ParticleArrays(ions.r_m, ions.z_m, ivr, ivt, ivz)

    # Bookkeeping and diagnostic accumulators
    e_init = electrons.count
    i_init = ions.count
    e_born = 0
    i_born = 0
    e_lost_left = 0
    e_lost_right = 0
    i_lost_left = 0
    i_lost_right = 0

    tally_elastic = 0
    tally_exc_triplet = 0
    tally_exc_singlet = 0
    tally_ionization = 0
    tally_cex = 0
    tally_mex = 0

    ne_acc = np.zeros(nx + 1, dtype=np.float64)
    ni_acc = np.zeros(nx + 1, dtype=np.float64)
    phi_acc = np.zeros(nx + 1, dtype=np.float64)
    te_num_acc = np.zeros(nx + 1, dtype=np.float64)
    te_den_acc = np.zeros(nx + 1, dtype=np.float64)
    avg_samples = 0

    eedf_counts = np.zeros(EEDF_BINS, dtype=np.int64)
    iedf_counts = np.zeros(IEDF_BINS, dtype=np.int64)
    eedf_stride = max(1, case.steps_per_cycle // 8)
    mid_lo = 0.45 * case.gap_m
    mid_hi = 0.55 * case.gap_m

    for step in range(total_steps):
        t_now = step * dt
        v_left = rf_electrode_voltage_v(case.v_rf_v, case.freq_hz, t_now)
        phi_2d, spread = _solve_phi_and_ez(electrons, ions, v_left)
        if spread > max_radial_spread:
            max_radial_spread = spread

        in_avg = step >= avg_start_step
        if in_avg:
            ne_acc += _deposit_1d_cic(electrons.z_m, nx, dz, macro_weight) / node_vol
            ni_acc += _deposit_1d_cic(ions.z_m, nx, dz, macro_weight) / node_vol
            phi_acc += phi_2d[0, :]
            if electrons.count:
                e_ke_ev = (0.5 * ELECTRON_MASS_KG / EV_J) * electrons.speed_squared()
                te_num_acc += _deposit_1d_cic(electrons.z_m, nx, dz, (2.0 / 3.0) * e_ke_ev)
                te_den_acc += _deposit_1d_cic(electrons.z_m, nx, dz, 1.0)
                if (step - avg_start_step) % eedf_stride == 0:
                    mid_mask = (electrons.z_m >= mid_lo) & (electrons.z_m <= mid_hi)
                    if np.any(mid_mask):
                        bins = np.floor(e_ke_ev[mid_mask] * (EEDF_BINS / EEDF_MAX_EV)).astype(np.int64)
                        valid = (bins >= 0) & (bins < EEDF_BINS)
                        if np.any(valid):
                            np.add.at(eedf_counts, bins[valid], 1)
            avg_samples += 1

        # Push electrons (Open-CFT EC gather + Boris push + 1D axial advance + absorbing electrodes)
        if electrons.count:
            _, ez_e = kernels.gather_electric_field_ec(grid, phi_2d, electrons.r_m, electrons.z_m)
            z0 = np.zeros(electrons.count, dtype=np.float64)
            evr, evt, evz = kernels.boris_push(
                electrons.vr_m_per_s, electrons.vt_m_per_s, electrons.vz_m_per_s,
                z0, ez_e, z0, z0, elec_sp.charge_c, elec_sp.mass_kg, dt,
            )
            z_new = electrons.z_m + evz * dt
            left = z_new < 0.0
            right = z_new >= case.gap_m
            e_lost_left += int(np.count_nonzero(left))
            e_lost_right += int(np.count_nonzero(right))
            keep = ~(left | right)
            electrons = ParticleArrays(
                electrons.r_m[keep], z_new[keep], evr[keep], evt[keep], evz[keep],
            )

        # Push ions (Open-CFT EC gather + Boris push + 1D axial advance + absorbing electrodes)
        if ions.count:
            _, ez_i = kernels.gather_electric_field_ec(grid, phi_2d, ions.r_m, ions.z_m)
            z0 = np.zeros(ions.count, dtype=np.float64)
            ivr, ivt, ivz = kernels.boris_push(
                ions.vr_m_per_s, ions.vt_m_per_s, ions.vz_m_per_s,
                z0, ez_i, z0, z0, ion_sp.charge_c, ion_sp.mass_kg, dt,
            )
            z_new = ions.z_m + ivz * dt
            left = z_new < 0.0
            right = z_new >= case.gap_m
            lost = left | right
            n_left = int(np.count_nonzero(left))
            n_right = int(np.count_nonzero(right))
            i_lost_left += n_left
            i_lost_right += n_right
            if (in_avg or quick) and (n_left + n_right) > 0:
                ke_ev = (0.5 * HELIUM_MASS_KG / EV_J) * (
                    ivr[lost] ** 2 + ivt[lost] ** 2 + ivz[lost] ** 2
                )
                bins = np.floor(ke_ev * (IEDF_BINS / IEDF_MAX_EV)).astype(np.int64)
                bins = np.clip(bins, 0, IEDF_BINS - 1)
                np.add.at(iedf_counts, bins, 1)
            keep = ~lost
            ions = ParticleArrays(ions.r_m[keep], z_new[keep], ivr[keep], ivt[keep], ivz[keep])

        # Turner et al. (2013) Sec. II e-He MCC (elastic recoil + 19.82/20.61 eV exc + equal-sharing 24.59 eV iz)
        if electrons.count:
            electrons, new_e, new_i, n_el, n_ex1, n_ex2, n_iz = _apply_turner_electron_mcc_cpu(
                electrons, e_mcc, dt, rng, r_mid
            )
            tally_elastic += n_el
            tally_exc_triplet += n_ex1
            tally_exc_singlet += n_ex2
            tally_ionization += n_iz
            if new_e.count:
                electrons = electrons.append(new_e)
                ions = ions.append(new_i)
                e_born += new_e.count
                i_born += new_i.count

        # Open-CFT IonNullCollisionMCC (He+-He: Phelps backward CEX + isotropic MEX)
        if ions.count:
            ion_res = i_mcc.apply(ions, dt, rng, hand_off_fast_neutrals=True)
            ions = ion_res.ions
            tally_cex += ion_res.tally.cex
            tally_mex += ion_res.tally.mex

    inv_n = 1.0 / float(max(avg_samples, 1))
    ne_avg = ne_acc * inv_n
    ni_avg = ni_acc * inv_n
    phi_avg = phi_acc * inv_n
    te_avg = np.where(te_den_acc > 0.0, te_num_acc / np.maximum(te_den_acc, 1.0e-30), 0.0)

    e_final = electrons.count
    i_final = ions.count
    e_balance_err = e_final - (e_init + e_born - e_lost_left - e_lost_right)
    i_balance_err = i_final - (i_init + i_born - i_lost_left - i_lost_right)
    net_q_init_c = ELEMENTARY_CHARGE_C * macro_weight * (i_init - e_init)
    net_q_final_c = ELEMENTARY_CHARGE_C * macro_weight * (i_final - e_final)
    net_q_boundary_c = ELEMENTARY_CHARGE_C * macro_weight * (
        (e_lost_left + e_lost_right) - (i_lost_left + i_lost_right)
    )
    q_conservation_err_c = (net_q_final_c - net_q_init_c) - net_q_boundary_c

    bookkeeping = {
        "e_init": int(e_init),
        "e_born_ionization": int(e_born),
        "e_lost_left": int(e_lost_left),
        "e_lost_right": int(e_lost_right),
        "e_final": int(e_final),
        "e_balance_error": int(e_balance_err),
        "i_init": int(i_init),
        "i_born_ionization": int(i_born),
        "i_lost_left": int(i_lost_left),
        "i_lost_right": int(i_lost_right),
        "i_final": int(i_final),
        "i_balance_error": int(i_balance_err),
        "net_charge_init_c": float(net_q_init_c),
        "net_charge_final_c": float(net_q_final_c),
        "net_charge_boundary_c": float(net_q_boundary_c),
        "charge_conservation_error_c": float(q_conservation_err_c),
    }
    collision_tallies = {
        "elastic": int(tally_elastic),
        "excitation_triplet_19p82ev": int(tally_exc_triplet),
        "excitation_singlet_20p61ev": int(tally_exc_singlet),
        "ionization_24p59ev": int(tally_ionization),
        "ion_cex_backward": int(tally_cex),
        "ion_mex_isotropic": int(tally_mex),
    }
    wall_s = time.perf_counter() - t0
    return _build_case_result(
        case,
        device="cpu",
        quick=quick,
        rf_cycles=rf_cycles,
        avg_cycles=avg_cycles,
        init_ppc=init_ppc,
        macro_weight=macro_weight,
        wall_time_s=wall_s,
        ne_avg=ne_avg,
        ni_avg=ni_avg,
        phi_avg=phi_avg,
        te_avg=te_avg,
        eedf_counts=eedf_counts,
        iedf_counts=iedf_counts,
        bookkeeping=bookkeeping,
        collision_tallies=collision_tallies,
        max_poisson_radial_spread_v=max_radial_spread,
        electron_table_sha256=e_mcc.table.sha256(),
        ion_table_sha256=i_mcc.table.sha256(),
    )


# ---------------------------------------------------------------------------
# GPU-resident NVIDIA Warp 1D3V PIC-MCC kernels (--device cuda)
# ---------------------------------------------------------------------------

if wp is not None:
    _F64 = wp.float64

    @wp.func
    def _wp_sigma_lookup(
        table: wp.array(dtype=_F64),
        points: int,
        step_ev: _F64,
        max_ev: _F64,
        energy: _F64,
        row: int,
    ) -> _F64:
        e = wp.clamp(energy, _F64(0.0), max_ev)
        pos = e / step_ev
        idx = wp.min(int(wp.floor(pos)), points - 2)
        frac = pos - _F64(idx)
        base = row * points + idx
        return table[base] + frac * (table[base + 1] - table[base])

    @wp.kernel
    def _wp_deposit_1d_charge(
        z: wp.array(dtype=_F64),
        alive: wp.array(dtype=wp.int32),
        count_arr: wp.array(dtype=wp.int32),
        nx: int,
        inv_dz: _F64,
        q_weight: _F64,
        q_node: wp.array(dtype=_F64),
    ):
        p = wp.tid()
        if p >= count_arr[0] or alive[p] == 0:
            return
        fz = wp.clamp(z[p] * inv_dz, _F64(0.0), _F64(nx) - _F64(1.0e-12))
        j = int(wp.floor(fz))
        t = fz - _F64(j)
        wp.atomic_add(q_node, j, (_F64(1.0) - t) * q_weight)
        wp.atomic_add(q_node, j + 1, t * q_weight)

    @wp.kernel
    def _wp_thomas_poisson_1d(
        q_node: wp.array(dtype=_F64),
        phi: wp.array(dtype=_F64),
        c_prime: wp.array(dtype=_F64),
        d_prime: wp.array(dtype=_F64),
        nx: int,
        scale_dz_over_eps0: _F64,
        v_left: _F64,
        v_right: _F64,
    ):
        phi[0] = v_left
        phi[nx] = v_right
        m = nx - 1
        if m <= 0:
            return
        rhs0 = q_node[1] * scale_dz_over_eps0 + v_left
        if m == 1:
            phi[1] = _F64(0.5) * (rhs0 + v_right)
            return
        c_prime[0] = _F64(-0.5)
        d_prime[0] = _F64(0.5) * rhs0
        for k in range(1, m):
            rk = q_node[k + 1] * scale_dz_over_eps0
            if k == m - 1:
                rk = rk + v_right
            denom = _F64(2.0) + c_prime[k - 1]
            c_prime[k] = _F64(-1.0) / denom
            d_prime[k] = (rk + d_prime[k - 1]) / denom
        phi[m] = d_prime[m - 1]
        for rev in range(1, m):
            k = m - 1 - rev
            phi[k + 1] = d_prime[k] - c_prime[k] * phi[k + 2]

    @wp.kernel
    def _wp_accumulate_avg_fields(
        z_e: wp.array(dtype=_F64),
        vx_e: wp.array(dtype=_F64),
        vy_e: wp.array(dtype=_F64),
        vz_e: wp.array(dtype=_F64),
        alive_e: wp.array(dtype=wp.int32),
        count_e: wp.array(dtype=wp.int32),
        nx: int,
        inv_dz: _F64,
        macro_weight: _F64,
        ne_acc: wp.array(dtype=_F64),
        te_num_acc: wp.array(dtype=_F64),
        te_den_acc: wp.array(dtype=_F64),
        sample_eedf: int,
        mid_lo: _F64,
        mid_hi: _F64,
        eedf_counts: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        if p >= count_e[0] or alive_e[p] == 0:
            return
        zp = z_e[p]
        fz = wp.clamp(zp * inv_dz, _F64(0.0), _F64(nx) - _F64(1.0e-12))
        j = int(wp.floor(fz))
        t = fz - _F64(j)
        w0 = _F64(1.0) - t
        w1 = t
        wp.atomic_add(ne_acc, j, w0 * macro_weight)
        wp.atomic_add(ne_acc, j + 1, w1 * macro_weight)
        v2 = vx_e[p] * vx_e[p] + vy_e[p] * vy_e[p] + vz_e[p] * vz_e[p]
        ke_ev = _F64(_HALF_ME_OVER_EV) * v2
        te_val = _F64(_TWO_THIRDS) * ke_ev
        wp.atomic_add(te_num_acc, j, w0 * te_val)
        wp.atomic_add(te_num_acc, j + 1, w1 * te_val)
        wp.atomic_add(te_den_acc, j, w0)
        wp.atomic_add(te_den_acc, j + 1, w1)
        if sample_eedf != 0 and zp >= mid_lo and zp <= mid_hi:
            b = int(wp.floor(ke_ev * _F64(_EEDF_SCALE)))
            if b >= 0 and b < EEDF_BINS:
                wp.atomic_add(eedf_counts, b, wp.int64(1))

    @wp.kernel
    def _wp_accumulate_avg_ions_and_phi(
        z_i: wp.array(dtype=_F64),
        alive_i: wp.array(dtype=wp.int32),
        count_i: wp.array(dtype=wp.int32),
        nx: int,
        inv_dz: _F64,
        macro_weight: _F64,
        ni_acc: wp.array(dtype=_F64),
    ):
        p = wp.tid()
        if p >= count_i[0] or alive_i[p] == 0:
            return
        fz = wp.clamp(z_i[p] * inv_dz, _F64(0.0), _F64(nx) - _F64(1.0e-12))
        j = int(wp.floor(fz))
        t = fz - _F64(j)
        wp.atomic_add(ni_acc, j, (_F64(1.0) - t) * macro_weight)
        wp.atomic_add(ni_acc, j + 1, t * macro_weight)

    @wp.kernel
    def _wp_add_phi(phi: wp.array(dtype=_F64), phi_acc: wp.array(dtype=_F64)):
        j = wp.tid()
        phi_acc[j] = phi_acc[j] + phi[j]

    @wp.kernel
    def _wp_push_1d(
        z: wp.array(dtype=_F64),
        vx: wp.array(dtype=_F64),
        vy: wp.array(dtype=_F64),
        vz: wp.array(dtype=_F64),
        alive: wp.array(dtype=wp.int32),
        count_arr: wp.array(dtype=wp.int32),
        phi: wp.array(dtype=_F64),
        nx: int,
        inv_dz: _F64,
        gap_m: _F64,
        q_over_m: _F64,
        dt: _F64,
        advance_pos: int,
        record_iedf: int,
        mass_kg: _F64,
        lost_counts: wp.array(dtype=wp.int64),
        lost_left_slot: int,
        lost_right_slot: int,
        iedf_counts: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        if p >= count_arr[0] or alive[p] == 0:
            return
        fz = wp.clamp(z[p] * inv_dz, _F64(0.0), _F64(nx) - _F64(1.0e-12))
        j = int(wp.floor(fz))
        # Exact Lewis (1970) energy-conserving staggered edge field E_z
        ez = -(phi[j + 1] - phi[j]) * inv_dz
        c2 = _F64(_C2)
        vx0 = vx[p]
        vy0 = vy[p]
        vz0 = vz[p]
        v2 = vx0 * vx0 + vy0 * vy0 + vz0 * vz0
        gamma = _F64(1.0) / wp.sqrt(_F64(1.0) - v2 / c2)
        ux = gamma * vx0
        uy = gamma * vy0
        uz = gamma * vz0 + q_over_m * ez * dt
        gamma_n = wp.sqrt(_F64(1.0) + (ux * ux + uy * uy + uz * uz) / c2)
        vx_n = ux / gamma_n
        vy_n = uy / gamma_n
        vz_n = uz / gamma_n
        vx[p] = vx_n
        vy[p] = vy_n
        vz[p] = vz_n
        if advance_pos != 0:
            z_new = z[p] + vz_n * dt
            if z_new < _F64(0.0):
                alive[p] = 0
                wp.atomic_add(lost_counts, lost_left_slot, wp.int64(1))
                if record_iedf != 0:
                    ke_ev = _F64(0.5) * mass_kg * (vx_n * vx_n + vy_n * vy_n + vz_n * vz_n) / _F64(EV_J)
                    b = wp.clamp(int(wp.floor(ke_ev * _F64(_IEDF_SCALE))), 0, IEDF_BINS - 1)
                    wp.atomic_add(iedf_counts, b, wp.int64(1))
            elif z_new >= gap_m:
                alive[p] = 0
                wp.atomic_add(lost_counts, lost_right_slot, wp.int64(1))
                if record_iedf != 0:
                    ke_ev = _F64(0.5) * mass_kg * (vx_n * vx_n + vy_n * vy_n + vz_n * vz_n) / _F64(EV_J)
                    b = wp.clamp(int(wp.floor(ke_ev * _F64(_IEDF_SCALE))), 0, IEDF_BINS - 1)
                    wp.atomic_add(iedf_counts, b, wp.int64(1))
            else:
                z[p] = z_new

    @wp.kernel
    def _wp_snapshot_count(src: wp.array(dtype=wp.int32), dst: wp.array(dtype=wp.int32)):
        dst[0] = src[0]

    @wp.kernel
    def _wp_electron_mcc_he(
        z_e: wp.array(dtype=_F64),
        vx_e: wp.array(dtype=_F64),
        vy_e: wp.array(dtype=_F64),
        vz_e: wp.array(dtype=_F64),
        alive_e: wp.array(dtype=wp.int32),
        count_e: wp.array(dtype=wp.int32),
        n_snap_e: wp.array(dtype=wp.int32),
        cap_e: int,
        z_i: wp.array(dtype=_F64),
        vx_i: wp.array(dtype=_F64),
        vy_i: wp.array(dtype=_F64),
        vz_i: wp.array(dtype=_F64),
        alive_i: wp.array(dtype=wp.int32),
        count_i: wp.array(dtype=wp.int32),
        cap_i: int,
        table: wp.array(dtype=_F64),
        points: int,
        step_ev: _F64,
        max_ev: _F64,
        n_g: _F64,
        nu_max: _F64,
        prob: _F64,
        ion_vth: _F64,
        step_seed: int,
        tallies: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        if p >= n_snap_e[0] or alive_e[p] == 0:
            return
        state = wp.rand_init(step_seed, p)
        if _F64(wp.randf(state)) >= prob:
            return
        vx0 = vx_e[p]
        vy0 = vy_e[p]
        vz0 = vz_e[p]
        v2 = vx0 * vx0 + vy0 * vy0 + vz0 * vz0
        speed = wp.sqrt(v2)
        energy = _F64(_HALF_ME_OVER_EV) * v2
        s_el = _wp_sigma_lookup(table, points, step_ev, max_ev, energy, 0)
        s_ex1 = _wp_sigma_lookup(table, points, step_ev, max_ev, energy, 1)
        s_ex2 = _wp_sigma_lookup(table, points, step_ev, max_ev, energy, 2)
        s_iz = _wp_sigma_lookup(table, points, step_ev, max_ev, energy, 3)
        c0 = n_g * s_el * speed
        c1 = c0 + n_g * s_ex1 * speed
        c2 = c1 + n_g * s_ex2 * speed
        c3 = c2 + n_g * s_iz * speed
        sel = _F64(wp.randf(state)) * nu_max
        if sel < c0:
            # Elastic: isotropic with exact Turner 2013 recoil energy loss (2 m_e / M_He) * (1 - cos(chi))
            u1 = _F64(wp.randf(state))
            u2 = _F64(wp.randf(state))
            cos_c = _F64(1.0) - _F64(2.0) * u1
            sin_c = wp.sqrt(wp.max(_F64(0.0), _F64(1.0) - cos_c * cos_c))
            phi_a = _F64(6.283185307179586) * u2
            nx_d = sin_c * wp.cos(phi_a)
            ny_d = sin_c * wp.sin(phi_a)
            nz_d = cos_c
            spd = speed
            if speed > _F64(0.0):
                cos_sc = (vx0 * nx_d + vy0 * ny_d + vz0 * nz_d) / speed
                e_new = wp.max(energy * (_F64(1.0) - _F64(_TWO_ME_OVER_MHE) * (_F64(1.0) - cos_sc)), _F64(0.0))
                spd = wp.sqrt(_F64(_TWO_EV_OVER_ME) * e_new)
            vx_e[p] = spd * nx_d
            vy_e[p] = spd * ny_d
            vz_e[p] = spd * nz_d
            wp.atomic_add(tallies, 0, wp.int64(1))
        elif sel < c1:
            # Triplet excitation 19.82 eV
            rem = wp.max(energy - _F64(19.82), _F64(0.0))
            spd = wp.sqrt(_F64(_TWO_EV_OVER_ME) * rem)
            u1 = _F64(wp.randf(state))
            u2 = _F64(wp.randf(state))
            cos_c = _F64(1.0) - _F64(2.0) * u1
            sin_c = wp.sqrt(wp.max(_F64(0.0), _F64(1.0) - cos_c * cos_c))
            phi_a = _F64(6.283185307179586) * u2
            vx_e[p] = spd * sin_c * wp.cos(phi_a)
            vy_e[p] = spd * sin_c * wp.sin(phi_a)
            vz_e[p] = spd * cos_c
            wp.atomic_add(tallies, 1, wp.int64(1))
        elif sel < c2:
            # Singlet excitation 20.61 eV
            rem = wp.max(energy - _F64(20.61), _F64(0.0))
            spd = wp.sqrt(_F64(_TWO_EV_OVER_ME) * rem)
            u1 = _F64(wp.randf(state))
            u2 = _F64(wp.randf(state))
            cos_c = _F64(1.0) - _F64(2.0) * u1
            sin_c = wp.sqrt(wp.max(_F64(0.0), _F64(1.0) - cos_c * cos_c))
            phi_a = _F64(6.283185307179586) * u2
            vx_e[p] = spd * sin_c * wp.cos(phi_a)
            vy_e[p] = spd * sin_c * wp.sin(phi_a)
            vz_e[p] = spd * cos_c
            wp.atomic_add(tallies, 2, wp.int64(1))
        elif sel < c3:
            # Ionization 24.59 eV: exact Turner et al. (2013) Sec. II equal energy sharing
            avail = wp.max(energy - _F64(24.59), _F64(0.0))
            e_sec = _F64(0.5) * avail
            e_pri = _F64(0.5) * avail
            spd_p = wp.sqrt(_F64(_TWO_EV_OVER_ME) * e_pri)
            u1 = _F64(wp.randf(state))
            u2 = _F64(wp.randf(state))
            cos_c = _F64(1.0) - _F64(2.0) * u1
            sin_c = wp.sqrt(wp.max(_F64(0.0), _F64(1.0) - cos_c * cos_c))
            phi_a = _F64(6.283185307179586) * u2
            vx_e[p] = spd_p * sin_c * wp.cos(phi_a)
            vy_e[p] = spd_p * sin_c * wp.sin(phi_a)
            vz_e[p] = spd_p * cos_c

            spd_s = wp.sqrt(_F64(_TWO_EV_OVER_ME) * e_sec)
            u3 = _F64(wp.randf(state))
            u4 = _F64(wp.randf(state))
            cos_s = _F64(1.0) - _F64(2.0) * u3
            sin_s = wp.sqrt(wp.max(_F64(0.0), _F64(1.0) - cos_s * cos_s))
            phi_s = _F64(6.283185307179586) * u4

            u5 = wp.max(_F64(wp.randf(state)), _F64(1.0e-300))
            u6 = _F64(wp.randf(state))
            u7 = wp.max(_F64(wp.randf(state)), _F64(1.0e-300))
            u8 = _F64(wp.randf(state))
            rad1 = wp.sqrt(_F64(-2.0) * wp.log(u5))
            rad2 = wp.sqrt(_F64(-2.0) * wp.log(u7))
            ivx = ion_vth * rad1 * wp.cos(_F64(6.283185307179586) * u6)
            ivy = ion_vth * rad1 * wp.sin(_F64(6.283185307179586) * u6)
            ivz = ion_vth * rad2 * wp.cos(_F64(6.283185307179586) * u8)

            ne_slot = wp.atomic_add(count_e, 0, 1)
            ni_slot = wp.atomic_add(count_i, 0, 1)
            if ne_slot < cap_e and ni_slot < cap_i:
                zp = z_e[p]
                z_e[ne_slot] = zp
                vx_e[ne_slot] = spd_s * sin_s * wp.cos(phi_s)
                vy_e[ne_slot] = spd_s * sin_s * wp.sin(phi_s)
                vz_e[ne_slot] = spd_s * cos_s
                alive_e[ne_slot] = 1
                z_i[ni_slot] = zp
                vx_i[ni_slot] = ivx
                vy_i[ni_slot] = ivy
                vz_i[ni_slot] = ivz
                alive_i[ni_slot] = 1
                wp.atomic_add(tallies, 3, wp.int64(1))
            else:
                wp.atomic_add(tallies, 6, wp.int64(1))  # overflow flag

    @wp.kernel
    def _wp_ion_mcc_he(
        vx_i: wp.array(dtype=_F64),
        vy_i: wp.array(dtype=_F64),
        vz_i: wp.array(dtype=_F64),
        alive_i: wp.array(dtype=wp.int32),
        count_i: wp.array(dtype=wp.int32),
        table: wp.array(dtype=_F64),
        points: int,
        step_ev: _F64,
        max_ev: _F64,
        n_g: _F64,
        nu_max: _F64,
        prob: _F64,
        ion_vth: _F64,
        step_seed: int,
        tallies: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        if p >= count_i[0] or alive_i[p] == 0:
            return
        state = wp.rand_init(step_seed, p)
        if _F64(wp.randf(state)) >= prob:
            return
        u1 = _F64(wp.randf(state))
        u2 = wp.max(_F64(wp.randf(state)), _F64(1.0e-300))
        u3 = _F64(wp.randf(state))
        u4 = wp.max(_F64(wp.randf(state)), _F64(1.0e-300))
        u5 = _F64(wp.randf(state))
        rad1 = wp.sqrt(_F64(-2.0) * wp.log(u2))
        rad2 = wp.sqrt(_F64(-2.0) * wp.log(u4))
        nvx = ion_vth * rad1 * wp.cos(_F64(6.283185307179586) * u3)
        nvy = ion_vth * rad1 * wp.sin(_F64(6.283185307179586) * u3)
        nvz = ion_vth * rad2 * wp.cos(_F64(6.283185307179586) * u5)
        ivx = vx_i[p]
        ivy = vy_i[p]
        ivz = vz_i[p]
        gx = ivx - nvx
        gy = ivy - nvy
        gz = ivz - nvz
        g2 = gx * gx + gy * gy + gz * gz
        g = wp.sqrt(g2)
        energy_lab = _F64(_HALF_MHE_OVER_EV) * g2
        nu_cex = n_g * _wp_sigma_lookup(table, points, step_ev, max_ev, energy_lab, 0) * g
        nu_mex = n_g * _wp_sigma_lookup(table, points, step_ev, max_ev, energy_lab, 1) * g
        sel = u1 * nu_max
        if sel < nu_cex:
            vx_i[p] = nvx
            vy_i[p] = nvy
            vz_i[p] = nvz
            wp.atomic_add(tallies, 4, wp.int64(1))
        elif sel < nu_cex + nu_mex:
            u6 = _F64(wp.randf(state))
            u7 = _F64(wp.randf(state))
            cos_c = _F64(1.0) - _F64(2.0) * u6
            sin_c = wp.sqrt(wp.max(_F64(0.0), _F64(1.0) - cos_c * cos_c))
            phi_a = _F64(6.283185307179586) * u7
            vx_i[p] = _F64(0.5) * (ivx + nvx) + _F64(0.5) * g * sin_c * wp.cos(phi_a)
            vy_i[p] = _F64(0.5) * (ivy + nvy) + _F64(0.5) * g * sin_c * wp.sin(phi_a)
            vz_i[p] = _F64(0.5) * (ivz + nvz) + _F64(0.5) * g * cos_c
            wp.atomic_add(tallies, 5, wp.int64(1))

    @wp.kernel
    def _wp_compact_species(
        z_src: wp.array(dtype=_F64),
        vx_src: wp.array(dtype=_F64),
        vy_src: wp.array(dtype=_F64),
        vz_src: wp.array(dtype=_F64),
        alive_src: wp.array(dtype=wp.int32),
        old_n: int,
        z_dst: wp.array(dtype=_F64),
        vx_dst: wp.array(dtype=_F64),
        vy_dst: wp.array(dtype=_F64),
        vz_dst: wp.array(dtype=_F64),
        alive_dst: wp.array(dtype=wp.int32),
        new_count: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        if p >= old_n or alive_src[p] == 0:
            return
        dst = wp.atomic_add(new_count, 0, 1)
        z_dst[dst] = z_src[p]
        vx_dst[dst] = vx_src[p]
        vy_dst[dst] = vy_src[p]
        vz_dst[dst] = vz_src[p]
        alive_dst[dst] = 1


def run_case_cuda(
    case: Turner2013Case,
    *,
    rf_cycles: int,
    avg_cycles: int,
    init_ppc: int,
    seed: int,
    quick: bool,
) -> dict[str, Any]:
    """Run one Turner et al. (2013) case on CUDA GPU using NVIDIA Warp 1D3V kernels."""

    if wp is None:
        raise RuntimeError("NVIDIA Warp is not installed; cannot run --device cuda")
    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("CUDA device is not available; use --device cpu")
    dev = "cuda:0"

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + case.case_id * 1009)
    _, masks, _ = build_planar_axial_mesh(case)
    electrons, ions, macro_weight = _initialize_plasma_1d(case, init_ppc, rng)
    ion_sp = helium_ion_species(macro_weight)

    he_e_xs = build_helium_electron_cross_sections()
    he_i_xs, he_i_cfg = build_helium_ion_cross_sections()
    mcc_cfg = MCCConfig(
        neutral_density_per_m3=case.neutral_density_m3,
        neutral_temperature_k=case.gas_temp_k,
        energy_step_ev=0.1,
        energy_max_ev=2000.0,
    )
    e_mcc = NullCollisionMCC(he_e_xs, mcc_cfg, ion_sp)
    i_mcc = IonNullCollisionMCC(he_i_xs, mcc_cfg, he_i_cfg, ion_sp, masks)

    dt = case.dt_s
    dz = case.dx_m
    inv_dz = 1.0 / dz
    nx = case.nx
    node_vol = _node_volumes_1d(nx, dz)
    scale_dz_over_eps0 = dz / EPSILON_0_F_PER_M
    ion_vth = sqrt(BOLTZMANN_J_PER_K * case.gas_temp_k / HELIUM_MASS_KG)
    e_prob = e_mcc.collision_probability(dt)
    i_prob = i_mcc.collision_probability(dt)

    n0 = electrons.count
    cap = max(8 * n0, 524_288)

    def _alloc_species(arr: ParticleArrays) -> dict[str, Any]:
        z_h = np.zeros(cap, dtype=np.float64)
        vx_h = np.zeros(cap, dtype=np.float64)
        vy_h = np.zeros(cap, dtype=np.float64)
        vz_h = np.zeros(cap, dtype=np.float64)
        al_h = np.zeros(cap, dtype=np.int32)
        n = arr.count
        z_h[:n] = arr.z_m
        vx_h[:n] = arr.vr_m_per_s
        vy_h[:n] = arr.vt_m_per_s
        vz_h[:n] = arr.vz_m_per_s
        al_h[:n] = 1
        return {
            "z": wp.array(z_h, dtype=wp.float64, device=dev),
            "vx": wp.array(vx_h, dtype=wp.float64, device=dev),
            "vy": wp.array(vy_h, dtype=wp.float64, device=dev),
            "vz": wp.array(vz_h, dtype=wp.float64, device=dev),
            "alive": wp.array(al_h, dtype=wp.int32, device=dev),
            "count": wp.array(np.array([n], dtype=np.int32), dtype=wp.int32, device=dev),
        }

    e_buf = _alloc_species(electrons)
    i_buf = _alloc_species(ions)
    scratch = {
        "z": wp.zeros(cap, dtype=wp.float64, device=dev),
        "vx": wp.zeros(cap, dtype=wp.float64, device=dev),
        "vy": wp.zeros(cap, dtype=wp.float64, device=dev),
        "vz": wp.zeros(cap, dtype=wp.float64, device=dev),
        "alive": wp.zeros(cap, dtype=wp.int32, device=dev),
        "count": wp.zeros(1, dtype=wp.int32, device=dev),
    }

    q_node = wp.zeros(nx + 1, dtype=wp.float64, device=dev)
    phi = wp.zeros(nx + 1, dtype=wp.float64, device=dev)
    c_prime = wp.zeros(nx, dtype=wp.float64, device=dev)
    d_prime = wp.zeros(nx, dtype=wp.float64, device=dev)
    ne_acc = wp.zeros(nx + 1, dtype=wp.float64, device=dev)
    ni_acc = wp.zeros(nx + 1, dtype=wp.float64, device=dev)
    phi_acc = wp.zeros(nx + 1, dtype=wp.float64, device=dev)
    te_num_acc = wp.zeros(nx + 1, dtype=wp.float64, device=dev)
    te_den_acc = wp.zeros(nx + 1, dtype=wp.float64, device=dev)

    e_table_dev = wp.array(np.ascontiguousarray(e_mcc.table.table_m2.ravel()), dtype=wp.float64, device=dev)
    i_table_dev = wp.array(np.ascontiguousarray(i_mcc.table.table_m2.ravel()), dtype=wp.float64, device=dev)
    lost_counts = wp.zeros(4, dtype=wp.int64, device=dev)  # e_left, e_right, i_left, i_right
    tallies = wp.zeros(7, dtype=wp.int64, device=dev)      # el, ex1, ex2, iz, cex, mex, overflow
    n_snap_e = wp.zeros(1, dtype=wp.int32, device=dev)
    eedf_dev = wp.zeros(EEDF_BINS, dtype=wp.int64, device=dev)
    iedf_dev = wp.zeros(IEDF_BINS, dtype=wp.int64, device=dev)

    q_e_weight = -ELEMENTARY_CHARGE_C * macro_weight
    q_i_weight = ELEMENTARY_CHARGE_C * macro_weight
    q_over_m_e = -ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG
    q_over_m_i = ELEMENTARY_CHARGE_C / HELIUM_MASS_KG

    def _compact(buf: dict[str, Any]) -> int:
        old_n = int(buf["count"].numpy()[0])
        if old_n == 0:
            return 0
        scratch["count"].zero_()
        scratch["alive"].zero_()
        wp.launch(
            _wp_compact_species,
            dim=old_n,
            inputs=[
                buf["z"], buf["vx"], buf["vy"], buf["vz"], buf["alive"], old_n,
                scratch["z"], scratch["vx"], scratch["vy"], scratch["vz"], scratch["alive"],
                scratch["count"],
            ],
            device=dev,
        )
        new_n = int(scratch["count"].numpy()[0])
        for k in ("z", "vx", "vy", "vz", "alive"):
            buf[k], scratch[k] = scratch[k], buf[k]
        buf["count"].assign(scratch["count"])
        return new_n

    # Initial -dt/2 rewind
    q_node.zero_()
    wp.launch(_wp_deposit_1d_charge, dim=n0, inputs=[e_buf["z"], e_buf["alive"], e_buf["count"], nx, inv_dz, q_e_weight, q_node], device=dev)
    wp.launch(_wp_deposit_1d_charge, dim=n0, inputs=[i_buf["z"], i_buf["alive"], i_buf["count"], nx, inv_dz, q_i_weight, q_node], device=dev)
    wp.launch(
        _wp_thomas_poisson_1d, dim=1,
        inputs=[q_node, phi, c_prime, d_prime, nx, scale_dz_over_eps0, rf_electrode_voltage_v(case.v_rf_v, case.freq_hz, 0.0), 0.0],
        device=dev,
    )
    wp.launch(
        _wp_push_1d, dim=n0,
        inputs=[
            e_buf["z"], e_buf["vx"], e_buf["vy"], e_buf["vz"], e_buf["alive"], e_buf["count"],
            phi, nx, inv_dz, case.gap_m, q_over_m_e, -0.5 * dt, 0, 0, ELECTRON_MASS_KG, lost_counts, 0, 1, iedf_dev,
        ],
        device=dev,
    )
    wp.launch(
        _wp_push_1d, dim=n0,
        inputs=[
            i_buf["z"], i_buf["vx"], i_buf["vy"], i_buf["vz"], i_buf["alive"], i_buf["count"],
            phi, nx, inv_dz, case.gap_m, q_over_m_i, -0.5 * dt, 0, 0, HELIUM_MASS_KG, lost_counts, 2, 3, iedf_dev,
        ],
        device=dev,
    )

    total_steps = rf_cycles * case.steps_per_cycle
    avg_start_step = max(0, total_steps - avg_cycles * case.steps_per_cycle)
    eedf_stride = max(1, case.steps_per_cycle // 8)
    mid_lo = 0.45 * case.gap_m
    mid_hi = 0.55 * case.gap_m
    avg_samples = 0

    cur_e_dim = n0
    cur_i_dim = n0
    compact_interval = case.steps_per_cycle  # compact once per RF cycle

    for step in range(total_steps):
        if step > 0 and step % compact_interval == 0:
            cur_e_dim = _compact(e_buf)
            cur_i_dim = _compact(i_buf)
            if max(cur_e_dim, cur_i_dim) > int(0.85 * cap):
                raise RuntimeError(f"GPU particle buffer nearing capacity ({cur_e_dim}/{cap})")

        # Launch upper bound allowing ionization growth within the current RF cycle
        launch_e = min(cap, max(cur_e_dim + 4096, int(cur_e_dim * 1.25) + 1024))
        launch_i = min(cap, max(cur_i_dim + 4096, int(cur_i_dim * 1.25) + 1024))

        t_now = step * dt
        v_left = rf_electrode_voltage_v(case.v_rf_v, case.freq_hz, t_now)
        q_node.zero_()
        wp.launch(_wp_deposit_1d_charge, dim=launch_e, inputs=[e_buf["z"], e_buf["alive"], e_buf["count"], nx, inv_dz, q_e_weight, q_node], device=dev)
        wp.launch(_wp_deposit_1d_charge, dim=launch_i, inputs=[i_buf["z"], i_buf["alive"], i_buf["count"], nx, inv_dz, q_i_weight, q_node], device=dev)
        wp.launch(
            _wp_thomas_poisson_1d, dim=1,
            inputs=[q_node, phi, c_prime, d_prime, nx, scale_dz_over_eps0, v_left, 0.0],
            device=dev,
        )

        in_avg = step >= avg_start_step
        if in_avg:
            sample_eedf = 1 if (step - avg_start_step) % eedf_stride == 0 else 0
            wp.launch(
                _wp_accumulate_avg_fields, dim=launch_e,
                inputs=[
                    e_buf["z"], e_buf["vx"], e_buf["vy"], e_buf["vz"], e_buf["alive"], e_buf["count"],
                    nx, inv_dz, macro_weight, ne_acc, te_num_acc, te_den_acc, sample_eedf, mid_lo, mid_hi, eedf_dev,
                ],
                device=dev,
            )
            wp.launch(
                _wp_accumulate_avg_ions_and_phi, dim=launch_i,
                inputs=[i_buf["z"], i_buf["alive"], i_buf["count"], nx, inv_dz, macro_weight, ni_acc],
                device=dev,
            )
            wp.launch(_wp_add_phi, dim=nx + 1, inputs=[phi, phi_acc], device=dev)
            avg_samples += 1

        rec_iedf = 1 if (in_avg or quick) else 0
        wp.launch(
            _wp_push_1d, dim=launch_e,
            inputs=[
                e_buf["z"], e_buf["vx"], e_buf["vy"], e_buf["vz"], e_buf["alive"], e_buf["count"],
                phi, nx, inv_dz, case.gap_m, q_over_m_e, dt, 1, 0, ELECTRON_MASS_KG, lost_counts, 0, 1, iedf_dev,
            ],
            device=dev,
        )
        wp.launch(
            _wp_push_1d, dim=launch_i,
            inputs=[
                i_buf["z"], i_buf["vx"], i_buf["vy"], i_buf["vz"], i_buf["alive"], i_buf["count"],
                phi, nx, inv_dz, case.gap_m, q_over_m_i, dt, 1, rec_iedf, HELIUM_MASS_KG, lost_counts, 2, 3, iedf_dev,
            ],
            device=dev,
        )

        e_seed = int((seed * 2654435761 + case.case_id * 97 + step * 2 + 1) & 0x7FFFFFFF)
        i_seed = int((seed * 2654435761 + case.case_id * 97 + step * 2 + 2) & 0x7FFFFFFF)
        wp.launch(_wp_snapshot_count, dim=1, inputs=[e_buf["count"], n_snap_e], device=dev)
        wp.launch(
            _wp_electron_mcc_he, dim=launch_e,
            inputs=[
                e_buf["z"], e_buf["vx"], e_buf["vy"], e_buf["vz"], e_buf["alive"], e_buf["count"], n_snap_e, cap,
                i_buf["z"], i_buf["vx"], i_buf["vy"], i_buf["vz"], i_buf["alive"], i_buf["count"], cap,
                e_table_dev, e_mcc.table.point_count, e_mcc.table.energy_step_ev, e_mcc.table.energy_max_ev,
                case.neutral_density_m3, e_mcc.nu_max, e_prob, ion_vth, e_seed, tallies,
            ],
            device=dev,
        )
        wp.launch(
            _wp_ion_mcc_he, dim=launch_i,
            inputs=[
                i_buf["vx"], i_buf["vy"], i_buf["vz"], i_buf["alive"], i_buf["count"],
                i_table_dev, i_mcc.table.point_count, i_mcc.table.energy_step_ev, i_mcc.table.energy_max_ev,
                case.neutral_density_m3, i_mcc.nu_max, i_prob, ion_vth, i_seed, tallies,
            ],
            device=dev,
        )

    e_final = _compact(e_buf)
    i_final = _compact(i_buf)
    wp.synchronize()

    t_arr = tallies.numpy()
    if int(t_arr[6]) > 0:
        raise RuntimeError(f"GPU particle buffer overflowed ({int(t_arr[6])} dropped ionization pairs)")
    l_arr = lost_counts.numpy()
    e_lost_left, e_lost_right, i_lost_left, i_lost_right = (int(l_arr[0]), int(l_arr[1]), int(l_arr[2]), int(l_arr[3]))
    e_born = int(t_arr[3])
    i_born = int(t_arr[3])

    inv_n = 1.0 / float(max(avg_samples, 1))
    ne_avg = (ne_acc.numpy() / node_vol) * inv_n
    ni_avg = (ni_acc.numpy() / node_vol) * inv_n
    phi_avg = phi_acc.numpy() * inv_n
    te_num = te_num_acc.numpy()
    te_den = te_den_acc.numpy()
    te_avg = np.where(te_den > 0.0, te_num / np.maximum(te_den, 1.0e-30), 0.0)

    e_balance_err = e_final - (n0 + e_born - e_lost_left - e_lost_right)
    i_balance_err = i_final - (n0 + i_born - i_lost_left - i_lost_right)
    net_q_init_c = 0.0
    net_q_final_c = ELEMENTARY_CHARGE_C * macro_weight * (i_final - e_final)
    net_q_boundary_c = ELEMENTARY_CHARGE_C * macro_weight * (
        (e_lost_left + e_lost_right) - (i_lost_left + i_lost_right)
    )
    bookkeeping = {
        "e_init": int(n0),
        "e_born_ionization": int(e_born),
        "e_lost_left": int(e_lost_left),
        "e_lost_right": int(e_lost_right),
        "e_final": int(e_final),
        "e_balance_error": int(e_balance_err),
        "i_init": int(n0),
        "i_born_ionization": int(i_born),
        "i_lost_left": int(i_lost_left),
        "i_lost_right": int(i_lost_right),
        "i_final": int(i_final),
        "i_balance_error": int(i_balance_err),
        "net_charge_init_c": float(net_q_init_c),
        "net_charge_final_c": float(net_q_final_c),
        "net_charge_boundary_c": float(net_q_boundary_c),
        "charge_conservation_error_c": float((net_q_final_c - net_q_init_c) - net_q_boundary_c),
    }
    collision_tallies = {
        "elastic": int(t_arr[0]),
        "excitation_triplet_19p82ev": int(t_arr[1]),
        "excitation_singlet_20p61ev": int(t_arr[2]),
        "ionization_24p59ev": int(t_arr[3]),
        "ion_cex_backward": int(t_arr[4]),
        "ion_mex_isotropic": int(t_arr[5]),
    }
    wall_s = time.perf_counter() - t0
    return _build_case_result(
        case,
        device="cuda",
        quick=quick,
        rf_cycles=rf_cycles,
        avg_cycles=avg_cycles,
        init_ppc=init_ppc,
        macro_weight=macro_weight,
        wall_time_s=wall_s,
        ne_avg=ne_avg,
        ni_avg=ni_avg,
        phi_avg=phi_avg,
        te_avg=te_avg,
        eedf_counts=eedf_dev.numpy(),
        iedf_counts=iedf_dev.numpy(),
        bookkeeping=bookkeeping,
        collision_tallies=collision_tallies,
        max_poisson_radial_spread_v=0.0,
        electron_table_sha256=e_mcc.table.sha256(),
        ion_table_sha256=i_mcc.table.sha256(),
    )


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Render a publication-ready Markdown summary table for the Open-CFT PIC paper."""

    lines: list[str] = [
        "# Open-CFT Community Benchmark #2: Turner et al. (2013) 1D3V Helium Capacitive RF Discharge",
        "",
        "**Reference:** M. M. Turner, A. Derzsi, Z. Donko, D. Eremin, S. J. Kelly, T. Lafleur, and T. Mussenbrock, "
        "*Simulation benchmarks for low-pressure plasmas: Capacitive discharges*, "
        "**Phys. Plasmas 20, 013507 (2013)** (Table I, Table III, Figs. 7-10; DOI: `10.1063/1.4775084`).",
        "",
        f"- **Device:** `{report['device']}`  ",
        f"- **Mode:** `{'quick-smoke' if report['quick'] else 'full-benchmark'}`  ",
        f"- **RF cycles requested:** `{report['rf_cycles']}` (averaging window: `{report['avg_cycles']}` cycles)  ",
        f"- **Gap / Frequency / Gas:** `L = 6.7 cm`, `f = 13.56 MHz`, `He` at `T_g = 300 K` (`gamma_SEE = 0`)  ",
        "",
        "## Benchmark Summary Table",
        "",
        "| Case | p (mTorr) | V_rf (V) | N_x | Steps/cyc | Cycles | n_e(L/2) (m^-3) | n_i(L/2) (m^-3) | Ref n_i(L/2) (m^-3) | Rel Dev (%) | Band (<=3%) | T_e(L/2) (eV) | phi(L/2) (V) | Wall (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for item in report["cases"]:
        c = item["case"]
        rc = item["run_config"]
        m = item["midplane_metrics"]
        band_flag = "PASS" if m["within_published_band"] else ("SMOKE" if rc["quick"] else "OUT")
        lines.append(
            f"| {c['case_id']} | {c['pressure_mtorr']:.0f} | {c['v_rf_v']:.0f} | {c['nx']} | "
            f"{c['steps_per_cycle']} | {rc['rf_cycles']} | "
            f"{m['ne_midplane_m3']:.3e} | {m['ni_midplane_m3']:.3e} | "
            f"{m['ref_midplane_density_m3']:.3e} | {m['rel_dev_ni_pct']:+.2f}% | {band_flag} | "
            f"{m['te_midplane_ev']:.2f} | {m['phi_midplane_v']:.1f} | {rc['wall_time_s']:.2f} |"
        )
    lines.extend([
        "",
        "## Kinetic & Conservation Diagnostics",
        "",
        "| Case | e^- Balance Err | He^+ Balance Err | Q Err (C) | Midplane EEDF <E> (eV) | Tail >24.59 eV | Electrode IEDF Mean / Max (eV) | Elastic | Exc (19.82 / 20.61 eV) | Ionization | He+ CEX / MEX |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for item in report["cases"]:
        c = item["case"]
        b = item["bookkeeping"]
        t = item["collision_tallies"]
        ee = item["eedf_midplane"]
        ie = item["iedf_electrodes"]
        lines.append(
            f"| {c['case_id']} | {b['e_balance_error']} | {b['i_balance_error']} | "
            f"{b['charge_conservation_error_c']:.2e} | {ee['mean_ev']:.2f} | "
            f"{100.0 * ee['tail_above_24p59ev_frac']:.3f}% | "
            f"{ie['mean_ev']:.1f} / {ie['max_ev']:.1f} | "
            f"{t['elastic']} | {t['excitation_triplet_19p82ev']} / {t['excitation_singlet_20p61ev']} | "
            f"{t['ionization_24p59ev']} | {t['ion_cex_backward']} / {t['ion_mex_isotropic']} |"
        )
    lines.append("")
    return "\n".join(lines)


def resolve_case_rf_cycles(case: Turner2013Case, requested_rf_cycles: int | None, quick: bool) -> int:
    """Resolve RF cycles for one Turner 2013 case.

    When ``requested_rf_cycles`` is ``None`` or ``<= 0``, uses each case's published
    Table I duration (``case.paper_rf_cycles``: 1280 for Case 1, 5120 for Cases 2-3,
    15360 for Case 4) in full mode, or 12 cycles in ``--quick`` mode.
    """

    if requested_rf_cycles is None or int(requested_rf_cycles) <= 0:
        return 12 if quick else int(case.paper_rf_cycles)
    n = int(requested_rf_cycles)
    return min(n, 12) if quick else n


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Turner et al. (2013) Phys. Plasmas 20, 013507 1D3V Helium RF-CCP PIC-MCC Benchmark"
    )
    parser.add_argument(
        "--cases",
        type=str,
        default="1,2",
        help="Comma-separated Turner 2013 case IDs from {1,2,3,4} (default: 1,2)",
    )
    parser.add_argument(
        "--rf-cycles",
        type=int,
        default=0,
        help=(
            "Number of RF cycles to integrate; 0 (default) uses each case's Turner 2013 Table I "
            "paper_rf_cycles (1280 for Case 1, 5120 for Cases 2-3, 15360 for Case 4), or 12 in --quick"
        ),
    )
    parser.add_argument(
        "--avg-cycles",
        type=int,
        default=None,
        help="Final phase-averaging window in RF cycles (default: 32 in full mode, 4 in --quick)",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("cpu", "cuda"),
        default="cpu",
        help="Execution backend: cpu (Open-CFT reference) or cuda (Warp GPU-resident)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke mode (12 RF cycles, reduced PPC so CPU verification finishes in a few seconds)",
    )
    parser.add_argument(
        "--ppc",
        type=int,
        default=None,
        help="Optional override for initial macro-particles per cell (default: Table I value, or 16 in --quick cpu / 64 in --quick cuda)",
    )
    parser.add_argument("--seed", type=int, default=2013, help="Base RNG seed (default: 2013)")
    parser.add_argument("--output-json", type=Path, default=None, help="Path to write structured JSON report")
    parser.add_argument("--output-md", type=Path, default=None, help="Path to write publication-ready Markdown summary")
    return parser.parse_args(argv)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    case_ids = [int(tok.strip()) for tok in args.cases.split(",") if tok.strip()]
    for cid in case_ids:
        if cid not in TURNER_2013_CASES:
            raise ValueError(f"Unknown Turner 2013 case ID {cid!r}; valid IDs are {sorted(TURNER_2013_CASES)}")

    results: list[dict[str, Any]] = []
    case_rf_list: list[int] = []
    case_avg_list: list[int] = []
    for cid in case_ids:
        case = TURNER_2013_CASES[cid]
        case_rf = resolve_case_rf_cycles(case, args.rf_cycles, bool(args.quick))
        if args.avg_cycles is not None:
            case_avg = min(int(args.avg_cycles), case_rf)
        else:
            case_avg = min(4 if args.quick else case.avg_rf_cycles, case_rf)
        case_rf_list.append(case_rf)
        case_avg_list.append(case_avg)

        if args.ppc is not None:
            init_ppc = int(args.ppc)
        elif args.quick:
            init_ppc = min(case.init_ppc, 16 if args.device == "cpu" else 64)
        else:
            init_ppc = case.init_ppc

        if args.device == "cuda":
            res = run_case_cuda(
                case,
                rf_cycles=case_rf,
                avg_cycles=case_avg,
                init_ppc=init_ppc,
                seed=int(args.seed),
                quick=bool(args.quick),
            )
        else:
            res = run_case_cpu(
                case,
                rf_cycles=case_rf,
                avg_cycles=case_avg,
                init_ppc=init_ppc,
                seed=int(args.seed),
                quick=bool(args.quick),
            )
        results.append(res)

    unique_rf = sorted(set(case_rf_list))
    unique_avg = sorted(set(case_avg_list))
    rf_summary: int | str = unique_rf[0] if len(unique_rf) == 1 else "per_case_table_I"
    avg_summary: int | str = unique_avg[0] if len(unique_avg) == 1 else "per_case"

    report: dict[str, Any] = {
        "benchmark": "turner2013_helium_rf_ccp",
        "paper": {
            "citation": "M. M. Turner et al., Phys. Plasmas 20, 013507 (2013)",
            "doi": "10.1063/1.4775084",
            "tables_figures": "Table I, Table III, Figs. 1-2, Figs. 7-10",
        },
        "device": args.device,
        "quick": bool(args.quick),
        "rf_cycles": rf_summary,
        "avg_cycles": avg_summary,
        "cases": results,
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(format_markdown_summary(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_benchmark(args)
    print(format_markdown_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
