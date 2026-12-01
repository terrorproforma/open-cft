"""Community Benchmark #1 for the Open-CFT PIC Paper:
Thermal Plasma Energy Conservation & Finite-Grid Heating Suppression.

Benchmarks Open-CFT's production axisymmetric 2D3V PIC solvers on a clean,
collisionless, specularly reflecting thermal electron plasma with an immobile
neutralizing ion background over long time horizons (10^4 - 10^5 steps) across
severe Debye-length under-resolution ratios ``dx / lambda_D in {5, 15, 30}``
while keeping ``omega_pe * dt <= 0.2`` and thermal CFL strictly safe.

Production Open-CFT Solver Paths Benchmarked
--------------------------------------------
1. ``explicit_cic`` — Explicit MC-PIC with CIC (``shape_order=1``) charge
   deposition (``kernels.deposit_node_charge`` / ``warp_backend.deposit_fixed_kernel``),
   explicit block-Thomas Poisson (``Poisson2D(method="direct")`` / ``WarpBlockThomas``),
   momentum-conserving nodal E-field gather (``poisson.electric_field_nodes`` +
   ``kernels.gather_nodes`` / ``warp_backend.efield_kernel``), and relativistic
   Boris push (``kernels.boris_push`` / ``warp_backend.relativistic_boris``).
2. ``explicit_tsc`` — Explicit MC-PIC with 2nd-order Quadratic B-Spline TSC
   (``shape_order=2``, ``bspline_tsc.deposit_node_charge_tsc`` /
   ``bspline_tsc.deposit_tsc_fixed_kernel``), explicit block-Thomas Poisson,
   and momentum-conserving TSC nodal E-field gather (``bspline_tsc.gather_nodes_tsc``).
3. ``lewis_ec_tsc`` — Lewis (1970) variational energy-conserving PIC with
   2nd-order TSC deposition and exact analytical negative-gradient field gather
   (``bspline_tsc.gather_electric_field_tsc_ec`` / ``gather_efield_tsc_ec_kernel``),
   paired with explicit block-Thomas Poisson (and optional ``semi_implicit_ec_tsc``
   variant with Barnes/ECsim modified Poisson ``semi_implicit_c = 0.5``).
4. ``exact_ecsim_mg`` — Full Exact Energy-Conserving ECsim with hybrid
   FP32-smoothed / FP64-defect-corrected variable-coefficient Geometric Multigrid
   preconditioning (``ExactECsimSolver2D`` on CPU; device-resident ``ecsim_exact``
   Warp kernels + ``WarpECsimMG(device_coarsest=True)`` on CUDA), ``theta = 0.5``,
   exact particle mass matrix ``M_imp``, and specularly reflecting boundaries.
   (Note: Open-CFT's ``ExactECsimSolver2D`` / ``WarpExactECsimSolver2D`` in
   ``ecsim_exact.py`` currently uses exact bilinear gradient stencils ``G_p`` for
   machine-precision discrete energy conservation ``|dE/E0| < 1e-11``, whereas
   ``lewis_ec_tsc`` and ``explicit_tsc`` exercise Open-CFT's production 2nd-order
   B-spline ``bspline_tsc`` kernels.)

Usage
-----
Full 100k-step GPU sweep (default):
    python modern/scripts/bench_paper_energy_conservation.py \\
        --device cuda --steps 100000 --dx-over-ld 5,15,30 \\
        --output-json scratch/bench_energy_conservation.json \\
        --output-md scratch/bench_energy_conservation.md

Fast verification mode (~5-8 s on CPU):
    python modern/scripts/bench_paper_energy_conservation.py \\
        --device cpu --quick \\
        --output-json scratch/bench_energy_quick.json \\
        --output-md scratch/bench_energy_quick.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Ensure ``modern/src`` is importable when invoked directly as a script.
_MODERN_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_MODERN_SRC) not in sys.path:
    sys.path.insert(0, str(_MODERN_SRC))

from cft_revival.pic2d import bspline_tsc, kernels
from cft_revival.pic2d.ecsim_exact import (
    ExactECsimConfig,
    ExactECsimSolver2D,
    _reflect_cylindrical_positions,
    nonrelativistic_kinetic_energy_j,
)
from cft_revival.pic2d.mesh import MeshMasks, build_mesh_masks
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    BoundaryPotentials,
    ChannelGeometry,
    FieldSchemeConfig,
    Grid2D,
    ParticleArrays,
    PIC2DDeviceError,
    PIC2DValidationError,
    PoissonConfig2D,
    Species2D,
    electron_species,
)
from cft_revival.pic2d.poisson import (
    Poisson2D,
    electric_field_nodes,
    field_energy_j,
)
from cft_revival.pic2d.warp_backend import (
    FIXED_POINT_SCALE,
    REDUCTION_GROUP,
    REDUCTION_THREADS,
    WarpBlockThomas,
    device_available,
    efield_stencil_codes,
    resolve_device,
    warp_available,
)
from cft_revival.pic2d.warp_poisson_ecsim_mg import (
    ECsimMGConfig,
    WarpECsimMG,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


DEFAULT_SCHEMES: tuple[str, ...] = (
    "explicit_cic",
    "explicit_tsc",
    "lewis_ec_tsc",
    "exact_ecsim_mg",
)

ALL_SUPPORTED_SCHEMES: tuple[str, ...] = (
    "explicit_cic",
    "explicit_tsc",
    "lewis_ec_tsc",
    "semi_implicit_ec_tsc",
    "exact_ecsim_mg",
)

SCHEME_METADATA: dict[str, dict[str, Any]] = {
    "explicit_cic": {
        "label": "Explicit CIC (MC)",
        "shape_order": 1,
        "gather": "mc",
        "poisson_mode": "explicit_direct",
        "ecsim_exact": False,
        "semi_implicit_c": 0.0,
        "open_cft_path": "kernels.deposit_node_charge + Poisson2D/WarpBlockThomas + electric_field_nodes + kernels.gather_nodes + boris_push",
    },
    "explicit_tsc": {
        "label": "Explicit TSC (MC)",
        "shape_order": 2,
        "gather": "mc",
        "poisson_mode": "explicit_direct",
        "ecsim_exact": False,
        "semi_implicit_c": 0.0,
        "open_cft_path": "bspline_tsc.deposit_node_charge_tsc + Poisson2D/WarpBlockThomas + electric_field_nodes + bspline_tsc.gather_nodes_tsc + boris_push",
    },
    "lewis_ec_tsc": {
        "label": "Lewis EC + TSC",
        "shape_order": 2,
        "gather": "ec",
        "poisson_mode": "explicit_direct",
        "ecsim_exact": False,
        "semi_implicit_c": 0.0,
        "open_cft_path": "bspline_tsc.deposit_node_charge_tsc + Poisson2D/WarpBlockThomas + bspline_tsc.gather_electric_field_tsc_ec + boris_push",
    },
    "semi_implicit_ec_tsc": {
        "label": "Semi-Implicit EC + TSC",
        "shape_order": 2,
        "gather": "ec",
        "poisson_mode": "semi_implicit_modified_mg",
        "ecsim_exact": False,
        "semi_implicit_c": 0.5,
        "open_cft_path": "bspline_tsc.deposit_node_charge_tsc + Poisson2D.solve_modified/WarpECsimMG(C=0.5) + bspline_tsc.gather_electric_field_tsc_ec + boris_push",
    },
    "exact_ecsim_mg": {
        "label": "Exact ECsim-MG",
        "shape_order": 1,
        "gather": "ec_exact_midpoint",
        "poisson_mode": "exact_ecsim_mass_matrix_mg",
        "ecsim_exact": True,
        "semi_implicit_c": 0.5,
        "open_cft_path": "ecsim_exact.ExactECsimSolver2D / ecsim_exact Warp kernels + MixedPrecisionECsimMG/WarpECsimMG (theta=0.5, exact M_imp)",
    },
}


# --------------------------------------------------------------------------- Device-Resident Warp Kernels
# These thin device-resident wrappers reuse Open-CFT's exact @wp.func primitives
# (warp_backend.relativistic_boris, bspline_tsc.tsc_indices_1d/tsc_weights_vec)
# and mirror ecsim_exact._reflect_cylindrical_positions so 100k-step GPU sweeps
# run with zero per-step host-device particle copies.

if wp is not None:
    from cft_revival.pic2d.bspline_tsc import (
        deposit_tsc_fixed_kernel,
        gather_efield_tsc_ec_kernel,
        tsc_indices_1d,
        tsc_weights_vec,
    )
    from cft_revival.pic2d.ecsim_exact import (
        ecsim_exact_add_masked_kernel,
        ecsim_exact_axpy_kernel,
        ecsim_exact_mask_kernel,
        ecsim_exact_mass_diag_kernel,
        ecsim_exact_matvec_kernel,
        ecsim_exact_predict_kernel,
        ecsim_exact_push_kernel,
        ecsim_exact_sub_masked_kernel,
        ecsim_exact_update_phi_kernel,
    )
    from cft_revival.pic2d.warp_backend import (
        apply_dirichlet_kernel,
        deposit_fixed_kernel,
        dot_stride_kernel,
        ecsim_chi_kernel,
        ecsim_cond_r_kernel,
        ecsim_cond_z_kernel,
        efield_kernel,
        final_sum_kernel,
        int_to_charge_kernel,
        matvec_kernel,
        reduce_stage_kernel,
        relativistic_boris,
    )

    _F64 = wp.float64

    @wp.func
    def _reflect_cylindrical_wp(
        r_in: _F64,
        z_in: _F64,
        vr_in: _F64,
        vz_in: _F64,
        top_plasma_cell: wp.array(dtype=wp.int32),
        dr: _F64,
        dz: _F64,
        z_min: _F64,
        z_max: _F64,
        nz: int,
    ) -> wp.vec4d:
        """Specular cylindrical reflection matching ``ecsim_exact._reflect_cylindrical_positions``."""

        r_new = r_in
        z_new = z_in
        vr_new = vr_in
        vz_new = vz_in
        eps_r = _F64(1.0e-12) * dr
        eps_z = _F64(1.0e-12) * dz
        for _ in range(8):
            if z_new < z_min:
                z_new = _F64(2.0) * z_min - z_new
                vz_new = -vz_new
            elif z_new > z_max:
                z_new = _F64(2.0) * z_max - z_new
                vz_new = -vz_new
            else:
                break
        z_new = wp.clamp(z_new, z_min + eps_z, z_max - eps_z)
        for _ in range(8):
            jc = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
            r_wall = _F64(top_plasma_cell[jc] + 1) * dr
            if r_new > r_wall:
                r_new = _F64(2.0) * r_wall - r_new
                vr_new = -vr_new
            elif r_new < _F64(0.0):
                r_new = -r_new
                vr_new = -vr_new
            else:
                break
        jc = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
        r_wall = _F64(top_plasma_cell[jc] + 1) * dr
        r_new = wp.clamp(r_new, _F64(0.0), r_wall - eps_r)
        return wp.vec4d(r_new, z_new, vr_new, vz_new)

    @wp.kernel
    def _bench_push_reflect_kernel(
        r: wp.array(dtype=_F64),
        z: wp.array(dtype=_F64),
        vr: wp.array(dtype=_F64),
        vt: wp.array(dtype=_F64),
        vz: wp.array(dtype=_F64),
        n_particles: int,
        e_r_node: wp.array(dtype=_F64),
        e_z_node: wp.array(dtype=_F64),
        e_r_part: wp.array(dtype=_F64),
        e_z_part: wp.array(dtype=_F64),
        fold_map: wp.array(dtype=wp.int32),
        top_plasma_cell: wp.array(dtype=wp.int32),
        dr: _F64,
        dz: _F64,
        z_min: _F64,
        z_max: _F64,
        nr: int,
        nz: int,
        charge: _F64,
        mass: _F64,
        dt: _F64,
        gather_mode: int,
    ):
        """Gather E (0=MC-CIC, 1=MC-TSC, 2=pre-gathered EC-TSC), Boris push, cylindrical advance & reflect."""

        p = wp.tid()
        if p >= n_particles:
            return
        rp = r[p]
        zp = z[p]
        stride = nz + 1
        ex = _F64(0.0)
        ez = _F64(0.0)
        if gather_mode == 0:
            fr = rp / dr
            fz = (zp - z_min) / dz
            i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
            j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
            s = fr - _F64(i)
            t = fz - _F64(j)
            w00 = (_F64(1.0) - s) * (_F64(1.0) - t)
            w10 = s * (_F64(1.0) - t)
            w01 = (_F64(1.0) - s) * t
            w11 = s * t
            n00 = i * stride + j
            n10 = n00 + stride
            ex = w00 * e_r_node[n00] + w10 * e_r_node[n10] + w01 * e_r_node[n00 + 1] + w11 * e_r_node[n10 + 1]
            ez = w00 * e_z_node[n00] + w10 * e_z_node[n10] + w01 * e_z_node[n00 + 1] + w11 * e_z_node[n10 + 1]
        elif gather_mode == 1:
            ur = wp.clamp(rp / dr, _F64(0.0), _F64(nr))
            uz = wp.clamp((zp - z_min) / dz, _F64(0.0), _F64(nz))
            kr = wp.clamp(int(wp.floor(ur + _F64(0.5))), 0, nr)
            kz = wp.clamp(int(wp.floor(uz + _F64(0.5))), 0, nz)
            ir = tsc_indices_1d(kr, nr + 1, 1)
            jz = tsc_indices_1d(kz, nz + 1, 0)
            wr = tsc_weights_vec(ur - _F64(kr))
            wz = tsc_weights_vec(uz - _F64(kz))
            for a in range(3):
                row = ir[a] * stride
                wra = wr[a]
                for b in range(3):
                    w2 = wra * wz[b]
                    dst = fold_map[row + jz[b]]
                    ex = ex + w2 * e_r_node[dst]
                    ez = ez + w2 * e_z_node[dst]
        else:
            ex = e_r_part[p]
            ez = e_z_part[p]

        v_new = relativistic_boris(vr[p], vt[p], vz[p], ex, ez, _F64(0.0), _F64(0.0), charge, mass, dt)
        vx = v_new[0]
        vy = v_new[1]
        vz_next = v_new[2]

        x_cart = rp + vx * dt
        y_cart = vy * dt
        r_new = wp.sqrt(x_cart * x_cart + y_cart * y_cart)
        cos_a = _F64(1.0)
        sin_a = _F64(0.0)
        if r_new > _F64(0.0):
            cos_a = x_cart / r_new
            sin_a = y_cart / r_new
        vr_rot = vx * cos_a + vy * sin_a
        vt_rot = -vx * sin_a + vy * cos_a
        z_new = zp + vz_next * dt

        ref = _reflect_cylindrical_wp(r_new, z_new, vr_rot, vz_next, top_plasma_cell, dr, dz, z_min, z_max, nz)
        r[p] = ref[0]
        z[p] = ref[1]
        vr[p] = ref[2]
        vt[p] = vt_rot
        vz[p] = ref[3]

    @wp.kernel
    def _bench_add_two_f64_kernel(
        a: wp.array(dtype=_F64),
        b: wp.array(dtype=_F64),
        unknown: wp.array(dtype=wp.int32),
        out: wp.array(dtype=_F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            out[n] = _F64(0.0)
        else:
            out[n] = a[n] + b[n]


# --------------------------------------------------------------------------- Thermal Plasma Setup


@dataclass(frozen=True, slots=True)
class BenchmarkSetup:
    """Immutable physical and numerical specification for one ``dx / lambda_D`` case."""

    dx_over_lambda_d: float
    grid: Grid2D
    masks: MeshMasks
    potentials: BoundaryPotentials
    electron_species: Species2D
    initial_electrons: ParticleArrays
    density_per_m3: float
    te0_ev: float
    lambda_d0_m: float
    omega_pe_rad_per_s: float
    omega_pe_dt: float
    dt_s: float
    v_th0_m_per_s: float
    cfl_initial: float
    n_particles: int
    ppc: int


def build_thermal_plasma_setup(
    *,
    dx_over_lambda_d: float,
    nr: int = 8,
    nz: int = 16,
    ppc_r: int = 4,
    ppc_z: int = 8,
    te0_ev: float = 1.0,
    omega_pe_dt: float = 0.2,
    seed: int = 42,
    bore_radius_m: float = 2.0e-3,
    length_m: float = 4.0e-3,
) -> BenchmarkSetup:
    """Create a quiet-start, charge-neutral, CFL-safe cylindrical thermal electron plasma.

    Uses area-uniform stratified loading in ``(r^2, z)`` and exact-temperature
    zero-drift 3V Maxwellian velocity initialization so initial electrostatic
    shot noise is zero (``phi(0) = 0``, ``E_f(0) = 0``) when paired with the
    immobile neutralizing ion background ``Q_bg = -Q_e(0)``.
    """

    if not math.isfinite(dx_over_lambda_d) or dx_over_lambda_d <= 0.0:
        raise PIC2DValidationError("dx_over_lambda_d must be finite and positive")
    if not math.isfinite(omega_pe_dt) or omega_pe_dt <= 0.0:
        raise PIC2DValidationError("omega_pe_dt must be finite and positive")
    if not math.isfinite(te0_ev) or te0_ev <= 0.0:
        raise PIC2DValidationError("te0_ev must be finite and positive")
    if nr < 2 or nz < 2 or ppc_r < 1 or ppc_z < 1:
        raise PIC2DValidationError("grid cell counts must be >= 2 and ppc_r/ppc_z >= 1")

    geom = ChannelGeometry(
        bore_radius_m=bore_radius_m,
        z_min_m=0.0,
        z_max_m=length_m,
        cone_start_z_m=length_m,
        exit_radius_m=bore_radius_m,
    )
    grid = Grid2D(geom, radial_cells=nr, axial_cells=nz)
    masks = build_mesh_masks(grid)
    potentials = BoundaryPotentials(0.0, 0.0)

    dx = max(grid.dr_m, grid.dz_m)
    lambda_d0 = dx / float(dx_over_lambda_d)
    density = EPSILON_0_F_PER_M * te0_ev * EV_J / (lambda_d0**2 * ELEMENTARY_CHARGE_C**2)
    omega_pe = math.sqrt(density * ELEMENTARY_CHARGE_C**2 / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG))
    dt_s = float(omega_pe_dt) / omega_pe
    v_th0 = math.sqrt(te0_ev * EV_J / ELECTRON_MASS_KG)
    cfl_initial = v_th0 * dt_s / min(grid.dr_m, grid.dz_m)
    if cfl_initial >= 0.5:
        raise PIC2DValidationError(
            f"initial thermal CFL {cfl_initial:.3f} is unsafe (>= 0.5); reduce omega_pe_dt"
        )

    # Stratified area-uniform radial and uniform axial positions
    r_edges_sq = np.linspace(0.0, geom.bore_radius_m**2, nr * ppc_r + 1, dtype=np.float64)
    r_centers = np.sqrt(0.5 * (r_edges_sq[:-1] + r_edges_sq[1:]))
    z_centers = geom.z_min_m + (np.arange(nz * ppc_z, dtype=np.float64) + 0.5) / (nz * ppc_z) * geom.length_m
    rr, zz = np.meshgrid(r_centers, z_centers, indexing="ij")
    r0 = rr.ravel()
    z0 = zz.ravel()
    n_p = int(r0.size)

    macro_weight = density * masks.plasma_volume_m3 / n_p
    e_sp = electron_species(macro_weight)

    rng = np.random.default_rng(int(seed))
    vr0 = rng.normal(0.0, v_th0, size=n_p)
    vt0 = rng.normal(0.0, v_th0, size=n_p)
    vz0 = rng.normal(0.0, v_th0, size=n_p)
    vr0 -= float(np.mean(vr0))
    vt0 -= float(np.mean(vt0))
    vz0 -= float(np.mean(vz0))
    ke_per_p = 0.5 * ELECTRON_MASS_KG * float(np.mean(vr0 * vr0 + vt0 * vt0 + vz0 * vz0))
    vel_scale = math.sqrt(1.5 * te0_ev * EV_J / ke_per_p)
    vr0 *= vel_scale
    vt0 *= vel_scale
    vz0 *= vel_scale

    p0 = ParticleArrays(r0, z0, vr0, vt0, vz0)

    return BenchmarkSetup(
        dx_over_lambda_d=float(dx_over_lambda_d),
        grid=grid,
        masks=masks,
        potentials=potentials,
        electron_species=e_sp,
        initial_electrons=p0,
        density_per_m3=density,
        te0_ev=te0_ev,
        lambda_d0_m=lambda_d0,
        omega_pe_rad_per_s=omega_pe,
        omega_pe_dt=float(omega_pe_dt),
        dt_s=dt_s,
        v_th0_m_per_s=v_th0,
        cfl_initial=cfl_initial,
        n_particles=n_p,
        ppc=ppc_r * ppc_z,
    )


def _temperature_ev(ek_j: float, e_sp: Species2D, n_particles: int) -> float:
    return (2.0 / 3.0) * ek_j / (n_particles * e_sp.macro_weight * EV_J)


def _sample_record(
    *,
    step: int,
    setup: BenchmarkSetup,
    ek_j: float,
    ef_j: float,
    e0_j: float,
) -> dict[str, float | int]:
    e_tot = ek_j + ef_j
    te_ev = _temperature_ev(ek_j, setup.electron_species, setup.n_particles)
    return {
        "step": int(step),
        "time_s": float(step * setup.dt_s),
        "omega_pe_t": float(step * setup.omega_pe_dt),
        "E_k_j": float(ek_j),
        "E_f_j": float(ef_j),
        "E_tot_j": float(e_tot),
        "rel_energy_drift": float((e_tot - e0_j) / e0_j),
        "T_e_ev": float(te_ev),
        "frac_temp_heating": float((te_ev - setup.te0_ev) / setup.te0_ev),
    }


def _finalize_run_record(
    *,
    scheme: str,
    device: str,
    setup: BenchmarkSetup,
    steps: int,
    series: list[dict[str, float | int]],
    wall_time_s: float,
    mean_solver_iterations: float,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    first = series[0]
    last = series[-1]
    e0_j = float(first["E_tot_j"])
    max_abs_drift = max(abs(float(s["rel_energy_drift"])) for s in series)
    max_temp_heating = max(float(s["frac_temp_heating"]) for s in series)
    min_temp_heating = min(float(s["frac_temp_heating"]) for s in series)
    max_te_ev = max(float(s["T_e_ev"]) for s in series)
    vth_max = math.sqrt(max(max_te_ev, setup.te0_ev) * EV_J / ELECTRON_MASS_KG)
    cfl_max = vth_max * setup.dt_s / min(setup.grid.dr_m, setup.grid.dz_m)
    omega_pe_t_final = float(last["omega_pe_t"])
    plasma_periods = omega_pe_t_final / (2.0 * math.pi)
    heating_rate_per_period = (
        float(last["frac_temp_heating"]) / plasma_periods if plasma_periods > 0.0 else 0.0
    )

    meta = dict(SCHEME_METADATA[scheme])
    if extra_meta:
        meta.update(extra_meta)

    return {
        "scheme": scheme,
        "label": str(meta["label"]),
        "device": device,
        "dx_over_lambda_d": setup.dx_over_lambda_d,
        "steps": int(steps),
        "omega_pe_dt": setup.omega_pe_dt,
        "omega_pe_t_final": omega_pe_t_final,
        "dt_s": setup.dt_s,
        "density_per_m3": setup.density_per_m3,
        "lambda_d0_m": setup.lambda_d0_m,
        "grid_shape": [setup.grid.radial_cells, setup.grid.axial_cells],
        "n_particles": setup.n_particles,
        "ppc": setup.ppc,
        "e0_j": e0_j,
        "final_ek_j": float(last["E_k_j"]),
        "final_ef_j": float(last["E_f_j"]),
        "final_etot_j": float(last["E_tot_j"]),
        "final_rel_energy_drift": float(last["rel_energy_drift"]),
        "max_abs_rel_energy_drift": float(max_abs_drift),
        "te0_ev": setup.te0_ev,
        "final_te_ev": float(last["T_e_ev"]),
        "final_frac_temp_heating": float(last["frac_temp_heating"]),
        "max_frac_temp_heating": float(max_temp_heating),
        "min_frac_temp_heating": float(min_temp_heating),
        "heating_rate_per_plasma_period": float(heating_rate_per_period),
        "cfl_initial": setup.cfl_initial,
        "cfl_max": float(cfl_max),
        "wall_time_s": float(wall_time_s),
        "ms_per_step": float(1.0e3 * wall_time_s / max(steps, 1)),
        "mean_solver_iterations": float(mean_solver_iterations),
        "solver_metadata": meta,
        "series": series,
    }


def _choose_sample_every(steps: int, sample_every: int | None) -> int:
    if sample_every is not None:
        return max(1, int(sample_every))
    if steps <= 200:
        return max(1, steps // 20)
    if steps <= 5_000:
        return max(10, steps // 50)
    return max(100, steps // 100)


# --------------------------------------------------------------------------- CPU Drivers (Open-CFT Reference)


def _run_explicit_or_semi_implicit_cpu(
    setup: BenchmarkSetup,
    *,
    scheme: str,
    steps: int,
    sample_every: int,
) -> dict[str, Any]:
    """Run ``explicit_cic``, ``explicit_tsc``, ``lewis_ec_tsc``, or ``semi_implicit_ec_tsc`` on CPU."""

    masks = setup.masks
    grid = setup.grid
    pots = setup.potentials
    e_sp = setup.electron_species
    dt = setup.dt_s
    p = setup.initial_electrons.copy()
    zeros_p = np.zeros(setup.n_particles, dtype=np.float64)

    is_tsc = scheme in ("explicit_tsc", "lewis_ec_tsc", "semi_implicit_ec_tsc")
    fmap = bspline_tsc.build_plasma_fold_map(masks) if is_tsc else None
    vol_tsc = bspline_tsc.tsc_shape_volume_m3(masks, fold_map=fmap) if scheme == "semi_implicit_ec_tsc" else None

    if is_tsc:
        q_bg = -bspline_tsc.deposit_node_charge_tsc(masks, e_sp, p, fixed_point=False, fold_map=fmap)
    else:
        q_bg = -kernels.deposit_node_charge(masks, e_sp, p, fixed_point=False)

    poisson = Poisson2D(masks, PoissonConfig2D(method="direct", relative_tolerance=1.0e-11))
    phi = np.zeros(grid.node_shape, dtype=np.float64)

    ek0 = nonrelativistic_kinetic_energy_j(e_sp, p)
    ef0 = field_energy_j(masks, phi)
    e0 = ek0 + ef0
    series = [_sample_record(step=0, setup=setup, ek_j=ek0, ef_j=ef0, e0_j=e0)]

    chi_scale = (
        0.5 * (dt**2) * ELEMENTARY_CHARGE_C / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG)
        if scheme == "semi_implicit_ec_tsc"
        else 0.0
    )
    total_iters = 0
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        if is_tsc:
            q_e = bspline_tsc.deposit_node_charge_tsc(masks, e_sp, p, fixed_point=False, fold_map=fmap)
        else:
            q_e = kernels.deposit_node_charge(masks, e_sp, p, fixed_point=False)

        if scheme == "semi_implicit_ec_tsc":
            assert vol_tsc is not None
            chi = np.where(masks.plasma_node, chi_scale * np.abs(q_e) / vol_tsc, 0.0)
            res = poisson.solve_modified(q_e + q_bg, pots, chi, initial_phi_v=phi)
            phi = res.phi_v
            total_iters += res.diagnostics.iterations
        else:
            res = poisson.solve(q_e + q_bg, pots)
            phi = res.phi_v
            total_iters += 1

        if scheme == "explicit_cic":
            er_n, ez_n = electric_field_nodes(masks, phi)
            er = kernels.gather_nodes(grid, er_n, p.r_m, p.z_m)
            ez = kernels.gather_nodes(grid, ez_n, p.r_m, p.z_m)
        elif scheme == "explicit_tsc":
            er_n, ez_n = electric_field_nodes(masks, phi)
            er = bspline_tsc.gather_nodes_tsc(masks, er_n, p.r_m, p.z_m, fold_map=fmap)
            ez = bspline_tsc.gather_nodes_tsc(masks, ez_n, p.r_m, p.z_m, fold_map=fmap)
        else:
            er, ez = bspline_tsc.gather_electric_field_tsc_ec(masks, phi, p.r_m, p.z_m, fold_map=fmap)

        vx, vy, vz = kernels.boris_push(
            p.vr_m_per_s, p.vt_m_per_s, p.vz_m_per_s, er, ez, zeros_p, zeros_p, e_sp.charge_c, e_sp.mass_kg, dt
        )
        rn, zn, vrn, vtn, _, _ = kernels.advance_positions(p.r_m, p.z_m, vx, vy, vz, dt)
        rn, zn, vrn, vtn, vzn = _reflect_cylindrical_positions(masks, rn, zn, vrn, vtn, vz)
        p = ParticleArrays(rn, zn, vrn, vtn, vzn)

        if step % sample_every == 0 or step == steps:
            ek = nonrelativistic_kinetic_energy_j(e_sp, p)
            ef = field_energy_j(masks, phi)
            series.append(_sample_record(step=step, setup=setup, ek_j=ek, ef_j=ef, e0_j=e0))

    wall_s = time.perf_counter() - t0
    return _finalize_run_record(
        scheme=scheme,
        device="cpu",
        setup=setup,
        steps=steps,
        series=series,
        wall_time_s=wall_s,
        mean_solver_iterations=total_iters / max(steps, 1),
        extra_meta={"field_scheme_config": _field_scheme_for_name(scheme).to_dict()},
    )


def _run_exact_ecsim_mg_cpu(
    setup: BenchmarkSetup,
    *,
    steps: int,
    sample_every: int,
) -> dict[str, Any]:
    """Run Open-CFT's ``ExactECsimSolver2D`` (hybrid FP32/FP64 MG + exact mass matrix) on CPU."""

    masks = setup.masks
    e_sp = setup.electron_species
    p = setup.initial_electrons.copy()
    q_bg = -kernels.deposit_node_charge(masks, e_sp, p, fixed_point=False)

    ec_cfg = ExactECsimConfig(
        theta=0.5,
        relative_tolerance=1.0e-11,
        max_iterations=200,
        use_mass_matrix=True,
        use_multigrid_preconditioner=True,
        boundary_mode="reflect",
    )
    mg_cfg = ECsimMGConfig(
        relative_tolerance=1.0e-11,
        coarsest_max_unknowns=64,
        smoother="rbgs",
        solver_mode="fcg",
    )
    solver = ExactECsimSolver2D(masks, setup.potentials, ec_cfg, mg_config=mg_cfg)
    phi = solver.initialize_potential([(e_sp, p)], background_charge_c=q_bg)

    ek0 = nonrelativistic_kinetic_energy_j(e_sp, p)
    ef0 = field_energy_j(masks, phi)
    e0 = ek0 + ef0
    series = [_sample_record(step=0, setup=setup, ek_j=ek0, ef_j=ef0, e0_j=e0)]

    total_iters = 0
    max_gauss_res = 0.0
    max_cont_res = 0.0
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        phi, [p], diag = solver.step([(e_sp, p)], phi, setup.dt_s)
        total_iters += diag.iterations
        max_gauss_res = max(max_gauss_res, diag.gauss_residual_l2)
        max_cont_res = max(max_cont_res, diag.continuity_residual_l2)
        if step % sample_every == 0 or step == steps:
            series.append(
                _sample_record(
                    step=step,
                    setup=setup,
                    ek_j=diag.kinetic_energy_j,
                    ef_j=diag.field_energy_j,
                    e0_j=e0,
                )
            )

    wall_s = time.perf_counter() - t0
    return _finalize_run_record(
        scheme="exact_ecsim_mg",
        device="cpu",
        setup=setup,
        steps=steps,
        series=series,
        wall_time_s=wall_s,
        mean_solver_iterations=total_iters / max(steps, 1),
        extra_meta={
            "field_scheme_config": _field_scheme_for_name("exact_ecsim_mg").to_dict(),
            "max_gauss_residual_l2": float(max_gauss_res),
            "max_continuity_residual_l2": float(max_cont_res),
        },
    )


# --------------------------------------------------------------------------- CUDA / Warp Device-Resident Drivers


def _require_cuda_device() -> Any:
    if not (warp_available() and device_available("cuda:0")):
        raise PIC2DDeviceError("CUDA Warp device ('cuda:0') is unavailable")
    return resolve_device("cuda:0")


def _run_explicit_or_semi_implicit_cuda(
    setup: BenchmarkSetup,
    *,
    scheme: str,
    steps: int,
    sample_every: int,
) -> dict[str, Any]:
    """Device-resident CUDA driver using Open-CFT's Warp deposition, Poisson, and Boris primitives."""

    assert wp is not None
    dev = _require_cuda_device()
    masks = setup.masks
    grid = setup.grid
    pots = setup.potentials
    e_sp = setup.electron_species
    dt = setup.dt_s
    nr, nz = grid.cell_shape
    node_count = int(np.prod(grid.node_shape))
    n_p = setup.n_particles
    p0 = setup.initial_electrons

    is_tsc = scheme in ("explicit_tsc", "lewis_ec_tsc", "semi_implicit_ec_tsc")
    fmap = bspline_tsc.build_plasma_fold_map(masks)

    f64 = lambda arr: wp.array(np.ascontiguousarray(arr, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)
    i32 = lambda arr: wp.array(np.ascontiguousarray(arr, dtype=np.int32).ravel(), dtype=wp.int32, device=dev)

    d_r = f64(p0.r_m)
    d_z = f64(p0.z_m)
    d_vr = f64(p0.vr_m_per_s)
    d_vt = f64(p0.vt_m_per_s)
    d_vz = f64(p0.vz_m_per_s)
    d_alive = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    d_slots = wp.array(np.array([n_p], dtype=np.int32), dtype=wp.int32, device=dev)
    d_fold = i32(fmap)
    d_top = i32(masks.top_plasma_cell)
    d_unknown = i32(masks.unknown_node)

    d_acc = wp.zeros(node_count, dtype=wp.int64, device=dev)
    d_q_e = wp.zeros(node_count, dtype=wp.float64, device=dev)
    d_surface = wp.zeros(node_count, dtype=wp.float64, device=dev)
    d_phi = wp.zeros(node_count, dtype=wp.float64, device=dev)
    d_er_node = wp.zeros(node_count, dtype=wp.float64, device=dev)
    d_ez_node = wp.zeros(node_count, dtype=wp.float64, device=dev)
    d_er_part = wp.zeros(n_p, dtype=wp.float64, device=dev)
    d_ez_part = wp.zeros(n_p, dtype=wp.float64, device=dev)

    code_r, code_z = efield_stencil_codes(masks)
    d_code_r = i32(code_r)
    d_code_z = i32(code_z)

    per_particle = e_sp.charge_c * e_sp.macro_weight
    factor = per_particle / FIXED_POINT_SCALE

    def _deposit_electrons() -> None:
        d_acc.zero_()
        if is_tsc:
            wp.launch(
                deposit_tsc_fixed_kernel,
                dim=n_p,
                inputs=[
                    d_r, d_z, d_alive, d_slots, 0,
                    grid.dr_m, grid.dz_m, grid.geometry.z_min_m, nr, nz,
                    FIXED_POINT_SCALE, d_fold, d_acc,
                ],
                device=dev,
            )
        else:
            wp.launch(
                deposit_fixed_kernel,
                dim=n_p,
                inputs=[
                    d_r, d_z, d_alive, d_slots, 0,
                    grid.dr_m, grid.dz_m, grid.geometry.z_min_m, nr, nz,
                    FIXED_POINT_SCALE, d_acc,
                ],
                device=dev,
            )
        wp.launch(int_to_charge_kernel, dim=node_count, inputs=[d_acc, factor, d_q_e], device=dev)

    # Exact initial neutralizing immobile ion charge matching the active deposition kernel
    _deposit_electrons()
    wp.synchronize_device(dev)
    q_bg_np = -d_q_e.numpy().copy()
    d_q_bg = f64(q_bg_np)

    poisson_cfg = PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-11)
    bt_solver: WarpBlockThomas | None = None
    mg_solver: WarpECsimMG | None = None
    d_chi = d_base_cr = d_base_cz = d_p_cr = d_p_cz = d_inv_vol = d_p_node = d_rhs = None
    chi_scale = 0.0

    if scheme == "semi_implicit_ec_tsc":
        mg_solver = WarpECsimMG(
            masks,
            dev,
            ECsimMGConfig(relative_tolerance=1.0e-11, max_iterations=100, coarsest_max_unknowns=64),
            use_graph=True,
            device_coarsest=True,
        )
        vol_tsc = bspline_tsc.tsc_shape_volume_m3(masks, fold_map=fmap)
        inv_vol = np.zeros(grid.node_shape, dtype=np.float64)
        inv_vol[masks.plasma_node] = 1.0 / vol_tsc[masks.plasma_node]
        d_inv_vol = f64(inv_vol)
        d_p_node = i32(masks.plasma_node)
        d_chi = wp.zeros(node_count, dtype=wp.float64, device=dev)
        d_base_cr = f64(masks.cond_r)
        d_base_cz = f64(masks.cond_z)
        d_p_cr = f64(masks.plasma_cond_r if masks.plasma_cond_r.size else masks.cond_r)
        d_p_cz = f64(masks.plasma_cond_z if masks.plasma_cond_z.size else masks.cond_z)
        d_rhs = wp.zeros(node_count, dtype=wp.float64, device=dev)
        chi_scale = 0.5 * (dt**2) * ELEMENTARY_CHARGE_C / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG)
    else:
        bt_solver = WarpBlockThomas(masks, pots, poisson_cfg, dev, use_graph=True)
        # Keep symmetric variational operator A_vac phi = q_e + q_bg (unit charge_to_source)
        bt_solver.ratio = wp.array(np.ones(node_count, dtype=np.float64), dtype=wp.float64, device=dev)
        bt_solver.bind(d_q_e, d_q_bg, d_surface, d_phi)

    gather_mode = 0 if scheme == "explicit_cic" else (1 if scheme == "explicit_tsc" else 2)

    ek0 = nonrelativistic_kinetic_energy_j(e_sp, p0)
    ef0 = 0.0
    e0 = ek0 + ef0
    series = [_sample_record(step=0, setup=setup, ek_j=ek0, ef_j=ef0, e0_j=e0)]

    # Pre-compile Warp kernels before timing so the first scheme is not penalized by one-time JIT.
    wp.load_module(module=sys.modules[__name__], device=dev)
    total_iters = 0
    wp.synchronize_device(dev)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        _deposit_electrons()
        if scheme == "semi_implicit_ec_tsc":
            assert mg_solver is not None
            wp.launch(
                ecsim_chi_kernel,
                dim=node_count,
                inputs=[d_q_e, d_inv_vol, d_p_node, chi_scale, d_chi],
                device=dev,
            )
            wp.launch(
                ecsim_cond_r_kernel,
                dim=masks.cond_r.size,
                inputs=[d_base_cr, d_p_cr, d_chi, nz, mg_solver.d_cond_r],
                device=dev,
            )
            wp.launch(
                ecsim_cond_z_kernel,
                dim=masks.cond_z.size,
                inputs=[d_base_cz, d_p_cz, d_chi, nz, mg_solver.d_cond_z],
                device=dev,
            )
            mg_solver.update_operator_device(mg_solver.d_cond_r, mg_solver.d_cond_z)
            wp.launch(
                _bench_add_two_f64_kernel,
                dim=node_count,
                inputs=[d_q_e, d_q_bg, d_unknown, d_rhs],
                device=dev,
            )
            res = mg_solver.solve(
                d_rhs.numpy().reshape(grid.node_shape),
                mg_solver.d_cond_r,
                mg_solver.d_cond_z,
                initial_phi=d_phi.numpy().reshape(grid.node_shape),
                potentials=pots,
            )
            wp.copy(d_phi, wp.array(res.phi_v.ravel(), dtype=wp.float64, device=dev))
            total_iters += res.diagnostics.iterations
        else:
            assert bt_solver is not None
            bt_solver.solve(d_q_e, d_q_bg, d_surface, d_phi)
            total_iters += 1

        if gather_mode in (0, 1):
            wp.launch(
                efield_kernel,
                dim=node_count,
                inputs=[d_phi, d_code_r, d_code_z, grid.dr_m, grid.dz_m, nz, d_er_node, d_ez_node],
                device=dev,
            )
        else:
            wp.launch(
                gather_efield_tsc_ec_kernel,
                dim=n_p,
                inputs=[
                    d_r, d_z, d_alive, d_slots, 0, d_phi, d_fold,
                    grid.dr_m, grid.dz_m, grid.geometry.z_min_m, nr, nz,
                    d_er_part, d_ez_part,
                ],
                device=dev,
            )

        wp.launch(
            _bench_push_reflect_kernel,
            dim=n_p,
            inputs=[
                d_r, d_z, d_vr, d_vt, d_vz, n_p,
                d_er_node, d_ez_node, d_er_part, d_ez_part, d_fold, d_top,
                grid.dr_m, grid.dz_m, grid.geometry.z_min_m, grid.geometry.domain_z_max_m,
                nr, nz, e_sp.charge_c, e_sp.mass_kg, dt, gather_mode,
            ],
            device=dev,
        )

        if step % sample_every == 0 or step == steps:
            wp.synchronize_device(dev)
            vr_h = d_vr.numpy()
            vt_h = d_vt.numpy()
            vz_h = d_vz.numpy()
            ek = 0.5 * e_sp.mass_kg * e_sp.macro_weight * float(np.sum(vr_h * vr_h + vt_h * vt_h + vz_h * vz_h))
            phi_h = d_phi.numpy().reshape(grid.node_shape)
            ef = field_energy_j(masks, phi_h)
            series.append(_sample_record(step=step, setup=setup, ek_j=ek, ef_j=ef, e0_j=e0))

    wp.synchronize_device(dev)
    wall_s = time.perf_counter() - t0
    return _finalize_run_record(
        scheme=scheme,
        device="cuda",
        setup=setup,
        steps=steps,
        series=series,
        wall_time_s=wall_s,
        mean_solver_iterations=total_iters / max(steps, 1),
        extra_meta={"field_scheme_config": _field_scheme_for_name(scheme).to_dict()},
    )


def _run_exact_ecsim_mg_cuda(
    setup: BenchmarkSetup,
    *,
    steps: int,
    sample_every: int,
) -> dict[str, Any]:
    """Device-resident CUDA driver running Open-CFT's exact ``ecsim_exact`` kernels + ``WarpECsimMG``."""

    assert wp is not None
    dev = _require_cuda_device()
    masks = setup.masks
    grid = setup.grid
    pots = setup.potentials
    e_sp = setup.electron_species
    dt = setup.dt_s
    nr, nz = grid.cell_shape
    node_count = int(np.prod(grid.node_shape))
    n_p = setup.n_particles
    p0 = setup.initial_electrons
    theta = 0.5
    rel_tol = 1.0e-11
    max_iters = 200
    fcg_window = 10
    ring = fcg_window + 1

    f64 = lambda arr: wp.array(np.ascontiguousarray(arr, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)
    i32 = lambda arr: wp.array(np.ascontiguousarray(arr, dtype=np.int32).ravel(), dtype=wp.int32, device=dev)
    zeros_n = lambda: wp.zeros(node_count, dtype=wp.float64, device=dev)
    zeros_p = lambda: wp.zeros(n_p, dtype=wp.float64, device=dev)

    # Initial potential via exact CPU Poisson with neutralizing background -> phi0 == 0
    q_bg = -kernels.deposit_node_charge(masks, e_sp, p0, fixed_point=False)
    init_solver = ExactECsimSolver2D(masks, pots, ExactECsimConfig(theta=theta, boundary_mode="reflect"))
    phi0 = init_solver.initialize_potential([(e_sp, p0)], background_charge_c=q_bg)

    d_r = f64(p0.r_m)
    d_z = f64(p0.z_m)
    d_vr = f64(p0.vr_m_per_s)
    d_vt = f64(p0.vt_m_per_s)
    d_vz = f64(p0.vz_m_per_s)
    d_alive = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
    d_vhr, d_vht, d_vhz = zeros_p(), zeros_p(), zeros_p()
    d_arr, d_arz, d_azz, d_atr, d_atz = zeros_p(), zeros_p(), zeros_p(), zeros_p(), zeros_p()

    d_unknown = i32(masks.unknown_node)
    d_top = i32(masks.top_plasma_cell)
    d_pcell = i32(masks.plasma_cell)
    d_cond_r_vac = f64(masks.cond_r)
    d_cond_z_vac = f64(masks.cond_z)
    d_cond_r_eff = wp.zeros(masks.cond_r.size, dtype=wp.float64, device=dev)
    d_cond_z_eff = wp.zeros(masks.cond_z.size, dtype=wp.float64, device=dev)
    d_boundary = zeros_n()
    d_br = zeros_n()
    d_bz = zeros_n()

    d_phi_n = f64(phi0)
    d_phi_u_n = f64(np.where(masks.unknown_node, phi0, 0.0))
    d_phi_theta = zeros_n()
    d_phi_next = zeros_n()
    d_rhs = zeros_n()
    d_rhs_j = zeros_n()
    d_mass_diag = zeros_n()
    d_delta_q_j = zeros_n()
    d_x = zeros_n()
    d_res = zeros_n()
    d_zvec = zeros_n()
    d_ax = zeros_n()
    p_bufs = [zeros_n() for _ in range(ring)]
    q_bufs = [zeros_n() for _ in range(ring)]

    threads = int(min(REDUCTION_THREADS, max(64, node_count)))
    groups = (threads + REDUCTION_GROUP - 1) // REDUCTION_GROUP
    d_partial = wp.zeros(threads, dtype=wp.float64, device=dev)
    d_stage = wp.zeros(groups, dtype=wp.float64, device=dev)
    d_scalar = wp.zeros(1, dtype=wp.float64, device=dev)

    mg = WarpECsimMG(
        masks,
        dev,
        ECsimMGConfig(relative_tolerance=rel_tol, max_iterations=50, coarsest_max_unknowns=64),
        use_graph=True,
        device_coarsest=True,
        coarsest_gs_sweeps=24,
    )

    mass_coeff = (0.5 * theta * dt * dt) * (e_sp.charge_c**2 * e_sp.macro_weight / e_sp.mass_kg)
    half_kick = e_sp.charge_c * dt / (2.0 * e_sp.mass_kg)
    qw = e_sp.charge_c * e_sp.macro_weight

    def _dot(a: Any, b: Any) -> float:
        wp.launch(dot_stride_kernel, dim=threads, inputs=[a, b, node_count, threads, d_partial], device=dev)
        wp.launch(reduce_stage_kernel, dim=groups, inputs=[d_partial, threads, REDUCTION_GROUP, d_stage], device=dev)
        wp.launch(final_sum_kernel, dim=1, inputs=[d_stage, groups, d_scalar, 0], device=dev)
        return float(d_scalar.numpy()[0])

    def _full_matvec(x_dev: Any, out_dev: Any) -> None:
        wp.launch(
            matvec_kernel,
            dim=node_count,
            inputs=[x_dev, d_unknown, d_cond_r_vac, d_cond_z_vac, nr, nz, out_dev],
            device=dev,
        )
        wp.launch(
            ecsim_exact_matvec_kernel,
            dim=n_p,
            inputs=[
                d_r, d_z, d_alive, n_p,
                d_arr, d_arz, d_azz,
                grid.dr_m, grid.dz_m, grid.geometry.z_min_m, nr, nz,
                mass_coeff, x_dev, out_dev,
            ],
            device=dev,
        )
        wp.launch(ecsim_exact_mask_kernel, dim=node_count, inputs=[out_dev, d_unknown], device=dev)

    ek0 = nonrelativistic_kinetic_energy_j(e_sp, p0)
    ef0 = field_energy_j(masks, phi0)
    e0 = ek0 + ef0
    series = [_sample_record(step=0, setup=setup, ek_j=ek0, ef_j=ef0, e0_j=e0)]

    total_iters = 0
    wp.synchronize_device(dev)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        d_rhs_j.zero_()
        d_mass_diag.zero_()
        wp.copy(d_cond_r_eff, d_cond_r_vac)
        wp.copy(d_cond_z_eff, d_cond_z_vac)

        wp.launch(
            ecsim_exact_predict_kernel,
            dim=n_p,
            inputs=[
                d_r, d_z, d_vr, d_vt, d_vz, d_alive, n_p,
                d_br, d_bz, grid.dr_m, grid.dz_m, grid.geometry.z_min_m, nr, nz,
                e_sp.charge_c, e_sp.mass_kg, e_sp.macro_weight, dt, theta,
                d_vhr, d_vht, d_vhz, d_arr, d_arz, d_azz, d_atr, d_atz, d_rhs_j,
            ],
            device=dev,
        )
        wp.launch(
            ecsim_exact_mass_diag_kernel,
            dim=n_p,
            inputs=[
                d_r, d_z, d_alive, n_p,
                d_arr, d_arz, d_azz,
                grid.dr_m, grid.dz_m, grid.geometry.z_min_m, nr, nz,
                mass_coeff, d_mass_diag, d_cond_r_eff, d_cond_z_eff,
            ],
            device=dev,
        )
        wp.launch(
            matvec_kernel,
            dim=node_count,
            inputs=[d_phi_u_n, d_unknown, d_cond_r_vac, d_cond_z_vac, nr, nz, d_ax],
            device=dev,
        )
        wp.launch(
            ecsim_exact_add_masked_kernel,
            dim=node_count,
            inputs=[d_ax, d_rhs_j, d_unknown, d_rhs],
            device=dev,
        )

        # Refresh FP32 MG preconditioner on GPU (zero host sync)
        mg.update_operator_device(d_cond_r_eff, d_cond_z_eff)

        wp.copy(d_x, d_phi_u_n)
        rhs_norm = math.sqrt(max(_dot(d_rhs, d_rhs), 0.0))
        tol = rel_tol * rhs_norm
        _full_matvec(d_x, d_ax)
        wp.launch(ecsim_exact_sub_masked_kernel, dim=node_count, inputs=[d_rhs, d_ax, d_unknown, d_res], device=dev)
        true_res = math.sqrt(max(_dot(d_res, d_res), 0.0))

        iters = 0
        restarts = 0
        while true_res > tol and iters < max_iters and restarts <= 4:
            hist_len = 0
            d_hist: list[float] = []
            cur_norm = true_res
            while iters < max_iters:
                iters += 1
                mg.precondition_device(d_res, d_zvec, cur_norm)
                slot = hist_len % ring
                p_cur = p_bufs[slot]
                q_cur = q_bufs[slot]
                wp.copy(p_cur, d_zvec)
                active_hist = min(hist_len, fcg_window)
                for h in range(active_hist):
                    idx = (hist_len - active_hist + h) % ring
                    beta = -_dot(d_zvec, q_bufs[idx]) / d_hist[h]
                    wp.launch(ecsim_exact_axpy_kernel, dim=node_count, inputs=[p_cur, beta, p_bufs[idx]], device=dev)
                _full_matvec(p_cur, q_cur)
                denom = _dot(p_cur, q_cur)
                if not math.isfinite(denom) or denom <= 0.0:
                    wp.copy(p_cur, d_zvec)
                    _full_matvec(p_cur, q_cur)
                    denom = _dot(p_cur, q_cur)
                    hist_len = 0
                    d_hist.clear()
                alpha = _dot(p_cur, d_res) / denom
                wp.launch(ecsim_exact_axpy_kernel, dim=node_count, inputs=[d_x, alpha, p_cur], device=dev)
                wp.launch(ecsim_exact_axpy_kernel, dim=node_count, inputs=[d_res, -alpha, q_cur], device=dev)
                cur_norm = math.sqrt(max(_dot(d_res, d_res), 0.0))
                if cur_norm <= tol:
                    break
                hist_len += 1
                d_hist.append(denom)
                if len(d_hist) > fcg_window:
                    d_hist.pop(0)
            _full_matvec(d_x, d_ax)
            wp.launch(ecsim_exact_sub_masked_kernel, dim=node_count, inputs=[d_rhs, d_ax, d_unknown, d_res], device=dev)
            true_res = math.sqrt(max(_dot(d_res, d_res), 0.0))
            restarts += 1

        total_iters += iters
        wp.launch(apply_dirichlet_kernel, dim=node_count, inputs=[d_x, d_boundary, d_unknown, d_phi_theta], device=dev)
        wp.launch(
            ecsim_exact_update_phi_kernel,
            dim=node_count,
            inputs=[d_phi_theta, d_phi_n, d_boundary, d_unknown, 1.0 / theta, (1.0 - theta) / theta, d_phi_next],
            device=dev,
        )

        d_delta_q_j.zero_()
        wp.launch(
            ecsim_exact_push_kernel,
            dim=n_p,
            inputs=[
                d_r, d_z, d_vr, d_vt, d_vz, d_alive, n_p,
                d_vhr, d_vht, d_vhz, d_arr, d_arz, d_azz, d_atr, d_atz,
                d_phi_theta, d_top, d_pcell,
                grid.dr_m, grid.dz_m, grid.geometry.z_min_m, grid.geometry.domain_z_max_m, nr, nz,
                half_kick, dt, qw, 1, d_delta_q_j,
            ],
            device=dev,
        )

        wp.copy(d_phi_n, d_phi_next)
        wp.copy(d_phi_u_n, d_phi_next)
        wp.launch(ecsim_exact_mask_kernel, dim=node_count, inputs=[d_phi_u_n, d_unknown], device=dev)

        if step % sample_every == 0 or step == steps:
            wp.synchronize_device(dev)
            vr_h = d_vr.numpy()
            vt_h = d_vt.numpy()
            vz_h = d_vz.numpy()
            ek = 0.5 * e_sp.mass_kg * e_sp.macro_weight * float(np.sum(vr_h * vr_h + vt_h * vt_h + vz_h * vz_h))
            phi_h = d_phi_n.numpy().reshape(grid.node_shape)
            ef = field_energy_j(masks, phi_h)
            series.append(_sample_record(step=step, setup=setup, ek_j=ek, ef_j=ef, e0_j=e0))

    wp.synchronize_device(dev)
    wall_s = time.perf_counter() - t0
    return _finalize_run_record(
        scheme="exact_ecsim_mg",
        device="cuda",
        setup=setup,
        steps=steps,
        series=series,
        wall_time_s=wall_s,
        mean_solver_iterations=total_iters / max(steps, 1),
        extra_meta={"field_scheme_config": _field_scheme_for_name("exact_ecsim_mg").to_dict()},
    )


def _field_scheme_for_name(scheme: str) -> FieldSchemeConfig:
    if scheme == "explicit_cic":
        return FieldSchemeConfig(gather="mc", shape_order=1, semi_implicit_c=0.0, exact_ecsim=False)
    if scheme == "explicit_tsc":
        return FieldSchemeConfig(gather="mc", shape_order=2, semi_implicit_c=0.0, exact_ecsim=False)
    if scheme == "lewis_ec_tsc":
        return FieldSchemeConfig(
            gather="ec", shape_order=2, semi_implicit_c=0.0, exact_ecsim=False, relax_explicit_stability_gates=True
        )
    if scheme == "semi_implicit_ec_tsc":
        return FieldSchemeConfig(
            gather="ec",
            shape_order=2,
            semi_implicit_c=0.5,
            exact_ecsim=False,
            ecsim_solver="mg",
            relax_explicit_stability_gates=True,
        )
    if scheme == "exact_ecsim_mg":
        return FieldSchemeConfig(
            gather="ec",
            shape_order=1,
            semi_implicit_c=0.5,
            exact_ecsim=True,
            implicit_theta=0.5,
            ecsim_solver="mass-matrix",
            relax_explicit_stability_gates=True,
        )
    raise PIC2DValidationError(f"unsupported benchmark scheme: {scheme!r}")


# --------------------------------------------------------------------------- Public Benchmark API


def run_single_case(
    *,
    scheme: str,
    dx_over_lambda_d: float,
    device: str = "cpu",
    steps: int = 100_000,
    nr: int = 8,
    nz: int = 16,
    ppc_r: int = 4,
    ppc_z: int = 8,
    te0_ev: float = 1.0,
    omega_pe_dt: float = 0.2,
    sample_every: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run one ``(scheme, dx_over_lambda_d)`` thermal plasma energy conservation case."""

    if scheme not in ALL_SUPPORTED_SCHEMES:
        raise PIC2DValidationError(f"unknown scheme {scheme!r}; expected one of {ALL_SUPPORTED_SCHEMES}")
    dev_name = device.strip().lower()
    if dev_name not in ("cpu", "cuda"):
        raise PIC2DValidationError("device must be 'cpu' or 'cuda'")
    if steps < 1:
        raise PIC2DValidationError("steps must be >= 1")

    setup = build_thermal_plasma_setup(
        dx_over_lambda_d=dx_over_lambda_d,
        nr=nr,
        nz=nz,
        ppc_r=ppc_r,
        ppc_z=ppc_z,
        te0_ev=te0_ev,
        omega_pe_dt=omega_pe_dt,
        seed=seed,
    )
    stride = _choose_sample_every(steps, sample_every)

    if dev_name == "cpu":
        if scheme == "exact_ecsim_mg":
            return _run_exact_ecsim_mg_cpu(setup, steps=steps, sample_every=stride)
        return _run_explicit_or_semi_implicit_cpu(setup, scheme=scheme, steps=steps, sample_every=stride)

    if scheme == "exact_ecsim_mg":
        return _run_exact_ecsim_mg_cuda(setup, steps=steps, sample_every=stride)
    return _run_explicit_or_semi_implicit_cuda(setup, scheme=scheme, steps=steps, sample_every=stride)


def run_benchmark_suite(
    *,
    device: str = "cpu",
    steps: int = 100_000,
    dx_over_ld_values: Sequence[float] = (5.0, 15.0, 30.0),
    schemes: Sequence[str] = DEFAULT_SCHEMES,
    nr: int = 8,
    nz: int = 16,
    ppc_r: int = 4,
    ppc_z: int = 8,
    te0_ev: float = 1.0,
    omega_pe_dt: float = 0.2,
    sample_every: int | None = None,
    seed: int = 42,
    quick: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the full ``dx / lambda_D`` x solver sweep and return a structured report dictionary."""

    t_suite_start = time.perf_counter()
    runs: list[dict[str, Any]] = []

    for dx_ld in dx_over_ld_values:
        for scheme in schemes:
            rec = run_single_case(
                scheme=scheme,
                dx_over_lambda_d=float(dx_ld),
                device=device,
                steps=steps,
                nr=nr,
                nz=nz,
                ppc_r=ppc_r,
                ppc_z=ppc_z,
                te0_ev=te0_ev,
                omega_pe_dt=omega_pe_dt,
                sample_every=sample_every,
                seed=seed,
            )
            runs.append(rec)
            if verbose:
                print(
                    f"[dx/lambda_D={dx_ld:4.1f} | {scheme:20s} | {device:4s}] "
                    f"dE/E0={rec['final_rel_energy_drift']:+.3e}  "
                    f"max|dE/E0|={rec['max_abs_rel_energy_drift']:.3e}  "
                    f"dTe/Te0={rec['final_frac_temp_heating']:+.3e}  "
                    f"wall={rec['wall_time_s']:.2f}s ({rec['ms_per_step']:.3f} ms/step)",
                    flush=True,
                )

    total_wall_s = time.perf_counter() - t_suite_start
    return {
        "benchmark": "open_cft_pic_paper_community_benchmark_1_energy_conservation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "device": device,
            "steps": int(steps),
            "dx_over_lambda_d": [float(x) for x in dx_over_ld_values],
            "schemes": list(schemes),
            "nr": int(nr),
            "nz": int(nz),
            "ppc_r": int(ppc_r),
            "ppc_z": int(ppc_z),
            "ppc": int(ppc_r * ppc_z),
            "n_particles": int(nr * nz * ppc_r * ppc_z),
            "te0_ev": float(te0_ev),
            "omega_pe_dt": float(omega_pe_dt),
            "omega_pe_t_final": float(steps * omega_pe_dt),
            "seed": int(seed),
            "quick": bool(quick),
            "boundary_mode": "specular_reflect_grounded_dirichlet",
            "ion_background": "immobile_neutralizing_quiet_start",
        },
        "total_wall_time_s": float(total_wall_s),
        "runs": runs,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format a publication-ready GitHub-flavored Markdown summary table."""

    cfg = report["config"]
    lines: list[str] = [
        "# Open-CFT Community Benchmark #1: Thermal Plasma Energy Conservation & Finite-Grid Heating",
        "",
        f"- **Device**: `{cfg['device']}`",
        (
            f"- **Steps**: `{cfg['steps']:,}` (`omega_pe * dt = {cfg['omega_pe_dt']:.3g}`, "
            f"`omega_pe * t_end = {cfg['omega_pe_t_final']:,.1f}`)"
        ),
        (
            f"- **Mesh & Load**: `{cfg['nr']} x {cfg['nz']}` cylindrical cells, "
            f"`{cfg['ppc']}` ppc (`{cfg['n_particles']:,}` macro-electrons), "
            f"`T_e0 = {cfg['te0_ev']:.2f} eV`, quiet-start immobile neutralizing ion background, specular reflecting walls"
        ),
        f"- **Total Wall Time**: `{report['total_wall_time_s']:.2f} s`",
        "",
        "## Summary Table",
        "",
        "| `dx / lambda_D` | Solver Scheme | Final `dE / E_0` | Max `|dE / E_0|` | Final `dT_e / T_e0` | `T_e,end` (eV) | Mean Iters | Wall Time (s) | ms / step |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for rec in report["runs"]:
        lines.append(
            f"| {rec['dx_over_lambda_d']:.1f} "
            f"| {rec['label']} (`{rec['scheme']}`) "
            f"| {rec['final_rel_energy_drift']:+.3e} "
            f"| {rec['max_abs_rel_energy_drift']:.3e} "
            f"| {rec['final_frac_temp_heating']:+.3e} "
            f"| {rec['final_te_ev']:.4f} "
            f"| {rec['mean_solver_iterations']:.2f} "
            f"| {rec['wall_time_s']:.2f} "
            f"| {rec['ms_per_step']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Production Open-CFT Solver Paths",
            "",
        ]
    )
    seen: set[str] = set()
    for rec in report["runs"]:
        sch = str(rec["scheme"])
        if sch in seen:
            continue
        seen.add(sch)
        meta = rec["solver_metadata"]
        lines.append(f"- **{rec['label']}** (`{sch}`): `{meta['open_cft_path']}`")
    lines.append("")
    return "\n".join(lines)


def _parse_float_csv(raw: str) -> list[float]:
    vals = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("expected at least one positive number")
    return vals


def _parse_str_csv(raw: str) -> list[str]:
    vals = [item.strip() for item in raw.split(",") if item.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("expected at least one scheme name")
    return vals


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Open-CFT Community Benchmark #1: Thermal Plasma Energy Conservation & Finite-Grid Heating Suppression."
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Execution backend (default: cpu).")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of time steps (default: 100000, or 500 when --quick is set).",
    )
    parser.add_argument(
        "--dx-over-ld",
        type=str,
        default="5,15,30",
        help="Comma-separated dx/lambda_D ratios (default: '5,15,30').",
    )
    parser.add_argument(
        "--schemes",
        type=str,
        default=",".join(DEFAULT_SCHEMES),
        help=f"Comma-separated schemes from {','.join(ALL_SUPPORTED_SCHEMES)} (default: {','.join(DEFAULT_SCHEMES)}).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast verification mode (default 500 steps, 16 ppc on 8x16 mesh unless overridden).",
    )
    parser.add_argument("--nr", type=int, default=8, help="Radial cell count (default: 8).")
    parser.add_argument("--nz", type=int, default=16, help="Axial cell count (default: 16).")
    parser.add_argument("--ppc-r", type=int, default=4, help="Stratified radial particles per cell (default: 4).")
    parser.add_argument(
        "--ppc-z",
        type=int,
        default=None,
        help="Stratified axial particles per cell (default: 8, or 4 in --quick mode).",
    )
    parser.add_argument("--te0-ev", type=float, default=1.0, help="Initial electron temperature in eV (default: 1.0).")
    parser.add_argument(
        "--omega-pe-dt",
        type=float,
        default=0.2,
        help="Dimensionless plasma-frequency timestep omega_pe * dt (default: 0.2).",
    )
    parser.add_argument("--sample-every", type=int, default=None, help="Diagnostic sampling cadence in steps.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for thermal velocity initialization (default: 42).")
    parser.add_argument("--output-json", type=Path, default=None, help="Path to write structured JSON report.")
    parser.add_argument("--output-md", type=Path, default=None, help="Path to write Markdown summary table.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-run progress output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    steps = args.steps if args.steps is not None else (500 if args.quick else 100_000)
    ppc_z = args.ppc_z if args.ppc_z is not None else (4 if args.quick else 8)
    dx_values = _parse_float_csv(args.dx_over_ld)
    schemes = _parse_str_csv(args.schemes)

    report = run_benchmark_suite(
        device=args.device,
        steps=steps,
        dx_over_ld_values=dx_values,
        schemes=schemes,
        nr=args.nr,
        nz=args.nz,
        ppc_r=args.ppc_r,
        ppc_z=ppc_z,
        te0_ev=args.te0_ev,
        omega_pe_dt=args.omega_pe_dt,
        sample_every=args.sample_every,
        seed=args.seed,
        quick=args.quick,
        verbose=not args.quiet,
    )
    md = format_markdown_report(report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")

    if not args.quiet:
        print("\n" + md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
