# ruff: noqa: SIM102  (nested single-condition ifs are kept deliberately inside the Warp kernels: one comparison per branch)
"""Warp kernels of the v2.2.0 SEE stage (``see_dielectric_v1``), shared by the Warp CPU and CUDA backends.

Design (physics contract = ``see.py``, the numpy reference):

* ``push_kernel`` (warp_backend.py) flags every wall impact (boundary code 3) in a per-slot ``wall_hit`` array
  and, as before, leaves the dead slot's arrays at the PRE-push state.  The SEE stage runs at the END of the
  step (after MCC / spawn / injection, which never touch dead slots or flagged ones) and reconstructs the
  impact from that state: it re-gathers the fields the push used (``e_r``/``e_z`` are not modified before the
  next step) and repeats the identical Boris push + advance, so the impact position, velocity and energy are the
  ones the push kernel absorbed (same ``wp.func`` bodies; any FMA-contraction difference is round-off of a
  dead particle's diagnostics, never of a live one).
* ``see_sample_kernel``: per flagged slot, total yield ``delta(E, theta)`` (Vaughan + optional Sydorenko bump,
  or the constant model), integer yield ``n = floor + Bernoulli`` from the SEE random stream (seed-table stream 3
  = the 4th per-step stream; ``wp.rand_init(seed, slot)``), the wall-charge deposit of the ``n`` emitted electrons
  (``+n`` fixed-point units at the impact's renormalised bilinear stencil, the same arithmetic as the absorbed
  deposit), the per-column emitted count and the impact / yield tallies.  Writes ``count[slot] = n`` and clears
  the flag (the flags are all zero after every step: the invariant the fixed-shape graph relies on).
* exclusive scan of ``count`` -> ``offsets``; ``see_spawn_kernel`` re-derives the impact and the same random
  stream (the count draw is consumed first, so the emission draws follow it exactly as in the sample kernel's
  stream), then writes the ``n`` electrons at ``slots[0] + offsets[slot] + k`` with the component split and the
  velocity samplers of ``see.py``, tallying the emitted energy / momentum / backscattered count and the
  per-column emitted energy; ``see_commit_kernel`` advances ``slots[0]``.  Capacity overflow fails closed at the
  next host sync (``STATS_OVERFLOW``), like the MCC spawn.
* ion-induced emission (``ion_induced_yield > 0``) is the same three launches over the ION arrays on ion push
  steps, spawning electrons; its yield is constant and every emitted electron is a true secondary.

All constants live in a small device array (``see_params``), so the kernels have fixed arguments and the whole
stage is CUDA-graph capturable; the stage adds 3 (+3) launches and one scan per step, all guarded on the device
slot counts and flags, and touches only the flagged slots.
"""

from __future__ import annotations

from math import sqrt
from typing import Any

import numpy as np

from .kernels import FIXED_POINT_SCALE
from .models import ELECTRON_MASS_KG, EV_J
from .see import FACE_NUDGE, NORMAL_MINUS_R, NORMAL_MINUS_Z, NORMAL_PLUS_R, NORMAL_PLUS_Z, SEEConfig

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

# see_params layout (float64 device array)
P_MODEL = 0             # 0 = vaughan_components, 1 = constant
P_CONSTANT = 1
P_DELTA_MAX = 2
P_ENERGY_MAX = 3
P_THRESHOLD = 4
P_K_RISE = 5
P_K_FALL = 6
P_SMOOTHNESS = 7
P_ELASTIC = 8
P_INELASTIC = 9
P_BUMP_PEAK = 10
P_BUMP_PEAK_EV = 11
P_BUMP_THRESHOLD_EV = 12
P_BUMP_DECAY_EV = 13
P_THERMAL = 14          # sqrt(T_see / m_e) in m/s
P_ION_YIELD = 15
P_MAX_EMITTED = 16
P_BODY_RADIUS = 17      # front-face conductor starts here (plume geometries); huge otherwise
P_CONSTANT_THRESHOLD = 18
P_SCL_YIELD = 19        # Hobbs-Wesson space-charge-limited yield cap
P_ENFORCE_SCL = 20      # 1.0 when coarse-grid retarding-sheath SCL clamping is enabled
P_INNER_RADIUS = 21     # inner annular bore radius (0.0 for cylindrical geometries)
P_SIZE = 22

SEE_STREAM = 4          # 5th per-step seed-table column (0 MCC, 1 injection, 2 anomalous, 3 ion-neutral MCC, 4 SEE)


def see_params_array(
    config: SEEConfig,
    body_dielectric_radius_m: float | None,
    device: Any,
    *,
    inner_bore_radius_m: float = 0.0,
):
    """Device constants of the SEE stage for one configuration."""

    material = config.resolved_material()
    values = np.zeros(P_SIZE, dtype=np.float64)
    values[P_MODEL] = 0.0 if config.yield_model == "vaughan_components" else 1.0
    values[P_CONSTANT] = config.constant_yield
    values[P_DELTA_MAX] = material.delta_max
    values[P_ENERGY_MAX] = material.energy_max_ev
    values[P_THRESHOLD] = material.energy_threshold_ev
    values[P_K_RISE] = material.k_rise
    values[P_K_FALL] = material.k_fall
    values[P_SMOOTHNESS] = material.smoothness
    values[P_ELASTIC] = material.elastic_fraction
    values[P_INELASTIC] = material.inelastic_fraction
    values[P_BUMP_PEAK] = material.low_energy_elastic_peak
    values[P_BUMP_PEAK_EV] = material.low_energy_elastic_peak_ev
    values[P_BUMP_THRESHOLD_EV] = material.low_energy_elastic_threshold_ev
    values[P_BUMP_DECAY_EV] = material.low_energy_elastic_decay_ev
    values[P_THERMAL] = sqrt(EV_J * config.emission_temperature_ev / ELECTRON_MASS_KG)
    values[P_ION_YIELD] = config.ion_induced_yield
    values[P_MAX_EMITTED] = float(config.max_emitted_per_impact)
    values[P_BODY_RADIUS] = 1.0e30 if body_dielectric_radius_m is None else float(body_dielectric_radius_m)
    values[P_CONSTANT_THRESHOLD] = config.constant_yield_threshold_ev
    values[P_SCL_YIELD] = float(config.space_charge_limit_yield)
    values[P_ENFORCE_SCL] = 1.0 if config.enforce_space_charge_limit else 0.0
    values[P_INNER_RADIUS] = float(inner_bore_radius_m)
    return wp.array(values, dtype=wp.float64, device=device)


if wp is not None:
    from .warp_backend import (
        F64,
        PARTICLE_BLOCK,
        SEED_STREAMS,
        STATS_OVERFLOW,
        STATS_SEE_BACKSCATTERED,
        STATS_SEE_CLAMPED,
        STATS_SEE_EMITTED,
        STATS_SEE_IMPACTS,
        STATS_SEE_ION_EMITTED,
        STATS_SEE_KE,
        STATS_SEE_PZ,
        STATS_SEE_YIELD_SUM,
        kinetic_energy,
        padded_dim,
        relativistic_boris,
    )

    from .bspline_tsc import tsc_dweights_vec, tsc_indices_1d, tsc_weights_vec
    from .magnetized_pusher import exact_angle_boris_wp
    from .stretched_mesh import wp_map_inverse_1d, wp_stretched_cell_index_1d
    from .warp_stretched_kernels import wp_stretched_frac_1d, wp_stretched_tsc_spacing_1d

    vec6d = wp.types.vector(length=6, dtype=wp.float64)
    vec7d = wp.types.vector(length=7, dtype=wp.float64)

    @wp.func
    def see_impact_state_ex(
        p: int, r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64), e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64), b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64), phi: wp.array(dtype=F64), fold_map: wp.array(dtype=wp.int32),
        ec_gather: int, shape_order: int, pusher_mode: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, charge: F64, mass: F64, dt: F64,
    ) -> vec7d:
        """Repeat the push of slot ``p`` with exact TSC/EC/CIC field gather & pusher parity: (r_new, z_new, vr_new, vt_new, vz_new, ex, ez)."""

        rp = r[p]
        zp = z[p]
        fr = rp / dr
        fz = (zp - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1
        if shape_order == 2:
            ur = wp.clamp(rp / dr, F64(0.0), F64(nr))
            uz = wp.clamp((zp - z_min) / dz, F64(0.0), F64(nz))
            kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
            kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
            dr_off = ur - F64(kr)
            dz_off = uz - F64(kz)
            ir_t = tsc_indices_1d(kr, nr + 1, 1)
            jz_t = tsc_indices_1d(kz, nz + 1, 0)
            wr_t = tsc_weights_vec(dr_off)
            wz_t = tsc_weights_vec(dz_off)
            dwr_t = tsc_dweights_vec(dr_off, F64(1.0) / dr)
            dwz_t = tsc_dweights_vec(dz_off, F64(1.0) / dz)
            r0 = ir_t[0] * stride
            r1 = ir_t[1] * stride
            r2 = ir_t[2] * stride
            j0 = jz_t[0]
            j1 = jz_t[1]
            j2 = jz_t[2]
            tp00 = phi[fold_map[r0 + j0]]
            tp10 = phi[fold_map[r1 + j0]]
            tp20 = phi[fold_map[r2 + j0]]
            tp01 = phi[fold_map[r0 + j1]]
            tp11 = phi[fold_map[r1 + j1]]
            tp21 = phi[fold_map[r2 + j1]]
            tp02 = phi[fold_map[r0 + j2]]
            tp12 = phi[fold_map[r1 + j2]]
            tp22 = phi[fold_map[r2 + j2]]
            grad_r = (
                wz_t[0] * (dwr_t[0] * (tp00 - tp10) + dwr_t[2] * (tp20 - tp10))
                + wz_t[1] * (dwr_t[0] * (tp01 - tp11) + dwr_t[2] * (tp21 - tp11))
                + wz_t[2] * (dwr_t[0] * (tp02 - tp12) + dwr_t[2] * (tp22 - tp12))
            )
            if rp <= F64(0.0):
                grad_r = F64(0.0)
            tq0 = wr_t[0] * tp00 + wr_t[1] * tp10 + wr_t[2] * tp20
            tq1 = wr_t[0] * tp01 + wr_t[1] * tp11 + wr_t[2] * tp21
            tq2 = wr_t[0] * tp02 + wr_t[1] * tp12 + wr_t[2] * tp22
            grad_z = dwz_t[0] * (tq0 - tq1) + dwz_t[2] * (tq2 - tq1)
            ex = -grad_r
            ez = -grad_z
        elif ec_gather != 0:
            p00 = phi[n00]
            p10 = phi[n10]
            p01 = phi[n01]
            p11 = phi[n11]
            ex = -((F64(1.0) - t) * (p10 - p00) + t * (p11 - p01)) / dr
            ez = -((F64(1.0) - s) * (p01 - p00) + s * (p11 - p10)) / dz
        else:
            ex = w00 * e_r[n00] + w10 * e_r[n10] + w01 * e_r[n01] + w11 * e_r[n11]
            ez = w00 * e_z[n00] + w10 * e_z[n10] + w01 * e_z[n01] + w11 * e_z[n11]
        bx = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11]
        bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11]
        vx0 = vr[p]
        vy0 = vt[p]
        vz0 = vz[p]
        if ec_gather == 2:
            hk = charge * dt / (F64(2.0) * mass)
            br_b = hk * bx
            bz_b = hk * bz
            inv_d = F64(1.0) / (F64(1.0) + br_b * br_b + bz_b * bz_b)
            ux = vx0 + hk * ex
            uy = vy0
            uz = vz0 + hk * ez
            vbar_r = ((F64(1.0) + br_b * br_b) * ux + bz_b * uy + (br_b * bz_b) * uz) * inv_d
            vbar_t = (-bz_b * ux + uy + br_b * uz) * inv_d
            vbar_z = ((br_b * bz_b) * ux - br_b * uy + (F64(1.0) + bz_b * bz_b) * uz) * inv_d
            v_x = F64(2.0) * vbar_r - vx0
            v_y = F64(2.0) * vbar_t - vy0
            v_z = F64(2.0) * vbar_z - vz0
            x_new = rp + vbar_r * dt
            y_new = vbar_t * dt
            r_new = wp.sqrt(x_new * x_new + y_new * y_new)
            cos_a = F64(1.0)
            sin_a = F64(0.0)
            if r_new > F64(0.0):
                cos_a = x_new / r_new
                sin_a = y_new / r_new
            vr_new = v_x * cos_a + v_y * sin_a
            vt_new = -v_x * sin_a + v_y * cos_a
            vz_new = v_z
            z_new = zp + vbar_z * dt
            return vec7d(r_new, z_new, vr_new, vt_new, vz_new, ex, ez)
        if pusher_mode == 1:
            v = exact_angle_boris_wp(vx0, vy0, vz0, ex, ez, bx, bz, charge, mass, dt)
        else:
            v = relativistic_boris(vx0, vy0, vz0, ex, ez, bx, bz, charge, mass, dt)
        x_new = rp + v[0] * dt
        y_new = v[1] * dt
        r_new = wp.sqrt(x_new * x_new + y_new * y_new)
        cos_a = F64(1.0)
        sin_a = F64(0.0)
        if r_new > F64(0.0):
            cos_a = x_new / r_new
            sin_a = y_new / r_new
        vr_new = v[0] * cos_a + v[1] * sin_a
        vt_new = -v[0] * sin_a + v[1] * cos_a
        vz_new = v[2]
        z_new = zp + vz_new * dt
        return vec7d(r_new, z_new, vr_new, vt_new, vz_new, ex, ez)

    @wp.func
    def see_impact_state(
        p: int, r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64), e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64), b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64), dr: F64, dz: F64, z_min: F64, nr: int, nz: int, charge: F64, mass: F64, dt: F64,
    ) -> vec6d:
        """Repeat the CIC relativistic-Boris push of slot ``p`` from its retained pre-push state."""

        rp = r[p]
        zp = z[p]
        fr = rp / dr
        fz = (zp - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1
        ex = w00 * e_r[n00] + w10 * e_r[n10] + w01 * e_r[n01] + w11 * e_r[n11]
        ez = w00 * e_z[n00] + w10 * e_z[n10] + w01 * e_z[n01] + w11 * e_z[n11]
        bx = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11]
        bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11]
        v = relativistic_boris(vr[p], vt[p], vz[p], ex, ez, bx, bz, charge, mass, dt)
        x_new = rp + v[0] * dt
        y_new = v[1] * dt
        r_new = wp.sqrt(x_new * x_new + y_new * y_new)
        cos_a = F64(1.0)
        sin_a = F64(0.0)
        if r_new > F64(0.0):
            cos_a = x_new / r_new
            sin_a = y_new / r_new
        vr_new = v[0] * cos_a + v[1] * sin_a
        vt_new = -v[0] * sin_a + v[1] * cos_a
        vz_new = v[2]
        z_new = zp + vz_new * dt
        return vec6d(r_new, z_new, vr_new, vt_new, vz_new, F64(0.0))

    @wp.func
    def see_wall_crossing(
        r0: F64, z0: F64, r1: F64, z1: F64, dr: F64, dz: F64, z_min: F64, nr: int, nz: int, plasma_cell: wp.array(dtype=wp.int32),
    ) -> wp.vec3d:
        """Emission point and inward-normal code (see.wall_crossing): (r_e, z_e, code)."""

        fr0 = r0 / dr
        fz0 = (z0 - z_min) / dz
        fr1 = r1 / dr
        fz1 = (z1 - z_min) / dz
        i0 = wp.clamp(int(wp.floor(fr0)), 0, nr - 1)
        j0 = wp.clamp(int(wp.floor(fz0)), 0, nz - 1)
        inf = F64(1.0e300)
        t_r = inf
        code_r = NORMAL_MINUS_R
        i_behind = i0 + 1
        if fr1 > F64(i0 + 1):
            t_r = (F64(i0 + 1) - fr0) / (fr1 - fr0)
        elif fr1 < F64(i0) and i0 > 0:
            t_r = (F64(i0) - fr0) / (fr1 - fr0)
            code_r = NORMAL_PLUS_R
            i_behind = i0 - 1
        t_z = inf
        code_z = NORMAL_PLUS_Z
        j_behind = j0 - 1
        if fz1 >= F64(j0 + 1):
            t_z = (F64(j0 + 1) - fz0) / (fz1 - fz0)
            code_z = NORMAL_MINUS_Z
            j_behind = j0 + 1
        elif fz1 < F64(j0):
            t_z = (F64(j0) - fz0) / (fz1 - fz0)
        radial_behind = 0
        if i_behind >= 0:
            if i_behind < nr:
                if plasma_cell[i_behind * nz + j0] != 0:
                    radial_behind = 1
        axial_behind = 0
        if j_behind >= 0:
            if j_behind < nz:
                if plasma_cell[i0 * nz + j_behind] != 0:
                    axial_behind = 1
        has_r = 0
        if t_r < inf:
            has_r = 1
        has_z = 0
        if t_z < inf:
            has_z = 1
        radial_first = 0
        if t_r <= t_z:
            radial_first = 1
        radial_wall = 0
        if has_r != 0:
            if radial_first != 0:
                if radial_behind == 0 or has_z == 0:
                    radial_wall = 1
            elif has_z != 0:
                if axial_behind != 0:
                    radial_wall = 1
        axial_wall = 0
        if radial_wall == 0:
            if has_z != 0:
                axial_wall = 1
        t = F64(0.0)
        if radial_wall != 0:
            t = t_r
        elif axial_wall != 0:
            t = t_z
        t = wp.clamp(t, F64(0.0), F64(1.0))
        r_e = r0 + t * (r1 - r0)
        z_e = z0 + t * (z1 - z0)
        code = code_r
        if axial_wall != 0:
            code = code_z
        r_face_out = (F64(i0 + 1) - F64(FACE_NUDGE)) * dr
        r_face_in = (F64(i0) + F64(FACE_NUDGE)) * dr
        z_lo = z_min + (F64(j0) + F64(FACE_NUDGE)) * dz
        z_hi = z_min + (F64(j0 + 1) - F64(FACE_NUDGE)) * dz
        r_lo = F64(i0) * dr
        if axial_wall != 0:
            r_e = wp.clamp(r_e, r_lo, r_face_out)
            if code == NORMAL_MINUS_Z:
                z_e = z_hi
            else:
                z_e = z_lo
        else:
            if code == NORMAL_PLUS_R:
                r_e = r_face_in
            else:
                r_e = r_face_out
            z_e = wp.clamp(z_e, z_lo, z_hi)
        return wp.vec3d(r_e, z_e, F64(code))

    @wp.func
    def see_yields(energy_ev: F64, theta: F64, params: wp.array(dtype=F64)) -> wp.vec3d:
        """(total, elastic, inelastic) yields at normal-incidence energy ``energy_ev`` and angle ``theta``."""

        if params[P_MODEL] > F64(0.5):
            total = F64(0.0)
            if energy_ev > params[P_CONSTANT_THRESHOLD]:
                total = params[P_CONSTANT]
            return wp.vec3d(total, total * params[P_ELASTIC], total * params[P_INELASTIC])
        pi = F64(3.141592653589793)
        smooth = params[P_SMOOTHNESS]
        e_max = params[P_ENERGY_MAX] * (F64(1.0) + smooth * theta * theta / (F64(2.0) * pi))
        d_max = params[P_DELTA_MAX] * (F64(1.0) + smooth * theta * theta / pi)
        e0 = params[P_THRESHOLD]
        base = F64(0.0)
        if energy_ev > e0:
            v = (energy_ev - e0) / (e_max - e0)
            if v <= F64(3.6):
                k = params[P_K_FALL]
                if v < F64(1.0):
                    k = params[P_K_RISE]
                vv = wp.max(v, F64(0.0))
                base = d_max * wp.pow(vv * wp.exp(F64(1.0) - vv), k)
            else:
                base = d_max * F64(1.125) / wp.pow(v, F64(0.35))
        bump = F64(0.0)
        peak = params[P_BUMP_PEAK]
        if peak > F64(0.0):
            e_th = params[P_BUMP_THRESHOLD_EV]
            e_pk = params[P_BUMP_PEAK_EV]
            if energy_ev > e_th:
                if energy_ev < e_pk:
                    v1 = (energy_ev - e_th) / (e_pk - e_th)
                    bump = peak * v1 * wp.exp(F64(1.0) - v1)
                else:
                    v2 = (energy_ev - e_pk) / params[P_BUMP_DECAY_EV]
                    bump = peak * (F64(1.0) + v2) * wp.exp(-v2)
        return wp.vec3d(base + bump, params[P_ELASTIC] * base + bump, params[P_INELASTIC] * base)

    @wp.func
    def see_orient(v_n: F64, v_a: F64, v_b: F64, code: int) -> wp.vec3d:
        """(normal, tangential a, tangential b) -> (v_r, v_theta, v_z) for the inward-normal code."""

        if code == NORMAL_MINUS_R:
            return wp.vec3d(-v_n, v_a, v_b)
        if code == NORMAL_PLUS_R:
            return wp.vec3d(v_n, v_a, v_b)
        if code == NORMAL_MINUS_Z:
            return wp.vec3d(v_a, v_b, -v_n)
        return wp.vec3d(v_a, v_b, v_n)

    @wp.kernel
    def see_sample_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        hit: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64), b_r: wp.array(dtype=F64), b_z: wp.array(dtype=F64),
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, plasma_cell: wp.array(dtype=wp.int32), plasma_node: wp.array(dtype=wp.int32),
        charge: F64, mass: F64, weight: F64, dt: F64, is_ion: int, params: wp.array(dtype=F64),
        seed_table: wp.array(dtype=wp.int32), counter: wp.array(dtype=wp.int32),
        scale: F64, wall_accumulator: wp.array(dtype=wp.int64), stats: wp.array(dtype=F64),
        accumulate: int, see_columns: wp.array(dtype=F64), flag_bound: int,
        in_weight: wp.array(dtype=F64), weighted: int,
        phi_arr: wp.array(dtype=F64), fold_map: wp.array(dtype=wp.int32),
        ec_gather: int, shape_order: int, pusher_mode: int,
    ):
        p = wp.tid()
        n = 0
        impact = F64(0.0)
        yield_sum = F64(0.0)
        clamped = F64(0.0)
        active = 0
        if p < flag_bound:
            if p < slots[slot]:
                if hit[p] != 0:
                    active = 1
        if active != 0:
            hit[p] = 0
            state7 = see_impact_state_ex(
                p, r, z, vr, vt, vz, e_r, e_z, b_r, b_z, phi_arr, fold_map, ec_gather, shape_order, pusher_mode,
                dr, dz, z_min, nr, nz, charge, mass, dt,
            )
            r_new = state7[0]
            z_new = state7[1]
            if r_new < params[P_BODY_RADIUS]:      # the grounded front-face conductor of a plume box does not emit
                delta = F64(0.0)
                if is_ion != 0:
                    delta = params[P_ION_YIELD]
                else:
                    crossing = see_wall_crossing(r[p], z[p], r_new, z_new, dr, dz, z_min, nr, nz, plasma_cell)
                    code = int(crossing[2])
                    if params[P_INNER_RADIUS] > F64(0.0) and code == NORMAL_PLUS_Z and r_new < params[P_INNER_RADIUS]:
                        delta = F64(0.0)
                    else:
                        speed2 = state7[2] * state7[2] + state7[3] * state7[3] + state7[4] * state7[4]
                        speed = wp.sqrt(speed2)
                        v_normal = state7[4]
                        if code == NORMAL_MINUS_R or code == NORMAL_PLUS_R:
                            v_normal = state7[2]
                        cos_inc = F64(1.0)
                        if speed > F64(0.0):
                            cos_inc = wp.clamp(wp.abs(v_normal) / speed, F64(0.0), F64(1.0))
                        theta = wp.acos(cos_inc)
                        energy_ev = kinetic_energy(state7[2], state7[3], state7[4], mass * weight) / (weight * F64(1.602176634e-19))
                        yields = see_yields(energy_ev, theta, params)
                        delta = yields[0]
                        if params[P_ENFORCE_SCL] > F64(0.5):
                            ex_imp = state7[5]
                            ez_imp = state7[6]
                            retarding = 0
                            if code == NORMAL_MINUS_R and ex_imp < F64(0.0):
                                retarding = 1
                            elif code == NORMAL_PLUS_R and ex_imp > F64(0.0):
                                retarding = 1
                            elif code == NORMAL_PLUS_Z and ez_imp > F64(0.0):
                                retarding = 1
                            elif code == NORMAL_MINUS_Z and ez_imp < F64(0.0):
                                retarding = 1
                            if retarding != 0 and delta > params[P_SCL_YIELD]:
                                delta = params[P_SCL_YIELD]
                        impact = F64(1.0)
                        yield_sum = delta
                        if delta > params[P_MAX_EMITTED]:
                            clamped = F64(1.0)
                seed = seed_table[SEED_STREAMS * counter[0] + SEE_STREAM]
                rng = wp.rand_init(seed, p)
                u0 = F64(wp.randf(rng))
                base = wp.floor(delta)
                n = int(base)
                if u0 < delta - base:
                    n = n + 1
                n = wp.min(n, int(params[P_MAX_EMITTED]))
                if n > 0:
                    # the n emitted electrons leave +n e W on the wall at the impact's renormalised stencil (push_kernel's arithmetic)
                    stride = nz + 1
                    gr = wp.clamp(r_new / dr, F64(0.0), F64(nr) - F64(1.0e-12))
                    gz = wp.clamp((z_new - z_min) / dz, F64(0.0), F64(nz) - F64(1.0e-12))
                    ii = int(wp.floor(gr))
                    jw = int(wp.floor(gz))
                    ss = gr - F64(ii)
                    tt = gz - F64(jw)
                    m00 = ii * stride + jw
                    m10 = m00 + stride
                    m01 = m00 + 1
                    m11 = m10 + 1
                    a00 = F64(0.0)
                    a10 = F64(0.0)
                    a01 = F64(0.0)
                    a11 = F64(0.0)
                    if plasma_node[m00] != 0:
                        a00 = (F64(1.0) - ss) * (F64(1.0) - tt)
                    if plasma_node[m10] != 0:
                        a10 = ss * (F64(1.0) - tt)
                    if plasma_node[m01] != 0:
                        a01 = (F64(1.0) - ss) * tt
                    if plasma_node[m11] != 0:
                        a11 = ss * tt
                    total = F64(0.0)
                    total += a00
                    total += a10
                    total += a01
                    total += a11
                    w_p = in_weight[p] if weighted != 0 else F64(1.0)
                    wp_wall = w_p * scale
                    if total > F64(0.0):
                        units = wp.int64(n)
                        wp.atomic_add(wall_accumulator, m00, wp.int64(wp.rint(a00 / total * wp_wall)) * units)
                        wp.atomic_add(wall_accumulator, m10, wp.int64(wp.rint(a10 / total * wp_wall)) * units)
                        wp.atomic_add(wall_accumulator, m01, wp.int64(wp.rint(a01 / total * wp_wall)) * units)
                        wp.atomic_add(wall_accumulator, m11, wp.int64(wp.rint(a11 / total * wp_wall)) * units)
                    if accumulate != 0:
                        col = wp.clamp(int((z_new - z_min) / dz), 0, nz - 1)
                        wp.atomic_add(see_columns, col, F64(n) * w_p)
        if p < flag_bound:
            count[p] = n
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(impact)), offset=STATS_SEE_IMPACTS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(yield_sum)), offset=STATS_SEE_YIELD_SUM)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(clamped)), offset=STATS_SEE_CLAMPED)

    @wp.kernel
    def see_spawn_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        count: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), e_capacity: int,
        e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64), b_r: wp.array(dtype=F64), b_z: wp.array(dtype=F64),
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, plasma_cell: wp.array(dtype=wp.int32),
        charge: F64, mass: F64, weight: F64, dt: F64, is_ion: int, params: wp.array(dtype=F64),
        seed_table: wp.array(dtype=wp.int32), counter: wp.array(dtype=wp.int32),
        out_r: wp.array(dtype=F64), out_z: wp.array(dtype=F64), out_vr: wp.array(dtype=F64), out_vt: wp.array(dtype=F64),
        out_vz: wp.array(dtype=F64), out_alive: wp.array(dtype=wp.int32),
        stats: wp.array(dtype=F64), emitted_slot: int, electron_mass_weight: F64,
        accumulate: int, see_column_energy: wp.array(dtype=F64), flag_bound: int,
        in_weight: wp.array(dtype=F64), out_weight: wp.array(dtype=F64), weighted: int,
        phi_arr: wp.array(dtype=F64), fold_map: wp.array(dtype=wp.int32),
        ec_gather: int, shape_order: int, pusher_mode: int,
    ):
        p = wp.tid()
        n = 0
        if p < flag_bound:
            n = count[p]
        emitted = F64(0.0)
        back = F64(0.0)
        ke = F64(0.0)
        pz = F64(0.0)
        if n > 0:
            state7 = see_impact_state_ex(
                p, r, z, vr, vt, vz, e_r, e_z, b_r, b_z, phi_arr, fold_map, ec_gather, shape_order, pusher_mode,
                dr, dz, z_min, nr, nz, charge, mass, dt,
            )
            r_new = state7[0]
            z_new = state7[1]
            crossing = see_wall_crossing(r[p], z[p], r_new, z_new, dr, dz, z_min, nr, nz, plasma_cell)
            r_e = crossing[0]
            z_e = crossing[1]
            code = int(crossing[2])
            p_elastic = F64(0.0)
            p_inelastic = F64(0.0)
            speed = F64(0.0)
            if is_ion == 0:
                speed2 = state7[2] * state7[2] + state7[3] * state7[3] + state7[4] * state7[4]
                speed = wp.sqrt(speed2)
                v_normal = state7[4]
                if code == NORMAL_MINUS_R or code == NORMAL_PLUS_R:
                    v_normal = state7[2]
                cos_inc = F64(1.0)
                if speed > F64(0.0):
                    cos_inc = wp.clamp(wp.abs(v_normal) / speed, F64(0.0), F64(1.0))
                theta = wp.acos(cos_inc)
                energy_ev = kinetic_energy(state7[2], state7[3], state7[4], mass * weight) / (weight * F64(1.602176634e-19))
                yields = see_yields(energy_ev, theta, params)
                if yields[0] > F64(0.0):
                    p_elastic = yields[1] / yields[0]
                    p_inelastic = yields[2] / yields[0]
            seed = seed_table[SEED_STREAMS * counter[0] + SEE_STREAM]
            rng = wp.rand_init(seed, p)
            wp.randf(rng)     # consume the count draw of the sample kernel (same stream position)
            base = slots[0] + offsets[p]
            thermal = params[P_THERMAL]
            col = wp.clamp(int((z_new - z_min) / dz), 0, nz - 1)
            for k in range(n):
                d = base + k
                u_c = F64(wp.randf(rng))
                u1 = F64(wp.randf(rng))
                u2 = F64(wp.randf(rng))
                u3 = wp.max(F64(wp.randf(rng)), F64(1.0e-30))
                u4 = wp.max(F64(wp.randf(rng)), F64(1.0e-30))
                u5 = F64(wp.randf(rng))
                v = wp.vec3d(F64(0.0), F64(0.0), F64(0.0))
                is_back = 0
                if u_c < p_elastic + p_inelastic:
                    is_back = 1
                    speed_k = speed
                    if u_c >= p_elastic:
                        speed_k = wp.sqrt(u3) * speed      # inelastic: energy uniform in (0, E)
                    cos_t = wp.sqrt(u1)
                    sin_t = wp.sqrt(wp.max(F64(1.0) - u1, F64(0.0)))
                    phi = F64(6.283185307179586) * u2
                    v = see_orient(speed_k * cos_t, speed_k * sin_t * wp.cos(phi), speed_k * sin_t * wp.sin(phi), code)
                else:
                    v_n = thermal * wp.sqrt(F64(-2.0) * wp.log(u3))
                    rad = wp.sqrt(F64(-2.0) * wp.log(u4))
                    v = see_orient(v_n, thermal * rad * wp.cos(F64(6.283185307179586) * u5), thermal * rad * wp.sin(F64(6.283185307179586) * u5), code)
                if d >= e_capacity:
                    wp.atomic_add(stats, STATS_OVERFLOW, F64(1.0))
                else:
                    w_p = in_weight[p] if weighted != 0 else F64(1.0)
                    out_r[d] = r_e
                    out_z[d] = z_e
                    out_vr[d] = v[0]
                    out_vt[d] = v[1]
                    out_vz[d] = v[2]
                    out_alive[d] = 1
                    out_weight[d] = w_p
                    em_w = electron_mass_weight * w_p
                    k_e = kinetic_energy(v[0], v[1], v[2], em_w)
                    emitted += F64(1.0)
                    back += F64(is_back)
                    ke += k_e
                    pz += em_w * v[2]
                    if accumulate != 0:
                        wp.atomic_add(see_column_energy, col, k_e)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(emitted)), offset=emitted_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(back)), offset=STATS_SEE_BACKSCATTERED)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke)), offset=STATS_SEE_KE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz)), offset=STATS_SEE_PZ)

    @wp.kernel
    def see_commit_kernel(count: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32),
                          flag_bound: int, e_capacity: int):
        total = 0
        if flag_bound > 0:
            total = offsets[flag_bound - 1] + count[flag_bound - 1]
        slots[0] = wp.min(slots[0] + total, e_capacity)

    # ------------------------------------------------------------------ stretched-mesh SEE helpers & kernels (Tier 2.2 / E2)
    @wp.func
    def see_impact_state_stretched(
        p: int, r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64), e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64), b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64), phi: wp.array(dtype=F64), fold_map: wp.array(dtype=wp.int32),
        ec_gather: int, shape_order: int, pusher_mode: int,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64), dz_cells: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int, charge: F64, mass: F64, dt: F64,
    ) -> vec7d:
        """Repeat the stretched-mesh push of slot ``p`` with exact TSC/EC/CIC gather & pusher parity."""

        rp = r[p]
        zp = z[p]
        i = wp_stretched_cell_index_1d(rp, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
        j = wp_stretched_cell_index_1d(zp, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
        s = wp_stretched_frac_1d(rp, F64(0.0), i, r_kind, r_strength, r_nodes, dr_cells)
        t = wp_stretched_frac_1d(zp, z_min, j, z_kind, z_strength, z_nodes, dz_cells)
        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1
        if shape_order == 2:
            ur = wp.clamp(
                wp_map_inverse_1d(rp, F64(0.0), r_max, r_kind, r_strength, r_anchor) * F64(nr),
                F64(0.0),
                F64(nr),
            )
            uz = wp.clamp(
                wp_map_inverse_1d(zp, z_min, z_max, z_kind, z_strength, z_anchor) * F64(nz),
                F64(0.0),
                F64(nz),
            )
            kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
            kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
            dr_off = ur - F64(kr)
            dz_off = uz - F64(kz)
            ir_t = tsc_indices_1d(kr, nr + 1, 1)
            jz_t = tsc_indices_1d(kz, nz + 1, 0)
            wr_t = tsc_weights_vec(dr_off)
            wz_t = tsc_weights_vec(dz_off)
            inv_dr_tsc = F64(1.0) / wp_stretched_tsc_spacing_1d(kr, dr_off, nr, dr_cells)
            inv_dz_tsc = F64(1.0) / wp_stretched_tsc_spacing_1d(kz, dz_off, nz, dz_cells)
            dwr_t = tsc_dweights_vec(dr_off, inv_dr_tsc)
            dwz_t = tsc_dweights_vec(dz_off, inv_dz_tsc)
            r0 = ir_t[0] * stride
            r1 = ir_t[1] * stride
            r2 = ir_t[2] * stride
            j0 = jz_t[0]
            j1 = jz_t[1]
            j2 = jz_t[2]
            tp00 = phi[fold_map[r0 + j0]]
            tp10 = phi[fold_map[r1 + j0]]
            tp20 = phi[fold_map[r2 + j0]]
            tp01 = phi[fold_map[r0 + j1]]
            tp11 = phi[fold_map[r1 + j1]]
            tp21 = phi[fold_map[r2 + j1]]
            tp02 = phi[fold_map[r0 + j2]]
            tp12 = phi[fold_map[r1 + j2]]
            tp22 = phi[fold_map[r2 + j2]]
            grad_r = (
                wz_t[0] * (dwr_t[0] * (tp00 - tp10) + dwr_t[2] * (tp20 - tp10))
                + wz_t[1] * (dwr_t[0] * (tp01 - tp11) + dwr_t[2] * (tp21 - tp11))
                + wz_t[2] * (dwr_t[0] * (tp02 - tp12) + dwr_t[2] * (tp22 - tp12))
            )
            if rp <= F64(0.0):
                grad_r = F64(0.0)
            tq0 = wr_t[0] * tp00 + wr_t[1] * tp10 + wr_t[2] * tp20
            tq1 = wr_t[0] * tp01 + wr_t[1] * tp11 + wr_t[2] * tp21
            tq2 = wr_t[0] * tp02 + wr_t[1] * tp12 + wr_t[2] * tp22
            grad_z = dwz_t[0] * (tq0 - tq1) + dwz_t[2] * (tq2 - tq1)
            ex = -grad_r
            ez = -grad_z
        elif ec_gather != 0:
            p00 = phi[n00]
            p10 = phi[n10]
            p01 = phi[n01]
            p11 = phi[n11]
            ex = -((F64(1.0) - t) * (p10 - p00) + t * (p11 - p01)) / dr_cells[i]
            ez = -((F64(1.0) - s) * (p01 - p00) + s * (p11 - p10)) / dz_cells[j]
        else:
            ex = w00 * e_r[n00] + w10 * e_r[n10] + w01 * e_r[n01] + w11 * e_r[n11]
            ez = w00 * e_z[n00] + w10 * e_z[n10] + w01 * e_z[n01] + w11 * e_z[n11]
        bx = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11]
        bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11]
        vx0 = vr[p]
        vy0 = vt[p]
        vz0 = vz[p]
        if ec_gather == 2:
            hk = charge * dt / (F64(2.0) * mass)
            br_b = hk * bx
            bz_b = hk * bz
            inv_d = F64(1.0) / (F64(1.0) + br_b * br_b + bz_b * bz_b)
            ux = vx0 + hk * ex
            uy = vy0
            uz_v = vz0 + hk * ez
            vbar_r = ((F64(1.0) + br_b * br_b) * ux + bz_b * uy + (br_b * bz_b) * uz_v) * inv_d
            vbar_t = (-bz_b * ux + uy + br_b * uz_v) * inv_d
            vbar_z = ((br_b * bz_b) * ux - br_b * uy + (F64(1.0) + bz_b * bz_b) * uz_v) * inv_d
            v_x = F64(2.0) * vbar_r - vx0
            v_y = F64(2.0) * vbar_t - vy0
            v_z = F64(2.0) * vbar_z - vz0
            x_new = rp + vbar_r * dt
            y_new = vbar_t * dt
            r_new = wp.sqrt(x_new * x_new + y_new * y_new)
            cos_a = F64(1.0)
            sin_a = F64(0.0)
            if r_new > F64(0.0):
                cos_a = x_new / r_new
                sin_a = y_new / r_new
            vr_new = v_x * cos_a + v_y * sin_a
            vt_new = -v_x * sin_a + v_y * cos_a
            vz_new = v_z
            z_new = zp + vbar_z * dt
            return vec7d(r_new, z_new, vr_new, vt_new, vz_new, ex, ez)
        if pusher_mode == 1:
            v = exact_angle_boris_wp(vx0, vy0, vz0, ex, ez, bx, bz, charge, mass, dt)
        else:
            v = relativistic_boris(vx0, vy0, vz0, ex, ez, bx, bz, charge, mass, dt)
        x_new = rp + v[0] * dt
        y_new = v[1] * dt
        r_new = wp.sqrt(x_new * x_new + y_new * y_new)
        cos_a = F64(1.0)
        sin_a = F64(0.0)
        if r_new > F64(0.0):
            cos_a = x_new / r_new
            sin_a = y_new / r_new
        vr_new = v[0] * cos_a + v[1] * sin_a
        vt_new = -v[0] * sin_a + v[1] * cos_a
        vz_new = v[2]
        z_new = zp + vz_new * dt
        return vec7d(r_new, z_new, vr_new, vt_new, vz_new, ex, ez)

    @wp.func
    def see_wall_crossing_stretched(
        r0: F64, z0: F64, r1: F64, z1: F64,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64), dz_cells: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int, plasma_cell: wp.array(dtype=wp.int32),
    ) -> wp.vec3d:
        """Emission point and inward-normal code on a stretched mesh: (r_e, z_e, code)."""

        i0 = wp_stretched_cell_index_1d(r0, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
        j0 = wp_stretched_cell_index_1d(z0, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
        r_lo_c = r_nodes[i0]
        r_hi_c = r_nodes[i0 + 1]
        dr0 = dr_cells[i0]
        z_lo_c = z_nodes[j0]
        z_hi_c = z_nodes[j0 + 1]
        dz0 = dz_cells[j0]
        inf = F64(1.0e300)
        t_r = inf
        code_r = NORMAL_MINUS_R
        i_behind = i0 + 1
        if r1 > r_hi_c:
            t_r = (r_hi_c - r0) / (r1 - r0)
        elif r1 < r_lo_c and i0 > 0:
            t_r = (r_lo_c - r0) / (r1 - r0)
            code_r = NORMAL_PLUS_R
            i_behind = i0 - 1
        t_z = inf
        code_z = NORMAL_PLUS_Z
        j_behind = j0 - 1
        if z1 >= z_hi_c:
            t_z = (z_hi_c - z0) / (z1 - z0)
            code_z = NORMAL_MINUS_Z
            j_behind = j0 + 1
        elif z1 < z_lo_c:
            t_z = (z_lo_c - z0) / (z1 - z0)
        radial_behind = 0
        if i_behind >= 0:
            if i_behind < nr:
                if plasma_cell[i_behind * nz + j0] != 0:
                    radial_behind = 1
        axial_behind = 0
        if j_behind >= 0:
            if j_behind < nz:
                if plasma_cell[i0 * nz + j_behind] != 0:
                    axial_behind = 1
        has_r = 0
        if t_r < inf:
            has_r = 1
        has_z = 0
        if t_z < inf:
            has_z = 1
        radial_first = 0
        if t_r <= t_z:
            radial_first = 1
        radial_wall = 0
        if has_r != 0:
            if radial_first != 0:
                if radial_behind == 0 or has_z == 0:
                    radial_wall = 1
            elif has_z != 0:
                if axial_behind != 0:
                    radial_wall = 1
        axial_wall = 0
        if radial_wall == 0:
            if has_z != 0:
                axial_wall = 1
        t = F64(0.0)
        if radial_wall != 0:
            t = t_r
        elif axial_wall != 0:
            t = t_z
        t = wp.clamp(t, F64(0.0), F64(1.0))
        r_e = r0 + t * (r1 - r0)
        z_e = z0 + t * (z1 - z0)
        code = code_r
        if axial_wall != 0:
            code = code_z
        r_face_out = r_hi_c - F64(FACE_NUDGE) * dr0
        r_face_in = r_lo_c + F64(FACE_NUDGE) * dr0
        z_lo = z_lo_c + F64(FACE_NUDGE) * dz0
        z_hi = z_hi_c - F64(FACE_NUDGE) * dz0
        if axial_wall != 0:
            r_e = wp.clamp(r_e, r_lo_c, r_face_out)
            if code == NORMAL_MINUS_Z:
                z_e = z_hi
            else:
                z_e = z_lo
        else:
            if code == NORMAL_PLUS_R:
                r_e = r_face_in
            else:
                r_e = r_face_out
            z_e = wp.clamp(z_e, z_lo, z_hi)
        return wp.vec3d(r_e, z_e, F64(code))

    @wp.kernel
    def see_sample_stretched_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        hit: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64), b_r: wp.array(dtype=F64), b_z: wp.array(dtype=F64),
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64), dz_cells: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int, plasma_cell: wp.array(dtype=wp.int32), plasma_node: wp.array(dtype=wp.int32),
        charge: F64, mass: F64, weight: F64, dt: F64, is_ion: int, params: wp.array(dtype=F64),
        seed_table: wp.array(dtype=wp.int32), counter: wp.array(dtype=wp.int32),
        scale: F64, wall_accumulator: wp.array(dtype=wp.int64), stats: wp.array(dtype=F64),
        accumulate: int, see_columns: wp.array(dtype=F64), flag_bound: int,
        in_weight: wp.array(dtype=F64), weighted: int,
        phi_arr: wp.array(dtype=F64), fold_map: wp.array(dtype=wp.int32),
        ec_gather: int, shape_order: int, pusher_mode: int,
    ):
        p = wp.tid()
        n = 0
        impact = F64(0.0)
        yield_sum = F64(0.0)
        clamped = F64(0.0)
        active = 0
        if p < flag_bound:
            if p < slots[slot]:
                if hit[p] != 0:
                    active = 1
        if active != 0:
            hit[p] = 0
            state7 = see_impact_state_stretched(
                p, r, z, vr, vt, vz, e_r, e_z, b_r, b_z, phi_arr, fold_map, ec_gather, shape_order, pusher_mode,
                r_nodes, z_nodes, dr_cells, dz_cells, r_max, z_min, z_max,
                r_kind, r_strength, r_anchor, z_kind, z_strength, z_anchor,
                nr, nz, charge, mass, dt,
            )
            r_new = state7[0]
            z_new = state7[1]
            if r_new < params[P_BODY_RADIUS]:
                delta = F64(0.0)
                if is_ion != 0:
                    delta = params[P_ION_YIELD]
                else:
                    crossing = see_wall_crossing_stretched(
                        r[p], z[p], r_new, z_new, r_nodes, z_nodes, dr_cells, dz_cells,
                        r_max, z_min, z_max, r_kind, r_strength, r_anchor, z_kind, z_strength, z_anchor,
                        nr, nz, plasma_cell,
                    )
                    code = int(crossing[2])
                    if params[P_INNER_RADIUS] > F64(0.0) and code == NORMAL_PLUS_Z and r_new < params[P_INNER_RADIUS]:
                        delta = F64(0.0)
                    else:
                        speed2 = state7[2] * state7[2] + state7[3] * state7[3] + state7[4] * state7[4]
                        speed = wp.sqrt(speed2)
                        v_normal = state7[4]
                        if code == NORMAL_MINUS_R or code == NORMAL_PLUS_R:
                            v_normal = state7[2]
                        cos_inc = F64(1.0)
                        if speed > F64(0.0):
                            cos_inc = wp.clamp(wp.abs(v_normal) / speed, F64(0.0), F64(1.0))
                        theta = wp.acos(cos_inc)
                        energy_ev = kinetic_energy(state7[2], state7[3], state7[4], mass * weight) / (weight * F64(1.602176634e-19))
                        yields = see_yields(energy_ev, theta, params)
                        delta = yields[0]
                        if params[P_ENFORCE_SCL] > F64(0.5):
                            ex_imp = state7[5]
                            ez_imp = state7[6]
                            retarding = 0
                            if code == NORMAL_MINUS_R and ex_imp < F64(0.0):
                                retarding = 1
                            elif code == NORMAL_PLUS_R and ex_imp > F64(0.0):
                                retarding = 1
                            elif code == NORMAL_PLUS_Z and ez_imp > F64(0.0):
                                retarding = 1
                            elif code == NORMAL_MINUS_Z and ez_imp < F64(0.0):
                                retarding = 1
                            if retarding != 0 and delta > params[P_SCL_YIELD]:
                                delta = params[P_SCL_YIELD]
                        impact = F64(1.0)
                        yield_sum = delta
                        if delta > params[P_MAX_EMITTED]:
                            clamped = F64(1.0)
                seed = seed_table[SEED_STREAMS * counter[0] + SEE_STREAM]
                rng = wp.rand_init(seed, p)
                u0 = F64(wp.randf(rng))
                base = wp.floor(delta)
                n = int(base)
                if u0 < delta - base:
                    n = n + 1
                n = wp.min(n, int(params[P_MAX_EMITTED]))
                if n > 0:
                    stride = nz + 1
                    rc = wp.clamp(r_new, F64(0.0), r_max)
                    zc = wp.clamp(z_new, z_min, z_max)
                    ii = wp_stretched_cell_index_1d(rc, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                    jw = wp_stretched_cell_index_1d(zc, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                    ss = wp.clamp((rc - r_nodes[ii]) / dr_cells[ii], F64(0.0), F64(1.0))
                    tt = wp.clamp((zc - z_nodes[jw]) / dz_cells[jw], F64(0.0), F64(1.0))
                    m00 = ii * stride + jw
                    m10 = m00 + stride
                    m01 = m00 + 1
                    m11 = m10 + 1
                    a00 = F64(0.0)
                    a10 = F64(0.0)
                    a01 = F64(0.0)
                    a11 = F64(0.0)
                    if plasma_node[m00] != 0:
                        a00 = (F64(1.0) - ss) * (F64(1.0) - tt)
                    if plasma_node[m10] != 0:
                        a10 = ss * (F64(1.0) - tt)
                    if plasma_node[m01] != 0:
                        a01 = (F64(1.0) - ss) * tt
                    if plasma_node[m11] != 0:
                        a11 = ss * tt
                    total = a00 + a10 + a01 + a11
                    w_p = in_weight[p] if weighted != 0 else F64(1.0)
                    wp_wall = w_p * scale
                    if total > F64(0.0):
                        units = wp.int64(n)
                        wp.atomic_add(wall_accumulator, m00, wp.int64(wp.rint(a00 / total * wp_wall)) * units)
                        wp.atomic_add(wall_accumulator, m10, wp.int64(wp.rint(a10 / total * wp_wall)) * units)
                        wp.atomic_add(wall_accumulator, m01, wp.int64(wp.rint(a01 / total * wp_wall)) * units)
                        wp.atomic_add(wall_accumulator, m11, wp.int64(wp.rint(a11 / total * wp_wall)) * units)
                    if accumulate != 0:
                        wp.atomic_add(see_columns, jw, F64(n) * w_p)
        if p < flag_bound:
            count[p] = n
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(impact)), offset=STATS_SEE_IMPACTS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(yield_sum)), offset=STATS_SEE_YIELD_SUM)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(clamped)), offset=STATS_SEE_CLAMPED)

    @wp.kernel
    def see_spawn_stretched_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        count: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), e_capacity: int,
        e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64), b_r: wp.array(dtype=F64), b_z: wp.array(dtype=F64),
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64), dz_cells: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int, plasma_cell: wp.array(dtype=wp.int32),
        charge: F64, mass: F64, weight: F64, dt: F64, is_ion: int, params: wp.array(dtype=F64),
        seed_table: wp.array(dtype=wp.int32), counter: wp.array(dtype=wp.int32),
        out_r: wp.array(dtype=F64), out_z: wp.array(dtype=F64), out_vr: wp.array(dtype=F64), out_vt: wp.array(dtype=F64),
        out_vz: wp.array(dtype=F64), out_alive: wp.array(dtype=wp.int32),
        stats: wp.array(dtype=F64), emitted_slot: int, electron_mass_weight: F64,
        accumulate: int, see_column_energy: wp.array(dtype=F64), flag_bound: int,
        in_weight: wp.array(dtype=F64), out_weight: wp.array(dtype=F64), weighted: int,
        phi_arr: wp.array(dtype=F64), fold_map: wp.array(dtype=wp.int32),
        ec_gather: int, shape_order: int, pusher_mode: int,
    ):
        p = wp.tid()
        n = 0
        if p < flag_bound:
            n = count[p]
        emitted = F64(0.0)
        back = F64(0.0)
        ke = F64(0.0)
        pz = F64(0.0)
        if n > 0:
            state7 = see_impact_state_stretched(
                p, r, z, vr, vt, vz, e_r, e_z, b_r, b_z, phi_arr, fold_map, ec_gather, shape_order, pusher_mode,
                r_nodes, z_nodes, dr_cells, dz_cells, r_max, z_min, z_max,
                r_kind, r_strength, r_anchor, z_kind, z_strength, z_anchor,
                nr, nz, charge, mass, dt,
            )
            r_new = state7[0]
            z_new = state7[1]
            crossing = see_wall_crossing_stretched(
                r[p], z[p], r_new, z_new, r_nodes, z_nodes, dr_cells, dz_cells,
                r_max, z_min, z_max, r_kind, r_strength, r_anchor, z_kind, z_strength, z_anchor,
                nr, nz, plasma_cell,
            )
            r_e = crossing[0]
            z_e = crossing[1]
            code = int(crossing[2])
            p_elastic = F64(0.0)
            p_inelastic = F64(0.0)
            speed = F64(0.0)
            if is_ion == 0:
                speed2 = state7[2] * state7[2] + state7[3] * state7[3] + state7[4] * state7[4]
                speed = wp.sqrt(speed2)
                v_normal = state7[4]
                if code == NORMAL_MINUS_R or code == NORMAL_PLUS_R:
                    v_normal = state7[2]
                cos_inc = F64(1.0)
                if speed > F64(0.0):
                    cos_inc = wp.clamp(wp.abs(v_normal) / speed, F64(0.0), F64(1.0))
                theta = wp.acos(cos_inc)
                energy_ev = kinetic_energy(state7[2], state7[3], state7[4], mass * weight) / (weight * F64(1.602176634e-19))
                yields = see_yields(energy_ev, theta, params)
                if yields[0] > F64(0.0):
                    p_elastic = yields[1] / yields[0]
                    p_inelastic = yields[2] / yields[0]
            seed = seed_table[SEED_STREAMS * counter[0] + SEE_STREAM]
            rng = wp.rand_init(seed, p)
            wp.randf(rng)
            base = slots[0] + offsets[p]
            thermal = params[P_THERMAL]
            zc = wp.clamp(z_new, z_min, z_max)
            col = wp_stretched_cell_index_1d(zc, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
            for k in range(n):
                d = base + k
                u_c = F64(wp.randf(rng))
                u1 = F64(wp.randf(rng))
                u2 = F64(wp.randf(rng))
                u3 = wp.max(F64(wp.randf(rng)), F64(1.0e-30))
                u4 = wp.max(F64(wp.randf(rng)), F64(1.0e-30))
                u5 = F64(wp.randf(rng))
                v = wp.vec3d(F64(0.0), F64(0.0), F64(0.0))
                is_back = 0
                if u_c < p_elastic + p_inelastic:
                    is_back = 1
                    speed_k = speed
                    if u_c >= p_elastic:
                        speed_k = wp.sqrt(u3) * speed
                    cos_t = wp.sqrt(u1)
                    sin_t = wp.sqrt(wp.max(F64(1.0) - u1, F64(0.0)))
                    phi = F64(6.283185307179586) * u2
                    v = see_orient(speed_k * cos_t, speed_k * sin_t * wp.cos(phi), speed_k * sin_t * wp.sin(phi), code)
                else:
                    v_n = thermal * wp.sqrt(F64(-2.0) * wp.log(u3))
                    rad = wp.sqrt(F64(-2.0) * wp.log(u4))
                    v = see_orient(v_n, thermal * rad * wp.cos(F64(6.283185307179586) * u5), thermal * rad * wp.sin(F64(6.283185307179586) * u5), code)
                if d >= e_capacity:
                    wp.atomic_add(stats, STATS_OVERFLOW, F64(1.0))
                else:
                    w_p = in_weight[p] if weighted != 0 else F64(1.0)
                    out_r[d] = r_e
                    out_z[d] = z_e
                    out_vr[d] = v[0]
                    out_vt[d] = v[1]
                    out_vz[d] = v[2]
                    out_alive[d] = 1
                    out_weight[d] = w_p
                    em_w = electron_mass_weight * w_p
                    k_e = kinetic_energy(v[0], v[1], v[2], em_w)
                    emitted += F64(1.0)
                    back += F64(is_back)
                    ke += k_e
                    pz += em_w * v[2]
                    if accumulate != 0:
                        wp.atomic_add(see_column_energy, col, k_e)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(emitted)), offset=emitted_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(back)), offset=STATS_SEE_BACKSCATTERED)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke)), offset=STATS_SEE_KE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz)), offset=STATS_SEE_PZ)

    def launch_see_stage(backend: Any, species: Any, slot: int, dim: int, *, is_ion: bool, accumulate: bool, species_dt: float) -> None:
        """Issue the three SEE launches (+ scan) of one species' wall impacts onto the backend's electron arrays."""

        config = backend.config
        grid = backend.masks.grid
        geometry = grid.geometry
        dev = backend.device
        electrons = backend.species["e"]
        hit = backend.see_hit_i if is_ion else backend.see_hit_e
        sp = backend.ion if is_ion else backend.electron
        emitted_slot = STATS_SEE_ION_EMITTED if is_ion else STATS_SEE_EMITTED
        if dim == 0:
            return
        ec_g = 2 if ((not is_ion) and getattr(backend, "exact_ecsim_active", False)) else (1 if getattr(backend, "ec_gather_active", False) else 0)
        shape_ord = int(getattr(backend, "shape_order", 1))
        pusher_m = int(getattr(backend, "pusher_mode_int", 0))
        if getattr(backend, "stretched_active", False):
            sm = backend._stretched_mesh
            wp.launch(
                see_sample_stretched_kernel, dim=padded_dim(dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                inputs=[species.r, species.z, species.vr, species.vt, species.vz, hit, backend.see_count, backend.slots, slot,
                        backend.e_r, backend.e_z, backend.b_r, backend.b_z,
                        sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
                        sm.r_max, sm.z_min, sm.z_max,
                        sm.r_kind, sm.r_strength, sm.r_anchor,
                        sm.z_kind, sm.z_strength, sm.z_anchor,
                        backend.nr, backend.nz,
                        backend.plasma_cell, backend.plasma_node, sp.charge_c, sp.mass_kg, sp.macro_weight, species_dt, 1 if is_ion else 0,
                        backend.see_params, backend.seed_table, backend.step_counter, FIXED_POINT_SCALE, backend.acc_wall, backend.stats,
                        1 if accumulate else 0, backend.d_see_e, dim,
                        species.weight_mult, 1 if getattr(backend, "weighted_particles", False) else 0,
                        backend.phi, backend.tsc_fold_map, ec_g, shape_ord, pusher_m],
                device=dev,
            )
            wp.utils.array_scan(backend.see_count[:dim], backend.see_offsets[:dim], inclusive=False)
            wp.launch(
                see_spawn_stretched_kernel, dim=padded_dim(dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                inputs=[species.r, species.z, species.vr, species.vt, species.vz, backend.see_count, backend.see_offsets, backend.slots,
                        electrons.capacity, backend.e_r, backend.e_z, backend.b_r, backend.b_z,
                        sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
                        sm.r_max, sm.z_min, sm.z_max,
                        sm.r_kind, sm.r_strength, sm.r_anchor,
                        sm.z_kind, sm.z_strength, sm.z_anchor,
                        backend.nr, backend.nz, backend.plasma_cell, sp.charge_c, sp.mass_kg, sp.macro_weight, species_dt, 1 if is_ion else 0,
                        backend.see_params, backend.seed_table, backend.step_counter,
                        electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags,
                        backend.stats, emitted_slot, ELECTRON_MASS_KG * config.macro_weight, 1 if accumulate else 0, backend.d_see_energy, dim,
                        species.weight_mult, electrons.weight_mult, 1 if getattr(backend, "weighted_particles", False) else 0,
                        backend.phi, backend.tsc_fold_map, ec_g, shape_ord, pusher_m],
                device=dev,
            )
            wp.launch(see_commit_kernel, dim=1, inputs=[backend.see_count, backend.see_offsets, backend.slots, dim, electrons.capacity], device=dev)
            return
        wp.launch(
            see_sample_kernel, dim=padded_dim(dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
            inputs=[species.r, species.z, species.vr, species.vt, species.vz, hit, backend.see_count, backend.slots, slot,
                    backend.e_r, backend.e_z, backend.b_r, backend.b_z, grid.dr_m, grid.dz_m, geometry.z_min_m, backend.nr, backend.nz,
                    backend.plasma_cell, backend.plasma_node, sp.charge_c, sp.mass_kg, sp.macro_weight, species_dt, 1 if is_ion else 0,
                    backend.see_params, backend.seed_table, backend.step_counter, FIXED_POINT_SCALE, backend.acc_wall, backend.stats,
                    1 if accumulate else 0, backend.d_see_e, dim,
                    species.weight_mult, 1 if getattr(backend, "weighted_particles", False) else 0,
                    backend.phi, backend.tsc_fold_map, ec_g, shape_ord, pusher_m],
            device=dev,
        )
        wp.utils.array_scan(backend.see_count[:dim], backend.see_offsets[:dim], inclusive=False)
        wp.launch(
            see_spawn_kernel, dim=padded_dim(dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
            inputs=[species.r, species.z, species.vr, species.vt, species.vz, backend.see_count, backend.see_offsets, backend.slots,
                    electrons.capacity, backend.e_r, backend.e_z, backend.b_r, backend.b_z, grid.dr_m, grid.dz_m, geometry.z_min_m,
                    backend.nr, backend.nz, backend.plasma_cell, sp.charge_c, sp.mass_kg, sp.macro_weight, species_dt, 1 if is_ion else 0,
                    backend.see_params, backend.seed_table, backend.step_counter,
                    electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags,
                    backend.stats, emitted_slot, ELECTRON_MASS_KG * config.macro_weight, 1 if accumulate else 0, backend.d_see_energy, dim,
                    species.weight_mult, electrons.weight_mult, 1 if getattr(backend, "weighted_particles", False) else 0,
                    backend.phi, backend.tsc_fold_map, ec_g, shape_ord, pusher_m],
            device=dev,
        )
        wp.launch(see_commit_kernel, dim=1, inputs=[backend.see_count, backend.see_offsets, backend.slots, dim, electrons.capacity], device=dev)

    @wp.func
    def _sputter_volume_m3_stretched_wp(
        energy_ev: F64,
        cos_theta: F64,
        params: wp.array(dtype=F64),
    ) -> F64:
        e_th = params[0]
        if energy_ev <= e_th:
            return F64(0.0)
        c = wp.min(cos_theta, F64(1.0))
        if c <= F64(0.008726535498373935):
            return F64(0.0)
        mult = params[8]
        if mult <= F64(0.0):
            return F64(0.0)
        u = e_th / energy_ev
        one_minus_u = F64(1.0) - u
        y0 = (
            params[1]
            * (F64(1.0) - wp.pow(u, F64(0.6666666666666666)))
            * one_minus_u
            * one_minus_u
            * wp.pow(energy_ev / params[2], params[3])
            / (F64(1.0) + wp.pow(energy_ev / params[4], params[5]))
        )
        inv_c = F64(1.0) / c
        f_ang = wp.pow(c, -params[6]) * wp.exp(-params[7] * (inv_c - F64(1.0)))
        return mult * y0 * f_ang

    @wp.kernel
    def sputter_wall_impacts_stretched_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        wall_hit: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64),
        dz_cells: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        nr: int,
        nz: int,
        plasma_cell: wp.array(dtype=wp.int32),
        charge: F64,
        ion_mass: F64,
        base_weight: F64,
        dt: F64,
        params: wp.array(dtype=F64),
        body_dielectric_radius_m: F64,
        eroded_vol_col: wp.array(dtype=F64),
        sputter_impacts_col: wp.array(dtype=F64),
        flag_bound: int,
        charge_state: wp.array(dtype=wp.int32),
        has_charge_state: int,
        weight_mult: wp.array(dtype=F64),
        weighted: int,
        phi_arr: wp.array(dtype=F64),
        fold_map: wp.array(dtype=wp.int32),
        ec_gather: int,
        shape_order: int,
        pusher_mode: int,
        clear_flag: int,
    ):
        """Stretched-mesh ceramic wall sputtering erosion tally on flagged ion wall impacts."""

        p = wp.tid()
        active = 0
        if p < flag_bound:
            if p < slots[slot]:
                if wall_hit[p] != 0:
                    active = 1
        if active != 0:
            if clear_flag != 0:
                wall_hit[p] = 0
            q_int = 1
            if has_charge_state != 0:
                q_int = wp.max(charge_state[p], 1)
            q_eff = charge * F64(q_int)
            state7 = see_impact_state_stretched(
                p, r, z, vr, vt, vz, e_r, e_z, b_r, b_z, phi_arr, fold_map,
                ec_gather, shape_order, pusher_mode,
                r_nodes, z_nodes, dr_cells, dz_cells, r_max, z_min, z_max,
                r_kind, r_strength, r_anchor, z_kind, z_strength, z_anchor,
                nr, nz, q_eff, ion_mass, dt,
            )
            r_new = state7[0]
            z_new = state7[1]
            if r_new < body_dielectric_radius_m:
                crossing = see_wall_crossing_stretched(
                    r[p], z[p], r_new, z_new, r_nodes, z_nodes, dr_cells, dz_cells,
                    r_max, z_min, z_max, r_kind, r_strength, r_anchor, z_kind, z_strength, z_anchor,
                    nr, nz, plasma_cell,
                )
                hit_code = int(crossing[2])
                count_wall = 0
                if hit_code == NORMAL_MINUS_R or hit_code == NORMAL_PLUS_R:
                    count_wall = 1
                elif params[9] > F64(0.5):
                    if hit_code == NORMAL_PLUS_Z or hit_code == NORMAL_MINUS_Z:
                        count_wall = 1
                if count_wall != 0:
                    vr_new = state7[2]
                    vt_new = state7[3]
                    vz_new = state7[4]
                    speed2 = vr_new * vr_new + vt_new * vt_new + vz_new * vz_new
                    speed = wp.sqrt(speed2)
                    v_normal = vz_new
                    if hit_code == NORMAL_MINUS_R or hit_code == NORMAL_PLUS_R:
                        v_normal = vr_new
                    cos_theta = F64(1.0)
                    if speed > F64(0.0):
                        cos_theta = wp.clamp(wp.abs(v_normal) / speed, F64(0.0), F64(1.0))
                    energy_ev = kinetic_energy(vr_new, vt_new, vz_new, ion_mass) / F64(EV_J)
                    vol_m3 = _sputter_volume_m3_stretched_wp(energy_ev, cos_theta, params)
                    w_mult = weight_mult[p] if weighted != 0 else F64(1.0)
                    zc = wp.clamp(z_new, z_min, z_max)
                    col = wp_stretched_cell_index_1d(zc, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                    if vol_m3 > F64(0.0):
                        wp.atomic_add(eroded_vol_col, col, base_weight * w_mult * vol_m3)
                    wp.atomic_add(sputter_impacts_col, col, w_mult)


__all__ = [
    "P_SIZE",
    "SEE_STREAM",
    "launch_see_stage",
    "see_params_array",
]
