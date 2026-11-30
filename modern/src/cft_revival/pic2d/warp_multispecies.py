"""GPU (NVIDIA Warp) self-consistent multi-species Xe+ / Xe2+ / Xe3+ ionization stage.

Implements both electron-impact production channels directly inside the CUDA PIC-MCC
cycle (graph-capturable, fixed-shape, zero host syncs per step):

1. **Direct multi-ionization** (``e + Xe -> Xe2+ + 3e`` via Rejoub et al. 2002 from
   :class:`XenonDoubleIonCrossSections`, and optional ``e + Xe -> Xe3+ + 4e`` via
   Rejoub et al. 2002): spawns ``q`` secondary electrons and 1 thermal ``Xe^{q+}`` ion
   with ``charge_state = q``, depositing ``+q * W`` into the ion charge accumulator.
2. **Stepwise ion promotion** (``e + Xe+ -> Xe2+ + 2e`` via Achenbach/Bell/Syage, and
   optional ``e + Xe2+ -> Xe3+ + 2e`` via NIST/Lotz): estimates per-cell ``(n_e, T_e)``
   from the live GPU electron population on each ion sub-step, promotes alive ions
   ``q -> q + 1`` in place, deposits ``+1 * W`` delta charge into the ion accumulator,
   and spawns 1 electron at the ion's position so exact charge neutrality is preserved.
"""

from __future__ import annotations

from math import pi, sqrt
from typing import Any

import numpy as np

from .kernels import FIXED_POINT_SCALE
from .models import (
    ELECTRON_MASS_KG,
    EV_J,
    XENON_MASS_KG,
)
from .xe2_physics import (
    XE3_DIRECT_THRESHOLD_EV,
    XE3_STEPWISE_THRESHOLD_EV,
    Xe2PlusConfig,
    XenonDoubleIonCrossSections,
    maxwellian_rate_coefficient_m3_per_s,
    xe3_direct_cross_section_m2,
    xe3_stepwise_cross_section_m2,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

MI_DIRECT_XE2 = 0
MI_DIRECT_XE3 = 1
MI_STEPWISE_XE2 = 2
MI_STEPWISE_XE3 = 3
MI_E_BORN = 4
MI_I_BORN = 5
MI_INELASTIC_EV = 6
MI_KE_BORN = 7
MI_PZ_BORN = 8
MI_PZ_COLL = 9
MI_OVERFLOW = 10
MI_STATS_SIZE = 11

MI_LEDGER_KEYS = (
    "direct_xe2_ionizations",
    "direct_xe3_ionizations",
    "stepwise_xe2_ionizations",
    "stepwise_xe3_ionizations",
)

TE_LUT_POINTS = 301
TE_LUT_MAX_EV = 150.0
TE_LUT_STEP_EV = TE_LUT_MAX_EV / (TE_LUT_POINTS - 1)


if wp is not None:
    F64 = wp.float64

    @wp.func
    def mi_sigma_lookup(table: wp.array(dtype=F64), points: int, step_ev: F64, max_ev: F64, energy: F64, row: int) -> F64:
        e = wp.clamp(energy, F64(0.0), max_ev)
        pos = e / step_ev
        idx = wp.min(int(wp.floor(pos)), points - 2)
        frac = pos - F64(idx)
        lo = table[row * points + idx]
        hi = table[row * points + idx + 1]
        return lo + frac * (hi - lo)

    @wp.func
    def mi_te_lookup(lut: wp.array(dtype=F64), points: int, step_ev: F64, max_ev: F64, te_ev: F64) -> F64:
        t = wp.clamp(te_ev, F64(0.0), max_ev)
        pos = t / step_ev
        idx = wp.min(int(wp.floor(pos)), points - 2)
        frac = pos - F64(idx)
        return lut[idx] + frac * (lut[idx + 1] - lut[idx])

    @wp.func
    def mi_isotropic(speed: F64, u1: F64, u2: F64) -> wp.vec3d:
        cos_t = F64(1.0) - F64(2.0) * u1
        sin_t = wp.sqrt(wp.max(F64(0.0), F64(1.0) - cos_t * cos_t))
        phi = F64(6.283185307179586) * u2
        return wp.vec3d(speed * sin_t * wp.cos(phi), speed * sin_t * wp.sin(phi), speed * cos_t)

    @wp.kernel
    def direct_multi_ion_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32),
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_col: int, counter: wp.array(dtype=wp.int32),
        probability: F64, nu_max: F64, neutral_density_ctrl: wp.array(dtype=F64),
        table: wp.array(dtype=F64), points: int, step_ev: F64, max_ev: F64,
        include_d2: int, include_d3: int, th_d2: F64, th_d3: F64,
        ion_thermal: F64,
        has_plume: int, shape_cell: wp.array(dtype=F64),
        spatial: int, density_cell: wp.array(dtype=F64),
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        e_mass_weight: F64, i_mass_weight: F64,
        e_births: wp.array(dtype=wp.int32), i_births: wp.array(dtype=wp.int32),
        sec1_vr: wp.array(dtype=F64), sec1_vt: wp.array(dtype=F64), sec1_vz: wp.array(dtype=F64),
        sec2_vr: wp.array(dtype=F64), sec2_vt: wp.array(dtype=F64), sec2_vz: wp.array(dtype=F64),
        sec3_vr: wp.array(dtype=F64), sec3_vt: wp.array(dtype=F64), sec3_vz: wp.array(dtype=F64),
        ion_vr: wp.array(dtype=F64), ion_vt: wp.array(dtype=F64), ion_vz: wp.array(dtype=F64),
        mi_stats: wp.array(dtype=F64), flag_bound: int,
    ):
        p = wp.tid()
        if p < flag_bound:
            e_births[p] = 0
            i_births[p] = 0
        if p >= slots[0] or p >= flag_bound or alive[p] == 0 or nu_max <= F64(0.0):
            return
        seed = seed_table[seed_streams * counter[0] + stream_col]
        state = wp.rand_init(seed, p)
        u0 = F64(wp.randf(state))
        if u0 >= probability:
            return
        vx = vr[p]
        vy = vt[p]
        vzp = vz[p]
        speed2 = vx * vx + vy * vy + vzp * vzp
        speed = wp.sqrt(speed2)
        m_e = F64(9.1093837139e-31)
        ev = F64(1.602176634e-19)
        energy = F64(0.5) * m_e * speed2 / ev
        if energy < th_d2:
            return
        density = neutral_density_ctrl[0]
        if has_plume != 0 or spatial != 0:
            ci = wp.clamp(int(wp.floor(r[p] / dr)), 0, nr - 1)
            cj = wp.clamp(int(wp.floor((z[p] - z_min) / dz)), 0, nz - 1)
            cell = ci * nz + cj
            if spatial != 0:
                density = density_cell[cell]
            else:
                density = density * shape_cell[cell]
        nu2 = F64(0.0)
        if include_d2 != 0 and energy >= th_d2:
            nu2 = density * mi_sigma_lookup(table, points, step_ev, max_ev, energy, 0) * speed
        nu3 = F64(0.0)
        if include_d3 != 0 and energy >= th_d3:
            nu3 = density * mi_sigma_lookup(table, points, step_ev, max_ev, energy, 1) * speed
        sel = F64(wp.randf(state)) * nu_max
        q_born = 0
        th = F64(0.0)
        if sel < nu2:
            q_born = 2
            th = th_d2
        elif sel < nu2 + nu3:
            q_born = 3
            th = th_d3
        else:
            return

        avail = wp.max(energy - th, F64(0.0))
        # Partition remaining kinetic energy across primary + q_born secondary electrons (conserves total energy)
        e_rem = avail
        e_s1 = F64(wp.randf(state)) * e_rem * F64(0.5)
        e_rem = wp.max(e_rem - e_s1, F64(0.0))
        e_s2 = F64(wp.randf(state)) * e_rem * F64(0.5)
        e_rem = wp.max(e_rem - e_s2, F64(0.0))
        e_s3 = F64(0.0)
        if q_born == 3:
            e_s3 = F64(wp.randf(state)) * e_rem * F64(0.5)
            e_rem = wp.max(e_rem - e_s3, F64(0.0))
        e_prim = e_rem

        vp = mi_isotropic(wp.sqrt(F64(2.0) * e_prim * ev / m_e), F64(wp.randf(state)), F64(wp.randf(state)))
        vr[p] = vp[0]
        vt[p] = vp[1]
        vz[p] = vp[2]

        v1 = mi_isotropic(wp.sqrt(F64(2.0) * e_s1 * ev / m_e), F64(wp.randf(state)), F64(wp.randf(state)))
        sec1_vr[p] = v1[0]
        sec1_vt[p] = v1[1]
        sec1_vz[p] = v1[2]

        v2 = mi_isotropic(wp.sqrt(F64(2.0) * e_s2 * ev / m_e), F64(wp.randf(state)), F64(wp.randf(state)))
        sec2_vr[p] = v2[0]
        sec2_vt[p] = v2[1]
        sec2_vz[p] = v2[2]

        pz_sec = v1[2] + v2[2]
        if q_born == 3:
            v3 = mi_isotropic(wp.sqrt(F64(2.0) * e_s3 * ev / m_e), F64(wp.randf(state)), F64(wp.randf(state)))
            sec3_vr[p] = v3[0]
            sec3_vt[p] = v3[1]
            sec3_vz[p] = v3[2]
            pz_sec = pz_sec + v3[2]

        # Thermal born xenon ion (Box-Muller)
        u7 = wp.max(F64(wp.randf(state)), F64(1.0e-30))
        u8 = F64(wp.randf(state))
        u9 = wp.max(F64(wp.randf(state)), F64(1.0e-30))
        u10 = F64(wp.randf(state))
        rad1 = wp.sqrt(F64(-2.0) * wp.log(u7))
        rad2 = wp.sqrt(F64(-2.0) * wp.log(u9))
        ivr = ion_thermal * rad1 * wp.cos(F64(6.283185307179586) * u8)
        ivt = ion_thermal * rad1 * wp.sin(F64(6.283185307179586) * u8)
        ivz = ion_thermal * rad2 * wp.cos(F64(6.283185307179586) * u10)
        ion_vr[p] = ivr
        ion_vt[p] = ivt
        ion_vz[p] = ivz

        e_births[p] = q_born
        i_births[p] = 1

        if q_born == 2:
            wp.atomic_add(mi_stats, MI_DIRECT_XE2, F64(1.0))
        else:
            wp.atomic_add(mi_stats, MI_DIRECT_XE3, F64(1.0))
        wp.atomic_add(mi_stats, MI_E_BORN, F64(q_born))
        wp.atomic_add(mi_stats, MI_I_BORN, F64(1.0))
        wp.atomic_add(mi_stats, MI_INELASTIC_EV, th)
        ke_ion = F64(0.5) * i_mass_weight * (ivr * ivr + ivt * ivt + ivz * ivz)
        wp.atomic_add(mi_stats, MI_KE_BORN, ke_ion)
        wp.atomic_add(mi_stats, MI_PZ_BORN, i_mass_weight * ivz + e_mass_weight * pz_sec)
        wp.atomic_add(mi_stats, MI_PZ_COLL, e_mass_weight * (vp[2] - vzp))

    @wp.kernel
    def direct_multi_spawn_kernel(
        e_births: wp.array(dtype=wp.int32), i_births: wp.array(dtype=wp.int32),
        e_offsets: wp.array(dtype=wp.int32), i_offsets: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), e_capacity: int, i_capacity: int,
        e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64),
        e_vr: wp.array(dtype=F64), e_vt: wp.array(dtype=F64), e_vz: wp.array(dtype=F64),
        e_alive: wp.array(dtype=wp.int32), e_charge: wp.array(dtype=wp.int32),
        i_r: wp.array(dtype=F64), i_z: wp.array(dtype=F64),
        i_vr: wp.array(dtype=F64), i_vt: wp.array(dtype=F64), i_vz: wp.array(dtype=F64),
        i_alive: wp.array(dtype=wp.int32), i_charge: wp.array(dtype=wp.int32),
        sec1_vr: wp.array(dtype=F64), sec1_vt: wp.array(dtype=F64), sec1_vz: wp.array(dtype=F64),
        sec2_vr: wp.array(dtype=F64), sec2_vt: wp.array(dtype=F64), sec2_vz: wp.array(dtype=F64),
        sec3_vr: wp.array(dtype=F64), sec3_vt: wp.array(dtype=F64), sec3_vz: wp.array(dtype=F64),
        ion_vr: wp.array(dtype=F64), ion_vt: wp.array(dtype=F64), ion_vz: wp.array(dtype=F64),
        mi_stats: wp.array(dtype=F64), flag_bound: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, scale: F64,
        ion_accumulator: wp.array(dtype=wp.int64), accumulate: int, ionization_map: wp.array(dtype=F64),
        e_weight: wp.array(dtype=F64), i_weight: wp.array(dtype=F64), weighted: int,
    ):
        p = wp.tid()
        n = wp.min(slots[0], flag_bound)
        if p >= n or i_births[p] == 0:
            return
        qb = e_births[p]
        de0 = slots[0] + e_offsets[p]
        di = slots[1] + i_offsets[p]
        if de0 + qb > e_capacity or di >= i_capacity:
            wp.atomic_add(mi_stats, MI_OVERFLOW, F64(1.0))
            return
        rp = e_r[p]
        zp = e_z[p]
        w_p = e_weight[p] if weighted != 0 else F64(1.0)
        # Secondary electron #1
        e_r[de0] = rp
        e_z[de0] = zp
        e_vr[de0] = sec1_vr[p]
        e_vt[de0] = sec1_vt[p]
        e_vz[de0] = sec1_vz[p]
        e_alive[de0] = 1
        e_charge[de0] = 1
        e_weight[de0] = w_p
        # Secondary electron #2
        e_r[de0 + 1] = rp
        e_z[de0 + 1] = zp
        e_vr[de0 + 1] = sec2_vr[p]
        e_vt[de0 + 1] = sec2_vt[p]
        e_vz[de0 + 1] = sec2_vz[p]
        e_alive[de0 + 1] = 1
        e_charge[de0 + 1] = 1
        e_weight[de0 + 1] = w_p
        # Optional secondary electron #3 (Xe3+)
        if qb >= 3:
            e_r[de0 + 2] = rp
            e_z[de0 + 2] = zp
            e_vr[de0 + 2] = sec3_vr[p]
            e_vt[de0 + 2] = sec3_vt[p]
            e_vz[de0 + 2] = sec3_vz[p]
            e_alive[de0 + 2] = 1
            e_charge[de0 + 2] = 1
            e_weight[de0 + 2] = w_p
        # Born multiply-charged ion (charge_state = qb)
        i_r[di] = rp
        i_z[di] = zp
        i_vr[di] = ion_vr[p]
        i_vt[di] = ion_vt[p]
        i_vz[di] = ion_vz[p]
        i_alive[di] = 1
        i_charge[di] = qb
        i_weight[di] = w_p
        # Deposit +qb * w_p * W into frozen ion charge accumulator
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
        base = i * stride + j
        qm = wp.int64(qb)
        wp_scale = w_p * scale
        wp.atomic_add(ion_accumulator, base, wp.int64(wp.rint(w00 * wp_scale)) * qm)
        wp.atomic_add(ion_accumulator, base + stride, wp.int64(wp.rint(w10 * wp_scale)) * qm)
        wp.atomic_add(ion_accumulator, base + 1, wp.int64(wp.rint(w01 * wp_scale)) * qm)
        wp.atomic_add(ion_accumulator, base + stride + 1, wp.int64(wp.rint(w11 * wp_scale)) * qm)
        if accumulate != 0:
            wp.atomic_add(ionization_map, base, w00 * w_p)
            wp.atomic_add(ionization_map, base + stride, w10 * w_p)
            wp.atomic_add(ionization_map, base + 1, w01 * w_p)
            wp.atomic_add(ionization_map, base + stride + 1, w11 * w_p)

    @wp.kernel
    def direct_multi_commit_kernel(
        e_births: wp.array(dtype=wp.int32), i_births: wp.array(dtype=wp.int32),
        e_offsets: wp.array(dtype=wp.int32), i_offsets: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), e_capacity: int, i_capacity: int, flag_bound: int,
    ):
        n = wp.min(slots[0], flag_bound)
        tot_e = 0
        tot_i = 0
        if n > 0:
            tot_e = e_offsets[n - 1] + e_births[n - 1]
            tot_i = i_offsets[n - 1] + i_births[n - 1]
        slots[0] = wp.min(slots[0] + tot_e, e_capacity)
        slots[1] = wp.min(slots[1] + tot_i, i_capacity)

    # -------------------------------------------------------- Stepwise ion promotion
    @wp.kernel
    def cell_electron_te_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32),
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        cell_cnt: wp.array(dtype=F64), cell_ke_ev: wp.array(dtype=F64),
        e_weight: wp.array(dtype=F64), weighted: int,
    ):
        p = wp.tid()
        if p >= slots[0] or alive[p] == 0:
            return
        ci = wp.clamp(int(wp.floor(r[p] / dr)), 0, nr - 1)
        cj = wp.clamp(int(wp.floor((z[p] - z_min) / dz)), 0, nz - 1)
        cell = ci * nz + cj
        v2 = vr[p] * vr[p] + vt[p] * vt[p] + vz[p] * vz[p]
        ke_ev = F64(0.5) * F64(9.1093837139e-31) * v2 / F64(1.602176634e-19)
        w_p = e_weight[p] if weighted != 0 else F64(1.0)
        wp.atomic_add(cell_cnt, cell, w_p)
        wp.atomic_add(cell_ke_ev, cell, w_p * ke_ev)

    @wp.kernel
    def stepwise_promote_kernel(
        i_r: wp.array(dtype=F64), i_z: wp.array(dtype=F64),
        i_alive: wp.array(dtype=wp.int32), i_charge: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_col: int, counter: wp.array(dtype=wp.int32),
        cell_cnt: wp.array(dtype=F64), cell_ke_ev: wp.array(dtype=F64), cell_vol: wp.array(dtype=F64),
        macro_weight: F64, dt_eff: F64,
        k12_lut: wp.array(dtype=F64), k23_lut: wp.array(dtype=F64),
        lut_points: int, lut_step_ev: F64, lut_max_ev: F64,
        include_xe3: int, th_12: F64, th_23: F64,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, scale: F64,
        ion_accumulator: wp.array(dtype=wp.int64),
        step_flag: wp.array(dtype=wp.int32),
        sec_vr: wp.array(dtype=F64), sec_vt: wp.array(dtype=F64), sec_vz: wp.array(dtype=F64),
        e_mass_weight: F64, mi_stats: wp.array(dtype=F64), flag_bound: int,
        i_weight: wp.array(dtype=F64), weighted: int,
    ):
        p = wp.tid()
        if p < flag_bound:
            step_flag[p] = 0
        if p >= slots[1] or p >= flag_bound or i_alive[p] == 0:
            return
        q = i_charge[p]
        if q <= 0:
            q = 1
        if not (q == 1 or (q == 2 and include_xe3 != 0)):
            return
        rp = i_r[p]
        zp = i_z[p]
        ci = wp.clamp(int(wp.floor(rp / dr)), 0, nr - 1)
        cj = wp.clamp(int(wp.floor((zp - z_min) / dz)), 0, nz - 1)
        cell = ci * nz + cj
        cnt = cell_cnt[cell]
        vol = cell_vol[cell]
        if cnt <= F64(0.0) or vol <= F64(0.0):
            return
        n_e = cnt * macro_weight / vol
        te_ev = F64(0.6666666666666666) * (cell_ke_ev[cell] / cnt)
        if te_ev < F64(1.0):
            return
        k_rate = F64(0.0)
        th = F64(0.0)
        if q == 1:
            k_rate = mi_te_lookup(k12_lut, lut_points, lut_step_ev, lut_max_ev, te_ev)
            th = th_12
        else:
            k_rate = mi_te_lookup(k23_lut, lut_points, lut_step_ev, lut_max_ev, te_ev)
            th = th_23
        if k_rate <= F64(0.0):
            return
        prob = F64(1.0) - wp.exp(-n_e * k_rate * dt_eff)
        seed = seed_table[seed_streams * counter[0] + stream_col] ^ 0x5A5A5A5A
        state = wp.rand_init(seed, p)
        if F64(wp.randf(state)) >= prob:
            return

        # Promote ion q -> q + 1 in place and add +w_p * W delta charge to frozen ion accumulator
        w_p = i_weight[p] if weighted != 0 else F64(1.0)
        i_charge[p] = q + 1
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
        base = i * stride + j
        wp_scale = w_p * scale
        wp.atomic_add(ion_accumulator, base, wp.int64(wp.rint(w00 * wp_scale)))
        wp.atomic_add(ion_accumulator, base + stride, wp.int64(wp.rint(w10 * wp_scale)))
        wp.atomic_add(ion_accumulator, base + 1, wp.int64(wp.rint(w01 * wp_scale)))
        wp.atomic_add(ion_accumulator, base + stride + 1, wp.int64(wp.rint(w11 * wp_scale)))

        # Spawn 1 low-energy secondary electron at (rp, zp) to conserve exact charge (+w_p - w_p = 0)
        e_sec = wp.clamp(F64(0.2) * te_ev, F64(0.5), F64(5.0))
        spd = wp.sqrt(F64(2.0) * e_sec * F64(1.602176634e-19) / F64(9.1093837139e-31))
        sv = mi_isotropic(spd, F64(wp.randf(state)), F64(wp.randf(state)))
        sec_vr[p] = sv[0]
        sec_vt[p] = sv[1]
        sec_vz[p] = sv[2]
        step_flag[p] = 1

        if q == 1:
            wp.atomic_add(mi_stats, MI_STEPWISE_XE2, F64(1.0))
        else:
            wp.atomic_add(mi_stats, MI_STEPWISE_XE3, F64(1.0))
        wp.atomic_add(mi_stats, MI_E_BORN, F64(1.0))
        wp.atomic_add(mi_stats, MI_INELASTIC_EV, th * w_p)
        wp.atomic_add(mi_stats, MI_PZ_BORN, e_mass_weight * w_p * sv[2])

    @wp.kernel
    def stepwise_spawn_e_kernel(
        step_flag: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), e_capacity: int, flag_bound: int,
        i_r: wp.array(dtype=F64), i_z: wp.array(dtype=F64),
        sec_vr: wp.array(dtype=F64), sec_vt: wp.array(dtype=F64), sec_vz: wp.array(dtype=F64),
        e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64),
        e_vr: wp.array(dtype=F64), e_vt: wp.array(dtype=F64), e_vz: wp.array(dtype=F64),
        e_alive: wp.array(dtype=wp.int32), e_charge: wp.array(dtype=wp.int32),
        mi_stats: wp.array(dtype=F64),
        i_weight: wp.array(dtype=F64), e_weight: wp.array(dtype=F64), weighted: int,
    ):
        p = wp.tid()
        n = wp.min(slots[1], flag_bound)
        if p >= n or step_flag[p] == 0:
            return
        de = slots[0] + offsets[p]
        if de >= e_capacity:
            wp.atomic_add(mi_stats, MI_OVERFLOW, F64(1.0))
            return
        e_r[de] = i_r[p]
        e_z[de] = i_z[p]
        e_vr[de] = sec_vr[p]
        e_vt[de] = sec_vt[p]
        e_vz[de] = sec_vz[p]
        e_alive[de] = 1
        e_charge[de] = 1
        e_weight[de] = i_weight[p] if weighted != 0 else F64(1.0)

    @wp.kernel
    def stepwise_commit_kernel(
        step_flag: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), e_capacity: int, flag_bound: int,
    ):
        n = wp.min(slots[1], flag_bound)
        tot = 0
        if n > 0:
            tot = offsets[n - 1] + step_flag[n - 1]
        slots[0] = wp.min(slots[0] + tot, e_capacity)


class WarpMultiSpecies:
    """Device-resident multi-species Xe+ / Xe2+ / Xe3+ ionization driver."""

    def __init__(
        self,
        config: Xe2PlusConfig,
        grid: Any,
        *,
        dt_s: float,
        neutral_density_ceiling_m3: float,
        neutral_temperature_k: float,
        macro_weight: float,
        ion_subcycle: int,
        device: str,
    ) -> None:
        self.config = config
        self.grid = grid
        self.dt_s = float(dt_s)
        self.macro_weight = float(macro_weight)
        self.ion_subcycle = int(ion_subcycle)
        self.device = device
        self.nr, self.nz = grid.cell_shape
        self.n_cells = self.nr * self.nz
        self.ion_thermal = sqrt(1.380649e-23 * float(neutral_temperature_k) / XENON_MASS_KG)

        xs2 = XenonDoubleIonCrossSections.default()
        # Uniform direct-ionization cross-section table: row 0 = direct 0->2, row 1 = direct 0->3
        step_ev = max(float(config.energy_step_ev), 0.1)
        max_ev = float(config.energy_max_ev)
        points = round(max_ev / step_ev) + 1
        e_grid = np.linspace(0.0, max_ev, points, dtype=np.float64)
        sig_02 = xs2.direct_sigma_m2(e_grid) if config.include_direct_double else np.zeros_like(e_grid)
        sig_03 = xe3_direct_cross_section_m2(e_grid) if config.include_xe3 else np.zeros_like(e_grid)
        sig_02 = np.where(e_grid >= config.direct_threshold_ev, sig_02, 0.0)
        sig_03 = np.where(e_grid >= XE3_DIRECT_THRESHOLD_EV, sig_03, 0.0)
        speeds = np.sqrt(2.0 * np.maximum(e_grid, 0.0) * EV_J / ELECTRON_MASS_KG)
        max_sv = float(np.max((sig_02 + sig_03) * speeds))
        self.nu_max = float(neutral_density_ceiling_m3) * max_sv * 1.05
        self.direct_dt_s = self.dt_s * self.ion_subcycle
        self.direct_probability = 1.0 - float(np.exp(-self.nu_max * self.direct_dt_s)) if self.nu_max > 0.0 else 0.0
        self.seed_table: Any = None

        self.table_points = points
        self.table_step_ev = max_ev / (points - 1)
        self.table_max_ev = max_ev
        table_host = np.ascontiguousarray(np.concatenate((sig_02, sig_03)), dtype=np.float64)
        self.table = wp.array(table_host, dtype=wp.float64, device=device)

        # Maxwellian stepwise rate LUTs k_{1->2}(T_e) and k_{2->3}(T_e)
        te_grid = np.linspace(0.0, TE_LUT_MAX_EV, TE_LUT_POINTS, dtype=np.float64)
        k12_host = np.zeros(TE_LUT_POINTS, dtype=np.float64)
        k23_host = np.zeros(TE_LUT_POINTS, dtype=np.float64)
        for idx in range(1, TE_LUT_POINTS):
            te = float(te_grid[idx])
            if config.include_stepwise_xe_plus:
                k12_host[idx] = xs2.rate_coefficient_m3_per_s(te, "stepwise")
            if config.include_xe3:
                k23_host[idx] = maxwellian_rate_coefficient_m3_per_s(
                    xe3_stepwise_cross_section_m2, XE3_STEPWISE_THRESHOLD_EV, te,
                )
        self.k12_lut = wp.array(k12_host, dtype=wp.float64, device=device)
        self.k23_lut = wp.array(k23_host, dtype=wp.float64, device=device)

        # Cell cylindrical volumes: pi * (r_{i+1}^2 - r_i^2) * dz
        r_edges = grid.r_m
        vol_r = pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2) * grid.dz_m
        cell_vol = np.broadcast_to(vol_r[:, None], (self.nr, self.nz)).ravel().copy()
        self.cell_vol = wp.array(cell_vol, dtype=wp.float64, device=device)
        self.cell_cnt = wp.zeros(self.n_cells, dtype=wp.float64, device=device)
        self.cell_ke_ev = wp.zeros(self.n_cells, dtype=wp.float64, device=device)
        self.stats = wp.zeros(MI_STATS_SIZE, dtype=wp.float64, device=device)

        self.scratch_capacity = 0
        self.e_births: Any = None
        self.i_births: Any = None
        self.e_offsets: Any = None
        self.i_offsets: Any = None
        self.sec1: list[Any] = []
        self.sec2: list[Any] = []
        self.sec3: list[Any] = []
        self.ionv: list[Any] = []
        self.step_flag: Any = None
        self.step_offsets: Any = None
        self.step_sec: list[Any] = []

    def ensure_scratch(self, capacity: int) -> None:
        if capacity <= self.scratch_capacity:
            return
        dev = self.device
        self.scratch_capacity = capacity
        self.e_births = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.i_births = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.e_offsets = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.i_offsets = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.sec1 = [wp.zeros(capacity, dtype=wp.float64, device=dev) for _ in range(3)]
        self.sec2 = [wp.zeros(capacity, dtype=wp.float64, device=dev) for _ in range(3)]
        self.sec3 = [wp.zeros(capacity, dtype=wp.float64, device=dev) for _ in range(3)]
        self.ionv = [wp.zeros(capacity, dtype=wp.float64, device=dev) for _ in range(3)]
        self.step_flag = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.step_offsets = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.step_sec = [wp.zeros(capacity, dtype=wp.float64, device=dev) for _ in range(3)]

    def upload_seeds(self, seeds: np.ndarray) -> None:
        arr = np.ascontiguousarray(seeds, dtype=np.int32)
        if self.seed_table is None or self.seed_table.shape[0] != arr.shape[0]:
            self.seed_table = wp.array(arr, dtype=wp.int32, device=self.device)
        else:
            wp.copy(self.seed_table, wp.array(arr, dtype=wp.int32, device=self.device))

    def launch(
        self,
        backend: Any,
        electrons: Any,
        ions: Any,
        e_dim: int,
        i_dim: int,
        *,
        ion_step: bool,
        accumulate: bool,
    ) -> None:
        if not ion_step:
            return
        dev = self.device
        grid = self.grid
        geom = grid.geometry
        cfg = self.config
        spatial_flag = 1 if backend.spatial_on else 0
        density_cell = backend.neutral_model.density if backend.spatial_on else backend.dummy_f64

        if (cfg.include_direct_double or cfg.include_xe3) and self.nu_max > 0.0 and e_dim:
            wp.launch(
                direct_multi_ion_kernel,
                dim=e_dim,
                inputs=[
                    electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                    electrons.alive_flags, backend.slots,
                    self.seed_table, 1, 0, backend.step_counter,
                    self.direct_probability, self.nu_max, backend.neutral_density_ctrl,
                    self.table, self.table_points, self.table_step_ev, self.table_max_ev,
                    1 if cfg.include_direct_double else 0,
                    1 if cfg.include_xe3 else 0,
                    cfg.direct_threshold_ev, XE3_DIRECT_THRESHOLD_EV,
                    self.ion_thermal,
                    1 if backend.has_plume else 0, backend.neutral_shape,
                    spatial_flag, density_cell,
                    grid.dr_m, grid.dz_m, geom.z_min_m, self.nr, self.nz,
                    ELECTRON_MASS_KG * self.macro_weight, XENON_MASS_KG * self.macro_weight,
                    self.e_births, self.i_births,
                    self.sec1[0], self.sec1[1], self.sec1[2],
                    self.sec2[0], self.sec2[1], self.sec2[2],
                    self.sec3[0], self.sec3[1], self.sec3[2],
                    self.ionv[0], self.ionv[1], self.ionv[2],
                    self.stats, e_dim,
                ],
                device=dev,
            )
            wp.utils.array_scan(self.e_births[:e_dim], self.e_offsets[:e_dim], inclusive=False)
            wp.utils.array_scan(self.i_births[:e_dim], self.i_offsets[:e_dim], inclusive=False)
            wp.launch(
                direct_multi_spawn_kernel,
                dim=e_dim,
                inputs=[
                    self.e_births, self.i_births, self.e_offsets, self.i_offsets,
                    backend.slots, electrons.capacity, ions.capacity,
                    electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                    electrons.alive_flags, electrons.charge_state,
                    ions.r, ions.z, ions.vr, ions.vt, ions.vz,
                    ions.alive_flags, ions.charge_state,
                    self.sec1[0], self.sec1[1], self.sec1[2],
                    self.sec2[0], self.sec2[1], self.sec2[2],
                    self.sec3[0], self.sec3[1], self.sec3[2],
                    self.ionv[0], self.ionv[1], self.ionv[2],
                    self.stats, e_dim,
                    grid.dr_m, grid.dz_m, geom.z_min_m, self.nr, self.nz, FIXED_POINT_SCALE,
                    backend.acc_i, 1 if accumulate else 0, backend.d_ion,
                    electrons.weight_mult, ions.weight_mult, 1 if getattr(backend, "weighted_particles", False) else 0,
                ],
                device=dev,
            )
            wp.launch(
                direct_multi_commit_kernel,
                dim=1,
                inputs=[
                    self.e_births, self.i_births, self.e_offsets, self.i_offsets,
                    backend.slots, electrons.capacity, ions.capacity, e_dim,
                ],
                device=dev,
            )

        if cfg.include_stepwise_xe_plus and ion_step and e_dim and i_dim:
            self.cell_cnt.zero_()
            self.cell_ke_ev.zero_()
            wp.launch(
                cell_electron_te_kernel,
                dim=e_dim,
                inputs=[
                    electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                    electrons.alive_flags, backend.slots,
                    grid.dr_m, grid.dz_m, geom.z_min_m, self.nr, self.nz,
                    self.cell_cnt, self.cell_ke_ev,
                    electrons.weight_mult, 1 if getattr(backend, "weighted_particles", False) else 0,
                ],
                device=dev,
            )
            wp.launch(
                stepwise_promote_kernel,
                dim=i_dim,
                inputs=[
                    ions.r, ions.z, ions.alive_flags, ions.charge_state, backend.slots,
                    self.seed_table, 1, 0, backend.step_counter,
                    self.cell_cnt, self.cell_ke_ev, self.cell_vol,
                    self.macro_weight, self.dt_s * self.ion_subcycle,
                    self.k12_lut, self.k23_lut, TE_LUT_POINTS, TE_LUT_STEP_EV, TE_LUT_MAX_EV,
                    1 if cfg.include_xe3 else 0,
                    cfg.stepwise_threshold_ev, XE3_STEPWISE_THRESHOLD_EV,
                    grid.dr_m, grid.dz_m, geom.z_min_m, self.nr, self.nz, FIXED_POINT_SCALE,
                    backend.acc_i, self.step_flag,
                    self.step_sec[0], self.step_sec[1], self.step_sec[2],
                    ELECTRON_MASS_KG * self.macro_weight, self.stats, i_dim,
                    ions.weight_mult, 1 if getattr(backend, "weighted_particles", False) else 0,
                ],
                device=dev,
            )
            wp.utils.array_scan(self.step_flag[:i_dim], self.step_offsets[:i_dim], inclusive=False)
            wp.launch(
                stepwise_spawn_e_kernel,
                dim=i_dim,
                inputs=[
                    self.step_flag, self.step_offsets, backend.slots, electrons.capacity, i_dim,
                    ions.r, ions.z, self.step_sec[0], self.step_sec[1], self.step_sec[2],
                    electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                    electrons.alive_flags, electrons.charge_state, self.stats,
                    ions.weight_mult, electrons.weight_mult, 1 if getattr(backend, "weighted_particles", False) else 0,
                ],
                device=dev,
            )
            wp.launch(
                stepwise_commit_kernel,
                dim=1,
                inputs=[self.step_flag, self.step_offsets, backend.slots, electrons.capacity, i_dim],
                device=dev,
            )

    def read_and_reset_stats(self) -> np.ndarray:
        vals = np.asarray(self.stats.numpy(), dtype=np.float64).copy()
        self.stats.zero_()
        return vals
