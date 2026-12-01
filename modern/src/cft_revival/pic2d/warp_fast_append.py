# ruff: noqa: SIM102  (nested single-condition ifs are kept deliberately inside the Warp kernels: one comparison per branch)
"""Direct atomic-append spawn/SEE and periodic cell-sorting for the Warp PIC-MCC backend.

This module provides three opt-in performance primitives that eliminate the full-array
``wp.utils.array_scan`` passes over 400k+ particle slots during MCC ionization spawn
and SEE emission, and periodically sort particle SoA arrays by grid cell ``i * nz + j``
for coalesced L1/L2 memory access:

1. **Direct atomic-append ionization birth** (``atomic_spawn_from_flags_kernel`` +
   ``atomic_spawn_commit_kernel`` + ``launch_atomic_spawn``):
   threads with ``ionize[p] != 0`` atomically reserve a tail slot via a 1-element
   device counter (keeping ``slots`` read-only during the spawn kernel, so there is
   zero data race), append the secondary electron and born ion directly to the tails
   of ``electrons`` and ``ions``, deposit the born ion in exact ``2**-40`` fixed-point
   int64 into ``acc_i`` (and ``d_ion`` when accumulating), clear ``ionize[p] = 0``,
   and fail-closed on capacity overflow via ``stats[STATS_OVERFLOW]``.  A 1-thread
   commit kernel advances ``slots[0]`` and ``slots[1]`` (clamped to capacities) and
   resets the counter to zero.  100% CUDA-graph capturable (fixed shape, zero host sync).

2. **Direct atomic-append SEE emission** (``see_atomic_append_kernel`` +
   ``see_atomic_commit_kernel`` + ``launch_see_atomic_append``):
   fuses ``see_sample_kernel`` and ``see_spawn_kernel`` into a single pass without
   ``wp.utils.array_scan``.  Only wall-hitting slots (~50/step) compute impact state,
   wall crossing, yields, wall-charge deposit, and atomically reserve ``n`` tail slots
   via a 1-element device counter; all per-particle RNG draws and wall-charge arithmetic
   match ``warp_see.py`` identically.

3. **Periodic GPU/CPU cell-sorting** (``sort_particles_by_cell_cpu``,
   ``cell_key_kernel``, ``gather_sorted_particles_kernel``,
   ``sorted_alive_count_kernel``, ``copy_back_particles_kernel``,
   ``sort_species_by_cell``, ``launch_sort_species_by_cell``):
   computes deterministic composite keys ``(i * nz + j) * 2^32 + p`` for alive particles
   (``INT64_MAX`` for dead/inactive slots), sorts pairs with ``wp.utils.radix_sort_pairs``
   (or stable ``np.argsort`` on CPU), compacts dead slots and scatters
   ``(r, z, vr, vt, vz, alive, charge_state)`` into spatially sorted order, and updates
   ``slots[slot]`` on-device via binary search with zero host syncs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .kernels import FIXED_POINT_SCALE
from .models import ELECTRON_MASS_KG, ParticleArrays, PIC2DValidationError
from .see import NORMAL_MINUS_R, NORMAL_MINUS_Z, NORMAL_PLUS_Z

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Pure-NumPy CPU reference cell-sorting
# ---------------------------------------------------------------------------

def compute_cell_keys_cpu(
    r_m: np.ndarray,
    z_m: np.ndarray,
    dr_m: float,
    dz_m: float,
    z_min_m: float,
    nr: int,
    nz: int,
) -> np.ndarray:
    """Compute radial-major cell key ``i * nz + j`` matching Warp deposition clamping."""

    r_arr = np.asarray(r_m, dtype=np.float64)
    z_arr = np.asarray(z_m, dtype=np.float64)
    if r_arr.size == 0:
        return np.zeros(0, dtype=np.int64)
    ci = np.clip(np.floor(r_arr / float(dr_m)).astype(np.int64), 0, int(nr) - 1)
    cj = np.clip(np.floor((z_arr - float(z_min_m)) / float(dz_m)).astype(np.int64), 0, int(nz) - 1)
    return ci * int(nz) + cj


def sort_particles_by_cell_cpu(
    particles: ParticleArrays,
    dr_m: float,
    dz_m: float,
    z_min_m: float,
    nr: int,
    nz: int,
    *,
    alive: np.ndarray | None = None,
) -> ParticleArrays:
    """Compact alive particles and stably sort them by cell key ``i * nz + j``.

    When ``alive`` is provided, only entries with ``alive[p] != 0`` are kept; dead
    slots are compacted out.  Within each cell, original slot order is preserved
    (matching the composite ``(cell_key << 32) | original_slot`` Warp radix sort).
    """

    if int(nr) <= 0 or int(nz) <= 0:
        raise PIC2DValidationError("nr and nz must be positive integers")
    if dr_m <= 0.0 or dz_m <= 0.0:
        raise PIC2DValidationError("dr_m and dz_m must be positive")
    n = particles.count
    if alive is not None:
        alive_arr = np.asarray(alive)
        if alive_arr.ndim != 1 or alive_arr.shape[0] != n:
            raise PIC2DValidationError("alive mask must be 1-D and match particle count")
        live_idx = np.flatnonzero(alive_arr != 0)
    else:
        live_idx = np.arange(n, dtype=np.int64)

    if live_idx.size == 0:
        if particles.charge_state is not None:
            zeros = np.zeros(0, dtype=np.float64)
            return ParticleArrays(
                zeros,
                zeros.copy(),
                zeros.copy(),
                zeros.copy(),
                zeros.copy(),
                charge_state=np.zeros(0, dtype=np.int32),
            )
        return ParticleArrays.empty()

    keys = compute_cell_keys_cpu(
        particles.r_m[live_idx],
        particles.z_m[live_idx],
        dr_m,
        dz_m,
        z_min_m,
        nr,
        nz,
    )
    order = np.argsort(keys, kind="stable")
    perm = live_idx[order]
    return particles.select(perm)


# ---------------------------------------------------------------------------
# Warp GPU / CPU kernels and launch helpers
# ---------------------------------------------------------------------------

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
    )
    from .stretched_mesh import wp_stretched_cell_index_1d
    from .warp_see import (
        P_BODY_RADIUS,
        P_ENFORCE_SCL,
        P_ION_YIELD,
        P_MAX_EMITTED,
        P_SCL_YIELD,
        P_THERMAL,
        SEE_STREAM,
        see_impact_state_ex,
        see_impact_state_stretched,
        see_orient,
        see_wall_crossing,
        see_wall_crossing_stretched,
        see_yields,
    )
    from .warp_stretched_kernels import wp_stretched_frac_1d

    SORT_SENTINEL = wp.constant(wp.int64(9223372036854775807))
    SORT_CELL_STRIDE = wp.constant(wp.int64(4294967296))

    # -- 1. Direct atomic-append ionization birth ------------------------------

    @wp.kernel
    def atomic_spawn_from_flags_kernel(
        ionize: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        birth_counter: wp.array(dtype=wp.int32),
        flag_bound: int,
        e_capacity: int,
        i_capacity: int,
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        sec_vr: wp.array(dtype=F64),
        sec_vt: wp.array(dtype=F64),
        sec_vz: wp.array(dtype=F64),
        ion_vr: wp.array(dtype=F64),
        ion_vt: wp.array(dtype=F64),
        ion_vz: wp.array(dtype=F64),
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        e_vr: wp.array(dtype=F64),
        e_vt: wp.array(dtype=F64),
        e_vz: wp.array(dtype=F64),
        e_alive: wp.array(dtype=wp.int32),
        e_charge: wp.array(dtype=wp.int32),
        i_r: wp.array(dtype=F64),
        i_z: wp.array(dtype=F64),
        i_vr: wp.array(dtype=F64),
        i_vt: wp.array(dtype=F64),
        i_vz: wp.array(dtype=F64),
        i_alive: wp.array(dtype=wp.int32),
        i_charge: wp.array(dtype=wp.int32),
        e_weight: wp.array(dtype=F64),
        i_weight: wp.array(dtype=F64),
        weighted: int,
        stats: wp.array(dtype=F64),
        overflow_slot: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        scale: F64,
        ion_accumulator: wp.array(dtype=wp.int64),
        accumulate: int,
        ionization_map: wp.array(dtype=F64),
    ):
        """Append ionizing births directly to species tails using a device atomic counter.

        ``slots[0]`` and ``slots[1]`` remain read-only during this kernel so ``p < slots[0]``
        has no data race; ``atomic_spawn_commit_kernel`` advances ``slots`` and resets
        ``birth_counter[0]`` immediately afterwards.
        """

        p = wp.tid()
        if p >= flag_bound:
            return
        if p >= slots[0]:
            return
        if ionize[p] == 0:
            return
        ionize[p] = 0
        k = wp.atomic_add(birth_counter, 0, 1)
        de = slots[0] + k
        di = slots[1] + k
        if de >= e_capacity or di >= i_capacity:
            wp.atomic_add(stats, overflow_slot, F64(1.0))
            return
        rp = r[p]
        zp = z[p]
        w_p = e_weight[p] if weighted != 0 else F64(1.0)
        e_r[de] = rp
        e_z[de] = zp
        e_vr[de] = sec_vr[p]
        e_vt[de] = sec_vt[p]
        e_vz[de] = sec_vz[p]
        e_alive[de] = 1
        e_charge[de] = 1
        e_weight[de] = w_p
        i_r[di] = rp
        i_z[di] = zp
        i_vr[di] = ion_vr[p]
        i_vt[di] = ion_vt[p]
        i_vz[di] = ion_vz[p]
        i_alive[di] = 1
        i_charge[di] = 1
        i_weight[di] = w_p
        # Exact int64 fixed-point bilinear deposit of the born ion (order independent,
        # bit-identical to legacy spawn_kernel).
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
        if accumulate != 0:
            wp.atomic_add(ionization_map, base, w00 * w_p)
            wp.atomic_add(ionization_map, base + stride, w10 * w_p)
            wp.atomic_add(ionization_map, base + 1, w01 * w_p)
            wp.atomic_add(ionization_map, base + stride + 1, w11 * w_p)

    # Alias for callers referencing either kernel name.
    atomic_append_births_kernel = atomic_spawn_from_flags_kernel

    @wp.kernel
    def atomic_spawn_commit_kernel(
        birth_counter: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        e_capacity: int,
        i_capacity: int,
    ):
        total = birth_counter[0]
        slots[0] = wp.min(slots[0] + total, e_capacity)
        slots[1] = wp.min(slots[1] + total, i_capacity)
        birth_counter[0] = 0

    # -- 2. Direct atomic-append SEE emission ----------------------------------

    @wp.kernel
    def see_atomic_append_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        hit: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        see_counter: wp.array(dtype=wp.int32),
        e_capacity: int,
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        plasma_cell: wp.array(dtype=wp.int32),
        plasma_node: wp.array(dtype=wp.int32),
        charge: F64,
        mass: F64,
        weight: F64,
        dt: F64,
        is_ion: int,
        params: wp.array(dtype=F64),
        seed_table: wp.array(dtype=wp.int32),
        counter: wp.array(dtype=wp.int32),
        scale: F64,
        wall_accumulator: wp.array(dtype=wp.int64),
        out_r: wp.array(dtype=F64),
        out_z: wp.array(dtype=F64),
        out_vr: wp.array(dtype=F64),
        out_vt: wp.array(dtype=F64),
        out_vz: wp.array(dtype=F64),
        out_alive: wp.array(dtype=wp.int32),
        out_charge: wp.array(dtype=wp.int32),
        in_weight: wp.array(dtype=F64),
        out_weight: wp.array(dtype=F64),
        weighted: int,
        stats: wp.array(dtype=F64),
        emitted_slot: int,
        electron_mass_weight: F64,
        accumulate: int,
        see_columns: wp.array(dtype=F64),
        see_column_energy: wp.array(dtype=F64),
        flag_bound: int,
        phi_arr: wp.array(dtype=F64),
        fold_map: wp.array(dtype=wp.int32),
        ec_gather: int,
        shape_order: int,
        pusher_mode: int,
    ):
        """Fused single-pass SEE sample + atomic-append spawn (zero prefix scan).

        Replaces ``see_sample_kernel`` + ``wp.utils.array_scan`` + ``see_spawn_kernel``
        with a single kernel that reserves ``n`` contiguous tail slots via
        ``wp.atomic_add(see_counter, 0, n)`` only for wall-hitting particles.
        No early returns so every lane participates in the block tile reductions.
        """

        p = wp.tid()
        impact = F64(0.0)
        yield_sum = F64(0.0)
        clamped = F64(0.0)
        emitted = F64(0.0)
        back = F64(0.0)
        ke = F64(0.0)
        pz = F64(0.0)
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
            if r_new < params[P_BODY_RADIUS]:
                delta = F64(0.0)
                p_elastic = F64(0.0)
                p_inelastic = F64(0.0)
                speed = F64(0.0)
                r_e = F64(0.0)
                z_e = F64(0.0)
                code = 0
                if is_ion != 0:
                    delta = params[P_ION_YIELD]
                    crossing = see_wall_crossing(
                        r[p], z[p], r_new, z_new, dr, dz, z_min, nr, nz, plasma_cell
                    )
                    r_e = crossing[0]
                    z_e = crossing[1]
                    code = int(crossing[2])
                else:
                    crossing = see_wall_crossing(
                        r[p], z[p], r_new, z_new, dr, dz, z_min, nr, nz, plasma_cell
                    )
                    r_e = crossing[0]
                    z_e = crossing[1]
                    code = int(crossing[2])
                    speed2 = state7[2] * state7[2] + state7[3] * state7[3] + state7[4] * state7[4]
                    speed = wp.sqrt(speed2)
                    v_normal = state7[4]
                    if code == NORMAL_MINUS_R:
                        v_normal = state7[2]
                    cos_inc = F64(1.0)
                    if speed > F64(0.0):
                        cos_inc = wp.clamp(wp.abs(v_normal) / speed, F64(0.0), F64(1.0))
                    theta = wp.acos(cos_inc)
                    energy_ev = kinetic_energy(
                        state7[2], state7[3], state7[4], mass * weight
                    ) / (weight * F64(1.602176634e-19))
                    yields = see_yields(energy_ev, theta, params)
                    delta = yields[0]
                    if delta > F64(0.0):
                        p_elastic = yields[1] / delta
                        p_inelastic = yields[2] / delta
                    if params[P_ENFORCE_SCL] > F64(0.5):
                        ex_imp = state7[5]
                        ez_imp = state7[6]
                        retarding = 0
                        if code == NORMAL_MINUS_R and ex_imp < F64(0.0):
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
                base_f = wp.floor(delta)
                n = int(base_f)
                if u0 < delta - base_f:
                    n = n + 1
                n = wp.min(n, int(params[P_MAX_EMITTED]))
                if n > 0:
                    # Wall charge deposit (+n e W at impact's renormalised bilinear stencil)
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
                        wp.atomic_add(
                            wall_accumulator, m00, wp.int64(wp.rint(a00 / total * wp_wall)) * units
                        )
                        wp.atomic_add(
                            wall_accumulator, m10, wp.int64(wp.rint(a10 / total * wp_wall)) * units
                        )
                        wp.atomic_add(
                            wall_accumulator, m01, wp.int64(wp.rint(a01 / total * wp_wall)) * units
                        )
                        wp.atomic_add(
                            wall_accumulator, m11, wp.int64(wp.rint(a11 / total * wp_wall)) * units
                        )
                    col = wp.clamp(int((z_new - z_min) / dz), 0, nz - 1)
                    if accumulate != 0:
                        wp.atomic_add(see_columns, col, F64(n) * w_p)
                    if is_ion != 0:
                        crossing = see_wall_crossing(
                            r[p], z[p], r_new, z_new, dr, dz, z_min, nr, nz, plasma_cell
                        )
                        r_e = crossing[0]
                        z_e = crossing[1]
                        code = int(crossing[2])
                    base = slots[0] + wp.atomic_add(see_counter, 0, n)
                    thermal = params[P_THERMAL]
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
                            v = see_orient(
                                speed_k * cos_t,
                                speed_k * sin_t * wp.cos(phi),
                                speed_k * sin_t * wp.sin(phi),
                                code,
                            )
                        else:
                            v_n = thermal * wp.sqrt(F64(-2.0) * wp.log(u3))
                            rad = wp.sqrt(F64(-2.0) * wp.log(u4))
                            v = see_orient(
                                v_n,
                                thermal * rad * wp.cos(F64(6.283185307179586) * u5),
                                thermal * rad * wp.sin(F64(6.283185307179586) * u5),
                                code,
                            )
                        if d >= e_capacity:
                            wp.atomic_add(stats, STATS_OVERFLOW, F64(1.0))
                        else:
                            out_r[d] = r_e
                            out_z[d] = z_e
                            out_vr[d] = v[0]
                            out_vt[d] = v[1]
                            out_vz[d] = v[2]
                            out_alive[d] = 1
                            out_charge[d] = 1
                            out_weight[d] = w_p
                            em_w = electron_mass_weight * w_p
                            k_e = kinetic_energy(v[0], v[1], v[2], em_w)
                            emitted += F64(1.0)
                            back += F64(is_back)
                            ke += k_e
                            pz += em_w * v[2]
                            if accumulate != 0:
                                wp.atomic_add(see_column_energy, col, k_e)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(impact)), offset=STATS_SEE_IMPACTS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(yield_sum)), offset=STATS_SEE_YIELD_SUM)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(clamped)), offset=STATS_SEE_CLAMPED)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(emitted)), offset=emitted_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(back)), offset=STATS_SEE_BACKSCATTERED)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke)), offset=STATS_SEE_KE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz)), offset=STATS_SEE_PZ)

    @wp.kernel
    def see_atomic_commit_kernel(
        see_counter: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        e_capacity: int,
    ):
        total = see_counter[0]
        slots[0] = wp.min(slots[0] + total, e_capacity)
        see_counter[0] = 0

    # -- 3. Periodic GPU/CPU Cell-Sorting --------------------------------------

    @wp.kernel
    def cell_key_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        keys: wp.array(dtype=wp.int64),
        values: wp.array(dtype=wp.int32),
    ):
        """Compute deterministic composite sort keys ``(i * nz + j) * 2^32 + p`` for alive slots."""

        p = wp.tid()
        key = SORT_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp.clamp(int(wp.floor(r[p] / dr)), 0, nr - 1)
                j = wp.clamp(int(wp.floor((z[p] - z_min) / dz)), 0, nz - 1)
                c = i * nz + j
                key = wp.int64(c) * SORT_CELL_STRIDE + wp.int64(p)
        keys[p] = key
        values[p] = p

    @wp.kernel
    def gather_sorted_particles_kernel(
        keys: wp.array(dtype=wp.int64),
        values: wp.array(dtype=wp.int32),
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        charge_state: wp.array(dtype=wp.int32),
        weight_mult: wp.array(dtype=F64),
        r2: wp.array(dtype=F64),
        z2: wp.array(dtype=F64),
        vr2: wp.array(dtype=F64),
        vt2: wp.array(dtype=F64),
        vz2: wp.array(dtype=F64),
        alive2: wp.array(dtype=wp.int32),
        charge_state2: wp.array(dtype=wp.int32),
        weight_mult2: wp.array(dtype=F64),
    ):
        """Gather alive particles into compacted, cell-sorted SoA scratch buffers."""

        g = wp.tid()
        if keys[g] < SORT_SENTINEL:
            src = values[g]
            r2[g] = r[src]
            z2[g] = z[src]
            vr2[g] = vr[src]
            vt2[g] = vt[src]
            vz2[g] = vz[src]
            alive2[g] = 1
            charge_state2[g] = wp.max(charge_state[src], 1)
            weight_mult2[g] = weight_mult[src]
        else:
            alive2[g] = 0
            charge_state2[g] = 1
            weight_mult2[g] = F64(1.0)

    @wp.kernel
    def sorted_alive_count_kernel(
        keys: wp.array(dtype=wp.int64),
        dim: int,
        slots: wp.array(dtype=wp.int32),
        slot: int,
    ):
        """Binary-search sorted ``keys[0:dim]`` for the first sentinel and update ``slots[slot]``."""

        lo = int(0)  # noqa: UP018, RUF046  (Warp: dynamic loop variable)
        hi = int(dim)
        while lo < hi:
            mid = lo + ((hi - lo) >> 1)
            if keys[mid] < SORT_SENTINEL:
                lo = mid + 1
            else:
                hi = mid
        slots[slot] = lo

    @wp.kernel
    def copy_back_particles_kernel(
        slots: wp.array(dtype=wp.int32),
        slot: int,
        r2: wp.array(dtype=F64),
        z2: wp.array(dtype=F64),
        vr2: wp.array(dtype=F64),
        vt2: wp.array(dtype=F64),
        vz2: wp.array(dtype=F64),
        charge_state2: wp.array(dtype=wp.int32),
        weight_mult2: wp.array(dtype=F64),
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        weight_mult: wp.array(dtype=F64),
    ):
        """Copy compacted cell-sorted scratch back into species SoA buffers (preserving pointers)."""

        g = wp.tid()
        if g < slots[slot]:
            r[g] = r2[g]
            z[g] = z2[g]
            vr[g] = vr2[g]
            vt[g] = vt2[g]
            vz[g] = vz2[g]
            alive[g] = 1
            charge_state[g] = charge_state2[g]
            weight_mult[g] = weight_mult2[g]
        else:
            alive[g] = 0
            charge_state[g] = 1
            weight_mult[g] = F64(1.0)

    # -- Stretched-mesh variants (Tier 2.2 / E2) -------------------------------

    @wp.kernel
    def atomic_spawn_from_flags_stretched_kernel(
        ionize: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        birth_counter: wp.array(dtype=wp.int32),
        flag_bound: int,
        e_capacity: int,
        i_capacity: int,
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        sec_vr: wp.array(dtype=F64),
        sec_vt: wp.array(dtype=F64),
        sec_vz: wp.array(dtype=F64),
        ion_vr: wp.array(dtype=F64),
        ion_vt: wp.array(dtype=F64),
        ion_vz: wp.array(dtype=F64),
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        e_vr: wp.array(dtype=F64),
        e_vt: wp.array(dtype=F64),
        e_vz: wp.array(dtype=F64),
        e_alive: wp.array(dtype=wp.int32),
        e_charge: wp.array(dtype=wp.int32),
        i_r: wp.array(dtype=F64),
        i_z: wp.array(dtype=F64),
        i_vr: wp.array(dtype=F64),
        i_vt: wp.array(dtype=F64),
        i_vz: wp.array(dtype=F64),
        i_alive: wp.array(dtype=wp.int32),
        i_charge: wp.array(dtype=wp.int32),
        e_weight: wp.array(dtype=F64),
        i_weight: wp.array(dtype=F64),
        weighted: int,
        stats: wp.array(dtype=F64),
        overflow_slot: int,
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
        scale: F64,
        ion_accumulator: wp.array(dtype=wp.int64),
        accumulate: int,
        ionization_map: wp.array(dtype=F64),
    ):
        """Stretched-mesh direct atomic-append ionization birth + born-ion deposit."""

        p = wp.tid()
        if p >= flag_bound:
            return
        if p >= slots[0]:
            return
        if ionize[p] == 0:
            return
        ionize[p] = 0
        k = wp.atomic_add(birth_counter, 0, 1)
        de = slots[0] + k
        di = slots[1] + k
        if de >= e_capacity or di >= i_capacity:
            wp.atomic_add(stats, overflow_slot, F64(1.0))
            return
        rp = r[p]
        zp = z[p]
        w_p = e_weight[p] if weighted != 0 else F64(1.0)
        e_r[de] = rp
        e_z[de] = zp
        e_vr[de] = sec_vr[p]
        e_vt[de] = sec_vt[p]
        e_vz[de] = sec_vz[p]
        e_alive[de] = 1
        e_charge[de] = 1
        e_weight[de] = w_p
        i_r[di] = rp
        i_z[di] = zp
        i_vr[di] = ion_vr[p]
        i_vt[di] = ion_vt[p]
        i_vz[di] = ion_vz[p]
        i_alive[di] = 1
        i_charge[di] = 1
        i_weight[di] = w_p
        i = wp_stretched_cell_index_1d(rp, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
        j = wp_stretched_cell_index_1d(zp, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
        s = wp_stretched_frac_1d(rp, F64(0.0), i, r_kind, r_strength, r_nodes, dr_cells)
        t = wp_stretched_frac_1d(zp, z_min, j, z_kind, z_strength, z_nodes, dz_cells)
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
        if accumulate != 0:
            wp.atomic_add(ionization_map, base, w00 * w_p)
            wp.atomic_add(ionization_map, base + stride, w10 * w_p)
            wp.atomic_add(ionization_map, base + 1, w01 * w_p)
            wp.atomic_add(ionization_map, base + stride + 1, w11 * w_p)

    @wp.kernel
    def see_atomic_append_stretched_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        hit: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        see_counter: wp.array(dtype=wp.int32),
        e_capacity: int,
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
        plasma_node: wp.array(dtype=wp.int32),
        charge: F64,
        mass: F64,
        weight: F64,
        dt: F64,
        is_ion: int,
        params: wp.array(dtype=F64),
        seed_table: wp.array(dtype=wp.int32),
        counter: wp.array(dtype=wp.int32),
        scale: F64,
        wall_accumulator: wp.array(dtype=wp.int64),
        out_r: wp.array(dtype=F64),
        out_z: wp.array(dtype=F64),
        out_vr: wp.array(dtype=F64),
        out_vt: wp.array(dtype=F64),
        out_vz: wp.array(dtype=F64),
        out_alive: wp.array(dtype=wp.int32),
        out_charge: wp.array(dtype=wp.int32),
        in_weight: wp.array(dtype=F64),
        out_weight: wp.array(dtype=F64),
        weighted: int,
        stats: wp.array(dtype=F64),
        emitted_slot: int,
        electron_mass_weight: F64,
        accumulate: int,
        see_columns: wp.array(dtype=F64),
        see_column_energy: wp.array(dtype=F64),
        flag_bound: int,
        phi_arr: wp.array(dtype=F64),
        fold_map: wp.array(dtype=wp.int32),
        ec_gather: int,
        shape_order: int,
        pusher_mode: int,
    ):
        """Stretched-mesh fused single-pass SEE sample + atomic-append spawn (zero prefix scan)."""

        p = wp.tid()
        impact = F64(0.0)
        yield_sum = F64(0.0)
        clamped = F64(0.0)
        emitted = F64(0.0)
        back = F64(0.0)
        ke = F64(0.0)
        pz = F64(0.0)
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
                p_elastic = F64(0.0)
                p_inelastic = F64(0.0)
                speed = F64(0.0)
                crossing = see_wall_crossing_stretched(
                    r[p], z[p], r_new, z_new, r_nodes, z_nodes, dr_cells, dz_cells,
                    r_max, z_min, z_max, r_kind, r_strength, r_anchor, z_kind, z_strength, z_anchor,
                    nr, nz, plasma_cell,
                )
                r_e = crossing[0]
                z_e = crossing[1]
                code = int(crossing[2])
                if is_ion != 0:
                    delta = params[P_ION_YIELD]
                else:
                    speed2 = state7[2] * state7[2] + state7[3] * state7[3] + state7[4] * state7[4]
                    speed = wp.sqrt(speed2)
                    v_normal = state7[4]
                    if code == NORMAL_MINUS_R:
                        v_normal = state7[2]
                    cos_inc = F64(1.0)
                    if speed > F64(0.0):
                        cos_inc = wp.clamp(wp.abs(v_normal) / speed, F64(0.0), F64(1.0))
                    theta = wp.acos(cos_inc)
                    energy_ev = kinetic_energy(
                        state7[2], state7[3], state7[4], mass * weight
                    ) / (weight * F64(1.602176634e-19))
                    yields = see_yields(energy_ev, theta, params)
                    delta = yields[0]
                    if delta > F64(0.0):
                        p_elastic = yields[1] / delta
                        p_inelastic = yields[2] / delta
                    if params[P_ENFORCE_SCL] > F64(0.5):
                        ex_imp = state7[5]
                        ez_imp = state7[6]
                        retarding = 0
                        if code == NORMAL_MINUS_R and ex_imp < F64(0.0):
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
                base_f = wp.floor(delta)
                n = int(base_f)
                if u0 < delta - base_f:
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
                        wp.atomic_add(
                            wall_accumulator, m00, wp.int64(wp.rint(a00 / total * wp_wall)) * units
                        )
                        wp.atomic_add(
                            wall_accumulator, m10, wp.int64(wp.rint(a10 / total * wp_wall)) * units
                        )
                        wp.atomic_add(
                            wall_accumulator, m01, wp.int64(wp.rint(a01 / total * wp_wall)) * units
                        )
                        wp.atomic_add(
                            wall_accumulator, m11, wp.int64(wp.rint(a11 / total * wp_wall)) * units
                        )
                    col = jw
                    if accumulate != 0:
                        wp.atomic_add(see_columns, col, F64(n) * w_p)
                    base = slots[0] + wp.atomic_add(see_counter, 0, n)
                    thermal = params[P_THERMAL]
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
                            v = see_orient(
                                speed_k * cos_t,
                                speed_k * sin_t * wp.cos(phi),
                                speed_k * sin_t * wp.sin(phi),
                                code,
                            )
                        else:
                            v_n = thermal * wp.sqrt(F64(-2.0) * wp.log(u3))
                            rad = wp.sqrt(F64(-2.0) * wp.log(u4))
                            v = see_orient(
                                v_n,
                                thermal * rad * wp.cos(F64(6.283185307179586) * u5),
                                thermal * rad * wp.sin(F64(6.283185307179586) * u5),
                                code,
                            )
                        if d >= e_capacity:
                            wp.atomic_add(stats, STATS_OVERFLOW, F64(1.0))
                        else:
                            out_r[d] = r_e
                            out_z[d] = z_e
                            out_vr[d] = v[0]
                            out_vt[d] = v[1]
                            out_vz[d] = v[2]
                            out_alive[d] = 1
                            out_charge[d] = 1
                            out_weight[d] = w_p
                            em_w = electron_mass_weight * w_p
                            k_e = kinetic_energy(v[0], v[1], v[2], em_w)
                            emitted += F64(1.0)
                            back += F64(is_back)
                            ke += k_e
                            pz += em_w * v[2]
                            if accumulate != 0:
                                wp.atomic_add(see_column_energy, col, k_e)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(impact)), offset=STATS_SEE_IMPACTS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(yield_sum)), offset=STATS_SEE_YIELD_SUM)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(clamped)), offset=STATS_SEE_CLAMPED)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(emitted)), offset=emitted_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(back)), offset=STATS_SEE_BACKSCATTERED)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke)), offset=STATS_SEE_KE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz)), offset=STATS_SEE_PZ)

    @wp.kernel
    def cell_key_stretched_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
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
        keys: wp.array(dtype=wp.int64),
        values: wp.array(dtype=wp.int32),
    ):
        """Compute deterministic composite sort keys ``(i * nz + j) * 2^32 + p`` on a stretched mesh."""

        p = wp.tid()
        key = SORT_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp_stretched_cell_index_1d(r[p], F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                j = wp_stretched_cell_index_1d(z[p], z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                c = i * nz + j
                key = wp.int64(c) * SORT_CELL_STRIDE + wp.int64(p)
        keys[p] = key
        values[p] = p

    # -- Device scratch manager & high-level launch helpers --------------------

    class WarpFastAppendState:
        """Device scratch counters and radix-sort buffers for fast atomic append & cell sort."""

        def __init__(
            self,
            device: Any,
            *,
            enable_atomic_append: bool = False,
            enable_cell_sort: bool = False,
        ) -> None:
            self.device = device
            self.enable_atomic_append = bool(enable_atomic_append)
            self.enable_cell_sort = bool(enable_cell_sort)
            self.birth_counter = (
                wp.zeros(1, dtype=wp.int32, device=device) if self.enable_atomic_append else None
            )
            self.see_counter = (
                wp.zeros(1, dtype=wp.int32, device=device) if self.enable_atomic_append else None
            )
            self.sort_keys: Any = None
            self.sort_values: Any = None
            self.scratch_capacity = 0
            self.sort_launches = 0

        def reset_counters(self) -> None:
            if self.birth_counter is not None:
                self.birth_counter.zero_()
            if self.see_counter is not None:
                self.see_counter.zero_()

        def ensure_scratch(self, capacity: int) -> None:
            if not self.enable_cell_sort or capacity <= self.scratch_capacity:
                return
            self.scratch_capacity = int(capacity)
            dev = self.device
            # Warp radix_sort_pairs requires 2 * count storage for double-buffered ping-pong.
            self.sort_keys = wp.zeros(2 * self.scratch_capacity, dtype=wp.int64, device=dev)
            self.sort_values = wp.zeros(2 * self.scratch_capacity, dtype=wp.int32, device=dev)
            # Pre-reserve CUB per-stream radix-sort workspace on CUDA before any graph capture.
            if dev.is_cuda:
                with wp.ScopedDevice(dev):
                    wp.utils.radix_sort_pairs(self.sort_keys, self.sort_values, self.scratch_capacity)

    def launch_atomic_spawn(
        backend: Any,
        e_dim: int,
        *,
        accumulate: bool,
        birth_counter: Any = None,
    ) -> None:
        """Launch atomic-append MCC birth spawn + commit on ``backend`` (no prefix scan)."""

        if e_dim <= 0:
            return
        electrons = backend.species["e"]
        ions = backend.species["i"]
        grid = backend.masks.grid
        dev = backend.device
        counter = birth_counter
        if counter is None:
            if getattr(backend, "_fast_append", None) is None or backend._fast_append.birth_counter is None:
                raise PIC2DValidationError(
                    "launch_atomic_spawn requires fast_atomic_append=True or an explicit birth_counter"
                )
            counter = backend._fast_append.birth_counter
        if getattr(electrons, "weight_mult", None) is None:
            electrons.weight_mult = wp.ones(electrons.capacity, dtype=wp.float64, device=dev)
        if getattr(ions, "weight_mult", None) is None:
            ions.weight_mult = wp.ones(ions.capacity, dtype=wp.float64, device=dev)
        if getattr(backend, "stretched_active", False):
            sm = backend._stretched_mesh
            wp.launch(
                atomic_spawn_from_flags_stretched_kernel,
                dim=e_dim,
                inputs=[
                    backend.ionize,
                    backend.slots,
                    counter,
                    e_dim,
                    electrons.capacity,
                    ions.capacity,
                    electrons.r,
                    electrons.z,
                    backend.sec[0],
                    backend.sec[1],
                    backend.sec[2],
                    backend.ionv[0],
                    backend.ionv[1],
                    backend.ionv[2],
                    electrons.r,
                    electrons.z,
                    electrons.vr,
                    electrons.vt,
                    electrons.vz,
                    electrons.alive_flags,
                    electrons.charge_state,
                    ions.r,
                    ions.z,
                    ions.vr,
                    ions.vt,
                    ions.vz,
                    ions.alive_flags,
                    ions.charge_state,
                    electrons.weight_mult,
                    ions.weight_mult,
                    1 if getattr(backend, "weighted_particles", False) else 0,
                    backend.stats,
                    STATS_OVERFLOW,
                    sm.r_nodes,
                    sm.z_nodes,
                    sm.dr_cells,
                    sm.dz_cells,
                    sm.r_max,
                    sm.z_min,
                    sm.z_max,
                    sm.r_kind,
                    sm.r_strength,
                    sm.r_anchor,
                    sm.z_kind,
                    sm.z_strength,
                    sm.z_anchor,
                    backend.nr,
                    backend.nz,
                    FIXED_POINT_SCALE,
                    backend.acc_i,
                    1 if accumulate else 0,
                    backend.d_ion,
                ],
                device=dev,
            )
            wp.launch(
                atomic_spawn_commit_kernel,
                dim=1,
                inputs=[counter, backend.slots, electrons.capacity, ions.capacity],
                device=dev,
            )
            return
        wp.launch(
            atomic_spawn_from_flags_kernel,
            dim=e_dim,
            inputs=[
                backend.ionize,
                backend.slots,
                counter,
                e_dim,
                electrons.capacity,
                ions.capacity,
                electrons.r,
                electrons.z,
                backend.sec[0],
                backend.sec[1],
                backend.sec[2],
                backend.ionv[0],
                backend.ionv[1],
                backend.ionv[2],
                electrons.r,
                electrons.z,
                electrons.vr,
                electrons.vt,
                electrons.vz,
                electrons.alive_flags,
                electrons.charge_state,
                ions.r,
                ions.z,
                ions.vr,
                ions.vt,
                ions.vz,
                ions.alive_flags,
                ions.charge_state,
                electrons.weight_mult,
                ions.weight_mult,
                1 if getattr(backend, "weighted_particles", False) else 0,
                backend.stats,
                STATS_OVERFLOW,
                grid.dr_m,
                grid.dz_m,
                grid.geometry.z_min_m,
                backend.nr,
                backend.nz,
                FIXED_POINT_SCALE,
                backend.acc_i,
                1 if accumulate else 0,
                backend.d_ion,
            ],
            device=dev,
        )
        wp.launch(
            atomic_spawn_commit_kernel,
            dim=1,
            inputs=[counter, backend.slots, electrons.capacity, ions.capacity],
            device=dev,
        )

    def launch_see_atomic_append(
        backend: Any,
        species: Any,
        slot: int,
        dim: int,
        *,
        is_ion: bool,
        accumulate: bool,
        species_dt: float,
        see_counter: Any = None,
    ) -> None:
        """Issue fused single-pass atomic-append SEE emission + commit (no prefix scan)."""

        if dim <= 0:
            return
        config = backend.config
        grid = backend.masks.grid
        geometry = grid.geometry
        dev = backend.device
        electrons = backend.species["e"]
        hit = backend.see_hit_i if is_ion else backend.see_hit_e
        sp = backend.ion if is_ion else backend.electron
        emitted_slot = STATS_SEE_ION_EMITTED if is_ion else STATS_SEE_EMITTED
        counter = see_counter
        if counter is None:
            if getattr(backend, "_fast_append", None) is None or backend._fast_append.see_counter is None:
                raise PIC2DValidationError(
                    "launch_see_atomic_append requires fast_atomic_append=True or an explicit see_counter"
                )
            counter = backend._fast_append.see_counter
        if getattr(species, "weight_mult", None) is None:
            species.weight_mult = wp.ones(species.capacity, dtype=wp.float64, device=dev)
        if getattr(electrons, "weight_mult", None) is None:
            electrons.weight_mult = wp.ones(electrons.capacity, dtype=wp.float64, device=dev)
        ec_g = 2 if ((not is_ion) and getattr(backend, "exact_ecsim_active", False)) else (1 if getattr(backend, "ec_gather_active", False) else 0)
        if getattr(backend, "stretched_active", False):
            sm = backend._stretched_mesh
            wp.launch(
                see_atomic_append_stretched_kernel,
                dim=padded_dim(dim, PARTICLE_BLOCK),
                block_dim=PARTICLE_BLOCK,
                inputs=[
                    species.r,
                    species.z,
                    species.vr,
                    species.vt,
                    species.vz,
                    hit,
                    backend.slots,
                    slot,
                    counter,
                    electrons.capacity,
                    backend.e_r,
                    backend.e_z,
                    backend.b_r,
                    backend.b_z,
                    sm.r_nodes,
                    sm.z_nodes,
                    sm.dr_cells,
                    sm.dz_cells,
                    sm.r_max,
                    sm.z_min,
                    sm.z_max,
                    sm.r_kind,
                    sm.r_strength,
                    sm.r_anchor,
                    sm.z_kind,
                    sm.z_strength,
                    sm.z_anchor,
                    backend.nr,
                    backend.nz,
                    backend.plasma_cell,
                    backend.plasma_node,
                    sp.charge_c,
                    sp.mass_kg,
                    sp.macro_weight,
                    species_dt,
                    1 if is_ion else 0,
                    backend.see_params,
                    backend.seed_table,
                    backend.step_counter,
                    FIXED_POINT_SCALE,
                    backend.acc_wall,
                    electrons.r,
                    electrons.z,
                    electrons.vr,
                    electrons.vt,
                    electrons.vz,
                    electrons.alive_flags,
                    electrons.charge_state,
                    species.weight_mult,
                    electrons.weight_mult,
                    1 if getattr(backend, "weighted_particles", False) else 0,
                    backend.stats,
                    emitted_slot,
                    ELECTRON_MASS_KG * config.macro_weight,
                    1 if accumulate else 0,
                    backend.d_see_e,
                    backend.d_see_energy,
                    dim,
                    backend.phi,
                    backend.tsc_fold_map,
                    ec_g,
                    int(getattr(backend, "shape_order", 1)),
                    int(getattr(backend, "pusher_mode_int", 0)),
                ],
                device=dev,
            )
            wp.launch(
                see_atomic_commit_kernel,
                dim=1,
                inputs=[counter, backend.slots, electrons.capacity],
                device=dev,
            )
            return
        wp.launch(
            see_atomic_append_kernel,
            dim=padded_dim(dim, PARTICLE_BLOCK),
            block_dim=PARTICLE_BLOCK,
            inputs=[
                species.r,
                species.z,
                species.vr,
                species.vt,
                species.vz,
                hit,
                backend.slots,
                slot,
                counter,
                electrons.capacity,
                backend.e_r,
                backend.e_z,
                backend.b_r,
                backend.b_z,
                grid.dr_m,
                grid.dz_m,
                geometry.z_min_m,
                backend.nr,
                backend.nz,
                backend.plasma_cell,
                backend.plasma_node,
                sp.charge_c,
                sp.mass_kg,
                sp.macro_weight,
                species_dt,
                1 if is_ion else 0,
                backend.see_params,
                backend.seed_table,
                backend.step_counter,
                FIXED_POINT_SCALE,
                backend.acc_wall,
                electrons.r,
                electrons.z,
                electrons.vr,
                electrons.vt,
                electrons.vz,
                electrons.alive_flags,
                electrons.charge_state,
                species.weight_mult,
                electrons.weight_mult,
                1 if getattr(backend, "weighted_particles", False) else 0,
                backend.stats,
                emitted_slot,
                ELECTRON_MASS_KG * config.macro_weight,
                1 if accumulate else 0,
                backend.d_see_e,
                backend.d_see_energy,
                dim,
                backend.phi,
                backend.tsc_fold_map,
                2 if ((not is_ion) and getattr(backend, "exact_ecsim_active", False)) else (1 if getattr(backend, "ec_gather_active", False) else 0),
                int(getattr(backend, "shape_order", 1)),
                int(getattr(backend, "pusher_mode_int", 0)),
            ],
            device=dev,
        )
        wp.launch(
            see_atomic_commit_kernel,
            dim=1,
            inputs=[counter, backend.slots, electrons.capacity],
            device=dev,
        )

    def sort_species_by_cell(
        species: Any,
        slots: Any,
        slot: int,
        dim: int,
        *,
        dr_m: float,
        dz_m: float,
        z_min_m: float,
        nr: int,
        nz: int,
        device: Any,
        sort_keys: Any = None,
        sort_values: Any = None,
        tmp: list[Any] | tuple[Any, ...] | None = None,
        tmp_alive: Any = None,
        tmp_charge: Any = None,
        tmp_weight: Any = None,
        stretched_mesh: Any = None,
    ) -> None:
        """Compact and spatially cell-sort one ``DeviceSpecies`` in place by ``i * nz + j``.

        Zero host syncs; preserves the device array pointers on ``species`` so captured
        CUDA step graphs remain valid.
        """

        dim_i = int(dim)
        if dim_i <= 0:
            return
        if species.charge_state is None:
            species.charge_state = wp.ones(species.capacity, dtype=wp.int32, device=device)
        if getattr(species, "weight_mult", None) is None:
            species.weight_mult = wp.ones(species.capacity, dtype=wp.float64, device=device)
        if sort_keys is None or sort_keys.shape[0] < 2 * dim_i:
            sort_keys = wp.zeros(2 * dim_i, dtype=wp.int64, device=device)
        if sort_values is None or sort_values.shape[0] < 2 * dim_i:
            sort_values = wp.zeros(2 * dim_i, dtype=wp.int32, device=device)
        if tmp is None:
            tmp = [wp.zeros(dim_i, dtype=wp.float64, device=device) for _ in range(5)]
        if tmp_alive is None:
            tmp_alive = wp.zeros(dim_i, dtype=wp.int32, device=device)
        if tmp_charge is None:
            tmp_charge = wp.ones(dim_i, dtype=wp.int32, device=device)
        if tmp_weight is None:
            tmp_weight = wp.ones(dim_i, dtype=wp.float64, device=device)

        if stretched_mesh is not None:
            sm = stretched_mesh
            wp.launch(
                cell_key_stretched_kernel,
                dim=dim_i,
                inputs=[
                    species.r,
                    species.z,
                    species.alive_flags,
                    slots,
                    slot,
                    sm.r_nodes,
                    sm.z_nodes,
                    sm.r_max,
                    sm.z_min,
                    sm.z_max,
                    sm.r_kind,
                    sm.r_strength,
                    sm.r_anchor,
                    sm.z_kind,
                    sm.z_strength,
                    sm.z_anchor,
                    int(nr),
                    int(nz),
                    sort_keys,
                    sort_values,
                ],
                device=device,
            )
        else:
            wp.launch(
                cell_key_kernel,
                dim=dim_i,
                inputs=[
                    species.r,
                    species.z,
                    species.alive_flags,
                    slots,
                    slot,
                    float(dr_m),
                    float(dz_m),
                    float(z_min_m),
                    int(nr),
                    int(nz),
                    sort_keys,
                    sort_values,
                ],
                device=device,
            )
        with wp.ScopedDevice(device):
            wp.utils.radix_sort_pairs(sort_keys, sort_values, dim_i)
        wp.launch(
            gather_sorted_particles_kernel,
            dim=dim_i,
            inputs=[
                sort_keys,
                sort_values,
                species.r,
                species.z,
                species.vr,
                species.vt,
                species.vz,
                species.charge_state,
                species.weight_mult,
                tmp[0],
                tmp[1],
                tmp[2],
                tmp[3],
                tmp[4],
                tmp_alive,
                tmp_charge,
                tmp_weight,
            ],
            device=device,
        )
        wp.launch(
            sorted_alive_count_kernel,
            dim=1,
            inputs=[sort_keys, dim_i, slots, slot],
            device=device,
        )
        wp.launch(
            copy_back_particles_kernel,
            dim=dim_i,
            inputs=[
                slots,
                slot,
                tmp[0],
                tmp[1],
                tmp[2],
                tmp[3],
                tmp[4],
                tmp_charge,
                tmp_weight,
                species.r,
                species.z,
                species.vr,
                species.vt,
                species.vz,
                species.alive_flags,
                species.charge_state,
                species.weight_mult,
            ],
            device=device,
        )

    def launch_sort_species_by_cell(backend: Any, species: Any, slot: int, dim: int) -> None:
        """Sort one species on ``backend`` using its preallocated scratch buffers."""

        dim_i = int(dim)
        if dim_i <= 0:
            return
        fast = getattr(backend, "_fast_append", None)
        if fast is None or not fast.enable_cell_sort:
            raise PIC2DValidationError(
                "launch_sort_species_by_cell requires particle_sort_interval > 0"
            )
        fast.ensure_scratch(max(dim_i, species.capacity))
        grid = backend.masks.grid
        sort_species_by_cell(
            species,
            backend.slots,
            slot,
            dim_i,
            dr_m=grid.dr_m,
            dz_m=grid.dz_m,
            z_min_m=grid.geometry.z_min_m,
            nr=backend.nr,
            nz=backend.nz,
            device=backend.device,
            sort_keys=fast.sort_keys,
            sort_values=fast.sort_values,
            tmp=backend.tmp,
            tmp_alive=backend.tmp_alive,
            tmp_charge=backend.tmp_charge,
            tmp_weight=getattr(backend, "tmp_weight", None),
            stretched_mesh=getattr(backend, "_stretched_mesh", None) if getattr(backend, "stretched_active", False) else None,
        )
        fast.sort_launches += 1


__all__ = [
    "compute_cell_keys_cpu",
    "sort_particles_by_cell_cpu",
]
if wp is not None:
    __all__.extend(
        [
            "SORT_CELL_STRIDE",
            "SORT_SENTINEL",
            "WarpFastAppendState",
            "atomic_append_births_kernel",
            "atomic_spawn_commit_kernel",
            "atomic_spawn_from_flags_kernel",
            "cell_key_kernel",
            "copy_back_particles_kernel",
            "gather_sorted_particles_kernel",
            "launch_atomic_spawn",
            "launch_see_atomic_append",
            "launch_sort_species_by_cell",
            "see_atomic_append_kernel",
            "see_atomic_commit_kernel",
            "sort_species_by_cell",
            "sorted_alive_count_kernel",
        ]
    )
