# ruff: noqa: SIM102  (nested single-condition ifs are kept deliberately inside the Warp kernels: one comparison per branch)
"""Warp kernels of the v2.4.0 Coulomb stage (``coulomb_v1``), shared by the Warp CPU and CUDA backends.

Design (physics contract = ``coulomb.py``, the numpy reference):

* PAIRING WITHOUT REORDERING.  The base RNG contract of this code keys every per-particle random stream (MCC,
  anomalous scattering, ion MCC, SEE) on the particle's SLOT index, so physically sorting the particle arrays
  would change every draw and break the bitwise replay of the recorded runs.  The stage therefore builds, per
  cycle, a cell-sorted PERMUTATION of the alive slots (``sorted[g]`` = slot at sorted position ``g``) and pairs
  through it; the particle arrays are never moved.  With Coulomb off nothing here runs and every configuration
  replays bitwise; with it on, the stage's own draws come from the dedicated seed-table stream (id 6, column 5).
* EXACT-ORDER PERMUTATION SORT (default ``ordering_mode="radix"``).  ``coulomb_radix_key_kernel`` writes a unique
  positive int64 composite key ``cell_id * 2^32 + original_slot`` for every alive slot and ``INT64_MAX`` for
  inactive/out-of-bounds slots, with ``values[p] = p``.  ``wp.utils.radix_sort_pairs`` sorts the ``2 * capacity``
  key/value arrays in linear time, producing the exact ``(cell_id, original_slot)`` order; ``coulomb_radix_unpack_kernel``
  writes ``sorted_slots`` and ``cell_of_sorted``; and ``coulomb_radix_starts_kernel`` reconstructs the cell ``starts``
  array by binary search over the sorted keys with zero atomics and zero host syncs.  The legacy quadratic counting-sort
  + within-cell rank path (``coulomb_cell_kernel`` / ``coulomb_scatter_kernel`` / ``coulomb_rank_kernel``,
  ``ordering_mode="rank"``) is retained as an exact-parity comparator.  Both produce bitwise-identical ``sorted_slots``,
  ``cell_of_sorted``, and ``starts`` arrays, so the graph replays direct launches bitwise and the same seed replays the
  same run.
* ``prepare_kernel`` (one thread per cell, sequential over the segment): the cell moments (count, temperature)
  for the Coulomb logarithm and the field density, the Fisher-Yates shuffle of the segment (random Takizuka-Abe
  partners; keyed on the cell index) and the electron-ion pairing shift of the cell.
* ``like_kernel`` (one thread per sorted position; the first member of each pair collides it): consecutive
  pairs of the shuffled segment, the Takizuka-Abe triplet for an odd count (one thread runs its three
  half-step sub-collisions sequentially, so no two threads touch the same particle).
* ``unlike_kernel`` (one thread per sorted ION position): the ion's electrons are the cell electrons
  ``l = l0 + m N_i`` with ``l0 = (i - shift) mod N_i``; the thread collides them sequentially against its ion
  (an electron belongs to exactly one ion, so no races), each at the field density ``n_i`` - every electron
  gets one collision, the ions ``N_e / N_i`` on average (both rates physical).
* Collision kinematics, deflection parameter, Nanbu angle and Coulomb logarithms are the ``wp.func`` ports of
  ``coulomb.py``; the pair conserves momentum and classical energy to round-off.  Tallies (pair counts, sum of
  ``s``, large-``s`` pairs, sum of ln Lambda, the relativistic pair energy change ``ke_coulomb_j`` and
  ``pz_coulomb``) are tile-reduced per block into the stage's own statistics array (float atomics: round-off
  order, diagnostics only - the particle state is deterministic); per-cell window sums feed the maps.

Every launch has a fixed shape (the array capacities / the cell count) and reads only device arrays, so the whole
stage is CUDA-graph capturable (``counts.zero_()`` + the scan are the same operations the MCC spawn uses).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from .coulomb import COULOMB_KEYS, CoulombConfig, cell_maps_to_nodes, cell_volumes_m3
from .mesh import MeshMasks
from .models import Grid2D, ParticleArrays, PIC2DValidationError, Species2D

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

COULOMB_STREAM = 5      # 6th per-step seed-table column (0 MCC, 1 injection, 2 anomalous, 3 ion-neutral MCC, 4 SEE, 5 Coulomb)

# statistics slots of the stage's own float64 array (read and zeroed at every host sync)
CS_EE_PAIRS, CS_EE_S, CS_EE_LARGE, CS_EE_LNL = 0, 1, 2, 3
CS_EI_PAIRS, CS_EI_S, CS_EI_LARGE, CS_EI_LNL = 4, 5, 6, 7
CS_II_PAIRS, CS_II_S, CS_II_LARGE, CS_II_LNL = 8, 9, 10, 11
CS_PZ = 12
CS_KE = 13
CS_E_CYCLES = 14
CS_I_CYCLES = 15
CS_CYCLES = 16
CS_SIZE = 17
CS_KEYS = {
    "coulomb_ee_pairs": CS_EE_PAIRS, "coulomb_ee_s_sum": CS_EE_S, "coulomb_ee_large_s": CS_EE_LARGE, "coulomb_ee_lnl_sum": CS_EE_LNL,
    "coulomb_ei_pairs": CS_EI_PAIRS, "coulomb_ei_s_sum": CS_EI_S, "coulomb_ei_large_s": CS_EI_LARGE, "coulomb_ei_lnl_sum": CS_EI_LNL,
    "coulomb_ii_pairs": CS_II_PAIRS, "coulomb_ii_s_sum": CS_II_S, "coulomb_ii_large_s": CS_II_LARGE, "coulomb_ii_lnl_sum": CS_II_LNL,
    "pz_coulomb": CS_PZ, "ke_coulomb_j": CS_KE, "coulomb_electron_cycles": CS_E_CYCLES, "coulomb_ion_cycles": CS_I_CYCLES,
    "coulomb_cycles": CS_CYCLES,
}
assert set(CS_KEYS) == set(COULOMB_KEYS)

# Coulomb-logarithm kinds of the device function
LNL_EE, LNL_EI, LNL_II = 0, 1, 2


if wp is not None:
    from .warp_backend import F64, PARTICLE_BLOCK, kinetic_energy, padded_dim

    F32 = wp.float32
    vec4d = wp.types.vector(length=4, dtype=wp.float64)

    @wp.func
    def coulomb_log_device(kind: int, density: F64, temperature_ev: F64, fixed: F64, floor: F64) -> F64:
        """NRL Coulomb logarithms (n in cm^-3 inside, T in eV) with the floor; ``fixed > 0`` overrides (tests)."""

        if fixed > F64(0.0):
            return fixed
        n = wp.max(density * F64(1.0e-6), F64(1.0e-300))
        t = wp.max(temperature_ev, F64(1.0e-300))
        value = F64(0.0)
        if kind == 0:
            value = F64(23.5) - wp.log(wp.sqrt(n) * wp.pow(t, F64(-1.25))) - wp.sqrt(F64(1.0e-5) + (wp.log(t) - F64(2.0)) * (wp.log(t) - F64(2.0)) / F64(16.0))
        elif kind == 1:
            if t < F64(10.0):
                value = F64(23.0) - wp.log(wp.sqrt(n) * wp.pow(t, F64(-1.5)))
            else:
                value = F64(24.0) - wp.log(wp.sqrt(n) / t)
        else:
            value = F64(23.0) - wp.log(wp.sqrt(F64(2.0) * n / t) / t)
        return wp.max(value, floor)

    @wp.func
    def nanbu_cos_chi_device(s: F64, u: F64) -> F64:
        """``cos chi`` of Nanbu's cumulative angle (same branches as ``coulomb.nanbu_cos_chi``)."""

        uu = wp.clamp(u, F64(1.0e-30), F64(1.0))
        if s >= F64(6.0):
            return F64(2.0) * uu - F64(1.0)
        inv_a = F64(0.0)
        if s < F64(0.2):
            inv_a = F64(1.0) - wp.exp(-s)
            return wp.clamp(F64(1.0) + inv_a * wp.log(uu), F64(-1.0), F64(1.0))
        if s < F64(3.0):
            inv_a = F64(0.0056958) + s * (F64(0.9560202) + s * (F64(-0.508139) + s * (F64(0.47913906) + s * (F64(-0.12788975) + s * F64(0.02389567)))))
        else:
            inv_a = wp.exp(s) / F64(3.0)
        a = F64(1.0) / inv_a
        return wp.clamp(inv_a * wp.log(wp.exp(-a) + F64(2.0) * uu * wp.sinh(a)), F64(-1.0), F64(1.0))

    @wp.func
    def collide_pair(
        pa: int, vr_a: wp.array(dtype=F64), vt_a: wp.array(dtype=F64), vz_a: wp.array(dtype=F64),
        pb: int, vr_b: wp.array(dtype=F64), vt_b: wp.array(dtype=F64), vz_b: wp.array(dtype=F64),
        mass_a: F64, mass_b: F64, factor: F64, dt: F64, weight: F64, u1: F64, u2: F64,
    ) -> vec4d:
        """One binary collision (Takizuka-Abe kinematics, Nanbu angle).  ``factor`` = ``(lnL / 4 pi) (q_a q_b / eps0 m_ab)^2 n_field``
        so ``s = factor dt / g^3``.  Writes both velocities; returns (s, W dpz, W dKE_rel, 1) or zeros for a zero relative speed."""

        ax = vr_a[pa]
        ay = vt_a[pa]
        az = vz_a[pa]
        bx = vr_b[pb]
        by = vt_b[pb]
        bz = vz_b[pb]
        ux = ax - bx
        uy = ay - by
        uz = az - bz
        g2 = ux * ux + uy * uy + uz * uz
        if g2 <= F64(0.0):
            return vec4d(F64(0.0), F64(0.0), F64(0.0), F64(0.0))
        g = wp.sqrt(g2)
        s = factor * dt / (g2 * g)
        cos_chi = nanbu_cos_chi_device(s, u1)
        sin_chi = wp.sqrt(wp.max(F64(1.0) - cos_chi * cos_chi, F64(0.0)))
        one_minus = F64(1.0) - cos_chi
        phi = F64(6.283185307179586) * u2
        cos_phi = wp.cos(phi)
        sin_phi = wp.sin(phi)
        u_perp = wp.sqrt(ux * ux + uy * uy)
        dux = F64(0.0)
        duy = F64(0.0)
        duz = F64(0.0)
        if u_perp > F64(0.0):
            inv = F64(1.0) / u_perp
            dux = (ux * inv) * uz * sin_chi * cos_phi - (uy * inv) * g * sin_chi * sin_phi - ux * one_minus
            duy = (uy * inv) * uz * sin_chi * cos_phi + (ux * inv) * g * sin_chi * sin_phi - uy * one_minus
            duz = -u_perp * sin_chi * cos_phi - uz * one_minus
        else:
            dux = g * sin_chi * cos_phi
            duy = g * sin_chi * sin_phi
            duz = -uz * one_minus
        total = mass_a + mass_b
        fa = mass_b / total
        fb = mass_a / total
        ke_before = kinetic_energy(ax, ay, az, mass_a * weight) + kinetic_energy(bx, by, bz, mass_b * weight)
        ax2 = ax + fa * dux
        ay2 = ay + fa * duy
        az2 = az + fa * duz
        bx2 = bx - fb * dux
        by2 = by - fb * duy
        bz2 = bz - fb * duz
        vr_a[pa] = ax2
        vt_a[pa] = ay2
        vz_a[pa] = az2
        vr_b[pb] = bx2
        vt_b[pb] = by2
        vz_b[pb] = bz2
        ke_after = kinetic_energy(ax2, ay2, az2, mass_a * weight) + kinetic_energy(bx2, by2, bz2, mass_b * weight)
        dpz = weight * (mass_a * (az2 - az) + mass_b * (bz2 - bz))
        return vec4d(s, dpz, ke_after - ke_before, F64(1.0))

    # ------------------------------------------------------------------ cell sort (permutation only)
    RADIX_SENTINEL = wp.constant(wp.int64(9223372036854775807))
    RADIX_CELL_STRIDE = wp.constant(wp.int64(4294967296))
    RADIX_CELL_SHIFT = wp.constant(wp.int64(32))

    @wp.func
    def coulomb_hash32(seed: wp.int32, salt: wp.int32, pid: wp.int32) -> wp.uint32:
        """Stateless bijective 32-bit SplitMix32 / Murmur3 fmix32 mixer for uniform in-cell shuffling.

        For fixed ``(seed, salt)``, every step is invertible mod 2^32, so distinct particle slot indices ``pid``
        produce strictly unique 32-bit hashes with uniform dispersion and zero hash collisions.
        """

        h = wp.uint32(pid) * wp.uint32(2654435761)
        h = h ^ (wp.uint32(seed) * wp.uint32(2246822519))
        h = h ^ (wp.uint32(salt) * wp.uint32(3266489917))
        h = h ^ (h >> wp.uint32(16))
        h = h * wp.uint32(2246822507)
        h = h ^ (h >> wp.uint32(13))
        h = h * wp.uint32(3266489909)
        h = h ^ (h >> wp.uint32(16))
        return h

    @wp.kernel
    def coulomb_radix_key_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
    ):
        # Positive int64 composite key = cell_id * 2^32 + original_slot (unique, < INT64_MAX for any int32 cell/slot);
        # inactive and out-of-bounds slots receive INT64_MAX so they sort strictly after all live entries.
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp.clamp(int(wp.floor(r[p] / dr)), 0, nr - 1)
                j = wp.clamp(int(wp.floor((z[p] - z_min) / dz)), 0, nz - 1)
                c = i * nz + j
                key = wp.int64(c) * RADIX_CELL_STRIDE + wp.int64(p)
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_radix_hash_key_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32),
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
    ):
        # Zero-pass hash-shuffle key: (int64(cell_id) << 32) | int64(uint64(hash32(seed, step, pid))).
        # Warp 1.14 radix_sort_pairs operates on signed int64 keys: cell_id >= 0 keeps bit 63 clear, low 32 bits carry
        # the full unsigned 32-bit bijective hash, and dead/OOB slots receive INT64_MAX (strictly > all live keys).
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp.clamp(int(wp.floor(r[p] / dr)), 0, nr - 1)
                j = wp.clamp(int(wp.floor((z[p] - z_min) / dz)), 0, nz - 1)
                c = i * nz + j
                step_idx = counter[0]
                seed = seed_table[seed_streams * step_idx + stream_column]
                h = coulomb_hash32(seed, step_idx * 2 + slot, p)
                key = (wp.int64(c) << RADIX_CELL_SHIFT) | wp.int64(wp.uint64(h))
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_radix_hash_key_moments_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32),
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
        sum_vr: wp.array(dtype=F64), sum_vt: wp.array(dtype=F64), sum_vz: wp.array(dtype=F64), sum_v2: wp.array(dtype=F64),
    ):
        # Fused hash-shuffle key generation + particle-parallel cell velocity moment accumulation (coalesced reads;
        # eliminates both the serial per-cell Fisher-Yates shuffle and the serial per-cell moment loop).
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp.clamp(int(wp.floor(r[p] / dr)), 0, nr - 1)
                j = wp.clamp(int(wp.floor((z[p] - z_min) / dz)), 0, nz - 1)
                c = i * nz + j
                step_idx = counter[0]
                seed = seed_table[seed_streams * step_idx + stream_column]
                h = coulomb_hash32(seed, step_idx * 2 + slot, p)
                key = (wp.int64(c) << RADIX_CELL_SHIFT) | wp.int64(wp.uint64(h))
                a = vr[p]
                b = vt[p]
                d = vz[p]
                wp.atomic_add(sum_vr, c, a)
                wp.atomic_add(sum_vt, c, b)
                wp.atomic_add(sum_vz, c, d)
                wp.atomic_add(sum_v2, c, a * a + b * b + d * d)
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_radix_unpack_kernel(
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
        sorted_slots: wp.array(dtype=wp.int32), cell_of_sorted: wp.array(dtype=wp.int32),
    ):
        g = wp.tid()
        k = keys[g]
        if k < RADIX_SENTINEL:
            sorted_slots[g] = values[g]
            cell_of_sorted[g] = int(k >> RADIX_CELL_SHIFT)

    @wp.kernel
    def coulomb_radix_starts_kernel(
        keys: wp.array(dtype=wp.int64), dim: int, starts: wp.array(dtype=wp.int32),
    ):
        # One thread per cell boundary c in [0, n_cells]: lower_bound in sorted keys[0:dim] for cell_id >= c.
        # For c == n_cells, target = n_cells * 2^32 < INT64_MAX lands at the first sentinel, giving starts[n_cells] = n_live.
        c = wp.tid()
        target = wp.int64(c) * RADIX_CELL_STRIDE
        lo = int(0)      # noqa: UP018, RUF046  (Warp: dynamic loop variable)
        hi = int(dim)
        while lo < hi:
            mid = lo + ((hi - lo) >> 1)
            if keys[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        starts[c] = lo

    @wp.kernel
    def coulomb_cell_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        cell: wp.array(dtype=wp.int32), pos: wp.array(dtype=wp.int32), counts: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        c = -1
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp.clamp(int(wp.floor(r[p] / dr)), 0, nr - 1)
                j = wp.clamp(int(wp.floor((z[p] - z_min) / dz)), 0, nz - 1)
                c = i * nz + j
        cell[p] = c
        if c >= 0:
            pos[p] = wp.atomic_add(counts, c, 1)

    @wp.kernel
    def coulomb_scatter_kernel(cell: wp.array(dtype=wp.int32), pos: wp.array(dtype=wp.int32), starts: wp.array(dtype=wp.int32),
                               tmp: wp.array(dtype=wp.int32)):
        p = wp.tid()
        c = cell[p]
        if c >= 0:
            tmp[starts[c] + pos[p]] = p

    @wp.kernel
    def coulomb_rank_kernel(cell: wp.array(dtype=wp.int32), starts: wp.array(dtype=wp.int32), tmp: wp.array(dtype=wp.int32),
                            sorted_slots: wp.array(dtype=wp.int32), cell_of_sorted: wp.array(dtype=wp.int32)):
        # rank = number of same-cell alive slots with a smaller slot index: the segment order is the slot order,
        # independent of the atomic arrival order of coulomb_cell_kernel (deterministic replay)
        p = wp.tid()
        c = cell[p]
        if c >= 0:
            base = starts[c]
            end = starts[c + 1]
            rank = int(0)      # noqa: UP018, RUF046  (Warp: a variable mutated in a dynamic loop is declared dynamic)
            for k in range(base, end):
                if tmp[k] < p:
                    rank += 1
            sorted_slots[base + rank] = p
            cell_of_sorted[base + rank] = c

    @wp.kernel
    def coulomb_prepare_kernel(
        starts: wp.array(dtype=wp.int32), sorted_slots: wp.array(dtype=wp.int32),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64), mass: F64, weight: F64,
        cell_volume_r: wp.array(dtype=F64), nz: int, min_temperature_ev: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        shuffle: int, cell_density: wp.array(dtype=F64), cell_temperature: wp.array(dtype=F64), shift_u: wp.array(dtype=F64),
        accumulate: int, dt_c: F64, window_seconds: wp.array(dtype=F64),
    ):
        # one thread per cell: moments over the segment in sorted order (deterministic), Fisher-Yates shuffle of the
        # segment (random Takizuka-Abe partners), the electron-ion pairing shift draw, the electron-seconds window sum
        c = wp.tid()
        base = starts[c]
        n = starts[c + 1] - base
        sr = F64(0.0)
        st = F64(0.0)
        sz = F64(0.0)
        s2 = F64(0.0)
        for k in range(base, base + n):
            p = sorted_slots[k]
            a = vr[p]
            b = vt[p]
            d = vz[p]
            sr += a
            st += b
            sz += d
            s2 += a * a + b * b + d * d
        temperature = min_temperature_ev
        if n > 0:
            inv = F64(1.0) / F64(n)
            variance = s2 * inv - (sr * sr + st * st + sz * sz) * inv * inv
            temperature = wp.max(mass * wp.max(variance, F64(0.0)) / (F64(3.0) * F64(1.602176634e-19)), min_temperature_ev)
        cell_temperature[c] = temperature
        i = c / nz
        cell_density[c] = F64(n) * weight / cell_volume_r[i]
        seed = seed_table[seed_streams * counter[0] + stream_column]
        rng = wp.rand_init(seed, key_offset + c)
        if shuffle != 0:
            if n >= 2:
                for m in range(n - 1):
                    k = n - 1 - m
                    j = int(F64(wp.randf(rng)) * F64(k + 1))
                    j = wp.min(j, k)
                    ia = base + k
                    ib = base + j
                    swap = sorted_slots[ia]
                    sorted_slots[ia] = sorted_slots[ib]
                    sorted_slots[ib] = swap
        shift_u[c] = F64(wp.randf(rng))
        if accumulate != 0:
            window_seconds[c] = window_seconds[c] + F64(n) * dt_c

    @wp.kernel
    def coulomb_cycle_kernel(starts_e: wp.array(dtype=wp.int32), starts_i: wp.array(dtype=wp.int32), n_cells: int, stats: wp.array(dtype=F64)):
        stats[CS_E_CYCLES] = stats[CS_E_CYCLES] + F64(starts_e[n_cells])
        stats[CS_I_CYCLES] = stats[CS_I_CYCLES] + F64(starts_i[n_cells])
        stats[CS_CYCLES] = stats[CS_CYCLES] + F64(1.0)

    # ------------------------------------------------------------------ collisions
    @wp.kernel
    def coulomb_like_kernel(
        starts: wp.array(dtype=wp.int32), sorted_slots: wp.array(dtype=wp.int32), cell_of_sorted: wp.array(dtype=wp.int32), n_cells: int,
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64), mass: F64, charge: F64, weight: F64,
        cell_density: wp.array(dtype=F64), cell_temperature: wp.array(dtype=F64), lnl_kind: int, lnl_fixed: F64, lnl_floor: F64, dt_c: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        stats: wp.array(dtype=F64), slot_base: int, accumulate: int, window_s: wp.array(dtype=F64), window_pairs: wp.array(dtype=F64),
    ):
        # one thread per sorted position g; the first member of a pair performs it.  Even segment: (0,1), (2,3), ...;
        # odd segment: the triplet (0,1), (0,2), (1,2) with dt_c / 2 by the thread of member 0, then (3,4), (5,6), ...
        g = wp.tid()
        pairs = F64(0.0)
        s_sum = F64(0.0)
        large = F64(0.0)
        lnl_sum = F64(0.0)
        dpz = F64(0.0)
        dke = F64(0.0)
        total = starts[n_cells]
        if g < total:
            c = cell_of_sorted[g]
            base = starts[c]
            n = starts[c + 1] - base
            local = g - base
            mode = int(0)      # noqa: UP018, RUF046  (dynamic: 0 nothing, 1 full-step pair (g, g+1), 2 triplet)
            if n >= 2:
                if n % 2 == 0:
                    if local % 2 == 0:
                        mode = 1
                else:
                    if local == 0:
                        mode = 2
                    elif local >= 3:
                        if (local - 3) % 2 == 0:
                            mode = 1
            if mode != 0:
                density = cell_density[c]
                lnl = coulomb_log_device(lnl_kind, density, cell_temperature[c], lnl_fixed, lnl_floor)
                reduced = mass * F64(0.5)
                q2 = charge * charge / (F64(8.8541878128e-12) * reduced)
                factor = lnl / (F64(4.0) * F64(3.141592653589793)) * q2 * q2 * density
                seed = seed_table[seed_streams * counter[0] + stream_column]
                rng = wp.rand_init(seed, key_offset + g)
                if mode == 1:
                    u1 = F64(wp.randf(rng))
                    u2 = F64(wp.randf(rng))
                    out = collide_pair(sorted_slots[g], vr, vt, vz, sorted_slots[g + 1], vr, vt, vz, mass, mass, factor, dt_c, weight, u1, u2)
                    pairs += out[3]
                    s_sum += out[0]
                    if out[0] > F64(1.0):
                        large += F64(1.0)
                    lnl_sum += lnl * out[3]
                    dpz += out[1]
                    dke += out[2]
                    if accumulate != 0:
                        if out[3] > F64(0.0):
                            wp.atomic_add(window_s, c, out[0])
                            wp.atomic_add(window_pairs, c, F64(1.0))
                else:
                    half = F64(0.5) * dt_c
                    p0 = sorted_slots[g]
                    p1 = sorted_slots[g + 1]
                    p2 = sorted_slots[g + 2]
                    for sub in range(3):
                        pa = p0
                        pb = p1
                        if sub == 1:
                            pb = p2
                        elif sub == 2:
                            pa = p1
                            pb = p2
                        u1 = F64(wp.randf(rng))
                        u2 = F64(wp.randf(rng))
                        out = collide_pair(pa, vr, vt, vz, pb, vr, vt, vz, mass, mass, factor, half, weight, u1, u2)
                        pairs += out[3]
                        s_sum += out[0]
                        if out[0] > F64(1.0):
                            large += F64(1.0)
                        lnl_sum += lnl * out[3]
                        dpz += out[1]
                        dke += out[2]
                        if accumulate != 0:
                            if out[3] > F64(0.0):
                                wp.atomic_add(window_s, c, out[0])
                                wp.atomic_add(window_pairs, c, F64(1.0))
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pairs)), offset=slot_base)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(s_sum)), offset=slot_base + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(large)), offset=slot_base + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(lnl_sum)), offset=slot_base + 3)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=CS_PZ)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dke)), offset=CS_KE)

    @wp.kernel
    def coulomb_unlike_kernel(
        starts_e: wp.array(dtype=wp.int32), sorted_e: wp.array(dtype=wp.int32),
        starts_i: wp.array(dtype=wp.int32), sorted_i: wp.array(dtype=wp.int32), cell_of_sorted_i: wp.array(dtype=wp.int32), n_cells: int,
        e_vr: wp.array(dtype=F64), e_vt: wp.array(dtype=F64), e_vz: wp.array(dtype=F64),
        i_vr: wp.array(dtype=F64), i_vt: wp.array(dtype=F64), i_vz: wp.array(dtype=F64),
        mass_e: F64, mass_i: F64, charge_e: F64, charge_i: F64, weight: F64,
        cell_density_e: wp.array(dtype=F64), cell_temperature_e: wp.array(dtype=F64), cell_density_i: wp.array(dtype=F64),
        shift_u: wp.array(dtype=F64), lnl_fixed: F64, lnl_floor: F64, dt_c: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        stats: wp.array(dtype=F64), accumulate: int, window_s: wp.array(dtype=F64), window_pairs: wp.array(dtype=F64),
    ):
        # one thread per sorted ION position: its electrons are l = l0 + m N_i (l0 = (i_local - shift) mod N_i), collided
        # sequentially against this ion at the field density n_i (every electron once; the ions N_e / N_i times on average)
        gi = wp.tid()
        pairs = F64(0.0)
        s_sum = F64(0.0)
        large = F64(0.0)
        lnl_sum = F64(0.0)
        dpz = F64(0.0)
        dke = F64(0.0)
        total_i = starts_i[n_cells]
        if gi < total_i:
            c = cell_of_sorted_i[gi]
            ibase = starts_i[c]
            n_i = starts_i[c + 1] - ibase
            ebase = starts_e[c]
            n_e = starts_e[c + 1] - ebase
            if n_e > 0:
                shift = wp.min(int(shift_u[c] * F64(n_i)), n_i - 1)
                l0 = ((gi - ibase - shift) % n_i + n_i) % n_i
                lnl = coulomb_log_device(LNL_EI, cell_density_e[c], cell_temperature_e[c], lnl_fixed, lnl_floor)
                reduced = mass_e * mass_i / (mass_e + mass_i)
                q2 = charge_e * charge_i / (F64(8.8541878128e-12) * reduced)
                factor = lnl / (F64(4.0) * F64(3.141592653589793)) * q2 * q2 * cell_density_i[c]
                seed = seed_table[seed_streams * counter[0] + stream_column]
                rng = wp.rand_init(seed, key_offset + gi)
                p_ion = sorted_i[gi]
                l = int(l0)
                while l < n_e:
                    pe = sorted_e[ebase + l]
                    u1 = F64(wp.randf(rng))
                    u2 = F64(wp.randf(rng))
                    out = collide_pair(pe, e_vr, e_vt, e_vz, p_ion, i_vr, i_vt, i_vz, mass_e, mass_i, factor, dt_c, weight, u1, u2)
                    pairs += out[3]
                    s_sum += out[0]
                    if out[0] > F64(1.0):
                        large += F64(1.0)
                    lnl_sum += lnl * out[3]
                    dpz += out[1]
                    dke += out[2]
                    if accumulate != 0:
                        if out[3] > F64(0.0):
                            wp.atomic_add(window_s, c, out[0])
                            wp.atomic_add(window_pairs, c, F64(1.0))
                    l += n_i
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pairs)), offset=CS_EI_PAIRS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(s_sum)), offset=CS_EI_S)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(large)), offset=CS_EI_LARGE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(lnl_sum)), offset=CS_EI_LNL)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=CS_PZ)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dke)), offset=CS_KE)

    # ------------------------------------------------------------------ radix-hash O(1)-cell prepare & pair-parallel kernels
    @wp.kernel
    def coulomb_prepare_hash_e_kernel(
        starts: wp.array(dtype=wp.int32),
        sum_vr: wp.array(dtype=F64), sum_vt: wp.array(dtype=F64), sum_vz: wp.array(dtype=F64), sum_v2: wp.array(dtype=F64),
        compute_temp: int, mass_e: F64, charge_e: F64, weight: F64, cell_volume_r: wp.array(dtype=F64), nz: int,
        min_temperature_ev: F64, do_ee: int, lnl_fixed: F64, lnl_floor: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        cell_density: wp.array(dtype=F64), cell_temperature: wp.array(dtype=F64),
        cell_lnl_ee: wp.array(dtype=F64), cell_factor_ee: wp.array(dtype=F64), shift_u: wp.array(dtype=F64),
        accumulate: int, dt_c: F64, window_seconds: wp.array(dtype=F64),
    ):
        # O(1) per cell: zero serial loop over particles and zero Fisher-Yates shuffle (particles are already
        # uniformly permuted within each cell by the low-32-bit hash in radix_sort_pairs).
        c = wp.tid()
        n = starts[c + 1] - starts[c]
        temperature = min_temperature_ev
        if compute_temp != 0:
            if n > 0:
                inv = F64(1.0) / F64(n)
                sr = sum_vr[c]
                st = sum_vt[c]
                sz = sum_vz[c]
                s2 = sum_v2[c]
                variance = s2 * inv - (sr * sr + st * st + sz * sz) * inv * inv
                temperature = wp.max(mass_e * wp.max(variance, F64(0.0)) / (F64(3.0) * F64(1.602176634e-19)), min_temperature_ev)
        cell_temperature[c] = temperature
        i = c / nz
        density = F64(n) * weight / cell_volume_r[i]
        cell_density[c] = density
        if do_ee != 0:
            lnl = coulomb_log_device(LNL_EE, density, temperature, lnl_fixed, lnl_floor)
            cell_lnl_ee[c] = lnl
            reduced = mass_e * F64(0.5)
            q2 = charge_e * charge_e / (F64(8.8541878128e-12) * reduced)
            cell_factor_ee[c] = lnl / (F64(4.0) * F64(3.141592653589793)) * q2 * q2 * density
        step_idx = counter[0]
        seed = seed_table[seed_streams * step_idx + stream_column]
        h = coulomb_hash32(seed, key_offset + step_idx, c)
        shift_u[c] = F64(wp.uint64(h)) * F64(2.3283064365386963e-10)
        if accumulate != 0:
            window_seconds[c] = window_seconds[c] + F64(n) * dt_c

    @wp.kernel
    def coulomb_prepare_hash_i_kernel(
        starts_i: wp.array(dtype=wp.int32),
        sum_vr: wp.array(dtype=F64), sum_vt: wp.array(dtype=F64), sum_vz: wp.array(dtype=F64), sum_v2: wp.array(dtype=F64),
        compute_temp_i: int, mass_e: F64, mass_i: F64, charge_e: F64, charge_i: F64, weight: F64,
        cell_volume_r: wp.array(dtype=F64), nz: int, min_temperature_ev: F64,
        do_ei: int, do_ii: int, lnl_fixed: F64, lnl_floor: F64,
        cell_density_e: wp.array(dtype=F64), cell_temperature_e: wp.array(dtype=F64),
        cell_density_i: wp.array(dtype=F64), cell_temperature_i: wp.array(dtype=F64),
        cell_lnl_ei: wp.array(dtype=F64), cell_factor_ei: wp.array(dtype=F64),
        cell_lnl_ii: wp.array(dtype=F64), cell_factor_ii: wp.array(dtype=F64),
    ):
        # O(1) per cell: ion density/temperature plus precomputed e-i and i-i Coulomb logs and prefactors.
        c = wp.tid()
        n = starts_i[c + 1] - starts_i[c]
        temperature = min_temperature_ev
        if compute_temp_i != 0:
            if n > 0:
                inv = F64(1.0) / F64(n)
                sr = sum_vr[c]
                st = sum_vt[c]
                sz = sum_vz[c]
                s2 = sum_v2[c]
                variance = s2 * inv - (sr * sr + st * st + sz * sz) * inv * inv
                temperature = wp.max(mass_i * wp.max(variance, F64(0.0)) / (F64(3.0) * F64(1.602176634e-19)), min_temperature_ev)
        cell_temperature_i[c] = temperature
        i = c / nz
        density_i = F64(n) * weight / cell_volume_r[i]
        cell_density_i[c] = density_i
        if do_ei != 0:
            lnl_ei = coulomb_log_device(LNL_EI, cell_density_e[c], cell_temperature_e[c], lnl_fixed, lnl_floor)
            cell_lnl_ei[c] = lnl_ei
            reduced_ei = mass_e * mass_i / (mass_e + mass_i)
            q2_ei = charge_e * charge_i / (F64(8.8541878128e-12) * reduced_ei)
            cell_factor_ei[c] = lnl_ei / (F64(4.0) * F64(3.141592653589793)) * q2_ei * q2_ei * density_i
        if do_ii != 0:
            lnl_ii = coulomb_log_device(LNL_II, density_i, temperature, lnl_fixed, lnl_floor)
            cell_lnl_ii[c] = lnl_ii
            reduced_ii = mass_i * F64(0.5)
            q2_ii = charge_i * charge_i / (F64(8.8541878128e-12) * reduced_ii)
            cell_factor_ii[c] = lnl_ii / (F64(4.0) * F64(3.141592653589793)) * q2_ii * q2_ii * density_i

    @wp.func
    def coulomb_pair_mode_device(
        g: int, total: int, starts: wp.array(dtype=wp.int32), cell_of_sorted: wp.array(dtype=wp.int32),
    ) -> int:
        if g >= total:
            return 0
        c = cell_of_sorted[g]
        base = starts[c]
        n = starts[c + 1] - base
        if n < 2:
            return 0
        local = g - base
        if n % 2 == 0:
            if local % 2 == 0:
                return 1
            return 0
        if local == 0:
            return 2
        if local >= 3:
            if (local - 3) % 2 == 0:
                return 1
        return 0

    @wp.kernel
    def coulomb_like_hash_kernel(
        starts: wp.array(dtype=wp.int32), sorted_slots: wp.array(dtype=wp.int32), cell_of_sorted: wp.array(dtype=wp.int32), n_cells: int,
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64), mass: F64, weight: F64,
        cell_lnl: wp.array(dtype=F64), cell_factor: wp.array(dtype=F64), dt_c: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        stats: wp.array(dtype=F64), slot_base: int, accumulate: int, window_s: wp.array(dtype=F64), window_pairs: wp.array(dtype=F64),
    ):
        # One thread per pair slot t in [0, ceil(dim / 2)): because consecutive pair starts are always at least
        # 2 apart (and a cell's final element is never a pair start), at most one of (2*t, 2*t + 1) starts a pair
        # or odd-cell triplet. Uses precomputed per-cell (lnl, factor) with zero per-pair FP64 pow/log calls.
        t = wp.tid()
        g0 = t * 2
        total = starts[n_cells]
        pairs = F64(0.0)
        s_sum = F64(0.0)
        large = F64(0.0)
        lnl_sum = F64(0.0)
        dpz = F64(0.0)
        dke = F64(0.0)
        g = g0
        mode = coulomb_pair_mode_device(g0, total, starts, cell_of_sorted)
        if mode == 0:
            g = g0 + 1
            mode = coulomb_pair_mode_device(g, total, starts, cell_of_sorted)
        if mode != 0:
            c = cell_of_sorted[g]
            lnl = cell_lnl[c]
            factor = cell_factor[c]
            seed = seed_table[seed_streams * counter[0] + stream_column]
            rng = wp.rand_init(seed, key_offset + g)
            n_sub = int(1)      # noqa: UP018, RUF046  (Warp: dynamic loop bound)
            dt_sub = dt_c
            p0 = sorted_slots[g]
            p1 = sorted_slots[g + 1]
            p2 = p1
            if mode == 2:
                n_sub = 3
                dt_sub = F64(0.5) * dt_c
                p2 = sorted_slots[g + 2]
            for sub in range(n_sub):
                pa = p0
                pb = p1
                if sub == 1:
                    pb = p2
                elif sub == 2:
                    pa = p1
                    pb = p2
                u1 = F64(wp.randf(rng))
                u2 = F64(wp.randf(rng))
                out = collide_pair(pa, vr, vt, vz, pb, vr, vt, vz, mass, mass, factor, dt_sub, weight, u1, u2)
                pairs += out[3]
                s_sum += out[0]
                if out[0] > F64(1.0):
                    large += F64(1.0)
                lnl_sum += lnl * out[3]
                dpz += out[1]
                dke += out[2]
                if accumulate != 0:
                    if out[3] > F64(0.0):
                        wp.atomic_add(window_s, c, out[0])
                        wp.atomic_add(window_pairs, c, F64(1.0))
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pairs)), offset=slot_base)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(s_sum)), offset=slot_base + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(large)), offset=slot_base + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(lnl_sum)), offset=slot_base + 3)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=CS_PZ)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dke)), offset=CS_KE)

    @wp.kernel
    def coulomb_unlike_hash_kernel(
        starts_e: wp.array(dtype=wp.int32), sorted_e: wp.array(dtype=wp.int32),
        starts_i: wp.array(dtype=wp.int32), sorted_i: wp.array(dtype=wp.int32), cell_of_sorted_i: wp.array(dtype=wp.int32), n_cells: int,
        e_vr: wp.array(dtype=F64), e_vt: wp.array(dtype=F64), e_vz: wp.array(dtype=F64),
        i_vr: wp.array(dtype=F64), i_vt: wp.array(dtype=F64), i_vz: wp.array(dtype=F64),
        mass_e: F64, mass_i: F64, weight: F64,
        cell_lnl_ei: wp.array(dtype=F64), cell_factor_ei: wp.array(dtype=F64),
        shift_u: wp.array(dtype=F64), dt_c: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        stats: wp.array(dtype=F64), accumulate: int, window_s: wp.array(dtype=F64), window_pairs: wp.array(dtype=F64),
    ):
        # One thread per sorted ion position using precomputed per-cell (lnl_ei, factor_ei).
        gi = wp.tid()
        pairs = F64(0.0)
        s_sum = F64(0.0)
        large = F64(0.0)
        lnl_sum = F64(0.0)
        dpz = F64(0.0)
        dke = F64(0.0)
        total_i = starts_i[n_cells]
        if gi < total_i:
            c = cell_of_sorted_i[gi]
            ibase = starts_i[c]
            n_i = starts_i[c + 1] - ibase
            ebase = starts_e[c]
            n_e = starts_e[c + 1] - ebase
            if n_e > 0:
                shift = wp.min(int(shift_u[c] * F64(n_i)), n_i - 1)
                l0 = ((gi - ibase - shift) % n_i + n_i) % n_i
                lnl = cell_lnl_ei[c]
                factor = cell_factor_ei[c]
                seed = seed_table[seed_streams * counter[0] + stream_column]
                rng = wp.rand_init(seed, key_offset + gi)
                p_ion = sorted_i[gi]
                l = int(l0)
                while l < n_e:
                    pe = sorted_e[ebase + l]
                    u1 = F64(wp.randf(rng))
                    u2 = F64(wp.randf(rng))
                    out = collide_pair(pe, e_vr, e_vt, e_vz, p_ion, i_vr, i_vt, i_vz, mass_e, mass_i, factor, dt_c, weight, u1, u2)
                    pairs += out[3]
                    s_sum += out[0]
                    if out[0] > F64(1.0):
                        large += F64(1.0)
                    lnl_sum += lnl * out[3]
                    dpz += out[1]
                    dke += out[2]
                    if accumulate != 0:
                        if out[3] > F64(0.0):
                            wp.atomic_add(window_s, c, out[0])
                            wp.atomic_add(window_pairs, c, F64(1.0))
                    l += n_i
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pairs)), offset=CS_EI_PAIRS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(s_sum)), offset=CS_EI_S)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(large)), offset=CS_EI_LARGE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(lnl_sum)), offset=CS_EI_LNL)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=CS_PZ)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dke)), offset=CS_KE)

    # ------------------------------------------------------------------ FP32-electron SoA Coulomb kernels (FP64 collision math)
    @wp.func
    def collide_pair_f32_f32(
        pa: int, vr_a: wp.array(dtype=F32), vt_a: wp.array(dtype=F32), vz_a: wp.array(dtype=F32),
        pb: int, vr_b: wp.array(dtype=F32), vt_b: wp.array(dtype=F32), vz_b: wp.array(dtype=F32),
        mass_a: F64, mass_b: F64, factor: F64, dt: F64, weight: F64, u1: F64, u2: F64,
    ) -> vec4d:
        ax = F64(vr_a[pa])
        ay = F64(vt_a[pa])
        az = F64(vz_a[pa])
        bx = F64(vr_b[pb])
        by = F64(vt_b[pb])
        bz = F64(vz_b[pb])
        ux = ax - bx
        uy = ay - by
        uz = az - bz
        g2 = ux * ux + uy * uy + uz * uz
        if g2 <= F64(0.0):
            return vec4d(F64(0.0), F64(0.0), F64(0.0), F64(0.0))
        g = wp.sqrt(g2)
        s = factor * dt / (g2 * g)
        cos_chi = nanbu_cos_chi_device(s, u1)
        sin_chi = wp.sqrt(wp.max(F64(1.0) - cos_chi * cos_chi, F64(0.0)))
        one_minus = F64(1.0) - cos_chi
        phi = F64(6.283185307179586) * u2
        cos_phi = wp.cos(phi)
        sin_phi = wp.sin(phi)
        u_perp = wp.sqrt(ux * ux + uy * uy)
        dux = F64(0.0)
        duy = F64(0.0)
        duz = F64(0.0)
        if u_perp > F64(0.0):
            inv = F64(1.0) / u_perp
            dux = (ux * inv) * uz * sin_chi * cos_phi - (uy * inv) * g * sin_chi * sin_phi - ux * one_minus
            duy = (uy * inv) * uz * sin_chi * cos_phi + (ux * inv) * g * sin_chi * sin_phi - uy * one_minus
            duz = -u_perp * sin_chi * cos_phi - uz * one_minus
        else:
            dux = g * sin_chi * cos_phi
            duy = g * sin_chi * sin_phi
            duz = -uz * one_minus
        total = mass_a + mass_b
        fa = mass_b / total
        fb = mass_a / total
        ke_before = kinetic_energy(ax, ay, az, mass_a * weight) + kinetic_energy(bx, by, bz, mass_b * weight)
        ax2_f = F32(ax + fa * dux)
        ay2_f = F32(ay + fa * duy)
        az2_f = F32(az + fa * duz)
        bx2_f = F32(bx - fb * dux)
        by2_f = F32(by - fb * duy)
        bz2_f = F32(bz - fb * duz)
        vr_a[pa] = ax2_f
        vt_a[pa] = ay2_f
        vz_a[pa] = az2_f
        vr_b[pb] = bx2_f
        vt_b[pb] = by2_f
        vz_b[pb] = bz2_f
        ax2 = F64(ax2_f)
        ay2 = F64(ay2_f)
        az2 = F64(az2_f)
        bx2 = F64(bx2_f)
        by2 = F64(by2_f)
        bz2 = F64(bz2_f)
        ke_after = kinetic_energy(ax2, ay2, az2, mass_a * weight) + kinetic_energy(bx2, by2, bz2, mass_b * weight)
        dpz = weight * (mass_a * (az2 - az) + mass_b * (bz2 - bz))
        return vec4d(s, dpz, ke_after - ke_before, F64(1.0))

    @wp.func
    def collide_pair_f32_f64(
        pa: int, vr_a: wp.array(dtype=F32), vt_a: wp.array(dtype=F32), vz_a: wp.array(dtype=F32),
        pb: int, vr_b: wp.array(dtype=F64), vt_b: wp.array(dtype=F64), vz_b: wp.array(dtype=F64),
        mass_a: F64, mass_b: F64, factor: F64, dt: F64, weight: F64, u1: F64, u2: F64,
    ) -> vec4d:
        ax = F64(vr_a[pa])
        ay = F64(vt_a[pa])
        az = F64(vz_a[pa])
        bx = vr_b[pb]
        by = vt_b[pb]
        bz = vz_b[pb]
        ux = ax - bx
        uy = ay - by
        uz = az - bz
        g2 = ux * ux + uy * uy + uz * uz
        if g2 <= F64(0.0):
            return vec4d(F64(0.0), F64(0.0), F64(0.0), F64(0.0))
        g = wp.sqrt(g2)
        s = factor * dt / (g2 * g)
        cos_chi = nanbu_cos_chi_device(s, u1)
        sin_chi = wp.sqrt(wp.max(F64(1.0) - cos_chi * cos_chi, F64(0.0)))
        one_minus = F64(1.0) - cos_chi
        phi = F64(6.283185307179586) * u2
        cos_phi = wp.cos(phi)
        sin_phi = wp.sin(phi)
        u_perp = wp.sqrt(ux * ux + uy * uy)
        dux = F64(0.0)
        duy = F64(0.0)
        duz = F64(0.0)
        if u_perp > F64(0.0):
            inv = F64(1.0) / u_perp
            dux = (ux * inv) * uz * sin_chi * cos_phi - (uy * inv) * g * sin_chi * sin_phi - ux * one_minus
            duy = (uy * inv) * uz * sin_chi * cos_phi + (ux * inv) * g * sin_chi * sin_phi - uy * one_minus
            duz = -u_perp * sin_chi * cos_phi - uz * one_minus
        else:
            dux = g * sin_chi * cos_phi
            duy = g * sin_chi * sin_phi
            duz = -uz * one_minus
        total = mass_a + mass_b
        fa = mass_b / total
        fb = mass_a / total
        ke_before = kinetic_energy(ax, ay, az, mass_a * weight) + kinetic_energy(bx, by, bz, mass_b * weight)
        ax2_f = F32(ax + fa * dux)
        ay2_f = F32(ay + fa * duy)
        az2_f = F32(az + fa * duz)
        bx2 = bx - fb * dux
        by2 = by - fb * duy
        bz2 = bz - fb * duz
        vr_a[pa] = ax2_f
        vt_a[pa] = ay2_f
        vz_a[pa] = az2_f
        vr_b[pb] = bx2
        vt_b[pb] = by2
        vz_b[pb] = bz2
        ax2 = F64(ax2_f)
        ay2 = F64(ay2_f)
        az2 = F64(az2_f)
        ke_after = kinetic_energy(ax2, ay2, az2, mass_a * weight) + kinetic_energy(bx2, by2, bz2, mass_b * weight)
        dpz = weight * (mass_a * (az2 - az) + mass_b * (bz2 - bz))
        return vec4d(s, dpz, ke_after - ke_before, F64(1.0))

    @wp.kernel
    def coulomb_radix_key_f32_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp.clamp(int(wp.floor(F64(r[p]) / dr)), 0, nr - 1)
                j = wp.clamp(int(wp.floor((F64(z[p]) - z_min) / dz)), 0, nz - 1)
                c = i * nz + j
                key = wp.int64(c) * RADIX_CELL_STRIDE + wp.int64(p)
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_radix_hash_key_f32_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32),
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp.clamp(int(wp.floor(F64(r[p]) / dr)), 0, nr - 1)
                j = wp.clamp(int(wp.floor((F64(z[p]) - z_min) / dz)), 0, nz - 1)
                c = i * nz + j
                step_idx = counter[0]
                seed = seed_table[seed_streams * step_idx + stream_column]
                h = coulomb_hash32(seed, step_idx * 2 + slot, p)
                key = (wp.int64(c) << RADIX_CELL_SHIFT) | wp.int64(wp.uint64(h))
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_radix_hash_key_moments_f32_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32),
        vr: wp.array(dtype=F32), vt: wp.array(dtype=F32), vz: wp.array(dtype=F32),
        alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32),
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
        sum_vr: wp.array(dtype=F64), sum_vt: wp.array(dtype=F64), sum_vz: wp.array(dtype=F64), sum_v2: wp.array(dtype=F64),
    ):
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp.clamp(int(wp.floor(F64(r[p]) / dr)), 0, nr - 1)
                j = wp.clamp(int(wp.floor((F64(z[p]) - z_min) / dz)), 0, nz - 1)
                c = i * nz + j
                step_idx = counter[0]
                seed = seed_table[seed_streams * step_idx + stream_column]
                h = coulomb_hash32(seed, step_idx * 2 + slot, p)
                key = (wp.int64(c) << RADIX_CELL_SHIFT) | wp.int64(wp.uint64(h))
                a = F64(vr[p])
                b = F64(vt[p])
                d = F64(vz[p])
                wp.atomic_add(sum_vr, c, a)
                wp.atomic_add(sum_vt, c, b)
                wp.atomic_add(sum_vz, c, d)
                wp.atomic_add(sum_v2, c, a * a + b * b + d * d)
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_cell_f32_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        cell: wp.array(dtype=wp.int32), pos: wp.array(dtype=wp.int32), counts: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        c = -1
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp.clamp(int(wp.floor(F64(r[p]) / dr)), 0, nr - 1)
                j = wp.clamp(int(wp.floor((F64(z[p]) - z_min) / dz)), 0, nz - 1)
                c = i * nz + j
        cell[p] = c
        if c >= 0:
            pos[p] = wp.atomic_add(counts, c, 1)

    @wp.kernel
    def coulomb_prepare_f32_kernel(
        starts: wp.array(dtype=wp.int32), sorted_slots: wp.array(dtype=wp.int32),
        vr: wp.array(dtype=F32), vt: wp.array(dtype=F32), vz: wp.array(dtype=F32), mass: F64, weight: F64,
        cell_volume_r: wp.array(dtype=F64), nz: int, min_temperature_ev: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        shuffle: int, cell_density: wp.array(dtype=F64), cell_temperature: wp.array(dtype=F64), shift_u: wp.array(dtype=F64),
        accumulate: int, dt_c: F64, window_seconds: wp.array(dtype=F64),
    ):
        c = wp.tid()
        base = starts[c]
        n = starts[c + 1] - base
        sr = F64(0.0)
        st = F64(0.0)
        sz = F64(0.0)
        s2 = F64(0.0)
        for k in range(base, base + n):
            p = sorted_slots[k]
            a = F64(vr[p])
            b = F64(vt[p])
            d = F64(vz[p])
            sr += a
            st += b
            sz += d
            s2 += a * a + b * b + d * d
        temperature = min_temperature_ev
        if n > 0:
            inv = F64(1.0) / F64(n)
            variance = s2 * inv - (sr * sr + st * st + sz * sz) * inv * inv
            temperature = wp.max(mass * wp.max(variance, F64(0.0)) / (F64(3.0) * F64(1.602176634e-19)), min_temperature_ev)
        cell_temperature[c] = temperature
        i = c / nz
        cell_density[c] = F64(n) * weight / cell_volume_r[i]
        seed = seed_table[seed_streams * counter[0] + stream_column]
        rng = wp.rand_init(seed, key_offset + c)
        if shuffle != 0:
            if n >= 2:
                for m in range(n - 1):
                    k = n - 1 - m
                    j = int(F64(wp.randf(rng)) * F64(k + 1))
                    j = wp.min(j, k)
                    ia = base + k
                    ib = base + j
                    swap = sorted_slots[ia]
                    sorted_slots[ia] = sorted_slots[ib]
                    sorted_slots[ib] = swap
        shift_u[c] = F64(wp.randf(rng))
        if accumulate != 0:
            window_seconds[c] = window_seconds[c] + F64(n) * dt_c

    @wp.kernel
    def coulomb_like_f32_kernel(
        starts: wp.array(dtype=wp.int32), sorted_slots: wp.array(dtype=wp.int32), cell_of_sorted: wp.array(dtype=wp.int32), n_cells: int,
        vr: wp.array(dtype=F32), vt: wp.array(dtype=F32), vz: wp.array(dtype=F32), mass: F64, charge: F64, weight: F64,
        cell_density: wp.array(dtype=F64), cell_temperature: wp.array(dtype=F64), lnl_kind: int, lnl_fixed: F64, lnl_floor: F64, dt_c: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        stats: wp.array(dtype=F64), slot_base: int, accumulate: int, window_s: wp.array(dtype=F64), window_pairs: wp.array(dtype=F64),
    ):
        g = wp.tid()
        pairs = F64(0.0)
        s_sum = F64(0.0)
        large = F64(0.0)
        lnl_sum = F64(0.0)
        dpz = F64(0.0)
        dke = F64(0.0)
        total = starts[n_cells]
        if g < total:
            c = cell_of_sorted[g]
            base = starts[c]
            n = starts[c + 1] - base
            local = g - base
            mode = int(0)      # noqa: UP018, RUF046
            if n >= 2:
                if n % 2 == 0:
                    if local % 2 == 0:
                        mode = 1
                else:
                    if local == 0:
                        mode = 2
                    elif local >= 3:
                        if (local - 3) % 2 == 0:
                            mode = 1
            if mode != 0:
                density = cell_density[c]
                lnl = coulomb_log_device(lnl_kind, density, cell_temperature[c], lnl_fixed, lnl_floor)
                reduced = mass * F64(0.5)
                q2 = charge * charge / (F64(8.8541878128e-12) * reduced)
                factor = lnl / (F64(4.0) * F64(3.141592653589793)) * q2 * q2 * density
                seed = seed_table[seed_streams * counter[0] + stream_column]
                rng = wp.rand_init(seed, key_offset + g)
                if mode == 1:
                    u1 = F64(wp.randf(rng))
                    u2 = F64(wp.randf(rng))
                    out = collide_pair_f32_f32(sorted_slots[g], vr, vt, vz, sorted_slots[g + 1], vr, vt, vz, mass, mass, factor, dt_c, weight, u1, u2)
                    pairs += out[3]
                    s_sum += out[0]
                    if out[0] > F64(1.0):
                        large += F64(1.0)
                    lnl_sum += lnl * out[3]
                    dpz += out[1]
                    dke += out[2]
                    if accumulate != 0:
                        if out[3] > F64(0.0):
                            wp.atomic_add(window_s, c, out[0])
                            wp.atomic_add(window_pairs, c, F64(1.0))
                else:
                    half = F64(0.5) * dt_c
                    p0 = sorted_slots[g]
                    p1 = sorted_slots[g + 1]
                    p2 = sorted_slots[g + 2]
                    for sub in range(3):
                        pa = p0
                        pb = p1
                        if sub == 1:
                            pb = p2
                        elif sub == 2:
                            pa = p1
                            pb = p2
                        u1 = F64(wp.randf(rng))
                        u2 = F64(wp.randf(rng))
                        out = collide_pair_f32_f32(pa, vr, vt, vz, pb, vr, vt, vz, mass, mass, factor, half, weight, u1, u2)
                        pairs += out[3]
                        s_sum += out[0]
                        if out[0] > F64(1.0):
                            large += F64(1.0)
                        lnl_sum += lnl * out[3]
                        dpz += out[1]
                        dke += out[2]
                        if accumulate != 0:
                            if out[3] > F64(0.0):
                                wp.atomic_add(window_s, c, out[0])
                                wp.atomic_add(window_pairs, c, F64(1.0))
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pairs)), offset=slot_base)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(s_sum)), offset=slot_base + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(large)), offset=slot_base + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(lnl_sum)), offset=slot_base + 3)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=CS_PZ)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dke)), offset=CS_KE)

    @wp.kernel
    def coulomb_unlike_f32_kernel(
        starts_e: wp.array(dtype=wp.int32), sorted_e: wp.array(dtype=wp.int32),
        starts_i: wp.array(dtype=wp.int32), sorted_i: wp.array(dtype=wp.int32), cell_of_sorted_i: wp.array(dtype=wp.int32), n_cells: int,
        e_vr: wp.array(dtype=F32), e_vt: wp.array(dtype=F32), e_vz: wp.array(dtype=F32),
        i_vr: wp.array(dtype=F64), i_vt: wp.array(dtype=F64), i_vz: wp.array(dtype=F64),
        mass_e: F64, mass_i: F64, charge_e: F64, charge_i: F64, weight: F64,
        cell_density_e: wp.array(dtype=F64), cell_temperature_e: wp.array(dtype=F64), cell_density_i: wp.array(dtype=F64),
        shift_u: wp.array(dtype=F64), lnl_fixed: F64, lnl_floor: F64, dt_c: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        stats: wp.array(dtype=F64), accumulate: int, window_s: wp.array(dtype=F64), window_pairs: wp.array(dtype=F64),
    ):
        gi = wp.tid()
        pairs = F64(0.0)
        s_sum = F64(0.0)
        large = F64(0.0)
        lnl_sum = F64(0.0)
        dpz = F64(0.0)
        dke = F64(0.0)
        total_i = starts_i[n_cells]
        if gi < total_i:
            c = cell_of_sorted_i[gi]
            ibase = starts_i[c]
            n_i = starts_i[c + 1] - ibase
            ebase = starts_e[c]
            n_e = starts_e[c + 1] - ebase
            if n_e > 0:
                shift = wp.min(int(shift_u[c] * F64(n_i)), n_i - 1)
                l0 = ((gi - ibase - shift) % n_i + n_i) % n_i
                lnl = coulomb_log_device(LNL_EI, cell_density_e[c], cell_temperature_e[c], lnl_fixed, lnl_floor)
                reduced = mass_e * mass_i / (mass_e + mass_i)
                q2 = charge_e * charge_i / (F64(8.8541878128e-12) * reduced)
                factor = lnl / (F64(4.0) * F64(3.141592653589793)) * q2 * q2 * cell_density_i[c]
                seed = seed_table[seed_streams * counter[0] + stream_column]
                rng = wp.rand_init(seed, key_offset + gi)
                p_ion = sorted_i[gi]
                l = int(l0)
                while l < n_e:
                    pe = sorted_e[ebase + l]
                    u1 = F64(wp.randf(rng))
                    u2 = F64(wp.randf(rng))
                    out = collide_pair_f32_f64(pe, e_vr, e_vt, e_vz, p_ion, i_vr, i_vt, i_vz, mass_e, mass_i, factor, dt_c, weight, u1, u2)
                    pairs += out[3]
                    s_sum += out[0]
                    if out[0] > F64(1.0):
                        large += F64(1.0)
                    lnl_sum += lnl * out[3]
                    dpz += out[1]
                    dke += out[2]
                    if accumulate != 0:
                        if out[3] > F64(0.0):
                            wp.atomic_add(window_s, c, out[0])
                            wp.atomic_add(window_pairs, c, F64(1.0))
                    l += n_i
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pairs)), offset=CS_EI_PAIRS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(s_sum)), offset=CS_EI_S)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(large)), offset=CS_EI_LARGE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(lnl_sum)), offset=CS_EI_LNL)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=CS_PZ)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dke)), offset=CS_KE)

    @wp.kernel
    def coulomb_like_hash_f32_kernel(
        starts: wp.array(dtype=wp.int32), sorted_slots: wp.array(dtype=wp.int32), cell_of_sorted: wp.array(dtype=wp.int32), n_cells: int,
        vr: wp.array(dtype=F32), vt: wp.array(dtype=F32), vz: wp.array(dtype=F32), mass: F64, weight: F64,
        cell_lnl: wp.array(dtype=F64), cell_factor: wp.array(dtype=F64), dt_c: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        stats: wp.array(dtype=F64), slot_base: int, accumulate: int, window_s: wp.array(dtype=F64), window_pairs: wp.array(dtype=F64),
    ):
        t = wp.tid()
        g0 = t * 2
        total = starts[n_cells]
        pairs = F64(0.0)
        s_sum = F64(0.0)
        large = F64(0.0)
        lnl_sum = F64(0.0)
        dpz = F64(0.0)
        dke = F64(0.0)
        g = g0
        mode = coulomb_pair_mode_device(g0, total, starts, cell_of_sorted)
        if mode == 0:
            g = g0 + 1
            mode = coulomb_pair_mode_device(g, total, starts, cell_of_sorted)
        if mode != 0:
            c = cell_of_sorted[g]
            lnl = cell_lnl[c]
            factor = cell_factor[c]
            seed = seed_table[seed_streams * counter[0] + stream_column]
            rng = wp.rand_init(seed, key_offset + g)
            n_sub = int(1)      # noqa: UP018, RUF046
            dt_sub = dt_c
            p0 = sorted_slots[g]
            p1 = sorted_slots[g + 1]
            p2 = p1
            if mode == 2:
                n_sub = 3
                dt_sub = F64(0.5) * dt_c
                p2 = sorted_slots[g + 2]
            for sub in range(n_sub):
                pa = p0
                pb = p1
                if sub == 1:
                    pb = p2
                elif sub == 2:
                    pa = p1
                    pb = p2
                u1 = F64(wp.randf(rng))
                u2 = F64(wp.randf(rng))
                out = collide_pair_f32_f32(pa, vr, vt, vz, pb, vr, vt, vz, mass, mass, factor, dt_sub, weight, u1, u2)
                pairs += out[3]
                s_sum += out[0]
                if out[0] > F64(1.0):
                    large += F64(1.0)
                lnl_sum += lnl * out[3]
                dpz += out[1]
                dke += out[2]
                if accumulate != 0:
                    if out[3] > F64(0.0):
                        wp.atomic_add(window_s, c, out[0])
                        wp.atomic_add(window_pairs, c, F64(1.0))
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pairs)), offset=slot_base)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(s_sum)), offset=slot_base + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(large)), offset=slot_base + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(lnl_sum)), offset=slot_base + 3)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=CS_PZ)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dke)), offset=CS_KE)

    @wp.kernel
    def coulomb_unlike_hash_f32_kernel(
        starts_e: wp.array(dtype=wp.int32), sorted_e: wp.array(dtype=wp.int32),
        starts_i: wp.array(dtype=wp.int32), sorted_i: wp.array(dtype=wp.int32), cell_of_sorted_i: wp.array(dtype=wp.int32), n_cells: int,
        e_vr: wp.array(dtype=F32), e_vt: wp.array(dtype=F32), e_vz: wp.array(dtype=F32),
        i_vr: wp.array(dtype=F64), i_vt: wp.array(dtype=F64), i_vz: wp.array(dtype=F64),
        mass_e: F64, mass_i: F64, weight: F64,
        cell_lnl_ei: wp.array(dtype=F64), cell_factor_ei: wp.array(dtype=F64),
        shift_u: wp.array(dtype=F64), dt_c: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        stats: wp.array(dtype=F64), accumulate: int, window_s: wp.array(dtype=F64), window_pairs: wp.array(dtype=F64),
    ):
        gi = wp.tid()
        pairs = F64(0.0)
        s_sum = F64(0.0)
        large = F64(0.0)
        lnl_sum = F64(0.0)
        dpz = F64(0.0)
        dke = F64(0.0)
        total_i = starts_i[n_cells]
        if gi < total_i:
            c = cell_of_sorted_i[gi]
            ibase = starts_i[c]
            n_i = starts_i[c + 1] - ibase
            ebase = starts_e[c]
            n_e = starts_e[c + 1] - ebase
            if n_e > 0:
                shift = wp.min(int(shift_u[c] * F64(n_i)), n_i - 1)
                l0 = ((gi - ibase - shift) % n_i + n_i) % n_i
                lnl = cell_lnl_ei[c]
                factor = cell_factor_ei[c]
                seed = seed_table[seed_streams * counter[0] + stream_column]
                rng = wp.rand_init(seed, key_offset + gi)
                p_ion = sorted_i[gi]
                l = int(l0)
                while l < n_e:
                    pe = sorted_e[ebase + l]
                    u1 = F64(wp.randf(rng))
                    u2 = F64(wp.randf(rng))
                    out = collide_pair_f32_f64(pe, e_vr, e_vt, e_vz, p_ion, i_vr, i_vt, i_vz, mass_e, mass_i, factor, dt_c, weight, u1, u2)
                    pairs += out[3]
                    s_sum += out[0]
                    if out[0] > F64(1.0):
                        large += F64(1.0)
                    lnl_sum += lnl * out[3]
                    dpz += out[1]
                    dke += out[2]
                    if accumulate != 0:
                        if out[3] > F64(0.0):
                            wp.atomic_add(window_s, c, out[0])
                            wp.atomic_add(window_pairs, c, F64(1.0))
                    l += n_i
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pairs)), offset=CS_EI_PAIRS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(s_sum)), offset=CS_EI_S)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(large)), offset=CS_EI_LARGE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(lnl_sum)), offset=CS_EI_LNL)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=CS_PZ)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dke)), offset=CS_KE)

    # ------------------------------------------------------------------ stretched-mesh Coulomb kernels (Tier 2.2 / E2)
    from .stretched_mesh import wp_stretched_cell_index_1d

    @wp.kernel
    def coulomb_radix_key_stretched_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int,
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp_stretched_cell_index_1d(r[p], F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                j = wp_stretched_cell_index_1d(z[p], z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                c = i * nz + j
                key = wp.int64(c) * RADIX_CELL_STRIDE + wp.int64(p)
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_radix_key_f32_stretched_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int,
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp_stretched_cell_index_1d(F64(r[p]), F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                j = wp_stretched_cell_index_1d(F64(z[p]), z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                c = i * nz + j
                key = wp.int64(c) * RADIX_CELL_STRIDE + wp.int64(p)
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_radix_hash_key_stretched_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32),
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp_stretched_cell_index_1d(r[p], F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                j = wp_stretched_cell_index_1d(z[p], z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                c = i * nz + j
                step_idx = counter[0]
                seed = seed_table[seed_streams * step_idx + stream_column]
                h = coulomb_hash32(seed, step_idx * 2 + slot, p)
                key = (wp.int64(c) << RADIX_CELL_SHIFT) | wp.int64(wp.uint64(h))
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_radix_hash_key_f32_stretched_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32),
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp_stretched_cell_index_1d(F64(r[p]), F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                j = wp_stretched_cell_index_1d(F64(z[p]), z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                c = i * nz + j
                step_idx = counter[0]
                seed = seed_table[seed_streams * step_idx + stream_column]
                h = coulomb_hash32(seed, step_idx * 2 + slot, p)
                key = (wp.int64(c) << RADIX_CELL_SHIFT) | wp.int64(wp.uint64(h))
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_radix_hash_key_moments_stretched_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32),
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
        sum_vr: wp.array(dtype=F64), sum_vt: wp.array(dtype=F64), sum_vz: wp.array(dtype=F64), sum_v2: wp.array(dtype=F64),
    ):
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp_stretched_cell_index_1d(r[p], F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                j = wp_stretched_cell_index_1d(z[p], z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                c = i * nz + j
                step_idx = counter[0]
                seed = seed_table[seed_streams * step_idx + stream_column]
                h = coulomb_hash32(seed, step_idx * 2 + slot, p)
                key = (wp.int64(c) << RADIX_CELL_SHIFT) | wp.int64(wp.uint64(h))
                a = vr[p]
                b = vt[p]
                d = vz[p]
                wp.atomic_add(sum_vr, c, a)
                wp.atomic_add(sum_vt, c, b)
                wp.atomic_add(sum_vz, c, d)
                wp.atomic_add(sum_v2, c, a * a + b * b + d * d)
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_radix_hash_key_moments_f32_stretched_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32),
        vr: wp.array(dtype=F32), vt: wp.array(dtype=F32), vz: wp.array(dtype=F32),
        alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32),
        keys: wp.array(dtype=wp.int64), values: wp.array(dtype=wp.int32),
        sum_vr: wp.array(dtype=F64), sum_vt: wp.array(dtype=F64), sum_vz: wp.array(dtype=F64), sum_v2: wp.array(dtype=F64),
    ):
        p = wp.tid()
        key = RADIX_SENTINEL
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp_stretched_cell_index_1d(F64(r[p]), F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                j = wp_stretched_cell_index_1d(F64(z[p]), z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                c = i * nz + j
                step_idx = counter[0]
                seed = seed_table[seed_streams * step_idx + stream_column]
                h = coulomb_hash32(seed, step_idx * 2 + slot, p)
                key = (wp.int64(c) << RADIX_CELL_SHIFT) | wp.int64(wp.uint64(h))
                a = F64(vr[p])
                b = F64(vt[p])
                d = F64(vz[p])
                wp.atomic_add(sum_vr, c, a)
                wp.atomic_add(sum_vt, c, b)
                wp.atomic_add(sum_vz, c, d)
                wp.atomic_add(sum_v2, c, a * a + b * b + d * d)
        keys[p] = key
        values[p] = p

    @wp.kernel
    def coulomb_cell_stretched_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int,
        cell: wp.array(dtype=wp.int32), pos: wp.array(dtype=wp.int32), counts: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        c = -1
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp_stretched_cell_index_1d(r[p], F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                j = wp_stretched_cell_index_1d(z[p], z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                c = i * nz + j
        cell[p] = c
        if c >= 0:
            pos[p] = wp.atomic_add(counts, c, 1)

    @wp.kernel
    def coulomb_cell_f32_stretched_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32), alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        r_max: F64, z_min: F64, z_max: F64,
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        nr: int, nz: int,
        cell: wp.array(dtype=wp.int32), pos: wp.array(dtype=wp.int32), counts: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        c = -1
        if p < slots[slot]:
            if alive[p] != 0:
                i = wp_stretched_cell_index_1d(F64(r[p]), F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                j = wp_stretched_cell_index_1d(F64(z[p]), z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                c = i * nz + j
        cell[p] = c
        if c >= 0:
            pos[p] = wp.atomic_add(counts, c, 1)

    @wp.kernel
    def coulomb_prepare_stretched_kernel(
        starts: wp.array(dtype=wp.int32), sorted_slots: wp.array(dtype=wp.int32),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64), mass: F64, weight: F64,
        cell_volume_2d: wp.array(dtype=F64), min_temperature_ev: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        shuffle: int, cell_density: wp.array(dtype=F64), cell_temperature: wp.array(dtype=F64), shift_u: wp.array(dtype=F64),
        accumulate: int, dt_c: F64, window_seconds: wp.array(dtype=F64),
    ):
        c = wp.tid()
        base = starts[c]
        n = starts[c + 1] - base
        sr = F64(0.0)
        st = F64(0.0)
        sz = F64(0.0)
        s2 = F64(0.0)
        for k in range(base, base + n):
            p = sorted_slots[k]
            a = vr[p]
            b = vt[p]
            d = vz[p]
            sr += a
            st += b
            sz += d
            s2 += a * a + b * b + d * d
        temperature = min_temperature_ev
        if n > 0:
            inv = F64(1.0) / F64(n)
            variance = s2 * inv - (sr * sr + st * st + sz * sz) * inv * inv
            temperature = wp.max(mass * wp.max(variance, F64(0.0)) / (F64(3.0) * F64(1.602176634e-19)), min_temperature_ev)
        cell_temperature[c] = temperature
        cell_density[c] = F64(n) * weight / cell_volume_2d[c]
        seed = seed_table[seed_streams * counter[0] + stream_column]
        rng = wp.rand_init(seed, key_offset + c)
        if shuffle != 0:
            if n >= 2:
                for m in range(n - 1):
                    k = n - 1 - m
                    j = int(F64(wp.randf(rng)) * F64(k + 1))
                    j = wp.min(j, k)
                    ia = base + k
                    ib = base + j
                    swap = sorted_slots[ia]
                    sorted_slots[ia] = sorted_slots[ib]
                    sorted_slots[ib] = swap
        shift_u[c] = F64(wp.randf(rng))
        if accumulate != 0:
            window_seconds[c] = window_seconds[c] + F64(n) * dt_c

    @wp.kernel
    def coulomb_prepare_f32_stretched_kernel(
        starts: wp.array(dtype=wp.int32), sorted_slots: wp.array(dtype=wp.int32),
        vr: wp.array(dtype=F32), vt: wp.array(dtype=F32), vz: wp.array(dtype=F32), mass: F64, weight: F64,
        cell_volume_2d: wp.array(dtype=F64), min_temperature_ev: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        shuffle: int, cell_density: wp.array(dtype=F64), cell_temperature: wp.array(dtype=F64), shift_u: wp.array(dtype=F64),
        accumulate: int, dt_c: F64, window_seconds: wp.array(dtype=F64),
    ):
        c = wp.tid()
        base = starts[c]
        n = starts[c + 1] - base
        sr = F64(0.0)
        st = F64(0.0)
        sz = F64(0.0)
        s2 = F64(0.0)
        for k in range(base, base + n):
            p = sorted_slots[k]
            a = F64(vr[p])
            b = F64(vt[p])
            d = F64(vz[p])
            sr += a
            st += b
            sz += d
            s2 += a * a + b * b + d * d
        temperature = min_temperature_ev
        if n > 0:
            inv = F64(1.0) / F64(n)
            variance = s2 * inv - (sr * sr + st * st + sz * sz) * inv * inv
            temperature = wp.max(mass * wp.max(variance, F64(0.0)) / (F64(3.0) * F64(1.602176634e-19)), min_temperature_ev)
        cell_temperature[c] = temperature
        cell_density[c] = F64(n) * weight / cell_volume_2d[c]
        seed = seed_table[seed_streams * counter[0] + stream_column]
        rng = wp.rand_init(seed, key_offset + c)
        if shuffle != 0:
            if n >= 2:
                for m in range(n - 1):
                    k = n - 1 - m
                    j = int(F64(wp.randf(rng)) * F64(k + 1))
                    j = wp.min(j, k)
                    ia = base + k
                    ib = base + j
                    swap = sorted_slots[ia]
                    sorted_slots[ia] = sorted_slots[ib]
                    sorted_slots[ib] = swap
        shift_u[c] = F64(wp.randf(rng))
        if accumulate != 0:
            window_seconds[c] = window_seconds[c] + F64(n) * dt_c

    @wp.kernel
    def coulomb_prepare_hash_e_stretched_kernel(
        starts: wp.array(dtype=wp.int32),
        sum_vr: wp.array(dtype=F64), sum_vt: wp.array(dtype=F64), sum_vz: wp.array(dtype=F64), sum_v2: wp.array(dtype=F64),
        compute_temp: int, mass_e: F64, charge_e: F64, weight: F64, cell_volume_2d: wp.array(dtype=F64),
        min_temperature_ev: F64, do_ee: int, lnl_fixed: F64, lnl_floor: F64,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_column: int, counter: wp.array(dtype=wp.int32), key_offset: int,
        cell_density: wp.array(dtype=F64), cell_temperature: wp.array(dtype=F64),
        cell_lnl_ee: wp.array(dtype=F64), cell_factor_ee: wp.array(dtype=F64), shift_u: wp.array(dtype=F64),
        accumulate: int, dt_c: F64, window_seconds: wp.array(dtype=F64),
    ):
        c = wp.tid()
        n = starts[c + 1] - starts[c]
        temperature = min_temperature_ev
        if compute_temp != 0:
            if n > 0:
                inv = F64(1.0) / F64(n)
                sr = sum_vr[c]
                st = sum_vt[c]
                sz = sum_vz[c]
                s2 = sum_v2[c]
                variance = s2 * inv - (sr * sr + st * st + sz * sz) * inv * inv
                temperature = wp.max(mass_e * wp.max(variance, F64(0.0)) / (F64(3.0) * F64(1.602176634e-19)), min_temperature_ev)
        cell_temperature[c] = temperature
        density = F64(n) * weight / cell_volume_2d[c]
        cell_density[c] = density
        if do_ee != 0:
            lnl = coulomb_log_device(LNL_EE, density, temperature, lnl_fixed, lnl_floor)
            cell_lnl_ee[c] = lnl
            reduced = mass_e * F64(0.5)
            q2 = charge_e * charge_e / (F64(8.8541878128e-12) * reduced)
            cell_factor_ee[c] = lnl / (F64(4.0) * F64(3.141592653589793)) * q2 * q2 * density
        step_idx = counter[0]
        seed = seed_table[seed_streams * step_idx + stream_column]
        h = coulomb_hash32(seed, key_offset + step_idx, c)
        shift_u[c] = F64(wp.uint64(h)) * F64(2.3283064365386963e-10)
        if accumulate != 0:
            window_seconds[c] = window_seconds[c] + F64(n) * dt_c

    @wp.kernel
    def coulomb_prepare_hash_i_stretched_kernel(
        starts_i: wp.array(dtype=wp.int32),
        sum_vr: wp.array(dtype=F64), sum_vt: wp.array(dtype=F64), sum_vz: wp.array(dtype=F64), sum_v2: wp.array(dtype=F64),
        compute_temp_i: int, mass_e: F64, mass_i: F64, charge_e: F64, charge_i: F64, weight: F64,
        cell_volume_2d: wp.array(dtype=F64), min_temperature_ev: F64,
        do_ei: int, do_ii: int, lnl_fixed: F64, lnl_floor: F64,
        cell_density_e: wp.array(dtype=F64), cell_temperature_e: wp.array(dtype=F64),
        cell_density_i: wp.array(dtype=F64), cell_temperature_i: wp.array(dtype=F64),
        cell_lnl_ei: wp.array(dtype=F64), cell_factor_ei: wp.array(dtype=F64),
        cell_lnl_ii: wp.array(dtype=F64), cell_factor_ii: wp.array(dtype=F64),
    ):
        c = wp.tid()
        n = starts_i[c + 1] - starts_i[c]
        temperature = min_temperature_ev
        if compute_temp_i != 0:
            if n > 0:
                inv = F64(1.0) / F64(n)
                sr = sum_vr[c]
                st = sum_vt[c]
                sz = sum_vz[c]
                s2 = sum_v2[c]
                variance = s2 * inv - (sr * sr + st * st + sz * sz) * inv * inv
                temperature = wp.max(mass_i * wp.max(variance, F64(0.0)) / (F64(3.0) * F64(1.602176634e-19)), min_temperature_ev)
        cell_temperature_i[c] = temperature
        density_i = F64(n) * weight / cell_volume_2d[c]
        cell_density_i[c] = density_i
        if do_ei != 0:
            lnl_ei = coulomb_log_device(LNL_EI, cell_density_e[c], cell_temperature_e[c], lnl_fixed, lnl_floor)
            cell_lnl_ei[c] = lnl_ei
            reduced_ei = mass_e * mass_i / (mass_e + mass_i)
            q2_ei = charge_e * charge_i / (F64(8.8541878128e-12) * reduced_ei)
            cell_factor_ei[c] = lnl_ei / (F64(4.0) * F64(3.141592653589793)) * q2_ei * q2_ei * density_i
        if do_ii != 0:
            lnl_ii = coulomb_log_device(LNL_II, density_i, temperature, lnl_fixed, lnl_floor)
            cell_lnl_ii[c] = lnl_ii
            reduced_ii = mass_i * F64(0.5)
            q2_ii = charge_i * charge_i / (F64(8.8541878128e-12) * reduced_ii)
            cell_factor_ii[c] = lnl_ii / (F64(4.0) * F64(3.141592653589793)) * q2_ii * q2_ii * density_i


class WarpCoulombStage:
    """Device state and launch sequence of the Coulomb stage for one backend (or a standalone harness in tests).

    ``launch`` issues the fixed-shape kernel sequence for one cycle on the given particle arrays; ``sync_tallies``
    reads and zeroes the statistics (host sync); ``window_sums`` / ``reset_window`` expose the per-cell window sums
    in the node-shaped layout of ``DiagnosticAccumulator``.
    """

    def __init__(self, config: CoulombConfig, grid: Grid2D, masks: MeshMasks, macro_weight: float, device: Any, *,
                 electron: Species2D, ion: Species2D, seed_streams: int, stream_column: int = COULOMB_STREAM,
                 ordering_mode: Literal["radix", "rank", "radix-hash"] | None = None,
                 stretched_mesh: Any = None) -> None:
        if wp is None:
            raise PIC2DValidationError("NVIDIA Warp is unavailable")
        mode = config.ordering_mode if ordering_mode is None else ordering_mode
        if not isinstance(mode, str) or mode not in ("radix", "rank", "radix-hash"):
            raise PIC2DValidationError("coulomb ordering_mode must be 'radix', 'rank', or 'radix-hash'")
        self.config = config
        self.ordering_mode: Literal["radix", "rank", "radix-hash"] = mode
        self.grid = grid
        self.masks = masks
        self.device = wp.get_device(device)
        self.macro_weight = float(macro_weight)
        self.electron = electron
        self.ion = ion
        self.seed_streams = int(seed_streams)
        self.stream_column = int(stream_column)
        self.nr, self.nz = grid.cell_shape
        self.n_cells = self.nr * self.nz
        dev = self.device
        self.cell_volume_r = wp.array(cell_volumes_m3(grid), dtype=wp.float64, device=dev)
        sgrid = getattr(masks, "stretched_grid", None)
        if sgrid is not None:
            if stretched_mesh is not None:
                self.stretched_mesh = stretched_mesh
            else:
                from .warp_stretched_kernels import StretchedDeviceMesh

                self.stretched_mesh = StretchedDeviceMesh.from_stretched_grid(sgrid, dev)
            r_nodes = sgrid.r_nodes
            dz_cells = sgrid.dz_cells
            cell_vol_2d = np.pi * (r_nodes[1:] ** 2 - r_nodes[:-1] ** 2)[:, None] * dz_cells[None, :]
            self.cell_volume_2d: Any = wp.array(np.ascontiguousarray(cell_vol_2d.ravel(), dtype=np.float64), dtype=wp.float64, device=dev)
        else:
            self.stretched_mesh = None
            self.cell_volume_2d = None
        self.counts_e = wp.zeros(self.n_cells + 1, dtype=wp.int32, device=dev) if mode == "rank" else None
        self.starts_e = wp.zeros(self.n_cells + 1, dtype=wp.int32, device=dev)
        self.counts_i = wp.zeros(self.n_cells + 1, dtype=wp.int32, device=dev) if mode == "rank" else None
        self.starts_i = wp.zeros(self.n_cells + 1, dtype=wp.int32, device=dev)
        self.density_e = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.temperature_e = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.density_i = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.temperature_i = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.shift_e = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.shift_i = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.stats = wp.zeros(CS_SIZE, dtype=wp.float64, device=dev)
        self.win_ee_s = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.win_ee_pairs = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.win_ei_s = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.win_ei_pairs = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.win_electron_seconds = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        # Cell-sized moment accumulators and precomputed (lnL, factor) tables used only by ordering_mode="radix-hash".
        if mode == "radix-hash":
            self.moment_vr: Any = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
            self.moment_vt: Any = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
            self.moment_vz: Any = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
            self.moment_v2: Any = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
            self.cell_lnl_ee: Any = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
            self.cell_factor_ee: Any = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
            self.cell_lnl_ei: Any = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
            self.cell_factor_ei: Any = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
            self.cell_lnl_ii: Any = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
            self.cell_factor_ii: Any = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
            self._default_seed_table: Any = wp.zeros(self.seed_streams, dtype=wp.int32, device=dev)
            self._default_counter: Any = wp.zeros(1, dtype=wp.int32, device=dev)
        else:
            self.moment_vr = self.moment_vt = self.moment_vz = self.moment_v2 = None
            self.cell_lnl_ee = self.cell_factor_ee = None
            self.cell_lnl_ei = self.cell_factor_ei = None
            self.cell_lnl_ii = self.cell_factor_ii = None
            self._default_seed_table = self._default_counter = None
        self.cell_e: Any = None
        self.pos_e: Any = None
        self.tmp_e: Any = None
        self.sorted_e: Any = None
        self.cell_of_sorted_e: Any = None
        self.cell_i: Any = None
        self.pos_i: Any = None
        self.tmp_i: Any = None
        self.sorted_i: Any = None
        self.cell_of_sorted_i: Any = None
        self.sort_keys: Any = None
        self.sort_values: Any = None
        self.scratch_capacity = 0
        self.launches = 0

    @property
    def scratch_memory_bytes(self) -> int:
        """Device memory (bytes) held by capacity-scaled permutation/sort scratch arrays."""

        arrays = (
            self.sorted_e, self.cell_of_sorted_e, self.sorted_i, self.cell_of_sorted_i,
            self.sort_keys, self.sort_values,
            self.cell_e, self.pos_e, self.tmp_e, self.cell_i, self.pos_i, self.tmp_i,
        )
        return int(sum(arr.capacity for arr in arrays if arr is not None))

    @property
    def device_memory_bytes(self) -> int:
        """Total device memory (bytes) held by all stage arrays (cell arrays + scratch arrays)."""

        fixed = (
            self.cell_volume_r, self.cell_volume_2d, self.counts_e, self.starts_e, self.counts_i, self.starts_i,
            self.density_e, self.temperature_e, self.density_i, self.temperature_i,
            self.shift_e, self.shift_i, self.stats,
            self.win_ee_s, self.win_ee_pairs, self.win_ei_s, self.win_ei_pairs, self.win_electron_seconds,
            self.moment_vr, self.moment_vt, self.moment_vz, self.moment_v2,
            self.cell_lnl_ee, self.cell_factor_ee, self.cell_lnl_ei, self.cell_factor_ei,
            self.cell_lnl_ii, self.cell_factor_ii, self._default_seed_table, self._default_counter,
        )
        return int(sum(arr.capacity for arr in fixed if arr is not None)) + self.scratch_memory_bytes

    # -- scratch --------------------------------------------------------------------------------------------------
    def ensure_scratch(self, capacity: int) -> None:
        if capacity <= self.scratch_capacity:
            return
        self.scratch_capacity = int(capacity)
        dev = self.device
        make = lambda: wp.zeros(self.scratch_capacity, dtype=wp.int32, device=dev)
        self.sorted_e, self.cell_of_sorted_e = make(), make()
        self.sorted_i, self.cell_of_sorted_i = make(), make()
        if self.ordering_mode in ("radix", "radix-hash"):
            # Warp 1.14 radix_sort_pairs requires 2 * count storage for double-buffered keys/values.
            # Electrons and ions are sorted sequentially on the same stream, so they share sort_keys/sort_values.
            self.sort_keys = wp.zeros(2 * self.scratch_capacity, dtype=wp.int64, device=dev)
            self.sort_values = wp.zeros(2 * self.scratch_capacity, dtype=wp.int32, device=dev)
            self.cell_e = self.pos_e = self.tmp_e = None
            self.cell_i = self.pos_i = self.tmp_i = None
            # Pre-reserve CUB's per-stream int64 radix-sort temp workspace on CUDA before any graph capture.
            if dev.is_cuda:
                with wp.ScopedDevice(dev):
                    wp.utils.radix_sort_pairs(self.sort_keys, self.sort_values, self.scratch_capacity)
        else:
            self.cell_e, self.pos_e, self.tmp_e = make(), make(), make()
            self.cell_i, self.pos_i, self.tmp_i = make(), make(), make()
            self.sort_keys = self.sort_values = None

    # -- launches -------------------------------------------------------------------------------------------------
    @staticmethod
    def _resolve_species_arrays(species: Any, *, prefer_fp32: bool = False) -> tuple[Any, Any, Any, Any, Any, bool]:
        if prefer_fp32 and getattr(species, "r_f32", None) is not None:
            return species.r_f32, species.z_f32, species.vr_f32, species.vt_f32, species.vz_f32, True
        is_f32 = getattr(species.r, "dtype", None) == wp.float32
        return species.r, species.z, species.vr, species.vt, species.vz, is_f32

    def _sort_rank(self, species: Any, slot: int, dim: int, counts: Any, starts: Any, cell: Any, pos: Any, tmp: Any,
                   sorted_slots: Any, cell_of_sorted: Any, slots: Any, *, prefer_fp32: bool = False) -> None:
        grid = self.grid
        dev = self.device
        r_a, z_a, _, _, _, is_f32 = self._resolve_species_arrays(species, prefer_fp32=prefer_fp32)
        counts.zero_()
        sm = self.stretched_mesh
        if sm is not None:
            wp.launch(
                coulomb_cell_f32_stretched_kernel if is_f32 else coulomb_cell_stretched_kernel,
                dim=dim,
                inputs=[
                    r_a, z_a, species.alive_flags, slots, slot,
                    sm.r_nodes, sm.z_nodes, sm.r_max, sm.z_min, sm.z_max,
                    sm.r_kind, sm.r_strength, sm.r_anchor,
                    sm.z_kind, sm.z_strength, sm.z_anchor,
                    self.nr, self.nz, cell, pos, counts,
                ],
                device=dev,
            )
        else:
            wp.launch(coulomb_cell_f32_kernel if is_f32 else coulomb_cell_kernel, dim=dim,
                      inputs=[r_a, z_a, species.alive_flags, slots, slot, grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                              cell, pos, counts], device=dev)
        wp.utils.array_scan(counts, starts, inclusive=False)
        wp.launch(coulomb_scatter_kernel, dim=dim, inputs=[cell, pos, starts, tmp], device=dev)
        wp.launch(coulomb_rank_kernel, dim=dim, inputs=[cell, starts, tmp, sorted_slots, cell_of_sorted], device=dev)

    def _sort_radix(self, species: Any, slot: int, dim: int, starts: Any, sorted_slots: Any, cell_of_sorted: Any, slots: Any,
                    *, prefer_fp32: bool = False) -> None:
        grid = self.grid
        dev = self.device
        r_a, z_a, _, _, _, is_f32 = self._resolve_species_arrays(species, prefer_fp32=prefer_fp32)
        sm = self.stretched_mesh
        if sm is not None:
            wp.launch(
                coulomb_radix_key_f32_stretched_kernel if is_f32 else coulomb_radix_key_stretched_kernel,
                dim=dim,
                inputs=[
                    r_a, z_a, species.alive_flags, slots, slot,
                    sm.r_nodes, sm.z_nodes, sm.r_max, sm.z_min, sm.z_max,
                    sm.r_kind, sm.r_strength, sm.r_anchor,
                    sm.z_kind, sm.z_strength, sm.z_anchor,
                    self.nr, self.nz, self.sort_keys, self.sort_values,
                ],
                device=dev,
            )
        else:
            wp.launch(coulomb_radix_key_f32_kernel if is_f32 else coulomb_radix_key_kernel, dim=dim,
                      inputs=[r_a, z_a, species.alive_flags, slots, slot, grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                              self.sort_keys, self.sort_values], device=dev)
        with wp.ScopedDevice(dev):
            wp.utils.radix_sort_pairs(self.sort_keys, self.sort_values, dim)
        wp.launch(coulomb_radix_unpack_kernel, dim=dim,
                  inputs=[self.sort_keys, self.sort_values, sorted_slots, cell_of_sorted], device=dev)
        wp.launch(coulomb_radix_starts_kernel, dim=self.n_cells + 1,
                  inputs=[self.sort_keys, dim, starts], device=dev)

    def _sort_radix_hash(
        self, species: Any, slot: int, dim: int, starts: Any, sorted_slots: Any, cell_of_sorted: Any, slots: Any,
        seed_table: Any, step_counter: Any, *, accumulate_moments: bool = False, prefer_fp32: bool = False,
    ) -> None:
        grid = self.grid
        dev = self.device
        r_a, z_a, vr_a, vt_a, vz_a, is_f32 = self._resolve_species_arrays(species, prefer_fp32=prefer_fp32)
        sm = self.stretched_mesh
        if accumulate_moments:
            self.moment_vr.zero_()
            self.moment_vt.zero_()
            self.moment_vz.zero_()
            self.moment_v2.zero_()
            if sm is not None:
                wp.launch(
                    coulomb_radix_hash_key_moments_f32_stretched_kernel if is_f32 else coulomb_radix_hash_key_moments_stretched_kernel,
                    dim=dim,
                    inputs=[
                        r_a, z_a, vr_a, vt_a, vz_a, species.alive_flags, slots, slot,
                        sm.r_nodes, sm.z_nodes, sm.r_max, sm.z_min, sm.z_max,
                        sm.r_kind, sm.r_strength, sm.r_anchor,
                        sm.z_kind, sm.z_strength, sm.z_anchor,
                        self.nr, self.nz,
                        seed_table, self.seed_streams, self.stream_column, step_counter,
                        self.sort_keys, self.sort_values,
                        self.moment_vr, self.moment_vt, self.moment_vz, self.moment_v2,
                    ],
                    device=dev,
                )
            else:
                wp.launch(coulomb_radix_hash_key_moments_f32_kernel if is_f32 else coulomb_radix_hash_key_moments_kernel, dim=dim,
                          inputs=[r_a, z_a, vr_a, vt_a, vz_a, species.alive_flags, slots, slot,
                                  grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                                  seed_table, self.seed_streams, self.stream_column, step_counter,
                                  self.sort_keys, self.sort_values,
                                  self.moment_vr, self.moment_vt, self.moment_vz, self.moment_v2], device=dev)
        else:
            if sm is not None:
                wp.launch(
                    coulomb_radix_hash_key_f32_stretched_kernel if is_f32 else coulomb_radix_hash_key_stretched_kernel,
                    dim=dim,
                    inputs=[
                        r_a, z_a, species.alive_flags, slots, slot,
                        sm.r_nodes, sm.z_nodes, sm.r_max, sm.z_min, sm.z_max,
                        sm.r_kind, sm.r_strength, sm.r_anchor,
                        sm.z_kind, sm.z_strength, sm.z_anchor,
                        self.nr, self.nz,
                        seed_table, self.seed_streams, self.stream_column, step_counter,
                        self.sort_keys, self.sort_values,
                    ],
                    device=dev,
                )
            else:
                wp.launch(coulomb_radix_hash_key_f32_kernel if is_f32 else coulomb_radix_hash_key_kernel, dim=dim,
                          inputs=[r_a, z_a, species.alive_flags, slots, slot,
                                  grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                                  seed_table, self.seed_streams, self.stream_column, step_counter,
                                  self.sort_keys, self.sort_values], device=dev)
        with wp.ScopedDevice(dev):
            wp.utils.radix_sort_pairs(self.sort_keys, self.sort_values, dim)
        wp.launch(coulomb_radix_unpack_kernel, dim=dim,
                  inputs=[self.sort_keys, self.sort_values, sorted_slots, cell_of_sorted], device=dev)
        wp.launch(coulomb_radix_starts_kernel, dim=self.n_cells + 1,
                  inputs=[self.sort_keys, dim, starts], device=dev)

    def sort_species(
        self, species: Any, slot: int, dim: int, slots: Any,
        *, seed_table: Any = None, step_counter: Any = None, prefer_fp32: bool = False,
    ) -> tuple[Any, Any, Any]:
        """Build the cell-sorted slot permutation for species ``slot`` (0 = electrons, 1 = ions).

        For ``ordering_mode="radix"`` and ``"rank"``, within-cell order is deterministic ascending slot index;
        for ``ordering_mode="radix-hash"``, within-cell order is already hash-shuffled by the low-32-bit key.
        Returns ``(sorted_slots, cell_of_sorted, starts)`` device arrays.
        """

        dim = max(int(dim), 1)
        self.ensure_scratch(dim)
        if slot == 0:
            starts, sorted_slots, cell_of_sorted = self.starts_e, self.sorted_e, self.cell_of_sorted_e
            counts, cell, pos, tmp = self.counts_e, self.cell_e, self.pos_e, self.tmp_e
        else:
            starts, sorted_slots, cell_of_sorted = self.starts_i, self.sorted_i, self.cell_of_sorted_i
            counts, cell, pos, tmp = self.counts_i, self.cell_i, self.pos_i, self.tmp_i
        if self.ordering_mode == "radix":
            self._sort_radix(species, slot, dim, starts, sorted_slots, cell_of_sorted, slots, prefer_fp32=prefer_fp32)
        elif self.ordering_mode == "radix-hash":
            st = self._default_seed_table if seed_table is None else seed_table
            sc = self._default_counter if step_counter is None else step_counter
            self._sort_radix_hash(species, slot, dim, starts, sorted_slots, cell_of_sorted, slots, st, sc, prefer_fp32=prefer_fp32)
        else:
            self._sort_rank(species, slot, dim, counts, starts, cell, pos, tmp, sorted_slots, cell_of_sorted, slots, prefer_fp32=prefer_fp32)
        return sorted_slots, cell_of_sorted, starts

    def launch(self, electrons: Any, ions: Any, slots: Any, seed_table: Any, step_counter: Any, e_dim: int, i_dim: int, dt_c: float,
               accumulate: bool, *, use_fp32_electrons: bool = False) -> None:
        """One Coulomb cycle on the backend's device species (``e_dim`` / ``i_dim`` = launch dimensions, capacities under a graph)."""

        config = self.config
        dev = self.device
        w = self.macro_weight
        n_cells = self.n_cells
        e_dim = max(int(e_dim), 1)
        i_dim = max(int(i_dim), 1)
        self.ensure_scratch(max(e_dim, i_dim))
        acc = 1 if accumulate else 0
        fixed = -1.0 if config.coulomb_log_fixed is None else float(config.coulomb_log_fixed)
        floor = float(config.coulomb_log_floor)
        need_ions = config.electron_ion or config.ion_ion
        cap = self.scratch_capacity
        _, _, e_vr, e_vt, e_vz, e_is_f32 = self._resolve_species_arrays(electrons, prefer_fp32=use_fp32_electrons)
        if self.ordering_mode == "radix-hash":
            # Zero-pass low-32-bit hash-shuffled radix sort + particle-parallel cell moments + O(1) cell prepare +
            # pair-parallel collision kernels (zero serial per-cell Fisher-Yates shuffle or moment loops).
            need_temp_e = fixed <= 0.0
            self._sort_radix_hash(electrons, 0, e_dim, self.starts_e, self.sorted_e, self.cell_of_sorted_e, slots,
                                  seed_table, step_counter, accumulate_moments=need_temp_e, prefer_fp32=e_is_f32)
            if self.cell_volume_2d is not None:
                wp.launch(coulomb_prepare_hash_e_stretched_kernel, dim=n_cells,
                          inputs=[self.starts_e, self.moment_vr, self.moment_vt, self.moment_vz, self.moment_v2,
                                  1 if need_temp_e else 0, self.electron.mass_kg, self.electron.charge_c, w,
                                  self.cell_volume_2d, config.min_temperature_ev,
                                  1 if config.electron_electron else 0, fixed, floor,
                                  seed_table, self.seed_streams, self.stream_column, step_counter, 0,
                                  self.density_e, self.temperature_e, self.cell_lnl_ee, self.cell_factor_ee,
                                  self.shift_e, acc, float(dt_c), self.win_electron_seconds],
                          device=dev)
            else:
                wp.launch(coulomb_prepare_hash_e_kernel, dim=n_cells,
                          inputs=[self.starts_e, self.moment_vr, self.moment_vt, self.moment_vz, self.moment_v2,
                                  1 if need_temp_e else 0, self.electron.mass_kg, self.electron.charge_c, w,
                                  self.cell_volume_r, self.nz, config.min_temperature_ev,
                                  1 if config.electron_electron else 0, fixed, floor,
                                  seed_table, self.seed_streams, self.stream_column, step_counter, 0,
                                  self.density_e, self.temperature_e, self.cell_lnl_ee, self.cell_factor_ee,
                                  self.shift_e, acc, float(dt_c), self.win_electron_seconds],
                          device=dev)
            if need_ions:
                need_temp_i = config.ion_ion and (fixed <= 0.0)
                self._sort_radix_hash(ions, 1, i_dim, self.starts_i, self.sorted_i, self.cell_of_sorted_i, slots,
                                      seed_table, step_counter, accumulate_moments=need_temp_i)
                if self.cell_volume_2d is not None:
                    wp.launch(coulomb_prepare_hash_i_stretched_kernel, dim=n_cells,
                              inputs=[self.starts_i, self.moment_vr, self.moment_vt, self.moment_vz, self.moment_v2,
                                      1 if need_temp_i else 0, self.electron.mass_kg, self.ion.mass_kg,
                                      self.electron.charge_c, self.ion.charge_c, w,
                                      self.cell_volume_2d, config.min_temperature_ev,
                                      1 if config.electron_ion else 0, 1 if config.ion_ion else 0, fixed, floor,
                                      self.density_e, self.temperature_e, self.density_i, self.temperature_i,
                                      self.cell_lnl_ei, self.cell_factor_ei, self.cell_lnl_ii, self.cell_factor_ii],
                              device=dev)
                else:
                    wp.launch(coulomb_prepare_hash_i_kernel, dim=n_cells,
                              inputs=[self.starts_i, self.moment_vr, self.moment_vt, self.moment_vz, self.moment_v2,
                                      1 if need_temp_i else 0, self.electron.mass_kg, self.ion.mass_kg,
                                      self.electron.charge_c, self.ion.charge_c, w,
                                      self.cell_volume_r, self.nz, config.min_temperature_ev,
                                      1 if config.electron_ion else 0, 1 if config.ion_ion else 0, fixed, floor,
                                      self.density_e, self.temperature_e, self.density_i, self.temperature_i,
                                      self.cell_lnl_ei, self.cell_factor_ei, self.cell_lnl_ii, self.cell_factor_ii],
                              device=dev)
            else:
                self.starts_i.zero_()
            wp.launch(coulomb_cycle_kernel, dim=1, inputs=[self.starts_e, self.starts_i, n_cells, self.stats], device=dev)
            if config.electron_electron:
                wp.launch(coulomb_like_hash_f32_kernel if e_is_f32 else coulomb_like_hash_kernel,
                          dim=padded_dim((e_dim + 1) // 2, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                          inputs=[self.starts_e, self.sorted_e, self.cell_of_sorted_e, n_cells,
                                  e_vr, e_vt, e_vz, self.electron.mass_kg, w,
                                  self.cell_lnl_ee, self.cell_factor_ee, float(dt_c),
                                  seed_table, self.seed_streams, self.stream_column, step_counter, 2 * n_cells,
                                  self.stats, CS_EE_PAIRS, acc, self.win_ee_s, self.win_ee_pairs],
                          device=dev)
            if config.electron_ion:
                wp.launch(coulomb_unlike_hash_f32_kernel if e_is_f32 else coulomb_unlike_hash_kernel,
                          dim=padded_dim(i_dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                          inputs=[self.starts_e, self.sorted_e, self.starts_i, self.sorted_i, self.cell_of_sorted_i, n_cells,
                                  e_vr, e_vt, e_vz, ions.vr, ions.vt, ions.vz,
                                  self.electron.mass_kg, self.ion.mass_kg, w,
                                  self.cell_lnl_ei, self.cell_factor_ei, self.shift_e, float(dt_c),
                                  seed_table, self.seed_streams, self.stream_column, step_counter, 2 * n_cells + cap,
                                  self.stats, acc, self.win_ei_s, self.win_ei_pairs],
                          device=dev)
            if config.ion_ion:
                wp.launch(coulomb_like_hash_kernel, dim=padded_dim((i_dim + 1) // 2, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                          inputs=[self.starts_i, self.sorted_i, self.cell_of_sorted_i, n_cells,
                                  ions.vr, ions.vt, ions.vz, self.ion.mass_kg, w,
                                  self.cell_lnl_ii, self.cell_factor_ii, float(dt_c),
                                  seed_table, self.seed_streams, self.stream_column, step_counter, 2 * n_cells + 2 * cap,
                                  self.stats, CS_II_PAIRS, 0, self.win_ee_s, self.win_ee_pairs],
                          device=dev)
            self.launches += 1
            return
        if self.ordering_mode == "radix":
            self._sort_radix(electrons, 0, e_dim, self.starts_e, self.sorted_e, self.cell_of_sorted_e, slots, prefer_fp32=e_is_f32)
            if need_ions:
                self._sort_radix(ions, 1, i_dim, self.starts_i, self.sorted_i, self.cell_of_sorted_i, slots)
            else:
                self.starts_i.zero_()
        else:
            self._sort_rank(electrons, 0, e_dim, self.counts_e, self.starts_e, self.cell_e, self.pos_e, self.tmp_e,
                            self.sorted_e, self.cell_of_sorted_e, slots, prefer_fp32=e_is_f32)
            if need_ions:
                self._sort_rank(ions, 1, i_dim, self.counts_i, self.starts_i, self.cell_i, self.pos_i, self.tmp_i,
                                self.sorted_i, self.cell_of_sorted_i, slots)
            else:
                self.counts_i.zero_()
                self.starts_i.zero_()
        # per-cell moments + shuffles (electron keys [0, n_cells), ion keys [n_cells, 2 n_cells))
        if self.cell_volume_2d is not None:
            wp.launch(coulomb_prepare_f32_stretched_kernel if e_is_f32 else coulomb_prepare_stretched_kernel, dim=n_cells,
                      inputs=[self.starts_e, self.sorted_e, e_vr, e_vt, e_vz, self.electron.mass_kg, w, self.cell_volume_2d,
                              config.min_temperature_ev, seed_table, self.seed_streams, self.stream_column, step_counter, 0,
                              1 if config.electron_electron else 0, self.density_e, self.temperature_e, self.shift_e, acc, float(dt_c), self.win_electron_seconds],
                      device=dev)
            if need_ions:
                wp.launch(coulomb_prepare_stretched_kernel, dim=n_cells,
                          inputs=[self.starts_i, self.sorted_i, ions.vr, ions.vt, ions.vz, self.ion.mass_kg, w, self.cell_volume_2d,
                                  config.min_temperature_ev, seed_table, self.seed_streams, self.stream_column, step_counter, n_cells,
                                  1 if config.ion_ion else 0, self.density_i, self.temperature_i, self.shift_i, 0, float(dt_c), self.win_electron_seconds],
                          device=dev)
        else:
            wp.launch(coulomb_prepare_f32_kernel if e_is_f32 else coulomb_prepare_kernel, dim=n_cells,
                      inputs=[self.starts_e, self.sorted_e, e_vr, e_vt, e_vz, self.electron.mass_kg, w, self.cell_volume_r, self.nz,
                              config.min_temperature_ev, seed_table, self.seed_streams, self.stream_column, step_counter, 0,
                              1 if config.electron_electron else 0, self.density_e, self.temperature_e, self.shift_e, acc, float(dt_c), self.win_electron_seconds],
                      device=dev)
            if need_ions:
                wp.launch(coulomb_prepare_kernel, dim=n_cells,
                          inputs=[self.starts_i, self.sorted_i, ions.vr, ions.vt, ions.vz, self.ion.mass_kg, w, self.cell_volume_r, self.nz,
                                  config.min_temperature_ev, seed_table, self.seed_streams, self.stream_column, step_counter, n_cells,
                                  1 if config.ion_ion else 0, self.density_i, self.temperature_i, self.shift_i, 0, float(dt_c), self.win_electron_seconds],
                          device=dev)
        wp.launch(coulomb_cycle_kernel, dim=1, inputs=[self.starts_e, self.starts_i, n_cells, self.stats], device=dev)
        # pair keys: e-e [2 n_cells, 2 n_cells + cap_e); e-i [.. + cap_e, .. + 2 cap); i-i [.. + 2 cap, .. + 3 cap)
        if config.electron_electron:
            wp.launch(coulomb_like_f32_kernel if e_is_f32 else coulomb_like_kernel,
                      dim=padded_dim(e_dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                      inputs=[self.starts_e, self.sorted_e, self.cell_of_sorted_e, n_cells, e_vr, e_vt, e_vz,
                              self.electron.mass_kg, self.electron.charge_c, w, self.density_e, self.temperature_e, LNL_EE, fixed, floor, float(dt_c),
                              seed_table, self.seed_streams, self.stream_column, step_counter, 2 * n_cells,
                              self.stats, CS_EE_PAIRS, acc, self.win_ee_s, self.win_ee_pairs],
                      device=dev)
        if config.electron_ion:
            wp.launch(coulomb_unlike_f32_kernel if e_is_f32 else coulomb_unlike_kernel,
                      dim=padded_dim(i_dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                      inputs=[self.starts_e, self.sorted_e, self.starts_i, self.sorted_i, self.cell_of_sorted_i, n_cells,
                              e_vr, e_vt, e_vz, ions.vr, ions.vt, ions.vz,
                              self.electron.mass_kg, self.ion.mass_kg, self.electron.charge_c, self.ion.charge_c, w,
                              self.density_e, self.temperature_e, self.density_i, self.shift_e, fixed, floor, float(dt_c),
                              seed_table, self.seed_streams, self.stream_column, step_counter, 2 * n_cells + cap,
                              self.stats, acc, self.win_ei_s, self.win_ei_pairs],
                      device=dev)
        if config.ion_ion:
            wp.launch(coulomb_like_kernel, dim=padded_dim(i_dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                      inputs=[self.starts_i, self.sorted_i, self.cell_of_sorted_i, n_cells, ions.vr, ions.vt, ions.vz,
                              self.ion.mass_kg, self.ion.charge_c, w, self.density_i, self.temperature_i, LNL_II, fixed, floor, float(dt_c),
                              seed_table, self.seed_streams, self.stream_column, step_counter, 2 * n_cells + 2 * cap,
                              self.stats, CS_II_PAIRS, 0, self.win_ee_s, self.win_ee_pairs],
                      device=dev)
        self.launches += 1

    # -- host reads -----------------------------------------------------------------------------------------------
    def sync_tallies(self) -> dict[str, float]:
        """Read and zero the interval statistics (at a host sync); keys = ``COULOMB_KEYS``."""

        values = self.stats.numpy().copy()      # (a CPU device array's .numpy() is a view: copy before zeroing)
        self.stats.zero_()
        return {key: float(values[slot]) for key, slot in CS_KEYS.items()}

    def window_sums(self) -> dict[str, np.ndarray]:
        shape = self.grid.node_shape
        cell_shape = (self.nr, self.nz)
        return {
            "coulomb_ee_s": cell_maps_to_nodes(self.win_ee_s.numpy().reshape(cell_shape), shape),
            "coulomb_ee_pairs": cell_maps_to_nodes(self.win_ee_pairs.numpy().reshape(cell_shape), shape),
            "coulomb_ei_s": cell_maps_to_nodes(self.win_ei_s.numpy().reshape(cell_shape), shape),
            "coulomb_ei_pairs": cell_maps_to_nodes(self.win_ei_pairs.numpy().reshape(cell_shape), shape),
            "coulomb_electron_seconds": cell_maps_to_nodes(self.win_electron_seconds.numpy().reshape(cell_shape), shape),
        }

    def reset_window(self) -> None:
        for array in (self.win_ee_s, self.win_ee_pairs, self.win_ei_s, self.win_ei_pairs, self.win_electron_seconds):
            array.zero_()

    # -- standalone harness (tests / parity) ---------------------------------------------------------------------
    def apply_host(self, electrons: ParticleArrays, ions: ParticleArrays, dt_c: float, *, seed: int, step: int,
                   accumulate: bool = False) -> tuple[ParticleArrays, ParticleArrays, dict[str, float]]:
        """Run one cycle on host particle arrays (uploaded to fresh device arrays); returns the new arrays and the tallies."""

        from .warp_backend import DeviceSpecies, stream_seed

        dev = self.device

        def upload(particles: ParticleArrays) -> DeviceSpecies:
            capacity = max(particles.count, 1)
            arrays = [wp.array(np.ascontiguousarray(getattr(particles, name), dtype=np.float64) if particles.count else np.zeros(1), dtype=wp.float64, device=dev)
                      for name in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s")]
            alive = wp.array(np.ones(capacity, dtype=np.int32) if particles.count else np.zeros(1, dtype=np.int32), dtype=wp.int32, device=dev)
            return DeviceSpecies(capacity, particles.count, particles.count, *arrays, alive)

        e = upload(electrons)
        i = upload(ions)
        slots = wp.array(np.array([electrons.count, ions.count], dtype=np.int32), dtype=wp.int32, device=dev)
        seeds = np.zeros(self.seed_streams, dtype=np.int32)
        seeds[self.stream_column] = stream_seed(seed, step, self.stream_column + 1)
        seed_table = wp.array(seeds, dtype=wp.int32, device=dev)
        counter = wp.zeros(1, dtype=wp.int32, device=dev)
        self.launch(e, i, slots, seed_table, counter, e.capacity, i.capacity, dt_c, accumulate)
        wp.synchronize_device(dev)

        def download(species: DeviceSpecies, count: int) -> ParticleArrays:
            if count == 0:
                return ParticleArrays.empty()
            return ParticleArrays(*[np.asarray(a.numpy()[:count], dtype=np.float64).copy() for a in (species.r, species.z, species.vr, species.vt, species.vz)])

        return download(e, electrons.count), download(i, ions.count), self.sync_tallies()

    def to_dict(self) -> dict[str, Any]:
        if self.ordering_mode == "radix":
            pairing = "cell-sorted slot permutation (exact-order int64 radix sort); particles never reordered"
        elif self.ordering_mode == "radix-hash":
            pairing = "cell-sorted slot permutation (zero-pass low-32-bit radix-key hash shuffle); particles never reordered"
        else:
            pairing = "cell-sorted slot permutation (counting sort + deterministic within-cell rank); particles never reordered"
        return {
            "config": self.config.to_dict(), "cells": self.n_cells, "macro_weight": self.macro_weight, "ledger_keys": list(COULOMB_KEYS),
            "ion_mass_kg": self.ion.mass_kg, "electron_mass_kg": self.electron.mass_kg, "seed_stream_column": self.stream_column,
            "ordering_mode": self.ordering_mode,
            "scratch_memory_bytes": self.scratch_memory_bytes,
            "device_memory_bytes": self.device_memory_bytes,
            "pairing": pairing,
        }


__all__ = ["COULOMB_STREAM", "CS_KEYS", "CS_SIZE", "WarpCoulombStage"]
