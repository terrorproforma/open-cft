"""NVIDIA Warp (CPU or CUDA) backend reproducing the numpy reference cycle.

Contract with ``simulation.CPUBackend``:

* charge deposition uses the identical ``2**-40`` fixed-point integer
  accumulation, so node charges are bit-identical and order independent;
* gather, Boris push and position advance use the same formulas and operation
  order (differences are limited to FMA contraction roundoff);
* the Poisson solve is the same Jacobi-PCG on the same operator with
  deterministic two-stage reductions; the published potential must meet the
  same recomputed true-residual contract;
* MCC and injection use Warp's counter-based ``rand_init`` streams seeded from
  ``(seed, step, stream)``, so a GPU run is reproducible and resumable; its
  random numbers differ from the CPU stream, so parity is distributional.

Ledger sums (kinetic energies, field work) use float64 atomics and may differ
from a rerun at roundoff level; the dynamical state does not.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, sqrt
import time
from typing import Any

import numpy as np

from . import warp_ion_mcc
from .fields import MagneticFieldMap
from .ion_mcc import IonNullCollisionMCC
from .kernels import FIXED_POINT_SCALE
from .mcc import MAX_EXCITATION_LEVELS, NullCollisionMCC, XenonCrossSections
from .mesh import MeshMasks
from .neutrals_spatial import NEUTRAL_RNG_STREAM, NEUTRAL_SPATIAL_LEDGER_KEYS, SINK_FIXED_POINT
from .models import (
    BoundaryPotentials,
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    PIC2DConvergenceError,
    PIC2DDeviceError,
    PIC2DStabilityError,
    PIC2DValidationError,
    ParticleArrays,
    electron_species,
    xenon_ion_species,
)
from .poisson import Poisson2D, apply_operator, boundary_potential_array
from .see import see_birth_bound
from .simulation import (
    CATHODE_RATE_KEY,
    COULOMB_KEYS,
    IEDF_BINS,
    INELASTIC_LOSS_PER_WEIGHT_KEY,
    PEAK_WINDOW_SUM_KEYS,
    SEE_KEYS,
    THETA_BINS,
    DiagnosticAccumulator,
    PIC2DConfig,
    SimulationState,
    StepTally,
    build_ion_mcc,
    build_metastable_table,
    build_spatial_neutrals,
    iedf_max_ev,
    neutral_shape_cells,
    omega_pe_gate_min_macro_particles,
    peak_node_debye,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

REDUCTION_THREADS = 4096
REDUCTION_GROUP = 64
# Threads per block for particle kernels that reduce per-particle scalars with
# block-level tile sums instead of one same-address atomic per particle.
PARTICLE_BLOCK = 256
# Lanes per output row in the block-Thomas sweeps (one block per unknown).  Warp
# compiles a module for one block width, so this equals PARTICLE_BLOCK.
THOMAS_LANES = PARTICLE_BLOCK
# Per-step RNG streams read from the device seed table (v1.4): 0 = MCC, 1 = injection,
# 2 = anomalous scattering, 3 = ion-neutral MCC (v2.3.0), 4 = SEE (v2.2.0), 5 = Coulomb collisions (v2.4.0), 6 = spatial neutrals
# (v2.5.0); the seeds of streams 0-5 are unchanged, so every earlier run replays bitwise (stream_seed(seed, step, id) per table
# column).  Row = steps since the last host sync.
SEED_STREAMS = 7
SEED_STREAM_IDS = (1, 2, 3, 4, 5, 6, NEUTRAL_RNG_STREAM)    # stream_seed(seed, step, id) per table column
NEUTRAL_STREAM_COLUMN = 6

# Interval statistics slots (float64 device array, read once per host sync).
STATS_WORK = 0
STATS_MAX_SPEED2 = 1
STATS_INVALID = 2
STATS_PEAK_DENSITY = 3
STATS_E_COUNTS = 4          # anode, exit, wall (electrons)
STATS_E_ENERGY = 7
STATS_I_COUNTS = 10         # anode, exit, wall (ions)
STATS_I_ENERGY = 13
STATS_MCC = 16              # candidates, elastic, excitation, ionization, null
STATS_KE_INJECTED = 21
STATS_KE_BORN = 22
STATS_OVERFLOW = 23
STATS_INJECTED = 24         # v1.4: injected macro-electrons (device-side injection control)
STATS_ANOMALOUS = 25        # v1.4: Bohm-scattering hook tally
STATS_CARRY = 26            # v1.4: injection carry after the latest step (overwritten, not accumulated)
# v2.0 momentum ledger (kg m/s, macro weight applied) and plume tallies
STATS_PZ_IMPULSE = 27       # m W (v_z^+ - v_z^-) over pushes (E and B)
STATS_PZ_ELECTRIC = 28      # q E_z W dt over pushes
STATS_PZ_COLLISIONS = 29    # m_e W dv_z in MCC and Bohm scattering
STATS_PZ_BORN = 30          # momentum of ionisation products
STATS_PZ_INJECTED = 31      # momentum of emitted electrons
STATS_E_PZ = 32             # anode, exit, wall (electrons)
STATS_I_PZ = 35             # anode, exit, wall (ions)
STATS_BODY_FACE_E = 38      # front-face hits (electrons)
STATS_BODY_FACE_I = 39      # front-face hits (ions)
STATS_ION_PLUME = 40        # ionisation events downstream of the exit plane
STATS_PEAK_DENSITY_RESOLVED = 41   # v2.0.4: single-step peak electron density over nodes holding >= the gate's macro-particle floor (the omega_pe dt gate statistic)
# v2.3.0 (xe_collision_set_v2): ion-neutral MCC block (warp_ion_mcc.ION_STATS_* offsets) and per-level excitation counts
STATS_ION_MCC = 42
STATS_EXC_LEVELS = STATS_ION_MCC + warp_ion_mcc.ION_STATS_COUNT
# v2.2.0 SEE stage (warp_see.py): tallies of the wall's secondary emission per sync interval (after the v2.3.0 blocks)
STATS_SEE_IMPACTS = STATS_EXC_LEVELS + MAX_EXCITATION_LEVELS   # electron impacts on the emitting wall
STATS_SEE_EMITTED = STATS_SEE_IMPACTS + 1                        # emitted macro-electrons (electron-induced)
STATS_SEE_ION_EMITTED = STATS_SEE_IMPACTS + 2                    # emitted macro-electrons (ion-induced)
STATS_SEE_BACKSCATTERED = STATS_SEE_IMPACTS + 3                  # elastic + inelastic among the emitted
STATS_SEE_KE = STATS_SEE_IMPACTS + 4                             # W-scaled emitted kinetic energy
STATS_SEE_PZ = STATS_SEE_IMPACTS + 5                             # W-scaled emitted axial momentum
STATS_SEE_YIELD_SUM = STATS_SEE_IMPACTS + 6                      # sum of delta over the electron impacts
STATS_SEE_CLAMPED = STATS_SEE_IMPACTS + 7                        # impacts whose yield exceeded the per-impact cap
# v2.5.0 (metastables_v1): electron-impact events on the metastable pool (stepwise births are ALSO in the STATS_MCC ionisation count)
STATS_STEPWISE = STATS_SEE_CLAMPED + 1
STATS_SUPERELASTIC = STATS_SEE_CLAMPED + 2
# Physical weight-summed boundary counts (anode, exit, wall) for exact current/continuity under variable-weight resampling
STATS_E_WCOUNTS = STATS_SUPERELASTIC + 1
STATS_I_WCOUNTS = STATS_E_WCOUNTS + 3
STATS_SIZE = STATS_I_WCOUNTS + 3


def padded_dim(count: int, block: int) -> int:
    """Launch dimension rounded up so every tile block is fully populated."""

    return ((max(int(count), 1) + block - 1) // block) * block


def warp_available() -> bool:
    return wp is not None


def resolve_device(device: str):
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is unavailable")
    wp.init()
    requested = device.strip().lower()
    if requested == "cuda":
        requested = "cuda:0"
    if requested != "cpu" and not requested.startswith("cuda:"):
        raise PIC2DDeviceError("device must be 'cpu', 'cuda', or 'cuda:N'")
    try:
        return wp.get_device(requested)
    except (RuntimeError, ValueError) as error:
        raise PIC2DDeviceError(f"Warp device {requested!r} is unavailable") from error


def device_available(device: str) -> bool:
    try:
        resolve_device(device)
    except PIC2DDeviceError:
        return False
    return True


def stream_seed(seed: int, step: int, stream: int) -> int:
    digest = sha256(f"{seed}:{step}:{stream}".encode("ascii")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


if wp is not None:
    F64 = wp.float64
    F32 = wp.float32

    from .bspline_tsc import (
        deposit_tsc_fixed_kernel,
        deposit_tsc_fixed_q_kernel,
        deposit_tsc_fixed_w_kernel,
        tsc_dweights_vec,
        tsc_indices_1d,
        tsc_weights_vec,
    )
    from .magnetized_pusher import exact_angle_boris_wp, gather_b_bilinear_wp

    # ------------------------------------------------------------------ deposition
    @wp.kernel
    def deposit_fixed_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, scale: F64,
        accumulator: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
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
        wp.atomic_add(accumulator, base, wp.int64(wp.rint(w00 * scale)))
        wp.atomic_add(accumulator, base + stride, wp.int64(wp.rint(w10 * scale)))
        wp.atomic_add(accumulator, base + 1, wp.int64(wp.rint(w01 * scale)))
        wp.atomic_add(accumulator, base + stride + 1, wp.int64(wp.rint(w11 * scale)))

    @wp.kernel
    def deposit_fixed_q_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, scale: F64,
        accumulator: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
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
        qm = wp.int64(wp.max(charge_state[p], 1))
        wp.atomic_add(accumulator, base, wp.int64(wp.rint(w00 * scale)) * qm)
        wp.atomic_add(accumulator, base + stride, wp.int64(wp.rint(w10 * scale)) * qm)
        wp.atomic_add(accumulator, base + 1, wp.int64(wp.rint(w01 * scale)) * qm)
        wp.atomic_add(accumulator, base + stride + 1, wp.int64(wp.rint(w11 * scale)) * qm)

    @wp.kernel
    def deposit_fixed_w_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32), weight_mult: wp.array(dtype=F64),
        slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, scale: F64,
        accumulator: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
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
        qm = wp.int64(wp.max(charge_state[p], 1))
        wp_scale = weight_mult[p] * scale
        wp.atomic_add(accumulator, base, wp.int64(wp.rint(w00 * wp_scale)) * qm)
        wp.atomic_add(accumulator, base + stride, wp.int64(wp.rint(w10 * wp_scale)) * qm)
        wp.atomic_add(accumulator, base + 1, wp.int64(wp.rint(w01 * wp_scale)) * qm)
        wp.atomic_add(accumulator, base + stride + 1, wp.int64(wp.rint(w11 * wp_scale)) * qm)

    @wp.kernel
    def int_to_charge_kernel(accumulator: wp.array(dtype=wp.int64), factor: F64, out: wp.array(dtype=F64)):
        n = wp.tid()
        out[n] = F64(accumulator[n]) * factor

    @wp.kernel
    def deposit_moment_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), slot: int,
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        weight_sum: wp.array(dtype=F64), vr_sum: wp.array(dtype=F64), vt_sum: wp.array(dtype=F64),
        vz_sum: wp.array(dtype=F64), v2_sum: wp.array(dtype=F64),
        weight_mult: wp.array(dtype=F64), weighted: int,
    ):
        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        stride = nz + 1
        base = i * stride + j
        w_p = weight_mult[p] if weighted != 0 else F64(1.0)
        v2 = vr[p] * vr[p] + vt[p] * vt[p] + vz[p] * vz[p]
        for k in range(4):
            di = k % 2
            dj = k // 2
            w = F64(0.0)
            if k == 0:
                w = (F64(1.0) - s) * (F64(1.0) - t) * w_p
            elif k == 1:
                w = s * (F64(1.0) - t) * w_p
            elif k == 2:
                w = (F64(1.0) - s) * t * w_p
            else:
                w = s * t * w_p
            n = base + di * stride + dj
            wp.atomic_add(weight_sum, n, w)
            wp.atomic_add(vr_sum, n, w * vr[p])
            wp.atomic_add(vt_sum, n, w * vt[p])
            wp.atomic_add(vz_sum, n, w * vz[p])
            wp.atomic_add(v2_sum, n, w * v2)

    # ------------------------------------------------------------------ field solve
    @wp.kernel
    def source_kernel(
        q_e: wp.array(dtype=F64), q_i: wp.array(dtype=F64), ratio: wp.array(dtype=F64),
        surface: wp.array(dtype=F64), offset: wp.array(dtype=F64), unknown: wp.array(dtype=wp.int32),
        rhs: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            rhs[n] = F64(0.0)
        else:
            rhs[n] = (q_e[n] + q_i[n]) * ratio[n] + surface[n] - offset[n]

    @wp.kernel
    def host_source_kernel(
        q_e: wp.array(dtype=F64), q_i: wp.array(dtype=F64), ratio: wp.array(dtype=F64),
        surface: wp.array(dtype=F64), source: wp.array(dtype=F64),
    ):
        n = wp.tid()
        source[n] = (q_e[n] + q_i[n]) * ratio[n] + surface[n]

    @wp.kernel
    def matvec_kernel(
        x: wp.array(dtype=F64), unknown: wp.array(dtype=wp.int32),
        cond_r: wp.array(dtype=F64), cond_z: wp.array(dtype=F64), nr: int, nz: int,
        out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            out[n] = F64(0.0)
            return
        stride = nz + 1
        i = n / stride
        j = n - i * stride
        xi = x[n]
        acc = F64(0.0)
        if i < nr:
            acc += cond_r[i * stride + j] * (xi - x[n + stride])
        if i > 0:
            acc += cond_r[(i - 1) * stride + j] * (xi - x[n - stride])
        if j < nz:
            acc += cond_z[i * nz + j] * (xi - x[n + 1])
        if j > 0:
            acc += cond_z[i * nz + j - 1] * (xi - x[n - 1])
        out[n] = acc

    @wp.kernel
    def ecsim_chi_kernel(
        q_e: wp.array(dtype=F64), inv_shape_vol: wp.array(dtype=F64), plasma_node: wp.array(dtype=wp.int32),
        chi_scale: F64, chi_out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if plasma_node[n] != 0:
            chi_out[n] = chi_scale * wp.abs(q_e[n]) * inv_shape_vol[n]
        else:
            chi_out[n] = F64(0.0)

    @wp.kernel
    def ecsim_cond_r_kernel(
        base_cond_r: wp.array(dtype=F64), plasma_cond_r: wp.array(dtype=F64), chi: wp.array(dtype=F64),
        nz: int, cond_r_out: wp.array(dtype=F64),
    ):
        e = wp.tid()
        stride = nz + 1
        i = e / stride
        j = e - i * stride
        n0 = i * stride + j
        n1 = n0 + stride
        chi_edge = F64(0.5) * (chi[n0] + chi[n1])
        cond_r_out[e] = base_cond_r[e] + plasma_cond_r[e] * chi_edge

    @wp.kernel
    def ecsim_cond_z_kernel(
        base_cond_z: wp.array(dtype=F64), plasma_cond_z: wp.array(dtype=F64), chi: wp.array(dtype=F64),
        nz: int, cond_z_out: wp.array(dtype=F64),
    ):
        e = wp.tid()
        i = e / nz
        j = e - i * nz
        stride = nz + 1
        n0 = i * stride + j
        chi_edge = F64(0.5) * (chi[n0] + chi[n0 + 1])
        cond_z_out[e] = base_cond_z[e] + plasma_cond_z[e] * chi_edge

    @wp.kernel
    def ecsim_diag_offset_kernel(
        cond_r: wp.array(dtype=F64), cond_z: wp.array(dtype=F64), boundary: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32), nr: int, nz: int,
        inv_diag_out: wp.array(dtype=F64), offset_out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            inv_diag_out[n] = F64(0.0)
            offset_out[n] = F64(0.0)
            return
        stride = nz + 1
        i = n / stride
        j = n - i * stride
        bi = boundary[n]
        diag = F64(0.0)
        off = F64(0.0)
        if i < nr:
            c = cond_r[i * stride + j]
            diag += c
            off += c * (bi - boundary[n + stride])
        if i > 0:
            c = cond_r[(i - 1) * stride + j]
            diag += c
            off += c * (bi - boundary[n - stride])
        if j < nz:
            c = cond_z[i * nz + j]
            diag += c
            off += c * (bi - boundary[n + 1])
        if j > 0:
            c = cond_z[i * nz + j - 1]
            diag += c
            off += c * (bi - boundary[n - 1])
        inv_diag_out[n] = F64(1.0) / diag if diag > F64(0.0) else F64(0.0)
        offset_out[n] = off

    @wp.kernel
    def residual_kernel(rhs: wp.array(dtype=F64), ax: wp.array(dtype=F64), inv_diag: wp.array(dtype=F64),
                        r: wp.array(dtype=F64), z: wp.array(dtype=F64), p: wp.array(dtype=F64)):
        n = wp.tid()
        value = rhs[n] - ax[n]
        r[n] = value
        z[n] = inv_diag[n] * value
        p[n] = inv_diag[n] * value

    @wp.kernel
    def dot_stride_kernel(a: wp.array(dtype=F64), b: wp.array(dtype=F64), count: int, threads: int,
                          partial: wp.array(dtype=F64)):
        # Fixed-structure (deterministic) stage 1: thread k sums indices k, k+T, k+2T, ...
        k = wp.tid()
        acc = F64(0.0)
        n = k
        while n < count:
            acc += a[n] * b[n]
            n += threads
        partial[k] = acc

    @wp.kernel
    def dot2_stride_kernel(a: wp.array(dtype=F64), b: wp.array(dtype=F64), c: wp.array(dtype=F64),
                           count: int, threads: int, partial_ab: wp.array(dtype=F64), partial_ac: wp.array(dtype=F64)):
        k = wp.tid()
        acc1 = F64(0.0)
        acc2 = F64(0.0)
        n = k
        while n < count:
            acc1 += a[n] * b[n]
            acc2 += a[n] * c[n]
            n += threads
        partial_ab[k] = acc1
        partial_ac[k] = acc2

    @wp.kernel
    def reduce_stage_kernel(partial_in: wp.array(dtype=F64), count: int, group: int, partial_out: wp.array(dtype=F64)):
        k = wp.tid()
        start = k * group
        stop = wp.min(start + group, count)
        acc = F64(0.0)
        for n in range(start, stop):
            acc += partial_in[n]
        partial_out[k] = acc

    @wp.kernel
    def final_sum_kernel(partial: wp.array(dtype=F64), count: int, out: wp.array(dtype=F64), slot: int):
        acc = F64(0.0)
        for k in range(count):
            acc += partial[k]
        out[slot] = acc

    @wp.kernel
    def alpha_kernel(scalars: wp.array(dtype=F64)):
        # scalars: [rho, pq, alpha, beta, rho_new, rr]; a converged (zero) residual
        # makes every further iteration an exact no-op instead of 0/0.
        if scalars[1] > F64(0.0):
            scalars[2] = scalars[0] / scalars[1]
        else:
            scalars[2] = F64(0.0)

    @wp.kernel
    def update_kernel(x: wp.array(dtype=F64), r: wp.array(dtype=F64), z: wp.array(dtype=F64),
                      p: wp.array(dtype=F64), q: wp.array(dtype=F64), inv_diag: wp.array(dtype=F64),
                      scalars: wp.array(dtype=F64)):
        n = wp.tid()
        alpha = scalars[2]
        x[n] = x[n] + alpha * p[n]
        rn = r[n] - alpha * q[n]
        r[n] = rn
        z[n] = inv_diag[n] * rn

    @wp.kernel
    def beta_kernel(scalars: wp.array(dtype=F64)):
        if scalars[0] > F64(0.0):
            scalars[3] = scalars[4] / scalars[0]
        else:
            scalars[3] = F64(0.0)
        scalars[0] = scalars[4]

    @wp.kernel
    def direction_kernel(p: wp.array(dtype=F64), z: wp.array(dtype=F64), scalars: wp.array(dtype=F64)):
        n = wp.tid()
        p[n] = z[n] + scalars[3] * p[n]

    @wp.kernel
    def efield_kernel(
        phi: wp.array(dtype=F64), code_r: wp.array(dtype=wp.int32), code_z: wp.array(dtype=wp.int32),
        dr: F64, dz: F64, nz: int, e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64),
    ):
        # codes: 0 none, 1 central, 2 forward2, 3 forward1, 4 backward2, 5 backward1
        n = wp.tid()
        stride = nz + 1
        cr = code_r[n]
        value = F64(0.0)
        if cr == 1:
            value = -(phi[n + stride] - phi[n - stride]) / (F64(2.0) * dr)
        elif cr == 2:
            value = -(F64(-3.0) * phi[n] + F64(4.0) * phi[n + stride] - phi[n + 2 * stride]) / (F64(2.0) * dr)
        elif cr == 3:
            value = -(phi[n + stride] - phi[n]) / dr
        elif cr == 4:
            value = -(F64(3.0) * phi[n] - F64(4.0) * phi[n - stride] + phi[n - 2 * stride]) / (F64(2.0) * dr)
        elif cr == 5:
            value = -(phi[n] - phi[n - stride]) / dr
        e_r[n] = value
        cz = code_z[n]
        value = F64(0.0)
        if cz == 1:
            value = -(phi[n + 1] - phi[n - 1]) / (F64(2.0) * dz)
        elif cz == 2:
            value = -(F64(-3.0) * phi[n] + F64(4.0) * phi[n + 1] - phi[n + 2]) / (F64(2.0) * dz)
        elif cz == 3:
            value = -(phi[n + 1] - phi[n]) / dz
        elif cz == 4:
            value = -(F64(3.0) * phi[n] - F64(4.0) * phi[n - 1] + phi[n - 2]) / (F64(2.0) * dz)
        elif cz == 5:
            value = -(phi[n] - phi[n - 1]) / dz
        e_z[n] = value

    @wp.kernel
    def block_forward_kernel(
        g: wp.array(dtype=F64), c: wp.array(dtype=F64), b: wp.array(dtype=F64), y: wp.array(dtype=F64), i: int, m: int,
    ):
        # y_i = b_i - c_{i-1} * (G_{i-1} y_{i-1});  G stored row-major g[i, j, k].
        # One THOMAS_LANES-thread block per output j: lane q sums k = q, q+P, ...
        # (coalesced across lanes), then a deterministic tile reduction.
        t = wp.tid()
        lanes = wp.block_dim()
        j = t / lanes
        q = t % lanes
        acc = F64(0.0)
        if i > 0:
            prev = i - 1
            base_g = prev * m * m + j * m
            base_y = prev * m
            k = q
            while k < m:
                acc += g[base_g + k] * y[base_y + k]
                k += lanes
        value = wp.tile_extract(wp.tile_sum(wp.tile(acc)), 0)
        if q == 0:
            if i == 0:
                y[j] = b[j]
            else:
                y[i * m + j] = b[i * m + j] - c[(i - 1) * m + j] * value

    @wp.kernel
    def block_backward_kernel(
        g: wp.array(dtype=F64), c: wp.array(dtype=F64), y: wp.array(dtype=F64), x: wp.array(dtype=F64), i: int, m: int, last: int,
    ):
        # x_i = G_i (y_i - c_i * x_{i+1})
        t = wp.tid()
        lanes = wp.block_dim()
        j = t / lanes
        q = t % lanes
        base_g = i * m * m + j * m
        base = i * m
        acc = F64(0.0)
        k = q
        if i == last:
            while k < m:
                acc += g[base_g + k] * y[base + k]
                k += lanes
        else:
            nxt = (i + 1) * m
            while k < m:
                acc += g[base_g + k] * (y[base + k] - c[base + k] * x[nxt + k])
                k += lanes
        value = wp.tile_extract(wp.tile_sum(wp.tile(acc)), 0)
        if q == 0:
            x[base + j] = value

    @wp.kernel
    def apply_dirichlet_kernel(x: wp.array(dtype=F64), boundary: wp.array(dtype=F64), unknown: wp.array(dtype=wp.int32),
                               phi: wp.array(dtype=F64)):
        n = wp.tid()
        if unknown[n] == 0:
            phi[n] = boundary[n]
        else:
            phi[n] = x[n]

    @wp.kernel
    def axpy_kernel(y: wp.array(dtype=F64), a: F64, x: wp.array(dtype=F64)):
        n = wp.tid()
        y[n] = y[n] + a * x[n]

    @wp.kernel
    def abs_axpy_kernel(y: wp.array(dtype=F64), a: wp.array(dtype=F64), x: wp.array(dtype=F64)):
        n = wp.tid()
        y[n] = y[n] + a[n] * wp.abs(x[n])

    # ------------------------------------------------------------------ particles
    @wp.func
    def relativistic_boris(
        vx: F64, vy: F64, vz: F64, ex: F64, ez: F64, bx: F64, bz: F64, charge: F64, mass: F64, dt: F64
    ):
        c2 = F64(299792458.0) * F64(299792458.0)
        speed2 = vx * vx + vy * vy + vz * vz
        gamma = F64(1.0) / wp.sqrt(F64(1.0) - speed2 / c2)
        ux = gamma * vx
        uy = gamma * vy
        uz = gamma * vz
        half_kick = charge * dt / (F64(2.0) * mass)
        ux_m = ux + half_kick * ex
        uy_m = uy
        uz_m = uz + half_kick * ez
        gamma_m = wp.sqrt(F64(1.0) + (ux_m * ux_m + uy_m * uy_m + uz_m * uz_m) / c2)
        tx = charge * dt * bx / (F64(2.0) * mass * gamma_m)
        tz = charge * dt * bz / (F64(2.0) * mass * gamma_m)
        t2 = tx * tx + tz * tz
        sx = F64(2.0) * tx / (F64(1.0) + t2)
        sz = F64(2.0) * tz / (F64(1.0) + t2)
        upx = ux_m + (uy_m * tz - uz_m * F64(0.0))
        upy = uy_m + (uz_m * tx - ux_m * tz)
        upz = uz_m + (ux_m * F64(0.0) - uy_m * tx)
        ux_p = ux_m + (upy * sz - upz * F64(0.0))
        uy_p = uy_m + (upz * sx - upx * sz)
        uz_p = uz_m + (upx * F64(0.0) - upy * sx)
        ux_n = ux_p + half_kick * ex
        uy_n = uy_p
        uz_n = uz_p + half_kick * ez
        gamma_n = wp.sqrt(F64(1.0) + (ux_n * ux_n + uy_n * uy_n + uz_n * uz_n) / c2)
        return wp.vec3d(ux_n / gamma_n, uy_n / gamma_n, uz_n / gamma_n)

    @wp.func
    def kinetic_energy(vx: F64, vy: F64, vz: F64, mass_weight: F64) -> F64:
        c2 = F64(299792458.0) * F64(299792458.0)
        speed2 = vx * vx + vy * vy + vz * vz
        gm1 = speed2 / c2 / (F64(1.0) + wp.sqrt(F64(1.0) - speed2 / c2))
        return gm1 * mass_weight * c2

    @wp.kernel
    def push_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32), charge_state: wp.array(dtype=wp.int32),
        e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64), b_r: wp.array(dtype=F64), b_z: wp.array(dtype=F64),
        dr: F64, dz: F64, z_min: F64, z_max: F64, nr: int, nz: int,
        plasma_cell: wp.array(dtype=wp.int32), top_cell: wp.array(dtype=wp.int32), plasma_node: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), slot: int,
        charge: F64, mass: F64, weight: F64, dt: F64, scale: F64, charge_sign: wp.int64,
        wall_accumulator: wp.array(dtype=wp.int64),
        stats: wp.array(dtype=F64), count_slot: int, energy_slot: int,
        accumulate: int, wall_columns: wp.array(dtype=F64), wall_column_energy: wp.array(dtype=F64),
        exit_bins: wp.array(dtype=F64),
        # v2.0 plume block: far-field side boundary, front face, momentum tallies and plume histograms
        has_plume: int, z_exit: F64, r_outer: F64, r_exit: F64, pz_slot: int, body_slot: int, is_ion: int,
        side_bins: wp.array(dtype=F64), theta_bins: wp.array(dtype=F64), iedf_bins: wp.array(dtype=F64), iedf_scale: F64,
        theta_scale: F64,
        # v2.2.0: per-slot wall-impact flag consumed by the SEE stage (warp_see.py) at the end of the step; the dead
        # slot keeps its pre-push arrays, from which the stage reconstructs the impact
        wall_hit: wp.array(dtype=wp.int32),
        # v2.5.0 (neutrals_spatial_v1): wall / anode ions recycle ``recycle_weight`` atoms at their last plasma cell
        # (0 for electrons, for the exit / far field, for the body face, and without the spatial model)
        recycle_cell: wp.array(dtype=wp.int64), recycle_units: int,
        # Lewis (1970) energy-conserving staggered edge-field gather (ec_gather=1 reads phi directly)
        phi: wp.array(dtype=F64), ec_gather: int,
        # Impact #4 (TSC 2nd-order B-spline) and Impact #5 (exact-angle / subcycled magnetized pusher)
        fold_map: wp.array(dtype=wp.int32), shape_order: int,
        pusher_mode: int, max_sub_omega_ce_dt: F64, max_substeps: int,
        # Impact #6 (variable-weight macro-particles)
        weight_mult: wp.array(dtype=F64), weighted: int, wcount_slot: int,
    ):
        # stats layout (see WarpBackend.STATS): counts at count_slot+code-1, energies at
        # energy_slot+code-1, momenta at pz_slot+code-1, work at 0, max speed^2 at 1, invalid at 2,
        # total impulse at STATS_PZ_IMPULSE, electric impulse at STATS_PZ_ELECTRIC.
        # No early returns: the per-particle work, speed^2 and impulses are reduced per
        # block with tile sums (launch dim padded to PARTICLE_BLOCK).
        p = wp.tid()
        active = 0
        if p < slots[slot]:
            if alive[p] != 0:
                active = 1
        work = F64(0.0)
        speed2 = F64(0.0)
        dpz = F64(0.0)
        epz = F64(0.0)
        if active != 0:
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
            w_p = weight_mult[p] if weighted != 0 else F64(1.0)
            mass_weight = mass * weight * w_p
            k_before = kinetic_energy(vx0, vy0, vz0, mass_weight)
            q_int = wp.max(charge_state[p], 1)
            q_eff = charge * F64(q_int)
            q_sign_eff = charge_sign * wp.int64(q_int)
            if ec_gather == 2:
                # Exact implicit-midpoint ECsim electron advance (Lapenta 2017):
                # v_bar = alpha_p * (v^n + (q*dt / 2m) * E^{n+theta}),
                # v^{n+1} = 2*v_bar - v^n, position advances with exact midpoint v_bar * dt.
                hk = q_eff * dt / (F64(2.0) * mass)
                br_b = hk * bx
                bz_b = hk * bz
                inv_d = F64(1.0) / (F64(1.0) + br_b * br_b + bz_b * bz_b)
                ux = vx0 + hk * ex
                uy = vy0
                uz = vz0 + hk * ez
                vbar_r = ((F64(1.0) + br_b * br_b) * ux + bz_b * uy + (br_b * bz_b) * uz) * inv_d
                vbar_t = (-bz_b * ux + uy + br_b * uz) * inv_d
                vbar_z = ((br_b * bz_b) * ux - br_b * uy + (F64(1.0) + bz_b * bz_b) * uz) * inv_d
                vx_n1 = F64(2.0) * vbar_r - vx0
                vy_n1 = F64(2.0) * vbar_t - vy0
                vz_n1 = F64(2.0) * vbar_z - vz0
                x_new = rp + vbar_r * dt
                y_new = vbar_t * dt
                r_new = wp.sqrt(x_new * x_new + y_new * y_new)
                cos_a = F64(1.0)
                sin_a = F64(0.0)
                if r_new > F64(0.0):
                    cos_a = x_new / r_new
                    sin_a = y_new / r_new
                vr_new = vx_n1 * cos_a + vy_n1 * sin_a
                vt_new = -vx_n1 * sin_a + vy_n1 * cos_a
                vz_new = vz_n1
                z_new = zp + vbar_z * dt
            elif pusher_mode == 1:
                v = exact_angle_boris_wp(vx0, vy0, vz0, ex, ez, bx, bz, q_eff, mass, dt)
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
            elif pusher_mode == 2:
                c_sub = F64(299792458.0)
                inv_c2_sub = F64(1.0) / (c_sub * c_sub)
                sp2_0 = vx0 * vx0 + vy0 * vy0 + vz0 * vz0
                gamma0 = F64(1.0) / wp.sqrt(F64(1.0) - sp2_0 * inv_c2_sub)
                b_mag0 = wp.sqrt(bx * bx + bz * bz)
                omega_dt = wp.abs(q_eff) * b_mag0 * wp.abs(dt) / (mass * gamma0)
                n_sub = wp.clamp(int(wp.ceil(omega_dt / max_sub_omega_ce_dt)), 1, max_substeps)
                dt_sub = dt / F64(n_sub)
                half_dt_sub = F64(0.5) * dt_sub
                rs = rp
                zs = zp
                vrs = vx0
                vts = vy0
                vzs = vz0
                xs = rs + vrs * half_dt_sub
                ys = vts * half_dt_sub
                r_tmp = wp.sqrt(xs * xs + ys * ys)
                ca = F64(1.0)
                sa = F64(0.0)
                if r_tmp > F64(0.0):
                    ca = xs / r_tmp
                    sa = ys / r_tmp
                vr_tmp = vrs * ca + vts * sa
                vt_tmp = -vrs * sa + vts * ca
                rs = r_tmp
                zs = zs + vzs * half_dt_sub
                vrs = vr_tmp
                vts = vt_tmp
                hit_b = 0
                if zs < z_min or zs >= z_max or (has_plume != 0 and zs >= z_exit and rs >= r_outer):
                    hit_b = 1
                else:
                    fi_0 = int(wp.floor(rs / dr))
                    jj_0 = wp.clamp(int(wp.floor((zs - z_min) / dz)), 0, nz - 1)
                    if fi_0 < 0 or fi_0 >= nr or plasma_cell[fi_0 * nz + jj_0] == 0:
                        hit_b = 1
                for ks in range(n_sub):
                    if hit_b != 0:
                        break
                    bk = gather_b_bilinear_wp(b_r, b_z, rs, zs, dr, dz, z_min, nr, nz)
                    # Re-gather E(rs, zs) at substep midpoint so electrons leaving a steep sheath
                    # do not experience a frozen sheath E-field over the remainder of dt!
                    frs = wp.clamp(rs / dr, F64(0.0), F64(nr))
                    fzs = wp.clamp((zs - z_min) / dz, F64(0.0), F64(nz))
                    is_c = wp.clamp(int(wp.floor(frs)), 0, nr - 1)
                    js_c = wp.clamp(int(wp.floor(fzs)), 0, nz - 1)
                    ss_c = frs - F64(is_c)
                    ts_c = fzs - F64(js_c)
                    ns00 = is_c * stride + js_c
                    ns10 = ns00 + stride
                    if ec_gather != 0 or shape_order == 2:
                        ex_k = -((F64(1.0) - ts_c) * (phi[ns10] - phi[ns00]) + ts_c * (phi[ns10 + 1] - phi[ns00 + 1])) / dr
                        ez_k = -((F64(1.0) - ss_c) * (phi[ns00 + 1] - phi[ns00]) + ss_c * (phi[ns10 + 1] - phi[ns10])) / dz
                    else:
                        ex_k = (F64(1.0) - ss_c) * (F64(1.0) - ts_c) * e_r[ns00] + ss_c * (F64(1.0) - ts_c) * e_r[ns10] + (F64(1.0) - ss_c) * ts_c * e_r[ns00 + 1] + ss_c * ts_c * e_r[ns10 + 1]
                        ez_k = (F64(1.0) - ss_c) * (F64(1.0) - ts_c) * e_z[ns00] + ss_c * (F64(1.0) - ts_c) * e_z[ns10] + (F64(1.0) - ss_c) * ts_c * e_z[ns00 + 1] + ss_c * ts_c * e_z[ns10 + 1]
                    vk = exact_angle_boris_wp(vrs, vts, vzs, ex_k, ez_k, bk[0], bk[1], q_eff, mass, dt_sub)
                    vrs = vk[0]
                    vts = vk[1]
                    vzs = vk[2]
                    d_dt = dt_sub
                    if ks == n_sub - 1:
                        d_dt = half_dt_sub
                    xs = rs + vrs * d_dt
                    ys = vts * d_dt
                    r_tmp = wp.sqrt(xs * xs + ys * ys)
                    ca = F64(1.0)
                    sa = F64(0.0)
                    if r_tmp > F64(0.0):
                        ca = xs / r_tmp
                        sa = ys / r_tmp
                    vr_tmp = vrs * ca + vts * sa
                    vt_tmp = -vrs * sa + vts * ca
                    rs = r_tmp
                    zs = zs + vzs * d_dt
                    vrs = vr_tmp
                    vts = vt_tmp
                    # Stop subcycling immediately if the particle hits a boundary or solid wall
                    if zs < z_min or zs >= z_max or (has_plume != 0 and zs >= z_exit and rs >= r_outer):
                        break
                    fi_s = int(wp.floor(rs / dr))
                    jj_s = wp.clamp(int(wp.floor((zs - z_min) / dz)), 0, nz - 1)
                    if fi_s < 0 or fi_s >= nr or plasma_cell[fi_s * nz + jj_s] == 0:
                        break
                r_new = rs
                z_new = zs
                vr_new = vrs
                vt_new = vts
                vz_new = vzs
            else:
                v = relativistic_boris(vx0, vy0, vz0, ex, ez, bx, bz, q_eff, mass, dt)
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
            k_after = kinetic_energy(vr_new, vt_new, vz_new, mass_weight)
            work = k_after - k_before
            speed2 = vr_new * vr_new + vt_new * vt_new + vz_new * vz_new
            dpz = mass_weight * (vz_new - vz0)
            epz = q_eff * weight * w_p * dt * ez
            # boundary classification (identical to kernels.classify_boundary)
            code = 0
            if z_new < z_min:
                code = 1
            elif z_new >= z_max:
                code = 2
            elif has_plume != 0 and z_new >= z_exit and r_new >= r_outer:
                code = 2
            else:
                fi = int(wp.floor(r_new / dr))
                jj = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
                inside = 0
                if fi < nr:
                    if plasma_cell[fi * nz + jj] != 0:
                        inside = 1
                if inside == 0:
                    code = 3
                    if fi > nr:
                        code = 4
            if code == 0:
                r[p] = r_new
                z[p] = z_new
                vr[p] = vr_new
                vt[p] = vt_new
                vz[p] = vz_new
            else:
                alive[p] = 0
                if code == 4:
                    wp.atomic_add(stats, 2, F64(1.0))
                else:
                    wp.atomic_add(stats, count_slot + code - 1, F64(1.0))
                    wp.atomic_add(stats, wcount_slot + code - 1, w_p)
                    wp.atomic_add(stats, energy_slot + code - 1, k_after)
                    wp.atomic_add(stats, pz_slot + code - 1, mass_weight * vz_new)
                    if code == 3 and has_plume != 0 and zp >= z_exit and r_new >= r_exit:
                        wp.atomic_add(stats, body_slot, w_p)
                    elif recycle_units > 0 and code != 2:
                        # v2.5.0: the absorbed ion returns as thermal atoms in its last plasma cell (spawned at the next neutral sub-step)
                        wp.atomic_add(recycle_cell, i * nz + j, wp.int64(wp.rint(F64(recycle_units) * w_p)))
                    if code == 3:
                        # renormalised bilinear surface deposit on plasma nodes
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
                        if total <= F64(0.0):
                            wp.atomic_add(stats, 2, F64(1.0))
                        else:
                            wall_hit[p] = 1
                            wp_wall = w_p * scale
                            wp.atomic_add(wall_accumulator, m00, wp.int64(wp.rint(a00 / total * wp_wall)) * q_sign_eff)
                            wp.atomic_add(wall_accumulator, m10, wp.int64(wp.rint(a10 / total * wp_wall)) * q_sign_eff)
                            wp.atomic_add(wall_accumulator, m01, wp.int64(wp.rint(a01 / total * wp_wall)) * q_sign_eff)
                            wp.atomic_add(wall_accumulator, m11, wp.int64(wp.rint(a11 / total * wp_wall)) * q_sign_eff)
                            if accumulate != 0:
                                col = wp.clamp(int((z_new - z_min) / dz), 0, nz - 1)
                                wp.atomic_add(wall_columns, col, w_p)
                                wp.atomic_add(wall_column_energy, col, k_after)
                    elif code == 2:
                        if accumulate != 0:
                            if z_new >= z_max:
                                bin_index = wp.clamp(int(r_new / dr), 0, nr - 1)
                                wp.atomic_add(exit_bins, bin_index, w_p)
                            else:
                                side_index = wp.clamp(int((z_new - z_min) / dz), 0, nz - 1)
                                wp.atomic_add(side_bins, side_index, w_p)
                            if is_ion != 0:
                                # ion current per solid angle about the aperture centre and the IEDF (as the CPU reference)
                                theta = wp.degrees(wp.atan2(r_new, wp.max(z_new - z_exit, F64(0.0))))
                                wp.atomic_add(theta_bins, wp.clamp(int(theta * theta_scale), 0, THETA_BINS - 1), w_p)
                                energy_ev = k_after / (weight * w_p * F64(1.602176634e-19))
                                wp.atomic_add(iedf_bins, wp.clamp(int(energy_ev * iedf_scale), 0, IEDF_BINS - 1), w_p)
        # block reductions (deterministic tree order) replace 2 same-address atomics per particle
        block_work = wp.tile_sum(wp.tile(work))
        wp.tile_atomic_add(stats, block_work, offset=0)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=STATS_PZ_IMPULSE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(epz)), offset=STATS_PZ_ELECTRIC)
        block_speed = wp.tile_extract(wp.tile_max(wp.tile(speed2)), 0)
        if p % wp.block_dim() == 0:
            wp.atomic_max(stats, 1, block_speed)

    @wp.kernel
    def wall_int_to_charge_kernel(accumulator: wp.array(dtype=wp.int64), factor: F64, surface: wp.array(dtype=F64)):
        n = wp.tid()
        surface[n] = surface[n] + F64(accumulator[n]) * factor
        accumulator[n] = wp.int64(0)

    # ------------------------------------------------------------------ MCC
    @wp.func
    def sigma_lookup(table: wp.array(dtype=F64), points: int, step_ev: F64, max_ev: F64, energy: F64, process: int) -> F64:
        e = wp.clamp(energy, F64(0.0), max_ev)
        position = e / step_ev
        index = wp.min(int(wp.floor(position)), points - 2)
        fraction = position - F64(index)
        lower = table[process * points + index]
        upper = table[process * points + index + 1]
        return lower + fraction * (upper - lower)

    @wp.func
    def isotropic(speed: F64, u1: F64, u2: F64):
        cos_chi = F64(1.0) - F64(2.0) * u1
        sin_chi = wp.sqrt(wp.max(F64(0.0), F64(1.0) - cos_chi * cos_chi))
        phi = F64(6.283185307179586) * u2
        return wp.vec3d(speed * sin_chi * wp.cos(phi), speed * sin_chi * wp.sin(phi), speed * cos_chi)

    @wp.func
    def rotate_about_field(vr: F64, vt: F64, vz: F64, br: F64, bz: F64, phi: F64):
        # v2.1.0 perpendicular-rotation Bohm model: Rodrigues rotation of (v_r, v_theta, v_z) about the unit field
        # b = (b_r, 0, b_z) / |B| by phi - v_parallel invariant, |v| preserved, gyro-phase reset (same operation
        # order as sensitivity.rotate_about_field); |B| = 0 leaves the velocity unchanged
        b_mag = wp.sqrt(br * br + bz * bz)
        if b_mag <= F64(0.0):
            return wp.vec3d(vr, vt, vz)
        nr = br / b_mag
        nz = bz / b_mag
        c = wp.cos(phi)
        s = wp.sin(phi)
        k = (nr * vr + nz * vz) * (F64(1.0) - c)
        return wp.vec3d(vr * c + (-nz * vt) * s + nr * k, vt * c + (nz * vr - nr * vz) * s, vz * c + (nr * vt) * s + nz * k)

    @wp.kernel
    def mcc_kernel(
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), seed_table: wp.array(dtype=wp.int32), counter: wp.array(dtype=wp.int32),
        probability: F64, nu_max: F64, neutral_density_ctrl: wp.array(dtype=F64),
        table: wp.array(dtype=F64), points: int, step_ev: F64, max_ev: F64,
        # v2.3.0: excitation levels = table rows 1 .. n_exc with thresholds exc_thresholds[k]; ionisation is row n_exc + 1.
        # One level reproduces the v1.x-v2.0.6 arithmetic exactly; per-level counts go to exc_level_slot + k when n_exc > 1.
        exc_thresholds: wp.array(dtype=F64), n_exc: int, exc_level_slot: int, threshold_ion: F64, b_ev: F64, ion_thermal: F64,
        ionize: wp.array(dtype=wp.int32), sec_vr: wp.array(dtype=F64), sec_vt: wp.array(dtype=F64), sec_vz: wp.array(dtype=F64),
        ion_vr: wp.array(dtype=F64), ion_vt: wp.array(dtype=F64), ion_vz: wp.array(dtype=F64),
        stats: wp.array(dtype=F64), tally_slot: int, flag_bound: int,
        # v2.0: positions + cell-centred neutral density shape (two-zone field), plume-birth and momentum tallies
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), shape_cell: wp.array(dtype=F64), has_plume: int, z_exit: F64,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, mass_weight: F64,
        # v2.0.5: born-ledger tallies (ion kinetic energy, axial momentum of the ionisation products) reduced
        # here with the other tallies instead of three strided sums + single-thread adds after the spawn
        ion_mass_weight: F64, ke_born_slot: int, pz_born_slot: int,
        # v2.5.0 (neutrals_spatial_v1 + metastables_v1): with ``spatial`` the density is the published per-cell field
        # (absolute, <= the ceiling) and the born ion samples the local gas (drift + thermal speed); the events book per-cell
        # atom sinks (real atoms: W, or W x branching for excitation into the pool).  ``meta_on`` adds two channels on the
        # metastable density after the ground processes (stepwise ionisation, then superelastic de-excitation).  Off
        # (spatial = 0, meta_on = 0) the arithmetic of the legacy path is untouched.
        spatial: int, density_cell: wp.array(dtype=F64), drift_r: wp.array(dtype=F64), drift_t: wp.array(dtype=F64),
        drift_z: wp.array(dtype=F64), thermal_cell: wp.array(dtype=F64), sink_iz: wp.array(dtype=wp.int64), sink_exc: wp.array(dtype=wp.int64),
        branching_units: wp.array(dtype=wp.int64), sink_unit: int,
        meta_on: int, meta_density_cell: wp.array(dtype=F64), meta_table: wp.array(dtype=F64), meta_points: int, meta_step_ev: F64,
        meta_max_ev: F64, meta_threshold: F64, meta_energy: F64, sink_miz: wp.array(dtype=wp.int64), sink_msuper: wp.array(dtype=wp.int64),
        stepwise_slot: int, superelastic_slot: int,
        e_weight: wp.array(dtype=F64), weighted: int,
    ):
        # No early returns: the five tallies (candidates, elastic, excitation,
        # ionisation, null) are reduced per block with tile sums.
        # The per-step seed comes from the device seed table (row = steps since the
        # last host sync, column 0 = MCC stream) so the launch is graph-capturable (v1.4).
        p = wp.tid()
        if p < flag_bound:
            ionize[p] = 0
        candidate = F64(0.0)
        outcome = 4  # 0 elastic, 1 excitation, 2 ionisation, 3 null, 4 no candidate, 5 stepwise ionisation, 6 superelastic
        dpz = F64(0.0)
        plume_birth = F64(0.0)
        ke_born = F64(0.0)
        pz_born = F64(0.0)
        active = 0
        if p < slots[0]:
            if alive[p] != 0:
                active = 1
        if active != 0:
            seed = seed_table[SEED_STREAMS * counter[0]]
            state = wp.rand_init(seed, p)
            u0 = F64(wp.randf(state))
            if u0 < probability:
                candidate = F64(1.0)
                w_p = e_weight[p] if weighted != 0 else F64(1.0)
                vx = vr[p]
                vy = vt[p]
                vzp = vz[p]
                speed2 = vx * vx + vy * vy + vzp * vzp
                speed = wp.sqrt(speed2)
                m_e = F64(9.1093837139e-31)
                ev = F64(1.602176634e-19)
                energy = F64(0.5) * m_e * speed2 / ev
                # the instantaneous n_g (n_g0 x scale) is device-resident so the CUDA-graph replay
                # sees every inventory update (a captured scalar would freeze it at capture time)
                neutral_density = neutral_density_ctrl[0]
                density = neutral_density
                cell = int(0)
                if has_plume != 0 or spatial != 0:
                    ci = wp.clamp(int(wp.floor(r[p] / dr)), 0, nr - 1)
                    cj = wp.clamp(int(wp.floor((z[p] - z_min) / dz)), 0, nz - 1)
                    cell = ci * nz + cj
                if spatial != 0:
                    density = density_cell[cell]
                elif has_plume != 0:
                    density = neutral_density * shape_cell[cell]
                nu0 = density * sigma_lookup(table, points, step_ev, max_ev, energy, 0) * speed
                # total excitation frequency over the levels (a single level: 0 + x == x, the legacy value bitwise)
                nu1 = F64(0.0)
                for k in range(n_exc):
                    nu_k = density * sigma_lookup(table, points, step_ev, max_ev, energy, 1 + k) * speed
                    if energy < exc_thresholds[k]:
                        nu_k = F64(0.0)
                    nu1 += nu_k
                nu2 = density * sigma_lookup(table, points, step_ev, max_ev, energy, 1 + n_exc) * speed
                if energy < threshold_ion:
                    nu2 = F64(0.0)
                selector = F64(wp.randf(state)) * nu_max
                c1 = nu0
                c2 = nu0 + nu1
                c3 = c2 + nu2
                # v2.5.0: the metastable channels follow the ground processes in the selector chain
                c4 = c3
                c5 = c3
                if meta_on != 0:
                    n_m = meta_density_cell[cell]
                    nu_step = n_m * sigma_lookup(meta_table, meta_points, meta_step_ev, meta_max_ev, energy, 0) * speed
                    if energy < meta_threshold:
                        nu_step = F64(0.0)
                    nu_super = n_m * sigma_lookup(meta_table, meta_points, meta_step_ev, meta_max_ev, energy, 1) * speed
                    c4 = c3 + nu_step
                    c5 = c4 + nu_super
                u2 = F64(wp.randf(state))
                u3 = F64(wp.randf(state))
                if selector < c1:
                    v = isotropic(speed, u2, u3)
                    vr[p] = v[0]
                    vt[p] = v[1]
                    vz[p] = v[2]
                    outcome = 0
                elif selector < c2:
                    # which level: the selector's position inside [c1, c2) split by the per-level frequencies (the same
                    # partition the CPU reference applies with its cumulative sums); one level -> level 0 without a test
                    level = int(0)
                    if n_exc > 1:
                        acc = F64(c1)
                        chosen = int(-1)
                        for k in range(n_exc):
                            nu_k = density * sigma_lookup(table, points, step_ev, max_ev, energy, 1 + k) * speed
                            if energy < exc_thresholds[k]:
                                nu_k = F64(0.0)
                            acc += nu_k
                            if chosen < 0 and selector < acc:
                                chosen = k
                        if chosen < 0:
                            chosen = n_exc - 1     # round-off at the upper edge: the last level
                        level = chosen
                        wp.atomic_add(stats, exc_level_slot + level, F64(1.0))
                    remaining = wp.max(energy - exc_thresholds[level], F64(0.0))
                    v = isotropic(wp.sqrt(F64(2.0) * remaining * ev / m_e), u2, u3)
                    vr[p] = v[0]
                    vt[p] = v[1]
                    vz[p] = v[2]
                    outcome = 1
                    if meta_on != 0:
                        # the declared share of this level ends in the metastable pool: a ground-atom sink at the event cell
                        wp.atomic_add(sink_exc, cell, wp.int64(wp.rint(F64(branching_units[level]) * w_p)))
                elif selector < c5:
                    # ionisation from the ground (selector < c3), stepwise ionisation from the pool ([c3, c4)) or
                    # superelastic de-excitation ([c4, c5)); the first two share the birth kinematics
                    if selector >= c4:
                        gained = energy + meta_energy
                        v = isotropic(wp.sqrt(F64(2.0) * gained * ev / m_e), u2, u3)
                        vr[p] = v[0]
                        vt[p] = v[1]
                        vz[p] = v[2]
                        outcome = 6
                        wp.atomic_add(sink_msuper, cell, wp.int64(wp.rint(F64(sink_unit) * w_p)))
                    else:
                        threshold = threshold_ion
                        if selector >= c3:
                            threshold = meta_threshold
                        available = wp.max(energy - threshold, F64(0.0))
                        u4 = F64(wp.randf(state))
                        secondary = b_ev * wp.tan(u4 * wp.atan(available / (F64(2.0) * b_ev)))
                        secondary = wp.clamp(secondary, F64(0.0), available)
                        primary = available - secondary
                        v = isotropic(wp.sqrt(F64(2.0) * primary * ev / m_e), u2, u3)
                        vr[p] = v[0]
                        vt[p] = v[1]
                        vz[p] = v[2]
                        u5 = F64(wp.randf(state))
                        u6 = F64(wp.randf(state))
                        sv = isotropic(wp.sqrt(F64(2.0) * secondary * ev / m_e), u5, u6)
                        sec_vr[p] = sv[0]
                        sec_vt[p] = sv[1]
                        sec_vz[p] = sv[2]
                        u7 = wp.max(F64(wp.randf(state)), F64(1.0e-30))
                        u8 = F64(wp.randf(state))
                        u9 = wp.max(F64(wp.randf(state)), F64(1.0e-30))
                        u10 = F64(wp.randf(state))
                        rad1 = wp.sqrt(F64(-2.0) * wp.log(u7))
                        rad2 = wp.sqrt(F64(-2.0) * wp.log(u9))
                        th = ion_thermal
                        ur = F64(0.0)
                        ut = F64(0.0)
                        uz = F64(0.0)
                        if spatial != 0:
                            # v2.5.0: the born ion samples the local gas (drift + thermal speed; feed temperature for an empty cell)
                            ur = drift_r[cell]
                            ut = drift_t[cell]
                            uz = drift_z[cell]
                            if thermal_cell[cell] > F64(0.0):
                                th = thermal_cell[cell]
                        ivr = ur + th * rad1 * wp.cos(F64(6.283185307179586) * u8)
                        ivt = ut + th * rad1 * wp.sin(F64(6.283185307179586) * u8)
                        ivz = uz + th * rad2 * wp.cos(F64(6.283185307179586) * u10)
                        ion_vr[p] = ivr
                        ion_vt[p] = ivt
                        ion_vz[p] = ivz
                        ionize[p] = 1
                        outcome = 2
                        if selector >= c3:
                            outcome = 5
                            wp.atomic_add(sink_miz, cell, wp.int64(wp.rint(F64(sink_unit) * w_p)))
                        elif spatial != 0:
                            wp.atomic_add(sink_iz, cell, wp.int64(wp.rint(F64(sink_unit) * w_p)))
                        if has_plume != 0 and z[p] >= z_exit:
                            plume_birth = w_p
                        # v2.0.5: the same per-particle values the removed energy_sum / momentum_sum kernels
                        # formed from ion_v* / sec_vz after the spawn (summation order differs -> round-off)
                        ke_born = kinetic_energy(ivr, ivt, ivz, ion_mass_weight * w_p)
                        pz_born = (ion_mass_weight * ivz + mass_weight * sv[2]) * w_p
                else:
                    outcome = 3
                if outcome != 3:
                    dpz = mass_weight * w_p * (vz[p] - vzp)
        e_flag = F64(0.0)
        x_flag = F64(0.0)
        i_flag = F64(0.0)
        n_flag = F64(0.0)
        s_flag = F64(0.0)
        q_flag = F64(0.0)
        if outcome == 0:
            e_flag = F64(1.0)
        elif outcome == 1:
            x_flag = F64(1.0)
        elif outcome == 2:
            i_flag = F64(1.0)
        elif outcome == 3:
            n_flag = F64(1.0)
        elif outcome == 5:
            i_flag = F64(1.0)      # a stepwise birth is an ion birth for the particle-count identity
            s_flag = F64(1.0)
        elif outcome == 6:
            q_flag = F64(1.0)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(candidate)), offset=tally_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(e_flag)), offset=tally_slot + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(x_flag)), offset=tally_slot + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(i_flag)), offset=tally_slot + 3)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(n_flag)), offset=tally_slot + 4)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=STATS_PZ_COLLISIONS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(plume_birth)), offset=STATS_ION_PLUME)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke_born)), offset=ke_born_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz_born)), offset=pz_born_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(s_flag)), offset=stepwise_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(q_flag)), offset=superelastic_slot)

    @wp.kernel
    def spawn_kernel(
        ionize: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32),
        e_capacity: int, i_capacity: int,
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        sec_vr: wp.array(dtype=F64), sec_vt: wp.array(dtype=F64), sec_vz: wp.array(dtype=F64),
        ion_vr: wp.array(dtype=F64), ion_vt: wp.array(dtype=F64), ion_vz: wp.array(dtype=F64),
        e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64), e_vr: wp.array(dtype=F64), e_vt: wp.array(dtype=F64),
        e_vz: wp.array(dtype=F64), e_alive: wp.array(dtype=wp.int32), e_charge: wp.array(dtype=wp.int32),
        i_r: wp.array(dtype=F64), i_z: wp.array(dtype=F64), i_vr: wp.array(dtype=F64), i_vt: wp.array(dtype=F64),
        i_vz: wp.array(dtype=F64), i_alive: wp.array(dtype=wp.int32), i_charge: wp.array(dtype=wp.int32),
        stats: wp.array(dtype=F64), overflow_slot: int,
        # v2.0.5: the born ion joins the frozen ion charge here (exact int64 fixed point, order independent ->
        # bitwise the former separate born deposit) and, when accumulating, the ionisation-rate window map
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, scale: F64,
        ion_accumulator: wp.array(dtype=wp.int64), accumulate: int, ionization_map: wp.array(dtype=F64),
        e_weight: wp.array(dtype=F64), i_weight: wp.array(dtype=F64), weighted: int,
    ):
        # ``slots[0]``/``slots[1]`` are the electron/ion slot counts *before* this
        # step's births; ``spawn_commit_kernel`` advances them afterwards.
        p = wp.tid()
        if p >= slots[0] or ionize[p] == 0:
            return
        k = offsets[p]
        de = slots[0] + k
        di = slots[1] + k
        if de >= e_capacity or di >= i_capacity:
            # fail closed at the next host sync instead of writing out of bounds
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
        # bilinear deposit of the born ion at the parent's position (identical arithmetic to deposit_fixed_kernel /
        # deposit_unit_kernel over the former born_r / born_z / born_flag arrays)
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

    @wp.kernel
    def spawn_commit_kernel(
        ionize: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32),
        e_capacity: int, i_capacity: int,
    ):
        # total births = exclusive offset of the last candidate + its own flag
        n = slots[0]
        total = 0
        if n > 0:
            total = offsets[n - 1] + ionize[n - 1]
        slots[0] = wp.min(slots[0] + total, e_capacity)
        slots[1] = wp.min(slots[1] + total, i_capacity)

    @wp.kernel
    def add_injected_slots_kernel(slots: wp.array(dtype=wp.int32), ctrl: wp.array(dtype=F64)):
        slots[0] = slots[0] + int(ctrl[1])

    @wp.kernel
    def inject_control_kernel(ctrl: wp.array(dtype=F64), stats: wp.array(dtype=F64), count_slot: int):
        # ctrl[0] = fractional carry, ctrl[1] = macro-electrons to inject this step, ctrl[2] = rate per
        # step (device-resident so the continuity rule can change it between syncs without a
        # re-capture, v2.0).  Same arithmetic as the v1.0-v1.3 host bookkeeping (expected = rate + carry; floor).
        expected = ctrl[2] + ctrl[0]
        n = wp.floor(expected)
        ctrl[0] = expected - n
        ctrl[1] = n
        stats[count_slot] = stats[count_slot] + n

    @wp.kernel
    def tick_kernel(counter: wp.array(dtype=wp.int32)):
        counter[0] = counter[0] + 1

    @wp.kernel
    def carry_kernel(ctrl: wp.array(dtype=F64), stats: wp.array(dtype=F64), slot: int):
        stats[slot] = ctrl[0]      # latest injection carry, read back with the interval statistics

    @wp.kernel
    def inject_kernel(
        seed_table: wp.array(dtype=wp.int32), counter: wp.array(dtype=wp.int32), ctrl: wp.array(dtype=F64),
        slots: wp.array(dtype=wp.int32), capacity: int, r_max: F64, z_max: F64, dz: F64, thermal: F64,
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32), charge_state: wp.array(dtype=wp.int32),
        stats: wp.array(dtype=F64), slot: int, mass_weight: F64,
        overflow_slot: int,
        # v2.0: mode 0 = legacy exit-plane half-Maxwellian; mode 1 = cathode annulus (uniform in volume,
        # isotropic Maxwellian): r^2 = r_in2 + u (r_out2 - r_in2), z = z_start + u z_span
        mode: int, r_in2: F64, r_span2: F64, z_start: F64, z_span: F64, pz_slot: int,
        weight_mult: wp.array(dtype=F64),
    ):
        k = wp.tid()
        if F64(k) >= ctrl[1]:
            return
        base = slots[0]
        if base + k >= capacity:
            wp.atomic_add(stats, overflow_slot, F64(1.0))
            return
        seed = seed_table[SEED_STREAMS * counter[0] + 1]
        state = wp.rand_init(seed, k)
        u0 = F64(wp.randf(state))
        u1 = F64(wp.randf(state))
        u2 = wp.max(F64(wp.randf(state)), F64(1.0e-30))
        u3 = F64(wp.randf(state))
        u4 = F64(wp.randf(state))
        u5 = F64(wp.randf(state))
        u6 = wp.max(F64(wp.randf(state)), F64(1.0e-30))
        d = base + k
        rad1 = wp.sqrt(F64(-2.0) * wp.log(u2))
        vrk = thermal * rad1 * wp.cos(F64(6.283185307179586) * u3)
        vtk = thermal * rad1 * wp.sin(F64(6.283185307179586) * u3)
        if mode == 0:
            r[d] = r_max * wp.sqrt(u0) * (F64(1.0) - F64(1.0e-9))
            z[d] = z_max - F64(0.5) * dz * u1 - F64(1.0e-9) * dz
            vzk = -thermal * wp.sqrt(F64(-2.0) * wp.log(u6))
        else:
            r[d] = wp.sqrt(r_in2 + u0 * r_span2)
            z[d] = z_start + u1 * z_span
            vzk = thermal * wp.sqrt(F64(-2.0) * wp.log(wp.max(u4, F64(1.0e-30)))) * wp.cos(F64(6.283185307179586) * u5)
        vr[d] = vrk
        vt[d] = vtk
        vz[d] = vzk
        alive[d] = 1
        charge_state[d] = 1
        weight_mult[d] = F64(1.0)
        wp.atomic_add(stats, slot, kinetic_energy(vrk, vtk, vzk, mass_weight))
        wp.atomic_add(stats, pz_slot, mass_weight * vzk)

    @wp.kernel
    def bohm_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32),
        seed_table: wp.array(dtype=wp.int32), counter: wp.array(dtype=wp.int32),
        b_r: wp.array(dtype=F64), b_z: wp.array(dtype=F64), dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        alpha_dt_e_over_m: F64, stats: wp.array(dtype=F64), tally_slot: int, mass_weight: F64, mode: int,
        alpha_z: wp.array(dtype=F64), use_alpha_z: int, dt_e_over_m: F64,
        e_weight: wp.array(dtype=F64), weighted: int,
        alpha_2d: wp.array(dtype=F64), use_alpha_2d: int,
    ):
        # v1.4 sensitivity hook: speed-preserving velocity change with probability 1 - exp(-alpha omega_ce dt) at
        # the particle's |B| (same map as the CPU reference).  mode 0 = isotropic redirect (v1.4, also randomises
        # v_parallel); mode 1 = v2.1.0 rotation of the perpendicular velocity about B by a uniform random angle
        # (Brandt et al. 2016: v_parallel and |v| unchanged, gyro-centre shifted).
        # Optional spatially-resolved axial profile alpha(z) (use_alpha_z=1) or 2D local ECDI field alpha(r, z)
        # (use_alpha_2d=1, Section B1 Lafleur-Baalrud-Chabert closure).
        p = wp.tid()
        hit = F64(0.0)
        dpz = F64(0.0)
        active = 0
        if p < slots[0]:
            if alive[p] != 0:
                active = 1
        if active != 0:
            fr = r[p] / dr
            fz = (z[p] - z_min) / dz
            i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
            j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
            s = fr - F64(i)
            t = fz - F64(j)
            stride = nz + 1
            n00 = i * stride + j
            w00 = (F64(1.0) - s) * (F64(1.0) - t)
            w10 = s * (F64(1.0) - t)
            w01 = (F64(1.0) - s) * t
            w11 = s * t
            bx = w00 * b_r[n00] + w10 * b_r[n00 + stride] + w01 * b_r[n00 + 1] + w11 * b_r[n00 + stride + 1]
            bz = w00 * b_z[n00] + w10 * b_z[n00 + stride] + w01 * b_z[n00 + 1] + w11 * b_z[n00 + stride + 1]
            rate_coeff = alpha_dt_e_over_m
            if use_alpha_2d != 0:
                alpha_local = (
                    w00 * alpha_2d[n00]
                    + w10 * alpha_2d[n00 + stride]
                    + w01 * alpha_2d[n00 + 1]
                    + w11 * alpha_2d[n00 + stride + 1]
                )
                rate_coeff = alpha_local * dt_e_over_m
            elif use_alpha_z != 0:
                alpha_local = (F64(1.0) - t) * alpha_z[j] + t * alpha_z[j + 1]
                rate_coeff = alpha_local * dt_e_over_m
            probability = F64(1.0) - wp.exp(-rate_coeff * wp.sqrt(bx * bx + bz * bz))
            seed = seed_table[SEED_STREAMS * counter[0] + 2]
            state = wp.rand_init(seed, p)
            u0 = F64(wp.randf(state))
            if u0 < probability:
                u1 = F64(wp.randf(state))
                if mode == 0:
                    speed = wp.sqrt(vr[p] * vr[p] + vt[p] * vt[p] + vz[p] * vz[p])
                    u2 = F64(wp.randf(state))
                    v = isotropic(speed, u1, u2)
                else:
                    v = rotate_about_field(vr[p], vt[p], vz[p], bx, bz, F64(6.283185307179586) * u1)
                w_p = e_weight[p] if weighted != 0 else F64(1.0)
                dpz = mass_weight * w_p * (v[2] - vz[p])
                vr[p] = v[0]
                vt[p] = v[1]
                vz[p] = v[2]
                hit = F64(1.0)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(hit)), offset=tally_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=STATS_PZ_COLLISIONS)

    @wp.kernel
    def compact_kernel(
        alive: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        charge_state: wp.array(dtype=wp.int32), weight_mult: wp.array(dtype=F64),
        r2: wp.array(dtype=F64), z2: wp.array(dtype=F64), vr2: wp.array(dtype=F64), vt2: wp.array(dtype=F64), vz2: wp.array(dtype=F64),
        alive2: wp.array(dtype=wp.int32), charge_state2: wp.array(dtype=wp.int32), weight_mult2: wp.array(dtype=F64),
    ):
        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        d = offsets[p]
        r2[d] = r[p]
        z2[d] = z[p]
        vr2[d] = vr[p]
        vt2[d] = vt[p]
        vz2[d] = vz[p]
        alive2[d] = 1
        charge_state2[d] = wp.max(charge_state[p], 1)
        weight_mult2[d] = weight_mult[p]

    @wp.kernel
    def fill_ones_f64_kernel(arr: wp.array(dtype=F64), start: int):
        k = wp.tid()
        arr[start + k] = F64(1.0)

    @wp.kernel
    def energy_sum_kernel(vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
                          alive: wp.array(dtype=wp.int32), weight_mult: wp.array(dtype=F64), weighted: int,
                          slots: wp.array(dtype=wp.int32), slot: int, threads: int,
                          mass_weight: F64, partial: wp.array(dtype=F64)):
        k = wp.tid()
        count = slots[slot]
        acc = F64(0.0)
        p = k
        while p < count:
            if alive[p] != 0:
                w_p = weight_mult[p] if weighted != 0 else F64(1.0)
                acc += kinetic_energy(vr[p], vt[p], vz[p], mass_weight * w_p)
            p += threads
        partial[k] = acc

    @wp.kernel
    def momentum_sum_kernel(vz: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32),
                            weight_mult: wp.array(dtype=F64), weighted: int,
                            slots: wp.array(dtype=wp.int32), slot: int,
                            threads: int, mass_weight: F64, partial: wp.array(dtype=F64)):
        # v2.0: sum of m W w_p v_z over the flagged particles (series momentum, born momentum)
        k = wp.tid()
        count = slots[slot]
        acc = F64(0.0)
        p = k
        while p < count:
            if alive[p] != 0:
                w_p = weight_mult[p] if weighted != 0 else F64(1.0)
                acc += mass_weight * w_p * vz[p]
            p += threads
        partial[k] = acc

    @wp.kernel
    def peak_density_kernel(q_e: wp.array(dtype=F64), inverse_volume: wp.array(dtype=F64), min_charge_c: F64, stats: wp.array(dtype=F64), slot_raw: int, slot_resolved: int):
        # raw = the peak over every plasma node (shot-noise extreme on small-volume nodes); resolved = the peak over nodes whose
        # deposit holds >= the gate's macro-particle floor (|q_e| >= min_charge_c) - the v2.0.4 omega_pe dt gate statistic
        n = wp.tid()
        q = wp.abs(q_e[n])
        density = q * inverse_volume[n]
        wp.atomic_max(stats, slot_raw, density)
        if q >= min_charge_c:
            wp.atomic_max(stats, slot_resolved, density)

    @wp.kernel
    def gather_far_field_pair_kernel(
        indices: wp.array(dtype=wp.int32),
        count: int,
        src_a: wp.array(dtype=F64),
        src_b: wp.array(dtype=F64),
        dst: wp.array(dtype=F64),
    ):
        k = wp.tid()
        idx = indices[k]
        dst[k] = src_a[idx]
        dst[count + k] = src_b[idx]

    @wp.kernel
    def sum_kernel(values: wp.array(dtype=F64), count: int, threads: int, partial: wp.array(dtype=F64)):
        k = wp.tid()
        acc = F64(0.0)
        n = k
        while n < count:
            acc += values[n]
            n += threads
        partial[k] = acc

    # ------------------------------------------------------------------ T3.1 FP32 SoA helpers
    @wp.kernel
    def cast_soa_f64_to_f32_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        r32: wp.array(dtype=F32), z32: wp.array(dtype=F32),
        vr32: wp.array(dtype=F32), vt32: wp.array(dtype=F32), vz32: wp.array(dtype=F32),
        count: int,
    ):
        p = wp.tid()
        if p < count:
            r32[p] = F32(r[p])
            z32[p] = F32(z[p])
            vr32[p] = F32(vr[p])
            vt32[p] = F32(vt[p])
            vz32[p] = F32(vz[p])

    @wp.kernel
    def cast_soa_f32_to_f64_kernel(
        r32: wp.array(dtype=F32), z32: wp.array(dtype=F32),
        vr32: wp.array(dtype=F32), vt32: wp.array(dtype=F32), vz32: wp.array(dtype=F32),
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        slots: wp.array(dtype=wp.int32), slot: int,
    ):
        p = wp.tid()
        if p < slots[slot]:
            r[p] = F64(r32[p])
            z[p] = F64(z32[p])
            vr[p] = F64(vr32[p])
            vt[p] = F64(vt32[p])
            vz[p] = F64(vz32[p])

    @wp.kernel
    def copy_slot_scalar_kernel(slots: wp.array(dtype=wp.int32), slot: int, dst: wp.array(dtype=wp.int32)):
        dst[0] = slots[slot]

    @wp.kernel
    def sync_tail_f64_to_f32_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        r32: wp.array(dtype=F32), z32: wp.array(dtype=F32),
        vr32: wp.array(dtype=F32), vt32: wp.array(dtype=F32), vz32: wp.array(dtype=F32),
        start_slot: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
    ):
        p = start_slot[0] + wp.tid()
        if p < slots[slot]:
            r32[p] = F32(r[p])
            z32[p] = F32(z[p])
            vr32[p] = F32(vr[p])
            vt32[p] = F32(vt[p])
            vz32[p] = F32(vz[p])

    @wp.kernel
    def sync_wall_queue_f32_to_f64_kernel(
        wq_count: wp.array(dtype=wp.int32), wq_cap: int, wq_pid: wp.array(dtype=wp.int32),
        r32: wp.array(dtype=F32), z32: wp.array(dtype=F32),
        vr32: wp.array(dtype=F32), vt32: wp.array(dtype=F32), vz32: wp.array(dtype=F32),
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
    ):
        k = wp.tid()
        n_q = wp.min(wq_count[0], wq_cap)
        if k < n_q:
            p = wq_pid[k]
            if p >= 0:
                r[p] = F64(r32[p])
                z[p] = F64(z32[p])
                vr[p] = F64(vr32[p])
                vt[p] = F64(vt32[p])
                vz[p] = F64(vz32[p])

    @wp.kernel
    def sync_flagged_f32_to_f64_kernel(
        hit: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        r32: wp.array(dtype=F32), z32: wp.array(dtype=F32),
        vr32: wp.array(dtype=F32), vt32: wp.array(dtype=F32), vz32: wp.array(dtype=F32),
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
    ):
        p = wp.tid()
        if p < slots[slot]:
            if hit[p] != 0:
                r[p] = F64(r32[p])
                z[p] = F64(z32[p])
                vr[p] = F64(vr32[p])
                vt[p] = F64(vt32[p])
                vz[p] = F64(vz32[p])

    @wp.kernel
    def deposit_fixed_f32_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32), alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, scale: F64,
        accumulator: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        fr = F64(r[p]) / dr
        fz = (F64(z[p]) - z_min) / dz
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
        wp.atomic_add(accumulator, base, wp.int64(wp.rint(w00 * scale)))
        wp.atomic_add(accumulator, base + stride, wp.int64(wp.rint(w10 * scale)))
        wp.atomic_add(accumulator, base + 1, wp.int64(wp.rint(w01 * scale)))
        wp.atomic_add(accumulator, base + stride + 1, wp.int64(wp.rint(w11 * scale)))

    @wp.kernel
    def deposit_tsc_fixed_f32_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32), alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, scale: F64,
        fold_map: wp.array(dtype=wp.int32),
        accumulator: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        ur = wp.clamp(F64(r[p]) / dr, F64(0.0), F64(nr))
        uz = wp.clamp((F64(z[p]) - z_min) / dz, F64(0.0), F64(nz))
        kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
        kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
        dr_off = ur - F64(kr)
        dz_off = uz - F64(kz)
        ir = tsc_indices_1d(kr, nr + 1, 1)
        jz = tsc_indices_1d(kz, nz + 1, 0)
        wr = tsc_weights_vec(dr_off)
        wz = tsc_weights_vec(dz_off)
        stride = nz + 1
        for a in range(3):
            row = ir[a] * stride
            wra = wr[a]
            for b in range(3):
                c_val = wp.int64(wp.rint((wra * wz[b]) * scale))
                if c_val != wp.int64(0):
                    wp.atomic_add(accumulator, fold_map[row + jz[b]], c_val)

    @wp.kernel
    def deposit_moment_f32_kernel(
        r: wp.array(dtype=F32), z: wp.array(dtype=F32), alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), slot: int,
        vr: wp.array(dtype=F32), vt: wp.array(dtype=F32), vz: wp.array(dtype=F32),
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        weight_sum: wp.array(dtype=F64), vr_sum: wp.array(dtype=F64), vt_sum: wp.array(dtype=F64),
        vz_sum: wp.array(dtype=F64), v2_sum: wp.array(dtype=F64),
        weight_mult: wp.array(dtype=F64), weighted: int,
    ):
        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        fr = F64(r[p]) / dr
        fz = (F64(z[p]) - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        stride = nz + 1
        base = i * stride + j
        w_p = weight_mult[p] if weighted != 0 else F64(1.0)
        vr_p = F64(vr[p])
        vt_p = F64(vt[p])
        vz_p = F64(vz[p])
        v2 = vr_p * vr_p + vt_p * vt_p + vz_p * vz_p
        for k in range(4):
            di = k % 2
            dj = k // 2
            w = F64(0.0)
            if k == 0:
                w = (F64(1.0) - s) * (F64(1.0) - t) * w_p
            elif k == 1:
                w = s * (F64(1.0) - t) * w_p
            elif k == 2:
                w = (F64(1.0) - s) * t * w_p
            else:
                w = s * t * w_p
            n = base + di * stride + dj
            wp.atomic_add(weight_sum, n, w)
            wp.atomic_add(vr_sum, n, w * vr_p)
            wp.atomic_add(vt_sum, n, w * vt_p)
            wp.atomic_add(vz_sum, n, w * vz_p)
            wp.atomic_add(v2_sum, n, w * v2)

    @wp.kernel
    def deposit_tail_super_f64_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), alive: wp.array(dtype=wp.int32),
        start_slot: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int, scale: F64,
        fold_map: wp.array(dtype=wp.int32), shape_order: int,
        accumulator: wp.array(dtype=wp.int64),
    ):
        p = start_slot[0] + wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        rp = r[p]
        zp = z[p]
        stride = nz + 1
        if shape_order == 2:
            ur = wp.clamp(rp / dr, F64(0.0), F64(nr))
            uz = wp.clamp((zp - z_min) / dz, F64(0.0), F64(nz))
            kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
            kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
            dr_off = ur - F64(kr)
            dz_off = uz - F64(kz)
            ir = tsc_indices_1d(kr, nr + 1, 1)
            jz = tsc_indices_1d(kz, nz + 1, 0)
            wr = tsc_weights_vec(dr_off)
            wz = tsc_weights_vec(dz_off)
            for a in range(3):
                row = ir[a] * stride
                wra = wr[a]
                for b in range(3):
                    c_val = wp.int64(wp.rint((wra * wz[b]) * scale))
                    if c_val != wp.int64(0):
                        wp.atomic_add(accumulator, fold_map[row + jz[b]], c_val)
        else:
            fr = rp / dr
            fz = (zp - z_min) / dz
            i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
            j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
            s = fr - F64(i)
            t = fz - F64(j)
            base = i * stride + j
            wp.atomic_add(accumulator, base, wp.int64(wp.rint((F64(1.0) - s) * (F64(1.0) - t) * scale)))
            wp.atomic_add(accumulator, base + stride, wp.int64(wp.rint(s * (F64(1.0) - t) * scale)))
            wp.atomic_add(accumulator, base + 1, wp.int64(wp.rint((F64(1.0) - s) * t * scale)))
            wp.atomic_add(accumulator, base + stride + 1, wp.int64(wp.rint(s * t * scale)))

    # ------------------------------------------------------------------ T3.5 GPU Cut-Cell Wall bridge kernels
    @wp.kernel
    def cut_cell_set_seed_kernel(
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream_col: int,
        step_counter: wp.array(dtype=wp.int32), out_seed: wp.array(dtype=wp.int32),
    ):
        out_seed[0] = seed_table[seed_streams * step_counter[0] + stream_col]

    @wp.kernel
    def cut_cell_prepare_rays_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        hit: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        charge_state: wp.array(dtype=wp.int32), has_charge_state: int,
        e_r: wp.array(dtype=F64), e_z: wp.array(dtype=F64),
        b_r: wp.array(dtype=F64), b_z: wp.array(dtype=F64),
        phi: wp.array(dtype=F64), fold_map: wp.array(dtype=wp.int32),
        ec_gather: int, shape_order: int, pusher_mode: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        charge: F64, mass: F64, dt: F64, flag_bound: int, clear_flag: int,
        out_r0: wp.array(dtype=F64), out_z0: wp.array(dtype=F64),
        out_r1: wp.array(dtype=F64), out_z1: wp.array(dtype=F64),
        out_vr: wp.array(dtype=F64), out_vt: wp.array(dtype=F64), out_vz: wp.array(dtype=F64),
        out_ex: wp.array(dtype=F64), out_ez: wp.array(dtype=F64),
    ):
        p = wp.tid()
        if p >= flag_bound:
            return
        active = 0
        if p < slots[slot]:
            if hit[p] != 0:
                active = 1
        if active == 0:
            out_r0[p] = F64(0.0)
            out_z0[p] = z_min
            out_r1[p] = F64(0.0)
            out_z1[p] = z_min
            out_vr[p] = F64(0.0)
            out_vt[p] = F64(0.0)
            out_vz[p] = F64(0.0)
            out_ex[p] = F64(0.0)
            out_ez[p] = F64(0.0)
            return
        if clear_flag != 0:
            hit[p] = 0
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
        q_int = 1
        if has_charge_state != 0:
            q_int = wp.max(charge_state[p], 1)
        q_eff = charge * F64(q_int)
        r_new = rp
        z_new = zp
        vr_new = vx0
        vt_new = vy0
        vz_new = vz0
        if ec_gather == 2:
            hk = q_eff * dt / (F64(2.0) * mass)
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
        else:
            if pusher_mode == 1:
                v = exact_angle_boris_wp(vx0, vy0, vz0, ex, ez, bx, bz, q_eff, mass, dt)
            else:
                v = relativistic_boris(vx0, vy0, vz0, ex, ez, bx, bz, q_eff, mass, dt)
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
        # Extend the ray forward along the impact trajectory so inscribed staircased plasma cells
        # always intersect the exact analytic piecewise-linear cone at the exact geometric hit point.
        dr_p = r_new - rp
        dz_p = z_new - zp
        step_len = wp.sqrt(dr_p * dr_p + dz_p * dz_p)
        min_reach = F64(2.5) * wp.sqrt(dr * dr + dz * dz)
        if step_len > F64(1.0e-30):
            ext = wp.max(F64(1.0), min_reach / step_len)
            r_ext = rp + ext * dr_p
            z_ext = zp + ext * dz_p
        else:
            v_mer = wp.sqrt(vr_new * vr_new + vz_new * vz_new)
            if v_mer > F64(1.0e-30):
                r_ext = rp + min_reach * (vr_new / v_mer)
                z_ext = zp + min_reach * (vz_new / v_mer)
            else:
                r_ext = rp + min_reach
                z_ext = zp
        out_r0[p] = rp
        out_z0[p] = zp
        out_r1[p] = r_ext
        out_z1[p] = z_ext
        out_vr[p] = vr_new
        out_vt[p] = vt_new
        out_vz[p] = vz_new
        out_ex[p] = ex
        out_ez[p] = ez

    @wp.kernel
    def cut_cell_sync_sputter_cols_kernel(
        bin_vol: wp.array(dtype=F64),
        bin_impacts: wp.array(dtype=F64),
        out_vol: wp.array(dtype=F64),
        out_impacts: wp.array(dtype=F64),
    ):
        j = wp.tid()
        out_vol[j] = bin_vol[j]
        out_impacts[j] = bin_impacts[j]

    @wp.kernel
    def cut_cell_see_tally_kernel(
        cc_hit: wp.array(dtype=wp.int32),
        cc_r_hit: wp.array(dtype=F64),
        cc_z_hit: wp.array(dtype=F64),
        cc_nr: wp.array(dtype=F64),
        cc_nz: wp.array(dtype=F64),
        cc_mat_id: wp.array(dtype=wp.int32),
        cc_see_count: wp.array(dtype=wp.int32),
        cc_see_yield: wp.array(dtype=F64),
        ray_ex: wp.array(dtype=F64),
        ray_ez: wp.array(dtype=F64),
        r0_arr: wp.array(dtype=F64),
        z0_arr: wp.array(dtype=F64),
        in_weight: wp.array(dtype=F64),
        weighted: int,
        is_ion: int,
        ion_yield: F64,
        max_emitted: int,
        enforce_scl: int,
        scl_yield: F64,
        seed_table: wp.array(dtype=wp.int32),
        step_counter: wp.array(dtype=wp.int32),
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        plasma_node: wp.array(dtype=wp.int32),
        scale: F64,
        wall_accumulator: wp.array(dtype=wp.int64),
        stats: wp.array(dtype=wp.float64),
        accumulate: int,
        see_columns: wp.array(dtype=F64),
        flag_bound: int,
        out_count: wp.array(dtype=wp.int32),
    ):
        p = wp.tid()
        n = 0
        impact = F64(0.0)
        yield_sum = F64(0.0)
        clamped = F64(0.0)
        if p < flag_bound:
            if cc_hit[p] != 0 and cc_mat_id[p] != 0:
                if is_ion != 0:
                    delta = ion_yield
                    seed = seed_table[SEED_STREAMS * step_counter[0] + 4]
                    rng = wp.rand_init(seed, p)
                    u0 = F64(wp.randf(rng))
                    base = wp.floor(delta)
                    n = int(base)
                    if u0 < delta - base:
                        n = n + 1
                    n = wp.min(n, max_emitted)
                else:
                    delta = cc_see_yield[p]
                    n = cc_see_count[p]
                    if enforce_scl != 0:
                        # Retarding sheath for electrons: E . n_inward > 0 pushes electrons back into wall.
                        e_dot_n = ray_ex[p] * cc_nr[p] + ray_ez[p] * cc_nz[p]
                        if e_dot_n > F64(0.0) and delta > scl_yield:
                            delta = scl_yield
                            seed = seed_table[SEED_STREAMS * step_counter[0] + 4]
                            rng = wp.rand_init(seed, p)
                            u0 = F64(wp.randf(rng))
                            base = wp.floor(delta)
                            n = int(base)
                            if u0 < delta - base:
                                n = n + 1
                            n = wp.min(n, max_emitted)
                    impact = F64(1.0)
                    yield_sum = delta
                    if delta > F64(max_emitted):
                        clamped = F64(1.0)
                if n > 0:
                    r_h = cc_r_hit[p]
                    z_h = cc_z_hit[p]
                    stride = nz + 1
                    gr = wp.clamp(r_h / dr, F64(0.0), F64(nr) - F64(1.0e-12))
                    gz = wp.clamp((z_h - z_min) / dz, F64(0.0), F64(nz) - F64(1.0e-12))
                    ii = int(wp.floor(gr))
                    jw = int(wp.floor(gz))
                    ss = gr - F64(ii)
                    tt = gz - F64(jw)
                    m00 = ii * stride + jw
                    m10 = m00 + stride
                    m01 = m00 + 1
                    m11 = m10 + 1
                    a00 = (F64(1.0) - ss) * (F64(1.0) - tt) if plasma_node[m00] != 0 else F64(0.0)
                    a10 = ss * (F64(1.0) - tt) if plasma_node[m10] != 0 else F64(0.0)
                    a01 = (F64(1.0) - ss) * tt if plasma_node[m01] != 0 else F64(0.0)
                    a11 = ss * tt if plasma_node[m11] != 0 else F64(0.0)
                    total = (a00 + a10) + (a01 + a11)
                    if total <= F64(0.0):
                        gr = wp.clamp(r0_arr[p] / dr, F64(0.0), F64(nr) - F64(1.0e-12))
                        gz = wp.clamp((z0_arr[p] - z_min) / dz, F64(0.0), F64(nz) - F64(1.0e-12))
                        ii = int(wp.floor(gr))
                        jw = int(wp.floor(gz))
                        ss = gr - F64(ii)
                        tt = gz - F64(jw)
                        m00 = ii * stride + jw
                        m10 = m00 + stride
                        m01 = m00 + 1
                        m11 = m10 + 1
                        a00 = (F64(1.0) - ss) * (F64(1.0) - tt) if plasma_node[m00] != 0 else F64(0.0)
                        a10 = ss * (F64(1.0) - tt) if plasma_node[m10] != 0 else F64(0.0)
                        a01 = (F64(1.0) - ss) * tt if plasma_node[m01] != 0 else F64(0.0)
                        a11 = ss * tt if plasma_node[m11] != 0 else F64(0.0)
                        total = (a00 + a10) + (a01 + a11)
                    w_p = in_weight[p] if weighted != 0 else F64(1.0)
                    wp_wall = w_p * scale
                    if total > F64(0.0):
                        units = wp.int64(n)
                        wp.atomic_add(wall_accumulator, m00, wp.int64(wp.rint(a00 / total * wp_wall)) * units)
                        wp.atomic_add(wall_accumulator, m10, wp.int64(wp.rint(a10 / total * wp_wall)) * units)
                        wp.atomic_add(wall_accumulator, m01, wp.int64(wp.rint(a01 / total * wp_wall)) * units)
                        wp.atomic_add(wall_accumulator, m11, wp.int64(wp.rint(a11 / total * wp_wall)) * units)
                    if accumulate != 0:
                        col = wp.clamp(int((z_h - z_min) / dz), 0, nz - 1)
                        wp.atomic_add(see_columns, col, F64(n) * w_p)
            out_count[p] = n
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(impact)), offset=STATS_SEE_IMPACTS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(yield_sum)), offset=STATS_SEE_YIELD_SUM)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(clamped)), offset=STATS_SEE_CLAMPED)

    @wp.kernel
    def cut_cell_see_spawn_kernel(
        r0_arr: wp.array(dtype=F64), z0_arr: wp.array(dtype=F64),
        cc_r_hit: wp.array(dtype=F64), cc_z_hit: wp.array(dtype=F64),
        cc_nr: wp.array(dtype=F64), cc_nz: wp.array(dtype=F64),
        cc_see_r: wp.array(dtype=F64), cc_see_z: wp.array(dtype=F64),
        cc_see_vr: wp.array(dtype=F64), cc_see_vt: wp.array(dtype=F64), cc_see_vz: wp.array(dtype=F64),
        cc_see_comp: wp.array(dtype=wp.int32),
        count: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), e_capacity: int,
        dr: F64, dz: F64, z_min: F64, nr: int, nz: int,
        plasma_cell: wp.array(dtype=wp.int32),
        nudge_m: F64, thermal_speed: F64, is_ion: int,
        seed_table: wp.array(dtype=wp.int32), step_counter: wp.array(dtype=wp.int32),
        out_r: wp.array(dtype=F64), out_z: wp.array(dtype=F64),
        out_vr: wp.array(dtype=F64), out_vt: wp.array(dtype=F64), out_vz: wp.array(dtype=F64),
        out_alive: wp.array(dtype=wp.int32),
        in_weight: wp.array(dtype=F64), out_weight: wp.array(dtype=F64), weighted: int,
        stats: wp.array(dtype=F64), emitted_slot: int, electron_mass_weight: F64,
        accumulate: int, see_column_energy: wp.array(dtype=F64), flag_bound: int,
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
            nr_h = cc_nr[p]
            nz_h = cc_nz[p]
            r_b = cc_see_r[p] if is_ion == 0 else wp.max(cc_r_hit[p] + nudge_m * nr_h, F64(0.0))
            z_b = cc_see_z[p] if is_ion == 0 else (cc_z_hit[p] + nudge_m * nz_h)
            # Ensure birth coordinate sits strictly inside a plasma cell (for inscribed staircased masks)
            # by sliding strictly inward along the true cone normal (n_r, n_z).
            fi_b = wp.clamp(int(wp.floor(r_b / dr)), 0, nr - 1)
            jj_b = wp.clamp(int(wp.floor((z_b - z_min) / dz)), 0, nz - 1)
            if plasma_cell[fi_b * nz + jj_b] == 0:
                step_in = F64(0.25) * wp.min(dr, dz)
                found = 0
                for stp in range(1, 9):
                    if found == 0:
                        rc = wp.max(r_b + F64(stp) * step_in * nr_h, F64(0.0))
                        zc = z_b + F64(stp) * step_in * nz_h
                        fi_c = int(wp.floor(rc / dr))
                        jj_c = int(wp.floor((zc - z_min) / dz))
                        if fi_c >= 0 and fi_c < nr and jj_c >= 0 and jj_c < nz:
                            if plasma_cell[fi_c * nz + jj_c] != 0:
                                r_b = rc
                                z_b = zc
                                found = 1
                if found == 0:
                    r_b = r0_arr[p]
                    z_b = z0_arr[p]

            base = slots[0] + offsets[p]
            col = wp.clamp(int((cc_z_hit[p] - z_min) / dz), 0, nz - 1)
            seed = seed_table[SEED_STREAMS * step_counter[0] + 4]
            rng = wp.rand_init(seed, p + 1048576)
            w_p = in_weight[p] if weighted != 0 else F64(1.0)
            em_w = electron_mass_weight * w_p

            for k in range(n):
                d = base + k
                vr_s = F64(0.0)
                vt_s = F64(0.0)
                vz_s = F64(0.0)
                is_back = 0
                if is_ion == 0 and k == 0:
                    vr_s = cc_see_vr[p]
                    vt_s = cc_see_vt[p]
                    vz_s = cc_see_vz[p]
                    comp = cc_see_comp[p]
                    if comp == 1 or comp == 2:
                        is_back = 1
                else:
                    # Strictly inward flux-weighted half-Maxwellian in exact tilted wall orthonormal basis
                    u3 = wp.clamp(F64(wp.randf(rng)), F64(1.0e-30), F64(1.0) - F64(1.0e-15))
                    u4 = wp.clamp(F64(wp.randf(rng)), F64(1.0e-30), F64(1.0))
                    u5 = F64(wp.randf(rng))
                    v_n = thermal_speed * wp.sqrt(F64(-2.0) * wp.log(u3))
                    rad = wp.sqrt(F64(-2.0) * wp.log(u4))
                    phi_a = F64(6.283185307179586) * u5
                    v_t1 = thermal_speed * rad * wp.cos(phi_a)
                    v_t2 = thermal_speed * rad * wp.sin(phi_a)
                    vr_s = v_n * nr_h + v_t1 * nz_h
                    vt_s = v_t2
                    vz_s = v_n * nz_h - v_t1 * nr_h
                if d >= e_capacity:
                    wp.atomic_add(stats, STATS_OVERFLOW, F64(1.0))
                else:
                    out_r[d] = r_b
                    out_z[d] = z_b
                    out_vr[d] = vr_s
                    out_vt[d] = vt_s
                    out_vz[d] = vz_s
                    out_alive[d] = 1
                    out_weight[d] = w_p
                    k_e = kinetic_energy(vr_s, vt_s, vz_s, em_w)
                    emitted += F64(1.0)
                    back += F64(is_back)
                    ke += k_e
                    pz += em_w * vz_s
                    if accumulate != 0:
                        wp.atomic_add(see_column_energy, col, k_e)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(emitted)), offset=emitted_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(back)), offset=STATS_SEE_BACKSCATTERED)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke)), offset=STATS_SEE_KE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz)), offset=STATS_SEE_PZ)

    @wp.kernel
    def cut_cell_see_commit_kernel(
        count: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), flag_bound: int, e_capacity: int,
    ):
        total = 0
        if flag_bound > 0:
            total = offsets[flag_bound - 1] + count[flag_bound - 1]
        slots[0] = wp.min(slots[0] + total, e_capacity)

    # ------------------------------------------------------------------ stretched-mesh ion MCC (Tier 2.2 / E2)
    from .stretched_mesh import wp_stretched_cell_index_1d as _wp_stretched_cell_idx

    @wp.func
    def fast_neutral_fate_march_stretched(
        plasma_cell: wp.array(dtype=wp.int32), r0: F64, z0: F64, vr: F64, vt: F64, vz: F64,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        r_max: F64, z_min: F64, z_domain_max: F64, z_exit: F64, r_exit: F64,
        march_step: F64, nr: int, nz: int, limit: int,
    ) -> int:
        speed = wp.sqrt(vr * vr + vt * vt + vz * vz)
        if speed <= F64(0.0):
            return 1
        step_dt = march_step / speed
        result = int(2)
        k = int(1)
        while k <= limit:
            t = F64(k) * step_dt
            x = r0 + vr * t
            y = vt * t
            rr = wp.sqrt(x * x + y * y)
            zz = z0 + vz * t
            if zz >= z_exit:
                if rr < r_exit:
                    result = 0
                else:
                    result = 1
                k = limit + 1
            elif zz < z_min:
                result = 1
                k = limit + 1
            elif rr >= r_max:
                result = 1
                k = limit + 1
            else:
                i = _wp_stretched_cell_idx(rr, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                j = _wp_stretched_cell_idx(zz, z_min, z_domain_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                if plasma_cell[i * nz + j] == 0:
                    result = 1
                    k = limit + 1
                else:
                    k = k + 1
        return result

    @wp.kernel
    def ion_mcc_stretched_kernel(
        r: wp.array(dtype=F64), z: wp.array(dtype=F64), vr: wp.array(dtype=F64), vt: wp.array(dtype=F64), vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32), slot: int,
        seed_table: wp.array(dtype=wp.int32), seed_streams: int, stream: int, counter: wp.array(dtype=wp.int32),
        probability: F64, nu_max: F64, neutral_density_ctrl: wp.array(dtype=F64),
        table: wp.array(dtype=F64), points: int, step_ev: F64, max_ev: F64,
        mass: F64, mass_weight: F64, thermal: F64, fast_threshold: F64,
        shape_cell: wp.array(dtype=F64), plasma_cell: wp.array(dtype=wp.int32), has_plume: int,
        r_nodes: wp.array(dtype=F64), z_nodes: wp.array(dtype=F64),
        r_kind: int, r_strength: F64, r_anchor: F64,
        z_kind: int, z_strength: F64, z_anchor: F64,
        r_max: F64, z_min: F64, z_domain_max: F64, z_exit: F64, r_exit: F64,
        march_step: F64, nr: int, nz: int, march_limit: int,
        stats: wp.array(dtype=F64), base: int,
        spatial: int, density_cell: wp.array(dtype=F64), drift_r: wp.array(dtype=F64), drift_t: wp.array(dtype=F64),
        drift_z: wp.array(dtype=F64), thermal_cell: wp.array(dtype=F64),
        fast_flag: wp.array(dtype=wp.int32), fast_vr: wp.array(dtype=F64), fast_vt: wp.array(dtype=F64), fast_vz: wp.array(dtype=F64),
        sink_cex: wp.array(dtype=wp.int64), sink_unit: int, flag_bound: int,
    ):
        """Stretched-mesh Xe+ - Xe CEX/MEX null-collision MCC with exact stretched cell lookup."""

        p = wp.tid()
        if spatial != 0 and p < flag_bound:
            fast_flag[p] = 0
        candidate = F64(0.0)
        cex = F64(0.0)
        mex = F64(0.0)
        null = F64(0.0)
        cex_plume = F64(0.0)
        ceiling = F64(0.0)
        fast_exit_channel = F64(0.0)
        fast_exit_plume = F64(0.0)
        fast_wall = F64(0.0)
        fast_thermal = F64(0.0)
        fast_unresolved = F64(0.0)
        energy_loss = F64(0.0)
        dpz = F64(0.0)
        pz_exit = F64(0.0)
        pz_wall = F64(0.0)
        ke_exit = F64(0.0)
        active = 0
        if p < slots[slot]:
            if alive[p] != 0:
                active = 1
        if active != 0:
            seed = seed_table[seed_streams * counter[0] + stream]
            state = wp.rand_init(seed, p)
            u0 = F64(wp.randf(state))
            if u0 < probability:
                candidate = F64(1.0)
                u1 = F64(wp.randf(state))
                u2 = wp.max(F64(wp.randf(state)), F64(1.0e-300))
                u3 = F64(wp.randf(state))
                u4 = wp.max(F64(wp.randf(state)), F64(1.0e-300))
                u5 = F64(wp.randf(state))
                rad1 = wp.sqrt(F64(-2.0) * wp.log(u2))
                rad2 = wp.sqrt(F64(-2.0) * wp.log(u4))
                cell = int(0)
                if has_plume != 0 or spatial != 0:
                    ci = _wp_stretched_cell_idx(r[p], F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
                    cj = _wp_stretched_cell_idx(z[p], z_min, z_domain_max, nz, z_kind, z_strength, z_anchor, z_nodes)
                    cell = ci * nz + cj
                th = thermal
                ur = F64(0.0)
                ut = F64(0.0)
                uz = F64(0.0)
                if spatial != 0:
                    ur = drift_r[cell]
                    ut = drift_t[cell]
                    uz = drift_z[cell]
                    if thermal_cell[cell] > F64(0.0):
                        th = thermal_cell[cell]
                nvx = ur + th * rad1 * wp.cos(F64(6.283185307179586) * u3)
                nvy = ut + th * rad1 * wp.sin(F64(6.283185307179586) * u3)
                nvz = uz + th * rad2 * wp.cos(F64(6.283185307179586) * u5)
                ivx = vr[p]
                ivy = vt[p]
                ivz = vz[p]
                gx = ivx - nvx
                gy = ivy - nvy
                gz = ivz - nvz
                g2 = gx * gx + gy * gy + gz * gz
                g = wp.sqrt(g2)
                energy = F64(0.5) * mass * g2 / F64(1.602176634e-19)
                density = neutral_density_ctrl[0]
                if spatial != 0:
                    density = density_cell[cell]
                elif has_plume != 0:
                    density = density * shape_cell[cell]
                nu_cex = density * warp_ion_mcc.ion_sigma_lookup(table, points, step_ev, max_ev, energy, 0) * g
                nu_mex = density * warp_ion_mcc.ion_sigma_lookup(table, points, step_ev, max_ev, energy, 1) * g
                total = nu_cex + nu_mex
                if total > nu_max * (F64(1.0) + F64(1.0e-12)):
                    ceiling = F64(1.0)
                selector = u1 * nu_max
                new_vx = ivx
                new_vy = ivy
                new_vz = ivz
                changed = 0
                if selector < nu_cex:
                    cex = F64(1.0)
                    changed = 1
                    new_vx = nvx
                    new_vy = nvy
                    new_vz = nvz
                    fspeed = wp.sqrt(ivx * ivx + ivy * ivy + ivz * ivz)
                    in_plume = 0
                    if z[p] >= z_exit:
                        in_plume = 1
                        cex_plume = F64(1.0)
                    if spatial != 0:
                        fast_flag[p] = 1
                        fast_vr[p] = ivx
                        fast_vt[p] = ivy
                        fast_vz[p] = ivz
                        wp.atomic_add(sink_cex, cell, wp.int64(sink_unit))
                    elif fspeed < fast_threshold:
                        fast_thermal = F64(1.0)
                    elif in_plume != 0:
                        fast_exit_plume = F64(1.0)
                        pz_exit = mass_weight * ivz
                        ke_exit = F64(0.5) * mass_weight * fspeed * fspeed
                    else:
                        fate = fast_neutral_fate_march_stretched(
                            plasma_cell, r[p], z[p], ivx, ivy, ivz,
                            r_nodes, z_nodes, r_kind, r_strength, r_anchor, z_kind, z_strength, z_anchor,
                            r_max, z_min, z_domain_max, z_exit, r_exit, march_step, nr, nz, march_limit,
                        )
                        if fate == 0:
                            fast_exit_channel = F64(1.0)
                            pz_exit = mass_weight * ivz
                            ke_exit = F64(0.5) * mass_weight * fspeed * fspeed
                        else:
                            fast_wall = F64(1.0)
                            pz_wall = mass_weight * ivz
                            if fate == 2:
                                fast_unresolved = F64(1.0)
                elif selector < total:
                    mex = F64(1.0)
                    changed = 1
                    u6 = F64(wp.randf(state))
                    u7 = F64(wp.randf(state))
                    cos_chi = F64(1.0) - F64(2.0) * u6
                    sin_chi = wp.sqrt(wp.max(F64(0.0), F64(1.0) - cos_chi * cos_chi))
                    phi = F64(6.283185307179586) * u7
                    gpx = g * sin_chi * wp.cos(phi)
                    gpy = g * sin_chi * wp.sin(phi)
                    gpz = g * cos_chi
                    new_vx = F64(0.5) * (ivx + nvx) + F64(0.5) * gpx
                    new_vy = F64(0.5) * (ivy + nvy) + F64(0.5) * gpy
                    new_vz = F64(0.5) * (ivz + nvz) + F64(0.5) * gpz
                else:
                    null = F64(1.0)
                if changed != 0:
                    ke_before = F64(0.5) * mass * (ivx * ivx + ivy * ivy + ivz * ivz)
                    ke_after = F64(0.5) * mass * (new_vx * new_vx + new_vy * new_vy + new_vz * new_vz)
                    energy_loss = (mass_weight / mass) * (ke_before - ke_after)
                    dpz = mass_weight * (new_vz - ivz)
                    vr[p] = new_vx
                    vt[p] = new_vy
                    vz[p] = new_vz
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(candidate)), offset=base + warp_ion_mcc.ION_STATS_CANDIDATES)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(cex)), offset=base + warp_ion_mcc.ION_STATS_CEX)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(mex)), offset=base + warp_ion_mcc.ION_STATS_MEX)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(null)), offset=base + warp_ion_mcc.ION_STATS_NULL)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(cex_plume)), offset=base + warp_ion_mcc.ION_STATS_CEX_PLUME)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ceiling)), offset=base + warp_ion_mcc.ION_STATS_CEILING)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(fast_exit_channel)), offset=base + warp_ion_mcc.ION_STATS_FAST_EXIT_CHANNEL)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(fast_exit_plume)), offset=base + warp_ion_mcc.ION_STATS_FAST_EXIT_PLUME)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(fast_wall)), offset=base + warp_ion_mcc.ION_STATS_FAST_WALL)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(fast_thermal)), offset=base + warp_ion_mcc.ION_STATS_FAST_THERMAL)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(fast_unresolved)), offset=base + warp_ion_mcc.ION_STATS_FAST_UNRESOLVED)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(energy_loss)), offset=base + warp_ion_mcc.ION_STATS_ENERGY_LOSS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=base + warp_ion_mcc.ION_STATS_PZ_IONS)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz_exit)), offset=base + warp_ion_mcc.ION_STATS_PZ_FAST_EXIT)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz_wall)), offset=base + warp_ion_mcc.ION_STATS_PZ_FAST_WALL)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke_exit)), offset=base + warp_ion_mcc.ION_STATS_KE_FAST_EXIT)


def efield_stencil_codes(masks: MeshMasks) -> tuple[np.ndarray, np.ndarray]:
    """Per-node finite-difference stencil selectors matching ``poisson.electric_field_nodes``."""

    grid = masks.grid
    nr, nz = grid.cell_shape
    plasma = masks.plasma_node

    def shifted(mask: np.ndarray, di: int, dj: int) -> np.ndarray:
        out = np.zeros_like(mask)
        src_i = slice(max(0, di), nr + 1 + min(0, di))
        dst_i = slice(max(0, -di), nr + 1 + min(0, -di))
        src_j = slice(max(0, dj), nz + 1 + min(0, dj))
        dst_j = slice(max(0, -dj), nz + 1 + min(0, -dj))
        out[dst_i, dst_j] = mask[src_i, src_j]
        return out

    codes = []
    for step in ((1, 0), (0, 1)):
        plus1 = shifted(plasma, *step)
        minus1 = shifted(plasma, -step[0], -step[1])
        plus2 = shifted(plasma, 2 * step[0], 2 * step[1])
        minus2 = shifted(plasma, -2 * step[0], -2 * step[1])
        code = np.zeros(grid.node_shape, dtype=np.int32)
        code[plasma & plus1 & minus1] = 1
        code[plasma & plus1 & ~minus1 & plus2] = 2
        code[plasma & plus1 & ~minus1 & ~plus2] = 3
        code[plasma & minus1 & ~plus1 & minus2] = 4
        code[plasma & minus1 & ~plus1 & ~minus2] = 5
        codes.append(code)
    codes[0][masks.axis_node] = 0
    return codes[0], codes[1]


class WarpPoisson:
    """Jacobi-PCG on the device with deterministic reductions and optional CUDA graphs.

    The solve runs an adaptive chunk of iterations (sized from the previous
    solve) and then recomputes the *true* residual on the device before a
    single host read; only unconverged solves pay for further chunks.
    """

    def __init__(self, masks: MeshMasks, potentials, config, device, *, use_graph: bool = True, block_iterations: int = 8,
                 ecsim: bool = False) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        self.masks = masks
        self.config = config
        self.device = device
        self.node_count = int(np.prod(masks.grid.node_shape))
        nr, nz = masks.grid.cell_shape
        self.nr, self.nz = nr, nz
        f64 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64).ravel(), dtype=wp.float64, device=device)  # noqa: E731
        self.unknown = wp.array(masks.unknown_node.ravel().astype(np.int32), dtype=wp.int32, device=device)
        self.cond_r = f64(masks.cond_r)
        self.cond_z = f64(masks.cond_z)
        self.ecsim = bool(ecsim)
        if self.ecsim:
            p_r = masks.plasma_cond_r if masks.plasma_cond_r.size else masks.cond_r
            p_z = masks.plasma_cond_z if masks.plasma_cond_z.size else masks.cond_z
            self.base_cond_r = f64(masks.cond_r)
            self.base_cond_z = f64(masks.cond_z)
            self.plasma_cond_r = f64(p_r)
            self.plasma_cond_z = f64(p_z)
            self.plasma_node_i32 = wp.array(masks.plasma_node.ravel().astype(np.int32), dtype=wp.int32, device=device)
            inv_sv = np.zeros(masks.grid.node_shape, dtype=np.float64)
            inv_sv[masks.plasma_node] = 1.0 / masks.shape_volume_m3[masks.plasma_node]
            self.inv_shape_vol = f64(inv_sv)
            self.chi = wp.zeros(self.node_count, dtype=wp.float64, device=device)
            self.cond_r_count = int(masks.cond_r.size)
            self.cond_z_count = int(masks.cond_z.size)
        inverse = np.zeros(masks.grid.node_shape)
        inverse[masks.unknown_node] = 1.0 / masks.diagonal[masks.unknown_node]
        self.inv_diag = f64(inverse)
        boundary = boundary_potential_array(masks, potentials)
        offset = apply_operator(masks, boundary)
        offset[~masks.unknown_node] = 0.0
        self.offset = f64(offset)
        self.boundary = f64(boundary)
        self.ratio = f64(masks.charge_to_source)
        zeros = lambda: wp.zeros(self.node_count, dtype=wp.float64, device=device)  # noqa: E731
        self.rhs, self.x, self.r, self.z, self.p, self.q, self.ax = (zeros() for _ in range(7))
        self.threads = int(min(REDUCTION_THREADS, max(64, self.node_count)))
        self.groups = (self.threads + REDUCTION_GROUP - 1) // REDUCTION_GROUP
        self.partial_a = wp.zeros(self.threads, dtype=wp.float64, device=device)
        self.partial_b = wp.zeros(self.threads, dtype=wp.float64, device=device)
        self.stage_a = wp.zeros(self.groups, dtype=wp.float64, device=device)
        self.stage_b = wp.zeros(self.groups, dtype=wp.float64, device=device)
        # scalars: [rho, pq, alpha, beta, rho_new, rr, rhs2, unused]
        self.scalars = wp.zeros(8, dtype=wp.float64, device=device)
        self.block_iterations = int(block_iterations)
        self.use_graph = bool(use_graph) and device.is_cuda
        self.graph = None
        self.last_iterations = 4 * self.block_iterations
        self._warm()

    def _warm(self) -> None:
        self._iteration_block()
        wp.synchronize_device(self.device)
        if self.use_graph:
            with wp.ScopedCapture(device=self.device) as capture:
                self._iteration_block()
            self.graph = capture.graph
        for array in (self.x, self.r, self.z, self.p, self.q, self.ax, self.scalars):
            array.zero_()
        wp.synchronize_device(self.device)

    def _reduce(self, partial, stage, slot: int) -> None:
        wp.launch(reduce_stage_kernel, dim=self.groups, inputs=[partial, self.threads, REDUCTION_GROUP, stage], device=self.device)
        wp.launch(final_sum_kernel, dim=1, inputs=[stage, self.groups, self.scalars, slot], device=self.device)

    def _dot(self, a, b, slot: int) -> None:
        wp.launch(dot_stride_kernel, dim=self.threads, inputs=[a, b, self.node_count, self.threads, self.partial_a], device=self.device)
        self._reduce(self.partial_a, self.stage_a, slot)

    def _dot2(self, a, b, c, slot_ab: int, slot_ac: int) -> None:
        wp.launch(dot2_stride_kernel, dim=self.threads, inputs=[a, b, c, self.node_count, self.threads, self.partial_a, self.partial_b], device=self.device)
        self._reduce(self.partial_a, self.stage_a, slot_ab)
        self._reduce(self.partial_b, self.stage_b, slot_ac)

    def _iteration(self) -> None:
        n = self.node_count
        wp.launch(matvec_kernel, dim=n, inputs=[self.p, self.unknown, self.cond_r, self.cond_z, self.nr, self.nz, self.q], device=self.device)
        self._dot(self.p, self.q, 1)
        wp.launch(alpha_kernel, dim=1, inputs=[self.scalars], device=self.device)
        wp.launch(update_kernel, dim=n, inputs=[self.x, self.r, self.z, self.p, self.q, self.inv_diag, self.scalars], device=self.device)
        self._dot2(self.r, self.z, self.r, 4, 5)
        wp.launch(beta_kernel, dim=1, inputs=[self.scalars], device=self.device)
        wp.launch(direction_kernel, dim=n, inputs=[self.p, self.z, self.scalars], device=self.device)

    def _iteration_block(self) -> None:
        for _ in range(self.block_iterations):
            self._iteration()

    def _run_block(self) -> None:
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self._iteration_block()

    def _restart(self) -> None:
        """Recompute the true residual from ``x`` and restart the CG direction."""

        n = self.node_count
        wp.launch(matvec_kernel, dim=n, inputs=[self.x, self.unknown, self.cond_r, self.cond_z, self.nr, self.nz, self.ax], device=self.device)
        wp.launch(residual_kernel, dim=n, inputs=[self.rhs, self.ax, self.inv_diag, self.r, self.z, self.p], device=self.device)
        self._dot2(self.r, self.z, self.r, 0, 5)

    def update_ecsim(self, q_e, chi_scale: float) -> None:
        """Update modified-Poisson conductances, inverse diagonal, and boundary offset in place."""

        dev = self.device
        wp.launch(ecsim_chi_kernel, dim=self.node_count,
                  inputs=[q_e, self.inv_shape_vol, self.plasma_node_i32, float(chi_scale), self.chi], device=dev)
        wp.launch(ecsim_cond_r_kernel, dim=self.cond_r_count,
                  inputs=[self.base_cond_r, self.plasma_cond_r, self.chi, self.nz, self.cond_r], device=dev)
        wp.launch(ecsim_cond_z_kernel, dim=self.cond_z_count,
                  inputs=[self.base_cond_z, self.plasma_cond_z, self.chi, self.nz, self.cond_z], device=dev)
        wp.launch(ecsim_diag_offset_kernel, dim=self.node_count,
                  inputs=[self.cond_r, self.cond_z, self.boundary, self.unknown, self.nr, self.nz,
                          self.inv_diag, self.offset], device=dev)

    def solve(self, q_e, q_i, surface, phi_out) -> tuple[int, float, float]:
        """Solve into ``phi_out`` (device node array); ``self.x`` keeps the warm start.

        Returns ``(iterations, true_residual, tolerance)`` and raises on failure.
        """

        n = self.node_count
        wp.launch(source_kernel, dim=n, inputs=[q_e, q_i, self.ratio, surface, self.offset, self.unknown, self.rhs], device=self.device)
        self._dot(self.rhs, self.rhs, 6)
        self._restart()
        iterations = 0
        chunk_blocks = max(1, -(-self.last_iterations // self.block_iterations))
        checks = 0
        restarts = 0
        tolerance = 0.0
        true_residual = float("inf")
        while True:
            # Run a chunk of iterations (no restart: CG keeps its Krylov history),
            # then read the recurrence residual once.
            for _ in range(chunk_blocks):
                if iterations >= self.config.max_iterations:
                    break
                self._run_block()
                iterations += self.block_iterations
            scalars = self.scalars.numpy()
            checks += 1
            rhs_norm = sqrt(max(float(scalars[6]), 0.0))
            tolerance = max(self.config.absolute_tolerance, self.config.relative_tolerance * rhs_norm)
            recurrence = sqrt(max(float(scalars[5]), 0.0))
            if not isfinite(recurrence):
                raise PIC2DConvergenceError("GPU conjugate gradient residual became nonfinite")
            if recurrence <= tolerance or iterations >= self.config.max_iterations:
                # Recompute the true residual (also restarts the direction) and verify.
                self._restart()
                true_residual = sqrt(max(float(self.scalars.numpy()[5]), 0.0))
                restarts += 1
                if true_residual <= tolerance:
                    break
                if iterations >= self.config.max_iterations or restarts > 3:
                    raise PIC2DConvergenceError(
                        f"GPU Poisson solve did not meet its residual contract: true residual {true_residual:.3e} > "
                        f"{tolerance:.3e} after {iterations} iterations"
                    )
            chunk_blocks = max(1, chunk_blocks // 2)
        # Budget for the next warm-started solve (additive-increase/decrease
        # tuning): shrink when one chunk sufficed, grow when extra chunks were
        # needed, so the typical solve costs one residual read.
        if checks == 1:
            self.last_iterations = max(self.block_iterations, int(iterations * 0.9))
        else:
            self.last_iterations = max(self.block_iterations, int(iterations * 1.1))
        wp.launch(apply_dirichlet_kernel, dim=n, inputs=[self.x, self.boundary, self.unknown, phi_out], device=self.device)
        return iterations, true_residual, tolerance


class WarpBlockThomas:
    """Exact block-Thomas direct solve on the device, blocked along radial rows.

    Unknowns are grouped by radial index ``i`` (one block = the whole axial row,
    ``m = nz + 1`` nodes, identity rows for non-unknown nodes); the coupling to
    row ``i + 1`` is the diagonal ``-cond_r``.  The Schur complements
    ``S_i = D_i - C_{i-1} S_{i-1}^{-1} C_{i-1}`` are inverted once on the host;
    a solve is then ``2 nr + 1`` dense row-block matvecs (``m`` threads each,
    fixed summation order, no atomics) captured in a single CUDA graph, so the
    field solve costs no host synchronisation.  The true residual of the most
    recent solve is verified at every host sync against the same contract as
    the iterative and host paths (``relative_tolerance * |rhs|``).
    """

    def __init__(self, masks: MeshMasks, potentials, config, device, *, use_graph: bool = True) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        self.masks = masks
        self.config = config
        self.device = device
        grid = masks.grid
        nr, nz = grid.cell_shape
        self.nr, self.nz = nr, nz
        self.m = nz + 1
        self.node_count = int(np.prod(grid.node_shape))
        unknown = masks.unknown_node
        m = self.m
        g_blocks = np.zeros((nr + 1, m, m), dtype=np.float64)
        coupling = np.zeros((nr + 1, m), dtype=np.float64)
        previous_g: np.ndarray | None = None
        for i in range(nr + 1):
            d = np.zeros((m, m), dtype=np.float64)
            row_unknown = unknown[i]
            diag = np.where(row_unknown, masks.diagonal[i], 1.0)
            d[np.arange(m), np.arange(m)] = diag
            both = row_unknown[:-1] & row_unknown[1:]
            cz = np.where(both, -masks.cond_z[i], 0.0)
            idx = np.arange(m - 1)
            d[idx, idx + 1] = cz
            d[idx + 1, idx] = cz
            if i > 0 and previous_g is not None:
                c_prev = coupling[i - 1]
                d = d - (c_prev[:, None] * previous_g) * c_prev[None, :]
            g = np.linalg.inv(d)
            if not np.isfinite(g).all():
                raise PIC2DConvergenceError("block-Thomas Schur complement inversion produced nonfinite values")
            g_blocks[i] = g
            previous_g = g
            if i < nr:
                both_r = row_unknown & unknown[i + 1]
                coupling[i] = np.where(both_r, -masks.cond_r[i], 0.0)
        f64 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64).ravel(), dtype=wp.float64, device=device)  # noqa: E731
        self.g_blocks = f64(g_blocks)
        self.coupling = f64(coupling)
        self.unknown = wp.array(unknown.ravel().astype(np.int32), dtype=wp.int32, device=device)
        self.cond_r = f64(masks.cond_r)
        self.cond_z = f64(masks.cond_z)
        inverse = np.zeros(grid.node_shape)
        inverse[unknown] = 1.0 / masks.diagonal[unknown]
        self.inv_diag = f64(inverse)
        boundary = boundary_potential_array(masks, potentials)
        offset = apply_operator(masks, boundary)
        offset[~unknown] = 0.0
        self.offset = f64(offset)
        self.boundary = f64(boundary)
        self.ratio = f64(masks.charge_to_source)
        zeros = lambda: wp.zeros(self.node_count, dtype=wp.float64, device=device)  # noqa: E731
        self.rhs, self.x, self.y, self.r, self.z, self.p, self.ax = (zeros() for _ in range(7))
        self.threads = int(min(REDUCTION_THREADS, max(64, self.node_count)))
        self.groups = (self.threads + REDUCTION_GROUP - 1) // REDUCTION_GROUP
        self.partial_a = wp.zeros(self.threads, dtype=wp.float64, device=device)
        self.partial_b = wp.zeros(self.threads, dtype=wp.float64, device=device)
        self.stage_a = wp.zeros(self.groups, dtype=wp.float64, device=device)
        self.stage_b = wp.zeros(self.groups, dtype=wp.float64, device=device)
        # scalars: [unused, unused, unused, unused, unused, rr, rhs2, unused]
        self.scalars = wp.zeros(8, dtype=wp.float64, device=device)
        self.use_graph = bool(use_graph) and device.is_cuda
        self.graph = None
        self.bound_inputs: tuple | None = None
        self.host_memory_bytes = int(g_blocks.nbytes)

    def _sweeps(self) -> None:
        m = self.m
        dev = self.device
        # the CPU device runs one-thread blocks: one lane per output row
        dim = m * (THOMAS_LANES if dev.is_cuda else 1)
        for i in range(self.nr + 1):
            wp.launch(block_forward_kernel, dim=dim, inputs=[self.g_blocks, self.coupling, self.rhs, self.y, i, m],
                      device=dev, block_dim=THOMAS_LANES)
        for i in range(self.nr, -1, -1):
            wp.launch(block_backward_kernel, dim=dim, inputs=[self.g_blocks, self.coupling, self.y, self.x, i, m, self.nr],
                      device=dev, block_dim=THOMAS_LANES)

    def _solve_sequence(self, q_e, q_i, surface, phi_out) -> None:
        n = self.node_count
        dev = self.device
        wp.launch(source_kernel, dim=n, inputs=[q_e, q_i, self.ratio, surface, self.offset, self.unknown, self.rhs], device=dev)
        self._sweeps()
        wp.launch(apply_dirichlet_kernel, dim=n, inputs=[self.x, self.boundary, self.unknown, phi_out], device=dev)

    def bind(self, q_e, q_i, surface, phi_out) -> None:
        """Fix the input/output arrays and capture the whole solve as one graph."""

        self.bound_inputs = (q_e, q_i, surface, phi_out)
        self.graph = None
        if self.use_graph:
            self._solve_sequence(q_e, q_i, surface, phi_out)  # loads the module before capture
            wp.synchronize_device(self.device)
            with wp.ScopedCapture(device=self.device) as capture:
                self._solve_sequence(q_e, q_i, surface, phi_out)
            self.graph = capture.graph

    def solve_sequence(self, q_e, q_i, surface, phi_out) -> None:
        """The raw launch sequence of ``solve`` (for capture inside an enclosing step graph)."""

        self._solve_sequence(q_e, q_i, surface, phi_out)

    def solve(self, q_e, q_i, surface, phi_out) -> tuple[int, float, float]:
        if self.graph is not None and self.bound_inputs is not None and all(a is b for a, b in zip(self.bound_inputs, (q_e, q_i, surface, phi_out))):
            wp.capture_launch(self.graph)
        else:
            self._solve_sequence(q_e, q_i, surface, phi_out)
        return 1, float("nan"), float("nan")

    def queue_residual_check(self) -> None:
        """Launch the true-residual and rhs-norm reductions for the last solve (read via ``verify``)."""

        n = self.node_count
        dev = self.device
        wp.launch(matvec_kernel, dim=n, inputs=[self.x, self.unknown, self.cond_r, self.cond_z, self.nr, self.nz, self.ax], device=dev)
        wp.launch(residual_kernel, dim=n, inputs=[self.rhs, self.ax, self.inv_diag, self.r, self.z, self.p], device=dev)
        wp.launch(dot_stride_kernel, dim=self.threads, inputs=[self.r, self.r, n, self.threads, self.partial_a], device=dev)
        wp.launch(reduce_stage_kernel, dim=self.groups, inputs=[self.partial_a, self.threads, REDUCTION_GROUP, self.stage_a], device=dev)
        wp.launch(final_sum_kernel, dim=1, inputs=[self.stage_a, self.groups, self.scalars, 5], device=dev)
        wp.launch(dot_stride_kernel, dim=self.threads, inputs=[self.rhs, self.rhs, n, self.threads, self.partial_b], device=dev)
        wp.launch(reduce_stage_kernel, dim=self.groups, inputs=[self.partial_b, self.threads, REDUCTION_GROUP, self.stage_b], device=dev)
        wp.launch(final_sum_kernel, dim=1, inputs=[self.stage_b, self.groups, self.scalars, 6], device=dev)

    def verify(self) -> tuple[float, float]:
        """Read the queued residual check; raise if the direct solve broke its contract."""

        scalars = self.scalars.numpy()
        true_residual = sqrt(max(float(scalars[5]), 0.0))
        rhs_norm = sqrt(max(float(scalars[6]), 0.0))
        tolerance = max(self.config.absolute_tolerance, self.config.relative_tolerance * rhs_norm)
        if not isfinite(true_residual) or true_residual > tolerance:
            raise PIC2DConvergenceError(
                f"device block-Thomas solve failed its residual contract: true residual {true_residual:.3e} > {tolerance:.3e}"
            )
        return true_residual, tolerance


@dataclass
class DeviceSpecies:
    """Device particle arrays.

    ``capacity`` is the allocated length; ``bound`` is a host-side upper bound on
    the slots in use (the launch dimension); the exact slot count lives on the
    device in ``WarpBackend.slots`` and is only read back at a host sync.
    ``alive`` is the host ledger of live particles, exact at every sync.
    """

    capacity: int
    bound: int
    alive: int
    r: Any
    z: Any
    vr: Any
    vt: Any
    vz: Any
    alive_flags: Any
    charge_state: Any = None
    weight_mult: Any = None
    r_f32: Any = None
    z_f32: Any = None
    vr_f32: Any = None
    vt_f32: Any = None
    vz_f32: Any = None


# Per-interval device statistics (float64; counts are exact integers in binary64).
def birth_bound(candidates: int, probability: float) -> int:
    """Upper bound on ionisations in one step: mean + 8 sigma of Binomial(n, P) + slack.

    Exceeding it is detected fail-closed at the next sync (device slot count
    above the host bound, or the overflow flag), so this only sets how much
    head-room the launch dimension and the allocations carry.
    """

    mean = candidates * probability
    return int(mean + 8.0 * sqrt(max(mean, 1.0)) + 64.0)


class WarpBackend:
    """Warp implementation of the PIC-MCC cycle; interface matches ``CPUBackend``.

    The time step is entirely on the device: particle slot counts, boundary
    tallies, ledger energies and the peak-density gate live in device arrays
    and are read back once every ``config.device_sync_steps`` steps (plus one
    scalar convergence read per Poisson solve when the device PCG is used).
    Compaction, ledger updates and the stability gate happen at those syncs;
    ``step`` returns a ``StepTally`` only on sync steps.
    """

    def __init__(
        self,
        config: PIC2DConfig,
        masks: MeshMasks,
        field: MagneticFieldMap,
        cross_sections: XenonCrossSections | None,
        *,
        device: str = "cuda:0",
        use_graph: bool = True,
        step_graph: bool = True,
        fast_atomic_append: bool = False,
        particle_sort_interval: int = 0,
        use_cuda_smem_deposit: bool = False,
        particle_fp32: bool = False,
        cut_cell_wall_gpu: bool = False,
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        if not config.fixed_point_deposition:
            raise PIC2DValidationError("the Warp backend requires fixed-point deposition")
        if not isinstance(fast_atomic_append, bool):
            raise PIC2DValidationError("fast_atomic_append must be a bool")
        if not isinstance(particle_fp32, bool):
            raise PIC2DValidationError("particle_fp32 must be a bool")
        if not isinstance(cut_cell_wall_gpu, bool):
            raise PIC2DValidationError("cut_cell_wall_gpu must be a bool")
        if (
            isinstance(particle_sort_interval, bool)
            or not isinstance(particle_sort_interval, (int, np.integer))
            or int(particle_sort_interval) < 0
        ):
            raise PIC2DValidationError("particle_sort_interval must be a non-negative integer")
        self.config = config
        self.masks = masks
        self.field = field
        self.device = resolve_device(device)
        self.name = f"warp-{self.device}"
        self.electron = electron_species(config.macro_weight)
        self.ion = xenon_ion_species(config.macro_weight)
        self.mcc: NullCollisionMCC | None = None
        self.ion_mcc: IonNullCollisionMCC | None = None
        if config.mcc is not None:
            if cross_sections is None:
                raise PIC2DValidationError("MCC requires cross sections")
            self.mcc = NullCollisionMCC(cross_sections, config.mcc, self.ion, build_metastable_table(config, cross_sections))   # v2.5.0 metastables
            self.ion_mcc = build_ion_mcc(config, self.ion, masks)      # v2.3.0: None unless the collision set declares it
        self.sync_interval = int(config.sync_steps)
        grid = masks.grid
        self.nr, self.nz = grid.cell_shape
        self.node_count = int(np.prod(grid.node_shape))
        dev = self.device
        f64 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)  # noqa: E731
        i32 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.int32).ravel(), dtype=wp.int32, device=dev)  # noqa: E731
        # Field solve: ``pcg`` runs the device Jacobi-PCG warm-started from the
        # previous potential (one scalar convergence read per solve); ``direct``
        # uses the exact host block-Thomas factorisation (two node-array copies
        # per step) and is identical to the CPU backend.
        self.gpu_poisson: WarpPoisson | None = None
        self.device_direct: WarpBlockThomas | None = None
        self.host_poisson: Poisson2D | None = None
        self.ratio = f64(masks.charge_to_source)
        self.use_graph = bool(use_graph)
        self.fast_atomic_append = fast_atomic_append
        self.particle_sort_interval = int(particle_sort_interval)
        self.use_cuda_smem_deposit = bool(use_cuda_smem_deposit)
        self.stretched_active = getattr(masks, "stretched_grid", None) is not None
        self._stretched_mesh: Any = None
        if self.stretched_active:
            from .warp_stretched_kernels import StretchedDeviceMesh

            self._stretched_mesh = StretchedDeviceMesh.from_stretched_grid(masks.stretched_grid, dev)
        self._smem_depositor: Any = None
        if self.use_cuda_smem_deposit and dev.is_cuda and not self.stretched_active:
            from .cuda_smem_deposit import CudaSmemDepositor

            self._smem_depositor = CudaSmemDepositor(dev)
        self._fast_append = None
        if self.fast_atomic_append or self.particle_sort_interval > 0:
            from .warp_fast_append import WarpFastAppendState

            self._fast_append = WarpFastAppendState(
                dev,
                enable_atomic_append=self.fast_atomic_append,
                enable_cell_sort=self.particle_sort_interval > 0,
            )
        self.ec_gather_active = bool(config.ec_gather_active)
        self.ecsim_active = bool(config.ecsim_active)
        self.exact_ecsim_active = bool(config.exact_ecsim_active)
        self.resampling_active = bool(config.resampling_active)
        self.weighted_particles = self.resampling_active
        self._last_resample_step = 0
        self.mixed_precision_active = bool(config.mixed_precision_active)
        self._e_predeposited = False
        self.shape_order = int(config.shape_order)
        self.pusher_mode_int = (
            1 if config.pusher_mode == "exact_angle" else (2 if config.pusher_mode == "subcycled" else 0)
        )
        self.max_sub_omega_ce_dt = (
            float(config.field_scheme.max_sub_omega_ce_dt) if config.field_scheme is not None else 0.2
        )
        self.max_substeps = int(config.field_scheme.max_substeps) if config.field_scheme is not None else 16
        self._shape_vol_m3 = masks.shape_volume_m3
        if self.shape_order == 2:
            from .bspline_tsc import build_plasma_fold_map, tsc_shape_volume_m3

            fmap = build_plasma_fold_map(masks)
            self.tsc_fold_map = i32(fmap)
            self._shape_vol_m3 = tsc_shape_volume_m3(masks, fold_map=fmap)
            tsc_c2s = np.where(
                masks.plasma_node,
                masks.geometric_volume_m3 / np.where(self._shape_vol_m3 > 0.0, self._shape_vol_m3, np.inf),
                0.0,
            )
            self.ratio = f64(tsc_c2s)
        else:
            self.tsc_fold_map = wp.zeros(1, dtype=wp.int32, device=dev)
        self.ecsim_chi_scale = (
            float(config.field_scheme.semi_implicit_c) * (config.dt_s**2) * ELEMENTARY_CHARGE_C / (8.8541878128e-12 * ELECTRON_MASS_KG)
            if self.ecsim_active and config.field_scheme is not None else 0.0
        )
        self.prod_ecsim: Any = None
        if self.exact_ecsim_active:
            assert config.field_scheme is not None
            from .warp_ecsim_step import WarpProductionECsim

            self.prod_ecsim = WarpProductionECsim(
                masks,
                config.potentials,
                config.poisson,
                dev,
                exact_ecsim=True,
                implicit_theta=config.field_scheme.implicit_theta,
                use_mass_matrix=(config.field_scheme.ecsim_solver == "mass-matrix"),
                use_graph=use_graph,
            )
        elif self.ecsim_active and config.field_scheme is not None and config.field_scheme.ecsim_solver == "mg":
            from .warp_ecsim_step import WarpProductionECsim

            self.prod_ecsim = WarpProductionECsim(
                masks,
                config.potentials,
                config.poisson,
                dev,
                exact_ecsim=False,
                use_graph=use_graph,
            )
        elif self.ecsim_active:
            self.gpu_poisson = WarpPoisson(masks, config.potentials, config.poisson, dev, use_graph=use_graph, ecsim=True)
        elif config.poisson.method == "pcg":
            self.gpu_poisson = WarpPoisson(masks, config.potentials, config.poisson, dev, use_graph=use_graph)
        elif config.poisson.method == "device-direct":
            self.device_direct = WarpBlockThomas(masks, config.potentials, config.poisson, dev, use_graph=use_graph)
        elif config.poisson.method == "device-mg":
            # poisson_gmg_v1: fixed-cycle geometric multigrid with the WarpBlockThomas interface
            # (bind / solve_sequence / queue_residual_check / verify), so every downstream use of
            # ``device_direct`` (step graph, residual check at the host sync, checkpoint binding) is shared
            from .warp_poisson_mg import WarpPoissonMG

            self.device_direct = WarpPoissonMG(masks, config.potentials, config.poisson, dev, use_graph=use_graph)  # type: ignore[assignment]
        else:
            self.host_poisson = Poisson2D(masks, config.poisson)
            self.source_dev = wp.zeros(self.node_count, dtype=wp.float64, device=dev)
        if self.shape_order == 2:
            inv_sv = np.zeros(grid.node_shape, dtype=np.float64)
            inv_sv[masks.plasma_node] = 1.0 / self._shape_vol_m3[masks.plasma_node]
            inv_sv_dev = f64(inv_sv)
            if self.gpu_poisson is not None:
                self.gpu_poisson.ratio = self.ratio
                if self.gpu_poisson.ecsim:
                    self.gpu_poisson.inv_shape_vol = inv_sv_dev
            if self.device_direct is not None:
                self.device_direct.ratio = self.ratio
            if self.prod_ecsim is not None:
                self.prod_ecsim.d_inv_shape_vol = inv_sv_dev
        code_r, code_z = efield_stencil_codes(masks)
        self.code_r = i32(code_r)
        self.code_z = i32(code_z)
        self.b_r = f64(field.b_r_t)
        self.b_z = f64(field.b_z_t)
        if self.mixed_precision_active:
            f32 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float32).ravel(), dtype=wp.float32, device=dev)  # noqa: E731
            self.b_r_f32 = f32(field.b_r_t)
            self.b_z_f32 = f32(field.b_z_t)
            self.phi_f32 = wp.zeros(self.node_count, dtype=wp.float32, device=dev)
            self.e_r_f32 = wp.zeros(self.node_count, dtype=wp.float32, device=dev)
            self.e_z_f32 = wp.zeros(self.node_count, dtype=wp.float32, device=dev)
            self._e_push_slots = wp.zeros(1, dtype=wp.int32, device=dev)
        else:
            self.b_r_f32 = self.b_z_f32 = self.phi_f32 = self.e_r_f32 = self.e_z_f32 = None
            self._e_push_slots = None
        self.anomalous_use_z = bool(config.anomalous is not None and config.anomalous.has_z_profile)
        if self.anomalous_use_z and config.anomalous is not None:
            z_coords = masks.stretched_grid.z_nodes if self.stretched_active else grid.z_m
            self.anomalous_alpha_z = f64(np.asarray(config.anomalous.alpha_at_z(z_coords), dtype=np.float64))
        else:
            self.anomalous_alpha_z = wp.zeros(1, dtype=wp.float64, device=dev)
        self.plasma_cell = i32(masks.plasma_cell)
        self.plasma_node = i32(masks.plasma_node)
        self.top_cell = i32(masks.top_plasma_cell)
        inverse_volume = np.zeros(grid.node_shape)
        inverse_volume[masks.plasma_node] = 1.0 / (ELEMENTARY_CHARGE_C * self._shape_vol_m3[masks.plasma_node])
        self.inverse_volume = f64(inverse_volume)
        inv_shape_vol_m3 = np.zeros(grid.node_shape, dtype=np.float64)
        inv_shape_vol_m3[masks.plasma_node] = 1.0 / self._shape_vol_m3[masks.plasma_node]
        self._inv_shape_vol_dev = f64(inv_shape_vol_m3)
        self._anode_mask_dev = i32(masks.anode_node)
        self._active_potentials = config.potentials
        self._current_anode_v = float(config.potentials.anode_v)
        self._v_anode_dev = wp.array(np.array([self._current_anode_v], dtype=np.float64), dtype=wp.float64, device=dev)
        self.async_sync = config.async_sync if getattr(config, "async_sync_active", False) else None
        self.telemetry_ring: Any = None
        self.last_telemetry_records: list[Any] = []
        if self.async_sync is not None:
            from .async_sync import DeviceTelemetryRingBuffer

            self.telemetry_ring = DeviceTelemetryRingBuffer(
                int(self.async_sync.ring_buffer_slots),
                device=dev,
                fail_closed_overflow=bool(self.async_sync.fail_closed_overflow),
            )
        r_coords = masks.stretched_grid.r_nodes if self.stretched_active else grid.r_m
        self._wall_radius_per_col = np.asarray(
            r_coords[np.minimum(masks.top_plasma_cell + 1, self.nr)], dtype=np.float64
        )
        self._sputter_start_time_s = 0.0
        # v2.0.4: occupancy floor of the runtime omega_pe dt statistic as a deposited charge (a run constant: safe inside the CUDA graph)
        self.omega_pe_gate_min_charge_c = float(omega_pe_gate_min_macro_particles(config) * ELEMENTARY_CHARGE_C * config.macro_weight)
        zeros = lambda dtype=wp.float64: wp.zeros(self.node_count, dtype=dtype, device=dev)  # noqa: E731
        self.acc_e = zeros(wp.int64)
        self.acc_i = zeros(wp.int64)
        self.acc_wall = zeros(wp.int64)
        self.q_e, self.q_i, self.surface, self.phi, self.e_r, self.e_z = (zeros() for _ in range(6))
        self.stats = wp.zeros(STATS_SIZE, dtype=wp.float64, device=dev)
        self.slots = wp.zeros(2, dtype=wp.int32, device=dev)
        self.sample_out = wp.zeros(5, dtype=wp.float64, device=dev)
        # v1.4: device-side per-step state so that a whole step has fixed kernel arguments
        # (graph-capturable): seed table for the sync interval, steps-since-sync counter,
        # injection control [carry, count].
        self.seed_table = wp.zeros(SEED_STREAMS * self.sync_interval, dtype=wp.int32, device=dev)
        self.step_counter = wp.zeros(1, dtype=wp.int32, device=dev)
        self.inject_ctrl = wp.zeros(3, dtype=wp.float64, device=dev)     # [carry, count this step, rate per step]
        # emission: legacy exit-plane injection or the v2.0 cathode region; the rate is device-resident
        # (``inject_ctrl[2]``) and, under the continuity rule, updated by the driver at series records
        self.emission_rate_per_step = config.initial_emission_rate_per_step
        self.emission_enabled = config.emission_peak_current_a > 0.0
        peak_rate = config.emission_peak_current_a * config.dt_s / (ELEMENTARY_CHARGE_C * config.macro_weight)
        self.max_inject_per_step = int(np.floor(peak_rate)) + 1
        # v2.0 plume block: two-zone neutral shape per cell and the far-field/plume histograms
        self.has_plume = bool(masks.has_plume)
        self.neutral_shape = f64(neutral_shape_cells(masks))
        self.d_side_e = wp.zeros(self.nz, dtype=wp.float64, device=dev)
        self.d_side_i = wp.zeros(self.nz, dtype=wp.float64, device=dev)
        self.d_theta_i = wp.zeros(THETA_BINS, dtype=wp.float64, device=dev)
        self.d_iedf_i = wp.zeros(IEDF_BINS, dtype=wp.float64, device=dev)
        self.iedf_max_ev = iedf_max_ev(config)
        # CUDA-graph capture of the whole step (v1.4): one graph per step variant
        # (ion push?, ion redeposit?, accumulate?) and per particle-array allocation.
        self.step_graph = (
            bool(step_graph) and self.device.is_cuda and (
                (not self.ecsim_active and config.poisson.method in ("device-direct", "device-mg"))
                or (self.prod_ecsim is not None and not self.prod_ecsim.use_mass_matrix)
            )
        )
        self._ecsim_res_queued = False
        self.step_graph_active = False
        self.step_graphs: dict[tuple, Any] = {}
        self.graph_captures = 0
        # v2.0.5: inside the captured step the window-diagnostic branch (density accumulators + electron moment
        # deposition, which read the pre-push state and nothing the field solve writes) is forked onto a second
        # stream right after the charge deposits and joined before the push, so its float atomics overlap the
        # latency-bound block-Thomas chain instead of extending it (CUDA graph fork/join through events).
        self.side_stream = wp.Stream(self.device) if self.device.is_cuda else None
        self.fork_event = wp.Event(self.device) if self.device.is_cuda else None
        self.join_event = wp.Event(self.device) if self.device.is_cuda else None
        self.diagnostic_forks = 0
        # v2.0.5: the electron moment deposition (20 float64 atomics per electron) is sampled every
        # ``moment_sample_interval`` accumulated steps; ``moment_samples`` counts the samples of the window
        self.moment_sample_interval = int(config.moment_sample_interval)
        self.moment_samples = 0
        # diagnostics (device)
        self.d_n_e, self.d_n_i, self.d_phi, self.d_w, self.d_vr, self.d_vt, self.d_vz, self.d_v2, self.d_ion = (zeros() for _ in range(9))
        self.d_wall_e = wp.zeros(self.nz, dtype=wp.float64, device=dev)
        self.d_wall_i = wp.zeros(self.nz, dtype=wp.float64, device=dev)
        self.d_wall_e_energy = wp.zeros(self.nz, dtype=wp.float64, device=dev)
        self.d_wall_i_energy = wp.zeros(self.nz, dtype=wp.float64, device=dev)
        self.d_exit_e = wp.zeros(self.nr, dtype=wp.float64, device=dev)
        self.d_exit_i = wp.zeros(self.nr, dtype=wp.float64, device=dev)
        # v2.2.0 SEE stage (warp_see.py): device constants, per-column emitted count / energy window sums; the per-slot
        # flag / count / offset scratch is allocated with the particle scratch (_ensure_scratch)
        self.see_active = bool(config.see_active)
        self.see_ion_induced = self.see_active and config.see is not None and config.see.ion_induced_yield > 0.0
        self.d_see_e = wp.zeros(self.nz, dtype=wp.float64, device=dev)
        self.d_see_energy = wp.zeros(self.nz, dtype=wp.float64, device=dev)
        self.see_params = None
        if self.see_active:
            from .warp_see import see_params_array

            body = grid.geometry.body_dielectric_radius_m if masks.has_plume else None
            self.see_params = see_params_array(
                config.see,
                body,
                dev,
                inner_bore_radius_m=float(getattr(grid.geometry, "inner_bore_radius_m", 0.0)),
            )  # type: ignore[arg-type]
        # v2.4.0 Coulomb stage (warp_coulomb.py): its cell-sort scratch follows the particle capacity (_ensure_scratch); its
        # statistics and window sums live in the stage (read at the sync / with the diagnostics); seed-table column 5
        self.coulomb = None
        if config.coulomb_active:
            from .warp_coulomb import WarpCoulombStage

            self.coulomb = WarpCoulombStage(config.coulomb, grid, masks, config.macro_weight, dev, electron=self.electron, ion=self.ion,  # type: ignore[arg-type]
                                            seed_streams=SEED_STREAMS, stretched_mesh=self._stretched_mesh)
        # R6: self-consistent GPU multi-species Xe+ / Xe2+ / Xe3+ ionization & stepwise promotion stage
        self.multispecies = None
        if config.xe2_active:
            from .warp_multispecies import WarpMultiSpecies

            ng_ceiling = config.mcc.neutral_density_per_m3 if config.mcc is not None else 0.0
            t_gas = config.mcc.neutral_temperature_k if config.mcc is not None else 500.0
            self.multispecies = WarpMultiSpecies(
                config.xe2, grid, dt_s=config.dt_s,  # type: ignore[arg-type]
                neutral_density_ceiling_m3=ng_ceiling,
                neutral_temperature_k=t_gas,
                macro_weight=config.macro_weight,
                ion_subcycle=config.ion_subcycle,
                device=dev,
            )
        # Section B1: self-consistent local ECDI anomalous transport closure alpha(r, z, t)
        self.local_ecdi: Any = None
        if config.local_ecdi_active:
            from .ecdi_closure import WarpLocalECDIStage

            self.local_ecdi = WarpLocalECDIStage(
                config.local_ecdi,
                self.node_count,
                dev,
                ion_mass_kg=self.ion.mass_kg,
                plasma_node_mask=masks.plasma_node,
            )
        # Section B2: ceramic channel wall sputtering & breakthrough lifetime accumulator
        self.sputter: Any = None
        if config.sputtering_active:
            from .sputtering import WarpSputterStage

            body_r = grid.geometry.body_dielectric_radius_m if masks.has_plume else None
            self.sputter = WarpSputterStage(
                config.sputtering,
                self.nz,
                dev,
                body_dielectric_radius_m=body_r,
            )
        # Section B3: anode RLC PPU filter + hollow-cathode keeper external circuit coupling
        self.external_circuit: Any = None
        if config.external_circuit_active:
            from .external_circuit import ExternalCircuitSolver

            self.external_circuit = ExternalCircuitSolver(config.external_circuit)
            self.set_anode_potential(self.external_circuit.state.v_anode_v)
        self.diag_steps = 0
        self.diagnostic_generation = 0     # v2.0.2: incremented by every reset_diagnostics (window bridging)
        self._far_flat = np.flatnonzero(masks.far_field_node.ravel())   # v2.0.2: far-field node rows of the window sums
        self._far_count = int(self._far_flat.size)
        if self._far_count:
            self._far_indices = wp.array(self._far_flat.astype(np.int32), dtype=wp.int32, device=dev)
            self._far_buf = wp.zeros(2 * self._far_count, dtype=wp.float64, device=dev)
            self._far_host = wp.zeros(2 * self._far_count, dtype=wp.float64, device="cpu", pinned=dev.is_cuda)
        else:
            self._far_indices = None
            self._far_buf = None
            self._far_host = None
        # Reusable 1-element host scalar buffer for single-element count downloads in compaction (4 bytes).
        self._count_host = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=dev.is_cuda)
        self.species: dict[str, DeviceSpecies] = {}
        self.scratch_capacity = 0
        self.state_meta: dict[str, Any] = {}
        # v2.5.0: spatial neutrals (+ metastables) - device model, per-cell fields the MCC kernels read, metastable table
        self.spatial_on = bool(config.spatial_neutrals_active)
        self.meta_on = bool(config.metastables_active)
        self.neutral_model: Any = None
        self.spatial = None
        dummy = wp.zeros(1, dtype=wp.float64, device=dev)
        self.dummy_f64 = dummy
        self.dummy_i32 = wp.zeros(1, dtype=wp.int32, device=dev)
        self.dummy_i64 = wp.zeros(1, dtype=wp.int64, device=dev)
        if self.spatial_on:
            from .warp_neutrals import WarpNeutralModel

            self.spatial = build_spatial_neutrals(config, masks)
            self.neutral_model = WarpNeutralModel(self.spatial, dev, ion_capacity=1024, seed_streams=SEED_STREAMS,
                                                  stream_column=NEUTRAL_STREAM_COLUMN, stream_id=NEUTRAL_RNG_STREAM,
                                                  stretched_mesh=self._stretched_mesh)
        if self.mcc is not None:
            self.table = f64(self.mcc.table.table_m2)
            self.table_points = self.mcc.table.point_count
            self.probability = self.mcc.collision_probability(config.dt_s)
            self.ionization_probability = self.mcc.ionization_probability(config.dt_s)
            # device-resident instantaneous neutral density (graph-safe; see set_neutral_scale)
            self.neutral_density_ctrl = wp.array(np.array([self.mcc.neutral_density_per_m3]), dtype=wp.float64, device=dev)
            # v2.3.0: excitation-level thresholds (one for the legacy set) and the ion-neutral table
            self.exc_thresholds = f64(np.asarray(self.mcc.table.excitation_thresholds_ev))
            self.exc_count = self.mcc.table.excitation_count
            if self.ion_mcc is not None:
                self.ion_table = f64(self.ion_mcc.table.table_m2)
                self.ion_table_points = self.ion_mcc.table.point_count
                self.ion_probability = self.ion_mcc.collision_probability(config.dt_s * config.ion_subcycle)
                ion_refine = (
                    max(float(masks.stretched_grid.radial_refinement_ratio), float(masks.stretched_grid.axial_refinement_ratio), 1.0)
                    if self.stretched_active
                    else 1.0
                )
                self.ion_march_limit = int(np.ceil((4 * (self.nr + self.nz) + 8) * ion_refine))
            if self.meta_on:
                meta = self.mcc.metastables
                self.meta_table = f64(meta.table.table_m2)
                self.meta_points = meta.table.point_count
            else:
                self.meta_table = dummy
                self.meta_points = 2
        else:
            self.probability = 0.0
            self.ionization_probability = 0.0
            self.neutral_density_ctrl = wp.zeros(1, dtype=wp.float64, device=dev)
        self.particle_fp32 = bool(particle_fp32 or getattr(config, "particle_fp32", False))
        self.cut_cell_wall_gpu_active = bool(cut_cell_wall_gpu or getattr(config, "cut_cell_wall_gpu", False))
        self.cut_cell_wall: Any = None
        if self.cut_cell_wall_gpu_active and not self.stretched_active:
            from .cut_cell_wall_gpu import CutCellWallGPU

            self.cut_cell_wall = CutCellWallGPU(
                grid,
                device=dev,
                sputter_config=config.sputtering if config.sputtering_active else None,
                see_config=config.see if self.see_active else None,
                axial_bins=self.nz,
                capacity=1024,
            )
        self._cc_r0: Any = None
        self._cc_z0: Any = None
        self._cc_r1: Any = None
        self._cc_z1: Any = None
        self._cc_vr: Any = None
        self._cc_vt: Any = None
        self._cc_vz: Any = None
        self._cc_ex: Any = None
        self._cc_ez: Any = None
        self._super_tail_slot = wp.zeros(1, dtype=wp.int32, device=dev)
        self._super_bridge: Any = None
        self._super_bridge_fallback_reason: str = ""
        if (getattr(config, "super_particle_active", False) or self.particle_fp32) and not self.stretched_active:
            from .warp_super_particle_bridge import SuperParticleBridgeConfig, WarpSuperParticleBridge

            sp_cfg = (
                config.super_particle
                if getattr(config, "super_particle_active", False) and config.super_particle is not None
                else SuperParticleBridgeConfig(enabled=True, fp32_compute=True)
            )
            ok, reason = WarpSuperParticleBridge.can_accelerate(self, sp_cfg)
            if ok:
                self._super_bridge = WarpSuperParticleBridge(self, sp_cfg)
            else:
                self._super_bridge_fallback_reason = reason
        self._e_fp32_active = bool(
            self.particle_fp32
            or (self._super_bridge is not None and bool(self._super_bridge.config.fp32_compute))
        )
        self._obs_e_growth = 0
        self._obs_i_growth = 0
        self._has_obs_growth = False
        self._defer_sync_sort = False
        self.sync_count = 0
        self.sync_wall_s = 0.0
        self._d2h_bytes = 0
        self.steps_since_sync = 0
        self.injected_since_sync = 0
        self._obs_e_growth = 0
        self._obs_i_growth = 0
        self._has_obs_growth = False
        self._defer_sync_sort = False
        self.ions_dirty = True
        self._e_predeposited = False
        self.last_iterations = 0
        self.last_tally: StepTally | None = None
        # Optional phase profiler: when ``profile`` is a dict, every phase boundary
        # synchronises the device and accumulates wall seconds per phase label.
        self.profile: dict[str, float] | None = None
        self._profile_clock = 0.0

    @property
    def transfer_bytes_d2h(self) -> int:
        """Cumulative estimated device-to-host transfer bytes (including spatial neutrals if active)."""

        neutral_bytes = int(self.neutral_model.d2h_bytes) if self.neutral_model is not None else 0
        return self._d2h_bytes + neutral_bytes

    def _record_d2h_bytes(self, nbytes: int) -> None:
        self._d2h_bytes += int(nbytes)

    def _read_scalar_i32(self, array: Any, index: int) -> int:
        """Copy a single int32 element from a device array into the reusable host buffer (4 bytes)."""

        wp.copy(self._count_host, array[index : index + 1])
        if self.device.is_cuda:
            wp.synchronize_device(self.device)
        self._record_d2h_bytes(4)
        return int(self._count_host.numpy()[0])

    def _mark(self, label: str) -> None:
        if self.profile is None:
            return
        wp.synchronize_device(self.device)
        now = time.perf_counter()
        self.profile[label] = self.profile.get(label, 0.0) + (now - self._profile_clock)
        self._profile_clock = now

    # ------------------------------------------------------------------ helpers
    @property
    def step_index(self) -> int:
        return int(self.state_meta["step"])

    @property
    def time_s(self) -> float:
        return float(self.state_meta["time_s"])

    def _alloc_species(self, capacity: int, *, with_fp32: bool = False) -> DeviceSpecies:
        dev = self.device
        arrays = [wp.zeros(capacity, dtype=wp.float64, device=dev) for _ in range(5)]
        alive = wp.zeros(capacity, dtype=wp.int32, device=dev)
        charge_state = wp.ones(capacity, dtype=wp.int32, device=dev)
        weight_mult = wp.ones(capacity, dtype=wp.float64, device=dev)
        if with_fp32:
            f32_arrays = [wp.zeros(capacity, dtype=wp.float32, device=dev) for _ in range(5)]
            return DeviceSpecies(capacity, 0, 0, *arrays, alive, charge_state, weight_mult, *f32_arrays)
        return DeviceSpecies(capacity, 0, 0, *arrays, alive, charge_state, weight_mult)

    def _ensure_electron_fp32_buffers(self) -> None:
        """Allocate persistent fixed-address FP32 SoA electron arrays (outside CUDA graphs) and populate from FP64."""
        self._e_fp32_active = True
        electrons = self.species.get("e")
        if electrons is None:
            return
        if electrons.r_f32 is not None and electrons.r_f32.shape[0] == electrons.capacity:
            return
        dev = self.device
        cap = int(electrons.capacity)
        electrons.r_f32 = wp.zeros(cap, dtype=wp.float32, device=dev)
        electrons.z_f32 = wp.zeros(cap, dtype=wp.float32, device=dev)
        electrons.vr_f32 = wp.zeros(cap, dtype=wp.float32, device=dev)
        electrons.vt_f32 = wp.zeros(cap, dtype=wp.float32, device=dev)
        electrons.vz_f32 = wp.zeros(cap, dtype=wp.float32, device=dev)
        self.step_graphs.clear()
        self._sync_electron_f64_to_f32(count=max(int(electrons.bound), int(electrons.alive)))

    def _sync_electron_f64_to_f32(self, *, count: int | None = None) -> None:
        electrons = self.species.get("e")
        if electrons is None or electrons.r_f32 is None:
            return
        n = int(electrons.alive) if count is None else int(count)
        if n <= 0:
            return
        n = min(n, int(electrons.capacity))
        wp.launch(
            cast_soa_f64_to_f32_kernel,
            dim=n,
            inputs=[
                electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                electrons.r_f32, electrons.z_f32, electrons.vr_f32, electrons.vt_f32, electrons.vz_f32,
                n,
            ],
            device=self.device,
        )

    def _sync_electron_f32_to_f64(self, *, dim: int | None = None) -> None:
        electrons = self.species.get("e")
        if electrons is None or electrons.r_f32 is None:
            return
        n = int(electrons.capacity) if dim is None else int(dim)
        if n <= 0:
            return
        wp.launch(
            cast_soa_f32_to_f64_kernel,
            dim=n,
            inputs=[
                electrons.r_f32, electrons.z_f32, electrons.vr_f32, electrons.vt_f32, electrons.vz_f32,
                electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                self.slots, 0,
            ],
            device=self.device,
        )

    def _ensure_scratch(self, capacity: int) -> None:
        if capacity <= self.scratch_capacity:
            return
        dev = self.device
        self.scratch_capacity = capacity
        self.step_graphs.clear()     # the scratch arrays are captured by the step graphs
        self.ionize = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.offsets = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.sec = [wp.zeros(capacity, dtype=wp.float64, device=dev) for _ in range(3)]
        self.ionv = [wp.zeros(capacity, dtype=wp.float64, device=dev) for _ in range(3)]
        self.tmp = [wp.zeros(capacity, dtype=wp.float64, device=dev) for _ in range(5)]
        self.tmp_alive = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.tmp_charge = wp.ones(capacity, dtype=wp.int32, device=dev)
        self.tmp_weight = wp.ones(capacity, dtype=wp.float64, device=dev)
        self.partial_particles = wp.zeros(REDUCTION_THREADS, dtype=wp.float64, device=dev)
        # v2.2.0: wall-impact flags per species slot (written by push_kernel, consumed by the SEE stage; all zero between
        # steps), integer yield per slot and its exclusive scan (int32 x capacity each)
        self.see_hit_e = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.see_hit_i = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.see_count = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self.see_offsets = wp.zeros(capacity, dtype=wp.int32, device=dev)
        if self.coulomb is not None:
            self.coulomb.ensure_scratch(capacity)      # v2.4.0: cell / rank / sorted-permutation arrays per slot
        if self.multispecies is not None:
            self.multispecies.ensure_scratch(capacity)
        if self._fast_append is not None:
            self._fast_append.ensure_scratch(capacity)
        if self.cut_cell_wall is not None:
            self.cut_cell_wall.ensure_capacity(capacity)
            self._cc_r0 = wp.zeros(capacity, dtype=wp.float64, device=dev)
            self._cc_z0 = wp.zeros(capacity, dtype=wp.float64, device=dev)
            self._cc_r1 = wp.zeros(capacity, dtype=wp.float64, device=dev)
            self._cc_z1 = wp.zeros(capacity, dtype=wp.float64, device=dev)
            self._cc_vr = wp.zeros(capacity, dtype=wp.float64, device=dev)
            self._cc_vt = wp.zeros(capacity, dtype=wp.float64, device=dev)
            self._cc_vz = wp.zeros(capacity, dtype=wp.float64, device=dev)
            self._cc_ex = wp.zeros(capacity, dtype=wp.float64, device=dev)
            self._cc_ez = wp.zeros(capacity, dtype=wp.float64, device=dev)

    def _grow(self, species: DeviceSpecies, minimum: int) -> DeviceSpecies:
        """Reallocate (at a sync) so that ``capacity >= minimum``; copies ``bound`` slots."""

        if minimum <= species.capacity:
            return species
        capacity = max(minimum, int(1.5 * species.capacity), 1024)
        self.step_graphs.clear()     # captured step graphs are bound to the old arrays
        has_f32 = species.r_f32 is not None
        new = self._alloc_species(capacity, with_fp32=has_f32)
        if species.bound:
            for src, dst in zip((species.r, species.z, species.vr, species.vt, species.vz, species.alive_flags, species.charge_state, species.weight_mult),
                                (new.r, new.z, new.vr, new.vt, new.vz, new.alive_flags, new.charge_state, new.weight_mult)):
                wp.copy(dst, src, count=species.bound)
            if has_f32:
                for src, dst in zip((species.r_f32, species.z_f32, species.vr_f32, species.vt_f32, species.vz_f32),
                                    (new.r_f32, new.z_f32, new.vr_f32, new.vt_f32, new.vz_f32)):
                    wp.copy(dst, src, count=species.bound)
        new.bound = species.bound
        new.alive = species.alive
        self._ensure_scratch(capacity)
        return new

    def _shrink(self, species: DeviceSpecies, minimum: int) -> DeviceSpecies:
        """Reallocate down (at a sync) when over-allocated > 2x (e.g. after resampling)."""

        target = max(int(1.25 * minimum), 1024)
        if species.capacity <= max(2 * minimum, 8192) or target >= species.capacity:
            return species
        self.step_graphs.clear()     # captured step graphs are bound to the old arrays
        has_f32 = species.r_f32 is not None
        new = self._alloc_species(target, with_fp32=has_f32)
        if species.bound:
            for src, dst in zip((species.r, species.z, species.vr, species.vt, species.vz, species.alive_flags, species.charge_state, species.weight_mult),
                                (new.r, new.z, new.vr, new.vt, new.vz, new.alive_flags, new.charge_state, new.weight_mult)):
                wp.copy(dst, src, count=species.bound)
            if has_f32:
                for src, dst in zip((species.r_f32, species.z_f32, species.vr_f32, species.vt_f32, species.vz_f32),
                                    (new.r_f32, new.z_f32, new.vr_f32, new.vt_f32, new.vz_f32)):
                    wp.copy(dst, src, count=species.bound)
        new.bound = species.bound
        new.alive = species.alive
        return new

    def _upload(self, particles: ParticleArrays, *, with_fp32: bool = False) -> DeviceSpecies:
        capacity = max(2 * particles.count, 1024)
        species = self._alloc_species(capacity, with_fp32=with_fp32)
        if particles.count:
            for values, target in zip(
                (particles.r_m, particles.z_m, particles.vr_m_per_s, particles.vt_m_per_s, particles.vz_m_per_s),
                (species.r, species.z, species.vr, species.vt, species.vz),
            ):
                wp.copy(target, wp.array(values, dtype=wp.float64, device=self.device), count=particles.count)
            if with_fp32:
                wp.launch(
                    cast_soa_f64_to_f32_kernel,
                    dim=particles.count,
                    inputs=[
                        species.r, species.z, species.vr, species.vt, species.vz,
                        species.r_f32, species.z_f32, species.vr_f32, species.vt_f32, species.vz_f32,
                        particles.count,
                    ],
                    device=self.device,
                )
            wp.copy(species.alive_flags, wp.array(np.ones(particles.count, dtype=np.int32), dtype=wp.int32, device=self.device), count=particles.count)
            if particles.charge_state is not None:
                wp.copy(species.charge_state, wp.array(particles.charge_state, dtype=wp.int32, device=self.device), count=particles.count)
            if particles.weight_mult is not None:
                self.weighted_particles = True
                wp.copy(species.weight_mult, wp.array(particles.weight_mult, dtype=wp.float64, device=self.device), count=particles.count)
        species.bound = particles.count
        species.alive = particles.count
        self._ensure_scratch(capacity)
        return species

    def _download(self, species: DeviceSpecies, *, include_charge_state: bool = False) -> ParticleArrays:
        """Host copy of a compacted species (call only right after a sync)."""

        n = species.alive
        include_w = bool(getattr(self, "weighted_particles", False))
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            q_arr = np.zeros(0, dtype=np.int32) if include_charge_state else None
            w_arr = np.zeros(0, dtype=np.float64) if include_w else None
            if include_charge_state or include_w:
                return ParticleArrays(z, z.copy(), z.copy(), z.copy(), z.copy(), q_arr, w_arr)
            return ParticleArrays.empty()
        arrays = [np.asarray(a[:n].numpy(), dtype=np.float64).copy() for a in (species.r, species.z, species.vr, species.vt, species.vz)]
        self._record_d2h_bytes(5 * n * 8)
        q_arr = None
        if include_charge_state:
            q_arr = np.asarray(species.charge_state[:n].numpy(), dtype=np.int32).copy()
            self._record_d2h_bytes(n * 4)
        w_arr = None
        if include_w:
            w_arr = np.asarray(species.weight_mult[:n].numpy(), dtype=np.float64).copy()
            self._record_d2h_bytes(n * 8)
        return ParticleArrays(*arrays, charge_state=q_arr, weight_mult=w_arr)

    def _set_slots(self, electrons: int, ions: int) -> None:
        wp.copy(self.slots, wp.array(np.array([electrons, ions], dtype=np.int32), dtype=wp.int32, device=self.device))

    def _compact(self, species: DeviceSpecies, slot: int, used: int, expected_alive: int) -> None:
        """Compact live particles to the front; fail closed if the device count disagrees."""

        if used == 0:
            if expected_alive != 0:
                raise PIC2DValidationError("host ledger expects live particles but the device has none")
            species.bound = 0
            species.alive = 0
            return
        self._ensure_scratch(species.capacity)
        wp.utils.array_scan(species.alive_flags[:used], self.offsets[:used], inclusive=True)
        total = self._read_scalar_i32(self.offsets, used - 1)
        self.sync_count += 1
        if total != expected_alive:
            raise PIC2DValidationError(
                f"device alive count {total} disagrees with the host ledger {expected_alive}"
            )
        wp.utils.array_scan(species.alive_flags[:used], self.offsets[:used], inclusive=False)
        tmp = self.tmp
        self.tmp_alive.zero_()
        wp.launch(compact_kernel, dim=used, inputs=[species.alive_flags, self.offsets, self.slots, slot, species.r, species.z, species.vr,
                                                    species.vt, species.vz, species.charge_state, species.weight_mult,
                                                    tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], self.tmp_alive, self.tmp_charge, self.tmp_weight],
                  device=self.device)
        species.alive_flags.zero_()
        if total:
            for src, dst in zip((tmp[0], tmp[1], tmp[2], tmp[3], tmp[4]), (species.r, species.z, species.vr, species.vt, species.vz)):
                wp.copy(dst, src, count=total)
            wp.copy(species.alive_flags, self.tmp_alive, count=total)
            wp.copy(species.charge_state, self.tmp_charge, count=total)
            wp.copy(species.weight_mult, self.tmp_weight, count=total)
        if self.weighted_particles and species.capacity > total:
            wp.launch(fill_ones_f64_kernel, dim=species.capacity - total, inputs=[species.weight_mult, total], device=self.device)
        species.bound = total
        species.alive = total

    def _projected_bound(self, species: DeviceSpecies, is_electron: bool, steps: int) -> int:
        """Slots that ``steps`` more steps can use at most (births + injection)."""

        bound = species.bound
        injected_per_step = 0
        if is_electron and self.emission_enabled:
            injected_per_step = self.max_inject_per_step
        electrons = self.species["e"].bound if "e" in self.species else bound
        ions_b = self.species["i"].bound if "i" in self.species else bound
        ion_sub = max(1, int(self.config.ion_subcycle))
        p_iz = self.ionization_probability
        for k in range(steps):
            births = birth_bound(electrons, p_iz) if self.mcc is not None else 0
            mi_i = birth_bound(electrons, self.multispecies.direct_probability) if self.multispecies is not None else 0
            stepwise_e = (max(64, ions_b // 50) if (k + 1) % ion_sub == 0 else 0) if self.multispecies is not None else 0
            mi_e = (3 * mi_i + stepwise_e) if self.multispecies is not None else 0
            # v2.2.0: the wall's secondaries are electrons (fail-closed overflow at the sync if the reservation is exceeded)
            secondaries = see_birth_bound(electrons) if self.see_active else 0
            electrons += births + mi_e + injected_per_step + secondaries
            ions_b += births + mi_i
            bound += (births + mi_e + injected_per_step + secondaries) if is_electron else (births + mi_i)
        if self._has_obs_growth and self.step_graph:
            obs = self._obs_e_growth if is_electron else self._obs_i_growth
            adaptive = species.bound + max(int(4.0 * obs), 4096, int(0.35 * species.bound)) + injected_per_step * steps
            return min(bound, adaptive)
        return bound

    # ------------------------------------------------------------------ state exchange
    def set_neutral_scale(self, scale: float) -> None:
        """v1.3: the MCC kernel receives ``n_g0 * scale`` as its density at every launch.

        The density lives in a one-element device array read by the kernel, so the
        captured step graph (v1.4) sees every update.  Until 2026-09-04 it was a kernel
        scalar and therefore frozen at the value of the last graph capture (a particle
        array reallocation): plume attempt 4 captured during the inventory trough and
        kept ionising at n_g ~ 7e17 after n_g had refilled to 5.9e19 (S x100 low at an
        unchanged T_e).  The v1.3 records predate the graph and are unaffected.
        """

        if self.mcc is None:
            raise PIC2DValidationError("neutral scale requires MCC")
        self.mcc.set_neutral_scale(scale)
        if self.ion_mcc is not None:
            self.ion_mcc.set_neutral_scale(scale)      # the ion kernel reads the same device-resident density
        wp.copy(self.neutral_density_ctrl, wp.array(np.array([self.mcc.neutral_density_per_m3]), dtype=wp.float64, device=self.device))

    def set_emission_rate(self, rate_per_step: float) -> None:
        """v2.0: cathode emission rate (macro-electrons per step) for the coming steps; device-resident, graph-safe."""

        if not isfinite(rate_per_step) or rate_per_step < 0.0:
            raise PIC2DValidationError("emission rate must be finite and non-negative")
        peak = self.config.emission_peak_current_a * self.config.dt_s / (ELEMENTARY_CHARGE_C * self.config.macro_weight)
        if rate_per_step > peak * (1.0 + 1e-12):
            raise PIC2DValidationError("emission rate exceeds the configured peak current (device injection buffer)")
        self.emission_rate_per_step = float(rate_per_step)
        self.state_meta["cumulative"][CATHODE_RATE_KEY] = self.emission_rate_per_step
        self._push_inject_ctrl()

    def _push_inject_ctrl(self) -> None:
        wp.copy(self.inject_ctrl, wp.array(
            np.array([float(self.state_meta["injection_carry"]), 0.0, self.emission_rate_per_step]), dtype=wp.float64, device=self.device))

    def set_anode_potential(self, v_anode_v: float) -> None:
        """Update the Dirichlet anode potential in-place on device (CUDA-graph-safe)."""

        from .external_circuit import update_boundary_potential_device

        v_val = float(v_anode_v)
        if not isfinite(v_val):
            raise PIC2DValidationError("v_anode_v must be finite")
        self._current_anode_v = v_val
        self._active_potentials = BoundaryPotentials(anode_v=v_val, exit_v=self.config.potentials.exit_v)
        dev = self.device
        wp.copy(self._v_anode_dev, wp.array(np.array([v_val], dtype=np.float64), dtype=wp.float64, device=dev))
        if self.prod_ecsim is not None:
            update_boundary_potential_device(self.prod_ecsim.d_boundary, self._anode_mask_dev, v_val, dev)
        elif self.gpu_poisson is not None:
            update_boundary_potential_device(self.gpu_poisson.boundary, self._anode_mask_dev, v_val, dev)
            if not self.gpu_poisson.ecsim:
                wp.launch(
                    matvec_kernel,
                    dim=self.node_count,
                    inputs=[
                        self.gpu_poisson.boundary,
                        self.gpu_poisson.unknown,
                        self.gpu_poisson.cond_r,
                        self.gpu_poisson.cond_z,
                        self.nr,
                        self.nz,
                        self.gpu_poisson.offset,
                    ],
                    device=dev,
                )
        elif self.device_direct is not None:
            update_boundary_potential_device(self.device_direct.boundary, self._anode_mask_dev, v_val, dev)
            wp.launch(
                matvec_kernel,
                dim=self.node_count,
                inputs=[
                    self.device_direct.boundary,
                    self.device_direct.unknown,
                    self.device_direct.cond_r,
                    self.device_direct.cond_z,
                    self.nr,
                    self.nz,
                    self.device_direct.offset,
                ],
                device=dev,
            )

    def local_ecdi_summary(self) -> dict[str, float] | None:
        """Summary statistics of the local ECDI anomalous transport field ``alpha(r, z)``, if active."""

        if self.local_ecdi is None:
            return None
        self.flush()
        return self.local_ecdi.summary_cpu()

    def cut_cell_sputter_summary(self) -> dict[str, Any] | None:
        """Exact tilted-frustum-area sputtering summary from ``CutCellWallGPU``, if active."""

        if self.cut_cell_wall is None:
            return None
        self.flush()
        elapsed = max(self.time_s - self._sputter_start_time_s, 0.0)
        thickness = self.sputter.config.wall_thickness_m if self.sputter is not None else None
        return self.cut_cell_wall.sputter_summary_cpu(elapsed, wall_thickness_m=thickness)

    def erosion_summary(self) -> dict[str, Any] | None:
        """Axial ceramic wall sputtering erosion profile and breakthrough lifetime, if active."""

        if self.sputter is None:
            return None
        self.flush()
        elapsed = max(self.time_s - self._sputter_start_time_s, 0.0)
        if self.cut_cell_wall is not None:
            cc = self.cut_cell_wall.sputter_summary_cpu(
                elapsed, wall_thickness_m=self.sputter.config.wall_thickness_m
            )
            return {
                **cc,
                "material": self.sputter.config.resolved_material().name,
                "eroded_volume_m3": cc["bin_eroded_vol_m3"],
                "sputter_impacts_per_col": cc["bin_impacts"],
                "total_sputter_impacts": cc["total_impacts"],
                "erosion_rate_mm_per_khr": cc["bin_erosion_mm_khr"],
                "peak_erosion_rate_mm_per_khr": cc["peak_erosion_mm_khr"],
                "wall_lifetime_hr": cc["lifetime_hr"],
            }
        return self.sputter.summary_cpu(self._wall_radius_per_col, self.masks.grid.dz_m, elapsed)

    def external_circuit_summary(self) -> dict[str, Any] | None:
        """Current state and telemetry of the anode RLC + cathode keeper external circuit, if active."""

        if self.external_circuit is None:
            return None
        return self.external_circuit.summary()

    def export_b1_b3_state(self) -> dict[str, Any]:
        """Export Section B1–B3 device/circuit states for lossless checkpointing."""

        out: dict[str, Any] = {}
        if self.local_ecdi is not None or self.sputter is not None:
            self.flush()
        if self.local_ecdi is not None:
            out["ecdi_alpha_node"] = np.asarray(self.local_ecdi.d_alpha_node.numpy(), dtype=np.float64).copy()
        if self.sputter is not None:
            out["sputter_eroded_vol_col"] = np.asarray(self.sputter.d_eroded_vol_col.numpy(), dtype=np.float64).copy()
            out["sputter_impacts_col"] = np.asarray(self.sputter.d_sputter_impacts_col.numpy(), dtype=np.float64).copy()
            out["sputter_start_time_s"] = float(self._sputter_start_time_s)
        if self.external_circuit is not None:
            out["external_circuit_state"] = self.external_circuit.state.to_dict()
        return out

    def load_b1_b3_state(self, payload: Mapping[str, Any]) -> None:
        """Restore Section B1–B3 device/circuit states after ``load_state``."""

        if self.local_ecdi is not None and "ecdi_alpha_node" in payload:
            arr = np.ascontiguousarray(np.asarray(payload["ecdi_alpha_node"], dtype=np.float64).ravel())
            if arr.size != self.node_count:
                raise PIC2DValidationError(f"ecdi_alpha_node size {arr.size} != node_count {self.node_count}")
            wp.copy(self.local_ecdi.d_alpha_node, wp.array(arr, dtype=wp.float64, device=self.device))
        if self.sputter is not None:
            if "sputter_eroded_vol_col" in payload:
                vol = np.ascontiguousarray(np.asarray(payload["sputter_eroded_vol_col"], dtype=np.float64).ravel())
                if vol.size != self.nz:
                    raise PIC2DValidationError(f"sputter_eroded_vol_col size {vol.size} != nz {self.nz}")
                wp.copy(self.sputter.d_eroded_vol_col, wp.array(vol, dtype=wp.float64, device=self.device))
            if "sputter_impacts_col" in payload:
                imp = np.ascontiguousarray(np.asarray(payload["sputter_impacts_col"], dtype=np.float64).ravel())
                if imp.size != self.nz:
                    raise PIC2DValidationError(f"sputter_impacts_col size {imp.size} != nz {self.nz}")
                wp.copy(self.sputter.d_sputter_impacts_col, wp.array(imp, dtype=wp.float64, device=self.device))
            if "sputter_start_time_s" in payload:
                self._sputter_start_time_s = float(payload["sputter_start_time_s"])
        if self.external_circuit is not None and "external_circuit_state" in payload:
            from .external_circuit import ExternalCircuitSolver, ExternalCircuitState

            st = ExternalCircuitState.from_dict(payload["external_circuit_state"])
            self.external_circuit = ExternalCircuitSolver(self.config.external_circuit, initial_state=st)
            self.set_anode_potential(self.external_circuit.state.v_anode_v)

    def charge_maps(self) -> tuple[np.ndarray, np.ndarray]:
        """v2.0: node charge maps from the last deposit (positions at the start of the last step)."""

        self.flush()
        shape = self.masks.grid.node_shape
        self.sync_count += 2
        self._record_d2h_bytes(2 * self.node_count * 8)
        return self.q_e.numpy().reshape(shape).copy(), self.q_i.numpy().reshape(shape).copy()

    def load_state(self, state: SimulationState) -> None:
        self.step_graphs.clear()
        self.emission_rate_per_step = float(state.cumulative.get(CATHODE_RATE_KEY, self.config.initial_emission_rate_per_step))
        self._has_ion_charge_states = bool(self.multispecies is not None or state.ions.charge_state is not None)
        self.weighted_particles = bool(
            self.resampling_active
            or state.electrons.weight_mult is not None
            or state.ions.weight_mult is not None
        )
        self._last_resample_step = int(state.step)
        self.species = {"e": self._upload(state.electrons, with_fp32=self._e_fp32_active), "i": self._upload(state.ions)}
        self._set_slots(state.electrons.count, state.ions.count)
        # copy into the existing node arrays so captured graphs stay bound to them
        wp.copy(self.surface, wp.array(state.surface_charge_c.ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.phi, wp.array(state.phi_v.ravel(), dtype=wp.float64, device=self.device))
        if self.device_direct is not None and self.device_direct.bound_inputs is None:
            self.device_direct.bind(self.q_e, self.q_i, self.surface, self.phi)
        if self.prod_ecsim is not None:
            x = state.phi_v.copy()
            x[~self.masks.unknown_node] = 0.0
            wp.copy(self.prod_ecsim.mg.d_x, wp.array(x.ravel(), dtype=wp.float64, device=self.device))
            self.prod_ecsim._has_warm_start = bool(np.any(x != 0.0))
            self._ecsim_res_queued = False
        elif self.gpu_poisson is not None:
            x = state.phi_v.copy()
            x[~self.masks.unknown_node] = 0.0
            wp.copy(self.gpu_poisson.x, wp.array(x.ravel(), dtype=wp.float64, device=self.device))
        self.state_meta = {
            "step": int(state.step), "time_s": float(state.time_s),
            "injection_carry": float(state.injection_carry), "cumulative": dict(state.cumulative),
        }
        if self.see_active:
            for key in SEE_KEYS:      # v2.2.0: SEE ledger keys exist from the first record (as the CPU reference)
                self.state_meta["cumulative"].setdefault(key, 0.0)
        if self.coulomb is not None:
            for key in COULOMB_KEYS:  # v2.4.0: likewise for the Coulomb tallies
                self.state_meta["cumulative"].setdefault(key, 0.0)
            self.coulomb.stats.zero_()
        if self.multispecies is not None:
            from .warp_multispecies import MI_LEDGER_KEYS

            for key in MI_LEDGER_KEYS:
                self.state_meta["cumulative"].setdefault(key, 0.0)
            self.multispecies.stats.zero_()
        if self.spatial_on:
            # v2.5.0: the neutral particle state (a fresh state gets the declared initial profile from the step-0 neutral stream,
            # as the CPU reference); the neutral ledger keys exist from the first record
            neutral = state.neutral_particles
            if neutral is None:
                neutral = self.neutral_model.initial_state(np.random.default_rng([self.config.seed, 0, NEUTRAL_RNG_STREAM]))
            self.neutral_model.upload(neutral)
            for key in NEUTRAL_SPATIAL_LEDGER_KEYS:
                self.state_meta["cumulative"].setdefault(key, 0.0)
        elif state.neutral_particles is not None:
            raise PIC2DValidationError("state carries spatial neutrals but the configuration has none")
        self.stats.zero_()
        if self.local_ecdi is not None:
            self.local_ecdi.reset()
        if self.sputter is not None:
            self.sputter.reset()
            self._sputter_start_time_s = float(state.time_s)
        if self.cut_cell_wall is not None:
            self.cut_cell_wall.reset_accumulators()
            self._sputter_start_time_s = float(state.time_s)
        if self.external_circuit is not None:
            self.set_anode_potential(self.external_circuit.state.v_anode_v)
        if self._fast_append is not None:
            self._fast_append.reset_counters()
        self.steps_since_sync = 0
        self.injected_since_sync = 0
        self._obs_e_growth = 0
        self._obs_i_growth = 0
        self._has_obs_growth = False
        self._defer_sync_sort = False
        self.ions_dirty = True
        self._e_predeposited = False
        self._begin_interval()
        self._reserve_capacity()

    def _begin_interval(self) -> None:
        """Upload the seeds of the next sync interval, reset the device step counter, push the injection carry."""

        base = int(self.state_meta["step"])
        seeds = np.array(
            [stream_seed(self.config.seed, base + k, stream) for k in range(self.sync_interval) for stream in SEED_STREAM_IDS],
            dtype=np.int32,
        )
        wp.copy(self.seed_table, wp.array(seeds, dtype=wp.int32, device=self.device))
        if self.multispecies is not None:
            mi_seeds = np.array([stream_seed(self.config.seed, base + k, 8) for k in range(self.sync_interval)], dtype=np.int32)
            self.multispecies.upload_seeds(mi_seeds)
        self.step_counter.zero_()
        self._push_inject_ctrl()
        if self.telemetry_ring is not None:
            self.telemetry_ring.reset_interval(base_step=base)
        if self._super_bridge is not None:
            self._super_bridge.reset_interval()

    def export_state(self) -> SimulationState:
        self.flush()
        shape = self.masks.grid.node_shape
        electrons = self._download(self.species["e"])
        ions = self._download(self.species["i"], include_charge_state=bool(getattr(self, "_has_ion_charge_states", False)))
        surface = self.surface.numpy().reshape(shape).copy()
        phi = self.phi.numpy().reshape(shape).copy()
        self._record_d2h_bytes(2 * self.node_count * 8)
        return SimulationState(
            self.state_meta["step"], self.state_meta["time_s"],
            electrons, ions,
            surface, phi,
            self.state_meta["injection_carry"], dict(self.state_meta["cumulative"]),
            None, self.neutral_model.download() if self.spatial_on else None,
        )

    def neutral_sample(self) -> dict[str, Any]:
        """v2.5.0: the spatial-neutral series sample (device atom sums + the small per-cell arrays; at a sync)."""

        self.flush()
        model = self.neutral_model
        n_g, n_m, count_g, count_m = model.atom_sums()
        cell_items = (
            ("debt_ground", model.debt_g), ("debt_meta", model.debt_iz), ("debt_meta_super", model.debt_super),
            ("pending_feed", model.pending_feed), ("pending_recycle", model.pending_recycle), ("pending_return", model.pending_return),
            ("pending_meta", model.pending_meta), ("density_per_m3", model.density), ("meta_density_per_m3", model.meta_density),
        )
        cells = {name: array.numpy() for name, array in cell_items}
        self._record_d2h_bytes(len(cell_items) * model.n_cells * 8)
        self.sync_count += 10
        spatial = self.spatial
        masks = self.masks
        channel = (masks.plasma_cell & ~masks.plume_cell).ravel() if masks.has_plume else masks.plasma_cell.ravel()
        cell_vol = model.cell_volume
        volume = float(cell_vol[channel].sum())
        density = cells["density_per_m3"]
        axis = density.reshape(spatial.nr, spatial.nz)[0]
        if self.stretched_active:
            exit_col = min(max(int(np.searchsorted(masks.stretched_grid.z_nodes, spatial.geometry.z_max_m)) - 1, 0), spatial.nz - 1)
        else:
            exit_col = min(int(round(spatial.geometry.channel_length_m / spatial.grid.dz_m)) - 1, spatial.nz - 1)
        pending = cells["pending_feed"].sum() + cells["pending_recycle"].sum() + cells["pending_return"].sum() + cells["pending_meta"].sum()
        return {
            "atoms_ground": n_g,
            "atoms_metastable": n_m,
            "true_atoms_ground": n_g + float(cells["pending_feed"].sum() + cells["pending_recycle"].sum() + cells["pending_return"].sum())
            - float(cells["debt_ground"].sum()),
            "true_atoms_metastable": n_m + float(cells["pending_meta"].sum()) - float(cells["debt_meta"].sum() + cells["debt_meta_super"].sum()),
            "macro_neutrals": count_g,
            "macro_metastables": count_m,
            "channel_mean_density_per_m3": float(np.sum(density[channel] * cell_vol[channel])) / volume if volume > 0.0 else 0.0,
            "channel_mean_metastable_density_per_m3": float(np.sum(cells["meta_density_per_m3"][channel] * cell_vol[channel])) / volume
            if volume > 0.0 else 0.0,
            "density_max_per_m3": float(density.max()) if density.size else 0.0,
            "axis_density_anode_per_m3": float(axis[0]),
            "axis_density_exit_per_m3": float(axis[exit_col]),
            "debt_ground_atoms": float(cells["debt_ground"].sum()),
            "debt_meta_atoms": float(cells["debt_meta"].sum() + cells["debt_meta_super"].sum()),
            "pending_atoms": float(pending),
            "neutral_time_s": model.neutral_time_s,
            "substeps": model.substeps,
        }

    def flush(self) -> StepTally | None:
        """Force a host sync (ledger, compaction, gate values) if steps are pending."""

        if self.steps_since_sync > 0:
            self._sync()
        return self.last_tally

    # ------------------------------------------------------------------ cycle
    def _deposit(self, species: DeviceSpecies, slot: int, accumulator, out, per_particle: float, *, redo: bool = True,
                 dim: int | None = None) -> None:
        grid = self.masks.grid
        if dim is None:
            dim = species.bound
        if redo:
            accumulator.zero_()
            if dim:
                has_q = slot == 1 and getattr(self, "_has_ion_charge_states", False) and species.charge_state is not None
                if self.stretched_active:
                    from .warp_stretched_kernels import (
                        deposit_cic_stretched_kernel,
                        deposit_tsc_stretched_kernel,
                    )

                    sm = self._stretched_mesh
                    if self.shape_order == 2:
                        wp.launch(
                            deposit_tsc_stretched_kernel,
                            dim=dim,
                            inputs=[
                                species.r, species.z, species.alive_flags, species.charge_state, species.weight_mult,
                                self.slots, slot,
                                sm.r_max, sm.z_min, sm.z_max,
                                sm.r_kind, sm.r_strength, sm.r_anchor,
                                sm.z_kind, sm.z_strength, sm.z_anchor,
                                self.nr, self.nz, FIXED_POINT_SCALE,
                                1 if has_q else 0, 1 if self.weighted_particles else 0,
                                self.tsc_fold_map, accumulator,
                            ],
                            device=self.device,
                        )
                    else:
                        wp.launch(
                            deposit_cic_stretched_kernel,
                            dim=dim,
                            inputs=[
                                species.r, species.z, species.alive_flags, species.charge_state, species.weight_mult,
                                self.slots, slot,
                                sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
                                sm.r_max, sm.z_min, sm.z_max,
                                sm.r_kind, sm.r_strength, sm.r_anchor,
                                sm.z_kind, sm.z_strength, sm.z_anchor,
                                self.nr, self.nz, FIXED_POINT_SCALE,
                                1 if has_q else 0, 1 if self.weighted_particles else 0,
                                accumulator,
                            ],
                            device=self.device,
                        )
                elif slot == 0 and self._e_fp32_active and self._super_bridge is not None and species.r_f32 is not None and not self.weighted_particles:
                    if self.shape_order == 2:
                        wp.launch(
                            deposit_tsc_fixed_f32_kernel,
                            dim=dim,
                            inputs=[
                                species.r_f32, species.z_f32, species.alive_flags,
                                self.slots, slot, grid.dr_m, grid.dz_m, grid.geometry.z_min_m,
                                self.nr, self.nz, FIXED_POINT_SCALE, self.tsc_fold_map, accumulator,
                            ],
                            device=self.device,
                        )
                    else:
                        wp.launch(
                            deposit_fixed_f32_kernel,
                            dim=dim,
                            inputs=[
                                species.r_f32, species.z_f32, species.alive_flags,
                                self.slots, slot, grid.dr_m, grid.dz_m, grid.geometry.z_min_m,
                                self.nr, self.nz, FIXED_POINT_SCALE, accumulator,
                            ],
                            device=self.device,
                        )
                elif self._smem_depositor is not None and not self.weighted_particles and not has_q:
                    if self.shape_order == 2:
                        self._smem_depositor.deposit_tsc(
                            species.r, species.z, species.alive_flags, self.slots, slot,
                            grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                            self.tsc_fold_map, accumulator, dim,
                        )
                    else:
                        self._smem_depositor.deposit_cic(
                            species.r, species.z, species.alive_flags, self.slots, slot,
                            grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                            accumulator, dim,
                            prefer_smem_tile=(self.particle_sort_interval == 0),
                        )
                elif self.shape_order == 2:
                    if self.weighted_particles:
                        wp.launch(deposit_tsc_fixed_w_kernel, dim=dim,
                                  inputs=[species.r, species.z, species.alive_flags, species.charge_state, species.weight_mult,
                                          self.slots, slot, grid.dr_m, grid.dz_m, grid.geometry.z_min_m,
                                          self.nr, self.nz, FIXED_POINT_SCALE, self.tsc_fold_map, accumulator],
                                  device=self.device)
                    elif has_q:
                        wp.launch(deposit_tsc_fixed_q_kernel, dim=dim,
                                  inputs=[species.r, species.z, species.alive_flags, species.charge_state,
                                          self.slots, slot, grid.dr_m, grid.dz_m, grid.geometry.z_min_m,
                                          self.nr, self.nz, FIXED_POINT_SCALE, self.tsc_fold_map, accumulator],
                                  device=self.device)
                    else:
                        wp.launch(deposit_tsc_fixed_kernel, dim=dim,
                                  inputs=[species.r, species.z, species.alive_flags,
                                          self.slots, slot, grid.dr_m, grid.dz_m, grid.geometry.z_min_m,
                                          self.nr, self.nz, FIXED_POINT_SCALE, self.tsc_fold_map, accumulator],
                                  device=self.device)
                elif self.weighted_particles:
                    wp.launch(deposit_fixed_w_kernel, dim=dim,
                              inputs=[species.r, species.z, species.alive_flags, species.charge_state, species.weight_mult,
                                      self.slots, slot, grid.dr_m, grid.dz_m, grid.geometry.z_min_m,
                                      self.nr, self.nz, FIXED_POINT_SCALE, accumulator], device=self.device)
                elif has_q:
                    wp.launch(deposit_fixed_q_kernel, dim=dim,
                              inputs=[species.r, species.z, species.alive_flags, species.charge_state,
                                      self.slots, slot, grid.dr_m, grid.dz_m, grid.geometry.z_min_m,
                                      self.nr, self.nz, FIXED_POINT_SCALE, accumulator], device=self.device)
                else:
                    wp.launch(deposit_fixed_kernel, dim=dim,
                              inputs=[species.r, species.z, species.alive_flags,
                                      self.slots, slot, grid.dr_m, grid.dz_m, grid.geometry.z_min_m,
                                      self.nr, self.nz, FIXED_POINT_SCALE, accumulator], device=self.device)
        wp.launch(int_to_charge_kernel, dim=self.node_count, inputs=[accumulator, per_particle / FIXED_POINT_SCALE, out], device=self.device)

    def step(self, accumulate: bool) -> StepTally | None:
        config = self.config
        meta = self.state_meta
        step_index = meta["step"]
        electrons = self.species["e"]
        ions = self.species["i"]
        ion_step = (step_index + 1) % config.ion_subcycle == 0
        redo_ions = self.ions_dirty or ((self.shape_order == 2 or self.weighted_particles) and (self.mcc is not None or self.multispecies is not None))
        redo_e = not self._e_predeposited
        n_bound = electrons.bound
        # v2.0.5: electron moments every K-th accumulated step (K = 1: every step, the v1.4-v2.0.4 behaviour);
        # the phase is anchored on the window's accumulated-step count, so a window reset restarts it
        moments = bool(accumulate) and self.diag_steps % self.moment_sample_interval == 0
        coulomb_step = config.coulomb_step(step_index)      # v2.4.0: every cycle_steps steps (False when off)
        # v2.5.0: the neutral sub-step runs every substep_steps PIC steps (its own graph variant)
        neutral_step = self.spatial_on and (step_index + 1) % config.neutrals_spatial.substep_steps == 0   # type: ignore[union-attr]
        sort_step = self.particle_sort_interval > 0 and (step_index + 1) % self.particle_sort_interval == 0
        use_step_graph = self.step_graph and (self.prod_ecsim is None or self.prod_ecsim._has_warm_start)
        if sort_step and use_step_graph and self._fast_append is not None and (self.steps_since_sync + 1 >= self.sync_interval):
            # Defer sync-boundary cell-sort to _sync() so it runs on compacted N_alive instead of full capacity
            sort_step = False
            self._defer_sync_sort = True
        update_precond = (
            self.prod_ecsim is None
            or self.prod_ecsim.precond_update_interval <= 1
            or (step_index % self.prod_ecsim.precond_update_interval == 0)
        )
        ecdi_step = (
            self.local_ecdi is not None
            and (step_index % self.local_ecdi.config.update_interval_steps == 0)
        )
        record_telemetry = (
            self.telemetry_ring is not None
            and (neutral_step or (self.steps_since_sync + 1 >= self.sync_interval))
        )
        if use_step_graph:
            self._step_graph_launch(ion_step, redo_ions, accumulate, moments, coulomb_step, neutral_step, sort_step, redo_e, update_precond, ecdi_step, record_telemetry)
        else:
            self._launch_step(ion_step, redo_ions, accumulate, moments=moments, fixed_shape=False, coulomb_step=coulomb_step,
                              neutral_step=neutral_step, sort_step=sort_step, redo_e=redo_e, update_precond=True, ecdi_step=ecdi_step,
                              record_telemetry=record_telemetry)
        if self.device_direct is not None and self.steps_since_sync + 1 >= self.sync_interval:
            self.device_direct.queue_residual_check()  # read and enforced in _sync (outside the captured step)
        if self.prod_ecsim is not None and use_step_graph and self.steps_since_sync + 1 >= self.sync_interval:
            self.prod_ecsim.queue_residual_check()     # exact FP64 true residual verified & self-healed in _sync
            self._ecsim_res_queued = True

        # host bookkeeping: no device reads; the bounds are upper limits on the slots in use
        self.ions_dirty = ion_step   # ions are frozen between subcycle pushes; a push dirties the ion charge
        self._e_predeposited = (self.mixed_precision_active and not self.stretched_active) or (
            self._super_bridge is not None and (use_step_graph or n_bound > 0)
        )
        if self.mcc is not None and n_bound:
            births = birth_bound(n_bound, self.ionization_probability)
            electrons.bound = min(electrons.bound + births, electrons.capacity)
            ions.bound = min(ions.bound + births, ions.capacity)
        if self.multispecies is not None:
            mi_i = birth_bound(n_bound, self.multispecies.direct_probability) if n_bound else 0
            mi_e = 3 * mi_i + (max(64, ions.bound // 50) if ion_step else 0)
            electrons.bound = min(electrons.bound + mi_e, electrons.capacity)
            ions.bound = min(ions.bound + mi_i, ions.capacity)
        if self.emission_enabled:
            electrons.bound = min(electrons.bound + self.max_inject_per_step, electrons.capacity)
        if self.see_active:
            electrons.bound = min(electrons.bound + see_birth_bound(n_bound), electrons.capacity)
        meta["step"] = step_index + 1
        meta["time_s"] = meta["step"] * config.dt_s
        if accumulate:
            self.diag_steps += 1
            if moments:
                self.moment_samples += 1
            if neutral_step:
                self.neutral_model.neutral_samples += 1
        self.steps_since_sync += 1
        if self.steps_since_sync >= self.sync_interval:
            return self._sync()
        return None

    def _step_graph_launch(self, ion_step: bool, redo_ions: bool, accumulate: bool, moments: bool, coulomb_step: bool = False,
                           neutral_step: bool = False, sort_step: bool = False, redo_e: bool = True, update_precond: bool = True,
                           ecdi_step: bool = False, record_telemetry: bool = False) -> None:
        """Replay (capturing on first use) the CUDA graph of this step variant for the current particle arrays."""

        electrons = self.species["e"]
        ions = self.species["i"]
        e_f32_ptr = electrons.r_f32.ptr if electrons.r_f32 is not None else 0
        key = (ion_step, redo_ions, redo_e, accumulate, moments, coulomb_step, neutral_step, sort_step, update_precond, ecdi_step, record_telemetry, electrons.r.ptr, e_f32_ptr, ions.r.ptr, electrons.capacity, ions.capacity)
        graph = self.step_graphs.get(key)
        if graph is None:
            if not self.step_graphs:
                import sys

                wp.load_module(module=sys.modules[__name__], device=self.device)   # no module loads inside a capture
                if self.cut_cell_wall is not None:
                    from . import cut_cell_wall_gpu, sputtering, warp_see

                    wp.load_module(module=warp_see, device=self.device)
                    wp.load_module(module=sputtering, device=self.device)
                    wp.load_module(module=cut_cell_wall_gpu, device=self.device)
                if self.telemetry_ring is not None:
                    from . import async_sync

                    wp.load_module(module=async_sync, device=self.device)
                if self.stretched_active:
                    from . import bspline_tsc, magnetized_pusher, stretched_mesh, warp_stretched_kernels

                    wp.load_module(module=bspline_tsc, device=self.device)
                    wp.load_module(module=magnetized_pusher, device=self.device)
                    wp.load_module(module=stretched_mesh, device=self.device)
                    wp.load_module(module=warp_stretched_kernels, device=self.device)
                if self._super_bridge is not None:
                    from . import warp_super_particle_bridge

                    wp.load_module(module=warp_super_particle_bridge, device=self.device)
                if self.ion_mcc is not None:
                    wp.load_module(module=warp_ion_mcc, device=self.device)
                if self.see_active or self.sputter is not None:
                    from . import warp_see

                    wp.load_module(module=warp_see, device=self.device)
                if self.local_ecdi is not None:
                    from . import ecdi_closure

                    wp.load_module(module=ecdi_closure, device=self.device)
                if self.sputter is not None:
                    from . import sputtering

                    wp.load_module(module=sputtering, device=self.device)
                if self.coulomb is not None:
                    from . import warp_coulomb

                    wp.load_module(module=warp_coulomb, device=self.device)
                if self.spatial_on:
                    from . import warp_neutrals

                    wp.load_module(module=warp_neutrals, device=self.device)
                if self.multispecies is not None:
                    from . import warp_multispecies

                    wp.load_module(module=warp_multispecies, device=self.device)
                if self._fast_append is not None:
                    from . import warp_fast_append

                    wp.load_module(module=warp_fast_append, device=self.device)
                if self.shape_order == 2:
                    from . import bspline_tsc

                    wp.load_module(module=bspline_tsc, device=self.device)
                if self.pusher_mode_int != 0:
                    from . import magnetized_pusher

                    wp.load_module(module=magnetized_pusher, device=self.device)
                if self.mixed_precision_active:
                    from . import warp_mixed_precision, warp_prod_fp32

                    wp.load_module(module=warp_mixed_precision, device=self.device)
                    wp.load_module(module=warp_prod_fp32, device=self.device)
                if self.prod_ecsim is not None:
                    from . import warp_ecsim_step, warp_poisson_ecsim_mg

                    wp.load_module(module=warp_poisson_ecsim_mg, device=self.device)
                    wp.load_module(module=warp_ecsim_step, device=self.device)
            profile, self.profile = self.profile, None
            try:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._launch_step(ion_step, redo_ions, accumulate, moments=moments, fixed_shape=True, coulomb_step=coulomb_step,
                                      neutral_step=neutral_step, sort_step=sort_step, redo_e=redo_e, update_precond=update_precond,
                                      ecdi_step=ecdi_step, record_telemetry=record_telemetry)
            finally:
                self.profile = profile
            graph = capture.graph
            self.step_graphs[key] = graph
            self.graph_captures += 1
            self.step_graph_active = True
        wp.capture_launch(graph)
        self._mark("graph-step")

    def _launch_cut_cell_see_stage(
        self,
        species: DeviceSpecies,
        slot: int,
        dim: int,
        *,
        is_ion: bool,
        accumulate: bool,
        species_dt: float,
    ) -> None:
        """Graph-capturable T3.5 analytic cut-cell ray-cone SEE emission stage."""
        if dim <= 0 or self.cut_cell_wall is None:
            return
        config = self.config
        grid = self.masks.grid
        geometry = grid.geometry
        dev = self.device
        electrons = self.species["e"]
        hit = self.see_hit_i if is_ion else self.see_hit_e
        sp = self.ion if is_ion else self.electron
        emitted_slot = STATS_SEE_ION_EMITTED if is_ion else STATS_SEE_EMITTED
        ec_g = 2 if ((not is_ion) and self.exact_ecsim_active) else (1 if self.ec_gather_active else 0)
        has_q = 1 if (is_ion and getattr(self, "_has_ion_charge_states", False) and species.charge_state is not None) else 0
        q_arr = species.charge_state if species.charge_state is not None else self.dummy_i32

        wp.launch(
            cut_cell_prepare_rays_kernel,
            dim=padded_dim(dim, PARTICLE_BLOCK),
            block_dim=PARTICLE_BLOCK,
            inputs=[
                species.r, species.z, species.vr, species.vt, species.vz,
                hit, self.slots, slot, q_arr, has_q,
                self.e_r, self.e_z, self.b_r, self.b_z,
                self.phi, self.tsc_fold_map, ec_g, self.shape_order, self.pusher_mode_int,
                grid.dr_m, grid.dz_m, geometry.z_min_m, self.nr, self.nz,
                sp.charge_c, sp.mass_kg, species_dt, dim, 1,
                self._cc_r0, self._cc_z0, self._cc_r1, self._cc_z1,
                self._cc_vr, self._cc_vt, self._cc_vz, self._cc_ex, self._cc_ez,
            ],
            device=dev,
        )
        wp.launch(
            cut_cell_set_seed_kernel,
            dim=1,
            inputs=[self.seed_table, SEED_STREAMS, 4, self.step_counter, self.cut_cell_wall.d_seed],
            device=dev,
        )
        self.cut_cell_wall.launch_step(
            self._cc_r0, self._cc_z0, self._cc_r1, self._cc_z1,
            self._cc_vr, self._cc_vt, self._cc_vz,
            dim,
            sputter_mass_kg=sp.mass_kg,
            see_primary_mass_kg=sp.mass_kg,
            base_weight=config.macro_weight,
            weight_mult=species.weight_mult if self.weighted_particles else None,
            accumulate_sputter=False,
            run_see=(not is_ion),
            force_see_emit=False,
            emit_on_conductor=False,
        )
        see_cfg = config.see
        assert see_cfg is not None
        thermal_speed = sqrt(EV_J * see_cfg.emission_temperature_ev / ELECTRON_MASS_KG)
        wp.launch(
            cut_cell_see_tally_kernel,
            dim=padded_dim(dim, PARTICLE_BLOCK),
            block_dim=PARTICLE_BLOCK,
            inputs=[
                self.cut_cell_wall.d_hit,
                self.cut_cell_wall.d_r_hit,
                self.cut_cell_wall.d_z_hit,
                self.cut_cell_wall.d_nr,
                self.cut_cell_wall.d_nz,
                self.cut_cell_wall.d_mat_id,
                self.cut_cell_wall.d_see_count,
                self.cut_cell_wall.d_see_yield,
                self._cc_ex,
                self._cc_ez,
                self._cc_r0,
                self._cc_z0,
                species.weight_mult,
                1 if self.weighted_particles else 0,
                1 if is_ion else 0,
                float(see_cfg.ion_induced_yield),
                int(see_cfg.max_emitted_per_impact),
                1 if see_cfg.enforce_space_charge_limit else 0,
                float(see_cfg.space_charge_limit_yield),
                self.seed_table,
                self.step_counter,
                grid.dr_m, grid.dz_m, geometry.z_min_m, self.nr, self.nz,
                self.plasma_node,
                FIXED_POINT_SCALE,
                self.acc_wall,
                self.stats,
                1 if accumulate else 0,
                self.d_see_e,
                dim,
                self.see_count,
            ],
            device=dev,
        )
        wp.utils.array_scan(self.see_count[:dim], self.see_offsets[:dim], inclusive=False)
        wp.launch(
            cut_cell_see_spawn_kernel,
            dim=padded_dim(dim, PARTICLE_BLOCK),
            block_dim=PARTICLE_BLOCK,
            inputs=[
                self._cc_r0, self._cc_z0,
                self.cut_cell_wall.d_r_hit, self.cut_cell_wall.d_z_hit,
                self.cut_cell_wall.d_nr, self.cut_cell_wall.d_nz,
                self.cut_cell_wall.d_see_r, self.cut_cell_wall.d_see_z,
                self.cut_cell_wall.d_see_vr, self.cut_cell_wall.d_see_vt, self.cut_cell_wall.d_see_vz,
                self.cut_cell_wall.d_see_component,
                self.see_count, self.see_offsets, self.slots, electrons.capacity,
                grid.dr_m, grid.dz_m, geometry.z_min_m, self.nr, self.nz,
                self.plasma_cell,
                self.cut_cell_wall.nudge_m, thermal_speed, 1 if is_ion else 0,
                self.seed_table, self.step_counter,
                electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags,
                species.weight_mult, electrons.weight_mult, 1 if self.weighted_particles else 0,
                self.stats, emitted_slot, ELECTRON_MASS_KG * config.macro_weight,
                1 if accumulate else 0, self.d_see_energy, dim,
            ],
            device=dev,
        )
        wp.launch(
            cut_cell_see_commit_kernel,
            dim=1,
            inputs=[self.see_count, self.see_offsets, self.slots, dim, electrons.capacity],
            device=dev,
        )

    def _launch_step(self, ion_step: bool, redo_ions: bool, accumulate: bool, *, moments: bool | None = None, fixed_shape: bool,
                     coulomb_step: bool = False, neutral_step: bool = False, sort_step: bool = False, redo_e: bool = True,
                     update_precond: bool = True, ecdi_step: bool = False, record_telemetry: bool = False) -> None:
        """Issue every device operation of one step.

        With ``fixed_shape`` the launch dimensions are the array capacities and nothing
        depends on host-side counts (all kernels guard on the device slot counts and
        flags), so the sequence can be captured into a CUDA graph and replayed; without
        it the dimensions are the host upper bounds (v1.0-v1.3 behaviour).  Both paths
        run the same kernels with the same device-side seeds and injection control.

        ``moments`` (v2.0.5) says whether this accumulated step deposits the electron moments
        (``None``: whenever ``accumulate``).  In the captured path the window-diagnostic branch
        runs on the side stream (fork after the charge deposits, join before the push).
        """

        config = self.config
        grid = self.masks.grid
        dev = self.device
        dt = config.dt_s
        electrons = self.species["e"]
        ions = self.species["i"]
        mcc = self.mcc
        e_dim = electrons.capacity if fixed_shape else electrons.bound
        i_dim = ions.capacity if fixed_shape else ions.bound
        if moments is None:
            moments = bool(accumulate)

        self._mark("other")
        self._deposit(electrons, 0, self.acc_e, self.q_e, self.electron.charge_c * config.macro_weight, redo=redo_e, dim=e_dim)
        # Ions are frozen between subcycle pushes; births are added incrementally
        # (exact integer accumulation), so a full redeposit is only needed after a push.
        self._deposit(ions, 1, self.acc_i, self.q_i, self.ion.charge_c * config.macro_weight, redo=redo_ions, dim=i_dim)
        self._mark("deposit")

        e_fp32_primary = bool(self._e_fp32_active and self._super_bridge is not None and electrons.r_f32 is not None)

        def window_branch() -> None:
            # density accumulators from this step's deposits and (every K-th accumulated step) the electron moments at
            # the pre-push positions / velocities: independent of the field solve, so it can overlap the Poisson chain
            wp.launch(abs_axpy_kernel, dim=self.node_count, inputs=[self.d_n_e, self.inverse_volume, self.q_e], device=dev)
            wp.launch(abs_axpy_kernel, dim=self.node_count, inputs=[self.d_n_i, self.inverse_volume, self.q_i], device=dev)
            if moments and e_dim:
                if self.stretched_active:
                    from .warp_stretched_kernels import deposit_moment_stretched_kernel

                    sm = self._stretched_mesh
                    wp.launch(
                        deposit_moment_stretched_kernel,
                        dim=e_dim,
                        inputs=[
                            electrons.r, electrons.z, electrons.alive_flags, self.slots, 0,
                            electrons.vr, electrons.vt, electrons.vz,
                            sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
                            sm.r_max, sm.z_min, sm.z_max,
                            sm.r_kind, sm.r_strength, sm.r_anchor,
                            sm.z_kind, sm.z_strength, sm.z_anchor,
                            self.nr, self.nz,
                            self.d_w, self.d_vr, self.d_vt, self.d_vz, self.d_v2,
                            electrons.weight_mult, 1 if self.weighted_particles else 0,
                        ],
                        device=dev,
                    )
                elif e_fp32_primary:
                    wp.launch(deposit_moment_f32_kernel, dim=e_dim,
                              inputs=[electrons.r_f32, electrons.z_f32, electrons.alive_flags, self.slots, 0,
                                      electrons.vr_f32, electrons.vt_f32, electrons.vz_f32,
                                      grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                                      self.d_w, self.d_vr, self.d_vt, self.d_vz, self.d_v2,
                                      electrons.weight_mult, 1 if self.weighted_particles else 0], device=dev)
                else:
                    wp.launch(deposit_moment_kernel, dim=e_dim,
                              inputs=[electrons.r, electrons.z, electrons.alive_flags, self.slots, 0, electrons.vr, electrons.vt, electrons.vz,
                                      grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                                      self.d_w, self.d_vr, self.d_vt, self.d_vz, self.d_v2,
                                      electrons.weight_mult, 1 if self.weighted_particles else 0], device=dev)

        forked = False
        if accumulate:
            if fixed_shape and self.side_stream is not None:
                # fork: the side stream waits for everything issued so far on the capture stream (the deposits)
                main_stream = wp.get_stream(dev)
                self.side_stream.wait_stream(main_stream, self.fork_event)
                with wp.ScopedStream(self.side_stream, sync_enter=False, sync_exit=False):
                    window_branch()
                forked = True
                self.diagnostic_forks += 1
            else:
                window_branch()
                self._mark("window")
        if self.prod_ecsim is not None:
            if self.exact_ecsim_active and e_fp32_primary and e_dim:
                self._sync_electron_f32_to_f64(dim=e_dim)
            if fixed_shape:
                if self.prod_ecsim.use_mass_matrix:
                    raise PIC2DValidationError("the matrix-free mass-matrix ECsim solve cannot be step-graph-captured")
                if self.exact_ecsim_active:
                    self.prod_ecsim.solve_exact_ecsim_mg_sequence(
                        electrons,
                        self.slots,
                        e_dim,
                        self.b_r,
                        self.b_z,
                        self.q_e,
                        self.q_i,
                        self.ratio,
                        self.surface,
                        self.electron.charge_c,
                        self.electron.mass_kg,
                        self.electron.macro_weight,
                        dt,
                        self.phi,
                        weighted=self.weighted_particles,
                        update_precond=update_precond,
                    )
                else:
                    self.prod_ecsim.solve_modified_mg_sequence(
                        self.q_e, self.q_i, self.ratio, self.surface, self.ecsim_chi_scale, self.phi,
                        update_precond=update_precond,
                    )
                iterations = self.prod_ecsim.fixed_iterations
            elif self.exact_ecsim_active:
                iterations, _, _ = self.prod_ecsim.solve_exact_ecsim(
                    electrons,
                    self.slots,
                    e_dim,
                    self.b_r,
                    self.b_z,
                    self.q_e,
                    self.q_i,
                    self.ratio,
                    self.surface,
                    self.electron.charge_c,
                    self.electron.mass_kg,
                    self.electron.macro_weight,
                    dt,
                    self.phi,
                    weighted=self.weighted_particles,
                )
            else:
                iterations, _, _ = self.prod_ecsim.solve_modified_mg(
                    self.q_e, self.q_i, self.ratio, self.surface, self.ecsim_chi_scale, self.phi
                )
        elif self.gpu_poisson is not None:
            if fixed_shape:
                raise PIC2DValidationError("the PCG field solve has a host convergence loop and cannot be graph-captured")
            if self.ecsim_active:
                self.gpu_poisson.update_ecsim(self.q_e, self.ecsim_chi_scale)
            iterations, _, _ = self.gpu_poisson.solve(self.q_e, self.q_i, self.surface, self.phi)
        elif self.device_direct is not None:
            if fixed_shape:
                self.device_direct.solve_sequence(self.q_e, self.q_i, self.surface, self.phi)   # raw launches inside the capture
            else:
                self.device_direct.solve(self.q_e, self.q_i, self.surface, self.phi)
            iterations = 0
        else:
            if fixed_shape:
                raise PIC2DValidationError("the host field solve cannot be graph-captured")
            wp.launch(host_source_kernel, dim=self.node_count, inputs=[self.q_e, self.q_i, self.ratio, self.surface, self.source_dev], device=dev)
            source = self.source_dev.numpy().reshape(grid.node_shape)
            self._record_d2h_bytes(self.node_count * 8)
            result = self.host_poisson.solve(source, self._active_potentials)  # type: ignore[union-attr]
            iterations = result.diagnostics.iterations
            wp.copy(self.phi, wp.array(result.phi_v.ravel(), dtype=wp.float64, device=dev))
            self.sync_count += 1
        self.last_iterations = iterations
        self._mark("poisson")
        if self.stretched_active:
            from .warp_stretched_kernels import efield_stretched_kernel

            sm = self._stretched_mesh
            wp.launch(
                efield_stretched_kernel,
                dim=self.node_count,
                inputs=[self.phi, self.code_r, self.code_z, sm.r_nodes, sm.z_nodes, self.nz, self.e_r, self.e_z],
                device=dev,
            )
        else:
            wp.launch(efield_kernel, dim=self.node_count, inputs=[self.phi, self.code_r, self.code_z, grid.dr_m, grid.dz_m, self.nz, self.e_r, self.e_z], device=dev)
        if self.local_ecdi is not None and ecdi_step:
            self.local_ecdi.launch(
                self.q_e,
                self._inv_shape_vol_dev,
                self.e_r,
                self.e_z,
                self.b_r,
                self.b_z,
                self.plasma_node,
                do_relax=True,
            )
        wp.launch(peak_density_kernel, dim=self.node_count, inputs=[self.q_e, self.inverse_volume, self.omega_pe_gate_min_charge_c, self.stats, STATS_PEAK_DENSITY, STATS_PEAK_DENSITY_RESOLVED],
                  device=dev)

        if accumulate:
            wp.launch(axpy_kernel, dim=self.node_count, inputs=[self.d_phi, 1.0, self.phi], device=dev)
        if forked:
            # join: the push overwrites the positions / velocities the moment deposition reads
            wp.get_stream(dev).wait_stream(self.side_stream, self.join_event)
        self._mark("field+diag")

        geometry = grid.geometry
        model = self.neutral_model
        recycle_cell = model.recycle if self.spatial_on else self.dummy_i64
        recycle_units = 0
        if self.spatial_on and config.neutrals_spatial.wall_recycling:   # type: ignore[union-attr]
            # integer units of W / 2**20 (exact, order-independent accumulation)
            recycle_units = int(round(config.neutrals_spatial.recombination_coefficient * SINK_FIXED_POINT))   # type: ignore[union-attr]
        use_fp32_push = self.mixed_precision_active and not self.stretched_active
        if use_fp32_push:
            from .warp_prod_fp32 import (
                cast_dynamic_fields_f64_to_f32_kernel,
                copy_slot_kernel,
                fused_push_deposit_fp32_prod_kernel,
            )

            wp.launch(
                cast_dynamic_fields_f64_to_f32_kernel,
                dim=self.node_count,
                inputs=[self.phi, self.e_r, self.e_z, self.phi_f32, self.e_r_f32, self.e_z_f32],
                device=dev,
            )
            # Zero electron charge accumulator so surviving electrons fuse next-step deposit right inside push!
            self.acc_e.zero_()
            wp.launch(copy_slot_kernel, dim=1, inputs=[self.slots, 0, self._e_push_slots], device=dev)
        use_super_e = self._super_bridge is not None and e_dim > 0
        if use_super_e:
            self._super_bridge.launch_fused_electron_step(
                self,
                fixed_shape=fixed_shape,
                fuse_deposit=True,
                flush_wall_charge=False,
            )
        for slot, (species, particles, dim) in enumerate(((self.electron, electrons, e_dim), (self.ion, ions, i_dim))):
            is_electron = slot == 0
            if dim == 0 or (not is_electron and not ion_step) or (is_electron and use_super_e):
                continue
            species_dt = dt if is_electron else dt * config.ion_subcycle
            if self.stretched_active:
                from .warp_stretched_kernels import push_stretched_kernel

                sm = self._stretched_mesh
                wp.launch(
                    push_stretched_kernel,
                    dim=padded_dim(dim, PARTICLE_BLOCK),
                    block_dim=PARTICLE_BLOCK,
                    inputs=[
                        particles.r, particles.z, particles.vr, particles.vt, particles.vz, particles.alive_flags, particles.charge_state,
                        self.e_r, self.e_z, self.b_r, self.b_z,
                        sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
                        sm.r_max, sm.z_min, sm.z_max,
                        sm.r_kind, sm.r_strength, sm.r_anchor,
                        sm.z_kind, sm.z_strength, sm.z_anchor,
                        self.nr, self.nz, self.plasma_cell, self.top_cell, self.plasma_node, self.slots, slot,
                        species.charge_c, species.mass_kg, species.macro_weight, species_dt, FIXED_POINT_SCALE,
                        wp.int64(1 if species.charge_c > 0 else -1), self.acc_wall,
                        self.stats, STATS_E_COUNTS if is_electron else STATS_I_COUNTS,
                        STATS_E_ENERGY if is_electron else STATS_I_ENERGY, 1 if accumulate else 0,
                        self.d_wall_e if is_electron else self.d_wall_i,
                        self.d_wall_e_energy if is_electron else self.d_wall_i_energy,
                        self.d_exit_e if is_electron else self.d_exit_i,
                        1 if self.has_plume else 0, geometry.z_max_m, geometry.max_radius_m, geometry.exit_radius_m,
                        STATS_E_PZ if is_electron else STATS_I_PZ, STATS_BODY_FACE_E if is_electron else STATS_BODY_FACE_I,
                        0 if is_electron else 1, self.d_side_e if is_electron else self.d_side_i, self.d_theta_i, self.d_iedf_i,
                        IEDF_BINS / self.iedf_max_ev, THETA_BINS / 90.0,
                        self.see_hit_e if is_electron else self.see_hit_i,
                        recycle_cell, 0 if is_electron else recycle_units,
                        self.phi, 2 if (is_electron and self.exact_ecsim_active) else (1 if self.ec_gather_active else 0),
                        self.tsc_fold_map, self.shape_order,
                        self.pusher_mode_int, self.max_sub_omega_ce_dt, self.max_substeps,
                        particles.weight_mult, 1 if self.weighted_particles else 0,
                        STATS_E_WCOUNTS if is_electron else STATS_I_WCOUNTS,
                    ],
                    device=dev,
                )
            elif use_fp32_push:
                wp.launch(
                    fused_push_deposit_fp32_prod_kernel,
                    dim=padded_dim(dim, PARTICLE_BLOCK),
                    block_dim=PARTICLE_BLOCK,
                    inputs=[
                        particles.r, particles.z, particles.vr, particles.vt, particles.vz, particles.alive_flags, particles.charge_state,
                        self.e_r_f32, self.e_z_f32, self.b_r_f32, self.b_z_f32,
                        wp.float32(grid.dr_m), wp.float32(grid.dz_m), wp.float32(geometry.z_min_m), wp.float32(geometry.domain_z_max_m),
                        self.nr, self.nz, self.plasma_cell, self.plasma_node, self.slots, slot,
                        species.charge_c, species.mass_kg, species.macro_weight, species_dt, FIXED_POINT_SCALE,
                        wp.int64(1 if species.charge_c > 0 else -1), self.acc_wall,
                        self.stats, STATS_E_COUNTS if is_electron else STATS_I_COUNTS,
                        STATS_E_ENERGY if is_electron else STATS_I_ENERGY, 1 if accumulate else 0,
                        self.d_wall_e if is_electron else self.d_wall_i,
                        self.d_wall_e_energy if is_electron else self.d_wall_i_energy,
                        self.d_exit_e if is_electron else self.d_exit_i,
                        1 if self.has_plume else 0, wp.float32(geometry.z_max_m), wp.float32(geometry.max_radius_m), wp.float32(geometry.exit_radius_m),
                        STATS_E_PZ if is_electron else STATS_I_PZ, STATS_BODY_FACE_E if is_electron else STATS_BODY_FACE_I,
                        0 if is_electron else 1, self.d_side_e if is_electron else self.d_side_i, self.d_theta_i, self.d_iedf_i,
                        IEDF_BINS / self.iedf_max_ev, THETA_BINS / 90.0,
                        self.see_hit_e if is_electron else self.see_hit_i,
                        recycle_cell, 0 if is_electron else recycle_units,
                        self.phi_f32, 2 if (is_electron and self.exact_ecsim_active) else (1 if self.ec_gather_active else 0),
                        self.tsc_fold_map, self.shape_order,
                        self.pusher_mode_int, wp.float32(self.max_sub_omega_ce_dt), self.max_substeps,
                        particles.weight_mult, 1 if self.weighted_particles else 0,
                        1 if is_electron else 0, self.acc_e,
                        STATS_PZ_IMPULSE, STATS_PZ_ELECTRIC,
                        STATS_E_WCOUNTS if is_electron else STATS_I_WCOUNTS,
                    ],
                    device=dev,
                )
            else:
                wp.launch(
                    push_kernel, dim=padded_dim(dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                    inputs=[particles.r, particles.z, particles.vr, particles.vt, particles.vz, particles.alive_flags, particles.charge_state,
                            self.e_r, self.e_z, self.b_r, self.b_z, grid.dr_m, grid.dz_m, geometry.z_min_m, geometry.domain_z_max_m,
                            self.nr, self.nz, self.plasma_cell, self.top_cell, self.plasma_node, self.slots, slot,
                            species.charge_c, species.mass_kg, species.macro_weight, species_dt, FIXED_POINT_SCALE,
                            wp.int64(1 if species.charge_c > 0 else -1), self.acc_wall,
                            self.stats, STATS_E_COUNTS if is_electron else STATS_I_COUNTS,
                            STATS_E_ENERGY if is_electron else STATS_I_ENERGY, 1 if accumulate else 0,
                            self.d_wall_e if is_electron else self.d_wall_i,
                            self.d_wall_e_energy if is_electron else self.d_wall_i_energy,
                            self.d_exit_e if is_electron else self.d_exit_i,
                            1 if self.has_plume else 0, geometry.z_max_m, geometry.max_radius_m, geometry.exit_radius_m,
                            STATS_E_PZ if is_electron else STATS_I_PZ, STATS_BODY_FACE_E if is_electron else STATS_BODY_FACE_I,
                            0 if is_electron else 1, self.d_side_e if is_electron else self.d_side_i, self.d_theta_i, self.d_iedf_i,
                            IEDF_BINS / self.iedf_max_ev, THETA_BINS / 90.0,
                            self.see_hit_e if is_electron else self.see_hit_i,
                            recycle_cell, 0 if is_electron else recycle_units,
                            self.phi, 2 if (is_electron and self.exact_ecsim_active) else (1 if self.ec_gather_active else 0),
                            self.tsc_fold_map, self.shape_order,
                            self.pusher_mode_int, self.max_sub_omega_ce_dt, self.max_substeps,
                            particles.weight_mult, 1 if self.weighted_particles else 0,
                            STATS_E_WCOUNTS if is_electron else STATS_I_WCOUNTS],
                    device=dev,
                )
        wp.launch(wall_int_to_charge_kernel, dim=self.node_count,
                  inputs=[self.acc_wall, ELEMENTARY_CHARGE_C * config.macro_weight / FIXED_POINT_SCALE, self.surface], device=dev)
        self._mark("push")

        if self.coulomb is not None and coulomb_step and (e_dim or i_dim):
            # v2.4.0 / T3.1: Coulomb collisions of the pushed populations (operator-split after fused super-kernel
            # when super_bridge is active; velocities only, so fused acc_e and frozen ion charge stay exact).
            c_e_dim = e_dim
            c_i_dim = i_dim
            if use_super_e and not fixed_shape and mcc is not None and e_dim > 0:
                extra_b = birth_bound(e_dim, self.ionization_probability)
                c_e_dim = min(e_dim + extra_b, electrons.capacity)
                c_i_dim = min(i_dim + extra_b, ions.capacity)
            self.coulomb.launch(
                electrons, ions, self.slots, self.seed_table, self.step_counter, c_e_dim, c_i_dim,
                dt * config.coulomb.cycle_steps, accumulate,
                use_fp32_electrons=e_fp32_primary,
            )  # type: ignore[union-attr]
            self._mark("coulomb")

        spatial_flag = 1 if self.spatial_on else 0
        density_cell = model.density if self.spatial_on else self.dummy_f64
        gas_moments = (model.drift_r, model.drift_t, model.drift_z, model.thermal) if self.spatial_on else (self.dummy_f64,) * 4
        if self.ion_mcc is not None and ion_step and i_dim:
            # v2.3.0: Xe+ - Xe CEX / MEX on the pushed ions (velocities only: the frozen ion charge stays valid), before
            # this step's births join (as the CPU reference); RNG stream 3 of the seed table; n_g device-resident
            ion_mcc = self.ion_mcc
            if self.stretched_active:
                sm = self._stretched_mesh
                sgrid = self.masks.stretched_grid
                ion_march_step = 0.5 * min(float(sgrid.min_dr_m), float(sgrid.min_dz_m))
                wp.launch(
                    ion_mcc_stretched_kernel, dim=padded_dim(i_dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                    inputs=[ions.r, ions.z, ions.vr, ions.vt, ions.vz, ions.alive_flags, self.slots, 1,
                            self.seed_table, SEED_STREAMS, 3, self.step_counter,
                            self.ion_probability, ion_mcc.nu_max, self.neutral_density_ctrl,
                            self.ion_table, self.ion_table_points, ion_mcc.table.energy_step_ev, ion_mcc.table.energy_max_ev,
                            self.ion.mass_kg, self.ion.mass_kg * config.macro_weight, ion_mcc.thermal_speed, ion_mcc.fast_speed_threshold,
                            self.neutral_shape, self.plasma_cell, 1 if self.has_plume else 0,
                            sm.r_nodes, sm.z_nodes,
                            sm.r_kind, sm.r_strength, sm.r_anchor,
                            sm.z_kind, sm.z_strength, sm.z_anchor,
                            sm.r_max, sm.z_min, sm.z_max, geometry.z_max_m, geometry.exit_radius_m,
                            ion_march_step, self.nr, self.nz, self.ion_march_limit,
                            self.stats, STATS_ION_MCC,
                            spatial_flag, density_cell, *gas_moments,
                            model.fast_flag if self.spatial_on else self.dummy_i32, *(model.fast_v if self.spatial_on else (self.dummy_f64,) * 3),
                            model.sink_cex if self.spatial_on else self.dummy_i64, int(SINK_FIXED_POINT), i_dim if self.spatial_on else 0],
                    device=dev,
                )
            else:
                wp.launch(
                    warp_ion_mcc.ion_mcc_kernel, dim=padded_dim(i_dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                    inputs=[ions.r, ions.z, ions.vr, ions.vt, ions.vz, ions.alive_flags, self.slots, 1,
                            self.seed_table, SEED_STREAMS, 3, self.step_counter,
                            self.ion_probability, ion_mcc.nu_max, self.neutral_density_ctrl,
                            self.ion_table, self.ion_table_points, ion_mcc.table.energy_step_ev, ion_mcc.table.energy_max_ev,
                            self.ion.mass_kg, self.ion.mass_kg * config.macro_weight, ion_mcc.thermal_speed, ion_mcc.fast_speed_threshold,
                            self.neutral_shape, self.plasma_cell, 1 if self.has_plume else 0,
                            grid.dr_m, grid.dz_m, geometry.z_min_m, geometry.z_max_m, geometry.exit_radius_m, self.nr, self.nz, self.ion_march_limit,
                            self.stats, STATS_ION_MCC,
                            # v2.5.0 spatial neutrals: per-cell fields, fast-neutral staging, CEX sink
                            spatial_flag, density_cell, *gas_moments,
                            model.fast_flag if self.spatial_on else self.dummy_i32, *(model.fast_v if self.spatial_on else (self.dummy_f64,) * 3),
                            model.sink_cex if self.spatial_on else self.dummy_i64, int(SINK_FIXED_POINT), i_dim if self.spatial_on else 0],
                    device=dev,
                )
            if self.spatial_on:
                # the CEX fast neutrals join the neutral population at F x W each
                model.launch_fast_hand_off(ions, self.slots, i_dim, config.neutrals_spatial.time_acceleration * config.macro_weight)   # type: ignore[union-attr]
            self._mark("ion-mcc")

        if (config.anomalous is not None or self.local_ecdi is not None) and e_dim and not use_super_e:
            # v1.4 hook: Bohm-type / Section B1 local ECDI scattering after the push, before the MCC
            dt_e_over_m = dt * ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG
            alpha_scalar = config.anomalous.alpha if config.anomalous is not None else 0.0
            bohm_mode = (1 if config.anomalous.rotation else 0) if config.anomalous is not None else 1
            alpha_2d = self.local_ecdi.d_alpha_node if self.local_ecdi is not None else self.dummy_f64
            use_alpha_2d = 1 if self.local_ecdi is not None else 0
            if self.stretched_active:
                from .warp_stretched_kernels import bohm_stretched_kernel

                sm = self._stretched_mesh
                wp.launch(
                    bohm_stretched_kernel,
                    dim=padded_dim(e_dim, PARTICLE_BLOCK),
                    block_dim=PARTICLE_BLOCK,
                    inputs=[
                        electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, self.slots,
                        self.seed_table, self.step_counter, self.b_r, self.b_z,
                        sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
                        sm.r_max, sm.z_min, sm.z_max,
                        sm.r_kind, sm.r_strength, sm.r_anchor,
                        sm.z_kind, sm.z_strength, sm.z_anchor,
                        self.nr, self.nz,
                        alpha_scalar * dt_e_over_m, self.stats, STATS_ANOMALOUS,
                        ELECTRON_MASS_KG * config.macro_weight, bohm_mode,
                        self.anomalous_alpha_z, 1 if self.anomalous_use_z else 0, dt_e_over_m,
                        electrons.weight_mult, 1 if self.weighted_particles else 0,
                        alpha_2d, use_alpha_2d,
                    ],
                    device=dev,
                )
            else:
                wp.launch(
                    bohm_kernel, dim=padded_dim(e_dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                    inputs=[electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, self.slots,
                            self.seed_table, self.step_counter, self.b_r, self.b_z, grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                            alpha_scalar * dt_e_over_m, self.stats, STATS_ANOMALOUS,
                            ELECTRON_MASS_KG * config.macro_weight, bohm_mode,
                            self.anomalous_alpha_z, 1 if self.anomalous_use_z else 0, dt_e_over_m,
                            electrons.weight_mult, 1 if self.weighted_particles else 0,
                            alpha_2d, use_alpha_2d],
                    device=dev,
                )

        if mcc is not None and e_dim and not use_super_e:
            ion_thermal = sqrt(1.380649e-23 * config.mcc.neutral_temperature_k / self.ion.mass_kg)  # type: ignore[union-attr]
            if self.stretched_active:
                from .warp_stretched_kernels import mcc_stretched_kernel, spawn_stretched_kernel

                sm = self._stretched_mesh
                wp.launch(
                    mcc_stretched_kernel,
                    dim=padded_dim(e_dim, PARTICLE_BLOCK),
                    block_dim=PARTICLE_BLOCK,
                    inputs=[
                        electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, self.slots, self.seed_table, self.step_counter,
                        self.probability, mcc.nu_max, self.neutral_density_ctrl,
                        self.table, self.table_points, mcc.table.energy_step_ev, mcc.table.energy_max_ev,
                        self.exc_thresholds, self.exc_count, STATS_EXC_LEVELS, mcc.table.thresholds_ev[-1], 8.7, ion_thermal,
                        self.ionize, self.sec[0], self.sec[1], self.sec[2], self.ionv[0], self.ionv[1], self.ionv[2],
                        self.stats, STATS_MCC, e_dim,
                        electrons.r, electrons.z, self.neutral_shape, 1 if self.has_plume else 0, geometry.z_max_m,
                        sm.r_nodes, sm.z_nodes, sm.r_max, sm.z_min, sm.z_max,
                        sm.r_kind, sm.r_strength, sm.r_anchor,
                        sm.z_kind, sm.z_strength, sm.z_anchor,
                        self.nr, self.nz, ELECTRON_MASS_KG * config.macro_weight,
                        self.ion.mass_kg * config.macro_weight, STATS_KE_BORN, STATS_PZ_BORN,
                        spatial_flag, density_cell, *gas_moments,
                        model.sink_iz if self.spatial_on else self.dummy_i64, model.sink_exc if self.spatial_on else self.dummy_i64,
                        model.branching_units if self.spatial_on else self.dummy_i64, int(SINK_FIXED_POINT),
                        1 if self.meta_on else 0, model.meta_density if self.spatial_on else self.dummy_f64,
                        self.meta_table, self.meta_points, mcc.table.energy_step_ev, mcc.table.energy_max_ev,
                        mcc.metastables.stepwise_threshold_ev if self.meta_on else 0.0, mcc.metastables.pool_energy_ev if self.meta_on else 0.0,
                        model.sink_miz if self.spatial_on else self.dummy_i64, model.sink_msuper if self.spatial_on else self.dummy_i64,
                        STATS_STEPWISE, STATS_SUPERELASTIC,
                        electrons.weight_mult, 1 if self.weighted_particles else 0,
                    ],
                    device=dev,
                )
                self._mark("mcc")
                if self.fast_atomic_append:
                    from .warp_fast_append import launch_atomic_spawn

                    launch_atomic_spawn(self, e_dim, accumulate=accumulate)
                else:
                    wp.utils.array_scan(self.ionize[:e_dim], self.offsets[:e_dim], inclusive=False)
                    wp.launch(
                        spawn_stretched_kernel,
                        dim=e_dim,
                        inputs=[
                            self.ionize, self.offsets, self.slots, electrons.capacity, ions.capacity, electrons.r, electrons.z,
                            self.sec[0], self.sec[1], self.sec[2], self.ionv[0], self.ionv[1], self.ionv[2],
                            electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, electrons.charge_state,
                            ions.r, ions.z, ions.vr, ions.vt, ions.vz, ions.alive_flags, ions.charge_state,
                            self.stats, STATS_OVERFLOW,
                            sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
                            sm.r_max, sm.z_min, sm.z_max,
                            sm.r_kind, sm.r_strength, sm.r_anchor,
                            sm.z_kind, sm.z_strength, sm.z_anchor,
                            self.nr, self.nz, FIXED_POINT_SCALE,
                            self.acc_i, 1 if accumulate else 0, self.d_ion,
                            electrons.weight_mult, ions.weight_mult, 1 if self.weighted_particles else 0,
                        ],
                        device=dev,
                    )
                    wp.launch(spawn_commit_kernel, dim=1, inputs=[self.ionize, self.offsets, self.slots, electrons.capacity, ions.capacity], device=dev)
            else:
                wp.launch(
                    mcc_kernel, dim=padded_dim(e_dim, PARTICLE_BLOCK), block_dim=PARTICLE_BLOCK,
                    inputs=[electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, self.slots, self.seed_table, self.step_counter,
                            self.probability, mcc.nu_max, self.neutral_density_ctrl,  # n_g0 x scale, device-resident (graph-safe); ceiling fixed
                            self.table, self.table_points, mcc.table.energy_step_ev, mcc.table.energy_max_ev,
                            self.exc_thresholds, self.exc_count, STATS_EXC_LEVELS, mcc.table.thresholds_ev[-1], 8.7, ion_thermal,
                            self.ionize, self.sec[0], self.sec[1], self.sec[2], self.ionv[0], self.ionv[1], self.ionv[2],
                            self.stats, STATS_MCC, e_dim,
                            electrons.r, electrons.z, self.neutral_shape, 1 if self.has_plume else 0, geometry.z_max_m,
                            grid.dr_m, grid.dz_m, geometry.z_min_m, self.nr, self.nz, ELECTRON_MASS_KG * config.macro_weight,
                            # v2.0.5: born-ledger tallies (ke_born_ions_j, pz_born) tile-reduced inside the MCC kernel
                            self.ion.mass_kg * config.macro_weight, STATS_KE_BORN, STATS_PZ_BORN,
                            # v2.5.0: spatial neutral fields + sinks, metastable channels
                            spatial_flag, density_cell, *gas_moments,
                            model.sink_iz if self.spatial_on else self.dummy_i64, model.sink_exc if self.spatial_on else self.dummy_i64,
                            model.branching_units if self.spatial_on else self.dummy_i64, int(SINK_FIXED_POINT),
                            1 if self.meta_on else 0, model.meta_density if self.spatial_on else self.dummy_f64,
                            self.meta_table, self.meta_points, mcc.table.energy_step_ev, mcc.table.energy_max_ev,
                            mcc.metastables.stepwise_threshold_ev if self.meta_on else 0.0, mcc.metastables.pool_energy_ev if self.meta_on else 0.0,
                            model.sink_miz if self.spatial_on else self.dummy_i64, model.sink_msuper if self.spatial_on else self.dummy_i64,
                            STATS_STEPWISE, STATS_SUPERELASTIC,
                            electrons.weight_mult, 1 if self.weighted_particles else 0],
                    device=dev,
                )
                self._mark("mcc")
                if self.fast_atomic_append:
                    from .warp_fast_append import launch_atomic_spawn

                    launch_atomic_spawn(self, e_dim, accumulate=accumulate)
                else:
                    wp.utils.array_scan(self.ionize[:e_dim], self.offsets[:e_dim], inclusive=False)
                    # v2.0.5: the spawn also deposits the born ion into the frozen ion charge (exact int64 add, so q_i is
                    # bitwise the former separate deposit) and into the ionisation-rate window map; the three strided
                    # born-ledger sums + single-thread adds and the two born flag passes of v1.x-v2.0.4 are gone
                    wp.launch(
                        spawn_kernel, dim=e_dim,
                        inputs=[self.ionize, self.offsets, self.slots, electrons.capacity, ions.capacity, electrons.r, electrons.z,
                                self.sec[0], self.sec[1], self.sec[2], self.ionv[0], self.ionv[1], self.ionv[2],
                                electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, electrons.charge_state,
                                ions.r, ions.z, ions.vr, ions.vt, ions.vz, ions.alive_flags, ions.charge_state,
                                self.stats, STATS_OVERFLOW,
                                grid.dr_m, grid.dz_m, geometry.z_min_m, self.nr, self.nz, FIXED_POINT_SCALE,
                                self.acc_i, 1 if accumulate else 0, self.d_ion,
                                electrons.weight_mult, ions.weight_mult, 1 if self.weighted_particles else 0],
                        device=dev,
                    )
                    wp.launch(spawn_commit_kernel, dim=1, inputs=[self.ionize, self.offsets, self.slots, electrons.capacity, ions.capacity], device=dev)
        if self.multispecies is not None and (e_dim or i_dim):
            self.multispecies.launch(
                self, electrons, ions, e_dim, i_dim,
                ion_step=ion_step, accumulate=accumulate,
            )
        self._mark("spawn")

        if (use_super_e or e_fp32_primary) and (self.emission_enabled or self.see_active):
            wp.launch(copy_slot_scalar_kernel, dim=1, inputs=[self.slots, 0, self._super_tail_slot], device=dev)

        if self.emission_enabled:
            # v1.4: injection count and carry live on the device (fixed launch shape); v2.0: so does the rate
            r_nodes_host = self.masks.stretched_grid.r_nodes if self.stretched_active else grid.r_m
            dz_exit = float(self.masks.stretched_grid.dz_cells[-1]) if self.stretched_active else grid.dz_m
            r_max = r_nodes_host[self.masks.top_plasma_cell[self.nz - 1] + 1]
            thermal = sqrt(EV_J * config.emission_temperature_ev / ELECTRON_MASS_KG)
            cathode = config.cathode
            if cathode is None:
                mode, r_in2, r_span2, z_start, z_span = 0, 0.0, 0.0, 0.0, 0.0
            else:
                mode = 1
                r_in2 = cathode.r_inner_m**2
                r_span2 = cathode.r_outer_m**2 - cathode.r_inner_m**2
                z_start, z_span = cathode.z_start_m, cathode.z_end_m - cathode.z_start_m
            wp.launch(inject_control_kernel, dim=1, inputs=[self.inject_ctrl, self.stats, STATS_INJECTED], device=dev)
            wp.launch(inject_kernel, dim=self.max_inject_per_step,
                      inputs=[self.seed_table, self.step_counter, self.inject_ctrl, self.slots, electrons.capacity, float(r_max),
                              geometry.domain_z_max_m, dz_exit, thermal, electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                              electrons.alive_flags, electrons.charge_state, self.stats, STATS_KE_INJECTED, ELECTRON_MASS_KG * config.macro_weight, STATS_OVERFLOW,
                              mode, r_in2, r_span2, z_start, z_span, STATS_PZ_INJECTED, electrons.weight_mult],
                      device=dev)
            wp.launch(add_injected_slots_kernel, dim=1, inputs=[self.slots, self.inject_ctrl], device=dev)
            wp.launch(carry_kernel, dim=1, inputs=[self.inject_ctrl, self.stats, STATS_CARRY], device=dev)
        if self.sputter is not None and ion_step and i_dim:
            # Section B2 / T3.5: tally ceramic channel sputtering BEFORE SEE clears see_hit_i; clear flag ourselves if ion SEE is off.
            if self.cut_cell_wall is not None:
                has_q_i = 1 if (getattr(self, "_has_ion_charge_states", False) and ions.charge_state is not None) else 0
                q_arr_i = ions.charge_state if ions.charge_state is not None else self.dummy_i32
                wp.launch(
                    cut_cell_prepare_rays_kernel,
                    dim=padded_dim(i_dim, PARTICLE_BLOCK),
                    block_dim=PARTICLE_BLOCK,
                    inputs=[
                        ions.r, ions.z, ions.vr, ions.vt, ions.vz,
                        self.see_hit_i, self.slots, 1, q_arr_i, has_q_i,
                        self.e_r, self.e_z, self.b_r, self.b_z,
                        self.phi, self.tsc_fold_map, (1 if self.ec_gather_active else 0),
                        self.shape_order, self.pusher_mode_int,
                        grid.dr_m, grid.dz_m, geometry.z_min_m, self.nr, self.nz,
                        self.ion.charge_c, self.ion.mass_kg, dt * config.ion_subcycle,
                        i_dim, (0 if self.see_ion_induced else 1),
                        self._cc_r0, self._cc_z0, self._cc_r1, self._cc_z1,
                        self._cc_vr, self._cc_vt, self._cc_vz, self._cc_ex, self._cc_ez,
                    ],
                    device=dev,
                )
                self.cut_cell_wall.launch_intersect_and_sputter(
                    self._cc_r0, self._cc_z0, self._cc_r1, self._cc_z1,
                    self._cc_vr, self._cc_vt, self._cc_vz,
                    i_dim,
                    mass_kg=self.ion.mass_kg,
                    base_weight=config.macro_weight,
                    weight_mult=ions.weight_mult if self.weighted_particles else None,
                    accumulate_sputter=True,
                )
                wp.launch(
                    cut_cell_sync_sputter_cols_kernel,
                    dim=self.nz,
                    inputs=[
                        self.cut_cell_wall.d_bin_eroded_vol_m3,
                        self.cut_cell_wall.d_bin_impacts,
                        self.sputter.d_eroded_vol_col,
                        self.sputter.d_sputter_impacts_col,
                    ],
                    device=dev,
                )
            elif self.stretched_active:
                from .warp_see import sputter_wall_impacts_stretched_kernel

                sm = self._stretched_mesh
                has_q_sp = 1 if ions.charge_state is not None else 0
                q_arr_sp = ions.charge_state if ions.charge_state is not None else self.sputter._dummy_i32
                w_arr_sp = ions.weight_mult if ions.weight_mult is not None else self.sputter._dummy_f64
                wp.launch(
                    sputter_wall_impacts_stretched_kernel,
                    dim=padded_dim(i_dim, PARTICLE_BLOCK),
                    block_dim=PARTICLE_BLOCK,
                    inputs=[
                        ions.r, ions.z, ions.vr, ions.vt, ions.vz,
                        self.see_hit_i, self.slots, 1,
                        self.e_r, self.e_z, self.b_r, self.b_z,
                        sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
                        sm.r_max, sm.z_min, sm.z_max,
                        sm.r_kind, sm.r_strength, sm.r_anchor,
                        sm.z_kind, sm.z_strength, sm.z_anchor,
                        self.nr, self.nz, self.plasma_cell,
                        self.ion.charge_c, self.ion.mass_kg, config.macro_weight, dt * config.ion_subcycle,
                        self.sputter.d_params, self.sputter.body_dielectric_radius_m,
                        self.sputter.d_eroded_vol_col, self.sputter.d_sputter_impacts_col,
                        i_dim, q_arr_sp, has_q_sp,
                        w_arr_sp, 1 if (self.weighted_particles and ions.weight_mult is not None) else 0,
                        self.phi, self.tsc_fold_map, (1 if self.ec_gather_active else 0),
                        self.shape_order, self.pusher_mode_int,
                        (0 if self.see_ion_induced else 1),
                    ],
                    device=dev,
                )
            else:
                self.sputter.launch(
                    r=ions.r,
                    z=ions.z,
                    vr=ions.vr,
                    vt=ions.vt,
                    vz=ions.vz,
                    wall_hit=self.see_hit_i,
                    slots=self.slots,
                    slot=1,
                    dim=i_dim,
                    e_r=self.e_r,
                    e_z=self.e_z,
                    b_r=self.b_r,
                    b_z=self.b_z,
                    dr=grid.dr_m,
                    dz=grid.dz_m,
                    z_min=geometry.z_min_m,
                    nr=self.nr,
                    plasma_cell=self.plasma_cell,
                    charge=self.ion.charge_c,
                    ion_mass=self.ion.mass_kg,
                    base_weight=config.macro_weight,
                    dt=dt * config.ion_subcycle,
                    charge_state=ions.charge_state,
                    weight_mult=ions.weight_mult,
                    weighted=self.weighted_particles,
                    phi_arr=self.phi,
                    fold_map=self.tsc_fold_map,
                    ec_gather=(1 if self.ec_gather_active else 0),
                    shape_order=self.shape_order,
                    pusher_mode=self.pusher_mode_int,
                    clear_flag=(0 if self.see_ion_induced else 1),
                )
            self._mark("sputter")
        if self.see_active:
            # v2.2.0 / T3.5: the wall's secondaries join last (as the CPU reference appends them after MCC and injection); the
            # stage reads the pre-push arrays of the flagged dead slots (untouched by every kernel above) and this
            # step's e_r / e_z, then the emitted +n e W units join the surface charge (the accumulator was zeroed after
            # the push conversion, so this second conversion adds exactly the emission)
            if e_fp32_primary and e_dim > 0:
                if use_super_e and self._super_bridge is not None:
                    wq_cap = int(self._super_bridge.buffers.wall_queue_capacity)
                    wp.launch(
                        sync_wall_queue_f32_to_f64_kernel,
                        dim=wq_cap,
                        inputs=[
                            self._super_bridge.buffers.wall_queue_count,
                            wq_cap,
                            self._super_bridge.buffers.wall_queue_pid,
                            electrons.r_f32, electrons.z_f32, electrons.vr_f32, electrons.vt_f32, electrons.vz_f32,
                            electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                        ],
                        device=dev,
                    )
                else:
                    wp.launch(
                        sync_flagged_f32_to_f64_kernel,
                        dim=e_dim,
                        inputs=[
                            self.see_hit_e, self.slots, 0,
                            electrons.r_f32, electrons.z_f32, electrons.vr_f32, electrons.vt_f32, electrons.vz_f32,
                            electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                        ],
                        device=dev,
                    )
            if self.cut_cell_wall is not None:
                self._launch_cut_cell_see_stage(electrons, 0, e_dim, is_ion=False, accumulate=accumulate, species_dt=dt)
                if self.see_ion_induced and ion_step and i_dim:
                    self._launch_cut_cell_see_stage(ions, 1, i_dim, is_ion=True, accumulate=accumulate, species_dt=dt * config.ion_subcycle)
            elif self.fast_atomic_append:
                from .warp_fast_append import launch_see_atomic_append

                launch_see_atomic_append(self, electrons, 0, e_dim, is_ion=False, accumulate=accumulate, species_dt=dt)
                if self.see_ion_induced and ion_step and i_dim:
                    launch_see_atomic_append(self, ions, 1, i_dim, is_ion=True, accumulate=accumulate, species_dt=dt * config.ion_subcycle)
            else:
                from .warp_see import launch_see_stage

                launch_see_stage(self, electrons, 0, e_dim, is_ion=False, accumulate=accumulate, species_dt=dt)
                if self.see_ion_induced and ion_step and i_dim:
                    launch_see_stage(self, ions, 1, i_dim, is_ion=True, accumulate=accumulate, species_dt=dt * config.ion_subcycle)
            wp.launch(wall_int_to_charge_kernel, dim=self.node_count,
                      inputs=[self.acc_wall, ELEMENTARY_CHARGE_C * config.macro_weight / FIXED_POINT_SCALE, self.surface], device=dev)
            self._mark("see")
        if (use_super_e or e_fp32_primary) and (self.emission_enabled or self.see_active):
            tail_bound_s = electrons.capacity if fixed_shape else (
                (self.max_inject_per_step if self.emission_enabled else 0)
                + (see_birth_bound(e_dim) if self.see_active else 0)
            )
            tail_dim_s = min(max(tail_bound_s, 1), max(electrons.capacity, 1))
            if e_fp32_primary:
                wp.launch(
                    sync_tail_f64_to_f32_kernel,
                    dim=tail_dim_s,
                    inputs=[
                        electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                        electrons.r_f32, electrons.z_f32, electrons.vr_f32, electrons.vt_f32, electrons.vz_f32,
                        self._super_tail_slot, self.slots, 0,
                    ],
                    device=dev,
                )
            if use_super_e:
                wp.launch(
                    deposit_tail_super_f64_kernel,
                    dim=tail_dim_s,
                    inputs=[
                        electrons.r, electrons.z, electrons.alive_flags,
                        self._super_tail_slot, self.slots, 0,
                        grid.dr_m, grid.dz_m, geometry.z_min_m, self.nr, self.nz,
                        FIXED_POINT_SCALE, self.tsc_fold_map, self.shape_order, self.acc_e,
                    ],
                    device=dev,
                )
        if use_fp32_push and (self.mcc is not None or self.multispecies is not None or self.emission_enabled or self.see_active):
            from .warp_prod_fp32 import deposit_tail_f64_kernel

            tail_bound = electrons.capacity if fixed_shape else (
                (birth_bound(e_dim, self.probability) if self.mcc is not None and e_dim else 0)
                + (3 * birth_bound(e_dim, self.multispecies.direct_probability) + (max(64, i_dim // 50) if ion_step else 0) if self.multispecies is not None else 0)
                + (self.max_inject_per_step if self.emission_enabled else 0)
                + (see_birth_bound(e_dim) if self.see_active else 0)
            )
            tail_dim = min(max(tail_bound, 1), max(electrons.capacity, 1))
            wp.launch(
                deposit_tail_f64_kernel,
                dim=tail_dim,
                inputs=[
                    electrons.r, electrons.z, electrons.alive_flags, electrons.charge_state,
                    electrons.weight_mult, 1 if self.weighted_particles else 0,
                    self._e_push_slots, self.slots, 0,
                    grid.dr_m, grid.dz_m, geometry.z_min_m, self.nr, self.nz,
                    FIXED_POINT_SCALE, self.tsc_fold_map, self.shape_order, self.acc_e,
                ],
                device=dev,
            )
        if neutral_step:
            # v2.5.0: the neutral sub-step (deplete by the booked sinks -> spawn -> free flight -> publish), last in the step
            # (as the CPU reference), seed column 5 of the seed table
            model.launch_substep(self.seed_table, self.step_counter, accumulate, self.plasma_cell)
            self._mark("neutrals")
        if record_telemetry and self.telemetry_ring is not None:
            from .warp_neutrals import NSTATS_OVERFLOW, SLOT_SUBSTEPS

            self.telemetry_ring.launch_record(
                step_counter=self.step_counter,
                slots=self.slots,
                stats=self.stats,
                v_anode_dev=self._v_anode_dev,
                idx_e_anode=STATS_E_WCOUNTS,
                idx_i_anode=STATS_I_WCOUNTS,
                idx_e_wall=STATS_E_WCOUNTS + 2,
                idx_i_wall=STATS_I_WCOUNTS + 2,
                idx_overflow=STATS_OVERFLOW,
                idx_invalid=STATS_INVALID,
                idx_peak_density=STATS_PEAK_DENSITY_RESOLVED,
                idx_max_speed2=STATS_MAX_SPEED2,
                charge_per_macro=ELEMENTARY_CHARGE_C * config.macro_weight,
                dt_s=config.dt_s,
                neutral_stats=self.neutral_model.nstats if self.spatial_on else None,
                idx_neutral_substeps=SLOT_SUBSTEPS,
                idx_neutral_overflow=NSTATS_OVERFLOW,
            )
        if sort_step and self._fast_append is not None:
            from .warp_fast_append import launch_sort_species_by_cell

            # Sort over full allocated capacity so particles appended during this step's
            # spawn / injection / SEE beyond the pre-step bound are always included.
            if e_fp32_primary:
                self._sync_electron_f32_to_f64(dim=electrons.capacity)
            launch_sort_species_by_cell(self, electrons, 0, electrons.capacity)
            if e_fp32_primary:
                self._sync_electron_f64_to_f32(count=electrons.capacity)
            launch_sort_species_by_cell(self, ions, 1, ions.capacity)
            self._mark("sort")
        wp.launch(tick_kernel, dim=1, inputs=[self.step_counter], device=dev)
        self._mark("inject")

    def _sync(self) -> StepTally:
        """Read the interval statistics once; update the ledger; compact; gate values."""

        t_sync_start = time.perf_counter()
        try:
            config = self.config
            electrons = self.species["e"]
            ions = self.species["i"]
            if self._super_bridge is not None:
                self._super_bridge.accumulate_stats_to_backend(self)
            stats = self.stats.numpy()
            slots = self.slots.numpy()
            self._record_d2h_bytes(STATS_SIZE * 8 + 2 * 4)
            self.sync_count += 2
            if self.telemetry_ring is not None:
                prev_bytes = self.telemetry_ring.d2h_bytes
                self.last_telemetry_records = self.telemetry_ring.drain_to_records()
                self._record_d2h_bytes(self.telemetry_ring.d2h_bytes - prev_bytes)
                self.sync_count += 1
            if self.device_direct is not None and self.steps_since_sync >= self.sync_interval:
                self.device_direct.verify()
                self._record_d2h_bytes(8 * 8)
                self.sync_count += 1
            if self.prod_ecsim is not None and self._ecsim_res_queued:
                self._ecsim_res_queued = False
                self.prod_ecsim.verify(self.phi)
                self._record_d2h_bytes(8 * 8)
                self.sync_count += 1
            if stats[STATS_OVERFLOW] != 0.0:
                raise PIC2DValidationError("device particle arrays overflowed their reserved capacity")
            if stats[STATS_INVALID] != 0.0:
                raise PIC2DStabilityError("a particle crossed more than one cell in a step (Courant violation)")
            if int(slots[0]) > electrons.bound or int(slots[1]) > ions.bound:
                raise PIC2DValidationError(
                    f"device slot counts {int(slots[0])}/{int(slots[1])} exceed the host bounds {electrons.bound}/{ions.bound}"
                )
            cumulative = self.state_meta["cumulative"]
            if self.emission_enabled:
                # v1.4: the injection count and carry are device-side (fixed-shape step)
                self.injected_since_sync = int(stats[STATS_INJECTED])
                self.state_meta["injection_carry"] = float(stats[STATS_CARRY])
            if config.anomalous is not None or self.local_ecdi is not None:
                cumulative["anomalous"] = cumulative.get("anomalous", 0.0) + float(stats[STATS_ANOMALOUS])
            add = lambda key, value: cumulative.__setitem__(key, cumulative.get(key, 0.0) + float(value))  # noqa: E731
            for base, pz_base, label in ((STATS_E_WCOUNTS, STATS_E_PZ, "electrons"), (STATS_I_WCOUNTS, STATS_I_PZ, "ions")):
                cumulative[f"anode_{label}"] += float(stats[base])
                cumulative[f"exit_{label}"] += float(stats[base + 1])
                cumulative[f"wall_{label}"] += float(stats[base + 2])
                # v2.0 momentum ledger (same extra keys as the CPU reference)
                add(f"pz_anode_{label}", stats[pz_base])
                add(f"pz_exit_{label}", stats[pz_base + 1])
                add(f"pz_wall_{label}", stats[pz_base + 2])
            if self.external_circuit is not None and self.steps_since_sync > 0:
                dt_sync = float(self.steps_since_sync) * config.dt_s
                i_discharge_a = (
                    (float(stats[STATS_E_WCOUNTS]) - float(stats[STATS_I_WCOUNTS]))
                    * ELEMENTARY_CHARGE_C
                    * config.macro_weight
                    / dt_sync
                )
                ckt_state = self.external_circuit.step(dt_sync, i_discharge_a)
                self.set_anode_potential(ckt_state.v_anode_v)
            add("pz_impulse", stats[STATS_PZ_IMPULSE])
            add("pz_impulse_electric", stats[STATS_PZ_ELECTRIC])
            if self.mcc is not None or config.anomalous is not None or self.local_ecdi is not None:
                add("pz_collisions", stats[STATS_PZ_COLLISIONS])
            if self.mcc is not None:
                add("pz_born", stats[STATS_PZ_BORN])
            if self.emission_enabled:
                add("pz_injected", stats[STATS_PZ_INJECTED])
            if self.has_plume:
                add("body_face_electrons", stats[STATS_BODY_FACE_E])
                add("body_face_ions", stats[STATS_BODY_FACE_I])
                if self.mcc is not None:
                    add("ionizations_plume", stats[STATS_ION_PLUME])
            for offset, key in ((0, "ke_absorbed_anode_j"), (1, "ke_absorbed_exit_j"), (2, "ke_absorbed_wall_j")):
                cumulative[key] += float(stats[STATS_E_ENERGY + offset] + stats[STATS_I_ENERGY + offset])
            cumulative["field_work_j"] += float(stats[STATS_WORK])
            cumulative["ke_injected_j"] += float(stats[STATS_KE_INJECTED])
            cumulative["ke_born_ions_j"] += float(stats[STATS_KE_BORN])
            cumulative["injected_electrons"] += float(self.injected_since_sync)
            n_ion = int(stats[STATS_MCC + 3])
            if self.mcc is not None:
                n_exc = float(stats[STATS_MCC + 2])
                cumulative["elastic"] += float(stats[STATS_MCC + 1])
                cumulative["excitations"] += n_exc
                cumulative["ionizations"] += float(n_ion)
                # v2.0.6: the MCC counts are macro events; the ledger is real energy -> times W (the unscaled sum is kept).
                # v2.3.0: sum over the excitation levels of count x threshold (one level: the v2.0.6 expression bitwise)
                thresholds = self.mcc.table.thresholds_ev
                if self.exc_count == 1:
                    loss_ev = n_exc * thresholds[1]
                else:
                    levels = [float(stats[STATS_EXC_LEVELS + k]) for k in range(self.exc_count)]
                    if sum(levels) != n_exc:
                        raise PIC2DValidationError(f"per-level excitation counts {levels} do not sum to the excitation tally {n_exc}")
                    loss_ev = 0.0
                    for k, count in enumerate(levels):
                        loss_ev += count * thresholds[1 + k]
                        add(f"excitations_level_{k + 1}", count)
                per_weight = (loss_ev + n_ion * thresholds[-1]) * EV_J
                if self.meta_on:
                    # v2.5.0: the stepwise births (inside n_ion) removed E_iz - E_m, not E_iz; the superelastic events returned E_m
                    n_step = float(stats[STATS_STEPWISE])
                    n_super = float(stats[STATS_SUPERELASTIC])
                    meta = self.mcc.metastables
                    per_weight += (n_step * (meta.stepwise_threshold_ev - thresholds[-1]) - n_super * meta.pool_energy_ev) * EV_J
                    add("stepwise_ionizations", n_step)
                    add("superelastic", n_super)
                cumulative["inelastic_loss_j"] += per_weight * config.macro_weight
                add(INELASTIC_LOSS_PER_WEIGHT_KEY, per_weight)
            if self.spatial_on:
                # v2.5.0: the neutral ledger (atoms, neutral time) + fail-closed checks; compaction and reservation of the neutral arrays
                neutral_stats = self.neutral_model.read_stats()
                if neutral_stats["overflow"] != 0.0:
                    raise PIC2DValidationError("device neutral arrays overflowed their reserved capacity")
                if neutral_stats["march_unresolved"] != 0.0:
                    raise PIC2DStabilityError(f"{neutral_stats['march_unresolved']:.0f} neutrals exceeded the free-flight piece cap in one sub-step")
                for key in NEUTRAL_SPATIAL_LEDGER_KEYS:
                    add(key, neutral_stats[key])
            if self.ion_mcc is not None:
                # v2.3.0: ion-neutral tallies (counts exact; energy / momentum sums are float atomics)
                for offset, key in enumerate(warp_ion_mcc.ION_STATS_KEYS):
                    add(key, stats[STATS_ION_MCC + offset])
            n_see = 0
            if self.see_active:
                # v2.2.0: SEE ledger (extra keys, as the CPU reference); the emitted electrons enter the particle-count identity
                n_see = int(stats[STATS_SEE_EMITTED] + stats[STATS_SEE_ION_EMITTED])
                add("see_impacts", stats[STATS_SEE_IMPACTS])
                add("see_electrons", stats[STATS_SEE_EMITTED])
                add("see_ion_induced_electrons", stats[STATS_SEE_ION_EMITTED])
                add("see_backscattered", stats[STATS_SEE_BACKSCATTERED])
                add("see_yield_sum", stats[STATS_SEE_YIELD_SUM])
                add("see_yield_clamped", stats[STATS_SEE_CLAMPED])
                add("ke_see_emitted_j", stats[STATS_SEE_KE])
                add("pz_see_emitted", stats[STATS_SEE_PZ])
            if self.coulomb is not None:
                # v2.4.0: Coulomb tallies (pair counts exact; s / lnL / energy / momentum sums are float atomics)
                for key, value in self.coulomb.sync_tallies().items():
                    add(key, value)
                self._record_d2h_bytes(int(self.coulomb.stats.size) * 8)
            mi_e_born = 0
            mi_i_born = 0
            if self.multispecies is not None:
                from .warp_multispecies import (
                    MI_DIRECT_XE2,
                    MI_DIRECT_XE3,
                    MI_E_BORN,
                    MI_I_BORN,
                    MI_INELASTIC_EV,
                    MI_KE_BORN,
                    MI_OVERFLOW,
                    MI_PZ_BORN,
                    MI_PZ_COLL,
                    MI_STEPWISE_XE2,
                    MI_STEPWISE_XE3,
                )

                mi_vals = self.multispecies.read_and_reset_stats()
                self._record_d2h_bytes(int(mi_vals.size) * 8)
                if mi_vals[MI_OVERFLOW] != 0.0:
                    raise PIC2DValidationError("device particle arrays overflowed during multi-species ionization")
                mi_e_born = int(mi_vals[MI_E_BORN])
                mi_i_born = int(mi_vals[MI_I_BORN])
                add("direct_xe2_ionizations", mi_vals[MI_DIRECT_XE2])
                add("direct_xe3_ionizations", mi_vals[MI_DIRECT_XE3])
                add("stepwise_xe2_ionizations", mi_vals[MI_STEPWISE_XE2])
                add("stepwise_xe3_ionizations", mi_vals[MI_STEPWISE_XE3])
                mi_loss_per_w = float(mi_vals[MI_INELASTIC_EV]) * EV_J
                cumulative["inelastic_loss_j"] += mi_loss_per_w * config.macro_weight
                add(INELASTIC_LOSS_PER_WEIGHT_KEY, mi_loss_per_w)
                cumulative["ke_born_ions_j"] += float(mi_vals[MI_KE_BORN])
                add("pz_born", mi_vals[MI_PZ_BORN])
                add("pz_collisions", mi_vals[MI_PZ_COLL])
            absorbed_e = int(stats[STATS_E_COUNTS] + stats[STATS_E_COUNTS + 1] + stats[STATS_E_COUNTS + 2])
            absorbed_i = int(stats[STATS_I_COUNTS] + stats[STATS_I_COUNTS + 1] + stats[STATS_I_COUNTS + 2])
            expected_e = electrons.alive + n_ion + mi_e_born + self.injected_since_sync - absorbed_e + n_see
            expected_i = ions.alive + n_ion + mi_i_born - absorbed_i
            obs_e_added = max(int(slots[0]) - electrons.alive, 0)
            obs_i_added = max(int(slots[1]) - ions.alive, 0)
            self._obs_e_growth = max(int(0.95 * self._obs_e_growth), obs_e_added)
            self._obs_i_growth = max(int(0.95 * self._obs_i_growth), obs_i_added)
            self._has_obs_growth = True
            self._compact(electrons, 0, int(slots[0]), expected_e)
            self._compact(ions, 1, int(slots[1]), expected_i)
            if self.resampling_active and (self.state_meta["step"] - self._last_resample_step) >= config.resampling_interval_steps:
                from .particle_resampling import resample_device_arrays_warp

                self._last_resample_step = int(self.state_meta["step"])
                max_q_i = 3 if getattr(self, "_has_ion_charge_states", False) else 1
                for key_sp, max_q in (("e", 1), ("i", max_q_i)):
                    sp = self.species[key_sp]
                    if sp.alive == 0:
                        continue
                    r_o, z_o, vr_o, vt_o, vz_o, w_o, q_o, n_out, m_in, m_out, s_in, s_out = resample_device_arrays_warp(
                        self.masks.grid,
                        sp.r, sp.z, sp.vr, sp.vt, sp.vz, sp.weight_mult, sp.charge_state,
                        sp.alive,
                        config.resampling,
                        device=self.device,
                        max_charge_state=max_q,
                        stretched_mesh=self._stretched_mesh if self.stretched_active else None,
                    )
                    if n_out > sp.capacity:
                        sp = self._grow(sp, n_out)
                        self.species[key_sp] = sp
                    sp.alive_flags.zero_()
                    if n_out > 0:
                        wp.copy(sp.r, r_o, count=n_out)
                        wp.copy(sp.z, z_o, count=n_out)
                        wp.copy(sp.vr, vr_o, count=n_out)
                        wp.copy(sp.vt, vt_o, count=n_out)
                        wp.copy(sp.vz, vz_o, count=n_out)
                        wp.copy(sp.weight_mult, w_o, count=n_out)
                        wp.copy(sp.charge_state, q_o, count=n_out)
                        wp.copy(
                            sp.alive_flags,
                            wp.array(np.ones(n_out, dtype=np.int32), dtype=wp.int32, device=self.device),
                            count=n_out,
                        )
                    if sp.capacity > n_out:
                        wp.launch(fill_ones_f64_kernel, dim=sp.capacity - n_out, inputs=[sp.weight_mult, n_out], device=self.device)
                    sp.bound = n_out
                    sp.alive = n_out
                    add("resampling_merged_in", m_in)
                    add("resampling_merged_out", m_out)
                    add("resampling_split_in", s_in)
                    add("resampling_split_out", s_out)
                electrons = self.species["e"]
                ions = self.species["i"]
                self.ions_dirty = True
                self._e_predeposited = False
            self._set_slots(electrons.alive, ions.alive)
            if self._defer_sync_sort and self._fast_append is not None:
                from .warp_fast_append import launch_sort_species_by_cell

                self._defer_sync_sort = False
                if electrons.alive > 1:
                    launch_sort_species_by_cell(self, electrons, 0, electrons.alive)
                if ions.alive > 1:
                    launch_sort_species_by_cell(self, ions, 1, ions.alive)
                self._set_slots(electrons.alive, ions.alive)
            if self.spatial_on:
                self.neutral_model.compact()
                self.sync_count += 3
            peak_density_raw = float(stats[STATS_PEAK_DENSITY])
            peak_density = float(stats[STATS_PEAK_DENSITY_RESOLVED])
            max_speed2 = float(stats[STATS_MAX_SPEED2])
            self.stats.zero_()
            self.steps_since_sync = 0
            self.injected_since_sync = 0
            self._reserve_capacity()
            if self._e_fp32_active:
                self._sync_electron_f64_to_f32(count=self.species["e"].alive)
            self._begin_interval()
            omega_scale = sqrt(ELEMENTARY_CHARGE_C**2 / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG)) * config.dt_s
            self.last_tally = StepTally(self.last_iterations, sqrt(peak_density) * omega_scale, sqrt(max_speed2), electrons.alive, ions.alive, sqrt(peak_density_raw) * omega_scale)
            self._mark("sync")
            return self.last_tally
        finally:
            self.sync_wall_s += time.perf_counter() - t_sync_start

    def _reserve_capacity(self) -> None:
        """Grow the device arrays so the next sync interval cannot overflow."""

        electrons = self.species["e"]
        ions = self.species["i"]
        need_e = self._projected_bound(electrons, True, self.sync_interval)
        need_i = self._projected_bound(ions, False, self.sync_interval)
        self.species["e"] = self._shrink(self._grow(electrons, need_e), need_e)
        self.species["i"] = self._shrink(self._grow(ions, need_i), need_i)
        self._ensure_scratch(max(self.species["e"].capacity, self.species["i"].capacity))
        if self.spatial_on:
            # v2.5.0: neutral arrays + the per-ion-slot CEX staging; a reallocation invalidates the captured graphs
            grown = self.neutral_model.reserve(self.sync_interval, self.species["i"].capacity)
            grown = self.neutral_model.ensure_fast_capacity(self.species["i"].capacity) or grown
            if grown:
                self.step_graphs.clear()

    # ------------------------------------------------------------------ diagnostics
    def series_sample(self) -> dict[str, Any]:
        """Kinetic energies, potential and surface charge for the time series (at a sync)."""

        self.flush()
        electrons = self.species["e"]
        ions = self.species["i"]
        config = self.config
        dev = self.device
        for slot, species, particles in ((0, self.electron, electrons), (1, self.ion, ions)):
            if particles.alive:
                wp.launch(energy_sum_kernel, dim=REDUCTION_THREADS,
                          inputs=[particles.vr, particles.vt, particles.vz, particles.alive_flags,
                                  particles.weight_mult, 1 if self.weighted_particles else 0,
                                  self.slots, slot, REDUCTION_THREADS,
                                  species.mass_kg * config.macro_weight, self.partial_particles], device=dev)
            else:
                self.partial_particles.zero_()
            wp.launch(final_sum_kernel, dim=1, inputs=[self.partial_particles, REDUCTION_THREADS, self.sample_out, slot], device=dev)
        wp.launch(sum_kernel, dim=REDUCTION_THREADS, inputs=[self.surface, self.node_count, REDUCTION_THREADS, self.partial_particles], device=dev)
        wp.launch(final_sum_kernel, dim=1, inputs=[self.partial_particles, REDUCTION_THREADS, self.sample_out, 2], device=dev)
        # v2.0: represented axial momentum per species (momentum ledger)
        for slot, species, particles in ((0, self.electron, electrons), (1, self.ion, ions)):
            if particles.alive:
                wp.launch(momentum_sum_kernel, dim=REDUCTION_THREADS,
                          inputs=[particles.vz, particles.alive_flags,
                                  particles.weight_mult, 1 if self.weighted_particles else 0,
                                  self.slots, slot, REDUCTION_THREADS,
                                  species.mass_kg * config.macro_weight, self.partial_particles], device=dev)
            else:
                self.partial_particles.zero_()
            wp.launch(final_sum_kernel, dim=1, inputs=[self.partial_particles, REDUCTION_THREADS, self.sample_out, 3 + slot], device=dev)
        out = self.sample_out.numpy()
        shape = self.masks.grid.node_shape
        phi = self.phi.numpy().reshape(shape).copy()
        surface = self.surface.numpy().reshape(shape).copy()
        self._record_d2h_bytes((5 + 2 * self.node_count) * 8)
        self.sync_count += 3
        return {
            "step": self.state_meta["step"], "time_s": self.state_meta["time_s"],
            "electrons": electrons.alive, "ions": ions.alive,
            "kinetic_electron_j": float(out[0]), "kinetic_ion_j": float(out[1]),
            "momentum_z_electrons": float(out[3]), "momentum_z_ions": float(out[4]),
            "surface_charge_c": float(out[2]), "phi_v": phi, "surface_charge_map_c": surface,
            "cumulative": dict(self.state_meta["cumulative"]),
        }

    def peak_node_sample(self) -> dict[str, Any]:
        """v1.4: one-shot electron node moments at the current positions (peak-node Debye gate)."""

        self.flush()
        electrons = self.species["e"]
        grid = self.masks.grid
        if not hasattr(self, "gate_moments"):
            self.gate_moments = [wp.zeros(self.node_count, dtype=wp.float64, device=self.device) for _ in range(5)]
        for array in self.gate_moments:
            array.zero_()
        if electrons.alive:
            if self.stretched_active:
                from .warp_stretched_kernels import deposit_moment_stretched_kernel

                sm = self._stretched_mesh
                wp.launch(
                    deposit_moment_stretched_kernel,
                    dim=electrons.alive,
                    inputs=[
                        electrons.r, electrons.z, electrons.alive_flags, self.slots, 0,
                        electrons.vr, electrons.vt, electrons.vz,
                        sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
                        sm.r_max, sm.z_min, sm.z_max,
                        sm.r_kind, sm.r_strength, sm.r_anchor,
                        sm.z_kind, sm.z_strength, sm.z_anchor,
                        self.nr, self.nz, *self.gate_moments,
                        electrons.weight_mult, 1 if self.weighted_particles else 0,
                    ],
                    device=self.device,
                )
            else:
                wp.launch(deposit_moment_kernel, dim=electrons.alive,
                          inputs=[electrons.r, electrons.z, electrons.alive_flags, self.slots, 0, electrons.vr, electrons.vt, electrons.vz,
                                  grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz, *self.gate_moments,
                                  electrons.weight_mult, 1 if self.weighted_particles else 0], device=self.device)
        shape = grid.node_shape
        moments = [array.numpy().reshape(shape) for array in self.gate_moments]
        self._record_d2h_bytes(5 * self.node_count * 8)
        self.sync_count += 1
        gate = self.config.peak_debye_gate
        return peak_node_debye(self.masks, self.config, *moments, dense_fraction=gate.dense_fraction if gate is not None else 0.5,
                               min_particles=gate.min_macro_particles_at_peak if gate is not None else 16)

    def diagnostic_arrays(self) -> dict[str, np.ndarray]:
        return self._host_accumulator().to_arrays(self.config.macro_weight, self.config.dt_s)

    def diagnostic_sums(self) -> dict[str, np.ndarray]:
        """v2.0 frame recorder: the raw device window sums on the host."""

        return self._host_accumulator().raw_sums()

    def far_field_window_sums(self) -> tuple[np.ndarray, np.ndarray, int, int]:
        """v2.0.2 plume-boundary gate: far-field rows of the device window sums ``sum_t n_e``, ``sum_t n_i``, the
        accumulated step count and the reset generation.  Read at the series-record sync (after ``flush``) - only
        the far-field boundary entries are gathered on device and copied to the host; no per-step sync."""

        self.flush()
        n = self._far_count
        if n == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), int(self.diag_steps), self.diagnostic_generation
        wp.launch(
            gather_far_field_pair_kernel,
            dim=n,
            inputs=[self._far_indices, n, self.d_n_e, self.d_n_i, self._far_buf],
            device=self.device,
        )
        wp.copy(self._far_host, self._far_buf)
        if self.device.is_cuda:
            wp.synchronize_device(self.device)
        self.sync_count += 1
        self._record_d2h_bytes(2 * n * 8)
        host = self._far_host.numpy()
        return host[:n].copy(), host[n:].copy(), int(self.diag_steps), self.diagnostic_generation

    def peak_window_sums(self) -> tuple[dict[str, np.ndarray], int, int]:
        """v2.0.3 peak-Debye gate: the electron window sums (``sum_t n_e``, ``sum_t w``, ``sum_t w v_r/v_theta/v_z``,
        ``sum_t w v^2``) over the whole node map, the accumulated step count and the reset generation - the device
        accumulators behind ``maps.npz`` / the frames, read at the series-record sync (six node arrays per record,
        next to the five single-step gate moments); no per-step sync.  v2.0.5: the dict also carries the additive
        ``moment_samples`` count (the moment sums are over the sampled steps)."""

        self.flush()
        shape = self.masks.grid.node_shape
        arrays = (self.d_n_e, self.d_w, self.d_vr, self.d_vt, self.d_vz, self.d_v2)
        self.sync_count += len(arrays)
        self._record_d2h_bytes(len(arrays) * self.node_count * 8)
        sums = {key: array.numpy().reshape(shape).copy() for key, array in zip(PEAK_WINDOW_SUM_KEYS, arrays)}
        sums["moment_samples"] = np.array([self.moment_samples], dtype=np.int64)
        return sums, int(self.diag_steps), self.diagnostic_generation

    def surface_charge_map(self) -> np.ndarray:
        self.flush()
        self._record_d2h_bytes(self.node_count * 8)
        return self.surface.numpy().reshape(self.masks.grid.node_shape).copy()

    def _host_accumulator(self) -> DiagnosticAccumulator:
        wp.synchronize_device(self.device)
        shape = self.masks.grid.node_shape
        acc = DiagnosticAccumulator(self.masks, self.iedf_max_ev, see=self.see_active, coulomb=self.coulomb is not None, neutrals=self.spatial_on)
        acc.steps = self.diag_steps
        acc.moment_samples = self.moment_samples
        if self.see_active:
            acc.wall_see_electrons = self.d_see_e.numpy()
            acc.wall_see_energy_j = self.d_see_energy.numpy()
        if self.coulomb is not None:
            for key, value in self.coulomb.window_sums().items():     # v2.4.0: per-cell sums in the node layout
                setattr(acc, key, value)
        if self.spatial_on:
            acc.neutral_density = self.neutral_model.d_density.numpy().reshape(self.nr, self.nz)
            acc.metastable_density = self.neutral_model.d_meta.numpy().reshape(self.nr, self.nz)
            acc.neutral_samples = self.neutral_model.neutral_samples
        acc.side_electrons = self.d_side_e.numpy()
        acc.side_ions = self.d_side_i.numpy()
        acc.theta_ions = self.d_theta_i.numpy()
        acc.iedf_ions = self.d_iedf_i.numpy()
        acc.n_e = self.d_n_e.numpy().reshape(shape)
        acc.n_i = self.d_n_i.numpy().reshape(shape)
        acc.phi = self.d_phi.numpy().reshape(shape)
        acc.e_weight = self.d_w.numpy().reshape(shape)
        acc.e_vr = self.d_vr.numpy().reshape(shape)
        acc.e_vt = self.d_vt.numpy().reshape(shape)
        acc.e_vz = self.d_vz.numpy().reshape(shape)
        acc.e_v2 = self.d_v2.numpy().reshape(shape)
        acc.ionization = self.d_ion.numpy().reshape(shape)
        acc.wall_electrons = self.d_wall_e.numpy()
        acc.wall_ions = self.d_wall_i.numpy()
        acc.wall_electron_energy_j = self.d_wall_e_energy.numpy()
        acc.wall_ion_energy_j = self.d_wall_i_energy.numpy()
        acc.exit_electrons = self.d_exit_e.numpy()
        acc.exit_ions = self.d_exit_i.numpy()
        return acc

    def reset_diagnostics(self) -> None:
        for array in (self.d_n_e, self.d_n_i, self.d_phi, self.d_w, self.d_vr, self.d_vt, self.d_vz, self.d_v2, self.d_ion,
                      self.d_wall_e, self.d_wall_i, self.d_wall_e_energy, self.d_wall_i_energy, self.d_exit_e, self.d_exit_i,
                      self.d_side_e, self.d_side_i, self.d_theta_i, self.d_iedf_i, self.d_see_e, self.d_see_energy):
            array.zero_()
        if self.coulomb is not None:
            self.coulomb.reset_window()
        self.diag_steps = 0
        self.moment_samples = 0
        self.diagnostic_generation += 1
        if self.spatial_on:
            self.neutral_model.reset_diagnostics()


__all__ = [
    "WarpBackend",
    "WarpPoisson",
    "birth_bound",
    "device_available",
    "efield_stencil_codes",
    "resolve_device",
    "stream_seed",
    "warp_available",
]
