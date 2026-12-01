"""Production WarpBackend integration bridge for the Tier 1.2 Native ``.cu`` Super-Kernel.

Connects :class:`~cft_revival.pic2d.cuda_super_particle.CudaSuperParticleKernels`
to a live :class:`~cft_revival.pic2d.warp_backend.WarpBackend` instance using its
exact device array layout (``backend.species["e"]``, ``backend.species["i"]``,
``backend.acc_e``, ``backend.acc_i``, ``backend.acc_wall``, ``backend.slots``,
``backend.local_ecdi.d_alpha_node``, ``backend.table``, ``backend.exc_thresholds``,
``backend.neutral_density_ctrl``, ``backend.neutral_shape``, and
``backend.neutral_model.density``).

Design invariants:
* All device buffers (birth queue, wall-hit telemetry queue, interval stats,
  overflow guards, monotonic Philox step counter, birth ledger scratch) are
  allocated once at fixed device addresses in ``__init__`` so every call to
  :meth:`WarpSuperParticleBridge.launch_fused_electron_step` captures natively
  inside ``wp.ScopedCapture`` CUDA graphs with zero host synchronization.
* :meth:`WarpSuperParticleBridge.can_accelerate` explicitly validates every
  active physics/discretization feature on ``backend`` and returns a clear
  fallback reason when an unsupported mode (e.g. non-Boris magnetized pusher,
  or variable-weight resampling) is enabled. CIC (``shape_order == 1``),
  2nd-order quadratic B-spline TSC (``shape_order == 2``), multi-level
  excitation MCC sets (``xe_collision_set_v2``), Xe(6s) metastables
  (``meta_on=True``), multiply-charged Xe2+/Xe3+ direct & stepwise ionization
  (``multispecies is not None``), operator-split Coulomb collisions, and
  persistent FP32 electron SoA are all supported natively.
* :meth:`WarpSuperParticleBridge.accumulate_stats_to_backend` checks all
  fail-closed overflow and stability guards (``birth_overflow``,
  ``wall_overflow``, ``species_overflow``, ``invalid``) and merges interval
  tallies directly into ``backend.stats`` so ``WarpBackend._sync()`` preserves
  exact particle-count, energy, and momentum ledgers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import sqrt
import sys
from typing import Any

import numpy as np

from .cuda_super_particle import (
    SUPER_MAX_EXC_LEVELS,
    SUPER_STAT_ANODE_COUNT,
    SUPER_STAT_ANODE_ENERGY,
    SUPER_STAT_BIRTH_OVERFLOW,
    SUPER_STAT_BOHM_HITS,
    SUPER_STAT_COUNT,
    SUPER_STAT_EXC_LEVELS,
    SUPER_STAT_EXIT_COUNT,
    SUPER_STAT_EXIT_ENERGY,
    SUPER_STAT_INVALID,
    SUPER_STAT_ION_PLUME,
    SUPER_STAT_MAX_SPEED2,
    SUPER_STAT_MCC_CANDIDATES,
    SUPER_STAT_MCC_ELASTIC,
    SUPER_STAT_MCC_EXCITATION,
    SUPER_STAT_MCC_INELASTIC_J,
    SUPER_STAT_MCC_IONIZATION,
    SUPER_STAT_MCC_NULL,
    SUPER_STAT_META_STEPWISE,
    SUPER_STAT_META_SUPERELASTIC,
    SUPER_STAT_MI_DIRECT_XE2,
    SUPER_STAT_MI_DIRECT_XE3,
    SUPER_STAT_MI_E_BORN,
    SUPER_STAT_MI_I_BORN,
    SUPER_STAT_MI_INELASTIC_EV,
    SUPER_STAT_MI_PZ_COLL,
    SUPER_STAT_PZ_COLLISIONS,
    SUPER_STAT_PZ_IMPULSE,
    SUPER_STAT_SURVIVING,
    SUPER_STAT_WALL_COUNT,
    SUPER_STAT_WALL_ENERGY,
    SUPER_STAT_WALL_OVERFLOW,
    SUPER_STAT_WORK,
    CudaSuperParticleKernels,
    SuperParticleBuffers,
    SuperParticleConfig,
    get_cuda_super_particle_kernels,
    super_particle_available,
)
from .kernels import FIXED_POINT_SCALE
from .mcc import MAX_EXCITATION_LEVELS, VAHEDI_SURENDRA_B_EV
from .models import (
    BOLTZMANN_J_PER_K,
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    PIC2DDeviceError,
    PIC2DStabilityError,
    PIC2DValidationError,
)
from .neutrals_spatial import SINK_FIXED_POINT
from .warp_backend import (
    STATS_ANOMALOUS,
    STATS_E_COUNTS,
    STATS_E_ENERGY,
    STATS_E_WCOUNTS,
    STATS_EXC_LEVELS,
    STATS_INVALID,
    STATS_ION_PLUME,
    STATS_KE_BORN,
    STATS_MAX_SPEED2,
    STATS_MCC,
    STATS_PZ_BORN,
    STATS_PZ_COLLISIONS,
    STATS_PZ_IMPULSE,
    STATS_STEPWISE,
    STATS_SUPERELASTIC,
    STATS_WORK,
    wall_int_to_charge_kernel,
)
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
    MI_STATS_SIZE,
    TE_LUT_MAX_EV,
    TE_LUT_POINTS,
    TE_LUT_STEP_EV,
)
from .xe2_physics import XE3_DIRECT_THRESHOLD_EV, XE3_STEPWISE_THRESHOLD_EV

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


def _validate_bool(name: str, value: object) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise PIC2DValidationError(f"{name} must be a boolean, got {type(value).__name__}")
    return bool(value)


def _validate_positive_int(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer, got {type(value).__name__}")
    converted = int(value)
    if converted < 1:
        raise PIC2DValidationError(f"{name} must be >= 1, got {converted}")
    return converted


@dataclass(frozen=True, slots=True)
class SuperParticleBridgeConfig:
    """Validated configuration for the Tier 1.2 WarpBackend super-particle bridge."""

    enabled: bool = False
    prefer_smem_tile: bool = True
    fp32_compute: bool = False
    birth_queue_capacity: int = 32768
    wall_queue_capacity: int = 32768
    allow_operator_split_coulomb: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "enabled", _validate_bool("enabled", self.enabled))
        object.__setattr__(self, "prefer_smem_tile", _validate_bool("prefer_smem_tile", self.prefer_smem_tile))
        object.__setattr__(self, "fp32_compute", _validate_bool("fp32_compute", self.fp32_compute))
        object.__setattr__(
            self,
            "birth_queue_capacity",
            _validate_positive_int("birth_queue_capacity", self.birth_queue_capacity),
        )
        object.__setattr__(
            self,
            "wall_queue_capacity",
            _validate_positive_int("wall_queue_capacity", self.wall_queue_capacity),
        )
        object.__setattr__(
            self,
            "allow_operator_split_coulomb",
            _validate_bool("allow_operator_split_coulomb", self.allow_operator_split_coulomb),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "prefer_smem_tile": self.prefer_smem_tile,
            "fp32_compute": self.fp32_compute,
            "birth_queue_capacity": self.birth_queue_capacity,
            "wall_queue_capacity": self.wall_queue_capacity,
            "allow_operator_split_coulomb": self.allow_operator_split_coulomb,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SuperParticleBridgeConfig:
        if not isinstance(data, Mapping):
            raise PIC2DValidationError("SuperParticleBridgeConfig.from_dict expects a mapping")
        allowed = {
            "enabled",
            "prefer_smem_tile",
            "fp32_compute",
            "birth_queue_capacity",
            "wall_queue_capacity",
            "allow_operator_split_coulomb",
        }
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise PIC2DValidationError(f"Unknown SuperParticleBridgeConfig keys: {unknown}")
        return cls(**{key: data[key] for key in data})


if wp is not None:
    _F64 = wp.float64
    _F32 = wp.float32

    from .bspline_tsc import tsc_indices_1d, tsc_weights_vec

    @wp.func
    def _bridge_kinetic_energy(vx: _F64, vy: _F64, vz: _F64, mass_weight: _F64) -> _F64:
        c2 = _F64(299792458.0) * _F64(299792458.0)
        speed2 = vx * vx + vy * vy + vz * vz
        b2 = wp.min(speed2 / c2, _F64(0.999999999999))
        gm1 = b2 / (_F64(1.0) + wp.sqrt(_F64(1.0) - b2))
        return gm1 * mass_weight * c2

    @wp.func
    def _bridge_deposit_single_e_acc(
        rp: _F64,
        zp: _F64,
        w_p: _F64,
        q_mult: wp.int64,
        dr: _F64,
        dz: _F64,
        z_min: _F64,
        nr: int,
        nz: int,
        scale: _F64,
        fold_map: wp.array(dtype=wp.int32),
        shape_order: int,
        acc: wp.array(dtype=wp.int64),
    ):
        stride = nz + 1
        q_tot = wp.int64(wp.rint(w_p * scale))
        wp_scale = _F64(q_tot)
        if shape_order == 2:
            ur = wp.clamp(rp / dr, _F64(0.0), _F64(nr))
            uz = wp.clamp((zp - z_min) / dz, _F64(0.0), _F64(nz))
            kr = wp.clamp(int(wp.floor(ur + _F64(0.5))), 0, nr)
            kz = wp.clamp(int(wp.floor(uz + _F64(0.5))), 0, nz)
            dr_off = ur - _F64(kr)
            dz_off = uz - _F64(kz)
            ir = tsc_indices_1d(kr, nr + 1, 1)
            jz = tsc_indices_1d(kz, nz + 1, 0)
            wr = tsc_weights_vec(dr_off)
            wz = tsc_weights_vec(dz_off)
            sum_outer = wp.int64(0)
            for a in range(3):
                row = ir[a] * stride
                wra = wr[a]
                for b in range(3):
                    if not (a == 1 and b == 1):
                        cv = wp.int64(wp.rint((wra * wz[b]) * wp_scale))
                        sum_outer = sum_outer + cv
                        if cv != wp.int64(0):
                            wp.atomic_add(acc, fold_map[row + jz[b]], cv * q_mult)
            c_center = q_tot - sum_outer
            if c_center != wp.int64(0):
                wp.atomic_add(acc, fold_map[ir[1] * stride + jz[1]], c_center * q_mult)
        else:
            fr = rp / dr
            fz = (zp - z_min) / dz
            i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
            j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
            s = fr - _F64(i)
            t = fz - _F64(j)
            w00 = (_F64(1.0) - s) * (_F64(1.0) - t)
            w10 = s * (_F64(1.0) - t)
            w01 = (_F64(1.0) - s) * t
            base = i * stride + j
            c00 = wp.int64(wp.rint(w00 * wp_scale))
            c10 = wp.int64(wp.rint(w10 * wp_scale))
            c01 = wp.int64(wp.rint(w01 * wp_scale))
            c11 = q_tot - (c00 + c10 + c01)
            wp.atomic_add(acc, base, c00 * q_mult)
            wp.atomic_add(acc, base + stride, c10 * q_mult)
            wp.atomic_add(acc, base + 1, c01 * q_mult)
            wp.atomic_add(acc, base + stride + 1, c11 * q_mult)

    @wp.kernel
    def _reset_step_queue_counts_kernel(
        birth_count: wp.array(dtype=wp.int32),
        birth_e_count: wp.array(dtype=wp.int32),
        wall_queue_count: wp.array(dtype=wp.int32),
    ):
        birth_count[0] = 0
        birth_e_count[0] = 0
        wall_queue_count[0] = 0

    @wp.kernel
    def _tick_rng_counter_kernel(counter: wp.array(dtype=wp.int32)):
        counter[0] = counter[0] + 1

    @wp.kernel
    def _deposit_births_and_tally_kernel(
        birth_count: wp.array(dtype=wp.int32),
        birth_capacity: int,
        slots: wp.array(dtype=wp.int32),
        e_capacity: int,
        i_capacity: int,
        birth_e_offset: wp.array(dtype=wp.int32),
        birth_charge_state: wp.array(dtype=wp.int32),
        birth_r: wp.array(dtype=_F64),
        birth_z: wp.array(dtype=_F64),
        birth_e_vz: wp.array(dtype=_F64),
        birth_e2_vz: wp.array(dtype=_F64),
        birth_e3_vz: wp.array(dtype=_F64),
        birth_i_vr: wp.array(dtype=_F64),
        birth_i_vt: wp.array(dtype=_F64),
        birth_i_vz: wp.array(dtype=_F64),
        birth_weight: wp.array(dtype=_F64),
        dr: _F64,
        dz: _F64,
        z_min: _F64,
        nr: int,
        nz: int,
        scale: _F64,
        e_mass_weight: _F64,
        i_mass_weight: _F64,
        deposit_e: int,
        acc_e: wp.array(dtype=wp.int64),
        acc_i: wp.array(dtype=wp.int64),
        birth_stats: wp.array(dtype=_F64),
        fold_map: wp.array(dtype=wp.int32),
        shape_order: int,
    ):
        k = wp.tid()
        raw_births = birth_count[0]
        n_queued = wp.min(raw_births, birth_capacity)
        if k >= n_queued:
            return
        q_m = wp.max(birth_charge_state[k], 1)
        e_off = birth_e_offset[k]
        de0 = slots[0] + e_off
        di = slots[1] + k
        if de0 + q_m > e_capacity or di >= i_capacity:
            return
        rp = birth_r[k]
        zp = birth_z[k]
        w_p = birth_weight[k]
        q_i64 = wp.int64(q_m)
        _bridge_deposit_single_e_acc(
            rp, zp, w_p, q_i64, dr, dz, z_min, nr, nz, scale, fold_map, shape_order, acc_i,
        )
        if deposit_e != 0:
            _bridge_deposit_single_e_acc(
                rp, zp, w_p, q_i64, dr, dz, z_min, nr, nz, scale, fold_map, shape_order, acc_e,
            )
        ivr = birth_i_vr[k]
        ivt = birth_i_vt[k]
        ivz = birth_i_vz[k]
        ke_born = _bridge_kinetic_energy(ivr, ivt, ivz, i_mass_weight * w_p)
        if q_m == 1:
            pz_born = (i_mass_weight * ivz + e_mass_weight * birth_e_vz[k]) * w_p
            wp.atomic_add(birth_stats, 0, ke_born)
            wp.atomic_add(birth_stats, 1, pz_born)
        else:
            pz_sec = birth_e_vz[k] + birth_e2_vz[k]
            if q_m >= 3:
                pz_sec = pz_sec + birth_e3_vz[k]
            pz_born = (i_mass_weight * ivz + e_mass_weight * pz_sec) * w_p
            wp.atomic_add(birth_stats, 2, ke_born)
            wp.atomic_add(birth_stats, 3, pz_born)

    @wp.kernel
    def _cell_electron_te_f32_kernel(
        r: wp.array(dtype=_F32), z: wp.array(dtype=_F32),
        vr: wp.array(dtype=_F32), vt: wp.array(dtype=_F32), vz: wp.array(dtype=_F32),
        alive: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32),
        dr: _F64, dz: _F64, z_min: _F64, nr: int, nz: int,
        cell_cnt: wp.array(dtype=_F64), cell_ke_ev: wp.array(dtype=_F64),
        e_weight: wp.array(dtype=_F64), weighted: int,
    ):
        p = wp.tid()
        if p >= slots[0] or alive[p] == 0:
            return
        ci = wp.clamp(int(wp.floor(_F64(r[p]) / dr)), 0, nr - 1)
        cj = wp.clamp(int(wp.floor((_F64(z[p]) - z_min) / dz)), 0, nz - 1)
        cell = ci * nz + cj
        vr_d = _F64(vr[p])
        vt_d = _F64(vt[p])
        vz_d = _F64(vz[p])
        v2 = vr_d * vr_d + vt_d * vt_d + vz_d * vz_d
        ke_ev = _F64(0.5) * _F64(9.1093837139e-31) * v2 / _F64(1.602176634e-19)
        w_p = e_weight[p] if weighted != 0 else _F64(1.0)
        wp.atomic_add(cell_cnt, cell, w_p)
        wp.atomic_add(cell_ke_ev, cell, w_p * ke_ev)

    @wp.kernel
    def _stepwise_spawn_e_and_deposit_f64_kernel(
        step_flag: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), e_capacity: int, flag_bound: int,
        i_r: wp.array(dtype=_F64), i_z: wp.array(dtype=_F64),
        sec_vr: wp.array(dtype=_F64), sec_vt: wp.array(dtype=_F64), sec_vz: wp.array(dtype=_F64),
        e_r: wp.array(dtype=_F64), e_z: wp.array(dtype=_F64),
        e_vr: wp.array(dtype=_F64), e_vt: wp.array(dtype=_F64), e_vz: wp.array(dtype=_F64),
        e_alive: wp.array(dtype=wp.int32), e_charge: wp.array(dtype=wp.int32),
        mi_stats: wp.array(dtype=_F64),
        i_weight: wp.array(dtype=_F64), e_weight: wp.array(dtype=_F64), weighted: int,
        dr: _F64, dz: _F64, z_min: _F64, nr: int, nz: int, scale: _F64,
        fold_map: wp.array(dtype=wp.int32), shape_order: int, acc_e: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        n = wp.min(slots[1], flag_bound)
        if p >= n or step_flag[p] == 0:
            return
        de = slots[0] + offsets[p]
        if de >= e_capacity:
            wp.atomic_add(mi_stats, MI_OVERFLOW, _F64(1.0))
            return
        rp = i_r[p]
        zp = i_z[p]
        w_p = i_weight[p] if weighted != 0 else _F64(1.0)
        e_r[de] = rp
        e_z[de] = zp
        e_vr[de] = sec_vr[p]
        e_vt[de] = sec_vt[p]
        e_vz[de] = sec_vz[p]
        e_alive[de] = 1
        e_charge[de] = 1
        e_weight[de] = w_p
        _bridge_deposit_single_e_acc(
            rp, zp, w_p, wp.int64(1), dr, dz, z_min, nr, nz, scale, fold_map, shape_order, acc_e,
        )

    @wp.kernel
    def _stepwise_spawn_e_and_deposit_f32_kernel(
        step_flag: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32), e_capacity: int, flag_bound: int,
        i_r: wp.array(dtype=_F64), i_z: wp.array(dtype=_F64),
        sec_vr: wp.array(dtype=_F64), sec_vt: wp.array(dtype=_F64), sec_vz: wp.array(dtype=_F64),
        e_r_f32: wp.array(dtype=_F32), e_z_f32: wp.array(dtype=_F32),
        e_vr_f32: wp.array(dtype=_F32), e_vt_f32: wp.array(dtype=_F32), e_vz_f32: wp.array(dtype=_F32),
        e_alive: wp.array(dtype=wp.int32), e_charge: wp.array(dtype=wp.int32),
        mi_stats: wp.array(dtype=_F64),
        i_weight: wp.array(dtype=_F64), e_weight: wp.array(dtype=_F64), weighted: int,
        dr: _F64, dz: _F64, z_min: _F64, nr: int, nz: int, scale: _F64,
        fold_map: wp.array(dtype=wp.int32), shape_order: int, acc_e: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        n = wp.min(slots[1], flag_bound)
        if p >= n or step_flag[p] == 0:
            return
        de = slots[0] + offsets[p]
        if de >= e_capacity:
            wp.atomic_add(mi_stats, MI_OVERFLOW, _F64(1.0))
            return
        rp = i_r[p]
        zp = i_z[p]
        w_p = i_weight[p] if weighted != 0 else _F64(1.0)
        e_r_f32[de] = _F32(rp)
        e_z_f32[de] = _F32(zp)
        e_vr_f32[de] = _F32(sec_vr[p])
        e_vt_f32[de] = _F32(sec_vt[p])
        e_vz_f32[de] = _F32(sec_vz[p])
        e_alive[de] = 1
        e_charge[de] = 1
        e_weight[de] = w_p
        _bridge_deposit_single_e_acc(
            rp, zp, w_p, wp.int64(1), dr, dz, z_min, nr, nz, scale, fold_map, shape_order, acc_e,
        )

    @wp.kernel
    def _merge_super_stats_kernel(
        super_stats: wp.array(dtype=_F64),
        birth_stats: wp.array(dtype=_F64),
        backend_stats: wp.array(dtype=_F64),
        idx_e_wcounts: int,
        idx_exc_levels: int,
        n_exc_levels: int,
        idx_stepwise: int,
        idx_superelastic: int,
        idx_ion_plume: int,
        has_mi: int,
        mi_stats: wp.array(dtype=_F64),
    ):
        backend_stats[STATS_WORK] = backend_stats[STATS_WORK] + super_stats[SUPER_STAT_WORK]
        backend_stats[STATS_MAX_SPEED2] = wp.max(backend_stats[STATS_MAX_SPEED2], super_stats[SUPER_STAT_MAX_SPEED2])
        backend_stats[STATS_INVALID] = backend_stats[STATS_INVALID] + super_stats[SUPER_STAT_INVALID]
        for k in range(3):
            cnt = super_stats[SUPER_STAT_ANODE_COUNT + k]
            backend_stats[STATS_E_COUNTS + k] = backend_stats[STATS_E_COUNTS + k] + cnt
            backend_stats[idx_e_wcounts + k] = backend_stats[idx_e_wcounts + k] + cnt
            backend_stats[STATS_E_ENERGY + k] = backend_stats[STATS_E_ENERGY + k] + super_stats[SUPER_STAT_ANODE_ENERGY + k]
        backend_stats[STATS_ANOMALOUS] = backend_stats[STATS_ANOMALOUS] + super_stats[SUPER_STAT_BOHM_HITS]
        backend_stats[STATS_MCC + 0] = backend_stats[STATS_MCC + 0] + super_stats[SUPER_STAT_MCC_CANDIDATES]
        backend_stats[STATS_MCC + 1] = backend_stats[STATS_MCC + 1] + super_stats[SUPER_STAT_MCC_ELASTIC]
        backend_stats[STATS_MCC + 2] = backend_stats[STATS_MCC + 2] + super_stats[SUPER_STAT_MCC_EXCITATION]
        backend_stats[STATS_MCC + 3] = backend_stats[STATS_MCC + 3] + super_stats[SUPER_STAT_MCC_IONIZATION]
        backend_stats[STATS_MCC + 4] = backend_stats[STATS_MCC + 4] + super_stats[SUPER_STAT_MCC_NULL]
        for k in range(n_exc_levels):
            backend_stats[idx_exc_levels + k] = (
                backend_stats[idx_exc_levels + k] + super_stats[SUPER_STAT_EXC_LEVELS + k]
            )
        backend_stats[idx_stepwise] = backend_stats[idx_stepwise] + super_stats[SUPER_STAT_META_STEPWISE]
        backend_stats[idx_superelastic] = backend_stats[idx_superelastic] + super_stats[SUPER_STAT_META_SUPERELASTIC]
        backend_stats[idx_ion_plume] = backend_stats[idx_ion_plume] + super_stats[SUPER_STAT_ION_PLUME]
        backend_stats[STATS_PZ_IMPULSE] = backend_stats[STATS_PZ_IMPULSE] + super_stats[SUPER_STAT_PZ_IMPULSE]
        backend_stats[STATS_PZ_COLLISIONS] = backend_stats[STATS_PZ_COLLISIONS] + super_stats[SUPER_STAT_PZ_COLLISIONS]
        backend_stats[STATS_KE_BORN] = backend_stats[STATS_KE_BORN] + birth_stats[0]
        backend_stats[STATS_PZ_BORN] = backend_stats[STATS_PZ_BORN] + birth_stats[1]
        if has_mi != 0:
            mi_stats[MI_DIRECT_XE2] = mi_stats[MI_DIRECT_XE2] + super_stats[SUPER_STAT_MI_DIRECT_XE2]
            mi_stats[MI_DIRECT_XE3] = mi_stats[MI_DIRECT_XE3] + super_stats[SUPER_STAT_MI_DIRECT_XE3]
            mi_stats[MI_E_BORN] = mi_stats[MI_E_BORN] + super_stats[SUPER_STAT_MI_E_BORN]
            mi_stats[MI_I_BORN] = mi_stats[MI_I_BORN] + super_stats[SUPER_STAT_MI_I_BORN]
            mi_stats[MI_INELASTIC_EV] = mi_stats[MI_INELASTIC_EV] + super_stats[SUPER_STAT_MI_INELASTIC_EV]
            mi_stats[MI_KE_BORN] = mi_stats[MI_KE_BORN] + birth_stats[2]
            mi_stats[MI_PZ_BORN] = mi_stats[MI_PZ_BORN] + birth_stats[3]
            mi_stats[MI_PZ_COLL] = mi_stats[MI_PZ_COLL] + super_stats[SUPER_STAT_MI_PZ_COLL]


class WarpSuperParticleBridge:
    """CUDA-graph-safe production bridge between ``WarpBackend`` and the Tier 1.2 super-kernel."""

    def __init__(
        self,
        backend: Any,
        config: SuperParticleBridgeConfig | None = None,
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        if not super_particle_available():
            raise PIC2DDeviceError("CUDA + NVRTC/nvcc + Driver API required for WarpSuperParticleBridge")
        dev = getattr(backend, "device", None)
        if dev is None or not getattr(dev, "is_cuda", False):
            raise PIC2DDeviceError("WarpSuperParticleBridge requires a CUDA WarpBackend")

        self.config = config if config is not None else SuperParticleBridgeConfig(enabled=True)
        self.device = dev
        kernels = get_cuda_super_particle_kernels(dev)
        if kernels is None:
            raise PIC2DDeviceError(f"Failed to compile/load CudaSuperParticleKernels on {dev}")
        self.kernels: CudaSuperParticleKernels = kernels

        # Pre-load Warp helper modules so first wp.ScopedCapture never triggers JIT compilation
        from . import bspline_tsc, warp_multispecies

        wp.load_module(module=bspline_tsc, device=dev)
        if getattr(backend, "multispecies", None) is not None:
            wp.load_module(module=warp_multispecies, device=dev)
        wp.load_module(module=sys.modules[__name__], device=dev)

        # Persistent fixed-address device buffers (never reallocated during stepping -> CUDA-graph-safe)
        self.buffers: SuperParticleBuffers = SuperParticleBuffers.allocate(
            dev,
            birth_capacity=self.config.birth_queue_capacity,
            wall_queue_capacity=self.config.wall_queue_capacity,
        )
        self._species_overflow = wp.zeros(1, dtype=wp.int32, device=dev)
        self._rng_step_counter = wp.zeros(1, dtype=wp.int32, device=dev)
        # [0]=mcc_ke_born, [1]=mcc_pz_born, [2]=mi_ke_born, [3]=mi_pz_born
        self._birth_stats = wp.zeros(4, dtype=wp.float64, device=dev)
        self._dummy_i64 = wp.zeros(1, dtype=wp.int64, device=dev)
        self._dummy_mi_stats = wp.zeros(MI_STATS_SIZE, dtype=wp.float64, device=dev)

        # If 1D axial alpha(z) is configured without 2D local ECDI, broadcast once to a 2D nodal array
        self._alpha_2d_from_z: Any | None = None
        if getattr(backend, "local_ecdi", None) is None and bool(getattr(backend, "anomalous_use_z", False)):
            grid = backend.masks.grid
            nr, nz = grid.cell_shape
            alpha_z_1d = np.asarray(backend.config.anomalous.alpha_at_z(grid.z_m), dtype=np.float64)
            alpha_2d_host = np.ascontiguousarray(
                np.broadcast_to(alpha_z_1d[None, :], (nr + 1, nz + 1)).ravel(),
                dtype=np.float64,
            )
            self._alpha_2d_from_z = wp.array(alpha_2d_host, dtype=wp.float64, device=dev)

        self._super_cfg_cache: dict[tuple[bool, int, int, bool, bool, bool], SuperParticleConfig] = {}
        if self.uses_fp32_soa(backend):
            ensure_f32 = getattr(backend, "_ensure_electron_fp32_buffers", None)
            if callable(ensure_f32):
                ensure_f32()
        self._install_multispecies_hook(backend)
        self.super_config: SuperParticleConfig = self.build_super_config(backend, fuse_deposit=True)
        self.last_kernel_variant: str = "noop"

    def _install_multispecies_hook(self, backend: Any) -> None:
        """Hook ``backend.multispecies.launch`` so direct Xe2+/Xe3+ runs fused in the super-kernel
        while stepwise ``Xe+ -> Xe2+`` / ``Xe2+ -> Xe3+`` runs cleanly with FP32 SoA + ``acc_e`` support.
        """
        ms = getattr(backend, "multispecies", None)
        if ms is None or getattr(ms, "_super_bridge_hooked", False):
            return
        bridge = self

        def _launch_stepwise_only(
            backend_arg: Any,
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
            cfg = ms.config
            if not (cfg.include_stepwise_xe_plus and e_dim and i_dim):
                return
            from .warp_multispecies import (
                cell_electron_te_kernel,
                stepwise_commit_kernel,
                stepwise_promote_kernel,
            )

            dev = ms.device
            grid = ms.grid
            geom = grid.geometry
            weighted = 1 if getattr(backend_arg, "weighted_particles", False) else 0
            use_fp32 = bridge.uses_fp32_soa(backend_arg) and getattr(electrons, "r_f32", None) is not None
            shape_order = int(getattr(backend_arg, "shape_order", 1))

            ms.cell_cnt.zero_()
            ms.cell_ke_ev.zero_()
            if use_fp32:
                wp.launch(
                    _cell_electron_te_f32_kernel,
                    dim=e_dim,
                    inputs=[
                        electrons.r_f32, electrons.z_f32, electrons.vr_f32, electrons.vt_f32, electrons.vz_f32,
                        electrons.alive_flags, backend_arg.slots,
                        grid.dr_m, grid.dz_m, geom.z_min_m, ms.nr, ms.nz,
                        ms.cell_cnt, ms.cell_ke_ev,
                        electrons.weight_mult, weighted,
                    ],
                    device=dev,
                )
            else:
                wp.launch(
                    cell_electron_te_kernel,
                    dim=e_dim,
                    inputs=[
                        electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                        electrons.alive_flags, backend_arg.slots,
                        grid.dr_m, grid.dz_m, geom.z_min_m, ms.nr, ms.nz,
                        ms.cell_cnt, ms.cell_ke_ev,
                        electrons.weight_mult, weighted,
                    ],
                    device=dev,
                )
            wp.launch(
                stepwise_promote_kernel,
                dim=i_dim,
                inputs=[
                    ions.r, ions.z, ions.alive_flags, ions.charge_state, backend_arg.slots,
                    ms.seed_table, 1, 0, backend_arg.step_counter,
                    ms.cell_cnt, ms.cell_ke_ev, ms.cell_vol,
                    ms.macro_weight, ms.dt_s * ms.ion_subcycle,
                    ms.k12_lut, ms.k23_lut, TE_LUT_POINTS, TE_LUT_STEP_EV, TE_LUT_MAX_EV,
                    1 if cfg.include_xe3 else 0,
                    cfg.stepwise_threshold_ev, XE3_STEPWISE_THRESHOLD_EV,
                    grid.dr_m, grid.dz_m, geom.z_min_m, ms.nr, ms.nz, FIXED_POINT_SCALE,
                    backend_arg.acc_i, ms.step_flag,
                    ms.step_sec[0], ms.step_sec[1], ms.step_sec[2],
                    ELECTRON_MASS_KG * ms.macro_weight, ms.stats, i_dim,
                    ions.weight_mult, weighted,
                ],
                device=dev,
            )
            wp.utils.array_scan(ms.step_flag[:i_dim], ms.step_offsets[:i_dim], inclusive=False)
            if use_fp32:
                wp.launch(
                    _stepwise_spawn_e_and_deposit_f32_kernel,
                    dim=i_dim,
                    inputs=[
                        ms.step_flag, ms.step_offsets, backend_arg.slots, electrons.capacity, i_dim,
                        ions.r, ions.z, ms.step_sec[0], ms.step_sec[1], ms.step_sec[2],
                        electrons.r_f32, electrons.z_f32, electrons.vr_f32, electrons.vt_f32, electrons.vz_f32,
                        electrons.alive_flags, electrons.charge_state, ms.stats,
                        ions.weight_mult, electrons.weight_mult, weighted,
                        grid.dr_m, grid.dz_m, geom.z_min_m, ms.nr, ms.nz, FIXED_POINT_SCALE,
                        backend_arg.tsc_fold_map, shape_order, backend_arg.acc_e,
                    ],
                    device=dev,
                )
            else:
                wp.launch(
                    _stepwise_spawn_e_and_deposit_f64_kernel,
                    dim=i_dim,
                    inputs=[
                        ms.step_flag, ms.step_offsets, backend_arg.slots, electrons.capacity, i_dim,
                        ions.r, ions.z, ms.step_sec[0], ms.step_sec[1], ms.step_sec[2],
                        electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz,
                        electrons.alive_flags, electrons.charge_state, ms.stats,
                        ions.weight_mult, electrons.weight_mult, weighted,
                        grid.dr_m, grid.dz_m, geom.z_min_m, ms.nr, ms.nz, FIXED_POINT_SCALE,
                        backend_arg.tsc_fold_map, shape_order, backend_arg.acc_e,
                    ],
                    device=dev,
                )
            wp.launch(
                stepwise_commit_kernel,
                dim=1,
                inputs=[ms.step_flag, ms.step_offsets, backend_arg.slots, electrons.capacity, i_dim],
                device=dev,
            )

        ms.launch = _launch_stepwise_only
        ms._super_bridge_hooked = True

    def uses_fp32_soa(self, backend: Any) -> bool:
        """Return True when the bridge should execute directly on persistent FP32 electron SoA buffers."""
        return bool(self.config.fp32_compute or getattr(backend, "particle_fp32", False))

    @staticmethod
    def can_accelerate(
        backend: Any,
        config: SuperParticleBridgeConfig | None = None,
    ) -> tuple[bool, str]:
        """Return ``(supported, reason)`` for whether ``backend`` can use the fused super-kernel."""
        if wp is None or not super_particle_available():
            return False, "CUDA + NVRTC/nvcc + Driver API unavailable"
        dev = getattr(backend, "device", None)
        if dev is None or not getattr(dev, "is_cuda", False):
            return False, "WarpBackend device is not CUDA"
        shape_order = int(getattr(backend, "shape_order", 1))
        if shape_order not in (1, 2):
            return (
                False,
                f"shape_order={shape_order} is not supported by the super-kernel (requires shape_order in (1, 2))",
            )
        exact_ecsim = bool(getattr(backend, "exact_ecsim_active", False))
        pusher_mode_int = int(getattr(backend, "pusher_mode_int", 0))
        if not exact_ecsim and pusher_mode_int != 0:
            mode_name = getattr(getattr(backend, "config", None), "pusher_mode", pusher_mode_int)
            return (
                False,
                f"pusher_mode={mode_name!r} is not supported by the super-kernel (requires 'boris' or ECsim midpoint)",
            )
        if getattr(backend, "coulomb", None) is not None:
            sp_cfg = config if config is not None else getattr(getattr(backend, "config", None), "super_particle", None)
            allow_coulomb = True if sp_cfg is None else bool(getattr(sp_cfg, "allow_operator_split_coulomb", True))
            if not allow_coulomb:
                return False, "Coulomb collisions disabled for super-kernel (allow_operator_split_coulomb=False)"
        if bool(getattr(backend, "weighted_particles", False)):
            return False, "variable-weight macro-particle resampling is not supported by the super-kernel"
        mcc = getattr(backend, "mcc", None)
        if mcc is not None:
            exc_count = int(getattr(backend, "exc_count", 1))
            max_exc = min(SUPER_MAX_EXC_LEVELS, MAX_EXCITATION_LEVELS)
            if exc_count < 1 or exc_count > max_exc:
                return (
                    False,
                    f"multi-level excitation exc_count={exc_count} exceeds supported limit (1..{max_exc})",
                )
        return True, "ok"

    def build_super_config(
        self,
        backend: Any,
        *,
        fuse_deposit: bool = True,
    ) -> SuperParticleConfig:
        """Build an exact :class:`SuperParticleConfig` from a live ``WarpBackend`` instance."""
        cfg = backend.config
        grid = backend.masks.grid
        geom = grid.geometry
        nr, nz = grid.cell_shape

        anomalous = cfg.anomalous
        has_local_ecdi = getattr(backend, "local_ecdi", None) is not None
        has_alpha_z = (not has_local_ecdi) and bool(getattr(backend, "anomalous_use_z", False))
        alpha_scalar = float(anomalous.alpha) if anomalous is not None else 0.0
        bohm_enabled = bool(has_local_ecdi or has_alpha_z or (anomalous is not None and alpha_scalar > 0.0))
        use_local_alpha = bool(has_local_ecdi or has_alpha_z)
        bohm_mode = (1 if anomalous.rotation else 0) if anomalous is not None else 1

        mcc = getattr(backend, "mcc", None)
        mcc_enabled = mcc is not None
        spatial_on = bool(getattr(backend, "spatial_on", False)) and (getattr(backend, "neutral_model", None) is not None)
        has_plume = bool(getattr(backend, "has_plume", False))

        ms = getattr(backend, "multispecies", None)
        mi_direct_enabled = bool(
            ms is not None
            and (ms.config.include_direct_double or ms.config.include_xe3)
            and float(ms.nu_max) > 0.0
        )

        if mcc_enabled:
            table = mcc.table
            nu_max = float(mcc.nu_max)
            n_energy_bins = int(table.point_count)
            dlog_e = float(table.energy_step_ev)
            e_max = float(table.energy_max_ev)
            n_exc = int(table.excitation_count)
            threshold_exc = float(table.excitation_thresholds_ev[0])
            threshold_ion = float(table.thresholds_ev[table.ionization_row])
            ion_thermal = sqrt(BOLTZMANN_J_PER_K * float(cfg.mcc.neutral_temperature_k) / float(backend.ion.mass_kg))
        else:
            nu_max = 0.0
            n_energy_bins = 0
            dlog_e = 0.05
            e_max = 2000.0
            n_exc = 1
            threshold_exc = 8.32
            threshold_ion = 12.13
            ion_thermal = float(ms.ion_thermal) if ms is not None else 137.0

        if mcc_enabled or mi_direct_enabled:
            if spatial_on:
                # Per-cell absolute neutral density lives in backend.neutral_model.density
                neutral_layout = 1
                n_neutral_scalar = 0.0
            elif has_plume:
                # Two-zone cell shape in backend.neutral_shape multiplied by backend.neutral_density_ctrl[0]
                neutral_layout = 1
                n_neutral_scalar = 0.0
            else:
                # Uniform neutral density dynamically tracked via backend.neutral_density_ctrl[0] (graph-safe)
                neutral_layout = 0
                n_neutral_scalar = 1.0
        else:
            neutral_layout = 0
            n_neutral_scalar = 0.0

        meta_on = bool(
            getattr(backend, "meta_on", False)
            and mcc_enabled
            and getattr(mcc, "metastables", None) is not None
            and spatial_on
        )
        if meta_on:
            meta = mcc.metastables
            meta_points = int(meta.table.point_count)
            meta_step_ev = float(meta.table.energy_step_ev)
            meta_max_ev = float(meta.table.energy_max_ev)
            meta_threshold = float(meta.stepwise_threshold_ev)
            meta_energy = float(meta.pool_energy_ev)
        else:
            meta_points = 0
            meta_step_ev = 0.05
            meta_max_ev = 2000.0
            meta_threshold = 3.815
            meta_energy = 8.315

        if mi_direct_enabled and ms is not None:
            mi_include_d2 = bool(ms.config.include_direct_double)
            mi_include_d3 = bool(ms.config.include_xe3)
            mi_nu_max = float(ms.nu_max)
            mi_points = int(ms.table_points)
            mi_step_ev = float(ms.table_step_ev)
            mi_max_ev = float(ms.table_max_ev)
            mi_th_d2 = float(ms.config.direct_threshold_ev)
            mi_th_d3 = float(XE3_DIRECT_THRESHOLD_EV)
            mi_ion_thermal = float(ms.ion_thermal)
        else:
            mi_include_d2 = False
            mi_include_d3 = False
            mi_nu_max = 0.0
            mi_points = 0
            mi_step_ev = 0.1
            mi_max_ev = 2000.0
            mi_th_d2 = 33.34
            mi_th_d3 = float(XE3_DIRECT_THRESHOLD_EV)
            mi_ion_thermal = float(ion_thermal)

        ec_gather = 2 if bool(getattr(backend, "exact_ecsim_active", False)) else (
            1 if bool(getattr(backend, "ec_gather_active", False)) else 0
        )
        weighted = bool(getattr(backend, "weighted_particles", False))

        r_max = float(grid.r_m[-1])
        z_min = float(geom.z_min_m)
        z_max = float(geom.domain_z_max_m)

        return SuperParticleConfig(
            nr=int(nr),
            nz=int(nz),
            dr=float(grid.dr_m),
            dz=float(grid.dz_m),
            r_max=r_max,
            z_min=z_min,
            z_max=z_max,
            dt=float(cfg.dt_s),
            charge=float(backend.electron.charge_c),
            mass=float(backend.electron.mass_kg),
            weight=float(cfg.macro_weight),
            fixed_point_scale=FIXED_POINT_SCALE,
            ion_mass_weight=float(backend.ion.mass_kg * cfg.macro_weight),
            ion_thermal=float(ion_thermal),
            bohm_enabled=bohm_enabled,
            alpha_scalar=alpha_scalar,
            use_local_alpha=use_local_alpha,
            bohm_mode=bohm_mode,
            mcc_enabled=mcc_enabled,
            nu_max=nu_max,
            n_energy_bins=n_energy_bins,
            e_min=0.0,
            dlog_e=dlog_e,
            e_max=e_max,
            n_exc=n_exc,
            threshold_exc=threshold_exc,
            threshold_ion=threshold_ion,
            vahedi_b_ev=float(VAHEDI_SURENDRA_B_EV),
            mcc_log_grid=False,
            n_neutral_scalar=n_neutral_scalar,
            neutral_layout=neutral_layout,
            has_plume=has_plume,
            z_exit=float(geom.z_max_m),
            r_outer=float(geom.max_radius_m),
            r_exit=float(geom.exit_radius_m),
            ec_gather=ec_gather,
            relativistic=True,
            fp32_compute=self.uses_fp32_soa(backend),
            fuse_deposit=bool(fuse_deposit),
            deposit_ecsim_sigma=False,
            ecsim_mass_coeff=0.0,
            weighted=weighted,
            rng_seed=int(cfg.seed),
            shape_order=int(getattr(backend, "shape_order", 1)),
            spatial_on=spatial_on,
            sink_unit=float(SINK_FIXED_POINT),
            meta_on=meta_on,
            meta_points=meta_points,
            meta_step_ev=meta_step_ev,
            meta_max_ev=meta_max_ev,
            meta_threshold=meta_threshold,
            meta_energy=meta_energy,
            mi_direct_enabled=mi_direct_enabled,
            mi_include_d2=mi_include_d2,
            mi_include_d3=mi_include_d3,
            mi_nu_max=mi_nu_max,
            mi_points=mi_points,
            mi_step_ev=mi_step_ev,
            mi_max_ev=mi_max_ev,
            mi_th_d2=mi_th_d2,
            mi_th_d3=mi_th_d3,
            mi_ion_thermal=mi_ion_thermal,
        )

    def _get_cached_config(self, backend: Any, fuse_deposit: bool) -> SuperParticleConfig:
        ec_gather = 2 if bool(getattr(backend, "exact_ecsim_active", False)) else (
            1 if bool(getattr(backend, "ec_gather_active", False)) else 0
        )
        shape_order = int(getattr(backend, "shape_order", 1))
        use_fp32 = self.uses_fp32_soa(backend)
        meta_on = bool(getattr(backend, "meta_on", False))
        has_ms = getattr(backend, "multispecies", None) is not None
        key = (bool(fuse_deposit), ec_gather, shape_order, use_fp32, meta_on, has_ms)
        sp_cfg = self._super_cfg_cache.get(key)
        if sp_cfg is None:
            sp_cfg = self.build_super_config(backend, fuse_deposit=fuse_deposit)
            self._super_cfg_cache[key] = sp_cfg
        return sp_cfg

    def launch_fused_electron_step(
        self,
        backend: Any,
        *,
        fixed_shape: bool,
        fuse_deposit: bool = True,
        flush_wall_charge: bool = False,
    ) -> None:
        """Launch the 100% CUDA-graph-capturable fused electron step on ``backend``.

        Replaces ``push_e + bohm + mcc(+meta) + direct_xe2/xe3 + spawn + deposit_e``
        in a single register-resident pass followed (when MCC or direct multi-species
        ionization is enabled) by device-side birth deposition, ``commit_births``,
        and ``advance_slots``.
        """
        supported, reason = self.can_accelerate(backend, self.config)
        if not supported:
            raise PIC2DValidationError(f"WarpSuperParticleBridge cannot accelerate backend: {reason}")

        electrons = backend.species["e"]
        ions = backend.species["i"]
        dim = int(electrons.capacity) if fixed_shape else int(electrons.bound)
        if dim <= 0:
            self.last_kernel_variant = "noop"
            return

        dev = self.device
        sp_cfg = self._get_cached_config(backend, fuse_deposit)
        self.super_config = sp_cfg
        use_fp32 = self.uses_fp32_soa(backend)
        if use_fp32 and getattr(electrons, "r_f32", None) is None:
            ensure_f32 = getattr(backend, "_ensure_electron_fp32_buffers", None)
            if callable(ensure_f32):
                ensure_f32()
        e_r = electrons.r_f32 if (use_fp32 and getattr(electrons, "r_f32", None) is not None) else electrons.r
        e_z = electrons.z_f32 if (use_fp32 and getattr(electrons, "z_f32", None) is not None) else electrons.z
        e_vr = electrons.vr_f32 if (use_fp32 and getattr(electrons, "vr_f32", None) is not None) else electrons.vr
        e_vt = electrons.vt_f32 if (use_fp32 and getattr(electrons, "vt_f32", None) is not None) else electrons.vt
        e_vz = electrons.vz_f32 if (use_fp32 and getattr(electrons, "vz_f32", None) is not None) else electrons.vz

        # Reset per-step atomic queue counts (overflow counters & stats persist across the interval)
        wp.launch(
            _reset_step_queue_counts_kernel,
            dim=1,
            inputs=[self.buffers.birth_count, self.buffers.birth_e_count, self.buffers.wall_queue_count],
            device=dev,
        )
        if fuse_deposit:
            backend.acc_e.zero_()

        # Resolve live device field & collision table pointers from WarpBackend
        local_ecdi = getattr(backend, "local_ecdi", None)
        alpha_2d = local_ecdi.d_alpha_node if local_ecdi is not None else self._alpha_2d_from_z

        mcc = getattr(backend, "mcc", None)
        ms = getattr(backend, "multispecies", None)
        model = getattr(backend, "neutral_model", None)
        spatial_on = bool(getattr(backend, "spatial_on", False)) and (model is not None)
        meta_on = bool(sp_cfg.meta_on)
        mi_direct_active = bool(sp_cfg.mi_direct_enabled and ms is not None)

        if mcc is not None:
            sigma_tables = backend.table
            exc_thresholds = backend.exc_thresholds
        else:
            sigma_tables = None
            exc_thresholds = None

        if mcc is not None or mi_direct_active:
            if spatial_on:
                n_neutral = model.density
                neutral_scale = None
            elif bool(getattr(backend, "has_plume", False)):
                n_neutral = backend.neutral_shape
                neutral_scale = backend.neutral_density_ctrl
            else:
                n_neutral = None
                neutral_scale = backend.neutral_density_ctrl
        else:
            n_neutral = None
            neutral_scale = None

        if spatial_on:
            sink_iz = model.sink_iz
            gas_drift_r = model.drift_r
            gas_drift_t = model.drift_t
            gas_drift_z = model.drift_z
            gas_thermal = model.thermal
        else:
            sink_iz = None
            gas_drift_r = None
            gas_drift_t = None
            gas_drift_z = None
            gas_thermal = None

        if meta_on and model is not None:
            meta_density = model.meta_density
            meta_table = backend.meta_table
            branching_units = model.branching_units
            sink_exc = model.sink_exc
            sink_miz = model.sink_miz
            sink_msuper = model.sink_msuper
        else:
            meta_density = None
            meta_table = None
            branching_units = None
            sink_exc = None
            sink_miz = None
            sink_msuper = None

        mi_table = ms.table if mi_direct_active and ms is not None else None

        need_wall_flags = bool(getattr(backend, "see_active", False)) or (
            getattr(backend, "cut_cell_wall", None) is not None
        )
        wall_hit_flags = backend.see_hit_e if need_wall_flags else None

        self.last_kernel_variant = self.kernels.launch_electron_step(
            sp_cfg,
            r=e_r,
            z=e_z,
            vr=e_vr,
            vt=e_vt,
            vz=e_vz,
            alive=electrons.alive_flags,
            e_r=backend.e_r,
            e_z=backend.e_z,
            b_r=backend.b_r,
            b_z=backend.b_z,
            phi=backend.phi,
            tsc_fold_map=backend.tsc_fold_map if sp_cfg.shape_order == 2 else None,
            dim=dim,
            slots=backend.slots,
            slot_index=0,
            step_counter=self._rng_step_counter,
            weight_mult=electrons.weight_mult if sp_cfg.weighted else None,
            plasma_cell=backend.plasma_cell,
            plasma_node=backend.plasma_node,
            alpha_2d=alpha_2d,
            sigma_tables=sigma_tables,
            exc_thresholds=exc_thresholds,
            n_neutral=n_neutral,
            neutral_scale=neutral_scale,
            meta_density=meta_density,
            meta_table=meta_table,
            branching_units=branching_units,
            sink_iz=sink_iz,
            sink_exc=sink_exc,
            sink_miz=sink_miz,
            sink_msuper=sink_msuper,
            gas_drift_r=gas_drift_r,
            gas_drift_t=gas_drift_t,
            gas_drift_z=gas_drift_z,
            gas_thermal=gas_thermal,
            mi_table=mi_table,
            next_charge_acc=backend.acc_e if fuse_deposit else None,
            wall_acc=backend.acc_wall,
            wall_hit_flags=wall_hit_flags,
            buffers=self.buffers,
            prefer_smem_tile=self.config.prefer_smem_tile,
        )

        if mcc is not None or mi_direct_active:
            grid = backend.masks.grid
            wp.launch(
                _deposit_births_and_tally_kernel,
                dim=int(self.buffers.birth_capacity),
                inputs=[
                    self.buffers.birth_count,
                    int(self.buffers.birth_capacity),
                    backend.slots,
                    int(electrons.capacity),
                    int(ions.capacity),
                    self.buffers.birth_e_offset,
                    self.buffers.birth_charge_state,
                    self.buffers.birth_r,
                    self.buffers.birth_z,
                    self.buffers.birth_e_vz,
                    self.buffers.birth_e2_vz,
                    self.buffers.birth_e3_vz,
                    self.buffers.birth_i_vr,
                    self.buffers.birth_i_vt,
                    self.buffers.birth_i_vz,
                    self.buffers.birth_weight,
                    float(grid.dr_m),
                    float(grid.dz_m),
                    float(grid.geometry.z_min_m),
                    int(backend.nr),
                    int(backend.nz),
                    FIXED_POINT_SCALE,
                    float(backend.electron.mass_kg * backend.config.macro_weight),
                    float(backend.ion.mass_kg * backend.config.macro_weight),
                    1 if fuse_deposit else 0,
                    backend.acc_e,
                    backend.acc_i,
                    self._birth_stats,
                    backend.tsc_fold_map,
                    int(sp_cfg.shape_order),
                ],
                device=dev,
            )
            self.kernels.launch_commit_births(
                self.buffers,
                slots=backend.slots,
                e_capacity=int(electrons.capacity),
                i_capacity=int(ions.capacity),
                e_r=e_r,
                e_z=e_z,
                e_vr=e_vr,
                e_vt=e_vt,
                e_vz=e_vz,
                e_alive=electrons.alive_flags,
                i_r=ions.r,
                i_z=ions.z,
                i_vr=ions.vr,
                i_vt=ions.vt,
                i_vz=ions.vz,
                i_alive=ions.alive_flags,
                e_weight=electrons.weight_mult,
                i_weight=ions.weight_mult,
                e_charge=electrons.charge_state,
                i_charge=ions.charge_state,
                species_overflow=self._species_overflow,
                advance_slots=True,
            )

        if flush_wall_charge:
            wp.launch(
                wall_int_to_charge_kernel,
                dim=int(backend.node_count),
                inputs=[
                    backend.acc_wall,
                    ELEMENTARY_CHARGE_C * float(backend.config.macro_weight) / FIXED_POINT_SCALE,
                    backend.surface,
                ],
                device=dev,
            )

        # Advance device-resident Philox step counter so consecutive graph replays use distinct RNG keys
        wp.launch(_tick_rng_counter_kernel, dim=1, inputs=[self._rng_step_counter], device=dev)

    def accumulate_stats_to_backend(self, backend: Any) -> dict[str, float]:
        """Read interval super-kernel stats at ``_sync()``, enforce fail-closed guards, and merge into ``backend.stats``."""
        if self.uses_fp32_soa(backend):
            sync_f32 = getattr(backend, "_sync_electron_f32_to_f64", None)
            if callable(sync_f32):
                sync_f32()
        st = self.buffers.stats.numpy()
        bst = self._birth_stats.numpy()
        birth_ovf_dev = int(self.buffers.birth_overflow.numpy()[0])
        wall_ovf_dev = int(self.buffers.wall_queue_overflow.numpy()[0])
        species_ovf_dev = int(self._species_overflow.numpy()[0])

        record_d2h = getattr(backend, "_record_d2h_bytes", None)
        if callable(record_d2h):
            record_d2h(SUPER_STAT_COUNT * 8 + 4 * 8 + 3 * 4)

        birth_ovf = max(float(st[SUPER_STAT_BIRTH_OVERFLOW]), float(birth_ovf_dev))
        wall_ovf = max(float(st[SUPER_STAT_WALL_OVERFLOW]), float(wall_ovf_dev))
        species_ovf = float(species_ovf_dev)
        invalid = float(st[SUPER_STAT_INVALID])

        if birth_ovf != 0.0:
            raise PIC2DValidationError(
                f"super-particle birth queue overflowed capacity {self.buffers.birth_capacity} "
                f"({int(birth_ovf)} births dropped)"
            )
        if wall_ovf != 0.0:
            raise PIC2DValidationError(
                f"super-particle wall queue overflowed capacity {self.buffers.wall_queue_capacity} "
                f"({int(wall_ovf)} wall hits dropped)"
            )
        if species_ovf != 0.0:
            raise PIC2DValidationError(
                f"super-particle birth commit overflowed device species capacity ({int(species_ovf)} births dropped)"
            )
        if invalid != 0.0:
            raise PIC2DStabilityError(
                f"super-particle detected {int(invalid)} invalid out-of-domain jumps (Courant violation)"
            )

        mcc = getattr(backend, "mcc", None)
        exc_count = int(getattr(backend, "exc_count", 1)) if mcc is not None else 0
        n_exc_merge = min(exc_count, MAX_EXCITATION_LEVELS) if exc_count > 1 else 0
        exc_levels = [float(st[SUPER_STAT_EXC_LEVELS + k]) for k in range(min(exc_count, SUPER_MAX_EXC_LEVELS))]
        if n_exc_merge > 1 and sum(exc_levels[:n_exc_merge]) != float(st[SUPER_STAT_MCC_EXCITATION]):
            raise PIC2DValidationError(
                f"super-particle per-level excitation counts {exc_levels[:n_exc_merge]} "
                f"do not sum to total excitation tally {float(st[SUPER_STAT_MCC_EXCITATION])}"
            )

        ms = getattr(backend, "multispecies", None)
        has_mi = 1 if ms is not None else 0
        mi_stats = ms.stats if ms is not None else self._dummy_mi_stats

        wp.launch(
            _merge_super_stats_kernel,
            dim=1,
            inputs=[
                self.buffers.stats,
                self._birth_stats,
                backend.stats,
                int(STATS_E_WCOUNTS),
                int(STATS_EXC_LEVELS),
                int(n_exc_merge),
                int(STATS_STEPWISE),
                int(STATS_SUPERELASTIC),
                int(STATS_ION_PLUME),
                int(has_mi),
                mi_stats,
            ],
            device=self.device,
        )

        return {
            "work_j": float(st[SUPER_STAT_WORK]),
            "max_speed2": float(st[SUPER_STAT_MAX_SPEED2]),
            "invalid": invalid,
            "anode_count": float(st[SUPER_STAT_ANODE_COUNT]),
            "exit_count": float(st[SUPER_STAT_EXIT_COUNT]),
            "wall_count": float(st[SUPER_STAT_WALL_COUNT]),
            "anode_energy_j": float(st[SUPER_STAT_ANODE_ENERGY]),
            "exit_energy_j": float(st[SUPER_STAT_EXIT_ENERGY]),
            "wall_energy_j": float(st[SUPER_STAT_WALL_ENERGY]),
            "bohm_hits": float(st[SUPER_STAT_BOHM_HITS]),
            "mcc_candidates": float(st[SUPER_STAT_MCC_CANDIDATES]),
            "mcc_elastic": float(st[SUPER_STAT_MCC_ELASTIC]),
            "mcc_excitation": float(st[SUPER_STAT_MCC_EXCITATION]),
            "mcc_exc_levels": exc_levels,
            "mcc_ionization": float(st[SUPER_STAT_MCC_IONIZATION]),
            "mcc_null": float(st[SUPER_STAT_MCC_NULL]),
            "mcc_inelastic_j": float(st[SUPER_STAT_MCC_INELASTIC_J]),
            "meta_stepwise": float(st[SUPER_STAT_META_STEPWISE]),
            "meta_superelastic": float(st[SUPER_STAT_META_SUPERELASTIC]),
            "ion_plume": float(st[SUPER_STAT_ION_PLUME]),
            "mi_direct_xe2": float(st[SUPER_STAT_MI_DIRECT_XE2]),
            "mi_direct_xe3": float(st[SUPER_STAT_MI_DIRECT_XE3]),
            "mi_e_born": float(st[SUPER_STAT_MI_E_BORN]),
            "mi_i_born": float(st[SUPER_STAT_MI_I_BORN]),
            "mi_inelastic_ev": float(st[SUPER_STAT_MI_INELASTIC_EV]),
            "mi_ke_born_j": float(bst[2]),
            "mi_pz_born": float(bst[3]),
            "mi_pz_coll": float(st[SUPER_STAT_MI_PZ_COLL]),
            "ke_born_ions_j": float(bst[0]),
            "pz_born": float(bst[1]),
            "birth_overflow": birth_ovf,
            "wall_overflow": wall_ovf,
            "species_overflow": species_ovf,
            "surviving": float(st[SUPER_STAT_SURVIVING]),
            "pz_impulse": float(st[SUPER_STAT_PZ_IMPULSE]),
            "pz_collisions": float(st[SUPER_STAT_PZ_COLLISIONS]),
        }

    def reset_interval(self, *, step: int | None = None) -> None:
        """Zero per-interval telemetry and overflow counters at ``_begin_interval()``."""
        self.buffers.stats.zero_()
        self.buffers.birth_overflow.zero_()
        self.buffers.wall_queue_overflow.zero_()
        self._species_overflow.zero_()
        self._birth_stats.zero_()
        if step is not None:
            wp.copy(
                self._rng_step_counter,
                wp.array(np.array([int(step)], dtype=np.int32), dtype=wp.int32, device=self.device),
            )


__all__ = [
    "SuperParticleBridgeConfig",
    "WarpSuperParticleBridge",
]
