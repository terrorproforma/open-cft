"""Opt-in Mixed-Precision FP32-Particle / FP64-Field + int64-Deposition Engine.

Designed to exploit the 64:1 FP32:FP64 throughput ratio and 2x lower memory
bandwidth of consumer Blackwell/Ada GPUs (e.g. RTX 5090 ``sm_120``: 105 TFLOPS
FP32 vs 1.6 TFLOPS FP64) while preserving exact FP64 field accuracy and exact
discrete charge conservation:

* **Particles in FP32**: ``DeviceSpeciesFP32`` stores ``(r, z, vr, vt, vz)`` in
  ``wp.float32`` (28 bytes/particle including ``alive_flags`` and
  ``charge_state`` vs 48 bytes/particle in FP64), cutting particle memory
  traffic in half.
* **Exact int64 fixed-point deposition**: ``deposit_fixed_fp32_kernel`` reads
  FP32 coordinates, quantises the 1-D cell fractions ``(s, t)`` to
  ``FIXED_POINT_SCALE_FP32 = 2**30`` in ``int64``, forms the exact 2-D tensor
  product in ``int64``, and assigns the ``0..3`` ULP floor remainder to the
  dominant corner so the four corner weights are strictly non-negative and sum
  to ``2**30`` identically for every particle — guaranteeing exact discrete
  charge conservation across millions of particles with zero FP32 drift.
* **FP64 fields with FP32 read-only gather views**: Poisson solves
  (``Poisson2D``, ``WarpBlockThomas``, ``WarpPoisson``, ``WarpPoissonMG``) and
  accumulated wall surface charge remain in ``float64``.  Once per step,
  ``cast_field_f64_to_f32_kernel`` casts ``phi, e_r, e_z, b_r, b_z`` into FP32
  gather views (~2 us on GPU).
* **Cancellation-free FP32 relativistic Boris push + fused push-deposit**:
  ``push_fp32_ec_kernel`` advances velocities with an exact ``gamma - 1``
  formulation (preventing systematic ``1/sqrt(1-beta^2)`` roundoff drift in
  FP32), supports Lewis (1970) energy-conserving staggered edge gather
  (``ec_gather=1``) and bilinear nodal gather (``ec_gather=0``), performs exact
  meridional Cartesian rotation, classifies boundaries (anode, exit, wall,
  plume far-field), deposits wall surface charge in exact ``int64``, and
  reduces ledger statistics (``work, max_speed2, dpz, epz, counts, energies``)
  in FP64 via block-tile reductions.  ``fused_push_and_deposit_fp32_kernel``
  fuses the next-step charge deposition directly into the push pass for
  surviving particles, halving particle memory traffic per step.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Any

import numpy as np

from . import kernels
from .fields import MagneticFieldMap
from .kernels import BoundaryTally
from .mesh import MeshMasks
from .models import (
    ELEMENTARY_CHARGE_C,
    LIGHT_SPEED_M_PER_S,
    BoundaryPotentials,
    ParticleArrays,
    PIC2DDeviceError,
    PIC2DStabilityError,
    PIC2DValidationError,
    PoissonConfig2D,
    Species2D,
    electron_species,
    xenon_ion_species,
)
from .poisson import Poisson2D, electric_field_nodes
from .warp_backend import (
    PARTICLE_BLOCK,
    REDUCTION_THREADS,
    WarpBlockThomas,
    WarpPoisson,
    efield_kernel,
    efield_stencil_codes,
    final_sum_kernel,
    host_source_kernel,
    int_to_charge_kernel,
    padded_dim,
    resolve_device,
    wall_int_to_charge_kernel,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

FIXED_POINT_BITS_FP32 = 30
FIXED_POINT_SCALE_FP32 = float(2**FIXED_POINT_BITS_FP32)
FIXED_POINT_SCALE_FP32_INT = 1 << FIXED_POINT_BITS_FP32
PARTICLE_BLOCK_FP32 = PARTICLE_BLOCK
INV_C2_F64 = 1.0 / (LIGHT_SPEED_M_PER_S * LIGHT_SPEED_M_PER_S)
INV_C2_F32 = float(np.float32(INV_C2_F64))

# Mixed-precision runner FP64 device statistics buffer layout.
MP_STATS_WORK = 0
MP_STATS_MAX_SPEED2 = 1
MP_STATS_INVALID = 2
MP_STATS_PZ_IMPULSE = 3
MP_STATS_PZ_ELECTRIC = 4
MP_STATS_E_COUNTS = 5   # anode, exit, wall
MP_STATS_E_ENERGY = 8   # anode, exit, wall
MP_STATS_E_PZ = 11      # anode, exit, wall
MP_STATS_I_COUNTS = 14  # anode, exit, wall
MP_STATS_I_ENERGY = 17  # anode, exit, wall
MP_STATS_I_PZ = 20      # anode, exit, wall
MP_STATS_BODY_FACE_E = 23
MP_STATS_BODY_FACE_I = 24
MP_STATS_SIZE = 25


@dataclass(frozen=True, slots=True)
class MixedPrecisionConfig:
    """Opt-in mixed-precision configuration for FP32 particles with FP64 fields."""

    enabled: bool = False
    position_fp32: bool = True
    velocity_fp32: bool = True
    field_view_fp32: bool = True

    def __post_init__(self) -> None:
        for name in ("enabled", "position_fp32", "velocity_fp32", "field_view_fp32"):
            value = getattr(self, name)
            if not isinstance(value, (bool, np.bool_)):
                raise PIC2DValidationError(f"{name} must be a bool")
            object.__setattr__(self, name, bool(value))

    def to_dict(self) -> dict[str, bool]:
        return {
            "enabled": self.enabled,
            "position_fp32": self.position_fp32,
            "velocity_fp32": self.velocity_fp32,
            "field_view_fp32": self.field_view_fp32,
        }


DEFAULT_MP_CONFIG = MixedPrecisionConfig(enabled=True)
DEFAULT_POISSON_CONFIG = PoissonConfig2D()


@dataclass
class DeviceSpeciesFP32:
    """Structure-of-arrays FP32 particle storage on a Warp device.

    ``r, z, vr, vt, vz`` use ``wp.float32``; ``alive_flags`` and
    ``charge_state`` use ``wp.int32``.  Provides upload/download helpers to
    and from the FP64 ``ParticleArrays`` host contract.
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
    charge_state: Any
    device: Any = None
    has_charge_state: bool = False

    @classmethod
    def allocate(
        cls,
        capacity: int,
        device: Any,
        *,
        has_charge_state: bool = False,
    ) -> DeviceSpeciesFP32:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        cap = max(int(capacity), 1)
        return cls(
            capacity=cap,
            bound=0,
            alive=0,
            r=wp.zeros(cap, dtype=wp.float32, device=device),
            z=wp.zeros(cap, dtype=wp.float32, device=device),
            vr=wp.zeros(cap, dtype=wp.float32, device=device),
            vt=wp.zeros(cap, dtype=wp.float32, device=device),
            vz=wp.zeros(cap, dtype=wp.float32, device=device),
            alive_flags=wp.zeros(cap, dtype=wp.int32, device=device),
            charge_state=wp.ones(cap, dtype=wp.int32, device=device),
            device=device,
            has_charge_state=bool(has_charge_state),
        )

    @classmethod
    def from_particle_arrays(
        cls,
        particles: ParticleArrays,
        device: Any,
        *,
        capacity: int | None = None,
    ) -> DeviceSpeciesFP32:
        cap = (
            max(int(capacity), particles.count, 1)
            if capacity is not None
            else max(2 * particles.count, 1024)
        )
        species = cls.allocate(cap, device, has_charge_state=particles.charge_state is not None)
        species.upload(particles)
        return species

    def upload(self, particles: ParticleArrays) -> None:
        """Upload FP64 ``ParticleArrays`` into FP32 device SoA buffers."""

        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        n = particles.count
        if n > self.capacity:
            new_cap = max(2 * n, int(1.5 * self.capacity), 1024)
            rebuilt = self.allocate(
                new_cap,
                self.device,
                has_charge_state=particles.charge_state is not None,
            )
            self.capacity = rebuilt.capacity
            self.r, self.z = rebuilt.r, rebuilt.z
            self.vr, self.vt, self.vz = rebuilt.vr, rebuilt.vt, rebuilt.vz
            self.alive_flags = rebuilt.alive_flags
            self.charge_state = rebuilt.charge_state
        self.alive_flags.zero_()
        self.has_charge_state = particles.charge_state is not None
        if n > 0:
            for host_arr, dev_arr in zip(
                (
                    particles.r_m,
                    particles.z_m,
                    particles.vr_m_per_s,
                    particles.vt_m_per_s,
                    particles.vz_m_per_s,
                ),
                (self.r, self.z, self.vr, self.vt, self.vz),
            ):
                f32_host = np.ascontiguousarray(host_arr, dtype=np.float32)
                wp.copy(dev_arr, wp.array(f32_host, dtype=wp.float32, device=self.device), count=n)
            ones = np.ones(n, dtype=np.int32)
            wp.copy(
                self.alive_flags,
                wp.array(ones, dtype=wp.int32, device=self.device),
                count=n,
            )
            if particles.charge_state is not None:
                q_host = np.ascontiguousarray(particles.charge_state, dtype=np.int32)
                wp.copy(
                    self.charge_state,
                    wp.array(q_host, dtype=wp.int32, device=self.device),
                    count=n,
                )
            else:
                wp.copy(
                    self.charge_state,
                    wp.array(ones, dtype=wp.int32, device=self.device),
                    count=n,
                )
        self.bound = n
        self.alive = n

    def download(
        self,
        *,
        include_charge_state: bool | None = None,
        compact: bool = True,
    ) -> ParticleArrays:
        """Download alive particles back to FP64 ``ParticleArrays``."""

        include_q = self.has_charge_state if include_charge_state is None else bool(include_charge_state)
        n = self.bound
        if n == 0:
            if include_q:
                empty = np.zeros(0, dtype=np.float64)
                return ParticleArrays(
                    empty,
                    empty.copy(),
                    empty.copy(),
                    empty.copy(),
                    empty.copy(),
                    np.zeros(0, dtype=np.int32),
                )
            return ParticleArrays.empty()
        flags = np.asarray(self.alive_flags[:n].numpy(), dtype=np.int32)
        mask = flags != 0 if compact else np.ones(n, dtype=bool)
        if not np.any(mask):
            if include_q:
                empty = np.zeros(0, dtype=np.float64)
                return ParticleArrays(
                    empty,
                    empty.copy(),
                    empty.copy(),
                    empty.copy(),
                    empty.copy(),
                    np.zeros(0, dtype=np.int32),
                )
            return ParticleArrays.empty()
        arrays = [
            np.asarray(arr[:n].numpy(), dtype=np.float64)[mask].copy()
            for arr in (self.r, self.z, self.vr, self.vt, self.vz)
        ]
        if include_q:
            q_arr = np.asarray(self.charge_state[:n].numpy(), dtype=np.int32)[mask].copy()
            return ParticleArrays(*arrays, charge_state=q_arr)
        return ParticleArrays(*arrays)

    to_particle_arrays = download

    def memory_bytes(self) -> int:
        """Allocated device memory in bytes (28 bytes/slot: 5x fp32 + 2x int32)."""

        return int(self.capacity) * (5 * 4 + 2 * 4)


if wp is not None:
    F32 = wp.float32
    F64 = wp.float64

    # ------------------------------------------------------------------ device helpers
    @wp.func
    def _deposit_cell_int64_fp32(
        rp: F32,
        zp: F32,
        qm: wp.int64,
        dr: F32,
        dz: F32,
        z_min: F32,
        nr: int,
        nz: int,
        scale_f32: F32,
        scale_i64: wp.int64,
        accumulator: wp.array(dtype=wp.int64),
    ):
        fr = rp / dr
        fz = (zp - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = wp.clamp(fr - F32(i), F32(0.0), F32(1.0))
        t = wp.clamp(fz - F32(j), F32(0.0), F32(1.0))
        # Quantise 1-D coordinates to [0, 2^30], form exact 2-D int64 tensor product
        # (max 2^60 < 2^63-1), divide by 2^30, and give the 0..3 remainder to the
        # dominant corner -> sum(c_k) == scale_i64 identically and all c_k >= 0.
        s_i = wp.clamp(wp.int64(wp.rint(s * scale_f32)), wp.int64(0), scale_i64)
        t_i = wp.clamp(wp.int64(wp.rint(t * scale_f32)), wp.int64(0), scale_i64)
        om_s_i = scale_i64 - s_i
        om_t_i = scale_i64 - t_i
        p00 = om_s_i * om_t_i
        p10 = s_i * om_t_i
        p01 = om_s_i * t_i
        p11 = s_i * t_i
        c00 = p00 / scale_i64
        c10 = p10 / scale_i64
        c01 = p01 / scale_i64
        c11 = p11 / scale_i64
        rem = scale_i64 - (c00 + c10 + c01 + c11)
        if rem != wp.int64(0):
            if p00 >= p10 and p00 >= p01 and p00 >= p11:
                c00 = c00 + rem
            elif p10 >= p01 and p10 >= p11:
                c10 = c10 + rem
            elif p01 >= p11:
                c01 = c01 + rem
            else:
                c11 = c11 + rem
        stride = nz + 1
        base = i * stride + j
        wp.atomic_add(accumulator, base, c00 * qm)
        wp.atomic_add(accumulator, base + stride, c10 * qm)
        wp.atomic_add(accumulator, base + 1, c01 * qm)
        wp.atomic_add(accumulator, base + stride + 1, c11 * qm)

    @wp.func
    def _deposit_wall_int64_fp32(
        r_new: F32,
        z_new: F32,
        q_sign_eff: wp.int64,
        dr: F32,
        dz: F32,
        z_min: F32,
        nr: int,
        nz: int,
        scale_f32: F32,
        scale_i64: wp.int64,
        plasma_node: wp.array(dtype=wp.int32),
        wall_accumulator: wp.array(dtype=wp.int64),
    ) -> int:
        gr = wp.clamp(r_new / dr, F32(0.0), F32(nr))
        gz = wp.clamp((z_new - z_min) / dz, F32(0.0), F32(nz))
        ii = wp.clamp(int(wp.floor(gr)), 0, nr - 1)
        jw = wp.clamp(int(wp.floor(gz)), 0, nz - 1)
        ss = wp.clamp(gr - F32(ii), F32(0.0), F32(1.0))
        tt = wp.clamp(gz - F32(jw), F32(0.0), F32(1.0))
        stride = nz + 1
        m00 = ii * stride + jw
        m10 = m00 + stride
        m01 = m00 + 1
        m11 = m10 + 1
        a00 = F32(0.0)
        a10 = F32(0.0)
        a01 = F32(0.0)
        a11 = F32(0.0)
        if plasma_node[m00] != 0:
            a00 = (F32(1.0) - ss) * (F32(1.0) - tt)
        if plasma_node[m10] != 0:
            a10 = ss * (F32(1.0) - tt)
        if plasma_node[m01] != 0:
            a01 = (F32(1.0) - ss) * tt
        if plasma_node[m11] != 0:
            a11 = ss * tt
        total = (a00 + a10) + (a01 + a11)
        if total <= F32(0.0):
            return 0
        inv_total = F32(1.0) / total
        c00 = wp.int64(wp.floor(a00 * inv_total * scale_f32))
        c10 = wp.int64(wp.floor(a10 * inv_total * scale_f32))
        c01 = wp.int64(wp.floor(a01 * inv_total * scale_f32))
        c11 = wp.int64(wp.floor(a11 * inv_total * scale_f32))
        rem = scale_i64 - (c00 + c10 + c01 + c11)
        if rem != wp.int64(0):
            if a00 >= a10 and a00 >= a01 and a00 >= a11:
                c00 = c00 + rem
            elif a10 >= a01 and a10 >= a11:
                c10 = c10 + rem
            elif a01 >= a11:
                c01 = c01 + rem
            else:
                c11 = c11 + rem
        if c00 != wp.int64(0):
            wp.atomic_add(wall_accumulator, m00, c00 * q_sign_eff)
        if c10 != wp.int64(0):
            wp.atomic_add(wall_accumulator, m10, c10 * q_sign_eff)
        if c01 != wp.int64(0):
            wp.atomic_add(wall_accumulator, m01, c01 * q_sign_eff)
        if c11 != wp.int64(0):
            wp.atomic_add(wall_accumulator, m11, c11 * q_sign_eff)
        return 1

    @wp.func
    def relativistic_boris_fp32(
        vx: F32,
        vy: F32,
        vz: F32,
        ex: F32,
        ez: F32,
        bx: F32,
        bz: F32,
        half_kick: F32,
    ) -> wp.vec3f:
        """Cancellation-free FP32 relativistic Boris rotation.

        Uses ``u = v + (gamma - 1) v`` and ``v = u - ((gamma - 1) / gamma) u``
        for sub-relativistic speeds so ``gamma ~ 1`` round-trips preserve all
        24 significand bits with zero systematic energy drift.
        """

        inv_c2 = F32(1.1126500560536185e-17)
        speed2 = vx * vx + vy * vy + vz * vz
        b2 = wp.min(speed2 * inv_c2, F32(0.9999999))
        inv_g = wp.sqrt(F32(1.0) - b2)
        gm1 = b2 / (inv_g * (F32(1.0) + inv_g))
        ux = vx + gm1 * vx
        uy = vy + gm1 * vy
        uz = vz + gm1 * vz
        ux_m = ux + half_kick * ex
        uy_m = uy
        uz_m = uz + half_kick * ez
        u2_c2 = (ux_m * ux_m + uy_m * uy_m + uz_m * uz_m) * inv_c2
        gamma_m = wp.sqrt(F32(1.0) + u2_c2)
        inv_gm = F32(1.0) / gamma_m
        tx = half_kick * bx * inv_gm
        tz = half_kick * bz * inv_gm
        t2 = tx * tx + tz * tz
        inv_1pt2 = F32(2.0) / (F32(1.0) + t2)
        sx = tx * inv_1pt2
        sz = tz * inv_1pt2
        upx = ux_m + uy_m * tz
        upy = uy_m + (uz_m * tx - ux_m * tz)
        upz = uz_m - uy_m * tx
        ux_p = ux_m + upy * sz
        uy_p = uy_m + (upz * sx - upx * sz)
        uz_p = uz_m - upy * sx
        ux_n = ux_p + half_kick * ex
        uy_n = uy_p
        uz_n = uz_p + half_kick * ez
        un2_c2 = (ux_n * ux_n + uy_n * uy_n + uz_n * uz_n) * inv_c2
        gamma_n = wp.sqrt(F32(1.0) + un2_c2)
        if un2_c2 < F32(0.5):
            frac = (un2_c2 / (F32(1.0) + gamma_n)) / gamma_n
            return wp.vec3f(ux_n - frac * ux_n, uy_n - frac * uy_n, uz_n - frac * uz_n)
        inv_gn = F32(1.0) / gamma_n
        return wp.vec3f(ux_n * inv_gn, uy_n * inv_gn, uz_n * inv_gn)

    @wp.func
    def gamma_minus_one_fp32(vx: F32, vy: F32, vz: F32) -> F32:
        inv_c2 = F32(1.1126500560536185e-17)
        speed2 = vx * vx + vy * vy + vz * vz
        b2 = wp.min(speed2 * inv_c2, F32(0.9999999))
        return b2 / (F32(1.0) + wp.sqrt(F32(1.0) - b2))

    @wp.func
    def _classify_boundary_fp32(
        r_new: F32,
        z_new: F32,
        dr: F32,
        dz: F32,
        z_min: F32,
        z_max: F32,
        nr: int,
        nz: int,
        has_plume: int,
        z_exit: F32,
        r_outer: F32,
        plasma_cell: wp.array(dtype=wp.int32),
    ) -> int:
        if z_new < z_min:
            return 1
        if z_new >= z_max:
            return 2
        if has_plume != 0 and z_new >= z_exit and r_new >= r_outer:
            return 2
        fi = int(wp.floor(r_new / dr))
        jj = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
        if fi >= 0 and fi < nr:  # noqa: SIM102
            if plasma_cell[fi * nz + jj] != 0:
                return 0
        if fi > nr:
            return 4
        return 3

    # ------------------------------------------------------------------ kernels
    @wp.kernel
    def deposit_fixed_fp32_kernel(
        r: wp.array(dtype=F32),
        z: wp.array(dtype=F32),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        dr: F32,
        dz: F32,
        z_min: F32,
        nr: int,
        nz: int,
        scale: F32,
        accumulator: wp.array(dtype=wp.int64),
    ):
        """Deposit FP32 particle positions into an exact ``int64`` accumulator."""

        p = wp.tid()
        if p >= slots[slot] or alive[p] == 0:
            return
        qm = wp.int64(wp.max(charge_state[p], 1))
        scale_i64 = wp.int64(scale)
        _deposit_cell_int64_fp32(
            r[p], z[p], qm, dr, dz, z_min, nr, nz, scale, scale_i64, accumulator
        )

    @wp.kernel
    def cast_field_f64_to_f32_kernel(
        phi_f64: wp.array(dtype=F64),
        e_r_f64: wp.array(dtype=F64),
        e_z_f64: wp.array(dtype=F64),
        b_r_f64: wp.array(dtype=F64),
        b_z_f64: wp.array(dtype=F64),
        phi_f32: wp.array(dtype=F32),
        e_r_f32: wp.array(dtype=F32),
        e_z_f32: wp.array(dtype=F32),
        b_r_f32: wp.array(dtype=F32),
        b_z_f32: wp.array(dtype=F32),
    ):
        """Device-side cast of FP64 node fields into FP32 read-only gather views."""

        n = wp.tid()
        phi_f32[n] = F32(phi_f64[n])
        e_r_f32[n] = F32(e_r_f64[n])
        e_z_f32[n] = F32(e_z_f64[n])
        b_r_f32[n] = F32(b_r_f64[n])
        b_z_f32[n] = F32(b_z_f64[n])

    @wp.kernel
    def push_fp32_ec_kernel(
        r: wp.array(dtype=F32),
        z: wp.array(dtype=F32),
        vr: wp.array(dtype=F32),
        vt: wp.array(dtype=F32),
        vz: wp.array(dtype=F32),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        phi: wp.array(dtype=F32),
        e_r: wp.array(dtype=F32),
        e_z: wp.array(dtype=F32),
        b_r: wp.array(dtype=F32),
        b_z: wp.array(dtype=F32),
        dr: F32,
        dz: F32,
        z_min: F32,
        z_max: F32,
        nr: int,
        nz: int,
        plasma_cell: wp.array(dtype=wp.int32),
        plasma_node: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        half_kick_base: F32,
        dt_f32: F32,
        charge_weight_dt_f64: F64,
        mass_weight_f64: F64,
        mass_weight_c2_f64: F64,
        scale_f32: F32,
        charge_sign: wp.int64,
        wall_accumulator: wp.array(dtype=wp.int64),
        stats: wp.array(dtype=F64),
        count_slot: int,
        energy_slot: int,
        pz_slot: int,
        body_slot: int,
        has_plume: int,
        z_exit: F32,
        r_outer: F32,
        r_exit: F32,
        ec_gather: int,
    ):
        """FP32 relativistic Boris push with EC/nodal gather, int64 wall deposit, and FP64 tile stats."""

        p = wp.tid()
        active = 0
        if p < slots[slot]:  # noqa: SIM102
            if alive[p] != 0:
                active = 1
        work = F64(0.0)
        speed2 = F64(0.0)
        dpz = F64(0.0)
        epz = F64(0.0)
        c_anode = F64(0.0)
        c_exit = F64(0.0)
        c_wall = F64(0.0)
        c_invalid = F64(0.0)
        c_body = F64(0.0)
        ke_anode = F64(0.0)
        ke_exit = F64(0.0)
        ke_wall = F64(0.0)
        pz_anode = F64(0.0)
        pz_exit = F64(0.0)
        pz_wall = F64(0.0)
        if active != 0:
            rp = r[p]
            zp = z[p]
            fr = rp / dr
            fz = (zp - z_min) / dz
            i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
            j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
            s = wp.clamp(fr - F32(i), F32(0.0), F32(1.0))
            t = wp.clamp(fz - F32(j), F32(0.0), F32(1.0))
            w00 = (F32(1.0) - s) * (F32(1.0) - t)
            w10 = s * (F32(1.0) - t)
            w01 = (F32(1.0) - s) * t
            w11 = s * t
            stride = nz + 1
            n00 = i * stride + j
            n10 = n00 + stride
            n01 = n00 + 1
            n11 = n10 + 1
            if ec_gather != 0:
                p00 = phi[n00]
                p10 = phi[n10]
                p01 = phi[n01]
                p11 = phi[n11]
                ex = -((F32(1.0) - t) * (p10 - p00) + t * (p11 - p01)) / dr
                ez = -((F32(1.0) - s) * (p01 - p00) + s * (p11 - p10)) / dz
            else:
                ex = w00 * e_r[n00] + w10 * e_r[n10] + w01 * e_r[n01] + w11 * e_r[n11]
                ez = w00 * e_z[n00] + w10 * e_z[n10] + w01 * e_z[n01] + w11 * e_z[n11]
            bx = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11]
            bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11]
            vx0 = vr[p]
            vy0 = vt[p]
            vz0 = vz[p]
            gm1_before = gamma_minus_one_fp32(vx0, vy0, vz0)
            q_int = wp.max(charge_state[p], 1)
            q_f32 = F32(q_int)
            v = relativistic_boris_fp32(vx0, vy0, vz0, ex, ez, bx, bz, half_kick_base * q_f32)
            x_new = rp + v[0] * dt_f32
            y_new = v[1] * dt_f32
            r_new = wp.sqrt(x_new * x_new + y_new * y_new)
            cos_a = F32(1.0)
            sin_a = F32(0.0)
            if r_new > F32(0.0):
                inv_r = F32(1.0) / r_new
                cos_a = x_new * inv_r
                sin_a = y_new * inv_r
            vr_new = v[0] * cos_a + v[1] * sin_a
            vt_new = -v[0] * sin_a + v[1] * cos_a
            vz_new = v[2]
            z_new = zp + vz_new * dt_f32
            gm1_after = gamma_minus_one_fp32(vr_new, vt_new, vz_new)
            k_after = F64(gm1_after) * mass_weight_c2_f64
            work = (F64(gm1_after) - F64(gm1_before)) * mass_weight_c2_f64
            speed2 = F64(vr_new * vr_new + vt_new * vt_new + vz_new * vz_new)
            dpz = mass_weight_f64 * (F64(vz_new) - F64(vz0))
            epz = charge_weight_dt_f64 * F64(q_int) * F64(ez)
            code = _classify_boundary_fp32(
                r_new, z_new, dr, dz, z_min, z_max, nr, nz, has_plume, z_exit, r_outer, plasma_cell
            )
            if code == 0:
                r[p] = r_new
                z[p] = z_new
                vr[p] = vr_new
                vt[p] = vt_new
                vz[p] = vz_new
            else:
                alive[p] = 0
                if code == 3:
                    q_sign_eff = charge_sign * wp.int64(q_int)
                    scale_i64 = wp.int64(scale_f32)
                    ok = _deposit_wall_int64_fp32(
                        r_new, z_new, q_sign_eff, dr, dz, z_min, nr, nz,
                        scale_f32, scale_i64, plasma_node, wall_accumulator,
                    )
                    if ok == 0:
                        code = 4
                if code == 1:
                    c_anode = F64(1.0)
                    ke_anode = k_after
                    pz_anode = mass_weight_f64 * F64(vz_new)
                elif code == 2:
                    c_exit = F64(1.0)
                    ke_exit = k_after
                    pz_exit = mass_weight_f64 * F64(vz_new)
                elif code == 3:
                    c_wall = F64(1.0)
                    ke_wall = k_after
                    pz_wall = mass_weight_f64 * F64(vz_new)
                    if has_plume != 0 and zp >= z_exit and r_new >= r_exit:
                        c_body = F64(1.0)
                else:
                    c_invalid = F64(1.0)
        # FP64 block-tile reductions (eliminates per-particle same-address atomics).
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(work)), offset=MP_STATS_WORK)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=MP_STATS_PZ_IMPULSE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(epz)), offset=MP_STATS_PZ_ELECTRIC)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(c_invalid)), offset=MP_STATS_INVALID)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(c_anode)), offset=count_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(c_exit)), offset=count_slot + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(c_wall)), offset=count_slot + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke_anode)), offset=energy_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke_exit)), offset=energy_slot + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke_wall)), offset=energy_slot + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz_anode)), offset=pz_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz_exit)), offset=pz_slot + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz_wall)), offset=pz_slot + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(c_body)), offset=body_slot)
        block_speed = wp.tile_extract(wp.tile_max(wp.tile(speed2)), 0)
        if p % wp.block_dim() == 0:
            wp.atomic_max(stats, MP_STATS_MAX_SPEED2, block_speed)

    @wp.kernel
    def fused_push_and_deposit_fp32_kernel(
        r: wp.array(dtype=F32),
        z: wp.array(dtype=F32),
        vr: wp.array(dtype=F32),
        vt: wp.array(dtype=F32),
        vz: wp.array(dtype=F32),
        alive: wp.array(dtype=wp.int32),
        charge_state: wp.array(dtype=wp.int32),
        phi: wp.array(dtype=F32),
        e_r: wp.array(dtype=F32),
        e_z: wp.array(dtype=F32),
        b_r: wp.array(dtype=F32),
        b_z: wp.array(dtype=F32),
        dr: F32,
        dz: F32,
        z_min: F32,
        z_max: F32,
        nr: int,
        nz: int,
        plasma_cell: wp.array(dtype=wp.int32),
        plasma_node: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        half_kick_base: F32,
        dt_f32: F32,
        charge_weight_dt_f64: F64,
        mass_weight_f64: F64,
        mass_weight_c2_f64: F64,
        scale_f32: F32,
        charge_sign: wp.int64,
        wall_accumulator: wp.array(dtype=wp.int64),
        next_accumulator: wp.array(dtype=wp.int64),
        stats: wp.array(dtype=F64),
        count_slot: int,
        energy_slot: int,
        pz_slot: int,
        body_slot: int,
        has_plume: int,
        z_exit: F32,
        r_outer: F32,
        r_exit: F32,
        ec_gather: int,
    ):
        """Fused single-pass FP32 push + next-step exact ``int64`` charge deposition.

        Halves particle global memory traffic by immediately depositing the
        surviving particle's new ``(r_new, z_new)`` directly from registers
        into ``next_accumulator``.
        """

        p = wp.tid()
        active = 0
        if p < slots[slot]:  # noqa: SIM102
            if alive[p] != 0:
                active = 1
        work = F64(0.0)
        speed2 = F64(0.0)
        dpz = F64(0.0)
        epz = F64(0.0)
        c_anode = F64(0.0)
        c_exit = F64(0.0)
        c_wall = F64(0.0)
        c_invalid = F64(0.0)
        c_body = F64(0.0)
        ke_anode = F64(0.0)
        ke_exit = F64(0.0)
        ke_wall = F64(0.0)
        pz_anode = F64(0.0)
        pz_exit = F64(0.0)
        pz_wall = F64(0.0)
        if active != 0:
            rp = r[p]
            zp = z[p]
            fr = rp / dr
            fz = (zp - z_min) / dz
            i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
            j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
            s = wp.clamp(fr - F32(i), F32(0.0), F32(1.0))
            t = wp.clamp(fz - F32(j), F32(0.0), F32(1.0))
            w00 = (F32(1.0) - s) * (F32(1.0) - t)
            w10 = s * (F32(1.0) - t)
            w01 = (F32(1.0) - s) * t
            w11 = s * t
            stride = nz + 1
            n00 = i * stride + j
            n10 = n00 + stride
            n01 = n00 + 1
            n11 = n10 + 1
            if ec_gather != 0:
                p00 = phi[n00]
                p10 = phi[n10]
                p01 = phi[n01]
                p11 = phi[n11]
                ex = -((F32(1.0) - t) * (p10 - p00) + t * (p11 - p01)) / dr
                ez = -((F32(1.0) - s) * (p01 - p00) + s * (p11 - p10)) / dz
            else:
                ex = w00 * e_r[n00] + w10 * e_r[n10] + w01 * e_r[n01] + w11 * e_r[n11]
                ez = w00 * e_z[n00] + w10 * e_z[n10] + w01 * e_z[n01] + w11 * e_z[n11]
            bx = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11]
            bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11]
            vx0 = vr[p]
            vy0 = vt[p]
            vz0 = vz[p]
            gm1_before = gamma_minus_one_fp32(vx0, vy0, vz0)
            q_int = wp.max(charge_state[p], 1)
            q_f32 = F32(q_int)
            v = relativistic_boris_fp32(vx0, vy0, vz0, ex, ez, bx, bz, half_kick_base * q_f32)
            x_new = rp + v[0] * dt_f32
            y_new = v[1] * dt_f32
            r_new = wp.sqrt(x_new * x_new + y_new * y_new)
            cos_a = F32(1.0)
            sin_a = F32(0.0)
            if r_new > F32(0.0):
                inv_r = F32(1.0) / r_new
                cos_a = x_new * inv_r
                sin_a = y_new * inv_r
            vr_new = v[0] * cos_a + v[1] * sin_a
            vt_new = -v[0] * sin_a + v[1] * cos_a
            vz_new = v[2]
            z_new = zp + vz_new * dt_f32
            gm1_after = gamma_minus_one_fp32(vr_new, vt_new, vz_new)
            k_after = F64(gm1_after) * mass_weight_c2_f64
            work = (F64(gm1_after) - F64(gm1_before)) * mass_weight_c2_f64
            speed2 = F64(vr_new * vr_new + vt_new * vt_new + vz_new * vz_new)
            dpz = mass_weight_f64 * (F64(vz_new) - F64(vz0))
            epz = charge_weight_dt_f64 * F64(q_int) * F64(ez)
            scale_i64 = wp.int64(scale_f32)
            code = _classify_boundary_fp32(
                r_new, z_new, dr, dz, z_min, z_max, nr, nz, has_plume, z_exit, r_outer, plasma_cell
            )
            if code == 0:
                r[p] = r_new
                z[p] = z_new
                vr[p] = vr_new
                vt[p] = vt_new
                vz[p] = vz_new
                _deposit_cell_int64_fp32(
                    r_new, z_new, wp.int64(q_int), dr, dz, z_min, nr, nz,
                    scale_f32, scale_i64, next_accumulator,
                )
            else:
                alive[p] = 0
                if code == 3:
                    q_sign_eff = charge_sign * wp.int64(q_int)
                    ok = _deposit_wall_int64_fp32(
                        r_new, z_new, q_sign_eff, dr, dz, z_min, nr, nz,
                        scale_f32, scale_i64, plasma_node, wall_accumulator,
                    )
                    if ok == 0:
                        code = 4
                if code == 1:
                    c_anode = F64(1.0)
                    ke_anode = k_after
                    pz_anode = mass_weight_f64 * F64(vz_new)
                elif code == 2:
                    c_exit = F64(1.0)
                    ke_exit = k_after
                    pz_exit = mass_weight_f64 * F64(vz_new)
                elif code == 3:
                    c_wall = F64(1.0)
                    ke_wall = k_after
                    pz_wall = mass_weight_f64 * F64(vz_new)
                    if has_plume != 0 and zp >= z_exit and r_new >= r_exit:
                        c_body = F64(1.0)
                else:
                    c_invalid = F64(1.0)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(work)), offset=MP_STATS_WORK)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(dpz)), offset=MP_STATS_PZ_IMPULSE)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(epz)), offset=MP_STATS_PZ_ELECTRIC)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(c_invalid)), offset=MP_STATS_INVALID)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(c_anode)), offset=count_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(c_exit)), offset=count_slot + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(c_wall)), offset=count_slot + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke_anode)), offset=energy_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke_exit)), offset=energy_slot + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(ke_wall)), offset=energy_slot + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz_anode)), offset=pz_slot)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz_exit)), offset=pz_slot + 1)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(pz_wall)), offset=pz_slot + 2)
        wp.tile_atomic_add(stats, wp.tile_sum(wp.tile(c_body)), offset=body_slot)
        block_speed = wp.tile_extract(wp.tile_max(wp.tile(speed2)), 0)
        if p % wp.block_dim() == 0:
            wp.atomic_max(stats, MP_STATS_MAX_SPEED2, block_speed)

    @wp.kernel
    def compact_fp32_kernel(
        alive: wp.array(dtype=wp.int32),
        offsets: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        r: wp.array(dtype=F32),
        z: wp.array(dtype=F32),
        vr: wp.array(dtype=F32),
        vt: wp.array(dtype=F32),
        vz: wp.array(dtype=F32),
        charge_state: wp.array(dtype=wp.int32),
        r2: wp.array(dtype=F32),
        z2: wp.array(dtype=F32),
        vr2: wp.array(dtype=F32),
        vt2: wp.array(dtype=F32),
        vz2: wp.array(dtype=F32),
        alive2: wp.array(dtype=wp.int32),
        charge_state2: wp.array(dtype=wp.int32),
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

    @wp.kernel
    def energy_sum_fp32_kernel(
        vr: wp.array(dtype=F32),
        vt: wp.array(dtype=F32),
        vz: wp.array(dtype=F32),
        alive: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        threads: int,
        mass_weight_c2: F64,
        partial: wp.array(dtype=F64),
    ):
        k = wp.tid()
        count = slots[slot]
        acc = F64(0.0)
        p = k
        while p < count:
            if alive[p] != 0:
                acc += F64(gamma_minus_one_fp32(vr[p], vt[p], vz[p])) * mass_weight_c2
            p += threads
        partial[k] = acc


# ---------------------------------------------------------------------- CPU reference
def deposit_fixed_fp32_cpu(
    masks: MeshMasks,
    species: Species2D,
    particles: ParticleArrays,
    *,
    return_int64: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Bit-clean NumPy CPU reference for ``deposit_fixed_fp32_kernel``.

    Evaluates cell fractions in ``float32``, performs the exact 1-D quantised
    ``int64`` tensor-product deposition at ``FIXED_POINT_SCALE_FP32 = 2**30``
    with remainder conservation, and converts to ``float64`` coulombs.
    """

    grid = masks.grid
    shape = grid.node_shape
    acc = np.zeros(shape, dtype=np.int64)
    per_particle = species.charge_c * species.macro_weight
    if particles.count == 0:
        charge = np.zeros(shape, dtype=np.float64)
        return (charge, acc) if return_int64 else charge
    nr, nz = grid.cell_shape
    dr = np.float32(grid.dr_m)
    dz = np.float32(grid.dz_m)
    z_min = np.float32(grid.geometry.z_min_m)
    scale_f32 = np.float32(FIXED_POINT_SCALE_FP32)
    scale_i64 = np.int64(FIXED_POINT_SCALE_FP32_INT)

    r32 = np.asarray(particles.r_m, dtype=np.float32)
    z32 = np.asarray(particles.z_m, dtype=np.float32)
    fr = r32 / dr
    fz = (z32 - z_min) / dz
    i = np.clip(np.floor(fr).astype(np.int64), 0, nr - 1)
    j = np.clip(np.floor(fz).astype(np.int64), 0, nz - 1)
    s = np.clip(fr - i.astype(np.float32), np.float32(0.0), np.float32(1.0))
    t = np.clip(fz - j.astype(np.float32), np.float32(0.0), np.float32(1.0))

    s_i = np.clip(np.rint(s * scale_f32).astype(np.int64), 0, scale_i64)
    t_i = np.clip(np.rint(t * scale_f32).astype(np.int64), 0, scale_i64)
    om_s_i = scale_i64 - s_i
    om_t_i = scale_i64 - t_i
    p00 = om_s_i * om_t_i
    p10 = s_i * om_t_i
    p01 = om_s_i * t_i
    p11 = s_i * t_i
    c00 = p00 // scale_i64
    c10 = p10 // scale_i64
    c01 = p01 // scale_i64
    c11 = p11 // scale_i64
    rem = scale_i64 - (c00 + c10 + c01 + c11)
    if np.any(rem != 0):
        m00 = (rem != 0) & (p00 >= p10) & (p00 >= p01) & (p00 >= p11)
        m10 = (rem != 0) & ~m00 & (p10 >= p01) & (p10 >= p11)
        m01 = (rem != 0) & ~m00 & ~m10 & (p01 >= p11)
        m11 = (rem != 0) & ~m00 & ~m10 & ~m01
        c00 = np.where(m00, c00 + rem, c00)
        c10 = np.where(m10, c10 + rem, c10)
        c01 = np.where(m01, c01 + rem, c01)
        c11 = np.where(m11, c11 + rem, c11)

    if particles.charge_state is not None:
        qm = np.maximum(np.asarray(particles.charge_state, dtype=np.int64), 1)
    else:
        qm = np.ones(particles.count, dtype=np.int64)
    np.add.at(acc, (i, j), c00 * qm)
    np.add.at(acc, (i + 1, j), c10 * qm)
    np.add.at(acc, (i, j + 1), c01 * qm)
    np.add.at(acc, (i + 1, j + 1), c11 * qm)
    charge = acc.astype(np.float64) * (per_particle / FIXED_POINT_SCALE_FP32)
    return (charge, acc) if return_int64 else charge


def boris_push_fp32_cpu(
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    ex: np.ndarray,
    ez: np.ndarray,
    bx: np.ndarray,
    bz: np.ndarray,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
    *,
    charge_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NumPy FP32 reference matching ``relativistic_boris_fp32``."""

    vx32 = np.asarray(vr, dtype=np.float32)
    vy32 = np.asarray(vt, dtype=np.float32)
    vz32 = np.asarray(vz, dtype=np.float32)
    ex32 = np.asarray(ex, dtype=np.float32)
    ez32 = np.asarray(ez, dtype=np.float32)
    bx32 = np.asarray(bx, dtype=np.float32)
    bz32 = np.asarray(bz, dtype=np.float32)
    inv_c2 = np.float32(INV_C2_F32)
    one = np.float32(1.0)
    two = np.float32(2.0)
    half_kick_base = np.float32(charge_c * dt_s / (2.0 * mass_kg))
    if charge_state is not None:
        hk = half_kick_base * np.maximum(np.asarray(charge_state, dtype=np.int32), 1).astype(
            np.float32
        )
    else:
        hk = half_kick_base

    speed2 = vx32 * vx32 + vy32 * vy32 + vz32 * vz32
    if np.any(speed2 * inv_c2 >= one):
        raise PIC2DValidationError("Boris FP32 input velocity is superluminal")
    b2 = np.minimum(speed2 * inv_c2, np.float32(0.9999999))
    inv_g = np.sqrt(one - b2)
    gm1 = b2 / (inv_g * (one + inv_g))
    ux = vx32 + gm1 * vx32
    uy = vy32 + gm1 * vy32
    uz = vz32 + gm1 * vz32

    ux_m = ux + hk * ex32
    uy_m = uy
    uz_m = uz + hk * ez32
    u2_c2 = (ux_m * ux_m + uy_m * uy_m + uz_m * uz_m) * inv_c2
    gamma_m = np.sqrt(one + u2_c2)
    inv_gm = one / gamma_m
    tx = hk * bx32 * inv_gm
    tz = hk * bz32 * inv_gm
    t2 = tx * tx + tz * tz
    inv_1pt2 = two / (one + t2)
    sx = tx * inv_1pt2
    sz = tz * inv_1pt2

    upx = ux_m + uy_m * tz
    upy = uy_m + (uz_m * tx - ux_m * tz)
    upz = uz_m - uy_m * tx
    ux_p = ux_m + upy * sz
    uy_p = uy_m + (upz * sx - upx * sz)
    uz_p = uz_m - upy * sx

    ux_n = ux_p + hk * ex32
    uy_n = uy_p
    uz_n = uz_p + hk * ez32
    un2_c2 = (ux_n * ux_n + uy_n * uy_n + uz_n * uz_n) * inv_c2
    gamma_n = np.sqrt(one + un2_c2)
    low_beta = un2_c2 < np.float32(0.5)
    frac = (un2_c2 / (one + gamma_n)) / gamma_n
    inv_gn = one / gamma_n
    vx_n = np.where(low_beta, ux_n - frac * ux_n, ux_n * inv_gn).astype(np.float32)
    vy_n = np.where(low_beta, uy_n - frac * uy_n, uy_n * inv_gn).astype(np.float32)
    vz_n = np.where(low_beta, uz_n - frac * uz_n, uz_n * inv_gn).astype(np.float32)
    return vx_n, vy_n, vz_n


def advance_positions_fp32_cpu(
    r_m: np.ndarray,
    z_m: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """NumPy FP32 meridional Cartesian position advance and rotation."""

    r32 = np.asarray(r_m, dtype=np.float32)
    z32 = np.asarray(z_m, dtype=np.float32)
    vx32 = np.asarray(vx, dtype=np.float32)
    vy32 = np.asarray(vy, dtype=np.float32)
    vz32 = np.asarray(vz, dtype=np.float32)
    dt32 = np.float32(dt_s)
    x_new = r32 + vx32 * dt32
    y_new = vy32 * dt32
    r_new = np.sqrt(x_new * x_new + y_new * y_new).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        inv_r = np.where(r_new > np.float32(0.0), np.float32(1.0) / r_new, np.float32(0.0))
        cos_a = np.where(r_new > np.float32(0.0), x_new * inv_r, np.float32(1.0)).astype(np.float32)
        sin_a = np.where(r_new > np.float32(0.0), y_new * inv_r, np.float32(0.0)).astype(np.float32)
    vr_new = (vx32 * cos_a + vy32 * sin_a).astype(np.float32)
    vt_new = (-vx32 * sin_a + vy32 * cos_a).astype(np.float32)
    z_new = (z32 + vz32 * dt32).astype(np.float32)
    return r_new, z_new, vr_new, vt_new, vz32


def wall_surface_deposit_fp32_cpu(
    masks: MeshMasks,
    r_m: np.ndarray,
    z_m: np.ndarray,
    charge_sign_units: np.ndarray,
    quantum_c: float,
) -> np.ndarray:
    """NumPy CPU reference matching ``_deposit_wall_int64_fp32``."""

    grid = masks.grid
    shape = grid.node_shape
    if r_m.size == 0:
        return np.zeros(shape, dtype=np.float64)
    nr, nz = grid.cell_shape
    dr = np.float32(grid.dr_m)
    dz = np.float32(grid.dz_m)
    z_min = np.float32(grid.geometry.z_min_m)
    scale_f32 = np.float32(FIXED_POINT_SCALE_FP32)
    scale_i64 = np.int64(FIXED_POINT_SCALE_FP32_INT)

    r32 = np.asarray(r_m, dtype=np.float32)
    z32 = np.asarray(z_m, dtype=np.float32)
    gr = np.clip(r32 / dr, np.float32(0.0), np.float32(nr))
    gz = np.clip((z32 - z_min) / dz, np.float32(0.0), np.float32(nz))
    ii = np.clip(np.floor(gr).astype(np.int64), 0, nr - 1)
    jw = np.clip(np.floor(gz).astype(np.int64), 0, nz - 1)
    ss = np.clip(gr - ii.astype(np.float32), np.float32(0.0), np.float32(1.0))
    tt = np.clip(gz - jw.astype(np.float32), np.float32(0.0), np.float32(1.0))

    plasma = masks.plasma_node
    one = np.float32(1.0)
    zero = np.float32(0.0)
    a00 = np.where(plasma[ii, jw], (one - ss) * (one - tt), zero).astype(np.float32)
    a10 = np.where(plasma[ii + 1, jw], ss * (one - tt), zero).astype(np.float32)
    a01 = np.where(plasma[ii, jw + 1], (one - ss) * tt, zero).astype(np.float32)
    a11 = np.where(plasma[ii + 1, jw + 1], ss * tt, zero).astype(np.float32)
    total = (a00 + a10) + (a01 + a11)
    if np.any(total <= zero):
        raise PIC2DStabilityError("wall impact cell has no plasma node (Courant violation)")
    inv_total = one / total
    c00 = np.floor(a00 * inv_total * scale_f32).astype(np.int64)
    c10 = np.floor(a10 * inv_total * scale_f32).astype(np.int64)
    c01 = np.floor(a01 * inv_total * scale_f32).astype(np.int64)
    c11 = np.floor(a11 * inv_total * scale_f32).astype(np.int64)
    rem = scale_i64 - (c00 + c10 + c01 + c11)
    if np.any(rem != 0):
        m00 = (rem != 0) & (a00 >= a10) & (a00 >= a01) & (a00 >= a11)
        m10 = (rem != 0) & ~m00 & (a10 >= a01) & (a10 >= a11)
        m01 = (rem != 0) & ~m00 & ~m10 & (a01 >= a11)
        m11 = (rem != 0) & ~m00 & ~m10 & ~m01
        c00 = np.where(m00, c00 + rem, c00)
        c10 = np.where(m10, c10 + rem, c10)
        c01 = np.where(m01, c01 + rem, c01)
        c11 = np.where(m11, c11 + rem, c11)

    units = np.asarray(charge_sign_units, dtype=np.int64)
    acc = np.zeros(shape, dtype=np.int64)
    np.add.at(acc, (ii, jw), c00 * units)
    np.add.at(acc, (ii + 1, jw), c10 * units)
    np.add.at(acc, (ii, jw + 1), c01 * units)
    np.add.at(acc, (ii + 1, jw + 1), c11 * units)
    return acc.astype(np.float64) * (quantum_c / FIXED_POINT_SCALE_FP32)


def _gather_fields_fp32_cpu(
    masks: MeshMasks,
    phi_v: np.ndarray,
    e_r: np.ndarray,
    e_z: np.ndarray,
    b_r: np.ndarray,
    b_z: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
    *,
    ec_gather: bool,
    field_view_fp32: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grid = masks.grid
    nr, nz = grid.cell_shape
    dtype = np.float32 if field_view_fp32 else np.float64
    dr = dtype(grid.dr_m)
    dz = dtype(grid.dz_m)
    z_min = dtype(grid.geometry.z_min_m)
    one = dtype(1.0)
    zero = dtype(0.0)
    r_in = np.asarray(r_m, dtype=dtype)
    z_in = np.asarray(z_m, dtype=dtype)
    fr = r_in / dr
    fz = (z_in - z_min) / dz
    i = np.clip(np.floor(fr).astype(np.int64), 0, nr - 1)
    j = np.clip(np.floor(fz).astype(np.int64), 0, nz - 1)
    s = np.clip(fr - i.astype(dtype), zero, one)
    t = np.clip(fz - j.astype(dtype), zero, one)
    w00 = (one - s) * (one - t)
    w10 = s * (one - t)
    w01 = (one - s) * t
    w11 = s * t

    if ec_gather:
        phi_view = np.asarray(phi_v, dtype=dtype)
        p00 = phi_view[i, j]
        p10 = phi_view[i + 1, j]
        p01 = phi_view[i, j + 1]
        p11 = phi_view[i + 1, j + 1]
        ex = -((one - t) * (p10 - p00) + t * (p11 - p01)) / dr
        ez = -((one - s) * (p01 - p00) + s * (p11 - p10)) / dz
    else:
        er_view = np.asarray(e_r, dtype=dtype)
        ez_view = np.asarray(e_z, dtype=dtype)
        ex = w00 * er_view[i, j] + w10 * er_view[i + 1, j] + w01 * er_view[i, j + 1] + w11 * er_view[i + 1, j + 1]
        ez = w00 * ez_view[i, j] + w10 * ez_view[i + 1, j] + w01 * ez_view[i, j + 1] + w11 * ez_view[i + 1, j + 1]
    br_view = np.asarray(b_r, dtype=dtype)
    bz_view = np.asarray(b_z, dtype=dtype)
    bx = w00 * br_view[i, j] + w10 * br_view[i + 1, j] + w01 * br_view[i, j + 1] + w11 * br_view[i + 1, j + 1]
    bz = w00 * bz_view[i, j] + w10 * bz_view[i + 1, j] + w01 * bz_view[i, j + 1] + w11 * bz_view[i + 1, j + 1]
    return ex, ez, bx, bz


def _classify_boundary_fp32_cpu(masks: MeshMasks, r_m: np.ndarray, z_m: np.ndarray) -> np.ndarray:
    grid = masks.grid
    geom = grid.geometry
    nr, nz = grid.cell_shape
    r32 = np.asarray(r_m, dtype=np.float32)
    z32 = np.asarray(z_m, dtype=np.float32)
    dr = np.float32(grid.dr_m)
    dz = np.float32(grid.dz_m)
    z_min = np.float32(geom.z_min_m)
    z_max = np.float32(geom.domain_z_max_m)
    codes = np.full(r32.shape, kernels.BOUNDARY_INSIDE, dtype=np.int8)
    anode = z32 < z_min
    exit_plane = z32 >= z_max
    if geom.has_plume:
        exit_plane |= (z32 >= np.float32(geom.z_max_m)) & (r32 >= np.float32(geom.max_radius_m))
    codes[anode] = kernels.BOUNDARY_ANODE
    codes[exit_plane] = kernels.BOUNDARY_EXIT
    remaining = ~(anode | exit_plane)
    fi = np.floor(r32 / dr).astype(np.int64)
    jj = np.clip(np.floor((z32 - z_min) / dz).astype(np.int64), 0, nz - 1)
    in_bounds = (fi >= 0) & (fi < nr)
    fi_clip = np.clip(fi, 0, nr - 1)
    in_plasma = in_bounds & masks.plasma_cell[fi_clip, jj]
    wall = remaining & ~in_plasma
    codes[wall] = kernels.BOUNDARY_WALL
    codes[wall & (fi > nr)] = kernels.BOUNDARY_INVALID
    return codes


@dataclass(slots=True)
class MixedPrecisionCPUStepResult:
    """Outputs of one mixed-precision CPU reference step."""

    electrons: ParticleArrays
    ions: ParticleArrays
    phi_v: np.ndarray
    e_r_v_per_m: np.ndarray
    e_z_v_per_m: np.ndarray
    q_e_c: np.ndarray
    q_i_c: np.ndarray
    surface_charge_c: np.ndarray
    field_work_j: float
    max_speed_m_per_s: float
    electron_boundary: BoundaryTally
    ion_boundary: BoundaryTally
    pz_impulse_kg_m_s: float
    pz_electric_kg_m_s: float


def step_mixed_precision_cpu(
    masks: MeshMasks,
    field: MagneticFieldMap,
    poisson: Poisson2D,
    potentials: BoundaryPotentials,
    electron_spec: Species2D,
    ion_spec: Species2D,
    electrons: ParticleArrays,
    ions: ParticleArrays,
    surface_charge_c: np.ndarray,
    dt_s: float,
    *,
    push_ions: bool = True,
    ion_dt_s: float | None = None,
    ec_gather: bool = True,
    mp_config: MixedPrecisionConfig = DEFAULT_MP_CONFIG,
    initial_phi_v: np.ndarray | None = None,
) -> MixedPrecisionCPUStepResult:
    """Execute one collisionless mixed-precision PIC step on CPU (NumPy reference).

    Deposits FP32 particle positions into exact ``int64`` fixed-point bins
    (``2**30``), solves Poisson in ``float64``, casts field gather views to
    ``float32``, and advances particles with the cancellation-free FP32
    relativistic Boris pusher and ``int64`` wall surface-charge deposition.
    """

    if not isfinite(dt_s) or dt_s <= 0.0:
        raise PIC2DValidationError("dt_s must be finite and positive")
    surface = np.asarray(surface_charge_c, dtype=np.float64).copy()
    if mp_config.position_fp32:
        q_e = deposit_fixed_fp32_cpu(masks, electron_spec, electrons)
        q_i = deposit_fixed_fp32_cpu(masks, ion_spec, ions)
    else:
        q_e = kernels.deposit_node_charge(masks, electron_spec, electrons, fixed_point=True)
        q_i = kernels.deposit_node_charge(masks, ion_spec, ions, fixed_point=True)

    source = (q_e + q_i) * masks.charge_to_source + surface
    result = poisson.solve(source, potentials, initial_phi_v=initial_phi_v)
    phi_v = result.phi_v
    e_r, e_z = electric_field_nodes(masks, phi_v)

    field_work = 0.0
    max_speed = 0.0
    pz_impulse = 0.0
    pz_electric = 0.0
    quantum_c = ELEMENTARY_CHARGE_C * electron_spec.macro_weight
    empty_tally = BoundaryTally(0, 0, 0, 0, 0.0, 0.0, 0.0)
    tallies: list[BoundaryTally] = [empty_tally, empty_tally]
    updated_species: list[ParticleArrays] = [electrons, ions]

    species_list = (
        (0, electron_spec, electrons, dt_s, True),
        (1, ion_spec, ions, dt_s if ion_dt_s is None else float(ion_dt_s), bool(push_ions)),
    )
    c2 = LIGHT_SPEED_M_PER_S * LIGHT_SPEED_M_PER_S
    for idx, spec, parts, species_dt, do_push in species_list:
        if not do_push or parts.count == 0:
            continue
        ex, ez, bx, bz = _gather_fields_fp32_cpu(
            masks,
            phi_v,
            e_r,
            e_z,
            field.b_r_t,
            field.b_z_t,
            parts.r_m,
            parts.z_m,
            ec_gather=ec_gather,
            field_view_fp32=mp_config.field_view_fp32,
        )
        mass_weight = spec.mass_kg * spec.macro_weight
        mass_weight_c2 = mass_weight * c2
        if mp_config.velocity_fp32:
            v0_r = np.asarray(parts.vr_m_per_s, dtype=np.float32)
            v0_t = np.asarray(parts.vt_m_per_s, dtype=np.float32)
            v0_z = np.asarray(parts.vz_m_per_s, dtype=np.float32)
            s2_0 = (v0_r * v0_r + v0_t * v0_t + v0_z * v0_z).astype(np.float32)
            b2_0 = np.minimum(s2_0 * np.float32(INV_C2_F32), np.float32(0.9999999))
            gm1_0 = (b2_0 / (np.float32(1.0) + np.sqrt(np.float32(1.0) - b2_0))).astype(np.float64)
            vx, vy, vz = boris_push_fp32_cpu(
                v0_r,
                v0_t,
                v0_z,
                ex,
                ez,
                bx,
                bz,
                spec.charge_c,
                spec.mass_kg,
                species_dt,
                charge_state=parts.charge_state,
            )
        else:
            gm1_0 = kernels.kinetic_energy_j(spec, parts) / mass_weight_c2
            vx, vy, vz = kernels.boris_push(
                parts.vr_m_per_s,
                parts.vt_m_per_s,
                parts.vz_m_per_s,
                ex.astype(np.float64),
                ez.astype(np.float64),
                bx.astype(np.float64),
                bz.astype(np.float64),
                spec.charge_c,
                spec.mass_kg,
                species_dt,
            )

        if mp_config.position_fp32:
            r_new, z_new, vr_new, vt_new, vz_new = advance_positions_fp32_cpu(
                parts.r_m, parts.z_m, vx, vy, vz, species_dt
            )
            s2_1 = (vr_new * vr_new + vt_new * vt_new + vz_new * vz_new).astype(np.float32)
            b2_1 = np.minimum(s2_1 * np.float32(INV_C2_F32), np.float32(0.9999999))
            gm1_1 = (b2_1 / (np.float32(1.0) + np.sqrt(np.float32(1.0) - b2_1))).astype(np.float64)
            ke_after = gm1_1 * mass_weight_c2
            if mp_config.velocity_fp32:
                field_work += float(np.sum((gm1_1 - gm1_0) * mass_weight_c2))
                pz_impulse += mass_weight * float(
                    np.sum(vz_new.astype(np.float64) - np.asarray(parts.vz_m_per_s, dtype=np.float32).astype(np.float64))
                )
            else:
                field_work += float(np.sum(ke_after)) - float(gm1_0 * mass_weight_c2)
                pz_impulse += mass_weight * float(np.sum(vz_new.astype(np.float64) - parts.vz_m_per_s))
            max_speed = max(max_speed, float(np.sqrt(np.max(s2_1.astype(np.float64)))))
            codes = _classify_boundary_fp32_cpu(masks, r_new, z_new)
        else:
            r_new, z_new, vr_new, vt_new, _, _ = kernels.advance_positions(
                parts.r_m, parts.z_m, vx.astype(np.float64), vy.astype(np.float64), vz.astype(np.float64), species_dt
            )
            vz_new = vz.astype(np.float64)
            s2_1 = vr_new**2 + vt_new**2 + vz_new**2
            gm1_1 = s2_1 / c2 / (1.0 + np.sqrt(1.0 - s2_1 / c2))
            ke_after = gm1_1 * mass_weight_c2
            field_work += float(np.sum(ke_after)) - kernels.kinetic_energy_j(spec, parts)
            pz_impulse += mass_weight * float(np.sum(vz_new - parts.vz_m_per_s))
            max_speed = max(max_speed, float(np.sqrt(np.max(s2_1))))
            codes = kernels.classify_boundary(masks, r_new, z_new)

        q_mult = (
            np.maximum(np.asarray(parts.charge_state, dtype=np.int64), 1)
            if parts.charge_state is not None
            else np.ones(parts.count, dtype=np.int64)
        )
        pz_electric += spec.charge_c * spec.macro_weight * species_dt * float(
            np.sum(q_mult * ez.astype(np.float64))
        )

        if np.any(codes == kernels.BOUNDARY_INVALID):
            raise PIC2DStabilityError("a particle crossed more than one cell in a step (Courant violation)")
        wall_mask = codes == kernels.BOUNDARY_WALL
        if np.any(wall_mask):
            sign = 1 if spec.charge_c > 0.0 else -1
            if mp_config.position_fp32:
                surface += wall_surface_deposit_fp32_cpu(
                    masks,
                    r_new[wall_mask],
                    z_new[wall_mask],
                    sign * q_mult[wall_mask],
                    quantum_c,
                )
            else:
                surface += kernels.wall_surface_deposit(
                    masks,
                    r_new[wall_mask],
                    z_new[wall_mask],
                    sign * q_mult[wall_mask] * quantum_c,
                    fixed_point=True,
                    quantum_c=quantum_c,
                )

        anode_m = codes == kernels.BOUNDARY_ANODE
        exit_m = codes == kernels.BOUNDARY_EXIT
        tallies[idx] = BoundaryTally(
            anode=int(np.count_nonzero(anode_m)),
            exit=int(np.count_nonzero(exit_m)),
            wall=int(np.count_nonzero(wall_mask)),
            invalid=0,
            kinetic_energy_anode_j=float(ke_after[anode_m].sum()),
            kinetic_energy_exit_j=float(ke_after[exit_m].sum()),
            kinetic_energy_wall_j=float(ke_after[wall_mask].sum()),
        )
        keep = codes == kernels.BOUNDARY_INSIDE
        updated_species[idx] = ParticleArrays(
            np.asarray(r_new[keep], dtype=np.float64),
            np.asarray(z_new[keep], dtype=np.float64),
            np.asarray(vr_new[keep], dtype=np.float64),
            np.asarray(vt_new[keep], dtype=np.float64),
            np.asarray(vz_new[keep], dtype=np.float64),
            None if parts.charge_state is None else parts.charge_state[keep].copy(),
        )

    return MixedPrecisionCPUStepResult(
        electrons=updated_species[0],
        ions=updated_species[1],
        phi_v=phi_v,
        e_r_v_per_m=e_r,
        e_z_v_per_m=e_z,
        q_e_c=q_e,
        q_i_c=q_i,
        surface_charge_c=surface,
        field_work_j=field_work,
        max_speed_m_per_s=max_speed,
        electron_boundary=tallies[0],
        ion_boundary=tallies[1],
        pz_impulse_kg_m_s=pz_impulse,
        pz_electric_kg_m_s=pz_electric,
    )


# ---------------------------------------------------------------------- Warp runner
class MixedPrecisionPICRunner:
    """Standalone Warp mixed-precision PIC driver (FP32 particles, FP64 fields, int64 deposit).

    Wraps ``MeshMasks``, ``MagneticFieldMap``, and an FP64 Poisson solver
    (``Poisson2D``, ``WarpBlockThomas``, ``WarpPoisson``, or ``WarpPoissonMG``)
    with ``DeviceSpeciesFP32`` particle storage and both separate and fused
    push-deposit execution paths.
    """

    def __init__(
        self,
        masks: MeshMasks,
        field: MagneticFieldMap,
        potentials: BoundaryPotentials,
        dt_s: float,
        macro_weight: float,
        *,
        poisson_config: PoissonConfig2D = DEFAULT_POISSON_CONFIG,
        mp_config: MixedPrecisionConfig = DEFAULT_MP_CONFIG,
        device: str = "cpu",
        ec_gather: bool = True,
        fused_push_deposit: bool = True,
        ion_subcycle: int = 1,
        use_graph: bool = True,
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        if not isfinite(dt_s) or dt_s <= 0.0:
            raise PIC2DValidationError("dt_s must be finite and positive")
        if not isfinite(macro_weight) or macro_weight <= 0.0:
            raise PIC2DValidationError("macro_weight must be finite and positive")
        if ion_subcycle < 1:
            raise PIC2DValidationError("ion_subcycle must be >= 1")

        self.masks = masks
        self.field = field
        self.potentials = potentials
        self.dt_s = float(dt_s)
        self.macro_weight = float(macro_weight)
        self.poisson_config = poisson_config
        self.mp_config = mp_config
        self.ec_gather = bool(ec_gather)
        self.fused_push_deposit = bool(fused_push_deposit)
        self.ion_subcycle = int(ion_subcycle)
        self.device = resolve_device(device)

        self.electron = electron_species(self.macro_weight)
        self.ion = xenon_ion_species(self.macro_weight)
        grid = masks.grid
        self.nr, self.nz = grid.cell_shape
        self.node_count = int(np.prod(grid.node_shape))
        dev = self.device

        def f64(arr: np.ndarray) -> Any:
            return wp.array(np.ascontiguousarray(arr, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)

        def i32(arr: np.ndarray) -> Any:
            return wp.array(np.ascontiguousarray(arr, dtype=np.int32).ravel(), dtype=wp.int32, device=dev)

        # FP64 Poisson solver
        self.gpu_poisson: WarpPoisson | None = None
        self.device_direct: WarpBlockThomas | None = None
        self.host_poisson: Poisson2D | None = None
        self.source_dev: Any = None
        if poisson_config.method == "pcg":
            self.gpu_poisson = WarpPoisson(masks, potentials, poisson_config, dev, use_graph=use_graph)
        elif poisson_config.method == "device-direct":
            self.device_direct = WarpBlockThomas(masks, potentials, poisson_config, dev, use_graph=use_graph)
        elif poisson_config.method == "device-mg":
            from .warp_poisson_mg import WarpPoissonMG

            self.device_direct = WarpPoissonMG(masks, potentials, poisson_config, dev, use_graph=use_graph)  # type: ignore[assignment]
        else:
            self.host_poisson = Poisson2D(masks, poisson_config)
            self.source_dev = wp.zeros(self.node_count, dtype=wp.float64, device=dev)

        code_r, code_z = efield_stencil_codes(masks)
        self.code_r = i32(code_r)
        self.code_z = i32(code_z)
        self.ratio = f64(masks.charge_to_source)
        self.plasma_cell = i32(masks.plasma_cell)
        self.plasma_node = i32(masks.plasma_node)
        self.b_r_f64 = f64(field.b_r_t)
        self.b_z_f64 = f64(field.b_z_t)

        # FP64 field & charge arrays + int64 ping-pong accumulators for fused push-deposit
        self.acc_e = wp.zeros(self.node_count, dtype=wp.int64, device=dev)
        self.acc_e_next = wp.zeros(self.node_count, dtype=wp.int64, device=dev)
        self.acc_i = wp.zeros(self.node_count, dtype=wp.int64, device=dev)
        self.acc_i_next = wp.zeros(self.node_count, dtype=wp.int64, device=dev)
        self.acc_wall = wp.zeros(self.node_count, dtype=wp.int64, device=dev)
        self.q_e = wp.zeros(self.node_count, dtype=wp.float64, device=dev)
        self.q_i = wp.zeros(self.node_count, dtype=wp.float64, device=dev)
        self.surface = wp.zeros(self.node_count, dtype=wp.float64, device=dev)
        self.phi = wp.zeros(self.node_count, dtype=wp.float64, device=dev)
        self.e_r = wp.zeros(self.node_count, dtype=wp.float64, device=dev)
        self.e_z = wp.zeros(self.node_count, dtype=wp.float64, device=dev)

        # FP32 read-only gather views (populated from FP64 once per step)
        self.phi_f32 = wp.zeros(self.node_count, dtype=wp.float32, device=dev)
        self.e_r_f32 = wp.zeros(self.node_count, dtype=wp.float32, device=dev)
        self.e_z_f32 = wp.zeros(self.node_count, dtype=wp.float32, device=dev)
        self.b_r_f32 = wp.zeros(self.node_count, dtype=wp.float32, device=dev)
        self.b_z_f32 = wp.zeros(self.node_count, dtype=wp.float32, device=dev)

        self.stats = wp.zeros(MP_STATS_SIZE, dtype=wp.float64, device=dev)
        self.slots = wp.zeros(2, dtype=wp.int32, device=dev)
        self._partial = wp.zeros(REDUCTION_THREADS, dtype=wp.float64, device=dev)
        self._energy_out = wp.zeros(2, dtype=wp.float64, device=dev)
        self._scratch_capacity = 0
        self._offsets: Any = None
        self._tmp_f32: list[Any] = []
        self._tmp_alive: Any = None
        self._tmp_charge: Any = None

        self.electrons: DeviceSpeciesFP32 = DeviceSpeciesFP32.allocate(1024, dev)
        self.ions: DeviceSpeciesFP32 = DeviceSpeciesFP32.allocate(1024, dev)
        self.step_count = 0
        self.time_s = 0.0
        self._acc_primed = False
        self._ions_dirty = True
        self.cumulative: dict[str, float] = self._empty_cumulative()

        if self.device_direct is not None:
            self.device_direct.bind(self.q_e, self.q_i, self.surface, self.phi)

    @staticmethod
    def _empty_cumulative() -> dict[str, float]:
        return {
            "field_work_j": 0.0,
            "pz_impulse": 0.0,
            "pz_impulse_electric": 0.0,
            "anode_electrons": 0.0,
            "exit_electrons": 0.0,
            "wall_electrons": 0.0,
            "anode_ions": 0.0,
            "exit_ions": 0.0,
            "wall_ions": 0.0,
            "ke_absorbed_anode_j": 0.0,
            "ke_absorbed_exit_j": 0.0,
            "ke_absorbed_wall_j": 0.0,
            "pz_anode_electrons": 0.0,
            "pz_exit_electrons": 0.0,
            "pz_wall_electrons": 0.0,
            "pz_anode_ions": 0.0,
            "pz_exit_ions": 0.0,
            "pz_wall_ions": 0.0,
            "body_face_electrons": 0.0,
            "body_face_ions": 0.0,
        }

    def _ensure_compact_scratch(self, capacity: int) -> None:
        if capacity <= self._scratch_capacity:
            return
        dev = self.device
        self._scratch_capacity = capacity
        self._offsets = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self._tmp_f32 = [wp.zeros(capacity, dtype=wp.float32, device=dev) for _ in range(5)]
        self._tmp_alive = wp.zeros(capacity, dtype=wp.int32, device=dev)
        self._tmp_charge = wp.ones(capacity, dtype=wp.int32, device=dev)

    def _set_slots(self, n_e: int, n_i: int) -> None:
        wp.copy(
            self.slots,
            wp.array(np.array([int(n_e), int(n_i)], dtype=np.int32), dtype=wp.int32, device=self.device),
        )

    def load_particles(
        self,
        electrons: ParticleArrays,
        ions: ParticleArrays,
        *,
        surface_charge_c: np.ndarray | None = None,
        phi_v: np.ndarray | None = None,
    ) -> None:
        """Upload FP64 particle populations and initial FP64 field state."""

        self.electrons = DeviceSpeciesFP32.from_particle_arrays(electrons, self.device)
        self.ions = DeviceSpeciesFP32.from_particle_arrays(ions, self.device)
        self._set_slots(electrons.count, ions.count)
        if surface_charge_c is not None:
            s_arr = np.ascontiguousarray(surface_charge_c, dtype=np.float64).ravel()
            wp.copy(self.surface, wp.array(s_arr, dtype=wp.float64, device=self.device))
        else:
            self.surface.zero_()
        if phi_v is not None:
            p_arr = np.ascontiguousarray(phi_v, dtype=np.float64).ravel()
            wp.copy(self.phi, wp.array(p_arr, dtype=wp.float64, device=self.device))
            if self.gpu_poisson is not None:
                x = np.asarray(phi_v, dtype=np.float64).copy()
                x[~self.masks.unknown_node] = 0.0
                wp.copy(self.gpu_poisson.x, wp.array(x.ravel(), dtype=wp.float64, device=self.device))
        else:
            self.phi.zero_()
            if self.gpu_poisson is not None:
                self.gpu_poisson.x.zero_()
        self.stats.zero_()
        self.acc_wall.zero_()
        self.step_count = 0
        self.time_s = 0.0
        self.cumulative = self._empty_cumulative()
        # Prime int64 accumulators once so fused push-deposit starts ready on step 0.
        self._deposit_into(self.electrons, 0, self.acc_e)
        self._deposit_into(self.ions, 1, self.acc_i)
        self._acc_primed = True
        self._ions_dirty = False

    def _deposit_into(self, species: DeviceSpeciesFP32, slot: int, accumulator: Any) -> None:
        grid = self.masks.grid
        accumulator.zero_()
        if species.bound > 0:
            wp.launch(
                deposit_fixed_fp32_kernel,
                dim=species.bound,
                inputs=[
                    species.r,
                    species.z,
                    species.alive_flags,
                    species.charge_state,
                    self.slots,
                    slot,
                    np.float32(grid.dr_m),
                    np.float32(grid.dz_m),
                    np.float32(grid.geometry.z_min_m),
                    self.nr,
                    self.nz,
                    np.float32(FIXED_POINT_SCALE_FP32),
                    accumulator,
                ],
                device=self.device,
            )

    def deposit(self, species_key: str) -> np.ndarray:
        """Deposit ``'e'`` or ``'i'`` via FP32 -> int64 and return FP64 charge map (C)."""

        if species_key == "e":
            spec_dev, slot, acc, out, spec = self.electrons, 0, self.acc_e, self.q_e, self.electron
        elif species_key == "i":
            spec_dev, slot, acc, out, spec = self.ions, 1, self.acc_i, self.q_i, self.ion
        else:
            raise PIC2DValidationError("species_key must be 'e' or 'i'")
        self._deposit_into(spec_dev, slot, acc)
        factor = spec.charge_c * self.macro_weight / FIXED_POINT_SCALE_FP32
        wp.launch(int_to_charge_kernel, dim=self.node_count, inputs=[acc, factor, out], device=self.device)
        wp.synchronize_device(self.device)
        return out.numpy().reshape(self.masks.grid.node_shape).copy()

    def _solve_poisson_fp64(self) -> None:
        dev = self.device
        if self.gpu_poisson is not None:
            self.gpu_poisson.solve(self.q_e, self.q_i, self.surface, self.phi)
        elif self.device_direct is not None:
            self.device_direct.solve(self.q_e, self.q_i, self.surface, self.phi)
        else:
            assert self.host_poisson is not None
            wp.launch(
                host_source_kernel,
                dim=self.node_count,
                inputs=[self.q_e, self.q_i, self.ratio, self.surface, self.source_dev],
                device=dev,
            )
            source = self.source_dev.numpy().reshape(self.masks.grid.node_shape)
            result = self.host_poisson.solve(source, self.potentials)
            wp.copy(self.phi, wp.array(result.phi_v.ravel(), dtype=wp.float64, device=dev))

    def _cast_fields_to_fp32(self) -> None:
        wp.launch(
            cast_field_f64_to_f32_kernel,
            dim=self.node_count,
            inputs=[
                self.phi,
                self.e_r,
                self.e_z,
                self.b_r_f64,
                self.b_z_f64,
                self.phi_f32,
                self.e_r_f32,
                self.e_z_f32,
                self.b_r_f32,
                self.b_z_f32,
            ],
            device=self.device,
        )

    def step(self, *, fused: bool | None = None) -> None:
        """Launch one mixed-precision PIC step on the Warp device."""

        use_fused = self.fused_push_deposit if fused is None else bool(fused)
        dev = self.device
        grid = self.masks.grid
        geom = grid.geometry
        ion_step = (self.step_count + 1) % self.ion_subcycle == 0

        if not use_fused or not self._acc_primed:
            self._deposit_into(self.electrons, 0, self.acc_e)
            if self._ions_dirty or not self._acc_primed:
                self._deposit_into(self.ions, 1, self.acc_i)
                self._ions_dirty = False
            self._acc_primed = True

        e_factor = self.electron.charge_c * self.macro_weight / FIXED_POINT_SCALE_FP32
        i_factor = self.ion.charge_c * self.macro_weight / FIXED_POINT_SCALE_FP32
        wp.launch(int_to_charge_kernel, dim=self.node_count, inputs=[self.acc_e, e_factor, self.q_e], device=dev)
        wp.launch(int_to_charge_kernel, dim=self.node_count, inputs=[self.acc_i, i_factor, self.q_i], device=dev)

        self._solve_poisson_fp64()
        wp.launch(
            efield_kernel,
            dim=self.node_count,
            inputs=[self.phi, self.code_r, self.code_z, grid.dr_m, grid.dz_m, self.nz, self.e_r, self.e_z],
            device=dev,
        )
        self._cast_fields_to_fp32()

        c2 = LIGHT_SPEED_M_PER_S * LIGHT_SPEED_M_PER_S
        has_plume = 1 if self.masks.has_plume else 0
        ec_flag = 1 if self.ec_gather else 0
        dr32 = np.float32(grid.dr_m)
        dz32 = np.float32(grid.dz_m)
        z_min32 = np.float32(geom.z_min_m)
        z_max32 = np.float32(geom.domain_z_max_m)
        z_exit32 = np.float32(geom.z_max_m)
        r_outer32 = np.float32(geom.max_radius_m)
        r_exit32 = np.float32(geom.exit_radius_m)
        scale32 = np.float32(FIXED_POINT_SCALE_FP32)

        for slot, (spec, dev_sp, do_push) in enumerate(
            ((self.electron, self.electrons, True), (self.ion, self.ions, ion_step))
        ):
            is_electron = slot == 0
            if not do_push or dev_sp.bound == 0:
                if use_fused and do_push and dev_sp.bound == 0:
                    if is_electron:
                        self.acc_e.zero_()
                    else:
                        self.acc_i.zero_()
                continue
            species_dt = self.dt_s if is_electron else self.dt_s * self.ion_subcycle
            half_kick_base = np.float32(spec.charge_c * species_dt / (2.0 * spec.mass_kg))
            mass_weight = spec.mass_kg * self.macro_weight
            mass_weight_c2 = mass_weight * c2
            charge_weight_dt = spec.charge_c * self.macro_weight * species_dt
            charge_sign = wp.int64(1 if spec.charge_c > 0.0 else -1)
            count_slot = MP_STATS_E_COUNTS if is_electron else MP_STATS_I_COUNTS
            energy_slot = MP_STATS_E_ENERGY if is_electron else MP_STATS_I_ENERGY
            pz_slot = MP_STATS_E_PZ if is_electron else MP_STATS_I_PZ
            body_slot = MP_STATS_BODY_FACE_E if is_electron else MP_STATS_BODY_FACE_I
            launch_dim = padded_dim(dev_sp.bound, PARTICLE_BLOCK_FP32)

            if use_fused:
                next_acc = self.acc_e_next if is_electron else self.acc_i_next
                next_acc.zero_()
                wp.launch(
                    fused_push_and_deposit_fp32_kernel,
                    dim=launch_dim,
                    block_dim=PARTICLE_BLOCK_FP32,
                    inputs=[
                        dev_sp.r, dev_sp.z, dev_sp.vr, dev_sp.vt, dev_sp.vz,
                        dev_sp.alive_flags, dev_sp.charge_state,
                        self.phi_f32, self.e_r_f32, self.e_z_f32, self.b_r_f32, self.b_z_f32,
                        dr32, dz32, z_min32, z_max32, self.nr, self.nz,
                        self.plasma_cell, self.plasma_node, self.slots, slot,
                        half_kick_base, np.float32(species_dt),
                        charge_weight_dt, mass_weight, mass_weight_c2,
                        scale32, charge_sign, self.acc_wall, next_acc,
                        self.stats, count_slot, energy_slot, pz_slot, body_slot,
                        has_plume, z_exit32, r_outer32, r_exit32, ec_flag,
                    ],
                    device=dev,
                )
                if is_electron:
                    self.acc_e, self.acc_e_next = self.acc_e_next, self.acc_e
                else:
                    self.acc_i, self.acc_i_next = self.acc_i_next, self.acc_i
            else:
                wp.launch(
                    push_fp32_ec_kernel,
                    dim=launch_dim,
                    block_dim=PARTICLE_BLOCK_FP32,
                    inputs=[
                        dev_sp.r, dev_sp.z, dev_sp.vr, dev_sp.vt, dev_sp.vz,
                        dev_sp.alive_flags, dev_sp.charge_state,
                        self.phi_f32, self.e_r_f32, self.e_z_f32, self.b_r_f32, self.b_z_f32,
                        dr32, dz32, z_min32, z_max32, self.nr, self.nz,
                        self.plasma_cell, self.plasma_node, self.slots, slot,
                        half_kick_base, np.float32(species_dt),
                        charge_weight_dt, mass_weight, mass_weight_c2,
                        scale32, charge_sign, self.acc_wall,
                        self.stats, count_slot, energy_slot, pz_slot, body_slot,
                        has_plume, z_exit32, r_outer32, r_exit32, ec_flag,
                    ],
                    device=dev,
                )
                if not is_electron:
                    self._ions_dirty = True

        if not use_fused:
            self._acc_primed = False
        wp.launch(
            wall_int_to_charge_kernel,
            dim=self.node_count,
            inputs=[self.acc_wall, ELEMENTARY_CHARGE_C * self.macro_weight / FIXED_POINT_SCALE_FP32, self.surface],
            device=dev,
        )
        self.step_count += 1
        self.time_s = self.step_count * self.dt_s

    def sync_stats(self) -> dict[str, float]:
        """Synchronize device stats, enforce Courant/residual checks, and update cumulative ledger."""

        if self.device_direct is not None and self.step_count > 0:
            self.device_direct.queue_residual_check()
            self.device_direct.verify()
        stats = self.stats.numpy()
        if stats[MP_STATS_INVALID] != 0.0:
            raise PIC2DStabilityError("a particle crossed more than one cell in a step (Courant violation)")
        cum = self.cumulative
        cum["field_work_j"] += float(stats[MP_STATS_WORK])
        cum["pz_impulse"] += float(stats[MP_STATS_PZ_IMPULSE])
        cum["pz_impulse_electric"] += float(stats[MP_STATS_PZ_ELECTRIC])
        for base, e_base, pz_base, label in (
            (MP_STATS_E_COUNTS, MP_STATS_E_ENERGY, MP_STATS_E_PZ, "electrons"),
            (MP_STATS_I_COUNTS, MP_STATS_I_ENERGY, MP_STATS_I_PZ, "ions"),
        ):
            cum[f"anode_{label}"] += float(stats[base])
            cum[f"exit_{label}"] += float(stats[base + 1])
            cum[f"wall_{label}"] += float(stats[base + 2])
            cum["ke_absorbed_anode_j"] += float(stats[e_base])
            cum["ke_absorbed_exit_j"] += float(stats[e_base + 1])
            cum["ke_absorbed_wall_j"] += float(stats[e_base + 2])
            cum[f"pz_anode_{label}"] += float(stats[pz_base])
            cum[f"pz_exit_{label}"] += float(stats[pz_base + 1])
            cum[f"pz_wall_{label}"] += float(stats[pz_base + 2])
        cum["body_face_electrons"] += float(stats[MP_STATS_BODY_FACE_E])
        cum["body_face_ions"] += float(stats[MP_STATS_BODY_FACE_I])
        max_speed = sqrt(max(float(stats[MP_STATS_MAX_SPEED2]), 0.0))
        self.electrons.alive -= int(stats[MP_STATS_E_COUNTS] + stats[MP_STATS_E_COUNTS + 1] + stats[MP_STATS_E_COUNTS + 2])
        self.ions.alive -= int(stats[MP_STATS_I_COUNTS] + stats[MP_STATS_I_COUNTS + 1] + stats[MP_STATS_I_COUNTS + 2])
        self.stats.zero_()
        return {"max_speed_m_per_s": max_speed, **cum}

    def compact(self) -> None:
        """Compact live FP32 particles to contiguous prefixes on device."""

        dev = self.device
        for slot, sp in ((0, self.electrons), (1, self.ions)):
            used = sp.bound
            if used == 0:
                sp.alive = 0
                continue
            self._ensure_compact_scratch(sp.capacity)
            wp.utils.array_scan(sp.alive_flags[:used], self._offsets[:used], inclusive=True)
            total = int(self._offsets[used - 1 : used].numpy()[0])
            wp.utils.array_scan(sp.alive_flags[:used], self._offsets[:used], inclusive=False)
            self._tmp_alive.zero_()
            wp.launch(
                compact_fp32_kernel,
                dim=used,
                inputs=[
                    sp.alive_flags, self._offsets, self.slots, slot,
                    sp.r, sp.z, sp.vr, sp.vt, sp.vz, sp.charge_state,
                    self._tmp_f32[0], self._tmp_f32[1], self._tmp_f32[2], self._tmp_f32[3], self._tmp_f32[4],
                    self._tmp_alive, self._tmp_charge,
                ],
                device=dev,
            )
            sp.alive_flags.zero_()
            if total > 0:
                for src, dst in zip(self._tmp_f32, (sp.r, sp.z, sp.vr, sp.vt, sp.vz)):
                    wp.copy(dst, src, count=total)
                wp.copy(sp.alive_flags, self._tmp_alive, count=total)
                wp.copy(sp.charge_state, self._tmp_charge, count=total)
            sp.bound = total
            sp.alive = total
        self._set_slots(self.electrons.alive, self.ions.alive)

    def kinetic_energies_j(self) -> tuple[float, float]:
        """Compute FP64 relativistic kinetic energy sums ``(ke_e, ke_i)`` on device."""

        dev = self.device
        c2 = LIGHT_SPEED_M_PER_S * LIGHT_SPEED_M_PER_S
        for slot, spec, sp in ((0, self.electron, self.electrons), (1, self.ion, self.ions)):
            if sp.bound > 0:
                wp.launch(
                    energy_sum_fp32_kernel,
                    dim=REDUCTION_THREADS,
                    inputs=[
                        sp.vr, sp.vt, sp.vz, sp.alive_flags, self.slots, slot,
                        REDUCTION_THREADS, spec.mass_kg * self.macro_weight * c2, self._partial,
                    ],
                    device=dev,
                )
            else:
                self._partial.zero_()
            wp.launch(
                final_sum_kernel,
                dim=1,
                inputs=[self._partial, REDUCTION_THREADS, self._energy_out, slot],
                device=dev,
            )
        out = self._energy_out.numpy()
        return float(out[0]), float(out[1])

    def phi_v(self) -> np.ndarray:
        wp.synchronize_device(self.device)
        return self.phi.numpy().reshape(self.masks.grid.node_shape).copy()

    def surface_charge_c(self) -> np.ndarray:
        wp.synchronize_device(self.device)
        return self.surface.numpy().reshape(self.masks.grid.node_shape).copy()

    def charge_maps(self) -> tuple[np.ndarray, np.ndarray]:
        wp.synchronize_device(self.device)
        shape = self.masks.grid.node_shape
        return self.q_e.numpy().reshape(shape).copy(), self.q_i.numpy().reshape(shape).copy()

    def download_particles(self) -> tuple[ParticleArrays, ParticleArrays]:
        wp.synchronize_device(self.device)
        return self.electrons.download(), self.ions.download()

    def run(
        self,
        steps: int,
        *,
        fused: bool | None = None,
        compact: bool = True,
    ) -> dict[str, Any]:
        """Run ``steps`` mixed-precision PIC steps and return summary diagnostics."""

        if steps < 0:
            raise PIC2DValidationError("steps must be >= 0")
        for _ in range(steps):
            self.step(fused=fused)
        synced = self.sync_stats()
        if compact:
            self.compact()
        ke_e, ke_i = self.kinetic_energies_j()
        return {
            "step": self.step_count,
            "time_s": self.time_s,
            "electrons": self.electrons.alive,
            "ions": self.ions.alive,
            "kinetic_electron_j": ke_e,
            "kinetic_ion_j": ke_i,
            "phi_v": self.phi_v(),
            "surface_charge_c": self.surface_charge_c(),
            "max_speed_m_per_s": synced["max_speed_m_per_s"],
            "cumulative": dict(self.cumulative),
        }


__all__ = [
    "DEFAULT_MP_CONFIG",
    "DEFAULT_POISSON_CONFIG",
    "FIXED_POINT_BITS_FP32",
    "FIXED_POINT_SCALE_FP32",
    "FIXED_POINT_SCALE_FP32_INT",
    "MP_STATS_BODY_FACE_E",
    "MP_STATS_BODY_FACE_I",
    "MP_STATS_E_COUNTS",
    "MP_STATS_E_ENERGY",
    "MP_STATS_E_PZ",
    "MP_STATS_INVALID",
    "MP_STATS_I_COUNTS",
    "MP_STATS_I_ENERGY",
    "MP_STATS_I_PZ",
    "MP_STATS_MAX_SPEED2",
    "MP_STATS_PZ_ELECTRIC",
    "MP_STATS_PZ_IMPULSE",
    "MP_STATS_SIZE",
    "MP_STATS_WORK",
    "DeviceSpeciesFP32",
    "MixedPrecisionCPUStepResult",
    "MixedPrecisionConfig",
    "MixedPrecisionPICRunner",
    "advance_positions_fp32_cpu",
    "boris_push_fp32_cpu",
    "cast_field_f64_to_f32_kernel",
    "compact_fp32_kernel",
    "deposit_fixed_fp32_cpu",
    "deposit_fixed_fp32_kernel",
    "energy_sum_fp32_kernel",
    "fused_push_and_deposit_fp32_kernel",
    "push_fp32_ec_kernel",
    "step_mixed_precision_cpu",
    "wall_surface_deposit_fp32_cpu",
]
