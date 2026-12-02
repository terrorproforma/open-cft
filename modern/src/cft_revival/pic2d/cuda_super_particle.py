"""Native CUDA C++ (``.cu``) Fused Particle Super-Kernel (Tier 1.2) for Open-CFT PIC2D.

Compiles :file:`cuda/super_particle_kernel.cu` on demand via NVRTC (with ``nvcc``
fallback and SHA-256 disk caching) and launches directly onto NVIDIA Warp's active
CUDA stream so every launch captures natively inside ``wp.ScopedCapture`` graphs.

Fuses the entire electron time step into a single register-resident pass
(1 global SoA read + 1 global SoA write instead of 4 separate kernels):

1. Bilinear ``E`` & ``B`` gather from nodal ``(e_r, e_z, b_r, b_z)`` (or Lewis EC /
   ECsim midpoint from ``phi``)
2. Relativistic / non-relativistic Boris or ECsim midpoint push in cylindrical
   ``(r, z)`` with exact meridional rotation and ``r = 0`` axis reflection
3. Wall / anode / exit boundary classification, absorption (``alive = 0``),
   exact ``int64`` dielectric surface charge deposit, and SEE wall-hit queue
4. In-register Bohm / local 2D ECDI cross-field scattering (scalar or bilinear
   ``alpha_2d`` with stateless deterministic Philox4x32-10 RNG)
5. In-register MCC null-collision check against spatially varying ``n_neutral(r, z)``
   (elastic, excitation, ionization -> device birth queue, fail-closed on overflow)
6. Warp-aggregated or shared-memory-tiled exact ``int64`` charge deposit (plus
   optional FP64 ``rho_e`` and ECsim susceptibility ``sigma_e``) before writing
   updated ``(r, z, vr, vt, vz, alive)`` once back to global memory.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cuda_smem_deposit import (
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    _cu_check,
    _find_nvcc,
    _load_cuda_driver,
    _load_nvrtc,
    smem_deposit_available,
)
from .kernels import FIXED_POINT_SCALE
from .models import ELECTRON_MASS_KG, ELEMENTARY_CHARGE_C, PIC2DDeviceError, PIC2DValidationError

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

CU_SUPER_SRC_PATH = Path(__file__).resolve().parent / "cuda" / "super_particle_kernel.cu"

# Fixed telemetry stats buffer layout (float64 device array of length SUPER_STAT_COUNT).
SUPER_STAT_WORK = 0
SUPER_STAT_MAX_SPEED2 = 1
SUPER_STAT_INVALID = 2
SUPER_STAT_ANODE_COUNT = 3
SUPER_STAT_EXIT_COUNT = 4
SUPER_STAT_WALL_COUNT = 5
SUPER_STAT_ANODE_ENERGY = 6
SUPER_STAT_EXIT_ENERGY = 7
SUPER_STAT_WALL_ENERGY = 8
SUPER_STAT_BOHM_HITS = 9
SUPER_STAT_MCC_CANDIDATES = 10
SUPER_STAT_MCC_ELASTIC = 11
SUPER_STAT_MCC_EXCITATION = 12
SUPER_STAT_MCC_IONIZATION = 13
SUPER_STAT_MCC_NULL = 14
SUPER_STAT_MCC_INELASTIC_J = 15
SUPER_STAT_BIRTH_OVERFLOW = 16
SUPER_STAT_WALL_OVERFLOW = 17
SUPER_STAT_SURVIVING = 18
SUPER_STAT_PZ_IMPULSE = 19
SUPER_STAT_PZ_COLLISIONS = 20
SUPER_STAT_META_STEPWISE = 21
SUPER_STAT_META_SUPERELASTIC = 22
SUPER_STAT_ION_PLUME = 23
SUPER_MAX_EXC_LEVELS = 16
SUPER_STAT_EXC_LEVELS = 24  # slots 24..39: per-level excitation tallies (up to 16 levels)
SUPER_STAT_MI_DIRECT_XE2 = 40
SUPER_STAT_MI_DIRECT_XE3 = 41
SUPER_STAT_MI_E_BORN = 42
SUPER_STAT_MI_I_BORN = 43
SUPER_STAT_MI_INELASTIC_EV = 44
SUPER_STAT_MI_PZ_COLL = 45
SUPER_STAT_COUNT = 48

_INSTANCE_CACHE: dict[int, CudaSuperParticleKernels | None] = {}


def _ptr_val(arr: Any | None) -> int:
    """Return raw device pointer integer for a Warp array, int, or None."""
    if arr is None:
        return 0
    if isinstance(arr, int):
        return arr
    return int(arr.ptr)


def _c_ptr(arr: Any | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(_ptr_val(arr))


class CSuperParticleParams(ctypes.Structure):
    """Exact ABI mirror of ``struct SuperParticleParams`` in ``super_particle_kernel.cu``."""

    _fields_ = [
        # --- 32 x 64-bit device pointers (256 bytes) ---
        ("alpha_2d_ptr", ctypes.c_uint64),
        ("sigma_tables", ctypes.c_uint64),
        ("exc_thresholds_ptr", ctypes.c_uint64),
        ("n_neutral_ptr", ctypes.c_uint64),
        ("neutral_scale_ptr", ctypes.c_uint64),
        ("plasma_cell_ptr", ctypes.c_uint64),
        ("plasma_node_ptr", ctypes.c_uint64),
        ("step_counter_ptr", ctypes.c_uint64),
        ("weight_mult_ptr", ctypes.c_uint64),
        ("slots_ptr", ctypes.c_uint64),
        ("meta_density_ptr", ctypes.c_uint64),
        ("meta_table_ptr", ctypes.c_uint64),
        ("branching_units_ptr", ctypes.c_uint64),
        ("sink_iz_ptr", ctypes.c_uint64),
        ("sink_exc_ptr", ctypes.c_uint64),
        ("sink_miz_ptr", ctypes.c_uint64),
        ("sink_msuper_ptr", ctypes.c_uint64),
        ("gas_drift_r_ptr", ctypes.c_uint64),
        ("gas_drift_t_ptr", ctypes.c_uint64),
        ("gas_drift_z_ptr", ctypes.c_uint64),
        ("gas_thermal_ptr", ctypes.c_uint64),
        ("mi_table_ptr", ctypes.c_uint64),
        ("birth_e_count_ptr", ctypes.c_uint64),
        ("birth_e_offset_ptr", ctypes.c_uint64),
        ("birth_charge_state_ptr", ctypes.c_uint64),
        ("birth_e2_vr_ptr", ctypes.c_uint64),
        ("birth_e2_vt_ptr", ctypes.c_uint64),
        ("birth_e2_vz_ptr", ctypes.c_uint64),
        ("birth_e3_vr_ptr", ctypes.c_uint64),
        ("birth_e3_vt_ptr", ctypes.c_uint64),
        ("birth_e3_vz_ptr", ctypes.c_uint64),
        ("birth_origin_ptr", ctypes.c_uint64),
        # --- 44 x 64-bit scalars (352 bytes) ---
        ("dr", ctypes.c_double),
        ("dz", ctypes.c_double),
        ("inv_dr", ctypes.c_double),
        ("inv_dz", ctypes.c_double),
        ("r_max", ctypes.c_double),
        ("z_min", ctypes.c_double),
        ("z_max", ctypes.c_double),
        ("dt", ctypes.c_double),
        ("charge", ctypes.c_double),
        ("mass", ctypes.c_double),
        ("q_over_m", ctypes.c_double),
        ("weight", ctypes.c_double),
        ("mass_weight", ctypes.c_double),
        ("fixed_point_scale", ctypes.c_double),
        ("charge_sign", ctypes.c_int64),
        ("ion_mass_weight", ctypes.c_double),
        ("ion_thermal", ctypes.c_double),
        ("alpha_scalar", ctypes.c_double),
        ("dt_e_over_m", ctypes.c_double),
        ("nu_max", ctypes.c_double),
        ("mcc_prob", ctypes.c_double),
        ("e_min", ctypes.c_double),
        ("dlog_e", ctypes.c_double),
        ("e_max", ctypes.c_double),
        ("threshold_exc", ctypes.c_double),
        ("threshold_ion", ctypes.c_double),
        ("vahedi_b_ev", ctypes.c_double),
        ("n_neutral_scalar", ctypes.c_double),
        ("z_exit", ctypes.c_double),
        ("r_outer", ctypes.c_double),
        ("r_exit", ctypes.c_double),
        ("ecsim_mass_coeff", ctypes.c_double),
        ("meta_step_ev", ctypes.c_double),
        ("meta_max_ev", ctypes.c_double),
        ("meta_threshold", ctypes.c_double),
        ("meta_energy", ctypes.c_double),
        ("sink_unit", ctypes.c_double),
        ("mi_nu_max", ctypes.c_double),
        ("mi_prob", ctypes.c_double),
        ("mi_step_ev", ctypes.c_double),
        ("mi_max_ev", ctypes.c_double),
        ("mi_th_d2", ctypes.c_double),
        ("mi_th_d3", ctypes.c_double),
        ("mi_ion_thermal", ctypes.c_double),
        # --- 34 x 32-bit ints (136 bytes; total = 744 bytes, 8-byte aligned) ---
        ("nr", ctypes.c_int32),
        ("nz", ctypes.c_int32),
        ("node_count", ctypes.c_int32),
        ("cell_count", ctypes.c_int32),
        ("n_particles", ctypes.c_int32),
        ("slot_index", ctypes.c_int32),
        ("bohm_enabled", ctypes.c_int32),
        ("use_local_alpha", ctypes.c_int32),
        ("bohm_mode", ctypes.c_int32),
        ("mcc_enabled", ctypes.c_int32),
        ("n_energy_bins", ctypes.c_int32),
        ("n_exc", ctypes.c_int32),
        ("mcc_log_grid", ctypes.c_int32),
        ("neutral_layout", ctypes.c_int32),
        ("has_plume", ctypes.c_int32),
        ("ec_gather", ctypes.c_int32),
        ("relativistic", ctypes.c_int32),
        ("fp32_compute", ctypes.c_int32),
        ("fuse_deposit", ctypes.c_int32),
        ("deposit_ecsim_sigma", ctypes.c_int32),
        ("birth_capacity", ctypes.c_int32),
        ("wall_queue_capacity", ctypes.c_int32),
        ("weighted", ctypes.c_int32),
        ("rng_seed", ctypes.c_int32),
        ("step_index", ctypes.c_int32),
        ("shape_order", ctypes.c_int32),
        ("meta_on", ctypes.c_int32),
        ("meta_points", ctypes.c_int32),
        ("spatial_on", ctypes.c_int32),
        ("mi_direct_enabled", ctypes.c_int32),
        ("mi_include_d2", ctypes.c_int32),
        ("mi_include_d3", ctypes.c_int32),
        ("mi_points", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
    ]


if ctypes.sizeof(CSuperParticleParams) != 744:  # pragma: no cover - static ABI guard
    raise AssertionError(f"CSuperParticleParams size {ctypes.sizeof(CSuperParticleParams)} != 744")


@dataclass(frozen=True, slots=True)
class SuperParticleConfig:
    """Validated configuration for the fused electron super-kernel."""

    # Grid geometry
    nr: int
    nz: int
    dr: float
    dz: float
    r_max: float
    z_min: float
    z_max: float
    dt: float

    # Species parameters (defaults: electrons)
    charge: float = -ELEMENTARY_CHARGE_C
    mass: float = ELECTRON_MASS_KG
    weight: float = 1.0
    fixed_point_scale: float = FIXED_POINT_SCALE
    ion_mass_weight: float = 0.0
    ion_thermal: float = 137.0

    # Bohm / local 2D ECDI anomalous transport
    bohm_enabled: bool = False
    alpha_scalar: float = 0.0
    use_local_alpha: bool = False
    bohm_mode: int = 1  # 0 = isotropic, 1 = Rodrigues perpendicular rotation about B

    # MCC null-collision parameters
    mcc_enabled: bool = False
    nu_max: float = 0.0
    n_energy_bins: int = 0
    e_min: float = 0.0
    dlog_e: float = 0.05  # linear energy step [eV] when mcc_log_grid=False, else d(ln E)
    e_max: float = 2000.0
    n_exc: int = 1
    threshold_exc: float = 8.32
    threshold_ion: float = 12.13
    vahedi_b_ev: float = 8.7
    mcc_log_grid: bool = False
    n_neutral_scalar: float = 0.0
    neutral_layout: int = 0  # 0 = scalar, 1 = cell (nr*nz), 2 = nodal bilinear ((nr+1)*(nz+1))

    # Wall / plume geometry & push/deposit modes
    has_plume: bool = False
    z_exit: float = 0.0
    r_outer: float = 0.0
    r_exit: float = 0.0
    ec_gather: int = 0  # 0 = nodal bilinear E, 1 = Lewis EC from phi, 2 = ECsim midpoint
    relativistic: bool = True
    fp32_compute: bool = False
    fuse_deposit: bool = True
    deposit_ecsim_sigma: bool = False
    ecsim_mass_coeff: float = 0.0
    weighted: bool = False
    rng_seed: int = 1
    shape_order: int = 1  # 1 = CIC bilinear, 2 = TSC 2nd-order quadratic B-spline (3x3)

    # Spatial neutral / Xe(6s) metastable channels
    spatial_on: bool = False
    sink_unit: float = float(2**20)
    meta_on: bool = False
    meta_points: int = 0
    meta_step_ev: float = 0.05
    meta_max_ev: float = 2000.0
    meta_threshold: float = 3.815
    meta_energy: float = 8.315

    # Direct multi-species Xe2+/Xe3+ channels
    mi_direct_enabled: bool = False
    mi_include_d2: bool = False
    mi_include_d3: bool = False
    mi_nu_max: float = 0.0
    mi_points: int = 0
    mi_step_ev: float = 0.1
    mi_max_ev: float = 2000.0
    mi_th_d2: float = 33.34
    mi_th_d3: float = 64.39
    mi_ion_thermal: float = 137.0

    def __post_init__(self) -> None:
        if self.nr < 1 or self.nz < 1:
            raise PIC2DValidationError("nr and nz must be >= 1")
        if self.dr <= 0.0 or self.dz <= 0.0 or self.dt <= 0.0:
            raise PIC2DValidationError("dr, dz, and dt must be positive")
        if self.mass <= 0.0 or self.weight <= 0.0:
            raise PIC2DValidationError("mass and weight must be positive")
        if self.bohm_mode not in (0, 1):
            raise PIC2DValidationError("bohm_mode must be 0 (isotropic) or 1 (perpendicular rotation)")
        if self.ec_gather not in (0, 1, 2):
            raise PIC2DValidationError("ec_gather must be 0 (bilinear), 1 (Lewis EC), or 2 (ECsim midpoint)")
        if self.neutral_layout not in (0, 1, 2):
            raise PIC2DValidationError("neutral_layout must be 0 (scalar), 1 (cell), or 2 (nodal)")
        if self.shape_order not in (1, 2):
            raise PIC2DValidationError(f"shape_order must be 1 (CIC) or 2 (TSC), got {self.shape_order}")
        if self.n_exc < 1 or self.n_exc > SUPER_MAX_EXC_LEVELS:
            raise PIC2DValidationError(f"n_exc must be in 1..{SUPER_MAX_EXC_LEVELS}, got {self.n_exc}")

    @property
    def node_count(self) -> int:
        return (self.nr + 1) * (self.nz + 1)

    @property
    def cell_count(self) -> int:
        return self.nr * self.nz

    def to_c_params(
        self,
        *,
        n_particles: int = 0,
        step_index: int = 0,
        slot_index: int = 0,
        birth_capacity: int = 0,
        wall_queue_capacity: int = 0,
        alpha_2d: Any | None = None,
        sigma_tables: Any | None = None,
        exc_thresholds: Any | None = None,
        n_neutral: Any | None = None,
        neutral_scale: Any | None = None,
        plasma_cell: Any | None = None,
        plasma_node: Any | None = None,
        step_counter: Any | None = None,
        weight_mult: Any | None = None,
        slots: Any | None = None,
        meta_density: Any | None = None,
        meta_table: Any | None = None,
        branching_units: Any | None = None,
        sink_iz: Any | None = None,
        sink_exc: Any | None = None,
        sink_miz: Any | None = None,
        sink_msuper: Any | None = None,
        gas_drift_r: Any | None = None,
        gas_drift_t: Any | None = None,
        gas_drift_z: Any | None = None,
        gas_thermal: Any | None = None,
        mi_table: Any | None = None,
        birth_e_count: Any | None = None,
        birth_e_offset: Any | None = None,
        birth_charge_state: Any | None = None,
        birth_e2_vr: Any | None = None,
        birth_e2_vt: Any | None = None,
        birth_e2_vz: Any | None = None,
        birth_e3_vr: Any | None = None,
        birth_e3_vt: Any | None = None,
        birth_e3_vz: Any | None = None,
        birth_origin: Any | None = None,
    ) -> CSuperParticleParams:
        """Pack configuration + device pointers into an 8-byte aligned ``CSuperParticleParams``."""
        q_over_m = self.charge / self.mass
        dt_e_over_m = abs(q_over_m) * self.dt
        mcc_prob = -math.expm1(-self.nu_max * self.dt) if (self.mcc_enabled and self.nu_max > 0.0) else 0.0
        mi_prob = -math.expm1(-self.mi_nu_max * self.dt) if (self.mi_direct_enabled and self.mi_nu_max > 0.0) else 0.0
        charge_sign = -1 if self.charge < 0.0 else 1

        neutral_layout = self.neutral_layout
        if n_neutral is not None and neutral_layout == 0:
            neutral_layout = 1

        meta_active = 1 if (self.meta_on and meta_density is not None and meta_table is not None and self.meta_points >= 2) else 0
        mi_active = 1 if (
            self.mi_direct_enabled
            and mi_table is not None
            and self.mi_points >= 2
            and self.mi_nu_max > 0.0
            and (self.mi_include_d2 or self.mi_include_d3)
        ) else 0

        return CSuperParticleParams(
            alpha_2d_ptr=_ptr_val(alpha_2d),
            sigma_tables=_ptr_val(sigma_tables),
            exc_thresholds_ptr=_ptr_val(exc_thresholds),
            n_neutral_ptr=_ptr_val(n_neutral),
            neutral_scale_ptr=_ptr_val(neutral_scale),
            plasma_cell_ptr=_ptr_val(plasma_cell),
            plasma_node_ptr=_ptr_val(plasma_node),
            step_counter_ptr=_ptr_val(step_counter),
            weight_mult_ptr=_ptr_val(weight_mult),
            slots_ptr=_ptr_val(slots),
            meta_density_ptr=_ptr_val(meta_density),
            meta_table_ptr=_ptr_val(meta_table),
            branching_units_ptr=_ptr_val(branching_units),
            sink_iz_ptr=_ptr_val(sink_iz),
            sink_exc_ptr=_ptr_val(sink_exc),
            sink_miz_ptr=_ptr_val(sink_miz),
            sink_msuper_ptr=_ptr_val(sink_msuper),
            gas_drift_r_ptr=_ptr_val(gas_drift_r),
            gas_drift_t_ptr=_ptr_val(gas_drift_t),
            gas_drift_z_ptr=_ptr_val(gas_drift_z),
            gas_thermal_ptr=_ptr_val(gas_thermal),
            mi_table_ptr=_ptr_val(mi_table),
            birth_e_count_ptr=_ptr_val(birth_e_count),
            birth_e_offset_ptr=_ptr_val(birth_e_offset),
            birth_charge_state_ptr=_ptr_val(birth_charge_state),
            birth_e2_vr_ptr=_ptr_val(birth_e2_vr),
            birth_e2_vt_ptr=_ptr_val(birth_e2_vt),
            birth_e2_vz_ptr=_ptr_val(birth_e2_vz),
            birth_e3_vr_ptr=_ptr_val(birth_e3_vr),
            birth_e3_vt_ptr=_ptr_val(birth_e3_vt),
            birth_e3_vz_ptr=_ptr_val(birth_e3_vz),
            birth_origin_ptr=_ptr_val(birth_origin),
            dr=float(self.dr),
            dz=float(self.dz),
            inv_dr=1.0 / float(self.dr),
            inv_dz=1.0 / float(self.dz),
            r_max=float(self.r_max),
            z_min=float(self.z_min),
            z_max=float(self.z_max),
            dt=float(self.dt),
            charge=float(self.charge),
            mass=float(self.mass),
            q_over_m=float(q_over_m),
            weight=float(self.weight),
            mass_weight=float(self.mass * self.weight),
            fixed_point_scale=float(self.fixed_point_scale),
            charge_sign=int(charge_sign),
            ion_mass_weight=float(self.ion_mass_weight),
            ion_thermal=float(self.ion_thermal),
            alpha_scalar=float(self.alpha_scalar),
            dt_e_over_m=float(dt_e_over_m),
            nu_max=float(self.nu_max),
            mcc_prob=float(mcc_prob),
            e_min=float(self.e_min),
            dlog_e=float(self.dlog_e),
            e_max=float(self.e_max),
            threshold_exc=float(self.threshold_exc),
            threshold_ion=float(self.threshold_ion),
            vahedi_b_ev=float(self.vahedi_b_ev),
            n_neutral_scalar=float(self.n_neutral_scalar),
            z_exit=float(self.z_exit),
            r_outer=float(self.r_outer),
            r_exit=float(self.r_exit),
            ecsim_mass_coeff=float(self.ecsim_mass_coeff),
            meta_step_ev=float(self.meta_step_ev),
            meta_max_ev=float(self.meta_max_ev),
            meta_threshold=float(self.meta_threshold),
            meta_energy=float(self.meta_energy),
            sink_unit=float(self.sink_unit),
            mi_nu_max=float(self.mi_nu_max),
            mi_prob=float(mi_prob),
            mi_step_ev=float(self.mi_step_ev),
            mi_max_ev=float(self.mi_max_ev),
            mi_th_d2=float(self.mi_th_d2),
            mi_th_d3=float(self.mi_th_d3),
            mi_ion_thermal=float(self.mi_ion_thermal),
            nr=int(self.nr),
            nz=int(self.nz),
            node_count=int(self.node_count),
            cell_count=int(self.cell_count),
            n_particles=int(n_particles),
            slot_index=int(slot_index),
            bohm_enabled=1 if self.bohm_enabled else 0,
            use_local_alpha=1 if (self.use_local_alpha and alpha_2d is not None) else 0,
            bohm_mode=int(self.bohm_mode),
            mcc_enabled=1 if self.mcc_enabled else 0,
            n_energy_bins=int(self.n_energy_bins),
            n_exc=max(int(self.n_exc), 1),
            mcc_log_grid=1 if self.mcc_log_grid else 0,
            neutral_layout=int(neutral_layout),
            has_plume=1 if self.has_plume else 0,
            ec_gather=int(self.ec_gather),
            relativistic=1 if self.relativistic else 0,
            fp32_compute=1 if self.fp32_compute else 0,
            fuse_deposit=1 if self.fuse_deposit else 0,
            deposit_ecsim_sigma=1 if self.deposit_ecsim_sigma else 0,
            birth_capacity=int(birth_capacity),
            wall_queue_capacity=int(wall_queue_capacity),
            weighted=1 if (self.weighted and weight_mult is not None) else 0,
            rng_seed=int(self.rng_seed),
            step_index=int(step_index),
            shape_order=int(self.shape_order),
            meta_on=meta_active,
            meta_points=int(self.meta_points),
            spatial_on=1 if self.spatial_on else 0,
            mi_direct_enabled=mi_active,
            mi_include_d2=1 if self.mi_include_d2 else 0,
            mi_include_d3=1 if self.mi_include_d3 else 0,
            mi_points=int(self.mi_points),
            _pad0=0,
        )


@dataclass
class SuperParticleBuffers:
    """Pre-allocated device queues and telemetry buffers for CUDA-graph-safe launches."""

    device: Any
    birth_capacity: int
    wall_queue_capacity: int
    # MCC & direct multi-species birth queue
    birth_count: Any
    birth_e_count: Any
    birth_overflow: Any
    birth_e_offset: Any
    birth_charge_state: Any
    birth_origin: Any
    birth_r: Any
    birth_z: Any
    birth_e_vr: Any
    birth_e_vt: Any
    birth_e_vz: Any
    birth_e2_vr: Any
    birth_e2_vt: Any
    birth_e2_vz: Any
    birth_e3_vr: Any
    birth_e3_vt: Any
    birth_e3_vz: Any
    birth_i_vr: Any
    birth_i_vt: Any
    birth_i_vz: Any
    birth_weight: Any
    # Wall / SEE telemetry queue
    wall_queue_count: Any
    wall_queue_overflow: Any
    wall_queue_pid: Any
    wall_queue_r: Any
    wall_queue_z: Any
    wall_queue_vr: Any
    wall_queue_vt: Any
    wall_queue_vz: Any
    # Stats buffer
    stats: Any

    @classmethod
    def allocate(
        cls,
        device: Any,
        *,
        birth_capacity: int = 4096,
        wall_queue_capacity: int = 4096,
    ) -> SuperParticleBuffers:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        dev = wp.get_device(device)
        bcap = max(int(birth_capacity), 1)
        wcap = max(int(wall_queue_capacity), 1)
        return cls(
            device=dev,
            birth_capacity=int(birth_capacity),
            wall_queue_capacity=int(wall_queue_capacity),
            birth_count=wp.zeros(1, dtype=wp.int32, device=dev),
            birth_e_count=wp.zeros(1, dtype=wp.int32, device=dev),
            birth_overflow=wp.zeros(1, dtype=wp.int32, device=dev),
            birth_e_offset=wp.zeros(bcap, dtype=wp.int32, device=dev),
            birth_charge_state=wp.ones(bcap, dtype=wp.int32, device=dev),
            birth_origin=wp.zeros(bcap, dtype=wp.int32, device=dev),
            birth_r=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_z=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_e_vr=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_e_vt=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_e_vz=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_e2_vr=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_e2_vt=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_e2_vz=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_e3_vr=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_e3_vt=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_e3_vz=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_i_vr=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_i_vt=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_i_vz=wp.zeros(bcap, dtype=wp.float64, device=dev),
            birth_weight=wp.ones(bcap, dtype=wp.float64, device=dev),
            wall_queue_count=wp.zeros(1, dtype=wp.int32, device=dev),
            wall_queue_overflow=wp.zeros(1, dtype=wp.int32, device=dev),
            wall_queue_pid=wp.zeros(wcap, dtype=wp.int32, device=dev),
            wall_queue_r=wp.zeros(wcap, dtype=wp.float64, device=dev),
            wall_queue_z=wp.zeros(wcap, dtype=wp.float64, device=dev),
            wall_queue_vr=wp.zeros(wcap, dtype=wp.float64, device=dev),
            wall_queue_vt=wp.zeros(wcap, dtype=wp.float64, device=dev),
            wall_queue_vz=wp.zeros(wcap, dtype=wp.float64, device=dev),
            stats=wp.zeros(SUPER_STAT_COUNT, dtype=wp.float64, device=dev),
        )

    def zero_step_queues(self, *, zero_stats: bool = True) -> None:
        """Reset per-step atomic counters (graph-capturable, zero host sync)."""
        self.birth_count.zero_()
        self.birth_e_count.zero_()
        self.birth_overflow.zero_()
        self.wall_queue_count.zero_()
        self.wall_queue_overflow.zero_()
        if zero_stats:
            self.stats.zero_()


def _compile_super_with_nvrtc(src_bytes: bytes, arch: int) -> bytes | None:
    nvrtc = _load_nvrtc()
    if nvrtc is None:
        return None
    last_log = ""
    arch_candidates: list[tuple[bool, int]] = [(True, arch), (False, arch)]
    if arch > 90:
        arch_candidates.append((False, 90))
    if arch != 80:
        arch_candidates.append((False, 80))
    for is_cubin, target_arch in arch_candidates:
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog),
            ctypes.c_char_p(src_bytes),
            b"super_particle_kernel.cu",
            ctypes.c_int(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
        )
        if rc != 0:
            return None
        try:
            arch_flag = f"--gpu-architecture={'sm' if is_cubin else 'compute'}_{target_arch}".encode("ascii")
            opts = (ctypes.c_char_p * 1)(arch_flag)
            rc = nvrtc.nvrtcCompileProgram(prog, ctypes.c_int(1), opts)
            if rc == 0:
                if is_cubin and hasattr(nvrtc, "nvrtcGetCUBINSize"):
                    cubin_size = ctypes.c_size_t(0)
                    if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_size)) == 0 and cubin_size.value > 0:
                        buf = ctypes.create_string_buffer(cubin_size.value)
                        if nvrtc.nvrtcGetCUBIN(prog, buf) == 0:
                            return buf.raw
                else:
                    ptx_size = ctypes.c_size_t(0)
                    if nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size)) == 0 and ptx_size.value > 0:
                        buf = ctypes.create_string_buffer(ptx_size.value)
                        if nvrtc.nvrtcGetPTX(prog, buf) == 0:
                            return buf.raw
            else:
                log_size = ctypes.c_size_t(0)
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
                log_buf = ctypes.create_string_buffer(max(log_size.value, 1))
                nvrtc.nvrtcGetProgramLog(prog, log_buf)
                last_log = log_buf.value.decode("utf-8", errors="replace")
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    raise PIC2DDeviceError(f"NVRTC compilation of super_particle_kernel.cu failed:\n{last_log}")


def super_particle_available() -> bool:
    """Return True when Warp CUDA, NVRTC (or nvcc), and CUDA Driver API are available."""
    return smem_deposit_available()


def get_cuda_super_particle_kernels(device: Any = "cuda:0") -> CudaSuperParticleKernels | None:
    """Return cached compiled ``CudaSuperParticleKernels`` for ``device``, or None if unavailable."""
    if wp is None or not super_particle_available():
        return None
    wp.init()
    dev = wp.get_device(device) if isinstance(device, str) else device
    if not getattr(dev, "is_cuda", False):
        return None
    ordinal = int(dev.ordinal)
    if ordinal not in _INSTANCE_CACHE:
        try:
            _INSTANCE_CACHE[ordinal] = CudaSuperParticleKernels(dev)
        except Exception:
            _INSTANCE_CACHE[ordinal] = None
    return _INSTANCE_CACHE[ordinal]


class CudaSuperParticleKernels:
    """Compiled native ``.cu`` fused particle super-kernel driver."""

    def __init__(self, device: Any = "cuda:0") -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        wp.init()
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise PIC2DDeviceError("CudaSuperParticleKernels requires a CUDA device")
        drv = _load_cuda_driver()
        if drv is None:
            raise PIC2DDeviceError("CUDA Driver API library could not be loaded")
        self._drv = drv

        # Ensure Warp's CUDA context is active on this device
        with wp.ScopedDevice(self.device):
            _ = wp.zeros(1, dtype=wp.int32, device=self.device)
            wp.synchronize_device(self.device)

        arch = int(self.device.arch)
        bin_bytes = self._compile(_find_nvcc(), arch)

        self._module = ctypes.c_void_p()
        with wp.ScopedDevice(self.device):
            _cu_check(
                drv.cuModuleLoadData(ctypes.byref(self._module), ctypes.c_char_p(bin_bytes)),
                "cuModuleLoadData(super_particle_kernel)",
            )
            self._fn_step = ctypes.c_void_p()
            self._fn_step_smem = ctypes.c_void_p()
            self._fn_step_fp32_soa = ctypes.c_void_p()
            self._fn_step_smem_fp32_soa = ctypes.c_void_p()
            self._fn_step_tsc = ctypes.c_void_p()
            self._fn_step_tsc_smem = ctypes.c_void_p()
            self._fn_step_tsc_fp32_soa = ctypes.c_void_p()
            self._fn_step_tsc_smem_fp32_soa = ctypes.c_void_p()
            self._fn_commit_births = ctypes.c_void_p()
            self._fn_commit_births_fp32_e = ctypes.c_void_p()
            self._fn_advance_slots = ctypes.c_void_p()

            for attr_name, symbol in (
                ("_fn_step", b"super_electron_step_kernel"),
                ("_fn_step_smem", b"super_electron_step_smem_kernel"),
                ("_fn_step_fp32_soa", b"super_electron_step_fp32_soa_kernel"),
                ("_fn_step_smem_fp32_soa", b"super_electron_step_smem_fp32_soa_kernel"),
                ("_fn_step_tsc", b"super_electron_step_tsc_kernel"),
                ("_fn_step_tsc_smem", b"super_electron_step_tsc_smem_kernel"),
                ("_fn_step_tsc_fp32_soa", b"super_electron_step_tsc_fp32_soa_kernel"),
                ("_fn_step_tsc_smem_fp32_soa", b"super_electron_step_tsc_smem_fp32_soa_kernel"),
                ("_fn_commit_births", b"super_commit_births_kernel"),
                ("_fn_commit_births_fp32_e", b"super_commit_births_fp32_e_kernel"),
                ("_fn_advance_slots", b"super_advance_slots_kernel"),
            ):
                _cu_check(
                    drv.cuModuleGetFunction(
                        ctypes.byref(getattr(self, attr_name)),
                        self._module,
                        symbol,
                    ),
                    f"cuModuleGetFunction({symbol.decode('ascii')})",
                )

            cu_dev = ctypes.c_int(self.device.ordinal)
            max_optin = ctypes.c_int(0)
            sm_count = ctypes.c_int(1)
            drv.cuDeviceGetAttribute(
                ctypes.byref(max_optin), CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, cu_dev
            )
            drv.cuDeviceGetAttribute(
                ctypes.byref(sm_count), CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cu_dev
            )
            self.max_optin_smem_bytes = int(max_optin.value) if max_optin.value > 0 else 49152
            self.sm_count = max(int(sm_count.value), 1)
            for fn_smem in (
                self._fn_step_smem,
                self._fn_step_tsc_smem,
                self._fn_step_smem_fp32_soa,
                self._fn_step_tsc_smem_fp32_soa,
            ):
                drv.cuFuncSetAttribute(
                    fn_smem,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    ctypes.c_int(self.max_optin_smem_bytes),
                )
        self.arch = arch

    @staticmethod
    def _compile(nvcc: str | None, arch: int) -> bytes:
        src = CU_SUPER_SRC_PATH.read_bytes()
        digest = hashlib.sha256(src).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "opencft_cuda_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path = cache_dir / f"super_particle_kernel_sm{arch}_{digest}.cubin"
        if bin_path.exists():
            return bin_path.read_bytes()

        compiled = _compile_super_with_nvrtc(src, arch)
        if compiled is not None:
            bin_path.write_bytes(compiled)
            return compiled

        if nvcc is None:
            raise PIC2DDeviceError("Neither NVRTC nor nvcc could compile super_particle_kernel.cu")

        last_err = ""
        for target_arch in (arch, min(arch, 90), 80):
            cmd = [
                nvcc,
                "--ptx",
                "-O3",
                f"-arch=compute_{target_arch}",
                "-o",
                str(bin_path),
                str(CU_SUPER_SRC_PATH),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and bin_path.exists():
                return bin_path.read_bytes()
            last_err = (res.stdout + "\n" + res.stderr).strip()
        raise PIC2DDeviceError(f"nvcc PTX compilation failed:\n{last_err}")

    def _stream(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(wp.get_stream(self.device).cuda_stream))

    def launch_electron_step(
        self,
        config: SuperParticleConfig,
        *,
        r: Any,
        z: Any,
        vr: Any,
        vt: Any,
        vz: Any,
        alive: Any,
        e_r: Any,
        e_z: Any,
        b_r: Any,
        b_z: Any,
        dim: int,
        phi: Any | None = None,
        tsc_fold_map: Any | None = None,
        slots: Any | None = None,
        slot_index: int = 0,
        step_index: int = 0,
        step_counter: Any | None = None,
        weight_mult: Any | None = None,
        plasma_cell: Any | None = None,
        plasma_node: Any | None = None,
        alpha_2d: Any | None = None,
        sigma_tables: Any | None = None,
        exc_thresholds: Any | None = None,
        n_neutral: Any | None = None,
        neutral_scale: Any | None = None,
        meta_density: Any | None = None,
        meta_table: Any | None = None,
        branching_units: Any | None = None,
        sink_iz: Any | None = None,
        sink_exc: Any | None = None,
        sink_miz: Any | None = None,
        sink_msuper: Any | None = None,
        gas_drift_r: Any | None = None,
        gas_drift_t: Any | None = None,
        gas_drift_z: Any | None = None,
        gas_thermal: Any | None = None,
        mi_table: Any | None = None,
        next_charge_acc: Any | None = None,
        rho_e: Any | None = None,
        sigma_e: Any | None = None,
        wall_acc: Any | None = None,
        wall_hit_flags: Any | None = None,
        buffers: SuperParticleBuffers | None = None,
        stats: Any | None = None,
        prefer_smem_tile: bool = False,
        block_size: int = 256,
    ) -> str:
        """Launch the fused electron super-kernel on Warp's active CUDA stream.

        Fully CUDA-graph-capturable inside ``wp.ScopedCapture`` (zero device
        allocations, zero host synchronization).

        Returns the dispatched kernel variant name:
        ``"fp32_soa"``, ``"fp64_smem_tile"``, or ``"fp64_warp_agg"``.
        """
        if dim <= 0:
            return "noop"

        is_fp32_soa = getattr(r, "dtype", None) == wp.float32
        bcap = buffers.birth_capacity if buffers is not None else 0
        wcap = buffers.wall_queue_capacity if buffers is not None else 0
        stats_arr = stats if stats is not None else (buffers.stats if buffers is not None else None)

        c_params = config.to_c_params(
            n_particles=int(dim),
            step_index=int(step_index),
            slot_index=int(slot_index),
            birth_capacity=bcap,
            wall_queue_capacity=wcap,
            alpha_2d=alpha_2d,
            sigma_tables=sigma_tables,
            exc_thresholds=exc_thresholds,
            n_neutral=n_neutral,
            neutral_scale=neutral_scale,
            plasma_cell=plasma_cell,
            plasma_node=plasma_node,
            step_counter=step_counter,
            weight_mult=weight_mult,
            slots=slots,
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
            birth_e_count=buffers.birth_e_count if buffers is not None else None,
            birth_e_offset=buffers.birth_e_offset if buffers is not None else None,
            birth_charge_state=buffers.birth_charge_state if buffers is not None else None,
            birth_e2_vr=buffers.birth_e2_vr if buffers is not None else None,
            birth_e2_vt=buffers.birth_e2_vt if buffers is not None else None,
            birth_e2_vz=buffers.birth_e2_vz if buffers is not None else None,
            birth_e3_vr=buffers.birth_e3_vr if buffers is not None else None,
            birth_e3_vt=buffers.birth_e3_vt if buffers is not None else None,
            birth_e3_vz=buffers.birth_e3_vz if buffers is not None else None,
            birth_origin=buffers.birth_origin if buffers is not None else None,
        )
        if is_fp32_soa:
            c_params.fp32_compute = 1

        # Hold ctypes values alive across cuLaunchKernel
        c_r = _c_ptr(r)
        c_z = _c_ptr(z)
        c_vr = _c_ptr(vr)
        c_vt = _c_ptr(vt)
        c_vz = _c_ptr(vz)
        c_alive = _c_ptr(alive)
        c_er = _c_ptr(e_r)
        c_ez = _c_ptr(e_z)
        c_br = _c_ptr(b_r)
        c_bz = _c_ptr(b_z)
        c_phi = _c_ptr(phi)
        c_next_acc = _c_ptr(next_charge_acc)
        c_rho_e = _c_ptr(rho_e)
        c_sigma_e = _c_ptr(sigma_e)
        c_wall_acc = _c_ptr(wall_acc)
        c_wall_hit = _c_ptr(wall_hit_flags)

        c_wq_cnt = _c_ptr(buffers.wall_queue_count if buffers is not None else None)
        c_wq_ovf = _c_ptr(buffers.wall_queue_overflow if buffers is not None else None)
        c_wq_pid = _c_ptr(buffers.wall_queue_pid if buffers is not None else None)
        c_wq_r = _c_ptr(buffers.wall_queue_r if buffers is not None else None)
        c_wq_z = _c_ptr(buffers.wall_queue_z if buffers is not None else None)
        c_wq_vr = _c_ptr(buffers.wall_queue_vr if buffers is not None else None)
        c_wq_vt = _c_ptr(buffers.wall_queue_vt if buffers is not None else None)
        c_wq_vz = _c_ptr(buffers.wall_queue_vz if buffers is not None else None)

        c_b_cnt = _c_ptr(buffers.birth_count if buffers is not None else None)
        c_b_ovf = _c_ptr(buffers.birth_overflow if buffers is not None else None)
        c_b_r = _c_ptr(buffers.birth_r if buffers is not None else None)
        c_b_z = _c_ptr(buffers.birth_z if buffers is not None else None)
        c_b_evr = _c_ptr(buffers.birth_e_vr if buffers is not None else None)
        c_b_evt = _c_ptr(buffers.birth_e_vt if buffers is not None else None)
        c_b_evz = _c_ptr(buffers.birth_e_vz if buffers is not None else None)
        c_b_ivr = _c_ptr(buffers.birth_i_vr if buffers is not None else None)
        c_b_ivt = _c_ptr(buffers.birth_i_vt if buffers is not None else None)
        c_b_ivz = _c_ptr(buffers.birth_i_vz if buffers is not None else None)
        c_b_w = _c_ptr(buffers.birth_weight if buffers is not None else None)
        c_stats = _c_ptr(stats_arr)
        c_fold_map = _c_ptr(tsc_fold_map)

        args = (ctypes.c_void_p * 38)(
            ctypes.addressof(c_params),
            ctypes.addressof(c_r),
            ctypes.addressof(c_z),
            ctypes.addressof(c_vr),
            ctypes.addressof(c_vt),
            ctypes.addressof(c_vz),
            ctypes.addressof(c_alive),
            ctypes.addressof(c_er),
            ctypes.addressof(c_ez),
            ctypes.addressof(c_br),
            ctypes.addressof(c_bz),
            ctypes.addressof(c_phi),
            ctypes.addressof(c_next_acc),
            ctypes.addressof(c_rho_e),
            ctypes.addressof(c_sigma_e),
            ctypes.addressof(c_wall_acc),
            ctypes.addressof(c_wall_hit),
            ctypes.addressof(c_wq_cnt),
            ctypes.addressof(c_wq_ovf),
            ctypes.addressof(c_wq_pid),
            ctypes.addressof(c_wq_r),
            ctypes.addressof(c_wq_z),
            ctypes.addressof(c_wq_vr),
            ctypes.addressof(c_wq_vt),
            ctypes.addressof(c_wq_vz),
            ctypes.addressof(c_b_cnt),
            ctypes.addressof(c_b_ovf),
            ctypes.addressof(c_b_r),
            ctypes.addressof(c_b_z),
            ctypes.addressof(c_b_evr),
            ctypes.addressof(c_b_evt),
            ctypes.addressof(c_b_evz),
            ctypes.addressof(c_b_ivr),
            ctypes.addressof(c_b_ivt),
            ctypes.addressof(c_b_ivz),
            ctypes.addressof(c_b_w),
            ctypes.addressof(c_stats),
            ctypes.addressof(c_fold_map),
        )

        block = max(32, ((int(block_size) + 31) // 32) * 32)
        stream = self._stream()
        is_tsc = int(config.shape_order) == 2

        smem_bytes = config.node_count * 8
        use_smem = (
            prefer_smem_tile
            and config.fuse_deposit
            and next_charge_acc is not None
            and smem_bytes <= self.max_optin_smem_bytes
        )

        if is_fp32_soa:
            if use_smem:
                grid_x = min(max(self.sm_count, 1), max((int(dim) + block - 1) // block, 1))
                fn_fp32_smem = self._fn_step_tsc_smem_fp32_soa if is_tsc else self._fn_step_smem_fp32_soa
                _cu_check(
                    self._drv.cuLaunchKernel(
                        fn_fp32_smem,
                        ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                        ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                        ctypes.c_uint(smem_bytes),
                        stream,
                        args,
                        ctypes.c_void_p(0),
                    ),
                    "cuLaunchKernel(super_electron_step_tsc_smem_fp32_soa)" if is_tsc else "cuLaunchKernel(super_electron_step_smem_fp32_soa)",
                )
                return "fp32_soa_smem_tile_tsc" if is_tsc else "fp32_soa_smem_tile"

            grid_x = max((int(dim) + block - 1) // block, 1)
            fn_fp32 = self._fn_step_tsc_fp32_soa if is_tsc else self._fn_step_fp32_soa
            _cu_check(
                self._drv.cuLaunchKernel(
                    fn_fp32,
                    ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                    ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                    ctypes.c_uint(0),
                    stream,
                    args,
                    ctypes.c_void_p(0),
                ),
                "cuLaunchKernel(super_electron_step_tsc_fp32_soa)" if is_tsc else "cuLaunchKernel(super_electron_step_fp32_soa)",
            )
            return "fp32_soa_tsc" if is_tsc else "fp32_soa"

        if use_smem:
            grid_x = min(max(self.sm_count * 2, 1), max((int(dim) + block - 1) // block, 1))
            fn_smem = self._fn_step_tsc_smem if is_tsc else self._fn_step_smem
            _cu_check(
                self._drv.cuLaunchKernel(
                    fn_smem,
                    ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                    ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                    ctypes.c_uint(smem_bytes),
                    stream,
                    args,
                    ctypes.c_void_p(0),
                ),
                "cuLaunchKernel(super_electron_step_tsc_smem)" if is_tsc else "cuLaunchKernel(super_electron_step_smem)",
            )
            return "fp64_smem_tile_tsc" if is_tsc else "fp64_smem_tile"

        grid_x = max((int(dim) + block - 1) // block, 1)
        fn_warp = self._fn_step_tsc if is_tsc else self._fn_step
        _cu_check(
            self._drv.cuLaunchKernel(
                fn_warp,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                stream,
                args,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(super_electron_step_tsc)" if is_tsc else "cuLaunchKernel(super_electron_step)",
        )
        return "fp64_warp_agg_tsc" if is_tsc else "fp64_warp_agg"

    def launch_commit_births(
        self,
        buffers: SuperParticleBuffers,
        *,
        slots: Any,
        e_capacity: int,
        i_capacity: int,
        e_r: Any,
        e_z: Any,
        e_vr: Any,
        e_vt: Any,
        e_vz: Any,
        e_alive: Any,
        i_r: Any,
        i_z: Any,
        i_vr: Any,
        i_vt: Any,
        i_vz: Any,
        i_alive: Any,
        e_weight: Any | None = None,
        i_weight: Any | None = None,
        e_charge: Any | None = None,
        i_charge: Any | None = None,
        species_overflow: Any | None = None,
        advance_slots: bool = True,
    ) -> None:
        """Append queued MCC + direct multi-species births into electron & ion SoA arrays on device (graph-capturable)."""
        bcap = int(buffers.birth_capacity)
        if bcap <= 0:
            return
        c_bcnt = _c_ptr(buffers.birth_count)
        c_becnt = _c_ptr(buffers.birth_e_count)
        c_bcap = ctypes.c_int32(bcap)
        c_slots = _c_ptr(slots)
        c_ecap = ctypes.c_int32(int(e_capacity))
        c_icap = ctypes.c_int32(int(i_capacity))
        c_br = _c_ptr(buffers.birth_r)
        c_bz = _c_ptr(buffers.birth_z)
        c_bevr = _c_ptr(buffers.birth_e_vr)
        c_bevt = _c_ptr(buffers.birth_e_vt)
        c_bevz = _c_ptr(buffers.birth_e_vz)
        c_bivr = _c_ptr(buffers.birth_i_vr)
        c_bivt = _c_ptr(buffers.birth_i_vt)
        c_bivz = _c_ptr(buffers.birth_i_vz)
        c_bw = _c_ptr(buffers.birth_weight)
        c_beoff = _c_ptr(buffers.birth_e_offset)
        c_bq = _c_ptr(buffers.birth_charge_state)
        c_be2vr = _c_ptr(buffers.birth_e2_vr)
        c_be2vt = _c_ptr(buffers.birth_e2_vt)
        c_be2vz = _c_ptr(buffers.birth_e2_vz)
        c_be3vr = _c_ptr(buffers.birth_e3_vr)
        c_be3vt = _c_ptr(buffers.birth_e3_vt)
        c_be3vz = _c_ptr(buffers.birth_e3_vz)
        c_er = _c_ptr(e_r)
        c_ez = _c_ptr(e_z)
        c_evr = _c_ptr(e_vr)
        c_evt = _c_ptr(e_vt)
        c_evz = _c_ptr(e_vz)
        c_ea = _c_ptr(e_alive)
        c_ew = _c_ptr(e_weight)
        c_eq = _c_ptr(e_charge)
        c_ir = _c_ptr(i_r)
        c_iz = _c_ptr(i_z)
        c_ivr = _c_ptr(i_vr)
        c_ivt = _c_ptr(i_vt)
        c_ivz = _c_ptr(i_vz)
        c_ia = _c_ptr(i_alive)
        c_iw = _c_ptr(i_weight)
        c_iq = _c_ptr(i_charge)
        c_sovf = _c_ptr(species_overflow)

        args = (ctypes.c_void_p * 39)(
            ctypes.addressof(c_bcnt),
            ctypes.addressof(c_bcap),
            ctypes.addressof(c_slots),
            ctypes.addressof(c_ecap),
            ctypes.addressof(c_icap),
            ctypes.addressof(c_br),
            ctypes.addressof(c_bz),
            ctypes.addressof(c_bevr),
            ctypes.addressof(c_bevt),
            ctypes.addressof(c_bevz),
            ctypes.addressof(c_bivr),
            ctypes.addressof(c_bivt),
            ctypes.addressof(c_bivz),
            ctypes.addressof(c_bw),
            ctypes.addressof(c_beoff),
            ctypes.addressof(c_bq),
            ctypes.addressof(c_be2vr),
            ctypes.addressof(c_be2vt),
            ctypes.addressof(c_be2vz),
            ctypes.addressof(c_be3vr),
            ctypes.addressof(c_be3vt),
            ctypes.addressof(c_be3vz),
            ctypes.addressof(c_er),
            ctypes.addressof(c_ez),
            ctypes.addressof(c_evr),
            ctypes.addressof(c_evt),
            ctypes.addressof(c_evz),
            ctypes.addressof(c_ea),
            ctypes.addressof(c_ew),
            ctypes.addressof(c_eq),
            ctypes.addressof(c_ir),
            ctypes.addressof(c_iz),
            ctypes.addressof(c_ivr),
            ctypes.addressof(c_ivt),
            ctypes.addressof(c_ivz),
            ctypes.addressof(c_ia),
            ctypes.addressof(c_iw),
            ctypes.addressof(c_iq),
            ctypes.addressof(c_sovf),
        )
        block = 128
        grid_x = max((bcap + block - 1) // block, 1)
        stream = self._stream()
        is_fp32_e = getattr(e_r, "dtype", None) == wp.float32
        fn_commit = self._fn_commit_births_fp32_e if is_fp32_e else self._fn_commit_births
        _cu_check(
            self._drv.cuLaunchKernel(
                fn_commit,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                stream,
                args,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(super_commit_births_fp32_e)" if is_fp32_e else "cuLaunchKernel(super_commit_births)",
        )
        if advance_slots:
            adv_args = (ctypes.c_void_p * 6)(
                ctypes.addressof(c_bcnt),
                ctypes.addressof(c_becnt),
                ctypes.addressof(c_bcap),
                ctypes.addressof(c_slots),
                ctypes.addressof(c_ecap),
                ctypes.addressof(c_icap),
            )
            _cu_check(
                self._drv.cuLaunchKernel(
                    self._fn_advance_slots,
                    ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
                    ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
                    ctypes.c_uint(0),
                    stream,
                    adv_args,
                    ctypes.c_void_p(0),
                ),
                "cuLaunchKernel(super_advance_slots)",
            )

    def build_config_from_warp_backend(
        self,
        backend: Any,
        *,
        fp32_compute: bool = False,
        fuse_deposit: bool = True,
        deposit_ecsim_sigma: bool = False,
    ) -> SuperParticleConfig:
        """Construct a ``SuperParticleConfig`` directly from a ``WarpBackend`` instance.

        Integration contract: allows ``WarpBackend`` to opt into the fused
        super-kernel without duplicating physics/grid parameters.
        """
        cfg = backend.config
        grid = cfg.grid
        nr, nz = grid.cell_shape
        anomalous = cfg.anomalous
        ecdi = getattr(backend, "_local_ecdi", None)
        bohm_enabled = bool((anomalous is not None and anomalous.alpha > 0.0) or ecdi is not None)
        alpha_scalar = float(anomalous.alpha) if anomalous is not None else 0.0
        bohm_mode = (1 if anomalous.rotation else 0) if anomalous is not None else 1

        mcc = getattr(backend, "mcc", None)
        mcc_enabled = mcc is not None
        if mcc_enabled:
            table = mcc.table
            nu_max = float(mcc.nu_max)
            n_energy_bins = int(table.point_count)
            dlog_e = float(table.energy_step_ev)
            e_max = float(table.energy_max_ev)
            n_exc = int(table.excitation_count)
            threshold_exc = float(table.excitation_thresholds_ev[0])
            threshold_ion = float(table.thresholds_ev[table.ionization_row])
            n_neutral_scalar = float(mcc.config.neutral_density_per_m3)
            ion_thermal = float(getattr(backend, "ion_thermal", 137.0))
        else:
            nu_max = 0.0
            n_energy_bins = 0
            dlog_e = 0.05
            e_max = 2000.0
            n_exc = 1
            threshold_exc = 8.32
            threshold_ion = 12.13
            n_neutral_scalar = 0.0
            ion_thermal = 137.0

        has_plume = bool(getattr(backend, "_has_plume", False))
        ec_gather = int(getattr(backend, "_ec_gather", 0))
        weighted = bool(getattr(backend, "_weighted", False))

        r_max = float(grid.r_m[-1])
        z_min = float(grid.z_m[0])
        z_max = float(grid.z_m[-1])
        return SuperParticleConfig(
            nr=nr,
            nz=nz,
            dr=float(grid.dr_m),
            dz=float(grid.dz_m),
            r_max=r_max,
            z_min=z_min,
            z_max=z_max,
            dt=float(cfg.dt_s),
            charge=-ELEMENTARY_CHARGE_C,
            mass=ELECTRON_MASS_KG,
            weight=float(cfg.macro_weight),
            fixed_point_scale=FIXED_POINT_SCALE,
            ion_mass_weight=float(cfg.ion_species.mass_kg * cfg.macro_weight) if hasattr(cfg, "ion_species") else 0.0,
            ion_thermal=ion_thermal,
            bohm_enabled=bohm_enabled,
            alpha_scalar=alpha_scalar,
            use_local_alpha=ecdi is not None,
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
            mcc_log_grid=False,
            n_neutral_scalar=n_neutral_scalar,
            neutral_layout=1 if getattr(backend, "_spatial_neutrals", None) is not None else 0,
            has_plume=has_plume,
            z_exit=float(getattr(backend, "_z_exit", 0.0)),
            r_outer=float(getattr(backend, "_r_outer", r_max)),
            r_exit=float(getattr(backend, "_r_exit", r_max)),
            ec_gather=ec_gather,
            relativistic=True,
            fp32_compute=fp32_compute,
            fuse_deposit=fuse_deposit,
            deposit_ecsim_sigma=deposit_ecsim_sigma,
            weighted=weighted,
            rng_seed=int(cfg.seed),
            shape_order=int(getattr(backend, "shape_order", 1)),
        )

    def step_warp_backend_electrons(
        self,
        backend: Any,
        buffers: SuperParticleBuffers,
        *,
        config: SuperParticleConfig | None = None,
        step_index: int = 0,
        next_charge_acc: Any | None = None,
        prefer_smem_tile: bool = True,
    ) -> str:
        """One-line integration helper allowing ``WarpBackend`` to run the fused electron step."""
        sp_cfg = config if config is not None else self.build_config_from_warp_backend(backend)
        e = backend.electrons
        ecdi = getattr(backend, "_local_ecdi", None)
        alpha_2d = ecdi.d_alpha_node if ecdi is not None else None
        sigma_tables = getattr(backend, "d_sigma_table", None)
        exc_thresholds = getattr(backend, "d_exc_thresholds", None)
        n_neutral = getattr(backend, "d_neutral_density_cell", None)
        wall_acc = getattr(backend, "wall_acc", None)
        wall_hit = getattr(backend, "wall_hit", None)
        step_counter = getattr(backend, "step_counter", None)

        return self.launch_electron_step(
            sp_cfg,
            r=e.r,
            z=e.z,
            vr=e.vr,
            vt=e.vt,
            vz=e.vz,
            alive=e.alive_flags,
            e_r=backend.e_r,
            e_z=backend.e_z,
            b_r=backend.b_r,
            b_z=backend.b_z,
            phi=getattr(backend, "phi", None),
            tsc_fold_map=getattr(backend, "tsc_fold_map", None) if sp_cfg.shape_order == 2 else None,
            dim=int(e.bound),
            slots=backend.slots,
            slot_index=0,
            step_index=step_index,
            step_counter=step_counter,
            weight_mult=e.weight_mult,
            plasma_cell=backend.plasma_cell,
            plasma_node=backend.plasma_node,
            alpha_2d=alpha_2d,
            sigma_tables=sigma_tables,
            exc_thresholds=exc_thresholds,
            n_neutral=n_neutral,
            next_charge_acc=next_charge_acc if next_charge_acc is not None else getattr(backend, "e_acc", None),
            wall_acc=wall_acc,
            wall_hit_flags=wall_hit,
            buffers=buffers,
            prefer_smem_tile=prefer_smem_tile,
        )


__all__ = [
    "CSuperParticleParams",
    "CU_SUPER_SRC_PATH",
    "CudaSuperParticleKernels",
    "SUPER_MAX_EXC_LEVELS",
    "SUPER_STAT_ANODE_COUNT",
    "SUPER_STAT_ANODE_ENERGY",
    "SUPER_STAT_BIRTH_OVERFLOW",
    "SUPER_STAT_BOHM_HITS",
    "SUPER_STAT_COUNT",
    "SUPER_STAT_EXC_LEVELS",
    "SUPER_STAT_EXIT_COUNT",
    "SUPER_STAT_EXIT_ENERGY",
    "SUPER_STAT_INVALID",
    "SUPER_STAT_ION_PLUME",
    "SUPER_STAT_MAX_SPEED2",
    "SUPER_STAT_MCC_CANDIDATES",
    "SUPER_STAT_MCC_ELASTIC",
    "SUPER_STAT_MCC_EXCITATION",
    "SUPER_STAT_MCC_INELASTIC_J",
    "SUPER_STAT_MCC_IONIZATION",
    "SUPER_STAT_MCC_NULL",
    "SUPER_STAT_META_STEPWISE",
    "SUPER_STAT_META_SUPERELASTIC",
    "SUPER_STAT_MI_DIRECT_XE2",
    "SUPER_STAT_MI_DIRECT_XE3",
    "SUPER_STAT_MI_E_BORN",
    "SUPER_STAT_MI_I_BORN",
    "SUPER_STAT_MI_INELASTIC_EV",
    "SUPER_STAT_MI_PZ_COLL",
    "SUPER_STAT_PZ_COLLISIONS",
    "SUPER_STAT_PZ_IMPULSE",
    "SUPER_STAT_SURVIVING",
    "SUPER_STAT_WALL_COUNT",
    "SUPER_STAT_WALL_ENERGY",
    "SUPER_STAT_WALL_OVERFLOW",
    "SUPER_STAT_WORK",
    "SuperParticleBuffers",
    "SuperParticleConfig",
    "get_cuda_super_particle_kernels",
    "super_particle_available",
]
