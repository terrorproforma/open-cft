"""Native CUDA C++ (``.cu``) 2D DSMC cell-binning & Bird NTC VHS collision accelerator.

Compiles :file:`cuda/dsmc_kernels.cu` via NVRTC (with ``nvcc`` fallback and disk
caching) and launches directly on NVIDIA Warp's active CUDA stream so every stage
captures natively inside ``wp.ScopedCapture`` CUDA graphs:

1. Warp-aggregated 2D cell counting (``__match_any_sync`` leader atomics)
2. Work-efficient Blelloch exclusive prefix sum over cells (zero temporary allocations)
3. Coalesced permutation scatter using cached ``(cell, local_rank)``
4. Per-cell shared-memory Bird (1994) NTC Variable Hard Sphere (VHS) elastic
   neutral-neutral collisions with exact weighted center-of-mass momentum and
   kinetic energy conservation and deterministic Philox4x32-10 RNG
5. Cylindrical free-flight + Open-CFT cosine-law diffuse / specular thermal wall
   reflection at ``T_wall``

Also provides :func:`dsmc_vhs_ntc_cpu` as a clean NumPy CPU reference matching the
exact Open-CFT VHS Xe-Xe parameters from :class:`SpatialNeutralConfig`.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from math import cos, floor, gamma, isfinite, pi, sin, sqrt
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import numpy as np

from .cuda_smem_deposit import (
    _compile_with_nvrtc,
    _cu_check,
    _find_nvcc,
    _load_cuda_driver,
    smem_deposit_available,
)
from .models import PIC2DDeviceError, PIC2DValidationError
from .neutrals import BOLTZMANN_J_PER_K, XENON_MASS_KG

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

CU_DSMC_SRC_PATH = Path(__file__).resolve().parent / "cuda" / "dsmc_kernels.cu"
_DSMC_INSTANCE_CACHE: dict[int, CudaDSMCKernels | None] = {}
_SCAN_BLOCK_ELEMS = 1024


@dataclass(frozen=True, slots=True)
class VHSGasParams:
    """Variable Hard Sphere (VHS) parameters (defaults: Open-CFT Xenon)."""

    mass_kg: float = XENON_MASS_KG
    d_ref_m: float = 5.74e-10
    t_ref_k: float = 273.0
    omega: float = 0.85

    def __post_init__(self) -> None:
        if not isfinite(self.mass_kg) or self.mass_kg <= 0.0:
            raise PIC2DValidationError("mass_kg must be finite and positive")
        if not isfinite(self.d_ref_m) or self.d_ref_m <= 0.0:
            raise PIC2DValidationError("d_ref_m must be finite and positive")
        if not isfinite(self.t_ref_k) or self.t_ref_k <= 0.0:
            raise PIC2DValidationError("t_ref_k must be finite and positive")
        if not isfinite(self.omega) or not (0.5 <= self.omega <= 1.0):
            raise PIC2DValidationError("omega must lie in [0.5, 1.0]")

    @property
    def c_vhs(self) -> float:
        """Coefficient ``C_vhs`` such that ``sigma(c_r) * c_r = C_vhs * c_r**(2*(1 - omega))``."""

        alpha = self.omega - 0.5
        sigma_ref = pi * self.d_ref_m * self.d_ref_m
        c_ref_sq = 4.0 * BOLTZMANN_J_PER_K * self.t_ref_k / self.mass_kg
        return float((sigma_ref / gamma(2.5 - self.omega)) * (c_ref_sq**alpha))

    @property
    def vhs_exp(self) -> float:
        """Relative-speed exponent ``2 * (1 - omega)``."""

        return float(2.0 * (1.0 - self.omega))

    def mean_sigma_cr(self, temperature_k: float) -> float:
        """Exact equilibrium Maxwellian ``<sigma(c_r) * c_r>`` [m^3 / s] at ``temperature_k``."""

        if not isfinite(temperature_k) or temperature_k <= 0.0:
            raise PIC2DValidationError("temperature_k must be finite and positive")
        return float(
            4.0
            * (self.d_ref_m**2)
            * sqrt(pi * BOLTZMANN_J_PER_K * self.t_ref_k / self.mass_kg)
            * ((temperature_k / self.t_ref_k) ** (1.0 - self.omega))
        )

    def expected_collisions(
        self,
        n_particles: int,
        macro_weight: float,
        volume_m3: float,
        temperature_k: float,
        dt_s: float,
    ) -> float:
        """Expected Bird NTC macro-particle collisions in a uniform equilibrium cell over ``dt_s``."""

        if n_particles < 2 or volume_m3 <= 0.0 or dt_s <= 0.0:
            return 0.0
        return float(
            0.5
            * n_particles
            * (n_particles - 1)
            * macro_weight
            * dt_s
            * self.mean_sigma_cr(temperature_k)
            / volume_m3
        )


def dsmc_vhs_ntc_cpu(
    r: np.ndarray,
    z: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    w: np.ndarray,
    *,
    nr: int,
    nz: int,
    dr: float,
    dz: float,
    z_min: float,
    cell_volume: np.ndarray,
    dt_sub: float,
    gas: VHSGasParams = VHSGasParams(),
    s_max_cell: np.ndarray | None = None,
    pair_carry: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    max_cand_per_particle: int = 64,
) -> tuple[int, np.ndarray, np.ndarray]:
    """CPU reference for 2D cell-binned Bird NTC VHS collisions (modifies velocities in-place).

    Returns ``(accepted_collisions, s_max_cell, pair_carry)``.
    """

    if rng is None:
        rng = np.random.default_rng(0)
    n_cells = nr * nz
    n_part = int(r.size)
    c_vhs = gas.c_vhs
    vhs_exp = gas.vhs_exp

    if s_max_cell is None:
        w_ref = float(np.max(w)) if n_part > 0 else 1.0
        s_init = w_ref * c_vhs * (2000.0**vhs_exp)
        s_max_cell = np.full(n_cells, s_init, dtype=np.float64)
    if pair_carry is None:
        pair_carry = np.zeros(n_cells, dtype=np.float64)

    if n_part < 2:
        return 0, s_max_cell, pair_carry

    ci = np.clip(np.floor(r / dr).astype(np.int64), 0, nr - 1)
    cj = np.clip(np.floor((z - z_min) / dz).astype(np.int64), 0, nz - 1)
    cells = ci * nz + cj
    order = np.argsort(cells, kind="stable")
    counts = np.bincount(cells, minlength=n_cells)
    starts = np.zeros(n_cells, dtype=np.int64)
    if n_cells > 1:
        starts[1:] = np.cumsum(counts[:-1])

    vol = np.asarray(cell_volume, dtype=np.float64).ravel()
    total_accepted = 0
    two_pi = 2.0 * pi

    for c in range(n_cells):
        nc = int(counts[c])
        if nc < 2 or vol[c] <= 0.0:
            continue
        s_max = float(s_max_cell[c])
        if s_max <= 0.0:
            continue
        inv_v = 1.0 / float(vol[c])
        cand_f = 0.5 * nc * (nc - 1) * dt_sub * s_max * inv_v + float(pair_carry[c])
        n_cand = int(floor(cand_f))
        if max_cand_per_particle > 0 and n_cand > max_cand_per_particle * nc:
            n_cand = max_cand_per_particle * nc
            pair_carry[c] = 0.0
        else:
            pair_carry[c] = cand_f - n_cand
        if n_cand <= 0:
            continue

        base = int(starts[c])
        members = order[base : base + nc]
        for _ in range(n_cand):
            a = int(rng.integers(0, nc))
            b = int(rng.integers(0, nc - 1))
            if b >= a:
                b += 1
            p1 = int(members[a])
            p2 = int(members[b])

            v1r, v1t, v1z = float(vr[p1]), float(vt[p1]), float(vz[p1])
            v2r, v2t, v2z = float(vr[p2]), float(vt[p2]), float(vz[p2])
            dr_v = v1r - v2r
            dt_v = v1t - v2t
            dz_v = v1z - v2z
            cr2 = dr_v * dr_v + dt_v * dt_v + dz_v * dz_v
            if cr2 <= 1.0e-24:
                continue
            w1 = float(w[p1])
            w2 = float(w[p2])
            w_sum = w1 + w2
            if w_sum <= 0.0:
                continue
            cr = sqrt(cr2)
            s_val = max(w1, w2) * c_vhs * (cr**vhs_exp)
            if s_val > s_max:
                s_max = s_val
            if float(rng.random()) * s_max < s_val:
                u1 = float(rng.random())
                u2 = float(rng.random())
                cos_chi = 1.0 - 2.0 * u1
                sin_chi = sqrt(max(0.0, 1.0 - cos_chi * cos_chi))
                ang = two_pi * u2
                er = cr * sin_chi * cos(ang)
                et = cr * sin_chi * sin(ang)
                ez = cr * cos_chi

                inv_w = 1.0 / w_sum
                f1 = w2 * inv_w
                f2 = w1 * inv_w
                cm_r = (w1 * v1r + w2 * v2r) * inv_w
                cm_t = (w1 * v1t + w2 * v2t) * inv_w
                cm_z = (w1 * v1z + w2 * v2z) * inv_w

                vr[p1] = cm_r + f1 * er
                vt[p1] = cm_t + f1 * et
                vz[p1] = cm_z + f1 * ez
                vr[p2] = cm_r - f2 * er
                vt[p2] = cm_t - f2 * et
                vz[p2] = cm_z - f2 * ez
                total_accepted += 1
        s_max_cell[c] = s_max

    return total_accepted, s_max_cell, pair_carry


def cuda_dsmc_available() -> bool:
    """Return True when native CUDA DSMC kernels can be compiled and launched."""

    return smem_deposit_available()


def get_cuda_dsmc_kernels(device: Any) -> CudaDSMCKernels | None:
    """Return cached native CUDA DSMC kernels for ``device``, or None if unavailable."""

    if wp is None or not getattr(device, "is_cuda", False) or not cuda_dsmc_available():
        return None
    ordinal = int(device.ordinal)
    if ordinal not in _DSMC_INSTANCE_CACHE:
        try:
            _DSMC_INSTANCE_CACHE[ordinal] = CudaDSMCKernels(device)
        except Exception:
            _DSMC_INSTANCE_CACHE[ordinal] = None
    return _DSMC_INSTANCE_CACHE[ordinal]


class CudaDSMCKernels:
    """Compiled native ``.cu`` 2D DSMC cell-binning, scan, NTC VHS, and wall reflection kernels."""

    def __init__(self, device: Any = "cuda:0") -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        wp.init()
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise PIC2DDeviceError("CudaDSMCKernels requires a CUDA device")
        drv = _load_cuda_driver()
        if drv is None:
            raise PIC2DDeviceError("CUDA Driver API unavailable")
        self._drv = drv

        with wp.ScopedDevice(self.device):
            _ = wp.zeros(1, dtype=wp.int32, device=self.device)
            wp.synchronize_device(self.device)

        arch = int(self.device.arch)
        bin_bytes = self._compile(_find_nvcc(), arch)

        self._module = ctypes.c_void_p()
        with wp.ScopedDevice(self.device):
            _cu_check(
                drv.cuModuleLoadData(ctypes.byref(self._module), ctypes.c_char_p(bin_bytes)),
                "cuModuleLoadData(dsmc_kernels)",
            )
            self._fn_zero_i32 = self._get_func(b"dsmc_zero_i32_kernel")
            self._fn_inc_step = self._get_func(b"dsmc_increment_step_kernel")
            self._fn_cell_count = self._get_func(b"dsmc_cell_count_kernel")
            self._fn_scan_blocks = self._get_func(b"dsmc_scan_blocks_i32_kernel")
            self._fn_scan_add = self._get_func(b"dsmc_scan_add_offsets_i32_kernel")
            self._fn_bin_scatter = self._get_func(b"dsmc_bin_scatter_kernel")
            self._fn_vhs_ntc = self._get_func(b"dsmc_vhs_ntc_smem_kernel")
            self._fn_wall_reflect = self._get_func(b"dsmc_wall_diffuse_reflect_kernel")
        self.arch = arch

    def _get_func(self, name: bytes) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        _cu_check(
            self._drv.cuModuleGetFunction(ctypes.byref(fn), self._module, name),
            f"cuModuleGetFunction({name.decode('ascii')})",
        )
        return fn

    @staticmethod
    def _compile(nvcc: str | None, arch: int) -> bytes:
        src = CU_DSMC_SRC_PATH.read_bytes()
        digest = hashlib.sha256(src).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "opencft_cuda_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path = cache_dir / f"dsmc_kernels_sm{arch}_{digest}.cubin"
        if bin_path.exists():
            return bin_path.read_bytes()

        compiled = _compile_with_nvrtc(src, arch)
        if compiled is not None:
            bin_path.write_bytes(compiled)
            return compiled

        if nvcc is None:
            raise PIC2DDeviceError("Neither NVRTC nor nvcc could compile dsmc_kernels.cu")
        last_err = ""
        for target_arch in (arch, min(arch, 90), 80):
            cmd = [nvcc, "--ptx", "-O3", f"-arch=compute_{target_arch}", "-o", str(bin_path), str(CU_DSMC_SRC_PATH)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and bin_path.exists():
                return bin_path.read_bytes()
            last_err = (res.stdout + "\n" + res.stderr).strip()
        raise PIC2DDeviceError(f"nvcc PTX compilation failed:\n{last_err}")

    def _stream(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(wp.get_stream(self.device).cuda_stream))

    def zero_i32(self, buf: Any, n: int) -> None:
        c_buf = ctypes.c_void_p(int(buf.ptr))
        c_n = ctypes.c_int32(int(n))
        params = (ctypes.c_void_p * 2)(ctypes.addressof(c_buf), ctypes.addressof(c_n))
        block = 256
        grid_x = max((int(n) + block - 1) // block, 1)
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_zero_i32,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(dsmc_zero_i32)",
        )

    def increment_step(self, step_counter: Any) -> None:
        c_sc = ctypes.c_void_p(int(step_counter.ptr))
        params = (ctypes.c_void_p * 1)(ctypes.addressof(c_sc))
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_inc_step,
                ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(dsmc_increment_step)",
        )

    def bin_count(
        self,
        r: Any,
        z: Any,
        alive: Any,
        nslots: Any,
        capacity: int,
        dr: float,
        dz: float,
        z_min: float,
        nr: int,
        nz: int,
        cell_count: Any,
        local_rank: Any,
        particle_cell: Any,
    ) -> None:
        c_r = ctypes.c_void_p(int(r.ptr))
        c_z = ctypes.c_void_p(int(z.ptr))
        c_alive = ctypes.c_void_p(int(alive.ptr))
        c_nslots = ctypes.c_void_p(int(nslots.ptr))
        c_cap = ctypes.c_int32(int(capacity))
        c_dr = ctypes.c_double(float(dr))
        c_dz = ctypes.c_double(float(dz))
        c_zmin = ctypes.c_double(float(z_min))
        c_nr = ctypes.c_int32(int(nr))
        c_nz = ctypes.c_int32(int(nz))
        c_cnt = ctypes.c_void_p(int(cell_count.ptr))
        c_rank = ctypes.c_void_p(int(local_rank.ptr))
        c_pcell = ctypes.c_void_p(int(particle_cell.ptr))
        params = (ctypes.c_void_p * 13)(
            ctypes.addressof(c_r),
            ctypes.addressof(c_z),
            ctypes.addressof(c_alive),
            ctypes.addressof(c_nslots),
            ctypes.addressof(c_cap),
            ctypes.addressof(c_dr),
            ctypes.addressof(c_dz),
            ctypes.addressof(c_zmin),
            ctypes.addressof(c_nr),
            ctypes.addressof(c_nz),
            ctypes.addressof(c_cnt),
            ctypes.addressof(c_rank),
            ctypes.addressof(c_pcell),
        )
        block = 256
        grid_x = max((int(capacity) + block - 1) // block, 1)
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_cell_count,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(dsmc_cell_count)",
        )

    def exclusive_scan_cells(
        self,
        cell_count: Any,
        cell_start: Any,
        n_cells: int,
        block_sums: Any | None = None,
        block_offsets: Any | None = None,
    ) -> None:
        """Graph-capturable native CUDA exclusive prefix sum ``cell_start = excl_scan(cell_count)``."""

        n = int(n_cells)
        if n <= 0:
            return
        num_blocks = (n + _SCAN_BLOCK_ELEMS - 1) // _SCAN_BLOCK_ELEMS
        if num_blocks > _SCAN_BLOCK_ELEMS:
            raise PIC2DValidationError(f"n_cells={n} exceeds 2-level Blelloch scan limit ({_SCAN_BLOCK_ELEMS**2})")

        c_in = ctypes.c_void_p(int(cell_count.ptr))
        c_out = ctypes.c_void_p(int(cell_start.ptr))
        c_bs = ctypes.c_void_p(int(block_sums.ptr) if (num_blocks > 1 and block_sums is not None) else 0)
        c_n = ctypes.c_int32(n)
        params1 = (ctypes.c_void_p * 4)(
            ctypes.addressof(c_in),
            ctypes.addressof(c_out),
            ctypes.addressof(c_bs),
            ctypes.addressof(c_n),
        )
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_scan_blocks,
                ctypes.c_uint(num_blocks), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(512), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params1,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(dsmc_scan_blocks_stage1)",
        )
        if num_blocks == 1:
            return

        if block_sums is None or block_offsets is None:
            raise PIC2DValidationError("block_sums and block_offsets are required for n_cells > 1024")

        c_bs2 = ctypes.c_void_p(int(block_sums.ptr))
        c_bo2 = ctypes.c_void_p(int(block_offsets.ptr))
        c_null = ctypes.c_void_p(0)
        c_nb = ctypes.c_int32(num_blocks)
        params2 = (ctypes.c_void_p * 4)(
            ctypes.addressof(c_bs2),
            ctypes.addressof(c_bo2),
            ctypes.addressof(c_null),
            ctypes.addressof(c_nb),
        )
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_scan_blocks,
                ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(512), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params2,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(dsmc_scan_blocks_stage2)",
        )

        params3 = (ctypes.c_void_p * 3)(
            ctypes.addressof(c_out),
            ctypes.addressof(c_bo2),
            ctypes.addressof(c_n),
        )
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_scan_add,
                ctypes.c_uint(num_blocks), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(512), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params3,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(dsmc_scan_add_offsets)",
        )

    def bin_scatter(
        self,
        nslots: Any,
        capacity: int,
        cell_start: Any,
        local_rank: Any,
        particle_cell: Any,
        perm: Any,
    ) -> None:
        c_nslots = ctypes.c_void_p(int(nslots.ptr))
        c_cap = ctypes.c_int32(int(capacity))
        c_start = ctypes.c_void_p(int(cell_start.ptr))
        c_rank = ctypes.c_void_p(int(local_rank.ptr))
        c_pcell = ctypes.c_void_p(int(particle_cell.ptr))
        c_perm = ctypes.c_void_p(int(perm.ptr))
        params = (ctypes.c_void_p * 6)(
            ctypes.addressof(c_nslots),
            ctypes.addressof(c_cap),
            ctypes.addressof(c_start),
            ctypes.addressof(c_rank),
            ctypes.addressof(c_pcell),
            ctypes.addressof(c_perm),
        )
        block = 256
        grid_x = max((int(capacity) + block - 1) // block, 1)
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_bin_scatter,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(dsmc_bin_scatter)",
        )

    def vhs_ntc_collide(
        self,
        n_cells: int,
        cell_count: Any,
        cell_start: Any,
        perm: Any,
        inv_volume: Any,
        vr: Any,
        vt: Any,
        vz: Any,
        w: Any,
        s_max_cell: Any,
        pair_carry: Any,
        *,
        dt_sub: float,
        c_vhs: float,
        vhs_exp: float,
        rng_seed: int = 12345,
        step_counter: Any | None = None,
        step_fallback: int = 0,
        max_cand_per_particle: int = 64,
        collision_counter: Any | None = None,
    ) -> None:
        c_nc = ctypes.c_int32(int(n_cells))
        c_cnt = ctypes.c_void_p(int(cell_count.ptr))
        c_start = ctypes.c_void_p(int(cell_start.ptr))
        c_perm = ctypes.c_void_p(int(perm.ptr))
        c_invv = ctypes.c_void_p(int(inv_volume.ptr))
        c_vr = ctypes.c_void_p(int(vr.ptr))
        c_vt = ctypes.c_void_p(int(vt.ptr))
        c_vz = ctypes.c_void_p(int(vz.ptr))
        c_w = ctypes.c_void_p(int(w.ptr))
        c_smax = ctypes.c_void_p(int(s_max_cell.ptr))
        c_carry = ctypes.c_void_p(int(pair_carry.ptr))
        c_sc = ctypes.c_void_p(int(step_counter.ptr) if step_counter is not None else 0)
        c_sf = ctypes.c_int32(int(step_fallback))
        c_seed = ctypes.c_uint32(int(rng_seed) & 0xFFFFFFFF)
        c_dt = ctypes.c_double(float(dt_sub))
        c_cvhs = ctypes.c_double(float(c_vhs))
        c_exp = ctypes.c_double(float(vhs_exp))
        c_maxc = ctypes.c_int32(int(max_cand_per_particle))
        c_cc = ctypes.c_void_p(int(collision_counter.ptr) if collision_counter is not None else 0)
        params = (ctypes.c_void_p * 19)(
            ctypes.addressof(c_nc),
            ctypes.addressof(c_cnt),
            ctypes.addressof(c_start),
            ctypes.addressof(c_perm),
            ctypes.addressof(c_invv),
            ctypes.addressof(c_vr),
            ctypes.addressof(c_vt),
            ctypes.addressof(c_vz),
            ctypes.addressof(c_w),
            ctypes.addressof(c_smax),
            ctypes.addressof(c_carry),
            ctypes.addressof(c_sc),
            ctypes.addressof(c_sf),
            ctypes.addressof(c_seed),
            ctypes.addressof(c_dt),
            ctypes.addressof(c_cvhs),
            ctypes.addressof(c_exp),
            ctypes.addressof(c_maxc),
            ctypes.addressof(c_cc),
        )
        grid_x = max((int(n_cells) + 3) // 4, 1)
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_vhs_ntc,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(128), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(dsmc_vhs_ntc_smem)",
        )

    def wall_diffuse_reflect(
        self,
        r: Any,
        z: Any,
        vr: Any,
        vt: Any,
        vz: Any,
        alive: Any,
        nslots: Any,
        capacity: int,
        *,
        dr: float,
        dz: float,
        z_min: float,
        z_max: float,
        r_max: float,
        nr: int,
        nz: int,
        dt_sub: float,
        accommodation: float,
        thermal_wall: float,
        plasma_cell: Any | None = None,
        step_counter: Any | None = None,
        step_fallback: int = 0,
        rng_seed: int = 12345,
        wall_hit_counter: Any | None = None,
    ) -> None:
        c_r = ctypes.c_void_p(int(r.ptr))
        c_z = ctypes.c_void_p(int(z.ptr))
        c_vr = ctypes.c_void_p(int(vr.ptr))
        c_vt = ctypes.c_void_p(int(vt.ptr))
        c_vz = ctypes.c_void_p(int(vz.ptr))
        c_alive = ctypes.c_void_p(int(alive.ptr))
        c_nslots = ctypes.c_void_p(int(nslots.ptr))
        c_cap = ctypes.c_int32(int(capacity))
        c_pc = ctypes.c_void_p(int(plasma_cell.ptr) if plasma_cell is not None else 0)
        c_dr = ctypes.c_double(float(dr))
        c_dz = ctypes.c_double(float(dz))
        c_zmin = ctypes.c_double(float(z_min))
        c_zmax = ctypes.c_double(float(z_max))
        c_rmax = ctypes.c_double(float(r_max))
        c_nr = ctypes.c_int32(int(nr))
        c_nz = ctypes.c_int32(int(nz))
        c_dt = ctypes.c_double(float(dt_sub))
        c_acc = ctypes.c_double(float(accommodation))
        c_thw = ctypes.c_double(float(thermal_wall))
        c_sc = ctypes.c_void_p(int(step_counter.ptr) if step_counter is not None else 0)
        c_sf = ctypes.c_int32(int(step_fallback))
        c_seed = ctypes.c_uint32(int(rng_seed) & 0xFFFFFFFF)
        c_wh = ctypes.c_void_p(int(wall_hit_counter.ptr) if wall_hit_counter is not None else 0)
        params = (ctypes.c_void_p * 23)(
            ctypes.addressof(c_r),
            ctypes.addressof(c_z),
            ctypes.addressof(c_vr),
            ctypes.addressof(c_vt),
            ctypes.addressof(c_vz),
            ctypes.addressof(c_alive),
            ctypes.addressof(c_nslots),
            ctypes.addressof(c_cap),
            ctypes.addressof(c_pc),
            ctypes.addressof(c_dr),
            ctypes.addressof(c_dz),
            ctypes.addressof(c_zmin),
            ctypes.addressof(c_zmax),
            ctypes.addressof(c_rmax),
            ctypes.addressof(c_nr),
            ctypes.addressof(c_nz),
            ctypes.addressof(c_dt),
            ctypes.addressof(c_acc),
            ctypes.addressof(c_thw),
            ctypes.addressof(c_sc),
            ctypes.addressof(c_sf),
            ctypes.addressof(c_seed),
            ctypes.addressof(c_wh),
        )
        block = 256
        grid_x = max((int(capacity) + block - 1) // block, 1)
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_wall_reflect,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(dsmc_wall_diffuse_reflect)",
        )


class CudaDSMC2D:
    """Stateful, CUDA-graph-capturable native ``.cu`` 2D cylindrical DSMC driver."""

    def __init__(
        self,
        *,
        nr: int,
        nz: int,
        dr: float,
        dz: float,
        z_min: float,
        cell_volume: np.ndarray,
        capacity: int,
        device: Any = "cuda:0",
        gas: VHSGasParams = VHSGasParams(),
        macro_weight_ref: float = 1.0e10,
        s_max_speed_init: float = 2000.0,
        rng_seed: int = 12345,
        max_cand_per_particle: int = 64,
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        wp.init()
        self.device = wp.get_device(device)
        kernels = get_cuda_dsmc_kernels(self.device)
        if kernels is None:
            raise PIC2DDeviceError("CudaDSMCKernels unavailable on device")
        self.kernels = kernels

        self.nr = int(nr)
        self.nz = int(nz)
        self.n_cells = self.nr * self.nz
        self.dr = float(dr)
        self.dz = float(dz)
        self.z_min = float(z_min)
        self.z_max = self.z_min + self.nz * self.dz
        self.r_max = self.nr * self.dr
        self.capacity = int(capacity)
        self.gas = gas
        self.rng_seed = int(rng_seed)
        self.max_cand_per_particle = int(max_cand_per_particle)

        vol = np.asarray(cell_volume, dtype=np.float64).ravel()
        if vol.size != self.n_cells:
            raise PIC2DValidationError(f"cell_volume must have {self.n_cells} elements, got {vol.size}")
        inv_vol = np.where(vol > 0.0, 1.0 / np.where(vol > 0.0, vol, 1.0), 0.0)
        s_init = float(macro_weight_ref) * gas.c_vhs * (float(s_max_speed_init) ** gas.vhs_exp)

        dev = self.device
        num_scan_blocks = max((self.n_cells + _SCAN_BLOCK_ELEMS - 1) // _SCAN_BLOCK_ELEMS, 1)
        self.inv_volume = wp.array(np.ascontiguousarray(inv_vol), dtype=wp.float64, device=dev)
        self.cell_count = wp.zeros(self.n_cells, dtype=wp.int32, device=dev)
        self.cell_start = wp.zeros(self.n_cells, dtype=wp.int32, device=dev)
        self.block_sums = wp.zeros(num_scan_blocks, dtype=wp.int32, device=dev)
        self.block_offsets = wp.zeros(num_scan_blocks, dtype=wp.int32, device=dev)
        self.local_rank = wp.zeros(self.capacity, dtype=wp.int32, device=dev)
        self.particle_cell = wp.zeros(self.capacity, dtype=wp.int32, device=dev)
        self.perm = wp.zeros(self.capacity, dtype=wp.int32, device=dev)
        self.s_max_cell = wp.array(np.full(self.n_cells, s_init, dtype=np.float64), dtype=wp.float64, device=dev)
        self.pair_carry = wp.zeros(self.n_cells, dtype=wp.float64, device=dev)
        self.step_counter = wp.zeros(1, dtype=wp.int32, device=dev)
        self.collision_counter = wp.zeros(1, dtype=wp.int64, device=dev)
        self.wall_hit_counter = wp.zeros(1, dtype=wp.int64, device=dev)

    def reset_counters(self) -> None:
        self.pair_carry.zero_()
        self.step_counter.zero_()
        self.collision_counter.zero_()
        self.wall_hit_counter.zero_()

    def bin_particles(self, r: Any, z: Any, alive: Any, nslots: Any) -> None:
        """Graph-capturable 2D cell binning: zero -> warp-aggregated count -> scan -> scatter."""

        self.kernels.zero_i32(self.cell_count, self.n_cells)
        self.kernels.bin_count(
            r,
            z,
            alive,
            nslots,
            self.capacity,
            self.dr,
            self.dz,
            self.z_min,
            self.nr,
            self.nz,
            self.cell_count,
            self.local_rank,
            self.particle_cell,
        )
        self.kernels.exclusive_scan_cells(
            self.cell_count,
            self.cell_start,
            self.n_cells,
            self.block_sums,
            self.block_offsets,
        )
        self.kernels.bin_scatter(
            nslots,
            self.capacity,
            self.cell_start,
            self.local_rank,
            self.particle_cell,
            self.perm,
        )

    def step_collisions(
        self,
        r: Any,
        z: Any,
        vr: Any,
        vt: Any,
        vz: Any,
        w: Any,
        alive: Any,
        nslots: Any,
        *,
        dt_sub: float,
        advance_step: bool = True,
    ) -> None:
        """Graph-capturable 2D cell-binning + per-cell shared-memory NTC VHS collision step."""

        self.bin_particles(r, z, alive, nslots)
        self.kernels.vhs_ntc_collide(
            self.n_cells,
            self.cell_count,
            self.cell_start,
            self.perm,
            self.inv_volume,
            vr,
            vt,
            vz,
            w,
            self.s_max_cell,
            self.pair_carry,
            dt_sub=dt_sub,
            c_vhs=self.gas.c_vhs,
            vhs_exp=self.gas.vhs_exp,
            rng_seed=self.rng_seed,
            step_counter=self.step_counter,
            max_cand_per_particle=self.max_cand_per_particle,
            collision_counter=self.collision_counter,
        )
        if advance_step:
            self.kernels.increment_step(self.step_counter)

    def step_with_wall_reflection(
        self,
        r: Any,
        z: Any,
        vr: Any,
        vt: Any,
        vz: Any,
        w: Any,
        alive: Any,
        nslots: Any,
        *,
        dt_sub: float,
        wall_temperature_k: float,
        accommodation: float = 1.0,
        plasma_cell: Any | None = None,
        advance_step: bool = True,
    ) -> None:
        """Graph-capturable free-flight + diffuse/specular thermal wall reflection + VHS collisions."""

        thermal_wall = sqrt(BOLTZMANN_J_PER_K * float(wall_temperature_k) / self.gas.mass_kg)
        self.kernels.wall_diffuse_reflect(
            r,
            z,
            vr,
            vt,
            vz,
            alive,
            nslots,
            self.capacity,
            dr=self.dr,
            dz=self.dz,
            z_min=self.z_min,
            z_max=self.z_max,
            r_max=self.r_max,
            nr=self.nr,
            nz=self.nz,
            dt_sub=dt_sub,
            accommodation=accommodation,
            thermal_wall=thermal_wall,
            plasma_cell=plasma_cell,
            step_counter=self.step_counter,
            rng_seed=self.rng_seed,
            wall_hit_counter=self.wall_hit_counter,
        )
        self.step_collisions(r, z, vr, vt, vz, w, alive, nslots, dt_sub=dt_sub, advance_step=advance_step)


__all__ = [
    "CU_DSMC_SRC_PATH",
    "CudaDSMC2D",
    "CudaDSMCKernels",
    "VHSGasParams",
    "cuda_dsmc_available",
    "dsmc_vhs_ntc_cpu",
    "get_cuda_dsmc_kernels",
]
