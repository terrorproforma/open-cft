"""Exact Powis et al. (2025) (arXiv:2510.21261) LANDMARK 2D Penning Benchmark Solver.

Implements the exact Table 1 physical and numerical specification from:

    A. T. Powis, E. Ahedo, ..., J.-P. Boeuf, ..., L. Garrigues, ..., I. D. Kaganovich,
    ..., W. Villafana, and L. Xu,
    "Benchmark for two-dimensional large scale coherent structures in partially
    magnetized ExB plasmas -- Community collaboration & lessons learned,"
    arXiv:2510.21261 (2025).

Exact Table 1 specification:
* Domain: 5.0 cm x 5.0 cm grounded conducting square (phi = 0 on all 4 walls),
  256 x 256 square cells (dx = dy = 1.953125e-4 m), uniform B_z = 100 G (0.01 T).
* Species: Electrons (m_e) and Helium-4 ions (m_i = 7291.712 * m_e), strictly
  collisionless (nu = 0), both magnetized in B_z, empty domain at t = 0.
* Constant central cylindrical Heaviside source (r <= R_inj = 5.0 mm, uniform in
  area) with macro-weight W = 1.0e5 m^-1:
    - Electrons: I_e,0 = -20.0 mA/m, T_e,0 = 15.0 eV (N_dt,e = 49.932/step)
    - Ions:      I_i,0 =  +8.0 mA/m, T_i,0 = 0.025 eV (N_dt,i = 19.973/step)
* Time integration: dt = 40 ps, N_t = 12,500,000 steps (t_sim = 500 us),
  N_print = 1,250 steps (dt_print = 0.05 us), time averaging over 200 <= t < 500 us
  (6,000 snapshots).
* Diagnostics: exact Eq. (3)-(7) half-profile slices along y = 0 for n_i, phi,
  electron temperature Type I and Type II, and single-probe density at
  (x, y) = (+L_x/4, 0) with scipy peak-finding (height >= 1e15 m^-3,
  min separation 200 samples = 10 us) for spoke rotation frequency f_spoke.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .cuda_smem_deposit import (
    _compile_with_nvrtc,
    _cu_check,
    _find_nvcc,
    _load_cuda_driver,
)
from .models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    PIC2DDeviceError,
    PIC2DValidationError,
)

try:
    import warp as wp
    import warp.utils as wp_utils
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]
    wp_utils = None  # type: ignore[assignment]


CU_POWIS_SRC_PATH = Path(__file__).resolve().parent / "cuda" / "powis2025_penning_kernels.cu"

HELIUM4_MASS_RATIO: float = 7291.712
HELIUM4_MASS_KG: float = HELIUM4_MASS_RATIO * ELECTRON_MASS_KG

#: Published Powis et al. (2025) Table 1, Table 2, Table 3 & Fig. 5/8 reference metrics.
POWIS2025_REFERENCE: dict[str, Any] = {
    "citation": "Powis et al. (2025), arXiv:2510.21261",
    "arxiv_id": "2510.21261",
    "table1_params": {
        "l_m": 5.0e-2,
        "nx": 256,
        "ny": 256,
        "dx_m": 5.0e-2 / 256.0,
        "b_z_t": 0.01,
        "r_inj_m": 5.0e-3,
        "mi_over_me": HELIUM4_MASS_RATIO,
        "dt_s": 40.0e-12,
        "total_steps": 12_500_000,
        "t_sim_us": 500.0,
        "avg_start_us": 200.0,
        "n_print": 1_250,
        "ie0_a_per_m": -20.0e-3,
        "te0_ev": 15.0,
        "ii0_a_per_m": 8.0e-3,
        "ti0_ev": 0.025,
        "macro_weight": 1.0e5,
        "n_inj_e_per_step": 49.932,
        "n_inj_i_per_step": 19.973,
    },
    "observables": {
        "f_spoke_khz_pppl": 43.2,
        "f_spoke_khz_band": [41.1, 46.1],
        "f_spoke_khz_laplace_i": 43.3,
        "f_spoke_khz_laplace_v": 42.6,
        "ni_center_m3_approx": 5.55e15,
        "ni_center_band_m3": [5.2e15, 6.2e15],
        "phi_center_v_approx": -2.20,
        "phi_center_band_v": [-2.65, -1.95],
        "te_center_ev_approx": 15.0,
        "total_real_ions_approx": 9.2e11,
    },
    "table2_gpu_baselines": {
        "picaso_g_1x_a100_h": 10.0,
        "rubpic_1x_v100_h": 80.0,
        "ltp_pic_4x_v100_h": 82.0,
        "mzx_pic_1x_p100_h": 240.0,
    },
}


@dataclass(frozen=True)
class Powis2025Config:
    """Exact Table 1 configuration for the Powis et al. (2025) Penning benchmark."""

    l_m: float = 5.0e-2
    nx: int = 256
    ny: int = 256
    b_z_t: float = 0.01
    r_inj_m: float = 5.0e-3
    mi_over_me: float = HELIUM4_MASS_RATIO
    dt_s: float = 40.0e-12
    n_print: int = 1_250
    ie0_a_per_m: float = -20.0e-3
    te0_ev: float = 15.0
    ii0_a_per_m: float = 8.0e-3
    ti0_ev: float = 0.025
    macro_weight: float = 1.0e5
    avg_start_us: float = 200.0
    graph_substeps: int = 25
    compact_interval_steps: int = 10_000
    initial_capacity: int = 524_288
    max_capacity: int = 24_000_000
    use_cuda_graph: bool = True
    seed: int = 2025
    device: str = "cuda"

    def __post_init__(self) -> None:
        if self.nx != 256 or self.ny != 256:
            raise PIC2DValidationError("Powis2025Solver is specialized for the exact 256x256 Table 1 grid")
        if self.dt_s <= 0.0 or self.l_m <= 0.0 or self.macro_weight <= 0.0:
            raise PIC2DValidationError("dt_s, l_m, and macro_weight must be positive")
        if self.n_print % self.graph_substeps != 0:
            raise PIC2DValidationError("n_print must be divisible by graph_substeps")
        if self.compact_interval_steps % self.n_print != 0:
            raise PIC2DValidationError("compact_interval_steps must be divisible by n_print")

    @property
    def dx_m(self) -> float:
        return self.l_m / float(self.nx)

    @property
    def ion_mass_kg(self) -> float:
        return self.mi_over_me * ELECTRON_MASS_KG

    @property
    def n_inj_e_per_step(self) -> float:
        return abs(self.ie0_a_per_m) * self.dt_s / (ELEMENTARY_CHARGE_C * self.macro_weight)

    @property
    def n_inj_i_per_step(self) -> float:
        return abs(self.ii0_a_per_m) * self.dt_s / (ELEMENTARY_CHARGE_C * self.macro_weight)

    @property
    def r_inj_cells(self) -> float:
        return self.r_inj_m / self.dx_m

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dx_m"] = self.dx_m
        d["ion_mass_kg"] = self.ion_mass_kg
        d["n_inj_e_per_step"] = self.n_inj_e_per_step
        d["n_inj_i_per_step"] = self.n_inj_i_per_step
        return d


def _ptr(arr: Any) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(arr.ptr))


class _PowisCudaModule:
    """Compile and cache ``powis2025_penning_kernels.cu`` via NVRTC or ``nvcc``."""

    _cache: dict[int, "_PowisCudaModule"] = {}

    def __init__(self, device_ordinal: int = 0) -> None:
        self._cu = _load_cuda_driver()
        if self._cu is None:
            raise PIC2DDeviceError("CUDA driver library not available")
        src_text = CU_POWIS_SRC_PATH.read_text(encoding="utf-8")

        # Determine SM architecture from Warp device & ensure CUDA context is current
        dev = wp.get_device(f"cuda:{device_ordinal}")
        _ = wp.zeros(1, dtype=wp.int32, device=dev)
        arch = int(getattr(dev, "arch", 80))
        ptx_bytes = self._compile_ptx(src_text, arch)

        self._mod = ctypes.c_void_p()
        with wp.ScopedDevice(dev):
            _cu_check(self._cu.cuModuleLoadData(ctypes.byref(self._mod), ptx_bytes), "cuModuleLoadData")

        self.funcs: dict[str, ctypes.c_void_p] = {}
        for name in (
            "powis_dst1_rows_fwd",
            "powis_dst1_cols_solve",
            "powis_dst1_rows_inv",
            "powis_efield_and_zero_rho",
            "powis_fused_push_deposit",
            "powis_inject_step",
            "powis_sample_slice_ions",
            "powis_sample_slice_electrons",
            "powis_deposit_2d_density",
            "powis_mark_alive",
            "powis_scatter_compact",
            "powis_p2p_add_grid_f32",
            "powis_p2p_sum_grids_f32",
            "powis_zero_two_f32",
            "powis_zero_two_f32_vec4",
            "powis_dst1_rows_fwd_mgpu",
            "powis_efield_bcast_mgpu",
            "powis_p2p_bcast_efield_zero_rho",
            "powis_tile_histogram_p4",
            "powis_tile_prefix_worklist",
            "powis_tile_scatter_p4",
            "powis_tile_push_deposit_p4",
            "powis_tail_push_p4",
            "powis_inject_step_p4",
            "powis_sample_slice_ions_p4",
            "powis_sample_slice_electrons_p4",
            "powis_deposit_2d_density_p4",
        ):
            fn = ctypes.c_void_p()
            with wp.ScopedDevice(dev):
                _cu_check(self._cu.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode()), name)
            self.funcs[name] = fn

    @classmethod
    def get(cls, device_ordinal: int = 0) -> "_PowisCudaModule":
        if device_ordinal not in cls._cache:
            cls._cache[device_ordinal] = cls(device_ordinal)
        return cls._cache[device_ordinal]

    @staticmethod
    def _compile_ptx(src_text: str, arch: int) -> bytes:
        src_bytes = src_text.encode("utf-8")
        digest = hashlib.sha256(f"{arch}\0{src_text}".encode("utf-8")).hexdigest()[:20]
        cache_dir = Path(tempfile.gettempdir()) / "graphic_powis2025_ptx_v2"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"powis2025_sm{arch}_{digest}.ptx"
        if cache_file.is_file():
            return cache_file.read_bytes()

        ptx = _compile_with_nvrtc(src_bytes, arch)
        if ptx is not None:
            cache_file.write_bytes(ptx)
            return ptx

        nvcc = _find_nvcc()
        if nvcc is None:
            raise PIC2DDeviceError("Neither NVRTC nor nvcc is available to compile powis2025_penning_kernels.cu")
        src_tmp = cache_dir / f"powis2025_{digest}.cu"
        src_tmp.write_bytes(src_bytes)
        ptx_tmp = cache_dir / f"powis2025_sm{arch}_{digest}.tmp.ptx"
        last_err = ""
        for target_arch in (arch, min(arch, 90), 80):
            cmd = [
                str(nvcc),
                "--ptx",
                "-O3",
                "--use_fast_math",
                f"-arch=compute_{target_arch}",
                "-o",
                str(ptx_tmp),
                str(src_tmp),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and ptx_tmp.is_file():
                data = ptx_tmp.read_bytes()
                if not data.endswith(b"\x00"):
                    data += b"\x00"
                cache_file.write_bytes(data)
                ptx_tmp.unlink(missing_ok=True)
                return data
            last_err = (res.stdout + "\n" + res.stderr).strip()
        raise PIC2DDeviceError(f"nvcc PTX compilation failed:\n{last_err}")

    def launch(
        self,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        stream_ptr: int,
        smem_bytes: int = 0,
    ) -> None:
        c_args = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
        rc = self._cu.cuLaunchKernel(
            self.funcs[name],
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(block[0]),
            int(block[1]),
            int(block[2]),
            int(smem_bytes),
            ctypes.c_void_p(int(stream_ptr)),
            c_args,
            None,
        )
        _cu_check(rc, f"cuLaunchKernel({name})")


def compute_powis_spoke_frequency(
    probe_ni_m3: np.ndarray,
    dt_print_s: float,
    *,
    min_height_m3: float = 1.0e15,
    min_distance_samples: int = 200,
) -> dict[str, Any]:
    """Exact Powis et al. (2025) Section 2.3 spoke-frequency peak-finding metric."""
    from scipy.signal import find_peaks

    arr = np.asarray(probe_ni_m3, dtype=np.float64)
    peaks, _ = find_peaks(arr, height=float(min_height_m3), distance=int(min_distance_samples))
    if len(peaks) < 2:
        return {
            "n_peaks": int(len(peaks)),
            "peak_indices": peaks.tolist(),
            "mean_period_us": float("nan"),
            "std_period_us": float("nan"),
            "f_spoke_khz": float("nan"),
        }
    diffs_s = np.diff(peaks).astype(np.float64) * float(dt_print_s)
    mean_period_s = float(np.mean(diffs_s))
    std_period_s = float(np.std(diffs_s))
    return {
        "n_peaks": int(len(peaks)),
        "peak_indices": peaks.tolist(),
        "mean_period_us": mean_period_s * 1.0e6,
        "std_period_us": std_period_s * 1.0e6,
        "f_spoke_khz": (1.0 / mean_period_s) * 1.0e-3 if mean_period_s > 0.0 else float("nan"),
    }


def fold_half_profile(full_row_257: np.ndarray) -> np.ndarray:
    """Fold x in [-L/2, L/2] (257 nodes) into half-profile x in [0, L/2] (129 nodes)."""
    row = np.asarray(full_row_257, dtype=np.float64)
    assert row.shape == (257,)
    right = row[128:]           # x = 0 .. +L/2 (129 nodes)
    left = row[128::-1]         # x = 0 .. -L/2 flipped (129 nodes)
    return 0.5 * (right + left)


@dataclass
class Powis2025Result:
    """Structured output matching Powis et al. (2025) diagnostics and timing."""

    config: dict[str, Any]
    device: str
    total_steps: int
    duration_us: float
    elapsed_s: float
    steps_per_sec: float
    mean_total_particles: float
    ns_per_particle_step: float
    x_half_m: np.ndarray
    ni_half_m3: np.ndarray
    phi_half_v: np.ndarray
    te_type1_half_ev: np.ndarray
    te_type1_valid_half_ev: np.ndarray
    te_type2_half_ev: np.ndarray
    probe_time_us: np.ndarray
    probe_ni_m3: np.ndarray
    total_ions_real: np.ndarray
    total_electrons_real: np.ndarray
    spoke: dict[str, Any]
    summary: dict[str, Any]
    final_ni_2d_m3: np.ndarray
    final_phi_2d_v: np.ndarray


class Powis2025Solver:
    """High-throughput GPU solver implementing the exact Powis et al. (2025) benchmark."""

    def __init__(self, config: Powis2025Config | None = None) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for Powis2025Solver")
        wp.init()
        self.config = config or Powis2025Config()
        dev_str = self.config.device.strip().lower()
        if dev_str in ("cuda", "auto"):
            dev_str = "cuda:0"
        if not dev_str.startswith("cuda"):
            raise PIC2DDeviceError("Powis2025Solver requires a CUDA GPU (use device='cuda')")
        self.device = wp.get_device(dev_str)
        self.dev_ordinal = int(getattr(self.device, "ordinal", 0))
        self.cuda = _PowisCudaModule.get(self.dev_ordinal)

        cfg = self.config
        self.nx = cfg.nx
        self.ny = cfg.ny
        self.dx = cfg.dx_m
        self.inv_dx = 1.0 / self.dx
        self.inv_2dx = 0.5 / self.dx
        self.dt = cfg.dt_s
        self.dt_over_dx = self.dt / self.dx
        self.cell_area = self.dx * self.dx
        self.density_scale = cfg.macro_weight / self.cell_area
        self.rhs_scale = cfg.macro_weight * ELEMENTARY_CHARGE_C / (self.cell_area * EPSILON_0_F_PER_M)

        # Exact 1D 5-point discrete FD Dirichlet eigenvalues for k = 1..255
        k = np.arange(1, 256, dtype=np.float64)
        eig_1d_np = (4.0 / (self.dx * self.dx)) * (np.sin(math.pi * k / 512.0) ** 2)
        self.eig_1d = wp.array(eig_1d_np, dtype=wp.float64, device=self.device)

        # Boris push constants (electrons & He-4 ions)
        self.qe_dt_2m = (-ELEMENTARY_CHARGE_C) * self.dt / (2.0 * ELECTRON_MASS_KG)
        self.te_b = self.qe_dt_2m * cfg.b_z_t
        self.se_b = 2.0 * self.te_b / (1.0 + self.te_b * self.te_b)
        self.te_half = -0.5 * self.te_b
        self.se_half = 2.0 * self.te_half / (1.0 + self.te_half * self.te_half)

        mi = cfg.ion_mass_kg
        self.qi_dt_2m = ELEMENTARY_CHARGE_C * self.dt / (2.0 * mi)
        self.ti_b = self.qi_dt_2m * cfg.b_z_t
        self.si_b = 2.0 * self.ti_b / (1.0 + self.ti_b * self.ti_b)
        self.ti_half = -0.5 * self.ti_b
        self.si_half = 2.0 * self.ti_half / (1.0 + self.ti_half * self.ti_half)

        self.v_th_e = math.sqrt(cfg.te0_ev * EV_J / ELECTRON_MASS_KG)
        self.v_th_i = math.sqrt(cfg.ti0_ev * EV_J / mi)

        # Field grids (257x257) + Poisson scratch (255x255)
        n_nodes = 257 * 257
        n_int = 255 * 255
        self.ne_q = wp.zeros(n_nodes, dtype=wp.float32, device=self.device)
        self.ni_q = wp.zeros(n_nodes, dtype=wp.float32, device=self.device)
        self.phi = wp.zeros(n_nodes, dtype=wp.float64, device=self.device)
        self.ex = wp.zeros(n_nodes, dtype=wp.float32, device=self.device)
        self.ey = wp.zeros(n_nodes, dtype=wp.float32, device=self.device)
        self.buf_t = wp.zeros(n_int, dtype=wp.float64, device=self.device)
        self.buf_x = wp.zeros(n_int, dtype=wp.float64, device=self.device)
        tw_angles = -math.pi * np.arange(256, dtype=np.float64) / 256.0
        self.tw_re = wp.array(np.cos(tw_angles), dtype=wp.float64, device=self.device)
        self.tw_im = wp.array(np.sin(tw_angles), dtype=wp.float64, device=self.device)

        # Slice diagnostic buffers
        self.snap_ni_row = wp.zeros(257, dtype=wp.float64, device=self.device)
        self.snap_e_moms = wp.zeros(7 * 257, dtype=wp.float64, device=self.device)
        self.alive_e_u64 = wp.zeros(1, dtype=wp.uint64, device=self.device)
        self.alive_i_u64 = wp.zeros(1, dtype=wp.uint64, device=self.device)
        self.ni_2d_grid = wp.zeros(n_nodes, dtype=wp.float64, device=self.device)

        # Device state: [step, e_tail, i_tail, overflow_flag]
        self.state_i32 = wp.zeros(4, dtype=wp.int32, device=self.device)

        # Dynamic particle buffers (FP32 SoA)
        self._step_host = 0
        self._e_tail_host = 0
        self._i_tail_host = 0
        self._compactions = 0
        self._graph_captures = 0
        self.e_cap = 0
        self.i_cap = 0
        self._alloc_species("e", cfg.initial_capacity)
        self._alloc_species("i", cfg.initial_capacity)

        # Compaction scratch (allocated lazily)
        self._sc_cap = 0
        self._sc_flags: Any = None
        self._sc_scan: Any = None
        self._sc_gx: Any = None
        self._sc_gy: Any = None
        self._sc_vx: Any = None
        self._sc_vy: Any = None
        self._sc_vz: Any = None

        # Cached CUDA graph for `graph_substeps` steps
        self._graph: Any = None
        self._graph_e_blocks = 0
        self._graph_i_blocks = 0
        self._step_host = 0
        self._e_tail_host = 0
        self._i_tail_host = 0
        self._compactions = 0
        self._graph_captures = 0

    def _alloc_species(self, sp: str, new_cap: int) -> None:
        dev = self.device
        gx = wp.full(new_cap, -1.0, dtype=wp.float32, device=dev)
        gy = wp.zeros(new_cap, dtype=wp.float32, device=dev)
        vx = wp.zeros(new_cap, dtype=wp.float32, device=dev)
        vy = wp.zeros(new_cap, dtype=wp.float32, device=dev)
        vz = wp.zeros(new_cap, dtype=wp.float32, device=dev)
        if sp == "e":
            old_tail = self._e_tail_host
            if self.e_cap > 0 and old_tail > 0:
                wp.copy(gx, self.e_gx, count=old_tail)
                wp.copy(gy, self.e_gy, count=old_tail)
                wp.copy(vx, self.e_vx, count=old_tail)
                wp.copy(vy, self.e_vy, count=old_tail)
                wp.copy(vz, self.e_vz, count=old_tail)
            self.e_gx, self.e_gy, self.e_vx, self.e_vy, self.e_vz = gx, gy, vx, vy, vz
            self.e_cap = int(new_cap)
        else:
            old_tail = self._i_tail_host
            if self.i_cap > 0 and old_tail > 0:
                wp.copy(gx, self.i_gx, count=old_tail)
                wp.copy(gy, self.i_gy, count=old_tail)
                wp.copy(vx, self.i_vx, count=old_tail)
                wp.copy(vy, self.i_vy, count=old_tail)
                wp.copy(vz, self.i_vz, count=old_tail)
            self.i_gx, self.i_gy, self.i_vx, self.i_vy, self.i_vz = gx, gy, vx, vy, vz
            self.i_cap = int(new_cap)
        self._graph = None

    def _ensure_scratch(self, need: int) -> None:
        if need <= self._sc_cap:
            return
        cap = max(need, int(self._sc_cap * 1.5), 262_144)
        dev = self.device
        self._sc_flags = wp.zeros(cap, dtype=wp.int32, device=dev)
        self._sc_scan = wp.zeros(cap, dtype=wp.int32, device=dev)
        self._sc_gx = wp.empty(cap, dtype=wp.float32, device=dev)
        self._sc_gy = wp.empty(cap, dtype=wp.float32, device=dev)
        self._sc_vx = wp.empty(cap, dtype=wp.float32, device=dev)
        self._sc_vy = wp.empty(cap, dtype=wp.float32, device=dev)
        self._sc_vz = wp.empty(cap, dtype=wp.float32, device=dev)
        self._sc_cap = cap

    def _stream_ptr(self) -> int:
        return int(wp.get_stream(self.device).cuda_stream)

    def solve_poisson_and_efield(self, *, zero_rho: bool = True) -> None:
        """Exact 5-point discrete FD 2D Dirichlet Poisson solve + E-field computation."""
        sp = self._stream_ptr()
        self.cuda.launch(
            "powis_dst1_rows_fwd",
            (128, 1, 1),
            (256, 1, 1),
            [
                _ptr(self.ne_q), _ptr(self.ni_q), _ptr(self.buf_t),
                _ptr(self.tw_re), _ptr(self.tw_im), ctypes.c_double(self.rhs_scale),
            ],
            sp,
        )
        self.cuda.launch(
            "powis_dst1_cols_solve",
            (128, 1, 1),
            (256, 1, 1),
            [_ptr(self.buf_t), _ptr(self.buf_x), _ptr(self.eig_1d), _ptr(self.tw_re), _ptr(self.tw_im)],
            sp,
        )
        self.cuda.launch(
            "powis_dst1_rows_inv",
            (128, 1, 1),
            (256, 1, 1),
            [_ptr(self.buf_x), _ptr(self.phi), _ptr(self.tw_re), _ptr(self.tw_im)],
            sp,
        )
        if zero_rho:
            n_blocks = (257 * 257 + 255) // 256
            self.cuda.launch(
                "powis_efield_and_zero_rho",
                (n_blocks, 1, 1),
                (256, 1, 1),
                [
                    _ptr(self.phi),
                    _ptr(self.ex),
                    _ptr(self.ey),
                    _ptr(self.ne_q),
                    _ptr(self.ni_q),
                    ctypes.c_double(self.inv_dx),
                    ctypes.c_double(self.inv_2dx),
                ],
                sp,
            )

    def _launch_one_step(self, e_blocks: int, i_blocks: int) -> None:
        """Launch one full PIC step: Poisson/E -> fused push+deposit (e, i) -> inject."""
        sp = self._stream_ptr()
        cfg = self.config

        # 1. Solve Poisson for current (ne_q, ni_q) -> phi, E, and zero ne_q, ni_q
        self.solve_poisson_and_efield(zero_rho=True)

        # 2. Fused Boris push + wall absorption + shared-memory core CIC deposit for electrons
        if e_blocks > 0:
            self.cuda.launch(
                "powis_fused_push_deposit",
                (e_blocks, 1, 1),
                (256, 1, 1),
                [
                    _ptr(self.e_gx),
                    _ptr(self.e_gy),
                    _ptr(self.e_vx),
                    _ptr(self.e_vy),
                    _ptr(self.ex),
                    _ptr(self.ey),
                    _ptr(self.ne_q),
                    _ptr(self.state_i32),
                    ctypes.c_int32(1),
                    ctypes.c_double(self.qe_dt_2m),
                    ctypes.c_double(self.te_b),
                    ctypes.c_double(self.se_b),
                    ctypes.c_double(self.dt_over_dx),
                ],
                sp,
            )

        # 3. Fused Boris push + wall absorption + shared-memory core CIC deposit for He-4 ions
        if i_blocks > 0:
            self.cuda.launch(
                "powis_fused_push_deposit",
                (i_blocks, 1, 1),
                (256, 1, 1),
                [
                    _ptr(self.i_gx),
                    _ptr(self.i_gy),
                    _ptr(self.i_vx),
                    _ptr(self.i_vy),
                    _ptr(self.ex),
                    _ptr(self.ey),
                    _ptr(self.ni_q),
                    _ptr(self.state_i32),
                    ctypes.c_int32(2),
                    ctypes.c_double(self.qi_dt_2m),
                    ctypes.c_double(self.ti_b),
                    ctypes.c_double(self.si_b),
                    ctypes.c_double(self.dt_over_dx),
                ],
                sp,
            )

        # 4. Central cylindrical Heaviside source injection + -dt/2 stagger + CIC deposit
        self.cuda.launch(
            "powis_inject_step",
            (1, 1, 1),
            (128, 1, 1),
            [
                _ptr(self.e_gx),
                _ptr(self.e_gy),
                _ptr(self.e_vx),
                _ptr(self.e_vy),
                _ptr(self.e_vz),
                _ptr(self.i_gx),
                _ptr(self.i_gy),
                _ptr(self.i_vx),
                _ptr(self.i_vy),
                _ptr(self.i_vz),
                _ptr(self.ex),
                _ptr(self.ey),
                _ptr(self.ne_q),
                _ptr(self.ni_q),
                _ptr(self.state_i32),
                ctypes.c_int32(self.e_cap),
                ctypes.c_int32(self.i_cap),
                ctypes.c_double(cfg.n_inj_e_per_step),
                ctypes.c_double(cfg.n_inj_i_per_step),
                ctypes.c_double(cfg.r_inj_cells),
                ctypes.c_double(self.v_th_e),
                ctypes.c_double(self.v_th_i),
                ctypes.c_double(self.qe_dt_2m),
                ctypes.c_double(self.te_half),
                ctypes.c_double(self.se_half),
                ctypes.c_double(self.qi_dt_2m),
                ctypes.c_double(self.ti_half),
                ctypes.c_double(self.si_half),
                ctypes.c_uint32(cfg.seed),
            ],
            sp,
        )

    def _compact_species(self) -> tuple[int, int]:
        """Compact dead particle slots on GPU via inclusive scan and grow buffers if needed."""
        st = self.state_i32.numpy()
        if int(st[3]) != 0:
            raise RuntimeError(f"Particle buffer overflow detected (code={int(st[3])}, e_cap={self.e_cap}, i_cap={self.i_cap})")
        self._step_host = int(st[0])
        e_tail = int(st[1])
        i_tail = int(st[2])
        sp = self._stream_ptr()

        for kind, tail, gx, gy, vx, vy, vz in (
            ("e", e_tail, self.e_gx, self.e_gy, self.e_vx, self.e_vy, self.e_vz),
            ("i", i_tail, self.i_gx, self.i_gy, self.i_vx, self.i_vy, self.i_vz),
        ):
            if tail <= 0:
                new_tail = 0
            else:
                self._ensure_scratch(tail)
                blocks = (tail + 255) // 256
                self.cuda.launch(
                    "powis_mark_alive",
                    (blocks, 1, 1),
                    (256, 1, 1),
                    [_ptr(gx), _ptr(self._sc_flags), ctypes.c_int32(tail)],
                    sp,
                )
                wp_utils.array_scan(self._sc_flags[:tail], self._sc_scan[:tail], inclusive=True)
                new_tail = int(self._sc_scan[tail - 1 : tail].numpy()[0])
                if new_tail > 0:
                    self.cuda.launch(
                        "powis_scatter_compact",
                        (blocks, 1, 1),
                        (256, 1, 1),
                        [
                            _ptr(gx), _ptr(gy), _ptr(vx), _ptr(vy), _ptr(vz),
                            _ptr(self._sc_flags), _ptr(self._sc_scan),
                            _ptr(self._sc_gx), _ptr(self._sc_gy),
                            _ptr(self._sc_vx), _ptr(self._sc_vy), _ptr(self._sc_vz),
                            ctypes.c_int32(tail),
                        ],
                        sp,
                    )
                    wp.copy(gx, self._sc_gx, count=new_tail)
                    wp.copy(gy, self._sc_gy, count=new_tail)
                    wp.copy(vx, self._sc_vx, count=new_tail)
                    wp.copy(vy, self._sc_vy, count=new_tail)
                    wp.copy(vz, self._sc_vz, count=new_tail)
            if kind == "e":
                e_tail = new_tail
            else:
                i_tail = new_tail

        self._e_tail_host = e_tail
        self._i_tail_host = i_tail
        new_st = np.array([self._step_host, e_tail, i_tail, 0], dtype=np.int32)
        wp.copy(self.state_i32, wp.array(new_st, dtype=wp.int32, device=self.device))
        self._compactions += 1

        # Ensure ample headroom for next compact_interval_steps
        cfg = self.config
        headroom_e = int(math.ceil(cfg.n_inj_e_per_step * cfg.compact_interval_steps)) + 65_536
        headroom_i = int(math.ceil(cfg.n_inj_i_per_step * cfg.compact_interval_steps)) + 65_536
        if e_tail + headroom_e > self.e_cap:
            new_cap = min(cfg.max_capacity, max(int(self.e_cap * 1.6), e_tail + 2 * headroom_e))
            self._alloc_species("e", new_cap)
        if i_tail + headroom_i > self.i_cap:
            new_cap = min(cfg.max_capacity, max(int(self.i_cap * 1.6), i_tail + 2 * headroom_i))
            self._alloc_species("i", new_cap)

        return e_tail, i_tail

    def _sample_slice_and_counts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Sample exact y=0 slice moments (Eq. 3-7) + total alive particle counts."""
        sp = self._stream_ptr()
        self.snap_ni_row.zero_()
        self.snap_e_moms.zero_()
        self.alive_e_u64.zero_()
        self.alive_i_u64.zero_()

        st = self.state_i32.numpy()
        e_tail = int(st[1])
        i_tail = int(st[2])
        if i_tail > 0:
            self.cuda.launch(
                "powis_sample_slice_ions",
                ((i_tail + 255) // 256, 1, 1),
                (256, 1, 1),
                [_ptr(self.i_gx), _ptr(self.i_gy), _ptr(self.state_i32), _ptr(self.snap_ni_row), _ptr(self.alive_i_u64)],
                sp,
            )
        if e_tail > 0:
            self.cuda.launch(
                "powis_sample_slice_electrons",
                ((e_tail + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    _ptr(self.e_gx), _ptr(self.e_gy),
                    _ptr(self.e_vx), _ptr(self.e_vy), _ptr(self.e_vz),
                    _ptr(self.state_i32), _ptr(self.snap_e_moms), _ptr(self.alive_e_u64),
                ],
                sp,
            )
        # Also make sure phi corresponds to current rho_q
        self.solve_poisson_and_efield(zero_rho=False)
        wp.synchronize_device(self.device)

        ni_row = self.snap_ni_row.numpy() * self.density_scale
        e_moms = self.snap_e_moms.numpy().reshape(7, 257)
        phi_row = self.phi.numpy().reshape(257, 257)[:, 128].copy()
        ne_alive = int(self.alive_e_u64.numpy()[0])
        ni_alive = int(self.alive_i_u64.numpy()[0])
        return ni_row, e_moms, phi_row, ne_alive, ni_alive

    def _run_chunk(self, n_steps: int) -> None:
        """Advance `n_steps` (multiple of graph_substeps) with CUDA Graph capture."""
        cfg = self.config
        sub = cfg.graph_substeps
        assert n_steps % sub == 0

        # Persistent grid-stride launch: fixed 512 blocks x 256 threads = 131,072 threads
        # (gives 3-5 blocks/SM on A100/H100/RTX 5090 with 16.5 KB smem core tile -> 1 CUDA graph forever!)
        e_blocks = 512
        i_blocks = 512

        if cfg.use_cuda_graph:
            if (
                self._graph is None
                or e_blocks > self._graph_e_blocks
                or i_blocks > self._graph_i_blocks
                or e_blocks < self._graph_e_blocks // 2
            ):
                self._graph_e_blocks = e_blocks
                self._graph_i_blocks = i_blocks
                wp.synchronize_device(self.device)
                with wp.ScopedCapture(self.device) as cap:
                    for _ in range(sub):
                        self._launch_one_step(e_blocks, i_blocks)
                self._graph = cap.graph
                self._graph_captures += 1
            n_launches = n_steps // sub
            for _ in range(n_launches):
                wp.capture_launch(self._graph)
        else:
            for _ in range(n_steps):
                self._launch_one_step(e_blocks, i_blocks)

        self._step_host += n_steps
        self._e_tail_host += int(math.ceil(cfg.n_inj_e_per_step * n_steps))
        self._i_tail_host += int(math.ceil(cfg.n_inj_i_per_step * n_steps))

    def save_checkpoint(self, path: Path, accum: dict[str, Any]) -> None:
        """Save full particle phase space + diagnostic accumulators to compressed .npz."""
        e_tail, i_tail = self._compact_species()
        wp.synchronize_device(self.device)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            step=np.int64(self._step_host),
            e_gx=self.e_gx[:e_tail].numpy(),
            e_gy=self.e_gy[:e_tail].numpy(),
            e_vx=self.e_vx[:e_tail].numpy(),
            e_vy=self.e_vy[:e_tail].numpy(),
            e_vz=self.e_vz[:e_tail].numpy(),
            i_gx=self.i_gx[:i_tail].numpy(),
            i_gy=self.i_gy[:i_tail].numpy(),
            i_vx=self.i_vx[:i_tail].numpy(),
            i_vy=self.i_vy[:i_tail].numpy(),
            i_vz=self.i_vz[:i_tail].numpy(),
            **accum,
        )
        tmp.replace(path)

    def load_checkpoint(self, path: Path) -> dict[str, Any]:
        """Restore full particle phase space + diagnostic accumulators from .npz."""
        data = np.load(path, allow_pickle=False)
        step = int(data["step"])
        e_gx = np.asarray(data["e_gx"], dtype=np.float32)
        i_gx = np.asarray(data["i_gx"], dtype=np.float32)
        e_tail = int(len(e_gx))
        i_tail = int(len(i_gx))
        cfg = self.config
        headroom = int(math.ceil(cfg.n_inj_e_per_step * cfg.compact_interval_steps)) + 65_536
        if e_tail + headroom > self.e_cap:
            self._alloc_species("e", min(cfg.max_capacity, e_tail + 2 * headroom))
        if i_tail + headroom > self.i_cap:
            self._alloc_species("i", min(cfg.max_capacity, i_tail + 2 * headroom))
        dev = self.device
        for arr_d, key, cnt in (
            (self.e_gx, "e_gx", e_tail), (self.e_gy, "e_gy", e_tail),
            (self.e_vx, "e_vx", e_tail), (self.e_vy, "e_vy", e_tail), (self.e_vz, "e_vz", e_tail),
            (self.i_gx, "i_gx", i_tail), (self.i_gy, "i_gy", i_tail),
            (self.i_vx, "i_vx", i_tail), (self.i_vy, "i_vy", i_tail), (self.i_vz, "i_vz", i_tail),
        ):
            if cnt > 0:
                wp.copy(arr_d, wp.array(np.asarray(data[key], dtype=np.float32), dtype=wp.float32, device=dev), count=cnt)
        self._step_host = step
        self._e_tail_host = e_tail
        self._i_tail_host = i_tail
        wp.copy(self.state_i32, wp.array(np.array([step, e_tail, i_tail, 0], dtype=np.int32), dtype=wp.int32, device=dev))
        # Re-deposit ne_q, ni_q from restored particles
        sp = self._stream_ptr()
        e_rho = np.zeros(257 * 257, dtype=np.float32)
        i_rho = np.zeros(257 * 257, dtype=np.float32)
        self.ni_2d_grid.zero_()
        if e_tail > 0:
            self.cuda.launch("powis_deposit_2d_density", ((e_tail + 255) // 256, 1, 1), (256, 1, 1),
                             [_ptr(self.e_gx), _ptr(self.e_gy), _ptr(self.state_i32), ctypes.c_int32(1), _ptr(self.ni_2d_grid)], sp)
            wp.synchronize_device(dev)
            e_rho = self.ni_2d_grid.numpy().astype(np.float32)
        self.ni_2d_grid.zero_()
        if i_tail > 0:
            self.cuda.launch("powis_deposit_2d_density", ((i_tail + 255) // 256, 1, 1), (256, 1, 1),
                             [_ptr(self.i_gx), _ptr(self.i_gy), _ptr(self.state_i32), ctypes.c_int32(2), _ptr(self.ni_2d_grid)], sp)
            wp.synchronize_device(dev)
            i_rho = self.ni_2d_grid.numpy().astype(np.float32)
        wp.copy(self.ne_q, wp.array(e_rho, dtype=wp.float32, device=dev))
        wp.copy(self.ni_q, wp.array(i_rho, dtype=wp.float32, device=dev))
        self._graph = None
        return {k: data[k] for k in data.files if k not in (
            "step", "e_gx", "e_gy", "e_vx", "e_vy", "e_vz", "i_gx", "i_gy", "i_vx", "i_vy", "i_vz"
        )}

    def run(
        self,
        total_steps: int = 12_500_000,
        *,
        avg_start_step: int | None = None,
        checkpoint_path: Path | None = None,
        checkpoint_every_steps: int = 1_250_000,
        resume: bool = False,
        progress_every_steps: int = 250_000,
        verbose: bool = True,
    ) -> Powis2025Result:
        """Run exact Powis et al. (2025) benchmark for `total_steps` steps."""
        cfg = self.config
        n_print = cfg.n_print
        if total_steps % n_print != 0:
            raise PIC2DValidationError(f"total_steps ({total_steps}) must be a multiple of n_print ({n_print})")
        if avg_start_step is None:
            avg_start_step = int(round((cfg.avg_start_us * 1.0e-6) / cfg.dt_s))
            if avg_start_step >= total_steps:
                avg_start_step = (total_steps // 2 // n_print) * n_print

        n_snaps_total = total_steps // n_print
        sum_ni_row = np.zeros(257, dtype=np.float64)
        sum_phi_row = np.zeros(257, dtype=np.float64)
        sum_te1_row = np.zeros(257, dtype=np.float64)
        cnt_te1_valid = np.zeros(257, dtype=np.int64)
        sum_e_moms = np.zeros((7, 257), dtype=np.float64)
        n_avg_snaps = 0

        probe_time_us = np.zeros(n_snaps_total, dtype=np.float64)
        probe_ni_m3 = np.zeros(n_snaps_total, dtype=np.float64)
        total_ions_real = np.zeros(n_snaps_total, dtype=np.float64)
        total_electrons_real = np.zeros(n_snaps_total, dtype=np.float64)
        particle_step_sum = 0.0
        prev_elapsed_s = 0.0

        if resume and checkpoint_path is not None and checkpoint_path.is_file():
            acc = self.load_checkpoint(checkpoint_path)
            sum_ni_row = np.asarray(acc["sum_ni_row"], dtype=np.float64)
            sum_phi_row = np.asarray(acc["sum_phi_row"], dtype=np.float64)
            sum_te1_row = np.asarray(acc["sum_te1_row"], dtype=np.float64)
            cnt_te1_valid = np.asarray(acc["cnt_te1_valid"], dtype=np.int64)
            sum_e_moms = np.asarray(acc["sum_e_moms"], dtype=np.float64)
            n_avg_snaps = int(acc["n_avg_snaps"])
            probe_time_us = np.asarray(acc["probe_time_us"], dtype=np.float64)
            probe_ni_m3 = np.asarray(acc["probe_ni_m3"], dtype=np.float64)
            total_ions_real = np.asarray(acc["total_ions_real"], dtype=np.float64)
            total_electrons_real = np.asarray(acc["total_electrons_real"], dtype=np.float64)
            particle_step_sum = float(acc["particle_step_sum"])
            prev_elapsed_s = float(acc["elapsed_s"])
            if verbose:
                print(f"[Powis2025] Resumed from {checkpoint_path} at step {self._step_host:,}/{total_steps:,}", flush=True)

        t0 = time.perf_counter()
        t_last_log = t0
        steps_last_log = self._step_host
        psteps_last_log = particle_step_sum
        me_over_3e = ELECTRON_MASS_KG / (3.0 * ELEMENTARY_CHARGE_C)

        ne_alive, ni_alive = 0, 0
        ni_row = np.zeros(257, dtype=np.float64)
        phi_row = np.zeros(257, dtype=np.float64)
        while self._step_host < total_steps:
            self._run_chunk(n_print)
            snap_idx = (self._step_host // n_print) - 1

            # Compact periodically
            if self._step_host % cfg.compact_interval_steps == 0:
                self._compact_species()

            t_us = self._step_host * cfg.dt_s * 1.0e6
            need_sample = (
                self._step_host >= avg_start_step
                or self._step_host % cfg.compact_interval_steps == 0
                or self._step_host % progress_every_steps == 0
                or self._step_host == total_steps
            )
            if need_sample:
                ni_row, e_moms, phi_row, ne_alive, ni_alive = self._sample_slice_and_counts()
            probe_time_us[snap_idx] = t_us
            probe_ni_m3[snap_idx] = float(ni_row[192])  # exact x = +L_x/4, y = 0 (Fig. 2)
            total_ions_real[snap_idx] = ni_alive * cfg.macro_weight
            total_electrons_real[snap_idx] = ne_alive * cfg.macro_weight
            particle_step_sum += float(ne_alive + ni_alive) * float(n_print)

            if self._step_host >= avg_start_step:
                sum_ni_row += ni_row
                sum_phi_row += phi_row
                sum_e_moms += e_moms
                n_avg_snaps += 1

                # Type I temperature (Eq. 5-6)
                ne_w = e_moms[0]
                valid = ne_w > 1.0e-12
                te1_snap = np.zeros(257, dtype=np.float64)
                if np.any(valid):
                    inv_n = 1.0 / ne_w[valid]
                    ux = e_moms[1, valid] * inv_n
                    uy = e_moms[2, valid] * inv_n
                    uz = e_moms[3, valid] * inv_n
                    var_sum = (
                        np.maximum(0.0, e_moms[4, valid] * inv_n - ux * ux)
                        + np.maximum(0.0, e_moms[5, valid] * inv_n - uy * uy)
                        + np.maximum(0.0, e_moms[6, valid] * inv_n - uz * uz)
                    )
                    te1_snap[valid] = me_over_3e * var_sum
                    cnt_te1_valid[valid] += 1
                sum_te1_row += te1_snap

            if verbose and (self._step_host % progress_every_steps == 0 or self._step_host == total_steps):
                now = time.perf_counter()
                dt_wall = max(now - t_last_log, 1.0e-9)
                d_steps = self._step_host - steps_last_log
                d_psteps = max(particle_step_sum - psteps_last_log, 1.0)
                st_s = d_steps / dt_wall
                ns_pst = (dt_wall * 1.0e9) / d_psteps
                eta_min = ((total_steps - self._step_host) / max(st_s, 1.0e-9)) / 60.0
                print(
                    f"[Powis2025] step={self._step_host:>10,}/{total_steps:,} ({t_us:6.2f} us) | "
                    f"Ne={ne_alive:>9,} Ni={ni_alive:>9,} | "
                    f"phi0={phi_row[128]:+6.2f} V | ni0={ni_row[128]:.2e} | "
                    f"{st_s:7.1f} st/s | {ns_pst:.4f} ns/p-st | ETA {eta_min:5.1f} min",
                    flush=True,
                )
                t_last_log = now
                steps_last_log = self._step_host
                psteps_last_log = particle_step_sum

            if checkpoint_path is not None and checkpoint_every_steps > 0 and self._step_host % checkpoint_every_steps == 0:
                self.save_checkpoint(
                    checkpoint_path,
                    {
                        "sum_ni_row": sum_ni_row,
                        "sum_phi_row": sum_phi_row,
                        "sum_te1_row": sum_te1_row,
                        "cnt_te1_valid": cnt_te1_valid,
                        "sum_e_moms": sum_e_moms,
                        "n_avg_snaps": np.int64(n_avg_snaps),
                        "probe_time_us": probe_time_us,
                        "probe_ni_m3": probe_ni_m3,
                        "total_ions_real": total_ions_real,
                        "total_electrons_real": total_electrons_real,
                        "particle_step_sum": np.float64(particle_step_sum),
                        "elapsed_s": np.float64(prev_elapsed_s + (time.perf_counter() - t0)),
                    },
                )

        elapsed_s = prev_elapsed_s + (time.perf_counter() - t0)

        # Final 2D ion density + potential snapshot
        self.ni_2d_grid.zero_()
        st = self.state_i32.numpy()
        i_tail = int(st[2])
        if i_tail > 0:
            self.cuda.launch(
                "powis_deposit_2d_density",
                ((i_tail + 255) // 256, 1, 1),
                (256, 1, 1),
                [_ptr(self.i_gx), _ptr(self.i_gy), _ptr(self.state_i32), ctypes.c_int32(2), _ptr(self.ni_2d_grid)],
                self._stream_ptr(),
            )
        wp.synchronize_device(self.device)
        final_ni_2d = self.ni_2d_grid.numpy().reshape(257, 257) * self.density_scale
        final_phi_2d = self.phi.numpy().reshape(257, 257).copy()

        # Final averaged half-profiles (Eq. 5-7)
        inv_s = 1.0 / max(n_avg_snaps, 1)
        avg_ni_row = sum_ni_row * inv_s
        avg_phi_row = sum_phi_row * inv_s
        avg_te1_row = sum_te1_row * inv_s
        avg_te1_valid_row = np.divide(
            sum_te1_row, np.maximum(cnt_te1_valid, 1), out=np.zeros(257), where=(cnt_te1_valid > 0)
        )

        # Type II temperature (Eq. 7): moments averaged over time first
        avg_m = sum_e_moms * inv_s
        te2_row = np.zeros(257, dtype=np.float64)
        v2 = avg_m[0] > 1.0e-12
        if np.any(v2):
            inv_n2 = 1.0 / avg_m[0, v2]
            ux2 = avg_m[1, v2] * inv_n2
            uy2 = avg_m[2, v2] * inv_n2
            uz2 = avg_m[3, v2] * inv_n2
            var2 = (
                np.maximum(0.0, avg_m[4, v2] * inv_n2 - ux2 * ux2)
                + np.maximum(0.0, avg_m[5, v2] * inv_n2 - uy2 * uy2)
                + np.maximum(0.0, avg_m[6, v2] * inv_n2 - uz2 * uz2)
            )
            te2_row[v2] = me_over_3e * var2

        x_half_m = np.arange(129, dtype=np.float64) * self.dx
        ni_half = fold_half_profile(avg_ni_row)
        phi_half = fold_half_profile(avg_phi_row)
        te1_half = fold_half_profile(avg_te1_row)
        te1_valid_half = fold_half_profile(avg_te1_valid_row)
        te2_half = fold_half_profile(te2_row)

        # Spoke frequency on averaging window [avg_start_step, total_steps)
        avg_mask = probe_time_us >= (avg_start_step * cfg.dt_s * 1.0e6)
        spoke = compute_powis_spoke_frequency(
            probe_ni_m3[avg_mask],
            dt_print_s=n_print * cfg.dt_s,
        )

        mean_total_p = particle_step_sum / max(float(total_steps), 1.0)
        ns_per_p_step = (elapsed_s * 1.0e9) / max(particle_step_sum, 1.0)
        steps_per_sec = float(total_steps) / max(elapsed_s, 1.0e-9)

        summary = {
            "ni_center_m3": float(ni_half[0]),
            "phi_center_v": float(phi_half[0]),
            "te_type1_center_ev": float(te1_half[0]),
            "te_type2_center_ev": float(te2_half[0]),
            "te_type2_at_10mm_ev": float(np.interp(0.010, x_half_m, te2_half)),
            "f_spoke_khz": float(spoke["f_spoke_khz"]),
            "n_spoke_peaks": int(spoke["n_peaks"]),
            "mean_total_real_ions_avg_window": float(np.mean(total_ions_real[avg_mask])) if np.any(avg_mask) else 0.0,
            "mean_total_particles": float(mean_total_p),
            "ns_per_particle_step": float(ns_per_p_step),
            "steps_per_sec": float(steps_per_sec),
            "elapsed_s": float(elapsed_s),
            "elapsed_h": float(elapsed_s / 3600.0),
            "n_avg_snaps": int(n_avg_snaps),
            "compactions": int(self._compactions),
            "graph_captures": int(self._graph_captures),
        }

        return Powis2025Result(
            config=cfg.to_dict(),
            device=str(self.device),
            total_steps=int(total_steps),
            duration_us=float(total_steps * cfg.dt_s * 1.0e6),
            elapsed_s=float(elapsed_s),
            steps_per_sec=float(steps_per_sec),
            mean_total_particles=float(mean_total_p),
            ns_per_particle_step=float(ns_per_p_step),
            x_half_m=x_half_m,
            ni_half_m3=ni_half,
            phi_half_v=phi_half,
            te_type1_half_ev=te1_half,
            te_type1_valid_half_ev=te1_valid_half,
            te_type2_half_ev=te2_half,
            probe_time_us=probe_time_us,
            probe_ni_m3=probe_ni_m3,
            total_ions_real=total_ions_real,
            total_electrons_real=total_electrons_real,
            spoke=spoke,
            summary=summary,
            final_ni_2d_m3=final_ni_2d,
            final_phi_2d_v=final_phi_2d,
        )


_MGPU_C_DRIVER_SRC = r"""
#include <stdint.h>
#ifdef _WIN32
#include <windows.h>
#define EXPORT __declspec(dllexport)
#else
#include <dlfcn.h>
#define EXPORT
#endif

typedef int (*fn_ctx_set_t)(void*);
typedef int (*fn_graph_launch_t)(void*, void*);
typedef int (*fn_event_record_t)(void*, void*);
typedef int (*fn_stream_wait_event_t)(void*, void*, unsigned int);

static fn_ctx_set_t g_ctx_set = 0;
static fn_graph_launch_t g_graph_launch = 0;
static fn_event_record_t g_event_record = 0;
static fn_stream_wait_event_t g_stream_wait = 0;

static int ensure_cuda_loaded(void) {
    if (g_ctx_set && g_graph_launch && g_event_record && g_stream_wait) return 0;
#ifdef _WIN32
    HMODULE h = LoadLibraryA("nvcuda.dll");
    if (!h) return -1;
    g_ctx_set = (fn_ctx_set_t)GetProcAddress(h, "cuCtxSetCurrent");
    g_graph_launch = (fn_graph_launch_t)GetProcAddress(h, "cuGraphLaunch");
    g_event_record = (fn_event_record_t)GetProcAddress(h, "cuEventRecord");
    g_stream_wait = (fn_stream_wait_event_t)GetProcAddress(h, "cuStreamWaitEvent");
#else
    void* h = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!h) h = dlopen("libcuda.so", RTLD_LAZY);
    if (!h) return -1;
    g_ctx_set = (fn_ctx_set_t)dlsym(h, "cuCtxSetCurrent");
    g_graph_launch = (fn_graph_launch_t)dlsym(h, "cuGraphLaunch");
    g_event_record = (fn_event_record_t)dlsym(h, "cuEventRecord");
    g_stream_wait = (fn_stream_wait_event_t)dlsym(h, "cuStreamWaitEvent");
#endif
    return (g_ctx_set && g_graph_launch && g_event_record && g_stream_wait) ? 0 : -2;
}

EXPORT int powis_mgpu_run_steps(
    int n_steps,
    int n_gpus,
    void** ctxs,
    void** streams,
    void* g_poisson,
    void* g_reduce,
    void** g_push,
    void* ev_field,
    void** ev_dep
) {
    int rc = ensure_cuda_loaded();
    if (rc != 0) return rc;
    void* ctx0 = ctxs[0];
    void* s0 = streams[0];
    void* g_push0 = g_push[0];
    for (int step = 0; step < n_steps; ++step) {
        rc = g_ctx_set(ctx0); if (rc) return rc;
        rc = g_graph_launch(g_poisson, s0); if (rc) return rc;
        rc = g_event_record(ev_field, s0); if (rc) return rc;
        /* Arm peer GPUs 1..K-1 before GPU 0 push so peers wake with zero bubble */
        for (int r = 1; r < n_gpus; ++r) {
            rc = g_ctx_set(ctxs[r]); if (rc) return rc;
            rc = g_stream_wait(streams[r], ev_field, 0u); if (rc) return rc;
            rc = g_graph_launch(g_push[r], streams[r]); if (rc) return rc;
            rc = g_event_record(ev_dep[r], streams[r]); if (rc) return rc;
        }
        rc = g_ctx_set(ctx0); if (rc) return rc;
        rc = g_graph_launch(g_push0, s0); if (rc) return rc;
        for (int r = 1; r < n_gpus; ++r) {
            rc = g_stream_wait(s0, ev_dep[r], 0u); if (rc) return rc;
        }
        rc = g_graph_launch(g_reduce, s0); if (rc) return rc;
    }
    return 0;
}

EXPORT int powis_mgpu_run_steps_fused(
    int n_steps,
    int n_gpus,
    void** ctxs,
    void** streams,
    void* g_p1,
    void* g_p234,
    void** g_zero,
    void** g_push,
    void* ev_p1,
    void* ev_field,
    void** ev_dep
) {
    int rc = ensure_cuda_loaded();
    if (rc != 0) return rc;
    void* ctx0 = ctxs[0];
    void* s0 = streams[0];
    void* g_push0 = g_push[0];
    for (int step = 0; step < n_steps; ++step) {
        rc = g_ctx_set(ctx0); if (rc) return rc;
        rc = g_graph_launch(g_p1, s0); if (rc) return rc;
        rc = g_event_record(ev_p1, s0); if (rc) return rc;
        rc = g_graph_launch(g_p234, s0); if (rc) return rc;
        rc = g_event_record(ev_field, s0); if (rc) return rc;
        /* Arm peer GPUs 1..K-1: zero local rho behind ev_p1 during P2-P4, then push immediately behind ev_field */
        for (int r = 1; r < n_gpus; ++r) {
            rc = g_ctx_set(ctxs[r]); if (rc) return rc;
            rc = g_stream_wait(streams[r], ev_p1, 0u); if (rc) return rc;
            rc = g_graph_launch(g_zero[r], streams[r]); if (rc) return rc;
            rc = g_stream_wait(streams[r], ev_field, 0u); if (rc) return rc;
            rc = g_graph_launch(g_push[r], streams[r]); if (rc) return rc;
            rc = g_event_record(ev_dep[r], streams[r]); if (rc) return rc;
        }
        rc = g_ctx_set(ctx0); if (rc) return rc;
        rc = g_graph_launch(g_push0, s0); if (rc) return rc;
        for (int r = 1; r < n_gpus; ++r) {
            rc = g_stream_wait(s0, ev_dep[r], 0u); if (rc) return rc;
        }
    }
    return 0;
}
"""


_MGPU_C_LIB: Any = None
_MGPU_C_FUSED_LIB: Any = None
_MGPU_C_TRIED: bool = False


def _load_mgpu_c_driver() -> Any:
    """Compile and load native C multi-GPU CUDA Graph replay loop (zero Python per-step overhead)."""
    global _MGPU_C_LIB, _MGPU_C_FUSED_LIB, _MGPU_C_TRIED
    if _MGPU_C_TRIED:
        return _MGPU_C_LIB
    _MGPU_C_TRIED = True
    try:
        compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if compiler is None:
            return None
        digest = hashlib.sha256(_MGPU_C_DRIVER_SRC.encode("utf-8")).hexdigest()[:16]
        ext = ".dll" if os.name == "nt" else ".so"
        cache_dir = Path(tempfile.gettempdir()) / "graphic_powis2025_c_v2"
        cache_dir.mkdir(parents=True, exist_ok=True)
        src_path = cache_dir / f"powis_mgpu_{digest}.c"
        lib_path = cache_dir / f"powis_mgpu_{digest}{ext}"
        if not lib_path.is_file():
            src_path.write_text(_MGPU_C_DRIVER_SRC, encoding="utf-8")
            cmd = [compiler, "-O3", "-shared"]
            if os.name != "nt":
                cmd.append("-fPIC")
            cmd.extend([str(src_path), "-o", str(lib_path)])
            if os.name != "nt":
                cmd.append("-ldl")
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if res.returncode != 0 or not lib_path.is_file():
                return None
        lib = ctypes.CDLL(str(lib_path))
        fn = lib.powis_mgpu_run_steps
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        fn.restype = ctypes.c_int
        _MGPU_C_LIB = fn

        fn_fused = lib.powis_mgpu_run_steps_fused
        fn_fused.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        fn_fused.restype = ctypes.c_int
        _MGPU_C_FUSED_LIB = fn_fused
    except Exception:
        _MGPU_C_LIB = None
        _MGPU_C_FUSED_LIB = None
    return _MGPU_C_LIB


def _load_mgpu_fused_c_driver() -> Any:
    """Return the fused 2-event multi-GPU C99 CUDA Graph replay driver."""
    _load_mgpu_c_driver()
    return _MGPU_C_FUSED_LIB


class Powis2025MultiGPUSolver:
    """Particle-decomposed multi-GPU (2x/4x/8x NVLink P2P) Powis et al. (2025) solver.

    Each GPU r in {0..K-1} owns 1/K of the electrons and He-4 ions and injects
    1/K of the Table 1 central current (exact global rate N_dt,e = 49.932,
    N_dt,i = 19.973). Every step:
      1. All K GPUs run fused Boris push + SMEM-core CIC deposit + injection in
         parallel on their own CUDA streams.
      2. GPU 0 sums all K density grids (ne_q, ni_q; 528 KB total) directly over
         NVLink P2P (with automatic staged-copy fallback if P2P is unavailable),
         solves exact 5-point discrete FD Poisson in FP64, and computes (ex, ey).
      3. GPUs 1..K-1 receive (ex, ey) asynchronously over NVLink and zero their
         local density grids for the next step.
    """

    def __init__(self, config: Powis2025Config | None = None, *, n_gpus: int = 2) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for Powis2025MultiGPUSolver")
        wp.init()
        avail = [d for d in wp.get_devices() if str(d).startswith("cuda:")]
        if n_gpus < 2 or n_gpus > 8:
            raise PIC2DValidationError(f"n_gpus must be in [2, 8], got {n_gpus}")
        if len(avail) < n_gpus:
            raise PIC2DDeviceError(f"Requested {n_gpus} CUDA GPUs, but only {len(avail)} visible: {[str(d) for d in avail]}")

        self.config = config or Powis2025Config()
        self.n_gpus = int(n_gpus)
        self.workers: list[Powis2025Solver] = []
        self.streams: list[Any] = []
        self.ev_dep: list[Any] = []
        self.ev_field: Any = None
        self.p2p_enabled = False

        # Enable BOTH CUDA peer access AND CUDA mempool peer access BEFORE allocating arrays
        d0 = wp.get_device("cuda:0")
        p2p_ok = True
        try:
            for r in range(1, self.n_gpus):
                dr = wp.get_device(f"cuda:{r}")
                if not (wp.is_peer_access_supported(d0, dr) and wp.is_peer_access_supported(dr, d0)):
                    p2p_ok = False
                    break
                wp.set_peer_access_enabled(d0, dr, True)
                wp.set_peer_access_enabled(dr, d0, True)
                if wp.is_mempool_supported(d0):
                    wp.set_mempool_access_enabled(d0, dr, True)
                if wp.is_mempool_supported(dr):
                    wp.set_mempool_access_enabled(dr, d0, True)
        except Exception:
            p2p_ok = False
        self.p2p_enabled = p2p_ok

        base = self.config
        per_gpu_max_cap = max(1_000_000, int(math.ceil(base.max_capacity / self.n_gpus)) + 524_288)
        per_gpu_init_cap = max(262_144, int(math.ceil(base.initial_capacity / self.n_gpus)))
        for r in range(self.n_gpus):
            sub_cfg = Powis2025Config(
                l_m=base.l_m,
                nx=base.nx,
                ny=base.ny,
                b_z_t=base.b_z_t,
                r_inj_m=base.r_inj_m,
                mi_over_me=base.mi_over_me,
                dt_s=base.dt_s,
                n_print=base.n_print,
                ie0_a_per_m=base.ie0_a_per_m / float(self.n_gpus),
                te0_ev=base.te0_ev,
                ii0_a_per_m=base.ii0_a_per_m / float(self.n_gpus),
                ti0_ev=base.ti0_ev,
                macro_weight=base.macro_weight,
                avg_start_us=base.avg_start_us,
                graph_substeps=base.graph_substeps,
                compact_interval_steps=base.compact_interval_steps,
                initial_capacity=per_gpu_init_cap,
                max_capacity=per_gpu_max_cap,
                use_cuda_graph=False,
                seed=base.seed + 1_000_003 * r,
                device=f"cuda:{r}",
            )
            w = Powis2025Solver(sub_cfg)
            self.workers.append(w)
            self.streams.append(wp.get_stream(w.device))
            self.ev_dep.append(wp.Event(device=w.device))

        self.w0 = self.workers[0]
        self.ev_field = wp.Event(device=self.w0.device)

        # Staging buffers on GPU 0 if P2P direct access is unavailable
        n_nodes = 257 * 257
        self._stage_ne = [wp.zeros(n_nodes, dtype=wp.float32, device=self.w0.device) for _ in range(1, self.n_gpus)]
        self._stage_ni = [wp.zeros(n_nodes, dtype=wp.float32, device=self.w0.device) for _ in range(1, self.n_gpus)]

        # Precompute persistent blocks per GPU (2 blocks/SM on H100/B200 for K>=4)
        self._blocks_per_gpu = 264 if self.n_gpus >= 4 else 512
        self._step_host = 0
        self._cu = self.w0.cuda._cu
        self._cu.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        self._cu.cuCtxSetCurrent.restype = ctypes.c_int
        self._contexts = [ctypes.c_void_p(int(w.device.context)) for w in self.workers]
        self._use_multi_graph = bool(self.config.use_cuda_graph and self.p2p_enabled)
        self._c_run_steps = _load_mgpu_c_driver()
        self._c_ctxs = (ctypes.c_void_p * self.n_gpus)(*(int(w.device.context) for w in self.workers))
        self._c_streams = (ctypes.c_void_p * self.n_gpus)(*(int(s.cuda_stream) for s in self.streams))
        self._c_ev_dep = (ctypes.c_void_p * self.n_gpus)(*(int(ev.cuda_event) for ev in self.ev_dep))
        self._c_ev_field = ctypes.c_void_p(int(self.ev_field.cuda_event))
        self._c_g_push: Any = None
        self._c_g_poisson: Any = None
        self._c_g_reduce: Any = None
        self._g_poisson: Any = None
        self._g_reduce: Any = None
        self._g_push: list[Any] = []
        self._multi_graph_captures = 0

    def _capture_per_gpu_graphs(self) -> None:
        """Capture strictly single-device CUDA Graphs for each phase on each GPU (zero cross-device capture)."""
        n_nodes = 257 * 257
        vec_blocks = ((n_nodes >> 2) + 256) // 256  # float4 vectorized P2P kernels
        w0 = self.w0
        k = self.n_gpus
        blk = self._blocks_per_gpu

        for w in self.workers:
            wp.synchronize_device(w.device)

        # 1. GPU 0 Poisson + E-field graph
        with wp.ScopedDevice(w0.device):
            with wp.ScopedCapture(w0.device, stream=self.streams[0]) as cap_p:
                w0.solve_poisson_and_efield(zero_rho=True)
            self._g_poisson = cap_p.graph

        # 2. GPU 0 P2P density reduction graph (float4 vectorized)
        with wp.ScopedDevice(w0.device):
            sp0 = w0._stream_ptr()
            null_p = ctypes.c_void_p(0)
            e_ptrs = [_ptr(self.workers[r].ne_q) for r in range(1, k)] + [null_p] * (8 - k)
            i_ptrs = [_ptr(self.workers[r].ni_q) for r in range(1, k)] + [null_p] * (8 - k)
            with wp.ScopedCapture(w0.device, stream=self.streams[0]) as cap_r:
                w0.cuda.launch(
                    "powis_p2p_sum_grids_f32",
                    (vec_blocks, 1, 1),
                    (256, 1, 1),
                    [_ptr(w0.ne_q), *e_ptrs, ctypes.c_int32(k - 1), ctypes.c_int32(n_nodes)],
                    sp0,
                )
                w0.cuda.launch(
                    "powis_p2p_sum_grids_f32",
                    (vec_blocks, 1, 1),
                    (256, 1, 1),
                    [_ptr(w0.ni_q), *i_ptrs, ctypes.c_int32(k - 1), ctypes.c_int32(n_nodes)],
                    sp0,
                )
            self._g_reduce = cap_r.graph

        # 3. Per-GPU push + deposit + inject graphs (for r>0 includes float4 P2P bcast E-field + zero local rho)
        self._g_push = []
        for r in range(k):
            w = self.workers[r]
            c = w.config
            with wp.ScopedDevice(w.device):
                sp = w._stream_ptr()
                with wp.ScopedCapture(w.device, stream=self.streams[r]) as cap_k:
                    if r > 0:
                        w.cuda.launch(
                            "powis_p2p_bcast_efield_zero_rho",
                            (vec_blocks, 1, 1),
                            (256, 1, 1),
                            [
                                _ptr(w.ex), _ptr(w.ey),
                                _ptr(w0.ex), _ptr(w0.ey),
                                _ptr(w.ne_q), _ptr(w.ni_q),
                                ctypes.c_int32(n_nodes),
                            ],
                            sp,
                        )
                    w.cuda.launch(
                        "powis_fused_push_deposit",
                        (blk, 1, 1),
                        (256, 1, 1),
                        [
                            _ptr(w.e_gx), _ptr(w.e_gy), _ptr(w.e_vx), _ptr(w.e_vy),
                            _ptr(w.ex), _ptr(w.ey), _ptr(w.ne_q), _ptr(w.state_i32),
                            ctypes.c_int32(1),
                            ctypes.c_double(w.qe_dt_2m), ctypes.c_double(w.te_b),
                            ctypes.c_double(w.se_b), ctypes.c_double(w.dt_over_dx),
                        ],
                        sp,
                    )
                    w.cuda.launch(
                        "powis_fused_push_deposit",
                        (blk, 1, 1),
                        (256, 1, 1),
                        [
                            _ptr(w.i_gx), _ptr(w.i_gy), _ptr(w.i_vx), _ptr(w.i_vy),
                            _ptr(w.ex), _ptr(w.ey), _ptr(w.ni_q), _ptr(w.state_i32),
                            ctypes.c_int32(2),
                            ctypes.c_double(w.qi_dt_2m), ctypes.c_double(w.ti_b),
                            ctypes.c_double(w.si_b), ctypes.c_double(w.dt_over_dx),
                        ],
                        sp,
                    )
                    w.cuda.launch(
                        "powis_inject_step",
                        (1, 1, 1),
                        (128, 1, 1),
                        [
                            _ptr(w.e_gx), _ptr(w.e_gy), _ptr(w.e_vx), _ptr(w.e_vy), _ptr(w.e_vz),
                            _ptr(w.i_gx), _ptr(w.i_gy), _ptr(w.i_vx), _ptr(w.i_vy), _ptr(w.i_vz),
                            _ptr(w.ex), _ptr(w.ey), _ptr(w.ne_q), _ptr(w.ni_q), _ptr(w.state_i32),
                            ctypes.c_int32(w.e_cap), ctypes.c_int32(w.i_cap),
                            ctypes.c_double(c.n_inj_e_per_step), ctypes.c_double(c.n_inj_i_per_step),
                            ctypes.c_double(c.r_inj_cells),
                            ctypes.c_double(w.v_th_e), ctypes.c_double(w.v_th_i),
                            ctypes.c_double(w.qe_dt_2m), ctypes.c_double(w.te_half), ctypes.c_double(w.se_half),
                            ctypes.c_double(w.qi_dt_2m), ctypes.c_double(w.ti_half), ctypes.c_double(w.si_half),
                            ctypes.c_uint32(c.seed),
                        ],
                        sp,
                    )
                self._g_push.append(cap_k.graph)

        # Instantiate CUgraphExec handles once so C replay loop can launch with zero Python overhead
        self._c_g_poisson = None
        self._c_g_reduce = None
        self._c_g_push = None
        if self._c_run_steps is not None:
            try:
                core = wp._src.context.runtime.core
                for g, s in (
                    (self._g_poisson, self.streams[0]),
                    (self._g_reduce, self.streams[0]),
                    *((self._g_push[r], self.streams[r]) for r in range(k)),
                ):
                    if g.graph_exec is None:
                        ge = ctypes.c_void_p()
                        ok = core.wp_cuda_graph_create_exec(g.device.context, s.cuda_stream, g.graph, ctypes.byref(ge))
                        if not ok:
                            raise RuntimeError("wp_cuda_graph_create_exec failed")
                        g.graph_exec = ge
                self._c_g_poisson = self._g_poisson.graph_exec
                self._c_g_reduce = self._g_reduce.graph_exec
                self._c_g_push = (ctypes.c_void_p * k)(*(g.graph_exec for g in self._g_push))
            except Exception:
                self._c_g_poisson = None
                self._c_g_reduce = None
                self._c_g_push = None
        self._multi_graph_captures += 1

    def _step_once_multi(self) -> None:
        """One synchronized fork-join PIC step across all K GPUs (eager fallback)."""
        n_nodes = 257 * 257
        grid_blocks = (n_nodes + 255) // 256
        w0 = self.w0
        k = self.n_gpus
        blk = self._blocks_per_gpu

        # Phase A (GPU 0): Exact 5-point discrete FD Poisson + E-field (also zeros w0.ne_q, w0.ni_q)
        with wp.ScopedDevice(w0.device):
            w0.solve_poisson_and_efield(zero_rho=True)
            self.streams[0].record_event(self.ev_field)

        # Phase B (All K GPUs in parallel): Broadcast (ex, ey) + zero local rho + push + deposit + inject
        for r in range(k):
            w = self.workers[r]
            sr = self.streams[r]
            with wp.ScopedDevice(w.device):
                sp = w._stream_ptr()
                if r > 0:
                    sr.wait_event(self.ev_field)
                    if self.p2p_enabled:
                        w.cuda.launch(
                            "powis_p2p_bcast_efield_zero_rho",
                            (grid_blocks, 1, 1),
                            (256, 1, 1),
                            [
                                _ptr(w.ex), _ptr(w.ey),
                                _ptr(w0.ex), _ptr(w0.ey),
                                _ptr(w.ne_q), _ptr(w.ni_q),
                                ctypes.c_int32(n_nodes),
                            ],
                            sp,
                        )
                    else:
                        wp.copy(w.ex, w0.ex)
                        wp.copy(w.ey, w0.ey)
                        w.cuda.launch(
                            "powis_zero_two_f32",
                            (grid_blocks, 1, 1),
                            (256, 1, 1),
                            [_ptr(w.ne_q), _ptr(w.ni_q), ctypes.c_int32(n_nodes)],
                            sp,
                        )
                w.cuda.launch(
                    "powis_fused_push_deposit",
                    (blk, 1, 1),
                    (256, 1, 1),
                    [
                        _ptr(w.e_gx), _ptr(w.e_gy), _ptr(w.e_vx), _ptr(w.e_vy),
                        _ptr(w.ex), _ptr(w.ey), _ptr(w.ne_q), _ptr(w.state_i32),
                        ctypes.c_int32(1),
                        ctypes.c_double(w.qe_dt_2m), ctypes.c_double(w.te_b),
                        ctypes.c_double(w.se_b), ctypes.c_double(w.dt_over_dx),
                    ],
                    sp,
                )
                w.cuda.launch(
                    "powis_fused_push_deposit",
                    (blk, 1, 1),
                    (256, 1, 1),
                    [
                        _ptr(w.i_gx), _ptr(w.i_gy), _ptr(w.i_vx), _ptr(w.i_vy),
                        _ptr(w.ex), _ptr(w.ey), _ptr(w.ni_q), _ptr(w.state_i32),
                        ctypes.c_int32(2),
                        ctypes.c_double(w.qi_dt_2m), ctypes.c_double(w.ti_b),
                        ctypes.c_double(w.si_b), ctypes.c_double(w.dt_over_dx),
                    ],
                    sp,
                )
                c = w.config
                w.cuda.launch(
                    "powis_inject_step",
                    (1, 1, 1),
                    (128, 1, 1),
                    [
                        _ptr(w.e_gx), _ptr(w.e_gy), _ptr(w.e_vx), _ptr(w.e_vy), _ptr(w.e_vz),
                        _ptr(w.i_gx), _ptr(w.i_gy), _ptr(w.i_vx), _ptr(w.i_vy), _ptr(w.i_vz),
                        _ptr(w.ex), _ptr(w.ey), _ptr(w.ne_q), _ptr(w.ni_q), _ptr(w.state_i32),
                        ctypes.c_int32(w.e_cap), ctypes.c_int32(w.i_cap),
                        ctypes.c_double(c.n_inj_e_per_step), ctypes.c_double(c.n_inj_i_per_step),
                        ctypes.c_double(c.r_inj_cells),
                        ctypes.c_double(w.v_th_e), ctypes.c_double(w.v_th_i),
                        ctypes.c_double(w.qe_dt_2m), ctypes.c_double(w.te_half), ctypes.c_double(w.se_half),
                        ctypes.c_double(w.qi_dt_2m), ctypes.c_double(w.ti_half), ctypes.c_double(w.si_half),
                        ctypes.c_uint32(c.seed),
                    ],
                    sp,
                )
                if r > 0:
                    sr.record_event(self.ev_dep[r])

        # Phase C (GPU 0 joins all peers): Sum all K density grids into w0.ne_q, w0.ni_q
        s0 = self.streams[0]
        with wp.ScopedDevice(w0.device):
            if self.p2p_enabled:
                for r in range(1, k):
                    s0.wait_event(self.ev_dep[r])
                sp0 = w0._stream_ptr()
                null_p = ctypes.c_void_p(0)
                e_ptrs = [_ptr(self.workers[r].ne_q) for r in range(1, k)] + [null_p] * (8 - k)
                i_ptrs = [_ptr(self.workers[r].ni_q) for r in range(1, k)] + [null_p] * (8 - k)
                w0.cuda.launch(
                    "powis_p2p_sum_grids_f32",
                    (grid_blocks, 1, 1),
                    (256, 1, 1),
                    [_ptr(w0.ne_q), *e_ptrs, ctypes.c_int32(k - 1), ctypes.c_int32(n_nodes)],
                    sp0,
                )
                w0.cuda.launch(
                    "powis_p2p_sum_grids_f32",
                    (grid_blocks, 1, 1),
                    (256, 1, 1),
                    [_ptr(w0.ni_q), *i_ptrs, ctypes.c_int32(k - 1), ctypes.c_int32(n_nodes)],
                    sp0,
                )
            else:
                for r in range(1, k):
                    s0.wait_event(self.ev_dep[r])
                    wp.copy(self._stage_ne[r - 1], self.workers[r].ne_q)
                    wp.copy(self._stage_ni[r - 1], self.workers[r].ni_q)
                sp0 = w0._stream_ptr()
                null_p = ctypes.c_void_p(0)
                e_ptrs = [_ptr(arr) for arr in self._stage_ne] + [null_p] * (8 - k)
                i_ptrs = [_ptr(arr) for arr in self._stage_ni] + [null_p] * (8 - k)
                w0.cuda.launch(
                    "powis_p2p_sum_grids_f32",
                    (grid_blocks, 1, 1),
                    (256, 1, 1),
                    [_ptr(w0.ne_q), *e_ptrs, ctypes.c_int32(k - 1), ctypes.c_int32(n_nodes)],
                    sp0,
                )
                w0.cuda.launch(
                    "powis_p2p_sum_grids_f32",
                    (grid_blocks, 1, 1),
                    (256, 1, 1),
                    [_ptr(w0.ni_q), *i_ptrs, ctypes.c_int32(k - 1), ctypes.c_int32(n_nodes)],
                    sp0,
                )

    def _run_chunk_multi(self, n_steps: int) -> None:
        """Advance `n_steps` across all K GPUs using strictly single-device per-phase CUDA Graphs."""
        if self._use_multi_graph:
            if self._g_poisson is None:
                self._capture_per_gpu_graphs()
            if self._c_run_steps is not None and self._c_g_push is not None:
                rc = self._c_run_steps(
                    int(n_steps),
                    int(self.n_gpus),
                    self._c_ctxs,
                    self._c_streams,
                    self._c_g_poisson,
                    self._c_g_reduce,
                    self._c_g_push,
                    self._c_ev_field,
                    self._c_ev_dep,
                )
                if rc != 0:
                    raise RuntimeError(f"powis_mgpu_run_steps C driver failed with CUDA rc={rc}")
                self._step_host += n_steps
                return

            s0 = self.streams[0]
            streams = self.streams
            ev_field = self.ev_field
            ev_dep = self.ev_dep
            g_poisson = self._g_poisson
            g_reduce = self._g_reduce
            g_push = self._g_push
            g_push0 = g_push[0]
            k = self.n_gpus
            capture_launch = wp.capture_launch
            set_ctx = self._cu.cuCtxSetCurrent
            ctxs = self._contexts
            ctx0 = ctxs[0]
            peer_range = range(1, k)
            for _ in range(n_steps):
                set_ctx(ctx0)
                capture_launch(g_poisson, s0)
                s0.record_event(ev_field)
                for r in peer_range:
                    set_ctx(ctxs[r])
                    sr = streams[r]
                    sr.wait_event(ev_field)
                    capture_launch(g_push[r], sr)
                    sr.record_event(ev_dep[r])
                set_ctx(ctx0)
                capture_launch(g_push0, s0)
                for r in peer_range:
                    s0.wait_event(ev_dep[r])
                capture_launch(g_reduce, s0)
            self._step_host += n_steps
            return

        for _ in range(n_steps):
            self._step_once_multi()
        self._step_host += n_steps

    def _compact_all(self) -> None:
        caps_before = [(w.e_cap, w.i_cap) for w in self.workers]
        for w in self.workers:
            with wp.ScopedDevice(w.device):
                w._compact_species()
        caps_after = [(w.e_cap, w.i_cap) for w in self.workers]
        if caps_after != caps_before:
            self._g_poisson = None
            self._g_reduce = None
            self._g_push = []

    def _sample_global_slice(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        ni_row_tot = np.zeros(257, dtype=np.float64)
        e_moms_tot = np.zeros((7, 257), dtype=np.float64)
        ne_tot = 0
        ni_tot = 0
        for r, w in enumerate(self.workers):
            with wp.ScopedDevice(w.device):
                sp = w._stream_ptr()
                w.snap_ni_row.zero_()
                w.snap_e_moms.zero_()
                w.alive_e_u64.zero_()
                w.alive_i_u64.zero_()
                st = w.state_i32.numpy()
                e_tail = int(st[1])
                i_tail = int(st[2])
                if i_tail > 0:
                    w.cuda.launch(
                        "powis_sample_slice_ions",
                        ((i_tail + 255) // 256, 1, 1), (256, 1, 1),
                        [_ptr(w.i_gx), _ptr(w.i_gy), _ptr(w.state_i32), _ptr(w.snap_ni_row), _ptr(w.alive_i_u64)],
                        sp,
                    )
                if e_tail > 0:
                    w.cuda.launch(
                        "powis_sample_slice_electrons",
                        ((e_tail + 255) // 256, 1, 1), (256, 1, 1),
                        [
                            _ptr(w.e_gx), _ptr(w.e_gy), _ptr(w.e_vx), _ptr(w.e_vy), _ptr(w.e_vz),
                            _ptr(w.state_i32), _ptr(w.snap_e_moms), _ptr(w.alive_e_u64),
                        ],
                        sp,
                    )
        with wp.ScopedDevice(self.w0.device):
            self.w0.solve_poisson_and_efield(zero_rho=False)
        for w in self.workers:
            wp.synchronize_device(w.device)
            ni_row_tot += w.snap_ni_row.numpy() * w.density_scale
            e_moms_tot += w.snap_e_moms.numpy().reshape(7, 257)
            ne_tot += int(w.alive_e_u64.numpy()[0])
            ni_tot += int(w.alive_i_u64.numpy()[0])
        phi_row = self.w0.phi.numpy().reshape(257, 257)[:, 128].copy()
        return ni_row_tot, e_moms_tot, phi_row, ne_tot, ni_tot

    def run(
        self,
        total_steps: int = 12_500_000,
        *,
        avg_start_step: int | None = None,
        progress_every_steps: int = 250_000,
        verbose: bool = True,
    ) -> Powis2025Result:
        cfg = self.config
        n_print = cfg.n_print
        if total_steps % n_print != 0:
            raise PIC2DValidationError(f"total_steps ({total_steps}) must be a multiple of n_print ({n_print})")
        if avg_start_step is None:
            avg_start_step = int(round((cfg.avg_start_us * 1.0e-6) / cfg.dt_s))
            if avg_start_step >= total_steps:
                avg_start_step = (total_steps // 2 // n_print) * n_print

        if verbose:
            print(
                f"[Powis2025 Multi-GPU] n_gpus={self.n_gpus} | p2p_nvlink={self.p2p_enabled} | "
                f"c_driver={self._c_run_steps is not None} | blocks/gpu={self._blocks_per_gpu} | "
                f"total_steps={total_steps:,}",
                flush=True,
            )

        n_snaps_total = total_steps // n_print
        sum_ni_row = np.zeros(257, dtype=np.float64)
        sum_phi_row = np.zeros(257, dtype=np.float64)
        sum_te1_row = np.zeros(257, dtype=np.float64)
        cnt_te1_valid = np.zeros(257, dtype=np.int64)
        sum_e_moms = np.zeros((7, 257), dtype=np.float64)
        n_avg_snaps = 0

        probe_time_us = np.zeros(n_snaps_total, dtype=np.float64)
        probe_ni_m3 = np.zeros(n_snaps_total, dtype=np.float64)
        total_ions_real = np.zeros(n_snaps_total, dtype=np.float64)
        total_electrons_real = np.zeros(n_snaps_total, dtype=np.float64)
        particle_step_sum = 0.0
        me_over_3e = ELECTRON_MASS_KG / (3.0 * ELEMENTARY_CHARGE_C)

        t0 = time.perf_counter()
        t_last = t0
        steps_last = 0
        psteps_last = 0.0
        ne_alive, ni_alive = 0, 0
        ni_row = np.zeros(257, dtype=np.float64)
        phi_row = np.zeros(257, dtype=np.float64)

        while self._step_host < total_steps:
            self._run_chunk_multi(n_print)
            snap_idx = (self._step_host // n_print) - 1

            if self._step_host % cfg.compact_interval_steps == 0:
                self._compact_all()

            t_us = self._step_host * cfg.dt_s * 1.0e6
            need_sample = (
                self._step_host >= avg_start_step
                or self._step_host % cfg.compact_interval_steps == 0
                or self._step_host % progress_every_steps == 0
                or self._step_host == total_steps
            )
            if need_sample:
                ni_row, e_moms, phi_row, ne_alive, ni_alive = self._sample_global_slice()
            probe_time_us[snap_idx] = t_us
            probe_ni_m3[snap_idx] = float(ni_row[192])
            total_ions_real[snap_idx] = ni_alive * cfg.macro_weight
            total_electrons_real[snap_idx] = ne_alive * cfg.macro_weight
            particle_step_sum += float(ne_alive + ni_alive) * float(n_print)

            if self._step_host >= avg_start_step:
                sum_ni_row += ni_row
                sum_phi_row += phi_row
                sum_e_moms += e_moms
                n_avg_snaps += 1
                ne_w = e_moms[0]
                valid = ne_w > 1.0e-12
                te1_snap = np.zeros(257, dtype=np.float64)
                if np.any(valid):
                    inv_n = 1.0 / ne_w[valid]
                    ux = e_moms[1, valid] * inv_n
                    uy = e_moms[2, valid] * inv_n
                    uz = e_moms[3, valid] * inv_n
                    var_sum = (
                        np.maximum(0.0, e_moms[4, valid] * inv_n - ux * ux)
                        + np.maximum(0.0, e_moms[5, valid] * inv_n - uy * uy)
                        + np.maximum(0.0, e_moms[6, valid] * inv_n - uz * uz)
                    )
                    te1_snap[valid] = me_over_3e * var_sum
                    cnt_te1_valid[valid] += 1
                sum_te1_row += te1_snap

            if verbose and (self._step_host % progress_every_steps == 0 or self._step_host == total_steps):
                now = time.perf_counter()
                dt_wall = max(now - t_last, 1.0e-9)
                d_steps = self._step_host - steps_last
                d_psteps = max(particle_step_sum - psteps_last, 1.0)
                st_s = d_steps / dt_wall
                ns_pst = (dt_wall * 1.0e9) / d_psteps
                eta_min = ((total_steps - self._step_host) / max(st_s, 1.0e-9)) / 60.0
                print(
                    f"[Powis2025 {self.n_gpus}xGPU] step={self._step_host:>10,}/{total_steps:,} ({t_us:6.2f} us) | "
                    f"Ne={ne_alive:>9,} Ni={ni_alive:>9,} | phi0={phi_row[128]:+6.2f} V | "
                    f"ni0={ni_row[128]:.2e} | {st_s:7.1f} st/s | {ns_pst:.4f} ns/p-st | ETA {eta_min:5.1f} min",
                    flush=True,
                )
                t_last = now
                steps_last = self._step_host
                psteps_last = particle_step_sum

        elapsed_s = time.perf_counter() - t0

        # Final 2D ion density summed across all K GPUs
        final_ni_2d = np.zeros((257, 257), dtype=np.float64)
        for w in self.workers:
            with wp.ScopedDevice(w.device):
                w.ni_2d_grid.zero_()
                st = w.state_i32.numpy()
                i_tail = int(st[2])
                if i_tail > 0:
                    w.cuda.launch(
                        "powis_deposit_2d_density",
                        ((i_tail + 255) // 256, 1, 1), (256, 1, 1),
                        [_ptr(w.i_gx), _ptr(w.i_gy), _ptr(w.state_i32), ctypes.c_int32(2), _ptr(w.ni_2d_grid)],
                        w._stream_ptr(),
                    )
                wp.synchronize_device(w.device)
                final_ni_2d += w.ni_2d_grid.numpy().reshape(257, 257) * w.density_scale
        final_phi_2d = self.w0.phi.numpy().reshape(257, 257).copy()

        inv_s = 1.0 / max(n_avg_snaps, 1)
        avg_ni_row = sum_ni_row * inv_s
        avg_phi_row = sum_phi_row * inv_s
        avg_te1_row = sum_te1_row * inv_s
        avg_te1_valid_row = np.divide(
            sum_te1_row, np.maximum(cnt_te1_valid, 1), out=np.zeros(257), where=(cnt_te1_valid > 0)
        )
        avg_m = sum_e_moms * inv_s
        te2_row = np.zeros(257, dtype=np.float64)
        v2 = avg_m[0] > 1.0e-12
        if np.any(v2):
            inv_n2 = 1.0 / avg_m[0, v2]
            ux2 = avg_m[1, v2] * inv_n2
            uy2 = avg_m[2, v2] * inv_n2
            uz2 = avg_m[3, v2] * inv_n2
            var2 = (
                np.maximum(0.0, avg_m[4, v2] * inv_n2 - ux2 * ux2)
                + np.maximum(0.0, avg_m[5, v2] * inv_n2 - uy2 * uy2)
                + np.maximum(0.0, avg_m[6, v2] * inv_n2 - uz2 * uz2)
            )
            te2_row[v2] = me_over_3e * var2

        x_half_m = np.arange(129, dtype=np.float64) * self.w0.dx
        ni_half = fold_half_profile(avg_ni_row)
        phi_half = fold_half_profile(avg_phi_row)
        te1_half = fold_half_profile(avg_te1_row)
        te1_valid_half = fold_half_profile(avg_te1_valid_row)
        te2_half = fold_half_profile(te2_row)

        avg_mask = probe_time_us >= (avg_start_step * cfg.dt_s * 1.0e6)
        spoke = compute_powis_spoke_frequency(probe_ni_m3[avg_mask], dt_print_s=n_print * cfg.dt_s)
        mean_total_p = particle_step_sum / max(float(total_steps), 1.0)
        ns_per_p_step = (elapsed_s * 1.0e9) / max(particle_step_sum, 1.0)
        steps_per_sec = float(total_steps) / max(elapsed_s, 1.0e-9)

        summary = {
            "n_gpus": int(self.n_gpus),
            "p2p_nvlink": bool(self.p2p_enabled),
            "multi_gpu_graph": bool(self._use_multi_graph),
            "c_driver": bool(self._c_run_steps is not None and self._c_g_push is not None),
            "multi_gpu_graph_captures": int(self._multi_graph_captures),
            "ni_center_m3": float(ni_half[0]),
            "phi_center_v": float(phi_half[0]),
            "te_type1_center_ev": float(te1_half[0]),
            "te_type2_center_ev": float(te2_half[0]),
            "te_type2_at_10mm_ev": float(np.interp(0.010, x_half_m, te2_half)),
            "f_spoke_khz": float(spoke["f_spoke_khz"]),
            "n_spoke_peaks": int(spoke["n_peaks"]),
            "mean_total_real_ions_avg_window": float(np.mean(total_ions_real[avg_mask])) if np.any(avg_mask) else 0.0,
            "mean_total_particles": float(mean_total_p),
            "ns_per_particle_step": float(ns_per_p_step),
            "steps_per_sec": float(steps_per_sec),
            "elapsed_s": float(elapsed_s),
            "elapsed_h": float(elapsed_s / 3600.0),
            "n_avg_snaps": int(n_avg_snaps),
            "compactions": int(sum(w._compactions for w in self.workers)),
        }

        return Powis2025Result(
            config=cfg.to_dict(),
            device=f"{self.n_gpus}xCUDA (p2p={self.p2p_enabled})",
            total_steps=int(total_steps),
            duration_us=float(total_steps * cfg.dt_s * 1.0e6),
            elapsed_s=float(elapsed_s),
            steps_per_sec=float(steps_per_sec),
            mean_total_particles=float(mean_total_p),
            ns_per_particle_step=float(ns_per_p_step),
            x_half_m=x_half_m,
            ni_half_m3=ni_half,
            phi_half_v=phi_half,
            te_type1_half_ev=te1_half,
            te_type1_valid_half_ev=te1_valid_half,
            te_type2_half_ev=te2_half,
            probe_time_us=probe_time_us,
            probe_ni_m3=probe_ni_m3,
            total_ions_real=total_ions_real,
            total_electrons_real=total_electrons_real,
            spoke=spoke,
            summary=summary,
            final_ni_2d_m3=final_ni_2d,
            final_phi_2d_v=final_phi_2d,
        )
