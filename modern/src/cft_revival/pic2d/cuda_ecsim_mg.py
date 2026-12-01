"""Native CUDA C++ (``.cu``) accelerator for ``WarpECsimMG``.

Compiles :file:`cuda/ecsim_mg_kernels.cu` via NVRTC (with ``nvcc`` fallback and
disk caching) and launches directly onto Warp's active CUDA stream so every
call captures natively inside ``wp.ScopedCapture`` CUDA graphs:

1. ``coarsest_sgs4_smem``: 1-block shared-memory symmetric 4-color Gauss-Seidel
   solver for coarsest levels with ``count <= 512`` (replaces serial ``dim=1``
   or 97-launch coarsest solve; ~55x faster).
2. ``smooth4_smem``: 1-block shared-memory 4-color Gauss-Seidel smoother for
   small coarse levels with ``count <= 512`` (replaces 8 launches with 1).
3. ``galerkin_f32``: fast division-free Galerkin coarse-operator assembly
   ``A_c = P^T A_f P`` with 5-point level-0 specialization.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .cuda_smem_deposit import (
    _compile_with_nvrtc,
    _cu_check,
    _find_nvcc,
    _load_cuda_driver,
    smem_deposit_available,
)
from .models import PIC2DDeviceError

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

CU_MG_SRC_PATH = Path(__file__).resolve().parent / "cuda" / "ecsim_mg_kernels.cu"
_INSTANCE_CACHE: dict[int, CudaECsimMGKernels | None] = {}

_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97


class _MGLevelDesc(ctypes.Structure):
    """Exact 128-byte binary mirror of ``struct MGLevelDesc`` in ``ecsim_mg_kernels.cu``."""

    _fields_ = [
        ("active", ctypes.c_uint64),
        ("diag", ctypes.c_uint64),
        ("inv_diag", ctypes.c_uint64),
        ("a_e", ctypes.c_uint64),
        ("a_n", ctypes.c_uint64),
        ("a_ne", ctypes.c_uint64),
        ("a_nw", ctypes.c_uint64),
        ("r_idx", ctypes.c_uint64),
        ("r_w", ctypes.c_uint64),
        ("p_idx", ctypes.c_uint64),
        ("p_w", ctypes.c_uint64),
        ("g_b", ctypes.c_uint64),
        ("g_x", ctypes.c_uint64),
        ("ni", ctypes.c_int32),
        ("nj", ctypes.c_int32),
        ("count", ctypes.c_int32),
        ("is_5pt", ctypes.c_int32),
        ("x_off", ctypes.c_int32),
        ("b_off", ctypes.c_int32),
    ]


@dataclass
class CudaMGVcyclePlan:
    """Device-resident descriptor plan for the single-kernel persistent shared-memory V-cycle."""

    start_depth: int
    num_levels: int
    smem_bytes: int
    d_descs: Any
    block_dim: int = 1024


def get_cuda_ecsim_mg_kernels(device: Any) -> CudaECsimMGKernels | None:
    """Return cached native CUDA ECsim-MG kernels for ``device``, or None if unavailable."""

    if wp is None or not getattr(device, "is_cuda", False) or not smem_deposit_available():
        return None
    ordinal = int(device.ordinal)
    if ordinal not in _INSTANCE_CACHE:
        try:
            _INSTANCE_CACHE[ordinal] = CudaECsimMGKernels(device)
        except Exception:
            _INSTANCE_CACHE[ordinal] = None
    return _INSTANCE_CACHE[ordinal]


class CudaECsimMGKernels:
    """Compiled native ``.cu`` kernels for ``WarpECsimMG``."""

    def __init__(self, device: Any) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        wp.init()
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise PIC2DDeviceError("CudaECsimMGKernels requires a CUDA device")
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
                "cuModuleLoadData(ecsim_mg)",
            )
            self._fn_coarsest = ctypes.c_void_p()
            self._fn_smooth4 = ctypes.c_void_p()
            self._fn_galerkin = ctypes.c_void_p()
            self._fn_dot_f64 = ctypes.c_void_p()
            self._fn_matvec_dot_f64 = ctypes.c_void_p()
            self._fn_rbgs_5pt = ctypes.c_void_p()
            self._fn_vcycle_persistent = ctypes.c_void_p()
            self._fn_l0_black_res_restrict = ctypes.c_void_p()
            self._fn_l0_prolong_add_red = ctypes.c_void_p()
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_coarsest), self._module, b"ecsim_mg_coarsest_sgs4_smem_f32_kernel"
                ),
                "cuModuleGetFunction(coarsest_sgs4_smem)",
            )
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_smooth4), self._module, b"ecsim_mg_smooth4_smem_f32_kernel"
                ),
                "cuModuleGetFunction(smooth4_smem)",
            )
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_galerkin), self._module, b"ecsim_mg_galerkin_f32_cuda_kernel"
                ),
                "cuModuleGetFunction(galerkin_f32)",
            )
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_dot_f64), self._module, b"ecsim_mg_dot_f64_cuda_kernel"
                ),
                "cuModuleGetFunction(dot_f64)",
            )
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_matvec_dot_f64), self._module, b"ecsim_mg_matvec_dot_f64_cuda_kernel"
                ),
                "cuModuleGetFunction(matvec_dot_f64)",
            )
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_rbgs_5pt), self._module, b"ecsim_mg_rbgs_5pt_f32_cuda_kernel"
                ),
                "cuModuleGetFunction(rbgs_5pt)",
            )
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_vcycle_persistent), self._module, b"ecsim_mg_vcycle_persistent_f32_kernel"
                ),
                "cuModuleGetFunction(vcycle_persistent)",
            )
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_l0_black_res_restrict),
                    self._module,
                    b"mg_l0_black_residual_restrict_kernel",
                ),
                "cuModuleGetFunction(mg_l0_black_residual_restrict_kernel)",
            )
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_l0_prolong_add_red),
                    self._module,
                    b"mg_l0_prolong_add_red_kernel",
                ),
                "cuModuleGetFunction(mg_l0_prolong_add_red_kernel)",
            )
            # Query device opt-in dynamic shared memory limit (e.g. 228 KB on RTX 5090 / H100, 164 KB on A100)
            self._max_optin_smem = 49152
            try:
                cu_dev = ctypes.c_int(0)
                if drv.cuDeviceGet(ctypes.byref(cu_dev), ctypes.c_int(int(self.device.ordinal))) == 0:
                    optin = ctypes.c_int(0)
                    if drv.cuDeviceGetAttribute(
                        ctypes.byref(optin),
                        ctypes.c_int(_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN),
                        cu_dev,
                    ) == 0 and optin.value > 0:
                        self._max_optin_smem = int(optin.value)
            except Exception:
                pass
            self._vcycle_smem_configured = 0
        self.arch = arch

    @staticmethod
    def _compile(nvcc: str | None, arch: int) -> bytes:
        src = CU_MG_SRC_PATH.read_bytes()
        digest = hashlib.sha256(src).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "opencft_cuda_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path = cache_dir / f"ecsim_mg_kernels_sm{arch}_{digest}.cubin"
        if bin_path.exists():
            return bin_path.read_bytes()

        compiled = _compile_with_nvrtc(src, arch)
        if compiled is not None:
            bin_path.write_bytes(compiled)
            return compiled

        if nvcc is None:
            raise PIC2DDeviceError("Neither NVRTC nor nvcc could compile ecsim_mg_kernels.cu")
        last_err = ""
        for target_arch in (arch, min(arch, 90), 80):
            cmd = [nvcc, "--ptx", "-O3", f"-arch=compute_{target_arch}", "-o", str(bin_path), str(CU_MG_SRC_PATH)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and bin_path.exists():
                return bin_path.read_bytes()
            last_err = (res.stdout + "\n" + res.stderr).strip()
        raise PIC2DDeviceError(f"nvcc PTX compilation failed:\n{last_err}")

    def _stream(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(wp.get_stream(self.device).cuda_stream))

    def coarsest_sgs4_smem(self, lvl: Any, half_sweeps: int) -> None:
        """Launch 1-block shared-memory symmetric 4-color GS solver for ``lvl.count <= 512``."""

        block = ((int(lvl.count) + 31) // 32) * 32
        block = max(32, min(block, 512))
        c_x = ctypes.c_void_p(int(lvl.x.ptr))
        c_b = ctypes.c_void_p(int(lvl.b.ptr))
        c_act = ctypes.c_void_p(int(lvl.active.ptr))
        c_ni = ctypes.c_int(int(lvl.ni))
        c_nj = ctypes.c_int(int(lvl.nj))
        c_id = ctypes.c_void_p(int(lvl.inv_diag.ptr))
        c_ae = ctypes.c_void_p(int(lvl.a_e.ptr))
        c_an = ctypes.c_void_p(int(lvl.a_n.ptr))
        c_ane = ctypes.c_void_p(int(lvl.a_ne.ptr))
        c_anw = ctypes.c_void_p(int(lvl.a_nw.ptr))
        c_hs = ctypes.c_int(int(half_sweeps))
        params = (ctypes.c_void_p * 11)(
            ctypes.addressof(c_x),
            ctypes.addressof(c_b),
            ctypes.addressof(c_act),
            ctypes.addressof(c_ni),
            ctypes.addressof(c_nj),
            ctypes.addressof(c_id),
            ctypes.addressof(c_ae),
            ctypes.addressof(c_an),
            ctypes.addressof(c_ane),
            ctypes.addressof(c_anw),
            ctypes.addressof(c_hs),
        )
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_coarsest,
                ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(coarsest_sgs4_smem)",
        )

    def smooth4_smem(self, lvl: Any, omega: float, sweeps: int, reverse: bool) -> None:
        """Launch 1-block shared-memory 4-color GS smoother for ``lvl.count <= 512``."""

        block = ((int(lvl.count) + 31) // 32) * 32
        block = max(32, min(block, 512))
        c_x = ctypes.c_void_p(int(lvl.x.ptr))
        c_b = ctypes.c_void_p(int(lvl.b.ptr))
        c_act = ctypes.c_void_p(int(lvl.active.ptr))
        c_ni = ctypes.c_int(int(lvl.ni))
        c_nj = ctypes.c_int(int(lvl.nj))
        c_id = ctypes.c_void_p(int(lvl.inv_diag.ptr))
        c_ae = ctypes.c_void_p(int(lvl.a_e.ptr))
        c_an = ctypes.c_void_p(int(lvl.a_n.ptr))
        c_ane = ctypes.c_void_p(int(lvl.a_ne.ptr))
        c_anw = ctypes.c_void_p(int(lvl.a_nw.ptr))
        c_om = ctypes.c_float(float(omega))
        c_sw = ctypes.c_int(int(sweeps))
        c_rev = ctypes.c_int(1 if reverse else 0)
        params = (ctypes.c_void_p * 13)(
            ctypes.addressof(c_x),
            ctypes.addressof(c_b),
            ctypes.addressof(c_act),
            ctypes.addressof(c_ni),
            ctypes.addressof(c_nj),
            ctypes.addressof(c_id),
            ctypes.addressof(c_ae),
            ctypes.addressof(c_an),
            ctypes.addressof(c_ane),
            ctypes.addressof(c_anw),
            ctypes.addressof(c_om),
            ctypes.addressof(c_sw),
            ctypes.addressof(c_rev),
        )
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_smooth4,
                ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(smooth4_smem)",
        )

    def galerkin_f32(self, fine: Any, coarse: Any, *, is_5pt: bool) -> None:
        """Launch fast division-free Galerkin coarse-operator assembly ``A_c = P^T A_f P``."""

        c_ni_f = ctypes.c_int(int(fine.ni))
        c_nj_f = ctypes.c_int(int(fine.nj))
        c_fa = ctypes.c_void_p(int(fine.active.ptr))
        c_fd = ctypes.c_void_p(int(fine.diag.ptr))
        c_fae = ctypes.c_void_p(int(fine.a_e.ptr))
        c_fan = ctypes.c_void_p(int(fine.a_n.ptr))
        c_fane = ctypes.c_void_p(int(fine.a_ne.ptr))
        c_fanw = ctypes.c_void_p(int(fine.a_nw.ptr))
        c_ri = ctypes.c_void_p(int(fine.r_idx.ptr))
        c_rw = ctypes.c_void_p(int(fine.r_w.ptr))
        c_pi = ctypes.c_void_p(int(fine.p_idx.ptr))
        c_pw = ctypes.c_void_p(int(fine.p_w.ptr))
        c_ca = ctypes.c_void_p(int(coarse.active.ptr))
        c_ni_c = ctypes.c_int(int(coarse.ni))
        c_nj_c = ctypes.c_int(int(coarse.nj))
        c_5pt = ctypes.c_int(1 if is_5pt else 0)
        c_cd = ctypes.c_void_p(int(coarse.diag.ptr))
        c_cid = ctypes.c_void_p(int(coarse.inv_diag.ptr))
        c_cae = ctypes.c_void_p(int(coarse.a_e.ptr))
        c_can = ctypes.c_void_p(int(coarse.a_n.ptr))
        c_cane = ctypes.c_void_p(int(coarse.a_ne.ptr))
        c_canw = ctypes.c_void_p(int(coarse.a_nw.ptr))
        params = (ctypes.c_void_p * 22)(
            ctypes.addressof(c_ni_f),
            ctypes.addressof(c_nj_f),
            ctypes.addressof(c_fa),
            ctypes.addressof(c_fd),
            ctypes.addressof(c_fae),
            ctypes.addressof(c_fan),
            ctypes.addressof(c_fane),
            ctypes.addressof(c_fanw),
            ctypes.addressof(c_ri),
            ctypes.addressof(c_rw),
            ctypes.addressof(c_pi),
            ctypes.addressof(c_pw),
            ctypes.addressof(c_ca),
            ctypes.addressof(c_ni_c),
            ctypes.addressof(c_nj_c),
            ctypes.addressof(c_5pt),
            ctypes.addressof(c_cd),
            ctypes.addressof(c_cid),
            ctypes.addressof(c_cae),
            ctypes.addressof(c_can),
            ctypes.addressof(c_cane),
            ctypes.addressof(c_canw),
        )
        block = 128
        grid_x = max((int(coarse.count) + block - 1) // block, 1)
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_galerkin,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(galerkin_f32)",
        )

    def dot_f64(self, a: Any, b: Any, n: int, scalars: Any, slot: int) -> None:
        """Single-launch deterministic 1-block FP64 dot product ``<a, b> -> scalars[slot]``."""

        c_a = ctypes.c_void_p(int(a.ptr))
        c_b = ctypes.c_void_p(int(b.ptr))
        c_n = ctypes.c_int(int(n))
        c_s = ctypes.c_void_p(int(scalars.ptr))
        c_slot = ctypes.c_int(int(slot))
        params = (ctypes.c_void_p * 5)(
            ctypes.addressof(c_a),
            ctypes.addressof(c_b),
            ctypes.addressof(c_n),
            ctypes.addressof(c_s),
            ctypes.addressof(c_slot),
        )
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_dot_f64,
                ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(512), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(dot_f64)",
        )

    def matvec_dot_f64(
        self,
        p: Any,
        unknown: Any,
        cond_r: Any,
        cond_z: Any,
        nr: int,
        nz: int,
        q_out: Any,
        scalars: Any,
        slot: int,
    ) -> None:
        """Fused FP64 matvec ``q = A*p`` + atomic block-reduced ``<p, q>`` into ``scalars[slot]``."""

        c_p = ctypes.c_void_p(int(p.ptr))
        c_u = ctypes.c_void_p(int(unknown.ptr))
        c_cr = ctypes.c_void_p(int(cond_r.ptr))
        c_cz = ctypes.c_void_p(int(cond_z.ptr))
        c_nr = ctypes.c_int(int(nr))
        c_nz = ctypes.c_int(int(nz))
        c_q = ctypes.c_void_p(int(q_out.ptr))
        c_s = ctypes.c_void_p(int(scalars.ptr))
        c_slot = ctypes.c_int(int(slot))
        params = (ctypes.c_void_p * 9)(
            ctypes.addressof(c_p),
            ctypes.addressof(c_u),
            ctypes.addressof(c_cr),
            ctypes.addressof(c_cz),
            ctypes.addressof(c_nr),
            ctypes.addressof(c_nz),
            ctypes.addressof(c_q),
            ctypes.addressof(c_s),
            ctypes.addressof(c_slot),
        )
        block = 256
        n_nodes = (int(nr) + 1) * (int(nz) + 1)
        grid_x = max((n_nodes + block - 1) // block, 1)
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_matvec_dot_f64,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(matvec_dot_f64)",
        )

    def rbgs_5pt_f32(self, lvl: Any, omega: float, color: int) -> None:
        """Launch native CUDA 2-color Red-Black Gauss-Seidel on the 5-point finest level."""

        c_x = ctypes.c_void_p(int(lvl.x.ptr))
        c_b = ctypes.c_void_p(int(lvl.b.ptr))
        c_act = ctypes.c_void_p(int(lvl.active.ptr))
        c_ni = ctypes.c_int(int(lvl.ni))
        c_nj = ctypes.c_int(int(lvl.nj))
        c_id = ctypes.c_void_p(int(lvl.inv_diag.ptr))
        c_ae = ctypes.c_void_p(int(lvl.a_e.ptr))
        c_an = ctypes.c_void_p(int(lvl.a_n.ptr))
        c_om = ctypes.c_float(float(omega))
        c_col = ctypes.c_int(int(color))
        params = (ctypes.c_void_p * 10)(
            ctypes.addressof(c_x),
            ctypes.addressof(c_b),
            ctypes.addressof(c_act),
            ctypes.addressof(c_ni),
            ctypes.addressof(c_nj),
            ctypes.addressof(c_id),
            ctypes.addressof(c_ae),
            ctypes.addressof(c_an),
            ctypes.addressof(c_om),
            ctypes.addressof(c_col),
        )
        block = 256
        grid_x = max((int(lvl.count) + block - 1) // block, 1)
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_rbgs_5pt,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(rbgs_5pt)",
        )

    def l0_black_residual_restrict(
        self,
        fine: Any,
        coarse: Any,
        omega: float,
        *,
        x_in: Any | None = None,
        x_out: Any | None = None,
    ) -> None:
        """Launch fused L0 Black RBGS + 5-pt residual + restriction into L1 (``coarse.b``, ``coarse.x=0``)."""

        src = fine.x if x_in is None else x_in
        dst = fine.t if x_out is None else x_out
        if int(src.ptr) == int(dst.ptr) and float(omega) != 1.0:
            raise PIC2DDeviceError("l0_black_residual_restrict requires distinct x_in/x_out when omega != 1.0")

        c_xin = ctypes.c_void_p(int(src.ptr))
        c_xout = ctypes.c_void_p(int(dst.ptr))
        c_b = ctypes.c_void_p(int(fine.b.ptr))
        c_act = ctypes.c_void_p(int(fine.active.ptr))
        c_ni = ctypes.c_int(int(fine.ni))
        c_nj = ctypes.c_int(int(fine.nj))
        c_diag = ctypes.c_void_p(int(fine.diag.ptr))
        c_id = ctypes.c_void_p(int(fine.inv_diag.ptr))
        c_ae = ctypes.c_void_p(int(fine.a_e.ptr))
        c_an = ctypes.c_void_p(int(fine.a_n.ptr))
        c_om = ctypes.c_float(float(omega))
        c_ri = ctypes.c_void_p(int(fine.r_idx.ptr))
        c_rw = ctypes.c_void_p(int(fine.r_w.ptr))
        c_nic = ctypes.c_int(int(coarse.ni))
        c_njc = ctypes.c_int(int(coarse.nj))
        c_bc = ctypes.c_void_p(int(coarse.b.ptr))
        c_xc = ctypes.c_void_p(int(coarse.x.ptr))
        params = (ctypes.c_void_p * 17)(
            ctypes.addressof(c_xin),
            ctypes.addressof(c_xout),
            ctypes.addressof(c_b),
            ctypes.addressof(c_act),
            ctypes.addressof(c_ni),
            ctypes.addressof(c_nj),
            ctypes.addressof(c_diag),
            ctypes.addressof(c_id),
            ctypes.addressof(c_ae),
            ctypes.addressof(c_an),
            ctypes.addressof(c_om),
            ctypes.addressof(c_ri),
            ctypes.addressof(c_rw),
            ctypes.addressof(c_nic),
            ctypes.addressof(c_njc),
            ctypes.addressof(c_bc),
            ctypes.addressof(c_xc),
        )
        grid_x = max((int(fine.nj) + 15) // 16, 1)
        grid_y = max((int(fine.ni) + 7) // 8, 1)
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_l0_black_res_restrict,
                ctypes.c_uint(grid_x), ctypes.c_uint(grid_y), ctypes.c_uint(1),
                ctypes.c_uint(16), ctypes.c_uint(8), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(mg_l0_black_residual_restrict_kernel)",
        )

    def l0_prolong_add_red(
        self,
        fine: Any,
        coarse: Any,
        omega: float,
        color: int = 1,
        *,
        x_in: Any | None = None,
        x_out: Any | None = None,
    ) -> None:
        """Launch fused L1 -> L0 prolongation + correction + immediate 5-pt RBGS pass."""

        src = fine.t if x_in is None else x_in
        dst = fine.x if x_out is None else x_out
        if int(src.ptr) == int(dst.ptr):
            raise PIC2DDeviceError("l0_prolong_add_red requires distinct x_in and x_out buffers")

        c_xin = ctypes.c_void_p(int(src.ptr))
        c_xout = ctypes.c_void_p(int(dst.ptr))
        c_xc = ctypes.c_void_p(int(coarse.x.ptr))
        c_pi = ctypes.c_void_p(int(fine.p_idx.ptr))
        c_pw = ctypes.c_void_p(int(fine.p_w.ptr))
        c_b = ctypes.c_void_p(int(fine.b.ptr))
        c_act = ctypes.c_void_p(int(fine.active.ptr))
        c_ni = ctypes.c_int(int(fine.ni))
        c_nj = ctypes.c_int(int(fine.nj))
        c_id = ctypes.c_void_p(int(fine.inv_diag.ptr))
        c_ae = ctypes.c_void_p(int(fine.a_e.ptr))
        c_an = ctypes.c_void_p(int(fine.a_n.ptr))
        c_om = ctypes.c_float(float(omega))
        c_col = ctypes.c_int(int(color))
        params = (ctypes.c_void_p * 14)(
            ctypes.addressof(c_xin),
            ctypes.addressof(c_xout),
            ctypes.addressof(c_xc),
            ctypes.addressof(c_pi),
            ctypes.addressof(c_pw),
            ctypes.addressof(c_b),
            ctypes.addressof(c_act),
            ctypes.addressof(c_ni),
            ctypes.addressof(c_nj),
            ctypes.addressof(c_id),
            ctypes.addressof(c_ae),
            ctypes.addressof(c_an),
            ctypes.addressof(c_om),
            ctypes.addressof(c_col),
        )
        grid_x = max((int(fine.nj) + 15) // 16, 1)
        grid_y = max((int(fine.ni) + 7) // 8, 1)
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_l0_prolong_add_red,
                ctypes.c_uint(grid_x), ctypes.c_uint(grid_y), ctypes.c_uint(1),
                ctypes.c_uint(16), ctypes.c_uint(8), ctypes.c_uint(1),
                ctypes.c_uint(0),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(mg_l0_prolong_add_red_kernel)",
        )

    def build_vcycle_plan(
        self,
        levels: list[Any],
        *,
        max_start_count: int = 4096,
    ) -> CudaMGVcyclePlan | None:
        """Build a persistent single-kernel shared-memory V-cycle plan for ``levels``.

        Finds the shallowest ``start_depth`` whose finest node count is at most
        ``max_start_count`` (keeping large fine levels like ``L0 = 10,712`` multi-SM
        across all SMs while collapsing all coarse levels ``L1..L_last`` into a single
        1-block shared-memory launch) and whose full sub-V-cycle fits inside the GPU's
        opt-in dynamic shared memory. Returns ``None`` if fewer than 2 levels fit.
        """

        n_tot = len(levels)
        if n_tot < 2:
            return None
        budget_bytes = max(self._max_optin_smem - 4096, 32768)
        budget_floats = budget_bytes // 4

        chosen_start = -1
        keep_start_b_in_smem = False
        for start in range(n_tot - 1):
            if int(levels[start].count) > max_start_count:
                continue
            sub = levels[start:]
            x_floats = sum(int(lvl.count) for lvl in sub)
            b_coarse_floats = sum(int(lvl.count) for lvl in sub[1:])
            b_all_floats = x_floats
            if x_floats + b_all_floats <= budget_floats:
                chosen_start = start
                keep_start_b_in_smem = True
                break
            if x_floats + b_coarse_floats <= budget_floats:
                chosen_start = start
                keep_start_b_in_smem = False
                break
        if chosen_start < 0:
            return None

        sub = levels[chosen_start:]
        num_sub = len(sub)
        descs = (_MGLevelDesc * num_sub)()
        offset = 0
        for idx, lvl in enumerate(sub):
            x_off = offset
            offset += int(lvl.count)
            if idx > 0 or keep_start_b_in_smem:
                b_off = offset
                offset += int(lvl.count)
            else:
                b_off = -1
            descs[idx] = _MGLevelDesc(
                active=int(lvl.active.ptr),
                diag=int(lvl.diag.ptr),
                inv_diag=int(lvl.inv_diag.ptr),
                a_e=int(lvl.a_e.ptr),
                a_n=int(lvl.a_n.ptr),
                a_ne=int(lvl.a_ne.ptr),
                a_nw=int(lvl.a_nw.ptr),
                r_idx=int(lvl.r_idx.ptr) if lvl.r_idx is not None else 0,
                r_w=int(lvl.r_w.ptr) if lvl.r_w is not None else 0,
                p_idx=int(lvl.p_idx.ptr) if lvl.p_idx is not None else 0,
                p_w=int(lvl.p_w.ptr) if lvl.p_w is not None else 0,
                g_b=int(lvl.b.ptr),
                g_x=int(lvl.x.ptr),
                ni=int(lvl.ni),
                nj=int(lvl.nj),
                count=int(lvl.count),
                is_5pt=1 if (chosen_start + idx == 0) else 0,
                x_off=x_off,
                b_off=b_off,
            )

        smem_bytes = offset * 4
        if smem_bytes > self._vcycle_smem_configured:
            with wp.ScopedDevice(self.device):
                _cu_check(
                    self._drv.cuFuncSetAttribute(
                        self._fn_vcycle_persistent,
                        ctypes.c_int(_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES),
                        ctypes.c_int(smem_bytes),
                    ),
                    "cuFuncSetAttribute(vcycle_persistent, max_smem)",
                )
            self._vcycle_smem_configured = smem_bytes

        raw = np.frombuffer(bytes(descs), dtype=np.uint8).copy()
        d_descs = wp.array(raw, dtype=wp.uint8, device=self.device)
        return CudaMGVcyclePlan(
            start_depth=chosen_start,
            num_levels=num_sub,
            smem_bytes=smem_bytes,
            d_descs=d_descs,
            block_dim=1024,
        )

    def vcycle_persistent(
        self,
        plan: CudaMGVcyclePlan,
        *,
        pre_sweeps: int,
        post_sweeps: int,
        gs_omega: float,
        coarsest_half_sweeps: int,
        fused_io: bool,
        r_f64: Any = None,
        z_f64: Any = None,
        scalars: Any = None,
        rr_slot: int = 5,
        op_scale_slot: int = 7,
        rz_slot: int = -1,
    ) -> None:
        """Launch the single-kernel persistent shared-memory MG V-cycle."""

        c_descs = ctypes.c_void_p(int(plan.d_descs.ptr))
        c_nlev = ctypes.c_int(int(plan.num_levels))
        c_pre = ctypes.c_int(int(pre_sweeps))
        c_post = ctypes.c_int(int(post_sweeps))
        c_om = ctypes.c_float(float(gs_omega))
        c_chs = ctypes.c_int(int(coarsest_half_sweeps))
        c_fio = ctypes.c_int(1 if fused_io else 0)
        c_r = ctypes.c_void_p(int(r_f64.ptr) if r_f64 is not None else 0)
        c_z = ctypes.c_void_p(int(z_f64.ptr) if z_f64 is not None else 0)
        c_sc = ctypes.c_void_p(int(scalars.ptr) if scalars is not None else 0)
        c_rr = ctypes.c_int(int(rr_slot))
        c_op = ctypes.c_int(int(op_scale_slot))
        c_rz = ctypes.c_int(int(rz_slot))
        params = (ctypes.c_void_p * 13)(
            ctypes.addressof(c_descs),
            ctypes.addressof(c_nlev),
            ctypes.addressof(c_pre),
            ctypes.addressof(c_post),
            ctypes.addressof(c_om),
            ctypes.addressof(c_chs),
            ctypes.addressof(c_fio),
            ctypes.addressof(c_r),
            ctypes.addressof(c_z),
            ctypes.addressof(c_sc),
            ctypes.addressof(c_rr),
            ctypes.addressof(c_op),
            ctypes.addressof(c_rz),
        )
        _cu_check(
            self._drv.cuLaunchKernel(
                self._fn_vcycle_persistent,
                ctypes.c_uint(1), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(int(plan.block_dim)), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(int(plan.smem_bytes)),
                self._stream(),
                params,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel(vcycle_persistent)",
        )


__all__ = ["CudaECsimMGKernels", "CudaMGVcyclePlan", "get_cuda_ecsim_mg_kernels"]
