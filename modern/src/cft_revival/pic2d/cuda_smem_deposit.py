"""Native CUDA C++ (``.cu``) warp-aggregated & shared-memory tiled int64 charge deposition.

Compiles :file:`cuda/deposit_smem_tile.cu` on demand to PTX using ``nvcc`` (cached per
GPU compute capability + source SHA-256), loads the module directly into NVIDIA Warp's
active CUDA context via the CUDA Driver API (``nvcuda.dll`` / ``libcuda.so.1``), and
launches directly on Warp's device pointers and current stream with zero copies.

Guarantees bit-for-bit exact ``int64`` agreement with Warp's ``deposit_fixed_kernel``
(CIC) and ``deposit_tsc_fixed_kernel`` (TSC) while collapsing intra-warp atomic
contention via ``__match_any_sync`` leader reductions and optional per-block dynamic
shared-memory node tiles.
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .kernels import FIXED_POINT_SCALE
from .models import PIC2DDeviceError

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

CU_SRC_PATH = Path(__file__).resolve().parent / "cuda" / "deposit_smem_tile.cu"
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97
CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16


def _find_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        exe = Path(cuda_path) / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
        if exe.exists():
            return str(exe)
    return None


def _load_nvrtc() -> ctypes.CDLL | None:
    """Locate and load NVIDIA NVRTC (runtime CUDA C++ -> PTX compiler; needs no cl.exe/gcc)."""
    candidates: list[str] = []
    if sys.platform == "win32":
        cuda_path = os.environ.get("CUDA_PATH")
        search_roots = ([cuda_path] if cuda_path else []) + sorted(
            glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*"), reverse=True
        )
        for root in search_roots:
            for pat in ("bin/nvrtc64_*.dll", "bin/x64/nvrtc64_*.dll"):
                candidates.extend(sorted(glob.glob(str(Path(root) / pat)), reverse=True))
    else:
        candidates.extend(["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"])
        for pat in ("/usr/local/cuda/lib64/libnvrtc.so*", "/usr/lib/x86_64-linux-gnu/libnvrtc.so*"):
            candidates.extend(sorted(glob.glob(pat), reverse=True))
    for path in candidates:
        try:
            if sys.platform == "win32" and Path(path).is_file():
                os.add_dll_directory(str(Path(path).parent))
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def _compile_with_nvrtc(src_bytes: bytes, arch: int) -> bytes | None:
    nvrtc = _load_nvrtc()
    if nvrtc is None:
        return None
    # Try native CUBIN for exact GPU arch first (zero driver PTX-version mismatch),
    # then fall back to forward-compatible PTX (never load a mismatched-arch CUBIN!).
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
            b"deposit_smem_tile.cu",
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
    raise PIC2DDeviceError(f"NVRTC compilation failed:\n{last_log}")


def _load_cuda_driver() -> ctypes.CDLL | None:
    names = ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so")
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _cu_check(rc: int, op: str) -> None:
    if rc != 0:
        raise PIC2DDeviceError(f"CUDA Driver API {op} failed with error code {rc}")


def smem_deposit_available() -> bool:
    """Return True when Warp CUDA, NVRTC (or nvcc), and the CUDA Driver API are all available."""
    if wp is None or _load_cuda_driver() is None:
        return False
    if _load_nvrtc() is None and _find_nvcc() is None:
        return False
    try:
        wp.init()
        return bool(wp.is_cuda_available())
    except (RuntimeError, OSError, ValueError):
        return False


class CudaSmemDepositor:
    """Compiled native ``.cu`` warp-aggregated + shared-memory tiled int64 depositor."""

    def __init__(self, device: Any = "cuda:0") -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        wp.init()
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise PIC2DDeviceError("CudaSmemDepositor requires a CUDA device")
        nvcc = _find_nvcc()
        drv = _load_cuda_driver()
        if drv is None:
            raise PIC2DDeviceError("CUDA Driver API library could not be loaded")
        self._drv = drv

        # Make sure Warp's CUDA context is active on this device
        with wp.ScopedDevice(self.device):
            _ = wp.zeros(1, dtype=wp.int32, device=self.device)
            wp.synchronize_device(self.device)

        arch = int(self.device.arch)
        ptx_bytes = self._compile_ptx(nvcc, arch)

        self._module = ctypes.c_void_p()
        with wp.ScopedDevice(self.device):
            _cu_check(
                drv.cuModuleLoadData(ctypes.byref(self._module), ctypes.c_char_p(ptx_bytes)),
                "cuModuleLoadData",
            )
            self._fn_cic_warp = ctypes.c_void_p()
            self._fn_cic_smem = ctypes.c_void_p()
            self._fn_tsc_warp = ctypes.c_void_p()
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_cic_warp), self._module, b"deposit_cic_warp_agg_int64_kernel"
                ),
                "cuModuleGetFunction(cic_warp)",
            )
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_cic_smem), self._module, b"deposit_cic_smem_tile_int64_kernel"
                ),
                "cuModuleGetFunction(cic_smem)",
            )
            _cu_check(
                drv.cuModuleGetFunction(
                    ctypes.byref(self._fn_tsc_warp), self._module, b"deposit_tsc_warp_agg_int64_kernel"
                ),
                "cuModuleGetFunction(tsc_warp)",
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
            # Opt into extended dynamic shared memory for the shared-memory tile kernel (up to 96 KB on Hopper/Blackwell)
            drv.cuFuncSetAttribute(
                self._fn_cic_smem,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                ctypes.c_int(self.max_optin_smem_bytes),
            )
        self.arch = arch

    @staticmethod
    def _compile_ptx(nvcc: str | None, arch: int) -> bytes:
        src = CU_SRC_PATH.read_bytes()
        digest = hashlib.sha256(src).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "opencft_cuda_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        ptx_path = cache_dir / f"deposit_smem_tile_sm{arch}_{digest}.cubin"
        if ptx_path.exists():
            return ptx_path.read_bytes()

        ptx = _compile_with_nvrtc(src, arch)
        if ptx is not None:
            ptx_path.write_bytes(ptx)
            return ptx

        if nvcc is None:
            raise PIC2DDeviceError("Neither NVRTC nor nvcc could compile deposit_smem_tile.cu")

        # Fallback to nvcc --ptx (e.g. Linux container without libnvrtc on ld path)
        last_err = ""
        for target_arch in (arch, min(arch, 90), 80):
            cmd = [
                nvcc,
                "--ptx",
                "-O3",
                f"-arch=compute_{target_arch}",
                "-o",
                str(ptx_path),
                str(CU_SRC_PATH),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and ptx_path.exists():
                return ptx_path.read_bytes()
            last_err = (res.stdout + "\n" + res.stderr).strip()
        raise PIC2DDeviceError(f"nvcc PTX compilation failed:\n{last_err}")

    def _stream_handle(self) -> ctypes.c_void_p:
        stream = wp.get_stream(self.device)
        return ctypes.c_void_p(int(stream.cuda_stream))

    def deposit_cic(
        self,
        r: Any,
        z: Any,
        alive: Any,
        slots: Any,
        slot: int,
        dr: float,
        dz: float,
        z_min: float,
        nr: int,
        nz: int,
        accumulator: Any,
        dim: int,
        *,
        scale: float = FIXED_POINT_SCALE,
        prefer_smem_tile: bool = True,
    ) -> str:
        """Deposit CIC charges into ``accumulator`` (int64) via native CUDA C++ kernel.

        Automatically selects the per-block shared-memory tile kernel when ``node_count * 8``
        fits inside the device's opt-in shared memory and ``dim >= 131072`` (otherwise uses
        the warp-aggregated ``__match_any_sync`` kernel with zero shared-memory overhead).
        Returns the mode executed: ``"smem_tile"`` or ``"warp_agg"``.
        """
        if dim <= 0:
            return "noop"
        node_count = (nr + 1) * (nz + 1)
        smem_bytes = node_count * 8
        use_smem = prefer_smem_tile and (smem_bytes <= self.max_optin_smem_bytes) and (dim >= 65536)

        # Arbitrary-grid 32x32 Tile-SMEM fallback for large grids that exceed single-block SMEM
        if prefer_smem_tile and (not use_smem) and (smem_bytes > self.max_optin_smem_bytes) and (dim >= 131072):
            try:
                from .cuda_tile_engine import TileSmem2DEngine, tile_smem_2d_available
                if tile_smem_2d_available():
                    eng = TileSmem2DEngine.get(int(self.device.ordinal))
                    eng.deposit_cic_unsorted_int64(
                        r, z, alive, slots, slot, accumulator,
                        nx=nr, ny=nz, dim=dim,
                        x_min=0.0, y_min=float(z_min),
                        inv_dx=1.0 / float(dr), inv_dy=1.0 / float(dz),
                        y_periodic=False, scale=float(scale),
                    )
                    return "tile_smem_2d"
            except Exception:
                pass

        c_r = ctypes.c_void_p(int(r.ptr))
        c_z = ctypes.c_void_p(int(z.ptr))
        c_alive = ctypes.c_void_p(int(alive.ptr))
        c_slots = ctypes.c_void_p(int(slots.ptr))
        c_slot = ctypes.c_int(int(slot))
        c_dr = ctypes.c_double(float(dr))
        c_dz = ctypes.c_double(float(dz))
        c_zmin = ctypes.c_double(float(z_min))
        c_nr = ctypes.c_int(int(nr))
        c_nz = ctypes.c_int(int(nz))
        c_scale = ctypes.c_double(float(scale))
        c_acc = ctypes.c_void_p(int(accumulator.ptr))

        block = 512 if dim >= 262144 else 256
        stream = self._stream_handle()

        if use_smem:
            c_nodes = ctypes.c_int(node_count)
            params = (ctypes.c_void_p * 13)(
                ctypes.addressof(c_r),
                ctypes.addressof(c_z),
                ctypes.addressof(c_alive),
                ctypes.addressof(c_slots),
                ctypes.addressof(c_slot),
                ctypes.addressof(c_dr),
                ctypes.addressof(c_dz),
                ctypes.addressof(c_zmin),
                ctypes.addressof(c_nr),
                ctypes.addressof(c_nz),
                ctypes.addressof(c_scale),
                ctypes.addressof(c_nodes),
                ctypes.addressof(c_acc),
            )
            # Launch 2 persistent grid-stride blocks per SM (512 thr/blk) for high occupancy & tiny flush cost
            grid_x = min(max(self.sm_count * 2, 1), max((dim + block - 1) // block, 1))
            with wp.ScopedDevice(self.device):
                _cu_check(
                    self._drv.cuLaunchKernel(
                        self._fn_cic_smem,
                        ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                        ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                        ctypes.c_uint(smem_bytes),
                        stream,
                        params,
                        ctypes.c_void_p(0),
                    ),
                    "cuLaunchKernel(cic_smem)",
                )
            return "smem_tile"

        params = (ctypes.c_void_p * 12)(
            ctypes.addressof(c_r),
            ctypes.addressof(c_z),
            ctypes.addressof(c_alive),
            ctypes.addressof(c_slots),
            ctypes.addressof(c_slot),
            ctypes.addressof(c_dr),
            ctypes.addressof(c_dz),
            ctypes.addressof(c_zmin),
            ctypes.addressof(c_nr),
            ctypes.addressof(c_nz),
            ctypes.addressof(c_scale),
            ctypes.addressof(c_acc),
        )
        grid_x = max((dim + block - 1) // block, 1)
        with wp.ScopedDevice(self.device):
            _cu_check(
                self._drv.cuLaunchKernel(
                    self._fn_cic_warp,
                    ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                    ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                    ctypes.c_uint(0),
                    stream,
                    params,
                    ctypes.c_void_p(0),
                ),
                "cuLaunchKernel(cic_warp)",
            )
        return "warp_agg"

    def deposit_tsc(
        self,
        r: Any,
        z: Any,
        alive: Any,
        slots: Any,
        slot: int,
        dr: float,
        dz: float,
        z_min: float,
        nr: int,
        nz: int,
        fold_map: Any,
        accumulator: Any,
        dim: int,
        *,
        scale: float = FIXED_POINT_SCALE,
    ) -> str:
        """Deposit 9-point TSC charges into ``accumulator`` (int64) via warp-aggregated CUDA C++."""
        if dim <= 0:
            return "noop"
        c_r = ctypes.c_void_p(int(r.ptr))
        c_z = ctypes.c_void_p(int(z.ptr))
        c_alive = ctypes.c_void_p(int(alive.ptr))
        c_slots = ctypes.c_void_p(int(slots.ptr))
        c_slot = ctypes.c_int(int(slot))
        c_dr = ctypes.c_double(float(dr))
        c_dz = ctypes.c_double(float(dz))
        c_zmin = ctypes.c_double(float(z_min))
        c_nr = ctypes.c_int(int(nr))
        c_nz = ctypes.c_int(int(nz))
        c_scale = ctypes.c_double(float(scale))
        c_fmap = ctypes.c_void_p(int(fold_map.ptr))
        c_acc = ctypes.c_void_p(int(accumulator.ptr))

        params = (ctypes.c_void_p * 13)(
            ctypes.addressof(c_r),
            ctypes.addressof(c_z),
            ctypes.addressof(c_alive),
            ctypes.addressof(c_slots),
            ctypes.addressof(c_slot),
            ctypes.addressof(c_dr),
            ctypes.addressof(c_dz),
            ctypes.addressof(c_zmin),
            ctypes.addressof(c_nr),
            ctypes.addressof(c_nz),
            ctypes.addressof(c_scale),
            ctypes.addressof(c_fmap),
            ctypes.addressof(c_acc),
        )
        block = 512 if dim >= 262144 else 256
        grid_x = max((dim + block - 1) // block, 1)
        stream = self._stream_handle()
        with wp.ScopedDevice(self.device):
            _cu_check(
                self._drv.cuLaunchKernel(
                    self._fn_tsc_warp,
                    ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                    ctypes.c_uint(block), ctypes.c_uint(1), ctypes.c_uint(1),
                    ctypes.c_uint(0),
                    stream,
                    params,
                    ctypes.c_void_p(0),
                ),
                "cuLaunchKernel(tsc_warp)",
            )
        return "tsc_warp_agg"


__all__ = [
    "CU_SRC_PATH",
    "CudaSmemDepositor",
    "smem_deposit_available",
]
